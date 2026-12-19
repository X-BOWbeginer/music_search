"""Measure pitch-order sensitivity under controlled changes of sound and timing."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from mert_probe import CACHE, CHANNELS, LAYERS, RESULTS, SEED
from mert_probe.analyze import holm
from mert_probe.directions import project
from mert_probe.representations import unit

RATE = 24000
TRIALS = 128
# Each index is 4 * pitch order + 2 * timing pattern + timbre.
# Match the first pair to the second pair in direct or swapped order.
CONTRASTS = {
    "order_across_timbre": (0, 4, 1, 5),
    "order_across_timing": (0, 4, 2, 6),
    "order_across_both": (0, 4, 3, 7),
    "timing_across_order": (0, 2, 4, 6),
    "timbre_across_order": (0, 1, 4, 5),
}


def render(pitches, delays, timbre):
    """Synthesize a 10 s phrase with equal note duration and fixed note energy."""
    time = np.arange(round(0.28*RATE)) / RATE
    env = np.minimum(1, time/.012) * np.exp(-time*6) * np.minimum(1, (.28-time)/.04)
    signal = np.zeros(10*RATE, dtype=np.float32)
    for i, (pitch, delay) in enumerate(zip(pitches, delays, strict=True)):
        phase = 2*np.pi*440*2**((pitch-69)/12)*time
        tone = np.sin(phase)
        if timbre:
            tone += .7*np.sin(2*phase) + .4*np.sin(3*phase) + .3*np.sin(5*phase)
        tone *= env
        start = i*(RATE//2) + delay
        signal[start:start+len(tone)] = tone * (.1/np.sqrt(np.mean(tone**2)))
    return signal


def design(rng):
    """Preserve pitch counts, endpoints and onset count in each factorial trial."""
    scale = np.array([0, 2, 4, 5, 7, 9, 11, 12, 14])
    original = rng.integers(48, 61) + rng.choice(scale, 20)
    shuffled = original.copy()
    while np.array_equal(shuffled, original):
        rng.shuffle(shuffled[1:-1])
    delays = np.zeros(20, dtype=int)
    delays[rng.choice(np.arange(1, 19), 9, replace=False)] = round(.16*RATE)
    patterns = [np.zeros_like(delays), delays]
    if rng.integers(2):
        patterns.reverse()
    timbres = rng.permutation(2)
    return [(notes, timing, timbre) for notes in (original, shuffled)
            for timing in patterns for timbre in timbres]


def extract():
    import torch
    from data.model.modeling_MERT import MERTModel
    from multi_search.encode import layer_means

    CACHE.mkdir(exist_ok=True)
    model = MERTModel.from_pretrained("data/model").eval().cuda()
    rng = np.random.default_rng(SEED)
    for i in range(TRIALS):
        params = design(rng)
        path = CACHE / f"trial_{i:03d}.npy"
        if path.exists():
            continue
        batch = [render(*spec) for spec in params]
        means = [layer_means(batch[j:j+4], model, range(1, LAYERS+1)) for j in (0, 4)]
        raw = torch.cat(means).cpu().numpy()
        assert raw.shape == (8, LAYERS, CHANNELS) and np.isfinite(raw).all()
        tmp = path.with_suffix(".partial.npy")
        np.save(tmp, raw)
        tmp.replace(path)
        if (i+1) % 16 == 0:
            print(i+1, "of", TRIALS)


def agreement(vectors, contrast, scalar=False):
    """Positive margins favor matched over swapped pairs, with half credit for ties."""
    a, b, c, d = contrast
    margin = (vectors[:, a] - vectors[:, b]) * (vectors[:, c] - vectors[:, d])
    if not scalar:
        margin = margin.sum(axis=-1)
    return .5 + .5*np.sign(margin)


def extra_features(raw):
    """Evaluate the same fitted directions and frozen reference heads."""
    import torch
    from segment_search.heads import load_head

    extra = {}
    for task in ("track", "clip"):
        with np.load(RESULTS / f"{task}_basis.npz") as f:
            basis = dict(f)
        for method in ("paired", "pca"):
            projected = project(raw, basis, method)
            extra[f"{task}_{method}"] = unit(projected)
            for i in range(projected.shape[-1]):
                extra[f"{task}_{method}_{i+1}"] = projected[..., i:i+1]
    x = torch.from_numpy(raw[:, :, [2, 3, 4, 5, 22]].reshape(len(raw), 8, -1))
    with torch.inference_mode():
        for head in ("mel", "rhy", "tim"):
            extra["merit_" + head] = unit(load_head(head)(x).numpy())
    return extra


def analyze():
    with np.load(RESULTS / "selection.npz") as selected:
        ids = selected["indices"]
        mean, scale = selected["mean"][ids], selected["scale"][ids]
    raw = np.stack([np.load(CACHE / f"trial_{i:03d}.npy") for i in range(TRIALS)])
    sparse = raw.reshape(TRIALS, 8, -1)[:, :, ids].astype(float)
    sparse = (sparse - mean) / scale
    layers = unit(raw.astype(float))
    group = unit(sparse)
    extra = extra_features(raw)
    names = [f"layer_{j+1}" for j in range(LAYERS)] + ["selected_32"]
    names.extend(f"L{i//CHANNELS+1}_D{i%CHANNELS}" for i in ids)
    names.extend(extra)
    rows = []
    for label, contrast in CONTRASTS.items():
        outcomes = np.column_stack([agreement(layers, contrast), agreement(group, contrast),
                                    agreement(sparse, contrast, scalar=True),
                                    *[agreement(x, contrast) for x in extra.values()]])
        pd.DataFrame(outcomes, columns=names).to_csv(RESULTS / f"{label}.csv", index=False)
        for name, values in zip(names, outcomes.T, strict=True):
            n = int((values != .5).sum())
            wins = int((values == 1).sum())
            p = binomtest(wins, n, alternative="greater").pvalue if n else 1.
            rows.append(dict(task=label, feature=name, accuracy=values.mean(),
                             wins=wins, ties=TRIALS-n, p=p))
    table = pd.DataFrame(rows)
    table["holm_p"] = holm(table.p)
    table.to_csv(RESULTS / "synthetic.csv", index=False)
    print(table[table.feature.isin(["layer_1", "layer_15", "selected_32"])].to_string(index=False))


if __name__ == "__main__":
    extract()
    analyze()
