"""Validate shifted windows and recompute sample paths with independent CPU logic."""
import argparse

import numpy as np
import pandas as pd
import soxr
import torch

from dataset import RATE
from experiment8.features import SETS, excerpts, rows
from experiment11.encode import CACHE, OFFSETS, OUTPUT, WIDTH, original, shifted
from frame_search.matching import dtw


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def standardized(x, stats):
    mean, std = stats
    return unit((x - mean) / std)


def cpu_result(name, track, key, song, k, stats):
    with np.load(original(name, track)) as file:
        query = standardized(file["9_" + key], stats)
    with np.load(original(name, song)) as file:
        base = file["9_full"]
    n = len(base)
    times = np.arange(n)
    vectors = np.zeros((k, n, 1024), dtype=np.float32)
    cosines = np.full((k, WIDTH, n), -np.inf, dtype=np.float32)
    weights = np.zeros((k, n, 1), dtype=np.float32)
    paths = []
    for i, p in enumerate(OFFSETS[k]):
        ref = standardized(base if p == 0 else np.load(shifted(name, song, p)), stats)
        vectors[i, p:] = ref
        cosines[i, :, p:] = query @ ref.T
        weights[i, p:, 0] = 12.5 - np.abs((times[p:] - p) % 25 - 12)
        value, start, end = dtw(cosines[i, :, p:].copy())
        paths.append((value, start+p, end+p))
    uniform = unit(vectors.sum(0))
    centered = unit((vectors * weights).sum(0))
    result = [max(paths, key=lambda x: x[0]), dtw(cosines.max(0)),
              dtw(query @ uniform.T), dtw(query @ centered.T)]
    return np.array(result), np.array(paths)


def check_scores(name, k, stats):
    with np.load(CACHE / f"{name}_{k}.npz") as data:
        scores, paths = data["scores"], data["paths"]
        queries, tracks = data["queries"].tolist(), data["tracks"].tolist()
        assert tuple(data["offsets"]) == OFFSETS[k]
    examples = [(0, 0), (len(queries)-1, len(tracks)-1)]
    for i in (0, len(queries)//2):
        track = queries[i][0]
        examples.append((i, tracks.index(track)))
        examples.append((i, tracks.index(track[:-1] + ("2" if track[-1] == "1" else "1"))))
    if name == "Covers80" and k == 5:
        # Regression case where B raises cells but changes the selected path length.
        i = queries.index(["34_2", "5_1"])
        negatives = [j for j, s in enumerate(tracks) if s.endswith("1") and s != "34_1"]
        examples.append((i, max(negatives, key=lambda j: paths[0, i, j, 0])))
    errors = []
    for i, j in examples:
        result, offsets = cpu_result(name, *queries[i], tracks[j], k, stats)
        for expected, actual in [(result, scores[:, i, j]), (offsets, paths[:, i, j])]:
            np.testing.assert_allclose(expected[:, 0], actual[:, 0], atol=2e-6, rtol=0)
            np.testing.assert_array_equal(expected[:, 1:], actual[:, 1:])
            errors.extend(abs(expected[:, 0] - actual[:, 0]))
    return dict(dataset=name, k=k, examples=len(examples), paths=len(errors),
                max_score_error=max(errors), mismatched_intervals=0)


@torch.inference_mode()
def check_audio():
    from data.model.modeling_MERT import MERTModel

    model = MERTModel.from_pretrained("data/model").eval()
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            module.half()
    model.cuda()
    for name in SETS:
        row = rows(name)[0]
        samples = soxr.resample(next(excerpts(row))[1], RATE, 24000)
        for phase in (5, 12, 22, 24):
            start = phase * 4800 + 120000
            chunk = torch.from_numpy(samples[start:start+120080]).cuda()[None]
            with torch.autocast("cuda", dtype=torch.float16):
                states = model(chunk, output_hidden_states=True).hidden_states
            ref = states[9][0].float().reshape(WIDTH, 15, 1024).mean(1).cpu().numpy()
            actual = np.load(shifted(name, row["track"], phase))[WIDTH:2*WIDTH]
            cosine = (unit(ref) * unit(actual)).sum(1).min()
            print(name, phase, "minimum frame cosine", cosine)
            assert cosine > .9999


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, choices=OFFSETS, nargs="+", default=list(OFFSETS))
    parser.add_argument("--dataset", choices=SETS, nargs="+", default=SETS)
    parser.add_argument("--audio", action="store_true")
    args = parser.parse_args()
    if args.audio:
        check_audio()
    with np.load("frame_processing/results/All_fit.npz") as file:
        stats = [file[key][8*1024:9*1024] for key in ("mean", "std")]
    frame = pd.DataFrame([check_scores(name, k, stats) for name in args.dataset for k in args.k])
    print(frame.to_string(index=False))
    frame.to_csv(OUTPUT / "checks.csv", index=False)
