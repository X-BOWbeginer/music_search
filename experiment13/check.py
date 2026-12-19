"""Verify exact window starts and temporal pooling using 24 kHz sample indices."""
from collections import defaultdict

import numpy as np
import pandas as pd
import soxr
import torch

from dataset import RATE
from experiment8.features import SETS, excerpts, rows
from experiment13.encode import CACHE, OUTPUT


def contributions(frame):
    left = frame * 4800
    right = left + 4800
    result = defaultdict(list)
    for origin in range(0, 120000, 12000):
        if left < origin:
            continue
        for j in range((left-origin)//320, (right-origin+319)//320):
            start = origin + j*320
            overlap = min(start+320, right) - max(start, left)
            block = origin + j//375*120000
            result[origin].append((block, j % 375, overlap))
        assert sum(item[2] for item in result[origin]) == 4800
    return result


@torch.inference_mode()
def check(model, name):
    row = rows(name)[0]
    index = np.load(CACHE / name / (row["track"] + ".npy"))
    audio = next(excerpts(row))[1]
    signal = np.pad(soxr.resample(audio, RATE, 24000), (0, 120080))
    bins = {t: contributions(t) for t in (0, 2, 3, 27, 37, len(index)-1)}
    starts = sorted({b for bins_at_t in bins.values() for parts in bins_at_t.values()
                     for b, _, _ in parts})
    vectors = {}
    for i in range(0, len(starts), 4):
        chunk = starts[i:i+4]
        x = np.stack([signal[start:start+120080] for start in chunk])
        state = model(torch.from_numpy(x), output_hidden_states=True).hidden_states[9]
        vectors.update(zip(chunk, state.numpy(), strict=True))
    with np.load("frame_processing/results/All_fit.npz") as stats:
        mean, std = [stats[key][8192:9216] for key in ("mean", "std")]
    for t, groups in bins.items():
        values = []
        for parts in groups.values():
            pooled = sum(vectors[b][j] * length for b, j, length in parts) / 4800
            z = (pooled - mean) / std
            values.append(z / np.linalg.norm(z))
        expected = np.mean(values, axis=0)
        cosine = (expected / np.linalg.norm(expected)) @ index[t]
        assert cosine > 0.9999, (name, t, cosine)
        yield dict(dataset=name, track=row["track"], frame=t, streams=len(values),
                   cosine=cosine)


if __name__ == "__main__":
    from data.model.modeling_MERT import MERTModel

    torch.set_num_threads(2)
    model = MERTModel.from_pretrained("data/model").eval()
    data = pd.DataFrame([row for name in SETS for row in check(model, name)])
    print(data.to_string(index=False))
    data.to_csv(OUTPUT / "alignment.csv", index=False)
