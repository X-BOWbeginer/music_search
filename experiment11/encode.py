"""Encode shifted, non-overlapping five-second database windows at MERT layer 9."""
from pathlib import Path
import time

import numpy as np
import soxr
import torch

from dataset import FPS, RATE
from experiment8.features import ROOT, SETS, excerpts, rows
from experiment9.encode import model_for_inference

CACHE = Path("data/experiment11")
OUTPUT = Path(__file__).parent / "results"
WIDTH = 5 * FPS
OFFSETS = {k: tuple(i * WIDTH // k for i in range(k)) for k in (1, 2, 5, 10, 25)}
BATCH = 16


def original(dataset, track):
    return ROOT / "MERT" / dataset / (track + ".npz")


def shifted(dataset, track, phase):
    return CACHE / dataset / track / f"{phase:02d}.npy"


def forward(model, chunks):
    x = model.feature_extractor(chunks).transpose(1, 2)
    x = model.feature_projection(x)
    x = x + model.encoder.pos_conv_embed(x)
    for layer in model.encoder.layers:
        x = layer(x)[0]
    assert x.shape[1:] == (375, 1024)
    return x.float().reshape(-1, 15, 1024).mean(1)


def encode(model, row, phases):
    audio = next(excerpts(row))[1]
    count = len(audio) * FPS // RATE
    samples = soxr.resample(audio, RATE, 24000)
    padded = torch.from_numpy(np.pad(samples, (0, 120080))).cuda()
    windows = padded.unfold(0, 120080, 24000 // FPS)[:count]
    inputs = torch.cat([windows[p::WIDTH] for p in phases])
    with torch.autocast("cuda", dtype=torch.float16):
        frames = torch.cat([forward(model, batch) for batch in inputs.split(BATCH)])
    values = frames.cpu().numpy()
    assert np.isfinite(values).all()
    start = 0
    for phase in phases:
        size = count - phase
        yield phase, values[start:start+size]
        start += ((size + WIDTH - 1) // WIDTH) * WIDTH
    assert start == len(values)


def check_reference(dataset, track, values):
    with np.load(original(dataset, track)) as source:
        ref = source["9_full"]
    assert ref.shape == values.shape
    norms = np.linalg.norm(ref, axis=1) * np.linalg.norm(values, axis=1)
    cosine = ((ref * values).sum(1) / norms).mean()
    print("Reference check", dataset, track, "mean cosine", cosine)
    assert cosine > 0.9999


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.backends.cuda.enable_math_sdp(False)
    model = model_for_inference()
    model.encoder.layers = model.encoder.layers[:9]
    start = time.monotonic()
    checked = set()
    for k in (5, 2, 10, 25):
        for dataset in SETS:
            catalog = rows(dataset)
            for i, row in enumerate(catalog, 1):
                track = row["track"]
                phases = [p for p in OFFSETS[k] if p and not shifted(dataset, track, p).exists()]
                if not phases:
                    continue
                if dataset not in checked:
                    phases.insert(0, 0)
                    checked.add(dataset)
                for phase, frames in encode(model, row, phases):
                    if phase == 0:
                        check_reference(dataset, track, frames)
                        continue
                    path = shifted(dataset, track, phase)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temp = path.with_suffix(".tmp.npy")
                    np.save(temp, frames)
                    temp.replace(path)
                if i == 1 or i % 10 == 0:
                    print("K", k, dataset, i, "elapsed", round(time.monotonic()-start, 1))


if __name__ == "__main__":
    run()
