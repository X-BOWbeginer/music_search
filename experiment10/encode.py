"""Cache L9 sequences under different non-overlapping encoder contexts."""
from pathlib import Path
import time

import numpy as np
import soxr
import torch

from dataset import FPS, RATE, tracks, waveform
from experiment8.features import SETS, excerpts, rows
from experiment9.encode import model_for_inference

CACHE = Path("data/experiment10")
WINDOWS = (10, 20, 30, 60)
OUTPUT = Path(__file__).parent / "results"


def contexts(samples, seconds):
    width = seconds * 24000
    padded = np.pad(samples, (0, (-len(samples)) % width + 80))
    return np.lib.stride_tricks.sliding_window_view(padded, width + 80)[::width]


@torch.inference_mode()
def encode(model, samples, seconds):
    groups = {key: contexts(audio, seconds) for key, audio in samples.items()
              if key == "full" or int(key.split("_")[0]) > seconds}
    inputs = np.concatenate(list(groups.values()))
    batch = 60 // seconds
    parts = []
    with torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(inputs), batch):
            x = torch.from_numpy(inputs[i:i+batch]).cuda()
            x = model.feature_extractor(x).transpose(1, 2)
            x = model.feature_projection(x)
            x = x + model.encoder.pos_conv_embed(x)
            for layer in model.encoder.layers:
                x = layer(x)[0]
            assert x.shape[1:] == (seconds * 75, 1024)
            parts.append(x.float().reshape(-1, 15, 1024).mean(1).cpu().numpy())
    frames = np.concatenate(parts)
    assert np.isfinite(frames).all()
    result = {}
    start = 0
    for key, group in groups.items():
        count = len(samples[key]) * FPS // 24000
        result[key] = frames[start:start+count]
        start += len(group) * seconds * FPS
    assert start == len(frames)
    return result


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.enable_math_sdp(False)
    model = model_for_inference()
    model.encoder.layers = model.encoder.layers[:9]
    start = time.monotonic()
    for dataset in (*SETS, "dev"):
        folder = CACHE / dataset
        folder.mkdir(parents=True, exist_ok=True)
        catalog = tracks("dev") if dataset == "dev" else rows(dataset)
        for i, row in enumerate(catalog, 1):
            dest = folder / (row["track"] + ".npz")
            if dest.exists():
                continue
            clips = [("full", waveform(row))] if dataset == "dev" else excerpts(row)
            samples = {key: soxr.resample(x, RATE, 24000) for key, x in clips
                       if key == "full" or int(key.split("_")[0]) > min(WINDOWS)}
            result = {}
            for w in WINDOWS:
                for key, value in encode(model, samples, w).items():
                    result[f"{w}_{key}"] = value
            temp = dest.with_suffix(".tmp.npz")
            np.savez(temp, **result)
            temp.replace(dest)
            if i == 1 or i % 10 == 0:
                print(dataset, i, round(time.monotonic()-start, 1), "seconds")


if __name__ == "__main__":
    run()
