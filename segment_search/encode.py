"""Cache one-second means of raw hidden states for subsequent window pooling."""

import argparse
import hashlib
import time

import numpy as np
import soxr
import torch

from data.model.modeling_MERT import MERTModel
from dataset import MANIFEST, RATE, clips, tracks, waveform
from segment_search import CACHE

LAYERS = (3, 4, 5, 6, 23, 24)
SAMPLE_RATE = 24000
BLOCK = 5 * SAMPLE_RATE


@torch.inference_mode()
def encode(model, clip):
    samples = soxr.resample(clip, RATE, SAMPLE_RATE)
    padded = np.pad(samples, (0, (-len(samples)) % BLOCK + 80))
    windows = np.lib.stride_tricks.sliding_window_view(padded, BLOCK+80)[::BLOCK]
    batches = []
    for i in range(0, len(windows), 12):
        x = torch.from_numpy(windows[i:i+12].copy()).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            states = model(x, output_hidden_states=True).hidden_states
        # Keep the raw scale until pooling the entire requested window.
        means = [states[n].reshape(-1, 75, 1024).mean(1, dtype=torch.float32) for n in LAYERS]
        batches.append(torch.cat(means, dim=1).cpu().numpy())
        del states
    result = np.concatenate(batches)[:len(clip)//RATE]
    if not np.isfinite(result).all():
        raise ValueError("Non-finite MERT feature")
    return result


def run(limit=None):
    CACHE.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    model = MERTModel.from_pretrained("data/model").eval().cuda()
    fingerprint = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    rows = (tracks("dev") + tracks("test"))[:limit]
    for i, row in enumerate(rows, 1):
        dest = CACHE / (row["track"] + ".npz")
        if dest.exists():
            with np.load(dest) as cache:
                if cache["manifest"] == fingerprint and np.array_equal(cache["layers"], LAYERS):
                    continue
        result = {"manifest": fingerprint, "layers": LAYERS}
        for key, clip in clips(waveform(row), row):
            t = time.perf_counter()
            means = encode(model, clip)
            result[key] = means if key == "full" else means.mean(axis=0)
            result[key + "_sec"] = time.perf_counter() - t
        temp = dest.with_suffix(".partial.npz")
        np.savez(temp, **result)
        temp.replace(dest)
        if i % 10 == 0 or i == 1:
            print(i, "/", len(rows), round(time.perf_counter() - start, 1), "seconds")
    print("Peak CUDA MiB", torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    run(**vars(parser.parse_args()))
