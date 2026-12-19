"""Encode full recordings and independent crops at five frames per second."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import time

import numpy as np
import soxr

from dataset import DATA, FPS, LAYERS, RATE, clips, tracks, waveform
from frame_search import RESULTS


def normalize(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def mert_chunks(clip):
    """Prepare five-second contexts with exactly 375 receptive fields each."""
    samples = soxr.resample(clip, RATE, 24000)
    padded = np.pad(samples, (0, (-len(samples)) % 120000 + 80))
    return np.lib.stride_tricks.sliding_window_view(padded, 120080)[::120000]


def cens(audio):
    import librosa
    values = librosa.feature.chroma_cens(
        y=audio, sr=RATE, hop_length=320, win_len_smooth=41, n_chroma=12)
    n = len(audio) * FPS // RATE
    return normalize(values[:, :10*n].reshape(12, n, 10).mean(axis=2).T)


def extract_cens(row):
    path = DATA / "cens" / (row["track"] + ".npz")
    if path.exists():
        return
    features = {}
    for key, clip in clips(waveform(row), row):
        start = time.perf_counter()
        features[key] = cens(clip)
        features[key + "_sec"] = time.perf_counter() - start
    np.savez(path, **features)


class Mert:
    def __init__(self):
        import torch
        from data.model.modeling_MERT import MERTModel
        self.model = MERTModel.from_pretrained("data/model").eval().cuda()
        self.torch = torch

    def encode(self, chunks, layers):
        torch = self.torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            inputs = torch.from_numpy(chunks).cuda()
            states = self.model(inputs, output_hidden_states=True).hidden_states
            return {layer: states[layer].float().reshape(-1, 15, 1024).mean(1).cpu().numpy()
                    for layer in layers}

    def extract(self, row, layers):
        paths = {n: DATA / f"mert{n}" / (row["track"] + ".npz") for n in layers}
        if all(p.exists() for p in paths.values()):
            return
        audio = waveform(row)
        out = {n: {} for n in layers}
        for key, clip in clips(audio, row):
            start = time.perf_counter()
            size = len(clip) * FPS // RATE
            chunks = mert_chunks(clip)
            batches = [self.encode(chunks[i:i+12].copy(), layers)
                       for i in range(0, len(chunks), 12)]
            for n in layers:
                values = normalize(np.concatenate([b[n] for b in batches])[:size])
                if not np.isfinite(values).all() or len(values) != size:
                    raise ValueError((row["track"], key, n))
                out[n][key] = values
                out[n][key + "_sec"] = time.perf_counter() - start
        for n in layers:
            np.savez(paths[n], **out[n])


def run(kind, split, limit):
    rows = tracks(split)[:limit]
    start = time.perf_counter()
    if kind == "cens":
        (DATA / "cens").mkdir(exist_ok=True)
        cens(waveform(rows[0])[:RATE * 5])
        with ProcessPoolExecutor(5) as pool:
            for i, _ in enumerate(pool.map(extract_cens, rows)):
                if i % 5 == 0:
                    print(i + 1, "/", len(rows), round(time.perf_counter() - start, 1))
    else:
        layers = LAYERS if split == "dev" else (int((RESULTS / "layer.txt").read_text()),)
        for layer in layers:
            (DATA / f"mert{layer}").mkdir(exist_ok=True)
        model = Mert()
        for i, row in enumerate(rows):
            model.extract(row, layers)
            if i % 4 == 0:
                print(i + 1, "/", len(rows), round(time.perf_counter() - start, 1))
        print("Peak allocated MiB:", model.torch.cuda.max_memory_allocated() / 2**20)
    print("Finished", kind, split, round(time.perf_counter() - start, 2))


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["cens", "mert"])
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--limit", type=int)
    run(**vars(parser.parse_args()))
