"""Encode independent raw windows and retain layer vectors for the 10 s probe."""

import argparse
import hashlib
import time

import numpy as np
import soxr
import torch
import torch.nn.functional as F

from data.model.modeling_MERT import MERTModel
from dataset import MANIFEST, RATE, clips, tracks, waveform
from multi_search import OVERLAPS, WIDTH, WIDTHS, cache_dir, starts
from segment_search.heads import load_head

LAYERS = (3, 4, 5, 6, 23)
BATCH = {2.5: 28, 5: 14, 10: 6}


def windows(audio, width=WIDTH):
    for i in starts(len(audio), max(OVERLAPS), width):
        yield soxr.resample(audio[i:i+round(width*RATE)], RATE, 24000)


@torch.inference_mode()
def layer_means(batch, model, layers):
    x = torch.from_numpy(np.stack(batch)).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        states = model(x, output_hidden_states=True).hidden_states
    return torch.stack([states[layer].mean(1, dtype=torch.float32) for layer in layers], dim=1)


@torch.inference_mode()
def embed(batch, model, heads, width):
    keep_all = width == 10
    means = layer_means(batch, model, range(1, 25) if keep_all else LAYERS)
    raw = (means[:, [n-1 for n in LAYERS]] if keep_all else means).flatten(1)
    vectors = [F.normalize(head(raw)) for head in heads]
    return (torch.cat(vectors, dim=1) * (0.5**0.5)).cpu().numpy(), means.cpu().numpy() if keep_all else None


def run(limit=None, width=WIDTH):
    cache = cache_dir(width)
    cache.mkdir(parents=True, exist_ok=True)
    rows = (tracks("dev") + tracks("test"))[:limit]
    signature = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    model = MERTModel.from_pretrained("data/model").eval().cuda()
    heads = [load_head(name).cuda() for name in ("mel", "rhy")]
    start = time.perf_counter()
    for i, row in enumerate(rows, 1):
        dest = cache / (row["track"] + ".npz")
        if dest.exists():
            with np.load(dest) as stored:
                if stored["manifest"] == signature and stored["width"] == width:
                    continue
        pending, parts, sizes = [], [], {}
        for key, clip in clips(waveform(row), row):
            if len(clip) < width * RATE:
                continue
            sizes[key] = len(starts(len(clip), max(OVERLAPS), width))
            for segment in windows(clip, width):
                pending.append(segment)
                if len(pending) == BATCH[width]:
                    parts.append(embed(pending, model, heads, width))
                    pending = []
        if pending:
            parts.append(embed(pending, model, heads, width))
        x = np.concatenate([p[0] for p in parts])
        assert x.shape == (sum(sizes.values()), 256) and np.isfinite(x).all()
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        data = dict(zip(sizes, np.split(x, np.cumsum(list(sizes.values()))[:-1]), strict=True))
        temp = dest.with_suffix(".partial.npz")
        if width == 10:
            layers = np.concatenate([p[1] for p in parts])
            assert np.isfinite(layers).all()
            data["layers"] = layers[:sizes["full"]]
            data["query_layers"] = layers[sizes["full"]:]
        np.savez(temp, **data, manifest=signature, width=width)
        temp.replace(dest)
        if i == 1 or i % 5 == 0:
            print(i, "/", len(rows), round(time.perf_counter()-start, 1), "seconds",
                  round(torch.cuda.max_memory_allocated()/2**20), "MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--width", type=float, choices=WIDTHS, default=WIDTH)
    run(**vars(parser.parse_args()))
