"""Compare single layers under five-origin uniform fusion and one-origin DTW."""
import time

import numpy as np
import soxr
import torch
import torch.nn.functional as F

from dataset import FPS, RATE
from experiment8.benchmark import sides
from experiment8.features import SETS, excerpts, rows
from experiment9.encode import model_for_inference
from experiment11.benchmark import match
from experiment11.encode import WIDTH
from experiment12 import CACHE, LAYERS, PHASES
from frame_processing.encode import directory
from frame_processing.fit import indices
from frame_search.features import mert_chunks

BATCH = 3


def parameters():
    with np.load("frame_processing/results/All_fit.npz") as data:
        assert data["cache"] == directory().name
        return tuple(torch.from_numpy(np.stack([data[key][indices(f"L{i}")] for i in LAYERS]))
                     .cuda()[:, None, :] for key in ("mean", "std"))


def forward(model, chunks):
    x = model.feature_extractor(chunks).transpose(1, 2)
    x = model.feature_projection(x)
    x = x + model.encoder.pos_conv_embed(x)
    frames = []
    for i, layer in enumerate(model.encoder.layers, 1):
        x = layer(x)[0]
        if i in LAYERS:
            assert x.shape[1:] == (375, 1024)
            frames.append(x.float().reshape(-1, 15, 1024).mean(1))
    return torch.stack(frames)


def encode(model, chunks, stats):
    with torch.autocast("cuda", dtype=torch.float16):
        raw = torch.cat([forward(model, part) for part in chunks.split(BATCH)], dim=1)
    mean, std = stats
    return F.normalize((raw - mean) / std, dim=2)


def queries(model, catalog, sources, stats):
    clips = []
    for track in sources:
        for key, audio in excerpts(catalog[track]):
            if key.startswith("5_"):
                clips.append(mert_chunks(audio))
    chunks = torch.from_numpy(np.concatenate(clips)).cuda()
    assert len(chunks) == 3 * len(sources)
    return encode(model, chunks, stats)


def combine(frames, count):
    """Accumulate offsets on the absolute time axis, independently for each layer."""
    total = torch.zeros_like(frames[:, :count])
    cursor = 0
    for offset in PHASES:
        size = count - offset
        total[:, offset:] += frames[:, cursor:cursor+size]
        cursor += ((size + WIDTH - 1) // WIDTH) * WIDTH
    assert cursor == frames.size(1)
    return frames[:, :count], F.normalize(total, dim=2)


def references(model, row, stats):
    audio = next(excerpts(row))[1]
    count = len(audio) * FPS // RATE
    signal = soxr.resample(audio, RATE, 24000)
    padded = torch.from_numpy(np.pad(signal, (0, 120080))).cuda()
    windows = padded.unfold(0, 120080, 24000 // FPS)[:count]
    chunks = torch.cat([windows[p::WIDTH] for p in PHASES])
    return combine(encode(model, chunks, stats), count)


def compare(query, reference):
    # The leading dimension indexes independent searches, one per layer.
    return torch.stack([match(q @ ref.T) for q, ref in zip(query, reference, strict=True)])


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.30)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = model_for_inference()
    model.encoder.layers = model.encoder.layers[:max(LAYERS)]
    assert len(model.encoder.layers) == max(LAYERS)
    stats = parameters()
    start = time.monotonic()
    for name in SETS:
        catalog = {r["track"]: r for r in rows(name)}
        folder = CACHE / name
        folder.mkdir(exist_ok=True, parents=True)
        for sources, gallery in sides(name):
            pending = [t for t in gallery if not (folder / f"{t}.npz").exists()]
            if not pending:
                continue
            query = queries(model, catalog, sources, stats)
            assert torch.isfinite(query).all()
            print(name, "gallery", gallery[0][-1], "query frames", query.shape[1])
            np.save(folder / f"queries_{gallery[0][-1]}.npy", query.cpu().numpy())
            for i, track in enumerate(pending, 1):
                base, fused = references(model, catalog[track], stats)
                scores = torch.stack([compare(query, bank) for bank in (base, fused)])
                values = fused.cpu().numpy()
                paths = scores.cpu().numpy()
                assert np.isfinite(paths).all() and np.isfinite(values).all()
                temp = folder / f"{track}.tmp.npz"
                np.savez(temp, index=values, paths=paths, layers=LAYERS, origins=PHASES,
                         sources=sources)
                temp.replace(folder / f"{track}.npz")
                del base, fused, scores
                if i == 1 or i % 10 == 0 or i == len(pending):
                    print(name, "gallery", track[-1], i, "/", len(pending), "elapsed",
                          round(time.monotonic()-start, 1), "s")


if __name__ == "__main__":
    run()
