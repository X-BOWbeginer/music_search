"""Build the exact half-second C-L9 index using cached whole-second origins."""
from pathlib import Path
import time

import numpy as np
import soxr
import torch
import torch.nn.functional as F

from dataset import FPS, RATE
from experiment8.features import SETS, excerpts, rows
from experiment9.encode import model_for_inference
from experiment11.encode import OFFSETS, original, shifted
from frame_processing.benchmark import transform
from frame_processing.fit import indices

CACHE = Path("data/experiment13")
OUTPUT = Path(__file__).parent / "results"
BATCH = 8


def parameters():
    with np.load("frame_processing/results/All_fit.npz") as data:
        return {k: torch.from_numpy(data[k][indices("L9")]).cuda() for k in ("mean", "std")}


def integer_sum(dataset, track, stats):
    with np.load(original(dataset, track)) as file:
        base = file["9_full"]
    total = transform(torch.from_numpy(base).cuda(), stats, "z")
    for offset in OFFSETS[5][1:]:
        frames = np.load(shifted(dataset, track, offset))
        assert len(frames) == len(base) - offset
        total[offset:] += transform(torch.from_numpy(frames).cuda(), stats, "z")
    return total


def extra_windows(audio, count):
    signal = soxr.resample(audio, RATE, 24000)
    padded = torch.from_numpy(np.pad(signal, (0, 120080))).cuda()
    # The cached windows start at 0, 1, 2, ... seconds. Add 0.5, 1.5, 2.5, ...
    windows = padded[12000:].unfold(0, 120080, 24000)
    size = len(range(12000, count * 4800, 24000))
    return windows[:size]


def hidden(model, chunks):
    x = model.feature_extractor(chunks).transpose(1, 2)
    x = model.feature_projection(x)
    x = x + model.encoder.pos_conv_embed(x)
    for layer in model.encoder.layers:
        x = layer(x)[0]
    assert x.shape[1:] == (375, 1024)
    return x


def aligned_frames(states, count):
    """Pool complete 200 ms bins on the original absolute clock."""
    for i in range(5):
        # The first complete bin starts 0.1 s (7.5 native frames) after this origin.
        start = i * FPS + 3
        size = (count - start) * 15
        stream = states[i::5].reshape(-1, 1024).float()
        left = stream[7:7+size].reshape(-1, 15, 1024).mean(1)
        right = stream[8:8+size].reshape(-1, 15, 1024).mean(1)
        yield start, (left + right) * 0.5


def build(model, dataset, row, stats):
    total = integer_sum(dataset, row["track"], stats)
    audio = next(excerpts(row))[1]
    assert len(total) == len(audio) * FPS // RATE
    windows = extra_windows(audio, len(total))
    with torch.autocast("cuda", dtype=torch.float16):
        states = torch.cat([hidden(model, batch.contiguous()) for batch in windows.split(BATCH)])
    for start, frames in aligned_frames(states, len(total)):
        total[start:] += transform(frames, stats, "z")
    bank = F.normalize(total, dim=1).cpu().numpy()
    assert np.isfinite(bank).all() and np.allclose(np.linalg.norm(bank, axis=1), 1, atol=2e-6)
    return bank


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.46)
    torch.backends.cuda.enable_math_sdp(False)
    model = model_for_inference()
    model.encoder.layers = model.encoder.layers[:9]
    stats = parameters()
    start = time.monotonic()
    for name in SETS:
        folder = CACHE / name
        folder.mkdir(exist_ok=True, parents=True)
        for i, row in enumerate(rows(name), 1):
            dest = folder / (row["track"] + ".npy")
            if dest.exists():
                continue
            temp = dest.with_suffix(".tmp.npy")
            np.save(temp, build(model, name, row, stats))
            temp.replace(dest)
            if i == 1 or i % 10 == 0:
                print(name, i, "elapsed", round(time.monotonic()-start, 2), "s")


if __name__ == "__main__":
    run()
