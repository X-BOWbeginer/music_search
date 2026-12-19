"""Transpose the existing track cache for efficient sequential layer access."""

from contextlib import ExitStack
import json

import numpy as np

from dataset import tracks
from frame_processing import CHANNELS
from frame_processing.encode import QUERY_FRAMES, directory
from layer_scan import CACHE, LAYERS


def pack(split):
    folder = CACHE / directory().name / split
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "sizes.json"
    if manifest.exists():
        return
    sizes = {}
    with ExitStack() as stack:
        files = [stack.enter_context((folder / f"L{i}.bin").open("wb")) for i in LAYERS]
        for row in tracks(split):
            name = row["track"]
            frames = np.load(directory() / f"{name}.npy")
            assert frames.dtype == np.float32 and frames.shape[1] == len(files)*CHANNELS
            sizes[name] = len(frames) - QUERY_FRAMES
            for file, block in zip(files, np.hsplit(frames, len(files))):
                np.ascontiguousarray(block).tofile(file)
            if len(sizes) % 20 == 0:
                print(split, len(sizes), "recordings")
    partial = folder / "sizes.tmp"
    partial.write_text(json.dumps(sizes))
    partial.replace(manifest)


def read_layer(split, layer):
    folder = CACHE / directory().name / split
    sizes = json.loads((folder / "sizes.json").read_text())
    frames = np.fromfile(folder / f"L{layer}.bin", dtype=np.float32).reshape(-1, CHANNELS)
    bank = {}
    start = 0
    for track, size in sizes.items():
        middle = start + size
        end = middle + QUERY_FRAMES
        bank[track] = frames[start:middle], frames[middle:end]
        start = end
    assert start == len(frames)
    return bank


if __name__ == "__main__":
    for split in ("dev", "test"):
        pack(split)
