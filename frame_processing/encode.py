"""Extract every transformer block before frame normalization."""

import hashlib
import time

import numpy as np

from dataset import FPS, LENGTHS, MANIFEST, RATE, clips, tracks, waveform
from frame_processing import CACHE, CHANNELS, DIM
from frame_search.features import Mert, mert_chunks

QUERY_FRAMES = 3 * sum(LENGTHS) * FPS


def directory():
    return CACHE / hashlib.sha256(MANIFEST.read_bytes()).hexdigest()[:16]


def load(row):
    path = directory() / (row["track"] + ".npy")
    x = np.load(path, mmap_mode="r")
    n = round(float(row["seconds"]) * RATE) * FPS // RATE
    assert x.shape == (n+QUERY_FRAMES, DIM) and x.dtype == np.float32
    return x[:-QUERY_FRAMES], x[-QUERY_FRAMES:]


def run():
    directory().mkdir(parents=True, exist_ok=True)
    model = Mert()
    start = time.perf_counter()
    for i, row in enumerate(tracks("dev") + tracks("test"), 1):
        dest = directory() / (row["track"] + ".npy")
        if dest.exists():
            load(row)
            continue
        audio = waveform(row)
        size = len(audio) * FPS // RATE + QUERY_FRAMES
        temp = dest.with_suffix(".partial.npy")
        out = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(size, DIM))
        pos = 0
        for _, clip in clips(audio, row):
            chunks = mert_chunks(clip)
            remaining = len(clip) * FPS // RATE
            for j in range(0, len(chunks), 12):
                batch = model.encode(chunks[j:j+12].copy(), range(1, 25))
                n = min(remaining, len(batch[1]))
                for layer, frames in batch.items():
                    out[pos:pos+n, (layer-1)*CHANNELS:layer*CHANNELS] = frames[:n]
                pos += n
                remaining -= n
            assert remaining == 0
        assert pos == size and np.isfinite(out).all()
        out.flush()
        del out
        temp.replace(dest)
        if i == 1 or i % 10 == 0:
            print(i, "tracks", round(time.perf_counter()-start, 1), "s")


if __name__ == "__main__":
    run()
