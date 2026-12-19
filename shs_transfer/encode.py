"""Extract unnormalized MERT features with the experiment 6 context and grid."""

import hashlib
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from dataset import FPS, RATE, clips
from frame_processing import CHANNELS
from frame_processing.encode import QUERY_FRAMES
from frame_search.features import Mert, mert_chunks
from shs_transfer import CACHE, LAYERS, RESULTS


def folder():
    key = hashlib.sha256((RESULTS / "tracks.csv").read_bytes()).hexdigest()[:16]
    return CACHE / "features" / key


def rows():
    return pd.read_csv(RESULTS / "tracks.csv", dtype={"work": str}).to_dict("records")


def extract(model, row):
    audio, rate = sf.read(CACHE / "audio" / (row["key"]+".flac"), dtype="float32")
    assert rate == RATE and hashlib.sha256(audio.tobytes()).hexdigest() == row["sha256"]
    frames = len(audio)*FPS//RATE
    if row["role"] == "query":
        frames += QUERY_FRAMES
    output = np.empty((len(LAYERS), frames, CHANNELS), dtype="float32")
    pos = 0
    for key, clip in clips(audio, row):
        if key != "full" and row["role"] != "query":
            break
        chunks = mert_chunks(clip)
        remaining = len(clip)*FPS//RATE
        for j in range(0, len(chunks), 12):
            batch = model.encode(chunks[j:j+12].copy(), LAYERS)
            n = min(remaining, len(batch[LAYERS[0]]))
            for idx, layer in enumerate(LAYERS):
                output[idx, pos:pos+n] = batch[layer][:n]
            pos += n
            remaining -= n
        assert remaining == 0
    assert pos == frames and np.isfinite(output).all()
    return output


def run():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.55)
    base = folder()
    base.mkdir(parents=True, exist_ok=True)
    model = Mert()
    start = time.perf_counter()
    for i, row in enumerate(rows(), 1):
        dest = base / (row["track"]+".npy")
        if dest.exists():
            continue
        x = extract(model, row)
        temp = dest.with_suffix(".partial.npy")
        np.save(temp, x)
        temp.replace(dest)
        del x
        if i <= 2 or i % 10 == 0:
            print(i, "recordings", round(time.perf_counter()-start, 1), "s")


if __name__ == "__main__":
    run()
