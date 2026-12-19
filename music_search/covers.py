"""Prepare five-second Covers80 queries and the raw views for method C."""
import io
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from music_search.encoder import FPS, audio_windows, encode, load_model, query_batch, waveform

CACHE = Path("data/covers")
SOURCE_RATE = 16000
SAMPLES = SOURCE_RATE * 5
REGIONS = 10


def starts(audio, seed):
    """Sample one active five-second crop wholly inside each temporal stratum."""
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, len(audio), REGIONS + 1, dtype=int)
    result = []
    for left, right in zip(edges, edges[1:]):
        if right - left < SAMPLES:
            raise ValueError("Short recording")
        candidates = rng.integers(left, right - SAMPLES + 1, size=128)
        best, count = candidates[0], -1
        for start in candidates:
            bins = audio[start:start + SAMPLES].reshape(10, -1)
            active = int((np.mean(bins**2, axis=1) > 0.003**2).sum())
            if active > count:
                best, count = start, active
            if count >= 8:
                break
        result.append((int(best), count))
    return result


def load_audio(archive, row):
    name = f"coversongs/covers32k/{row.name}.mp3"
    with archive.extractfile(name) as stream:
        audio, rate = sf.read(io.BytesIO(stream.read()), dtype="float32")
    if rate != SOURCE_RATE or audio.ndim != 1 or len(audio) != round(row.seconds * rate):
        raise ValueError(f"Unexpected input for {row.track}")
    return audio


@torch.inference_mode()
def prepare():
    CACHE.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.27)
    torch.backends.cuda.enable_math_sdp(False)
    model = load_model()
    tracks = pd.read_csv("assets/covers80.csv")
    manifest = []
    start = time.monotonic()
    with tarfile.open("data/covers80.tgz") as archive:
        for i, row in enumerate(tracks.itertuples(index=False)):
            file = CACHE / f"{row.track}.npz"
            if not file.exists():
                audio = load_audio(archive, row)
                crops = starts(audio, [42, i])
                offsets = [offset for offset, _ in crops]
                old = [int(x) - SAMPLES // 2 for x in row.starts.split()]
                assert len(old) == 3 and min(old) >= 0
                clips = [audio[t:t + SAMPLES] for t in offsets + old]
                queries = torch.cat([query_batch(model, clips[j:j+3], SOURCE_RATE)
                                     for j in range(0, len(clips), 3)])
                count = len(audio) * FPS // SOURCE_RATE
                signal = waveform(audio, SOURCE_RATE)
                raw = encode(model, audio_windows(signal, 1), batch=3)
                assert raw.isfinite().all() and queries.isfinite().all()
                temp = file.with_suffix(".tmp.npz")
                np.savez(temp, views=raw.cpu().numpy(), frames=count, offsets=offsets,
                         active=[n for _, n in crops], queries=queries.cpu().numpy())
                temp.replace(file)
            with np.load(file) as cached:
                for region, (t, n) in enumerate(zip(cached["offsets"], cached["active"])):
                    manifest.append(dict(track=row.track, region=region, start_sample=t,
                                         start_seconds=t / SOURCE_RATE, active_bins=n))
            if i % 10 == 9 or i == 0:
                print("Tracks", i+1, "seconds", round(time.monotonic() - start, 1))
    pd.DataFrame(manifest).to_csv("assets/queries.csv", index=False)


if __name__ == "__main__":
    prepare()
