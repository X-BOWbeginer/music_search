"""Search the Covers80 catalog with a five-second crop of a local audio file."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from music_search.covers import CACHE
from music_search.encoder import FPS, SECONDS, fuse, load_model, query_batch, standardize
from music_search.metric import reweight
from music_search.cpu import dtw


def settings(method):
    if method == "selected":
        metadata = json.loads(Path("models/selection.json").read_text(encoding="utf8"))
        method = metadata["selected"]
    path = Path("assets/covers_dev.npz") if method == "C-L9" else Path("models") / f"{method}.npz"
    with np.load(path) as data:
        stats = tuple(torch.from_numpy(data[k]) for k in ("mean", "std"))
        weights = torch.from_numpy(data["weights"]) if "weights" in data else None
    return stats, weights


def index(stats, weights):
    """Cache a single fused sequence per recording for this exact set of parameters."""
    digest = hashlib.sha256(Path("assets/covers80.csv").read_bytes())
    for param in (*stats, weights):
        if param is not None:
            digest.update(param.numpy().tobytes())
    folder = Path("data/index") / digest.hexdigest()[:16]
    folder.mkdir(exist_ok=True, parents=True)
    tracks = pd.read_csv("assets/covers80.csv")
    for row in tracks.itertuples(index=False):
        file = folder / f"{row.track}.npy"
        if not file.exists():
            with np.load(CACHE / file.with_suffix(".npz").name) as data:
                r = fuse(torch.from_numpy(data["views"]), int(data["frames"]), stats)
            if weights is not None:
                r = reweight(r, weights)
            temp = file.with_suffix(".tmp.npy")
            np.save(temp, r.numpy())
            temp.replace(file)
        yield row.name, np.load(file, mmap_mode="r")


def read_clip(path, start):
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        begin = round(start * rate)
        if begin < 0 or begin + SECONDS * rate > len(stream):
            raise ValueError("The selected excerpt must contain five seconds of audio")
        # Decode the MP3 prefix in one call to preserve the bit reservoir.
        if stream.format != "MP3":
            stream.seek(begin)
            begin = 0
        clip = stream.read(begin + SECONDS * rate, dtype="float32", always_2d=True)
        audio = clip[begin:].mean(axis=1)
    return audio, rate


def search_audio(path, start, method):
    torch.set_num_threads(2)
    audio, rate = read_clip(path, start)
    stats, weights = settings(method)
    query = standardize(query_batch(load_model(), [audio], rate)[0].cpu(), stats)
    if weights is not None:
        query = reweight(query, weights)
    results = []
    for name, frames in index(stats, weights):
        score, begin, end = dtw(query.numpy() @ frames.T)
        results.append(dict(name=name, score=score, start=begin/FPS, end=end/FPS))
    return sorted(results, key=lambda r: -r["score"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--method", choices=["C-L9", "selected", "triplet", "contrastive",
                                             "residual", "rank_filtered", "rank_all"], default="C-L9")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    matches = search_audio(args.audio, args.start, args.method)
    print(pd.DataFrame(matches[:args.top]).to_string(index=False))
