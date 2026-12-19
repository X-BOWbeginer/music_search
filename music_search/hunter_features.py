"""Prepare CoverHunter inputs from the same decoded audio and frozen crop offsets."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys
import tarfile
import time

import numpy as np
import pandas as pd

from music_search.covers import REGIONS, SAMPLES, SOURCE_RATE, load_audio
from music_search.download import fetch

ROOT = Path("data/coverhunter")
FEATURES = ROOT / "cqt"
SOURCE = ROOT / "source.zip"
WEIGHTS = ROOT / "weights.tar.gz"
REVISION = "8ab82d040f779195ff652afbc624aa3fce2ea6b0"
CODE_HASH = "f6973460694727c91298ef4d9ae6d2eb162311769c52547cad7c03776a5f9f4c"
WEIGHTS_HASH = "d1919252e5e43d251d687ec07cedf9499ff4a4addf1f46d8ba10e8a559fdf9d1"


def setup():
    """Import the pinned upstream Python package straight from the verified ZIP."""
    if not SOURCE.exists():
        url = f"https://codeload.github.com/Liu-Feng-deeplearning/CoverHunter/zip/{REVISION}"
        fetch(url, SOURCE, 69762, CODE_HASH)
    if not WEIGHTS.exists():
        import gdown

        temp = WEIGHTS.with_suffix(".part")
        gdown.download(id="1rDZ9CDInpxQUvXRLv87mr-hfDfnV7Y-j", output=str(temp),
                       use_cookies=False)
        verify(temp, WEIGHTS_HASH)
        temp.replace(WEIGHTS)
    verify(SOURCE, CODE_HASH)
    verify(WEIGHTS, WEIGHTS_HASH)
    package = str(SOURCE.resolve() / f"CoverHunter-{REVISION}")
    if package not in sys.path:
        sys.path.insert(0, package)
    from src.cqt import PyCqt

    return PyCqt(SOURCE_RATE, 0.04)


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum failure for {path}")


def transform(extractor, audio):
    audio = audio / max(0.001, np.abs(audio).max()) * 0.999
    return extractor.compute_cqt(signal_float=audio, feat_dim_first=False)


def save_features(extractor, audio, offsets, path):
    if offsets.min() < 0 or offsets.max() + SAMPLES > len(audio):
        raise ValueError(f"Invalid query offsets for {path}")
    # Crop the waveform before the CQT so that no surrounding samples enter the query.
    queries = np.stack([transform(extractor, audio[t:t + SAMPLES]) for t in offsets])
    full = transform(extractor, audio)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, queries=queries, full=full, offsets=offsets)
    temp.replace(path)


def prepare():
    started = time.monotonic()
    extractor = setup()
    FEATURES.mkdir(parents=True, exist_ok=True)
    tracks = pd.read_csv("assets/covers80.csv")
    manifest = pd.read_csv("assets/queries.csv")
    offsets = manifest.pivot(index="track", columns="region", values="start_sample")
    assert list(offsets.columns) == list(range(REGIONS)) and not offsets.isna().any().any()
    assert sorted(tracks.track) == list(offsets.index)
    with tarfile.open("data/covers80.tgz") as archive, ThreadPoolExecutor(5) as pool:
        jobs = []
        for i, row in enumerate(tracks.itertuples(index=False), 1):
            path = FEATURES / f"{row.track}.npz"
            starts = offsets.loc[row.track].to_numpy()
            if path.exists():
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved["offsets"], starts)
            else:
                audio = load_audio(archive, row)
                jobs.append(pool.submit(save_features, extractor, audio, starts, path))
            if i % 10 == 0 or i == len(tracks):
                for job in jobs:
                    job.result()
                jobs.clear()
                print("CQT tracks", i, "seconds", round(time.monotonic() - started, 1))


if __name__ == "__main__":
    prepare()
