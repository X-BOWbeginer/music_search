"""Validate SHS100K-A2A work labels and cache each frozen five-second pass."""
import argparse
import csv
import hashlib
import io
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import av
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from music_search.download import DATA
from music_search.encoder import RATE, SAMPLES, audio_windows, encode, load_model

FEATURES = DATA / "l9"


def title(value):
    return re.sub("[^a-z0-9]", "", value.lower())


def catalog():
    covers = pd.read_csv("assets/covers80.csv")
    banned = {title(v.split("/")[0]) for v in covers.name}
    labels = pd.read_parquet(DATA / "qrels.parquet")
    keys = set(labels["corpus-id"])
    assert len(keys) == 2404 and set(labels["query-id"]) == {"q-" + k for k in keys}
    assert (labels.score == 1).all()
    works = defaultdict(set)
    for key in keys:
        works[key.split("__")[0]].add(key)
    links = {(a[2:], b) for a, b in zip(labels["query-id"], labels["corpus-id"])}
    assert links == {(a, b) for group in works.values() for a in group for b in group if a != b}
    metadata = {}
    excluded = set()
    with (DATA / "list").open(encoding="utf-8") as file:
        for work, version, song, artist, url, _ in csv.reader(file, delimiter="\t"):
            key = work + "__" + version
            if key in keys:
                metadata[key] = dict(key=key, work=work, title=song, artist=artist,
                                     video=url.split("=")[-1])
                if title(song) in banned:
                    excluded.add(work)
    assert set(metadata) == keys and len(works) == 116
    for row in metadata.values():
        row["overlap"] = row["work"] in excluded
    return metadata


def decode(blob):
    with av.open(io.BytesIO(blob)) as file:
        stream = file.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=RATE)
        parts = [out.to_ndarray().reshape(-1) for frame in file.decode(stream)
                 for out in resampler.resample(frame)]
        parts.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(None))
    return np.concatenate(parts)


def records(path, metadata):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=3):
        for row in batch.to_pylist():
            key = row["id"]
            if metadata[key]["video"] not in row["audio"]["path"]:
                raise ValueError(f"Unexpected audio key {key}")
            blob = row["audio"]["bytes"]
            yield key, blob


def save(model, key, audio, digest):
    n = len(audio) // SAMPLES
    if n == 0:
        raise ValueError(f"Short recording {key}")
    samples = audio[:n * SAMPLES].reshape(n, 10, -1)
    rms = np.sqrt(np.mean(samples**2, axis=2))
    active = (rms > 0.003).sum(1) >= 8
    raw = encode(model, audio_windows(audio, 5)[:n]).half().cpu().numpy()
    if not np.isfinite(raw).all():
        raise ValueError(f"Non-finite vectors {key}")
    dest = FEATURES / f"{key}.npz"
    temp = dest.with_suffix(".tmp.npz")
    np.savez(temp, frames=raw, active=active, sha256=digest)
    temp.replace(dest)


def run(wait=False):
    started = time.monotonic()
    FEATURES.mkdir(exist_ok=True)
    meta = catalog()
    print("Tracks", len(meta), "passing title filter", sum(not m["overlap"] for m in meta.values()))
    model = load_model()
    seen = set()
    pending = set(range(52))
    while pending:
        ready = [(i, DATA / f"corpus/test-{i:05d}-of-00052.parquet") for i in sorted(pending)]
        ready = [(i, p) for i, p in ready if p.exists()]
        if not ready:
            if not wait:
                raise FileNotFoundError(f"Missing SHS shards {pending}")
            time.sleep(10)
            continue
        for i, path in ready:
            with ThreadPoolExecutor(2) as pool:
                queue = []
                for key, blob in records(path, meta):
                    assert key not in seen
                    seen.add(key)
                    if (FEATURES / f"{key}.npz").exists():
                        continue
                    queue.append((key, pool.submit(decode, blob), hashlib.sha256(blob).hexdigest()))
                    if len(queue) == 3:
                        k, job, digest = queue.pop(0)
                        save(model, k, job.result(), digest)
                for k, job, digest in queue:
                    save(model, k, job.result(), digest)
            pending.remove(i)
            print("Shard", i, "tracks", len(seen), "elapsed", round(time.monotonic() - started, 1))
    assert seen == set(meta)
    for key, row in meta.items():
        with np.load(FEATURES / f"{key}.npz") as f:
            row.update(blocks=len(f["active"]), active=int(f["active"].sum()),
                       sha256=str(f["sha256"]))
    df = pd.DataFrame(meta.values()).sort_values("key")
    df.to_csv(DATA / "tracks.csv", index=False)
    print(df.groupby("overlap").agg({"key": "size", "work": "nunique", "active": "sum"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    run(parser.parse_args().wait)
