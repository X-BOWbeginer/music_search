"""Run experiment B with selected, random and fused frame representations."""

import argparse
import csv
import time

import numba
import numpy as np
import pandas as pd
import torch

from dataset import tracks
from frame_search import RESULTS
from frame_search.benchmark import FIELDS, load_features, measure_vectors
from frame_search.features import normalize
from frame_search.matching import search
from frame_search.probe_features import CACHE, WIDTH, coordinates, signature
from mert_probe import CHANNELS, RESULTS as PROBE_RESULTS

EXPLORATORY = ("L6.122", "L2.757", "L18.531", "X6")
METHODS = ("S32", "S128", "S512", "R32", "R512", "B+S32", "B+S512",
           "D+S32", "B+D", "B+D+S32", *EXPLORATORY)
CONTROLS = ("S512-raw", "R512-raw")


def subsets(ids):
    """Use development-only rankings except for explicitly exploratory rows."""
    groups = {f"S{n}": slice(0, n) for n in (32, 128, 512)}
    groups.update({f"R{n}": slice(WIDTH, WIDTH+n) for n in (32, 512)})
    table = pd.read_csv(PROBE_RESULTS / "candidates.csv")
    positions = np.flatnonzero(table.holm_p.to_numpy() < .05)
    np.testing.assert_array_equal((table.layer-1)*CHANNELS + table.channel, ids[:len(table)])
    assert len(positions) == 6
    groups["X6"] = positions
    for i in positions:
        layer, channel = divmod(ids[i], CHANNELS)
        groups[f"L{layer+1}.{channel}"] = slice(i, i+1)
    return groups


def fit(dev, key):
    """Fit per-coordinate scales using full development recordings only."""
    total = np.zeros(WIDTH*2)
    square = np.zeros_like(total)
    n = 0
    for row in dev:
        with np.load(CACHE / (row["track"] + ".npz")) as cache:
            assert cache["signature"] == key
            frames = cache["full"].astype(np.float64)
            total += frames.sum(0)
            square += (frames*frames).sum(0)
            n += len(frames)
    mean = total/n
    std = np.sqrt(np.maximum(square/n - mean**2, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32)


def load(rows, key, stats):
    bank = {}
    mean, std = stats
    for row in rows:
        name = row["track"]
        with np.load(CACHE / (name + ".npz")) as cache:
            assert cache["signature"] == key
            bank[name] = {k: (cache[k]-mean)/std for k in cache.files if k != "signature"}
    return bank


def represent(x, indices):
    selected = np.ascontiguousarray(x[:, indices])
    return selected if selected.shape[1] == 1 else normalize(selected)


def vectors(method, raw, references, groups):
    components = method.split("+")
    output = {}
    for track, data in raw.items():
        output[track] = {}
        for key, x in data.items():
            parts = [references[c][track][key] if c in references else represent(x, groups[c])
                     for c in components]
            if len(parts) == 1:
                array = parts[0]
            else:
                array = np.concatenate(parts, axis=1) * np.float32(len(parts)**-.5)
            assert len(array) == len(x) and np.isfinite(array).all()
            output[track][key] = array
    return output


def run(split, raw_control=False):
    numba.set_num_threads(min(4 if raw_control else 8, numba.config.NUMBA_NUM_THREADS))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    ids = coordinates()
    key = signature(ids)
    groups = subsets(ids)
    rows = tracks(split)
    stats = (0, 1) if raw_control else fit(tracks("dev"), key)
    raw = load(rows, key, stats)
    layer = (RESULTS / "layer.txt").read_text().strip()
    references = {} if raw_control else {
        "B": load_features("mert"+layer, rows), "D": load_features("cens", rows)}
    search(np.eye(25, 500, dtype=np.float32), np.array([0, 250, 500]), True)
    torch.ones(4, 4, device="cuda").mm(torch.eye(4, device="cuda")).cpu()
    output = RESULTS / "probe"
    output.mkdir(exist_ok=True)
    if not raw_control:
        np.savez(output / "frame_stats.npz", indices=ids, mean=stats[0], std=stats[1])
    tables = []
    for method in (CONTROLS if raw_control else METHODS):
        if split == "dev" and method in EXPLORATORY:
            continue
        start = time.perf_counter()
        path = output / f"{split}_{method}.csv"
        if not path.exists():
            temp = path.with_suffix(".partial.csv")
            with temp.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(FIELDS)
                features = vectors(method.removesuffix("-raw"), raw, references, groups)
                measure_vectors(method, split, rows, writer, features, {True: method})
                del features
            temp.replace(path)
        df = pd.read_csv(path)
        assert len(df) == (360 if split == "dev" else 2160)
        ranks = df.loc[df.task == "cross", "rank"]
        print(split, method, "hits", (ranks == 1).sum(), "MRR", round((1/ranks).mean(), 4),
              "elapsed", round(time.perf_counter()-start, 1))
        tables.append(df)
    data = pd.concat(tables, ignore_index=True)
    prefix = "raw" if raw_control else "probe"
    data.to_csv(RESULTS / f"{prefix}_{split}_predictions.csv", index=False)
    if split == "dev" and not raw_control:
        dev = data.assign(rr=1/data["rank"]).groupby("method").rr.mean()
        dev.sort_values(ascending=False).to_csv(RESULTS / "probe_selection.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--raw-control", action="store_true")
    run(**vars(parser.parse_args()))
