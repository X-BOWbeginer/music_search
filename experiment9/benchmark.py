"""Run the existing paired retrieval protocol with full-context features."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import tracks
from experiment8.benchmark import KEYS, blocks, rank, sides
from experiment8.features import SETS, rows
from experiment8.gpu import align
from experiment9.encode import CACHE, LAYERS
from frame_processing.benchmark import transform
from frame_processing.fit import indices

OUTPUT = Path(__file__).parent / "results"
METHODS = {f"L{i}-z": (i,) for i in LAYERS}
METHODS["Early9+11-z"] = (9, 11)
METHODS["L9-fixed"] = (9,)


def fit():
    params = {}
    for layer in LAYERS:
        parts = []
        for row in tracks("dev"):
            with np.load(CACHE / "dev" / (row["track"] + ".npz")) as data:
                parts.append(data[f"{layer}_full"])
        x = np.concatenate(parts).astype(np.float64)
        mean = x.mean(0).astype(np.float32)
        std = x.std(0).astype(np.float32)
        assert std.min() > 1e-6
        params[layer] = dict(mean=mean, std=std)
        np.savez(OUTPUT / f"L{layer}_fit.npz", **params[layer], n=len(x))
    with np.load("frame_processing/results/All_fit.npz") as stats:
        params["fixed"] = {key: stats[key][indices("L9")] for key in ("mean", "std")}
        assert len(x) == stats["n"]
    return params


def bank_for(dataset, method, stats):
    layers = METHODS[method]
    params = {}
    for i in layers:
        source = stats["fixed" if method == "L9-fixed" else i]
        params[i] = {k: torch.from_numpy(v).cuda() for k, v in source.items()}
    bank = {}
    for row in rows(dataset):
        track = row["track"]
        keys = ["full"] if row.get("role") == "distractor" else KEYS
        with np.load(CACHE / dataset / (track + ".npz")) as data:
            for key in keys:
                parts = [transform(torch.from_numpy(data[f"{i}_{key}"]).cuda(), params[i], "z")
                         for i in layers]
                bank[track, key] = torch.cat(parts, 1).cpu()
    return bank


def score(dataset, method, bank):
    records = []
    for sources, gallery in sides(dataset):
        queries = [(s, key) for s in sources for key in KEYS]
        songs = [(g, "full") for g in gallery]
        scores = np.empty((len(queries), len(songs)))
        for a, q, qa in blocks(queries, bank, 24):
            for b, g, gb in blocks(songs, bank, 12):
                sim = q @ g.T
                if len(METHODS[method]) == 2:
                    sim.mul_(.5)
                scores[a, b] = align(sim, qa, gb)
        records.extend(rank(dataset, method, queries, gallery, scores))
    return pd.DataFrame(records)


if __name__ == "__main__":
    import sys
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    OUTPUT.mkdir(exist_ok=True)
    stats = fit()
    for dataset in sys.argv[1:] or SETS:
        assert dataset in SETS
        for method in METHODS:
            path = OUTPUT / f"{dataset}_{method}.csv"
            if path.exists():
                continue
            table = score(dataset, method, bank_for(dataset, method, stats))
            table.to_csv(path, index=False)
            print(dataset, method, table.groupby("seconds")["rank"].apply(lambda r: (r==1).mean()).round(3).to_dict())
