"""Hold each excerpt fixed while varying reference context, then test shared windows."""
import argparse

import numpy as np
import pandas as pd
import torch

from dataset import FPS, tracks
from experiment8.benchmark import KEYS, blocks, rank, sides
from experiment8.features import ROOT, SETS, rows
from experiment8.gpu import align
from experiment9.encode import CACHE as WHOLE
from experiment10.encode import CACHE, OUTPUT, WINDOWS
from frame_processing.benchmark import transform
from frame_processing.fit import indices

DURATIONS = (5, *WINDOWS)
EXCERPTS = [k for k in KEYS if k != "full"]
SCORES = CACHE / "scores"


def parameters(window, refit):
    if not refit:
        with np.load("frame_processing/results/All_fit.npz") as stats:
            return {k: torch.from_numpy(stats[k][indices("L9")]).cuda() for k in ("mean", "std")}
    frames = []
    for row in tracks("dev"):
        with np.load(CACHE / "dev" / (row["track"] + ".npz")) as data:
            frames.append(data[f"{window}_full"])
    x = np.concatenate(frames).astype(np.float64)
    assert len(x) == 49136 and x.std(0).min() > 1e-6
    stats = dict(mean=x.mean(0).astype(np.float32), std=x.std(0).astype(np.float32))
    np.savez(OUTPUT / f"fit_{window}.npz", **stats, n=len(x))
    return {k: torch.from_numpy(v).cuda() for k, v in stats.items()}


def load_bank(dataset, window, refit):
    params = parameters(window, refit)
    folder = {5: ROOT / "MERT", 0: WHOLE}.get(window, CACHE)
    prefix = "9" if window in (0, 5) else str(window)
    bank = {}

    def normalize(x):
        assert x.shape[1] == 1024 and np.isfinite(x).all()
        return transform(torch.from_numpy(x).cuda(), params, "z")

    for row in rows(dataset):
        track = row["track"]
        file = dataset + "/" + track + ".npz"
        with np.load(folder / file) as db, np.load(WHOLE / file) as whole:
            song = db[prefix + "_full"]
            assert song.shape == whole["9_full"].shape
            bank[track, "full"] = normalize(song)
            if row.get("role") == "distractor":
                continue
            for key in EXCERPTS:
                duration = int(key.split("_")[0])
                query = whole["9_" + key]
                assert len(query) == duration * FPS
                bank[track, key] = normalize(query)
                if window and duration > window:
                    capped = db[prefix + "_" + key]
                    assert capped.shape == query.shape
                    bank[track, "cap_" + key] = normalize(capped)
    return bank


def similarities(queries, gallery, bank):
    matrix = np.empty((len(queries), len(gallery)), dtype=np.float64)
    for a, q, qa in blocks(queries, bank, 48):
        for b, g, gb in blocks([(s, "full") for s in gallery], bank, 12):
            matrix[a, b] = align(q @ g.T, qa, gb)
    return matrix


def score(dataset, window, refit):
    bank = load_bank(dataset, window, refit)
    records = []
    arrays = {}
    for side, (sources, gallery) in enumerate(sides(dataset)):
        natural = [(s, k) for s in sources for k in EXCERPTS]
        capped = [(s, "cap_" + k) if (s, "cap_" + k) in bank else (s, k) for s, k in natural]
        modes = {"capped": capped} if refit else {"natural": natural, "capped": capped}
        unique = list(dict.fromkeys(q for items in modes.values() for q in items))
        index = {q: i for i, q in enumerate(unique)}
        matrix = similarities(unique, gallery, bank)
        for mode, items in modes.items():
            values = matrix[[index[q] for q in items]]
            arrays[f"{mode}_{side}"] = values
            records.extend(rank(dataset, mode, natural, gallery, values))
    label = "refit" if refit else "fixed"
    stem = f"{dataset}_{window}_{label}"
    np.savez(SCORES / f"{stem}.npz", **arrays)
    result = pd.DataFrame(records).assign(window=window, calibration=label)
    temp = OUTPUT / f"{stem}.tmp"
    result.to_csv(temp, index=False)
    temp.replace(OUTPUT / f"{stem}.csv")
    print(stem, result.assign(hit=result["rank"] == 1).groupby(["method", "seconds"]).hit.mean().round(3).to_dict())


def fuse(dataset):
    records = []
    for side, (sources, gallery) in enumerate(sides(dataset)):
        queries = [(s, k) for s in sources for k in EXCERPTS]
        scores = []
        for window in (5, 10):
            with np.load(SCORES / f"{dataset}_{window}_fixed.npz") as data:
                scores.append(data[f"capped_{side}"])
        records.extend(rank(dataset, "fusion", queries, gallery, np.mean(scores, axis=0)))
    pd.DataFrame(records).assign(window=-1, calibration="fixed").to_csv(
        OUTPUT / f"{dataset}_fusion.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=SETS)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--windows", nargs="+", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    OUTPUT.mkdir(exist_ok=True)
    SCORES.mkdir(exist_ok=True)
    options = WINDOWS if args.refit else (5, *WINDOWS, 0)
    for w in args.windows or options:
        assert w in options
        label = "refit" if args.refit else "fixed"
        if not (OUTPUT / f"{args.dataset}_{w}_{label}.csv").exists():
            score(args.dataset, w, args.refit)
    if not args.refit and not args.windows:
        fuse(args.dataset)
