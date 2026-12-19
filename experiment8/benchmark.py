"""Score paired galleries. The same protocol is used in both datasets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numba import njit, prange, set_num_threads
from torch.nn.functional import normalize

from experiment8.features import ROOT, SETS, rows
from frame_search.matching import dtw
from frame_processing.benchmark import transform
from frame_processing.fit import indices
from segment_search.heads import load_head

RESULTS = Path(__file__).parent / "results"
KEYS = [f"{t}_{r}" for t in (5, 10, 20) for r in range(3)] + ["30_1", "60_1", "full"]
DTW = ("L9-z", "Early9+11-z")
VECTORS = ("MERIT", "CoverHunter", "VINet", "MIREX")
REPEAT = tuple(m + "-repeat" for m in VECTORS[1:])


def rank(dataset, method, queries, gallery, matrix):
    assert matrix.shape == (len(queries), 60) and np.isfinite(matrix).all()
    output = []
    for (track, key), scores in zip(queries, matrix):
        target = track[:-1] + gallery[0][-1]
        index = gallery.index(target)
        order = np.argsort(-scores, kind="stable")
        seconds, region = key.split("_") if key != "full" else (0, -1)
        output.append(dict(dataset=dataset, method=method, track=track, seconds=int(seconds),
                           region=int(region), target=target, rank=order.tolist().index(index)+1,
                           winner=gallery[order[0]], score=scores[order[0]], target_score=scores[index]))
    return output


def sides(dataset):
    catalog = rows(dataset)
    for side in "12":
        gallery = [r["track"] for r in catalog if r["track"].endswith(side)]
        sources = [r["track"] for r in catalog if not r["track"].endswith(side)
                   and r.get("role") != "distractor"]
        yield sources, gallery


@torch.inference_mode()
def vectors(dataset, method):
    merit = method == "MERIT"
    folder = ROOT / "MERT" if merit else ROOT / "gpu" / method
    heads = [load_head(h) for h in ("mel", "rhy")] if merit else []
    bank = {}
    for row in rows(dataset):
        track = row["track"]
        with np.load(folder / dataset / (track + ".npz")) as data:
            for key in KEYS:
                if key not in data.files:
                    continue
                x = data[key]
                if merit:
                    inputs = torch.from_numpy(x[None])
                    x = normalize(torch.cat([normalize(h(inputs)) for h in heads], dim=1)).numpy()
                assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4)
                bank[track, key] = x
    records = []
    for sources, gallery in sides(dataset):
        queries = [(s, k) for s in sources for k in KEYS]
        scores = np.array([[(bank[q] @ bank[g, "full"].T).max() for g in gallery] for q in queries])
        records.extend(rank(dataset, method, queries, gallery, scores))
    return records


@njit(parallel=True, cache=True)
def compare(sim, a, b):
    n = len(b) - 1
    scores = np.empty((len(a)-1, n))
    for k in prange(scores.size):
        i, j = k // n, k % n
        x = sim[a[i]:a[i+1], b[j]:b[j+1]]
        if x.shape[0] > x.shape[1]:
            scores[i, j] = dtw(x.T.copy())[0]
        else:
            scores[i, j] = dtw(x)[0]
    return scores


def blocks(keys, bank, size):
    for start in range(0, len(keys), size):
        values = [bank[k] for k in keys[start:start+size]]
        yield slice(start, start + size), torch.cat(values).cuda(), np.cumsum([0] + list(map(len, values)))


def temporal(dataset):
    from experiment8.gpu import align
    with np.load("frame_processing/results/All_fit.npz") as stats:
        params = {layer: {k: torch.from_numpy(stats[k][indices(f"L{layer}")]).cuda()
                          for k in ("mean", "std")} for layer in (9, 11)}
    bank = {}
    for row in rows(dataset):
        track = row["track"]
        with np.load(ROOT / "MERT" / dataset / (track + ".npz")) as data:
            for key in KEYS:
                if f"9_{key}" in data.files:
                    parts = [transform(torch.from_numpy(data[f"{layer}_{key}"]).cuda(), p, "z")
                             for layer, p in params.items()]
                    bank[track, key] = torch.cat(parts, dim=1).cpu()
    records = []
    for sources, gallery in sides(dataset):
        queries = [(s, k) for s in sources for k in KEYS]
        songs = [(g, "full") for g in gallery]
        scores = np.empty((2, len(queries), len(gallery)))
        for a, q, qa in blocks(queries, bank, 12):
            for b, g, gb in blocks(songs, bank, 6):
                sim = q[:, :1024] @ g[:, :1024].T
                scores[0, a, b] = align(sim, qa, gb)
                sim.addmm_(q[:, 1024:], g[:, 1024:].T).mul_(.5)
                scores[1, a, b] = align(sim, qa, gb)
            if a.start % 120 == 0:
                print(dataset, gallery[0], a.start, len(queries))
        for method, matrix in zip(DTW, scores):
            records.extend(rank(dataset, method, queries, gallery, matrix))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=SETS)
    parser.add_argument("mode", choices=["vectors", "dtw", "repeat"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    set_num_threads(6)
    RESULTS.mkdir(exist_ok=True)
    if args.mode == "dtw":
        records = temporal(args.dataset)
    else:
        methods = REPEAT if args.mode == "repeat" else VECTORS
        records = [r for m in methods for r in vectors(args.dataset, m)]
        if args.mode == "repeat":
            records = [r for r in records if r["seconds"]]
    pd.DataFrame(records).to_csv(RESULTS / f"{args.dataset}_{args.mode}.csv", index=False)
