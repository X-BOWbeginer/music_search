"""Select the MERT layer using held-out pairs and evaluate both search tasks."""

import argparse
import csv
import time

import numpy as np
import numba
import pandas as pd
import psutil
import torch

from dataset import DATA, FPS, LAYERS, LENGTHS, RATE, tracks
from frame_search import RESULTS
from frame_search.matching import search

FIELDS = ("feature method task track region seconds query_start target rank "
          "winner score start end target_score target_start target_end ms shared_ms").split()


def similarity(query, gallery):
    """Use a Gaussian similarity for scalar z-scores, cosine for unit vectors."""
    if query.shape[1] == 1:
        return (query - gallery.T).square_().mul_(-0.5).exp_()
    return query @ gallery.T


def load_features(feature, rows):
    features = {}
    for row in rows:
        track = row["track"]
        with np.load(DATA / feature / f"{track}.npz") as cache:
            features[track] = dict(cache)
    return features


def measure(feature, split, rows, writer):
    features = load_features(feature, rows)
    methods = "CD" if feature == "cens" else "AB"
    measure_vectors(feature, split, rows, writer, features, {False: methods[0], True: methods[1]})


def measure_vectors(feature, split, rows, writer, features, methods):
    for side in ("1", "2"):
        ids = [r["track"] for r in rows if r["track"].endswith(side)]
        full = [features[t]["full"] for t in ids]
        offsets = np.cumsum([0] + [len(x) for x in full])
        gallery = torch.from_numpy(np.concatenate(full)).cuda()
        for row in rows:
            track = row["track"]
            task = "same" if track.endswith(side) else "cross"
            if task == "same" and split == "dev":
                continue
            target = ids.index(track[:-1] + side)
            for region, center in enumerate(row["starts"].split()):
                for length in LENGTHS:
                    key = f"{length}_{region}"
                    clip = features[track][key]
                    start = int(center) / RATE - length / 2
                    assert len(clip) == FPS * length and offsets[1:].size == len(ids)
                    t0 = time.perf_counter()
                    query = torch.from_numpy(clip).cuda()
                    sim = similarity(query, gallery).cpu().numpy()
                    shared = time.perf_counter() - t0
                    for warp, method in methods.items():
                        t0 = time.perf_counter()
                        scores = search(sim, offsets, warp)
                        elapsed = (time.perf_counter() - t0 + shared) * 1000
                        order = np.argsort(-scores[:, 0], kind="stable")
                        rank = order.tolist().index(target) + 1
                        best = order[0]
                        writer.writerow([feature, method, task, track, region, length,
                                         start, ids[target], rank, ids[best], scores[best, 0],
                                         *(scores[best, 1:] / FPS), scores[target, 0],
                                         *(scores[target, 1:] / FPS), elapsed, shared * 1000])
            if len(methods) > 1 and int(track[:2]) % 10 == 0:
                print(feature, side, track, time.strftime("%H:%M:%S"))
        del gallery


def run(split, smoke=False):
    RESULTS.mkdir(exist_ok=True)
    numba.set_num_threads(min(8, numba.config.NUMBA_NUM_THREADS))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = tracks(split)
    if smoke:
        rows = rows[:6]
    for warp in (False, True):
        search(np.eye(25, 500, dtype=np.float32), np.array([0, 250, 500]), warp)
    torch.ones(4, 4, device="cuda").mm(torch.eye(4, device="cuda")).cpu()
    if split == "dev":
        features = [f"mert{i}" for i in LAYERS]
    else:
        features = ["mert" + (RESULTS / "layer.txt").read_text().strip(), "cens"]
    if smoke:
        features = ["mert6", "cens"]
    name = "smoke" if smoke else split
    path = RESULTS / f"{name}_predictions.csv"
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        for feature in features:
            measure(feature, split, rows, writer)
            file.flush()
    df = pd.read_csv(path)
    df["rr"] = 1 / df["rank"]
    print(df.groupby(["feature", "method", "task"]).agg(
        mrr=("rr", "mean"), ms=("ms", "mean"), n=("rr", "size")))
    if split == "dev" and not smoke:
        metrics = df.groupby(["feature", "method"]).rr.mean().unstack()
        metrics["mean_mrr"] = metrics.mean(axis=1)
        metrics.to_csv(RESULTS / "selection.csv")
        best = metrics.mean_mrr.idxmax().removeprefix("mert")
        (RESULTS / "layer.txt").write_text(best)
        print("Selected layer", best)
    stats = dict(peak_rss_mib=psutil.Process().memory_info().peak_wset / 2**20,
                 peak_torch_mib=torch.cuda.max_memory_allocated() / 2**20)
    print(stats)
    pd.Series(stats).to_csv(RESULTS / f"{name}_memory.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--smoke", action="store_true")
    run(**vars(parser.parse_args()))
