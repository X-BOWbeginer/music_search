"""Compare eight cross-covariance directions against eight principal components."""

import argparse

import numpy as np
import pandas as pd

from mert_probe import RESULTS, SEED
from mert_probe.analyze import holm, permutation_test
from mert_probe.representations import rank_metrics, read, rho, track_scores, unit

DIM = 8


def fit(a, b, dim=DIM):
    """Compute the leading eigenspaces in the span of the development tracks."""
    mean = np.vstack([a, b]).mean(0)
    x, y = a - mean, b - mean
    basis, _ = np.linalg.qr(np.vstack([x, y]).T)
    x, y = x @ basis, y @ basis
    cross = x.T @ y + y.T @ x
    pooled = x.T @ x + y.T @ y
    out = {"center": mean}
    for name, matrix in [("paired", cross), ("pca", pooled)]:
        _, vec = np.linalg.eigh(matrix)
        out[name] = basis @ vec[:, -dim:][:, ::-1]
    return out


def train():
    sides = read("dev")
    with np.load(RESULTS / "selection.npz") as choices:
        for task in ("track", "clip"):
            layer = int(choices[task + "_layer"])
            a, b = [s["tracks"][:, layer-1].astype(float) for s in sides]
            np.savez(RESULTS / f"{task}_basis.npz", layer=layer, **fit(a, b))


def project(x, basis, method):
    features = x[..., int(basis["layer"])-1, :]
    if method == "raw":
        return features
    features = features - basis["center"]
    if method == "centered":
        return features
    return features @ basis[method]


def clips(sides, transform):
    scores = []
    for src, dst in (sides, sides[::-1]):
        q = unit(transform(src["query"]))
        scores.append(np.stack([(q @ unit(transform(track)).T).max(1)
                                for track in dst["windows"]], axis=1))
    truth = np.tile(np.repeat(np.arange(len(sides[0]["ids"])), 3), 2)
    return rank_metrics(np.vstack(scores), truth)


def evaluate():
    sides = read("test")
    rows, correlations = [], []
    with np.load(RESULTS / "selection.npz") as chosen:
        ids = chosen["indices"]
        mean, scale = chosen["mean"][ids], chosen["scale"][ids]

    def sparse(x):
        return (x.reshape(len(x), -1)[:, ids] - mean) / scale

    for task in ("track", "clip"):
        with np.load(RESULTS / f"{task}_basis.npz") as f:
            basis = dict(f)
        n = len(sides[0]["ids"])
        count = 1 if task == "track" else 3
        tracks = [name for side in sides for name in side["ids"]]
        outcomes = dict(track=np.repeat(tracks, count), region=np.tile(range(count), 2*n))
        samples = np.random.default_rng(SEED).integers(0, n, (10000, n))
        for name in ("raw", "centered", "pca", "paired", "selected_32"):
            def transform(x):
                return sparse(x) if name == "selected_32" else project(x, basis, name)

            a, b = [transform(s["tracks"]) for s in sides]
            if name in ("pca", "paired"):
                p, _ = permutation_test(a, b)
                for i, score in enumerate(rho(a, b)):
                    correlations.append([task, name, i+1, score, p[i]])
            summary, rank = track_scores(a, b) if task == "track" else clips(sides, transform)
            outcomes[name] = rank
            pair_hits = (rank == 1).reshape(2, n, count).mean((0, 2))
            lo, hi = np.quantile(pair_hits[samples].mean(1), [.025, .975])
            rows.append(dict(task=task, method=name, dim=a.shape[1], low=lo, high=hi, **summary))
        pd.DataFrame(outcomes).to_csv(RESULTS / f"{task}_ranks.csv", index=False)
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    table.to_csv(RESULTS / "directions.csv", index=False)
    scores = pd.DataFrame(correlations, columns=["basis", "method", "direction", "test_rho", "p"])
    scores["holm_p"] = holm(scores.p)
    scores.to_csv(RESULTS / "direction_correlations.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    if parser.parse_args().split == "dev":
        train()
    else:
        evaluate()
