"""Summarize paired ranks and uncertainty across SHS works."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent / "results"
KEYS = ["track", "region"]
METRICS = ["recall1", "recall5", "recall10", "mrr"]


def measures(rank):
    ranks = np.asarray(rank)
    return np.column_stack([ranks <= 1, ranks <= 5, ranks <= 10, 1 / ranks])


def restricted_baseline(splits):
    """Subset the archived C-L9 matrix to test works and untouched distractors."""
    output = []
    for side in (1, 2):
        columns = []
        for i in range(60):
            with np.load(f"data/experiment12/SHS/{i:02d}_{side}.npz") as f:
                layer = f["layers"].tolist().index(9)
                columns.append(f["paths"][1, layer, :, 0])
        scores = np.stack(columns, axis=1)
        for _, frame in splits.groupby("test_fold"):
            ids = np.sort(frame.pair.to_numpy())
            gallery = np.r_[ids, np.arange(50, 60)]
            for work in ids:
                for region in range(3):
                    order = np.argsort(-scores[work * 3 + region, gallery], kind="stable")
                    rank = 1 + np.flatnonzero(gallery[order] == work).item()
                    output.append(dict(track=f"{work:02d}_{3-side}", region=region, rank=rank))
    return pd.DataFrame(output)


def compare(fitted, base, size, metrics, intervals):
    matched = fitted.merge(base[KEYS + ["rank"]], on=KEYS, validate="one_to_one",
                           suffixes=("", "_base"))
    assert len(matched) == 300 and (matched.groupby("work").size() == 6).all()
    assert matched.groupby("work").fold.nunique().eq(1).all()
    baseline = measures(matched.rank_base)
    trained = measures(matched["rank"])
    for model, values in [("frozen", baseline), ("out_of_fold", trained)]:
        metrics.append(dict(gallery=size, model=model, queries=len(values),
                            hits=int(values[:, 0].sum()), **dict(zip(METRICS, values.mean(0)))))
    differences = pd.DataFrame(trained - baseline, columns=METRICS)
    per_work = differences.groupby(matched.work).mean().to_numpy()
    rng = np.random.default_rng(42)
    samples = rng.integers(0, len(per_work), (10000, len(per_work)))
    low, high = np.quantile(per_work[samples].mean(axis=1), [0.025, 0.975], axis=0)
    for j, metric in enumerate(METRICS):
        delta = differences[metric]
        intervals.append(dict(gallery=size, metric=metric, delta=delta.mean(),
                              low=low[j], high=high[j], gained=(delta > 0).sum(),
                              lost=(delta < 0).sum()))
    matched.to_csv(ROOT / f"paired_{size}.csv", index=False)


def run():
    df = pd.read_csv(ROOT / "predictions.csv")
    folds = pd.read_csv(ROOT / "splits.csv")
    assert folds.work.nunique() == folds.pair.nunique() == len(folds) == 50
    assert folds.groupby("test_fold").size().eq(10).all()
    out = df[df.fold > 0]
    assert out.work.map(folds.set_index("work").test_fold).equals(out.fold)
    baseline = df[df.fold == 0]
    old = pd.read_csv("experiment12/results/SHS_predictions.csv")
    old = old[(old.method == "C") & (old.layer == 9)]
    assert old.set_index(KEYS)["rank"].sort_index().equals(
        baseline.set_index(KEYS)["rank"].sort_index())
    metrics, intervals = [], []
    compare(out[out.gallery == 60], baseline, 60, metrics, intervals)
    compare(out[out.gallery == 20], restricted_baseline(folds), 20, metrics, intervals)
    inside = measures(df[df.fold == -1]["rank"])
    metrics.append(dict(gallery=60, model="refit_in_sample", queries=len(inside),
                        hits=int(inside[:, 0].sum()), **dict(zip(METRICS, inside.mean(0)))))
    for name, records in [("metrics", metrics), ("paired_intervals", intervals)]:
        frame = pd.DataFrame(records)
        print(frame.to_string(index=False))
        frame.to_csv(ROOT / f"{name}.csv", index=False)
    weights = np.load(ROOT / "weights.npy")
    assert weights.shape == (1024,) and np.all(np.isfinite(weights) & (weights > 0))
    pd.DataFrame({"coordinate": np.arange(len(weights)), "weight": weights}).to_csv(
        ROOT / "weights.csv", index=False)
    print("Weights (min, median, max)", np.quantile(weights, [0, 0.5, 1]))


if __name__ == "__main__":
    run()
