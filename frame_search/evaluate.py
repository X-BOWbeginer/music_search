"""Validate trial coverage, compute retrieval metrics and bootstrap by song pair."""

import numpy as np
import pandas as pd

from dataset import DATA, FPS, LENGTHS, MANIFEST, tracks
from frame_search import RESULTS


def validate(frame):
    meta = pd.read_csv(MANIFEST).set_index("track")
    test = meta[meta.split == "test"]
    assert len(test) == 120 and len(meta) == 160 and meta.index.is_unique
    assert meta.groupby(meta.index.str[:2]).split.nunique().max() == 1
    assert len(frame) == 8640 and frame.notna().all().all()
    cases = ["task", "track", "region", "seconds"]
    assert not frame.duplicated(cases + ["method"]).any()
    assert set(frame.track) == set(test.index) and set(frame.method) == set("ABCD")
    assert set(frame.seconds) == set(LENGTHS) and set(frame.region) == {0, 1, 2}
    assert set(frame.task) == {"same", "cross"}
    assert frame.groupby(cases).query_start.nunique().max() == 1
    assert frame["rank"].between(1, 60).all()
    assert ((frame["rank"] == 1) == (frame.target == frame.winner)).all()
    assert ((frame.track == frame.target) == (frame.task == "same")).all()
    assert (frame.track.str[:2] == frame.target.str[:2]).all()
    assert (frame.target.str[-1] == frame.winner.str[-1]).all()
    assert (frame.score >= frame.target_score).all()
    for start, end, track in [("start", "end", "winner"), ("target_start", "target_end", "target")]:
        assert (frame[start] >= 0).all() and (frame[start] < frame[end]).all()
        assert (frame[end] <= frame[track].map(test.seconds)).all()
    assert (frame.query_start >= 0).all()
    assert ((frame.query_start + frame.seconds) <= frame.track.map(test.seconds)).all()


def bootstrap(frame, filename):
    rng = np.random.default_rng(42)
    sample = rng.integers(0, 60, size=(10000, 60))
    results = []
    for metric in ("r1", "r5", "rr"):
        means = frame.groupby(["pair", "method"])[metric].mean().unstack()
        for contrast in ("A", "B", "C", "D", "B-A", "D-C", "A-C", "B-D"):
            values = means[contrast[0]].to_numpy().copy()
            if len(contrast) > 1:
                values -= means[contrast[2]].to_numpy()
            lo, hi = np.quantile(values[sample].mean(axis=1), [0.025, 0.975])
            results.append([metric, contrast, values.mean(), lo, hi])
    pd.DataFrame(results, columns=["metric", "method", "mean", "lo", "hi"]).to_csv(
        RESULTS / filename, index=False)


def summarize(frame):
    frame["pair"] = frame.track.str[:2]
    frame["rr"] = 1 / frame["rank"]
    for k in (1, 5, 10):
        frame[f"r{k}"] = (frame["rank"] <= k).astype(float)
    frame["error"] = (frame.target_start - frame.query_start).abs()
    frame["hit1s"] = ((frame.error <= 1) & (frame["rank"] == 1)).astype(float)
    right = frame.query_start + frame.seconds
    intersection = (np.minimum(frame.target_end, right) -
                    np.maximum(frame.target_start, frame.query_start)).clip(lower=0)
    frame["iou"] = intersection / (np.maximum(frame.target_end, right) -
                                   np.minimum(frame.target_start, frame.query_start))
    cross = frame.task == "cross"
    frame.loc[cross, ["error", "hit1s", "iou"]] = np.nan
    bootstrap(frame[cross], "cross_intervals.csv")
    for length in LENGTHS:
        bootstrap(frame[cross & (frame.seconds == length)], f"cross_intervals_{length}s.csv")
    frame[cross].groupby(["pair", "method"])[["r1", "r5", "rr"]].mean().to_csv(
        RESULTS / "cross_by_song.csv")
    grouped = pd.concat([frame, frame.assign(seconds=0)]).groupby(["task", "method", "seconds"])
    summary = grouped.agg(n=("rr", "size"), recall1=("r1", "mean"), recall5=("r5", "mean"),
                          recall10=("r10", "mean"), mrr=("rr", "mean"),
                          median_rank=("rank", "median"), mean_ms=("ms", "mean"),
                          p95_ms=("ms", lambda x: x.quantile(0.95)),
                          mae_s=("error", "mean"), median_s=("error", "median"),
                          joint_1s=("hit1s", "mean"), iou=("iou", "mean"))
    summary.to_csv(RESULTS / "metrics.csv")
    print(summary.round(4).to_string())


def feature_stats():
    layer = (RESULTS / "layer.txt").read_text().strip()
    stats = []
    for kind, dim in [(f"mert{layer}", 1024), ("cens", 12)]:
        for row in tracks("test"):
            with np.load(DATA / kind / (row["track"] + ".npz")) as features:
                for key in features.files:
                    if key.endswith("_sec"):
                        continue
                    x = features[key]
                    duration = float(row["seconds"]) if key == "full" else int(key.split("_")[0])
                    assert np.isfinite(x).all() and x.shape == (int(duration*FPS), dim)
                    stats.append([kind, row["track"], key, 0 if key == "full" else duration,
                                  x.nbytes, float(features[key + "_sec"])])
    df = pd.DataFrame(stats, columns=["feature", "track", "clip", "length", "bytes", "extract_s"])
    df.to_csv(RESULTS / "feature_times.csv", index=False)
    print(df.groupby(["feature", "length"]).agg(
        mib=("bytes", lambda x: x.sum()/2**20), seconds=("extract_s", "sum"),
        median_s=("extract_s", "median")))


if __name__ == "__main__":
    predictions = pd.read_csv(RESULTS / "test_predictions.csv")
    validate(predictions)
    summarize(predictions)
    feature_stats()
