"""Audit both galleries and summarize fixed, matched and swept segment lengths."""

import json

import numpy as np
import pandas as pd

from dataset import MANIFEST
from frame_search import RESULTS as FRAME_RESULTS
from frame_search.evaluate import validate as validate_frames
from segment_search import RESULTS, WINDOWS

KEYS = ["task", "track", "region", "seconds"]
METHODS = "EFGHIJ"


def validate(frame, previous):
    validate_frames(previous)
    test = pd.read_csv(MANIFEST).set_index("track").query("split == 'test'")
    reference = previous[previous.method == "A"].set_index(KEYS)
    assert len(frame) == len(reference) * len(METHODS) * len(WINDOWS)
    assert set(frame.method) == set(METHODS) and set(frame.window) == set(WINDOWS)
    assert not frame.duplicated(KEYS + ["method", "window"]).any()
    assert frame.notna().all().all() and frame["rank"].between(1, 60).all()
    assert (frame.target.str[-1] == frame.winner.str[-1]).all()
    assert ((frame["rank"] == 1) == (frame.target == frame.winner)).all()
    assert (frame.score >= frame.target_score).all() and (frame.score.abs() <= 1.00001).all()
    joined = frame.join(reference[["query_start", "target"]], on=KEYS, rsuffix="_old")
    assert (joined.target == joined.target_old).all()
    assert (joined.query_start == joined.query_start_old).all()
    for prefix, track in [("", "winner"), ("target_", "target")]:
        start, end = frame[prefix + "start"], frame[prefix + "end"]
        assert (start >= 0).all() and (end-start == frame.window).all()
        assert (end <= frame[track].map(test.seconds)).all()


def metrics(df):
    df = df.copy()
    df["pair"] = df.track.str[:2]
    df["mrr"] = 1 / df["rank"]
    for k in (1, 5, 10):
        df[f"r{k}"] = (df["rank"] <= k).astype(float)
    df["error"] = (df.target_start - df.query_start).abs()
    mid = (df.target_start + df.target_end - 2*df.query_start - df.seconds).abs()/2
    df["center_1s"] = (df.r1.eq(1) & (mid <= 1)).astype(float)
    right = df.query_start + df.seconds
    overlap = (np.minimum(right, df.target_end) - np.maximum(df.query_start, df.target_start)).clip(lower=0)
    df["iou"] = overlap / (np.maximum(right, df.target_end) - np.minimum(df.query_start, df.target_start))
    df["joint_1s"] = (df.r1.eq(1) & (df.error <= 1)).astype(float)
    df.loc[df.task == "cross", ["error", "center_1s", "joint_1s", "iou"]] = np.nan
    return df


def summarize(frame, columns):
    return frame.groupby(columns).agg(
        n=("r1", "size"), hits=("r1", "sum"), recall1=("r1", "mean"),
        recall5=("r5", "mean"), recall10=("r10", "mean"), mrr=("mrr", "mean"),
        median_rank=("rank", "median"), start_mae=("error", "mean"),
        median_error=("error", "median"), joint_1s=("joint_1s", "mean"),
        center_1s=("center_1s", "mean"), iou=("iou", "mean"))


def intervals(frame, label):
    cross = frame[frame.task == "cross"]
    sample = np.random.default_rng(42).integers(0, 60, (10000, 60))
    result = []
    for metric in ("r1", "r5", "mrr"):
        means = cross.groupby(["pair", "method"])[metric].mean().unstack()
        for method in METHODS + "B":
            for baseline in ["B", "I", "J", "E", "F"]:
                if method == baseline:
                    continue
                delta = (means[method] - means[baseline]).to_numpy()
                low, high = np.quantile(delta[sample].mean(1), [0.025, 0.975])
                result.append([label, metric, method + "-" + baseline, delta.mean(), low, high])
    return pd.DataFrame(result, columns=["policy", "metric", "contrast", "delta", "low", "high"])


def run():
    predictions = pd.read_csv(RESULTS / "test_predictions.csv")
    previous = pd.read_csv(FRAME_RESULTS / "test_predictions.csv")
    validate(predictions, previous)
    window = json.loads((RESULTS / "selection.json").read_text())["common_window"]
    df = metrics(predictions)
    old = metrics(previous)
    sweep = summarize(pd.concat([df, df.assign(seconds=0)]), ["task", "method", "window", "seconds"])
    sweep.to_csv(RESULTS / "metrics.csv")
    tables, bounds = [], []
    for label, subset in [("fixed", df[df.window == window]), ("matched", df[df.window == df.seconds])]:
        combined = pd.concat([old, subset])
        if label == "fixed":
            ranks = combined[combined.task == "cross"].pivot(
                index=KEYS, columns="method", values="rank")
            ranks.to_csv(RESULTS / "cross_ranks.csv")
        bounds.append(intervals(combined, label))
        grouped = summarize(pd.concat([combined, combined.assign(seconds=0)]), ["task", "method", "seconds"])
        tables.append(grouped.assign(policy=label))
        print(label, grouped.xs(("cross", 0), level=("task", "seconds")).iloc[:, :7].round(4))
    pd.concat(tables).to_csv(RESULTS / "comparison.csv")
    pd.concat(bounds).to_csv(RESULTS / "intervals.csv", index=False)
    print("Verified", len(predictions), "test predictions against original queries.")


if __name__ == "__main__":
    run()
