"""Validate external retrieval predictions and compute paired work-level intervals."""

import numpy as np
import pandas as pd

from dataset import LENGTHS
from frame_processing.evaluate import summarize
from multi_search.evaluate import KEYS, enrich
from shs_transfer import LAYERS, RESULTS, SEED, SIZE

SPACES = [f"L{i}" for i in LAYERS] + ["Early9+11"]
CONFIGS = [f"{s}-{mode}" for s in SPACES for mode in ("raw", "z")]


def collect():
    tracks = pd.read_csv(RESULTS / "tracks.csv").set_index("track")
    data = pd.concat([pd.read_csv(RESULTS / "predictions" / f"{m}.csv") for m in CONFIGS],
                     ignore_index=True)
    assert len(tracks) == SIZE*2 and tracks.sha256.is_unique and tracks.video.is_unique
    assert tracks.groupby("work").size().eq(2).all()
    assert not data.duplicated(KEYS+["method"]).any()
    assert set(data.method) == set(CONFIGS) and data.groupby("method").size().eq(900).all()
    assert data.task.eq("cross").all() and data["rank"].between(1, SIZE).all()
    assert data.track.map(tracks.role).eq("query").all()
    assert data.track.map(tracks.work).eq(data.target.map(tracks.work)).all()
    assert data.target.str[-1].ne(data.track.str[-1]).all()
    assert data.target.str[-1].eq(data.winner.str[-1]).all()
    assert data.winner.eq(data.target).eq(data["rank"].eq(1)).all()
    assert data.score.ge(data.target_score).all()
    assert data.groupby(["method", "seconds"]).size().eq(300).all()
    assert data.groupby(KEYS).query_start.nunique().eq(1).all()
    for prefix, field in [("", "winner"), ("target_", "target"), ("query_", "track")]:
        start = data[prefix+"start"]
        end = data[prefix+"end"] if prefix != "query_" else start+data.seconds
        assert start.ge(0).all() and end.gt(start).all()
        assert (end <= data[field].map(tracks.seconds)+1e-5).all()
    return enrich(data)


def intervals(data):
    comparisons = [(s+"-z", s+"-raw") for s in SPACES]
    comparisons += [(s+"-z", "L9-z") for s in SPACES if s != "L9"]
    comparisons += [("L9-z", "L24-raw"), ("L13-z", "L14-z"), ("L13-raw", "L14-raw"),
                    ("L9-z", "L24-z"), ("Early9+11-z", "L24-raw")]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, 50, (10000, 50))
    output = []
    for seconds in (0, *LENGTHS):
        subset = data if seconds == 0 else data[data.seconds == seconds]
        for metric in ("r1", "r5", "r10", "rr"):
            m = subset.groupby(["pair", "method"])[metric].mean().unstack()
            assert m.shape == (50, len(CONFIGS)) and m.notna().all().all()
            for left, right in comparisons:
                delta = (m[left] - m[right]).to_numpy()
                low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                output.append((seconds, metric, left, right, delta.mean(), low, high,
                               (delta > 0).sum(), (delta < 0).sum()))
    return pd.DataFrame(output, columns=["seconds", "metric", "left", "right", "difference",
                                         "low", "high", "wins", "losses"])


def run():
    data = collect()
    metrics = summarize(data).drop(columns=["joint_1s", "median_error_s"])
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    intervals(data).to_csv(RESULTS / "intervals.csv", index=False)
    ranks = data.pivot(index=["track", "region", "seconds"], columns="method", values="rank")
    assert ranks.shape == (900, len(CONFIGS)) and ranks.notna().all().all()
    ranks.to_csv(RESULTS / "cross_ranks.csv")
    by_work = ranks.eq(1).groupby(ranks.index.get_level_values("track").str[:2]).sum()
    by_work.to_csv(RESULTS / "hits_by_pair.csv", index_label="pair")
    print(metrics[metrics.seconds == 0].sort_values("mrr", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    run()
