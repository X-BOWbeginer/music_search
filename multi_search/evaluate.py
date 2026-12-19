"""Check matched queries, inspect missing votes and compare paired outcomes."""

import numpy as np
import pandas as pd

from dataset import LENGTHS, MANIFEST, RATE
from frame_search import RESULTS as FRAME_RESULTS
from multi_search import OVERLAPS, RESULTS, WIDTH, hop, starts
from multi_search.benchmark import CONFIGS
from segment_search import RESULTS as SEGMENT_RESULTS

KEYS = ["task", "track", "region", "seconds"]
MAIN = ["K", "L", "M"]


def validate(data, old):
    test = pd.read_csv(MANIFEST).set_index("track").query("split == 'test'")
    ref = old[old.method == "B"].set_index(KEYS)
    assert len(ref) == 2160 and ref.index.is_unique
    assert len(data) == len(ref) * len(CONFIGS) * len(OVERLAPS)
    assert not data.duplicated(KEYS + ["method", "top_k", "overlap"]).any()
    assert set(zip(data.method, data.top_k)) == set(CONFIGS)
    assert data.width.eq(WIDTH).all() and set(data.overlap) == set(OVERLAPS)
    joined = data.join(ref[["target", "query_start"]], on=KEYS, rsuffix="_ref")
    assert joined.target.eq(joined.target_ref).all()
    assert joined.query_start.eq(joined.query_start_ref).all()
    assert data.candidates.between(0, 60).all()
    assert data["rank"].between(0, data.candidates).all()
    assert (data.loc[data["rank"] == 0, "method"] == "L").all()
    assert ((data["rank"] == 1) == (data.target == data.winner)).all()
    returned = data[data["rank"] > 0]
    assert (returned.score >= returned.target_score).all()
    for key, prefix, mask in [("winner", "", data.candidates > 0),
                              ("target", "target_", data["rank"] > 0)]:
        fields = [prefix + x for x in ["score", "start", "end"]]
        assert data.loc[~mask, fields].isna().all().all()
        assert data.loc[mask, fields].notna().all().all()
        d = data.loc[mask]
        assert d[key].str[-1].eq(d.target.str[-1]).all()
        assert d[fields[0]].abs().le(1.00001).all()
        begin, end = d[fields[1]], d[fields[2]]
        assert (begin >= 0).all() and (end <= d[key].map(test.seconds)).all()
        assert (end - begin >= WIDTH).all()
        assert (begin % d.hop == 0).all() and ((end - WIDTH) % d.hop == 0).all()
        assert ((end - begin == d.seconds) | (d.method == "M")).all()
    for ratio, group in data.groupby("overlap"):
        assert group.hop.eq(hop(ratio) / RATE).all()
        assert ((group.query_segments - 1) * group.hop + WIDTH == group.seconds).all()
        for side in "12":
            seconds = test.loc[test.index.str.endswith(side), "seconds"]
            count = sum(len(starts(round(n * RATE), ratio)) for n in seconds)
            assert group.loc[group.target.str.endswith(side), "gallery_segments"].eq(count).all()
    single = data[(data.seconds == WIDTH) & data.top_k.isin([0, 100])]
    assert single.groupby(KEYS + ["overlap"]).winner.nunique().eq(1).all()


def enrich(data):
    data = data.copy()
    data["pair"] = data.track.str[:2]
    data["returned"] = data["rank"] > 0
    data["rr"] = 1 / data["rank"].replace(0, np.inf)
    for k in (1, 5, 10):
        data[f"r{k}"] = data["rank"].between(1, k).astype(float)
    data["error"] = (data.target_start - data.query_start).abs()
    data["joint_1s"] = (data.r1.eq(1) & data.error.le(1)).astype(float)
    right = data.query_start + data.seconds
    overlap = (np.minimum(right, data.target_end) - np.maximum(data.query_start, data.target_start)).clip(lower=0)
    data["iou"] = overlap / (np.maximum(right, data.target_end) - np.minimum(data.query_start, data.target_start))
    data.loc[data.task == "cross", ["error", "joint_1s", "iou"]] = np.nan
    return data


def grid_limits(data):
    """Separate timestamp quantization from mistakes by the search algorithm."""
    fixed = data[(data.task == "same") & (data.method == "K")].copy()
    durations = pd.read_csv(MANIFEST).set_index("track").seconds
    last = np.floor((fixed.track.map(durations) - fixed.seconds) / fixed.hop)
    closest = np.minimum(np.rint(fixed.query_start / fixed.hop), last) * fixed.hop
    fixed["nearest_error"] = (closest - fixed.query_start).abs()
    fixed["possible"] = fixed.nearest_error <= 1
    assert (fixed.nearest_error <= fixed.error + 1e-8).all()
    assert (fixed.joint_1s <= fixed.possible).all()
    fixed["gallery_mib"] = fixed.gallery_segments * 256 * 4 / 2**20
    table = pd.concat([fixed, fixed.assign(seconds=0)]).groupby(["overlap", "seconds"])
    table.agg(n=("possible", "size"), possible_1s=("possible", "mean"),
              min_mae=("nearest_error", "mean"), gallery_size=("gallery_segments", "mean"),
              gallery_mib=("gallery_mib", "mean"), query_segments=("query_segments", "mean"),
              k_joint=("joint_1s", "mean")).to_csv(RESULTS / "grid_limits.csv")


def summary(data, group):
    return data.groupby(group).agg(
        n=("rr", "size"), hits=("r1", "sum"), recall1=("r1", "mean"), recall5=("r5", "mean"),
        recall10=("r10", "mean"), mrr=("rr", "mean"), coverage=("returned", "mean"),
        joint_1s=("joint_1s", "mean"), median_error=("error", "median"),
        mean_iou=("iou", "mean"), mean_ms=("ms", "mean"), median_ms=("ms", "median"),
        p95_ms=("ms", lambda x: x.quantile(.95)))


def bounds(cross, best):
    """Bootstrap whole song pairs, keeping all regions and both directions."""
    sample = np.random.default_rng(42).integers(0, 60, size=(10000, 60))
    pairs = [(f"{m}{dense}", f"{m}{sparse}") for m in MAIN
             for dense, sparse in ((75, 0), (50, 0), (75, 50))]
    pairs += [(best, "H"), (best, "B")]
    for ratio in OVERLAPS:
        pairs += [(f"L{ratio}", f"K{ratio}"), (f"M{ratio}", f"K{ratio}")]
    rows = []
    for seconds in (0, *LENGTHS):
        subset = cross[cross.seconds == seconds] if seconds else cross
        for metric in ("r1", "r5", "rr"):
            means = subset.groupby(["pair", "label"])[metric].mean().unstack()
            assert len(means) == 60 and means.notna().all().all()
            for a, b in pairs:
                diff = (means[a] - means[b]).to_numpy()
                low, high = np.quantile(diff[sample].mean(1), [.025, .975])
                rows.append([seconds, metric, a + "-" + b, diff.mean(), low, high])
    pd.DataFrame(rows, columns=["seconds", "metric", "contrast", "delta", "low", "high"]).to_csv(
        RESULTS / "intervals.csv", index=False)


def run():
    frame = pd.read_csv(FRAME_RESULTS / "test_predictions.csv")
    segment = pd.read_csv(SEGMENT_RESULTS / "test_predictions.csv")
    data = pd.read_csv(RESULTS / "test_predictions.csv")
    validate(data, frame)
    enriched = enrich(data)
    grid_limits(enriched)
    summary(pd.concat([enriched, enriched.assign(seconds=0)]),
            ["task", "method", "top_k", "overlap", "seconds"]).to_csv(RESULTS / "metrics.csv")

    main = enriched[enriched.top_k.isin([0, 100])].copy()
    main["label"] = main.method + main.overlap.astype(str)
    dev = pd.read_csv(RESULTS / "development.csv", index_col=0)
    label = "".join(dev.stack().idxmax())
    old = pd.concat([frame[frame.method == "B"], segment[(segment.method == "H") & (segment.window == 10)]])
    old["label"] = old.method
    old["ms"] = np.nan
    combined = pd.concat([main, enrich(old)], ignore_index=True)
    cross = combined[combined.task == "cross"]
    cross.pivot(index=KEYS, columns="label", values="rank").to_csv(RESULTS / "cross_ranks.csv")
    bounds(cross, label)
    table = summary(pd.concat([combined, combined.assign(seconds=0)]), ["task", "label", "seconds"])
    table.to_csv(RESULTS / "comparison.csv")
    print("Development selection:", label)
    print(table.xs(("cross", 0), level=("task", "seconds")).round(4).to_string())
    print("Verified", len(data), "test trials")


if __name__ == "__main__":
    run()
