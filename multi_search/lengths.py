"""Compare equally cut query and gallery sequences at three window lengths."""

import numpy as np
import pandas as pd

from dataset import MANIFEST, RATE
from multi_search import OVERLAPS, RESULTS, WIDTH, WIDTHS, hop, starts
from multi_search.evaluate import KEYS, MAIN, enrich, summary

COMMON = (10, 20)
GROUP = ["method", "width", "overlap"]


def load(split):
    frames = []
    for width in WIDTHS:
        stem = split if width == WIDTH else f"{split}_{width:g}s"
        df = pd.read_csv(RESULTS / f"{stem}_predictions.csv")
        df = df[df.top_k.isin([0, 100])].copy()
        assert df.width.eq(width).all()
        frames.append(df)
    all_rows = pd.concat(frames, ignore_index=True)
    validate(all_rows, split)
    return enrich(all_rows)


def validate(df, split):
    meta = pd.read_csv(MANIFEST).set_index("track")
    expected = meta.loc[meta.split == split]
    tasks = ["cross"] if split == "dev" else ["same", "cross"]
    assert set(df.track) == set(expected.index)
    assert set(df.task) == set(tasks) and set(df.method) == set(MAIN)
    assert not df.duplicated(KEYS + GROUP).any()
    assert df.groupby(KEYS).query_start.nunique().max() == 1
    assert df.groupby(KEYS).target.nunique().max() == 1
    assert (df.track.str[:2] == df.target.str[:2]).all()
    assert ((df.task == "same") == (df.track == df.target)).all()
    assert df["rank"].between(0, df.candidates).all()
    assert ((df["rank"] == 1) == (df.winner == df.target)).all()
    assert not ((df["rank"] == 0) & (df.method != "L")).any()
    assert (df.top_k == np.where(df.method == "L", 100, 0)).all()
    for prefix, target in [("", "winner"), ("target_", "target")]:
        ok = df.candidates.gt(0) if prefix == "" else df["rank"].gt(0)
        sub = df[ok]
        begin, end = sub[prefix+"start"], sub[prefix+"end"]
        assert (begin >= 0).all() and (end <= sub[target].map(expected.seconds)).all()
        assert (end - begin >= sub.width).all()
        assert (begin % sub.hop == 0).all() and ((end-sub.width) % sub.hop == 0).all()
        assert ((end-begin == sub.seconds) | (sub.method == "M")).all()
    for width in WIDTHS:
        lengths = [s for s in (5, 10, 20) if s >= width]
        n = len(tasks)*len(expected)*3*len(lengths)
        for overlap in OVERLAPS:
            part = df[(df.width == width) & (df.overlap == overlap)]
            assert len(part) == len(MAIN)*n and set(part.seconds) == set(lengths)
            assert part.hop.eq(hop(overlap, width)/RATE).all()
            assert ((part.query_segments - 1)*part.hop + width == part.seconds).all()
            for side in "12":
                durations = expected.loc[expected.index.str.endswith(side), "seconds"]
                size = sum(len(starts(round(s*RATE), overlap, width)) for s in durations)
                assert part[part.target.str.endswith(side)].gallery_segments.eq(size).all()
    common = df[df.seconds.isin(COMMON)]
    assert common.groupby(KEYS).size().eq(len(MAIN)*len(WIDTHS)*len(OVERLAPS)).all()


def differences(df):
    """Compare the same queries, resampling whole compositions as clusters."""
    rng = np.random.default_rng(42)
    sample = rng.integers(0, 60, (10000, 60))
    pairs = [(2.5, 5), (10, 5), (10, 2.5)]
    comparisons = [(a, o, b, o, "overlap") for a, b in pairs for o in OVERLAPS]
    comparisons.extend((a, oa, b, ob, "hop") for a, b in pairs
                       for oa in OVERLAPS for ob in OVERLAPS if hop(oa, a) == hop(ob, b))
    comparisons.append((2.5, 75, 5, 50, "previous_default"))
    rows = []
    for seconds in (0, *COMMON):
        current = df if not seconds else df[df.seconds == seconds]
        cross = current[current.task == "cross"]
        for metric in ("r1", "rr"):
            means = cross.groupby(["pair", *GROUP])[metric].mean().unstack(GROUP)
            assert means.shape == (60, 27) and means.notna().all().all()
            for method in MAIN:
                for a, oa, b, ob, comparison in comparisons:
                    delta = (means[method, a, oa] - means[method, b, ob]).to_numpy()
                    lo, hi = np.quantile(delta[sample].mean(1), [.025, .975])
                    rows.append([seconds, method, oa, ob, metric, a, b, delta.mean(), lo, hi,
                                 comparison])
    pd.DataFrame(rows, columns=["seconds", "method", "overlap_a", "overlap_b",
                                "metric", "width_a", "width_b", "difference", "low", "high",
                                "comparison"]).round(12).to_csv(
        RESULTS / "length_intervals.csv", index=False)


def run():
    dev = load("dev")
    selection = dev[dev.seconds.isin(COMMON)].groupby(GROUP).rr.mean().sort_values(ascending=False)
    selection.to_csv(RESULTS / "length_selection.csv")
    print("Development MRR", selection.head())
    test = load("test")
    common = test[test.seconds.isin(COMMON)].copy()
    groups = pd.concat([test, common.assign(seconds=0)]).groupby(["task", *GROUP, "seconds"])
    stats = groups.agg(query_segments=("query_segments", "mean"),
                       gallery_segments=("gallery_segments", "mean"))
    metrics = summary(pd.concat([test, common.assign(seconds=0)]), ["task", *GROUP, "seconds"])
    metrics = metrics.join(stats)
    metrics.to_csv(RESULTS / "length_metrics.csv")
    differences(common)
    print("Verified", len(test), "trials,", len(common), "on common query lengths")
    print(metrics.xs(("cross", 0), level=("task", "seconds"))[
        ["recall1", "recall5", "mrr", "coverage"]].round(4).to_string())


if __name__ == "__main__":
    run()
