"""Check the common query set and quantify paired post-processing effects."""

import numpy as np
import pandas as pd

from dataset import LENGTHS, MANIFEST
from frame_processing import RESULTS
from frame_processing.fit import SMALL, SPACES, methods
from frame_search import RESULTS as FRAMES
from multi_search.evaluate import KEYS, enrich

CONFIGS = [s+"-"+m for s in SPACES+SMALL for m in methods(s)]


def collect(split):
    trials = pd.concat([pd.read_csv(RESULTS / split / f"{name}.csv") for name in CONFIGS],
                       ignore_index=True)
    baseline = pd.read_csv(FRAMES / f"{split}_predictions.csv")
    baseline = baseline[(baseline.feature == "mert24") & (baseline.method == "B")]
    n = 360 if split == "dev" else 2160
    assert len(baseline) == n and len(trials) == n*len(CONFIGS)
    assert not trials.duplicated(KEYS + ["method"]).any()
    assert trials.groupby("method").size().eq(n).all()
    check = trials.join(baseline.set_index(KEYS)[["target", "query_start", "rank"]],
                        on=KEYS, rsuffix="_base")
    assert check.target.eq(check.target_base).all()
    np.testing.assert_allclose(check.query_start, check.query_start_base)
    assert trials["rank"].between(1, 20 if split == "dev" else 60).all()
    assert trials.target.eq(trials.winner).eq(trials["rank"] == 1).all()
    assert trials.score.ge(trials.target_score).all()
    assert trials.target.str[-1].eq(trials.winner.str[-1]).all()
    duration = pd.read_csv(MANIFEST).set_index("track").seconds
    for prefix, field in [("", "winner"), ("target_", "target")]:
        begin, end = trials[prefix+"start"], trials[prefix+"end"]
        assert begin.ge(0).all() and end.gt(begin).all() and end.le(trials[field].map(duration)).all()
    orig = check[check.method == "L24-raw"]
    print(split, "L24 raw ranks matching B", orig["rank"].eq(orig.rank_base).sum(), "/", n)
    return enrich(trials)


def summarize(data):
    common = data[data.seconds.isin([10, 20])].assign(seconds=-1)
    groups = pd.concat([data, data.assign(seconds=0), common]).groupby(["task", "method", "seconds"])
    table = groups.agg(n=("rank", "size"), hits=("r1", "sum"), recall1=("r1", "mean"),
                       recall5=("r5", "mean"), recall10=("r10", "mean"), mrr=("rr", "mean"),
                       joint_1s=("joint_1s", "mean"), median_error_s=("error", "median"))
    table["hits"] = table.hits.astype(int)
    return table.reset_index()


def contrasts(data, selected):
    pairs = [(selected, "L24-raw"), (selected, "All-z"), (selected, "R512-z"),
             ("All-z", "L24-z"), ("All-z", "R512-z"), ("L24-z", "R512-z"),
             ("L6-z", "L12-z"), ("L18-z", "L12-z"), ("L12-z", "L24-z")]
    for space in SPACES:
        pairs.extend((space+"-"+m, space+"-raw") for m in methods(space) if m != "raw")
        pairs.extend((space+"-z", space+"-"+m) for m in methods(space) if m not in ("raw", "z"))
        if "white512" in methods(space):
            pairs.append((space+"-white512", space+"-pca512"))
    rng = np.random.default_rng(42)
    # Each row is the multiplicity of every work in a bootstrap sample.
    weights = np.array([np.bincount(x, minlength=60) for x in rng.integers(0, 60, (10000, 60))])/60
    output = []
    for length in (0, *LENGTHS):
        part = data if not length else data[data.seconds == length]
        for metric in ("r1", "r5", "r10", "rr"):
            m = part.groupby(["pair", "method"])[metric].mean().unstack()
            assert m.shape == (60, len(CONFIGS)) and m.notna().all().all()
            for a, b in dict.fromkeys(pairs):
                if a == b:
                    continue
                delta = (m[a]-m[b]).to_numpy()
                lo, hi = np.quantile(weights @ delta, [.025, .975])
                output.append([length, metric, a, b, delta.mean(), lo, hi,
                               (delta > 0).sum(), (delta < 0).sum()])
    return pd.DataFrame(output, columns=["seconds", "metric", "left", "right", "difference",
                                         "low", "high", "wins", "losses"]).round(12)


def energy():
    with np.load(RESULTS / "All_fit.npz") as p:
        mu, std = p["mean"].astype(float), p["std"].astype(float)
        explained = p["values"].cumsum()/(std**2).sum()
    rows = {"raw": mu**2+std**2, "center": std**2, "scale": (mu/std)**2+1, "z": np.ones_like(mu)}
    table = pd.DataFrame({k: x.reshape(24, -1).sum(1)/x.sum() for k, x in rows.items()},
                         index=range(1, 25))
    table.to_csv(RESULTS / "energy.csv", index_label="layer")
    print("All-PCs explained variance at 5 and 512", explained[[4, -1]])


def run():
    dev = summarize(collect("dev"))
    selection = dev[dev.seconds == 0].set_index("method").mrr.sort_values(ascending=False)
    selection.to_csv(RESULTS / "selection.csv")
    dev.to_csv(RESULTS / "dev_metrics.csv", index=False)
    selected = selection.index[0]
    print("Development selection", selected)
    test = collect("test")
    metrics = summarize(test)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    cross = test[test.task == "cross"]
    ranks = cross.pivot(index=["track", "region", "seconds"], columns="method", values="rank")
    ranks.to_csv(RESULTS / "cross_ranks.csv")
    ranks.eq(1).groupby(ranks.index.get_level_values(0).str[:2]).sum().to_csv(
        RESULTS / "hits_by_work.csv", index_label="pair")
    contrasts(cross, selected).to_csv(RESULTS / "intervals.csv", index=False)
    energy()
    out = metrics[(metrics.task == "cross") & (metrics.seconds == 0)]
    print(out.sort_values("mrr", ascending=False)[["method", "hits", "recall1", "recall5",
                                                  "recall10", "mrr"]].round(4).to_string(index=False))


if __name__ == "__main__":
    run()
