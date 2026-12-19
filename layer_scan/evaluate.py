"""Check paired retrieval outputs and bootstrap complete works."""

import numpy as np
import pandas as pd

from dataset import LENGTHS, MANIFEST
from frame_processing import RESULTS as PREVIOUS
from frame_processing.evaluate import summarize
from layer_scan import LAYERS, RESULTS
from multi_search.evaluate import KEYS, enrich


def collect(split, names):
    data = pd.concat([pd.read_csv(RESULTS / split / f"{m}.csv") for m in names],
                     ignore_index=True)
    n, candidates = (360, 20) if split == "dev" else (2160, 60)
    assert len(data) == n*len(names)
    assert set(data.method) == set(names) and data.groupby("method").size().eq(n).all()
    assert not data.duplicated(KEYS+["method"]).any()
    assert data["rank"].between(1, candidates).all()
    assert data.target.eq(data.winner).eq(data["rank"] == 1).all()
    assert data.score.ge(data.target_score).all()
    assert data.winner.str[-1].eq(data.target.str[-1]).all()
    duration = pd.read_csv(MANIFEST).set_index("track").seconds
    for prefix, track in [("", "winner"), ("target_", "target")]:
        begin, end = data[prefix+"start"], data[prefix+"end"]
        assert begin.ge(0).all() and end.gt(begin).all() and end.le(data[track].map(duration)).all()
    ref = pd.read_csv(PREVIOUS / split / "L24-raw.csv").set_index(KEYS)
    matched = data.join(ref[["target", "query_start"]], on=KEYS, rsuffix="_ref")
    assert matched.target.eq(matched.target_ref).all()
    np.testing.assert_allclose(matched.query_start, matched.query_start_ref)
    for name in ["L6-z", "L12-z", "L18-z", "L24-z", "L24-raw"]:
        old = pd.read_csv(PREVIOUS / split / f"{name}.csv").set_index(KEYS).sort_index()
        new = data[data.method == name].set_index(KEYS).sort_index()
        fields = ["rank", "winner", "start", "end", "target_start", "target_end"]
        pd.testing.assert_frame_equal(old[fields], new[fields])
        print(split, name, "matched", len(new), "ranks and intervals")
    return enrich(data)


def contrasts(cross, names, chosen, single):
    comparisons = [(name, name[:-1]+"raw") for name in names if name.endswith("-z")]
    comparisons += [(name, name.replace("Early", "Late")) for name in names
                    if name.startswith("Early")]
    comparisons += [(chosen, ref) for ref in [single, "L6-z", "L12-z", "L24-raw", "All-z"]]
    comparisons += [(name, single) for name in names if name.endswith("-z")]
    comparisons += [("L13-z", "L14-z"), ("L13-raw", "L14-raw")]
    old = pd.read_csv(PREVIOUS / "test" / "All-z.csv")
    cross = pd.concat([cross, enrich(old[old.task == "cross"])], ignore_index=True)
    rng = np.random.default_rng(42)
    weights = np.array([np.bincount(x, minlength=60) for x in rng.integers(0, 60, (10000, 60))])/60
    rows = []
    for seconds in (0, *LENGTHS):
        subset = cross if seconds == 0 else cross[cross.seconds == seconds]
        for metric in ("r1", "r5", "r10", "rr"):
            scores = subset.groupby(["pair", "method"])[metric].mean().unstack()
            assert len(scores) == 60 and scores.notna().all().all()
            for mode in ("raw", "z"):
                scores["Avg-"+mode] = scores[[f"L{i}-{mode}" for i in LAYERS]].mean(axis=1)
            for a, b in dict.fromkeys(comparisons + [("Avg-z", "Avg-raw")]):
                if a == b:
                    continue
                delta = (scores[a]-scores[b]).to_numpy()
                low, high = np.quantile(weights @ delta, [.025, .975])
                rows.append((seconds, metric, a, b, delta.mean(), low, high,
                             (delta > 0).sum(), (delta < 0).sum()))
    return pd.DataFrame(rows, columns=["seconds", "metric", "left", "right", "difference",
                                       "low", "high", "wins", "losses"])


def run():
    order = pd.read_csv(RESULTS / "selection.csv")
    names = order.method.tolist()
    single = next(name for name in names if not name.startswith(("Early", "Late")))
    assert {f"L{i}-{mode}" for i in LAYERS for mode in ("raw", "z")} <= set(names)
    dev = summarize(collect("dev", names))
    np.testing.assert_allclose(dev[dev.seconds == 0].set_index("method").loc[names, "mrr"], order.mrr)
    dev.to_csv(RESULTS / "dev_metrics.csv", index=False)
    test = collect("test", names)
    metrics = summarize(test)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    singles = metrics[~metrics.method.str.startswith(("Early", "Late"))]
    singles.to_csv(RESULTS / "singles.csv", index=False)
    cross = test[test.task == "cross"]
    ranks = cross.pivot(index=["track", "region", "seconds"], columns="method", values="rank")
    ranks.to_csv(RESULTS / "cross_ranks.csv")
    contrasts(cross, names, names[0], single).to_csv(RESULTS / "intervals.csv", index=False)
    main = metrics[(metrics.task == "cross") & (metrics.seconds == 0)]
    print("Development choices", names[0], single)
    print(main.nlargest(10, "mrr").round(4).to_string(index=False))


if __name__ == "__main__":
    run()
