"""Compare single-index retrieval, length routing and two-index score fusion."""
import numpy as np
import pandas as pd

from experiment8.benchmark import sides
from experiment8.features import SETS
from experiment10.encode import CACHE, OUTPUT, WINDOWS

DURATIONS = (5, *WINDOWS)
ID = ["track", "seconds", "region", "target"]
MEASURES = ("recall1", "recall5", "recall10", "mrr")
ROUTES = {
    "match": DURATIONS,
    "dual5-10": (5, 10, 10, 10, 10),
    "dual5-20": (5, 5, 20, 20, 20),
    "dual5-30": (5, 5, 5, 30, 30),
    "dual5-60": (5, 5, 5, 5, 60),
}


def load(dataset, refit):
    paths = [OUTPUT / f"{dataset}_{w}_fixed.csv" for w in (*DURATIONS, 0)]
    paths.append(OUTPUT / f"{dataset}_fusion.csv")
    if refit:
        paths.extend(OUTPUT / f"{dataset}_{w}_refit.csv" for w in WINDOWS)
    frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    assert frame.dataset.eq(dataset).all()
    assert frame["rank"].between(1, 60).all()
    assert (frame.winner.eq(frame.target) == frame["rank"].eq(1)).all()
    assert (frame.score >= frame.target_score).all()
    assert not frame.duplicated(ID + ["method", "window", "calibration"]).any()
    for sources, gallery in sides(dataset):
        subset = frame[frame.track.isin(sources)]
        assert subset.winner.isin(gallery).all()
        assert subset.target.eq(subset.track.str[:-1] + gallery[0][-1]).all()
    return frame


def audit(dataset, frame):
    old = pd.read_csv(f"experiment8/results/{dataset}_dtw.csv")
    old = old[old.method == "L9-z"]
    whole = pd.read_csv(f"experiment9/results/{dataset}_L9-fixed.csv")
    checks = []
    for window, reference in [(5, old), (0, whole)]:
        before = reference[reference.seconds > 0]
        current = frame[(frame.method == "capped") & (frame.window == window)]
        both = current.merge(before, on=ID, suffixes=("", "_old"), validate="1:1")
        assert len(both) == len(before) == len(current)
        checks.append(dict(dataset=dataset, window=window, queries=len(both),
                           same_rank=(both["rank"] == both.rank_old).sum(),
                           same_winner=(both.winner == both.winner_old).sum(),
                           same_hit10=((both["rank"] <= 10) == (both.rank_old <= 10)).sum()))
    return checks


def strategies(frame, refit):
    ranks = frame.pivot(index=ID, columns=["method", "calibration", "window"], values="rank")
    assert not ranks.isna().any().any()
    seconds = ranks.index.get_level_values("seconds").to_numpy()
    result = {}
    for w in (*DURATIONS, 0):
        result[f"natural-{w}"] = ranks["natural", "fixed", w]
        if w > 0:
            result[f"single-{w}"] = ranks["capped", "fixed", w]
            mask = seconds <= w
            assert result[f"natural-{w}"][mask].equals(result[f"single-{w}"][mask])
    for policy, route in ROUTES.items():
        choice = np.array(route)[np.searchsorted(DURATIONS, seconds)]
        result[policy] = np.select([choice == w for w in DURATIONS],
                                   [result[f"single-{w}"] for w in DURATIONS])
    result["fusion5-10"] = ranks["fusion", "fixed", -1]
    if refit:
        values = [result["single-5"]] + [ranks["capped", "refit", w] for w in WINDOWS]
        result["match-refit"] = np.select([seconds == w for w in DURATIONS], values)
        for w in WINDOWS:
            result[f"refit-{w}"] = ranks["capped", "refit", w]
    result = pd.DataFrame(result, index=ranks.index)
    assert result.min().min() >= 1
    return result.reset_index()


def summarize(dataset, table, scope):
    rng = np.random.default_rng(1010)
    methods = table.columns[len(ID):].tolist()
    if scope == "middle":
        table = table[table.region == 1]
    for length in [*DURATIONS, "short", "macro"]:
        if length == "macro":
            subset = table
        elif length == "short":
            subset = table[table.seconds <= 20]
        else:
            subset = table[table.seconds == length]
        work = subset.track.str[:-2]
        n = work.nunique()
        weights = rng.multinomial(n, np.full(n, 1/n), size=5000) / n
        ranks = subset[methods]
        summary = {m: dict(dataset=dataset, scope=scope, duration=length, method=m,
                           queries=len(subset), works=n) for m in methods}
        for metric, values in zip(MEASURES, (ranks == 1, ranks <= 5, ranks <= 10, 1/ranks)):
            grouped = values.groupby([work, subset.seconds]).mean().groupby(level=0).mean()
            means = grouped.mean()
            changes = grouped.sub(grouped["single-5"], axis=0)
            lo, hi = np.quantile(weights @ changes.values, [.025, .975], axis=0)
            for i, name in enumerate(methods):
                summary[name][metric] = means[name]
                summary[name][metric + "_change"] = means[name] - means["single-5"]
                summary[name][metric + "_low"] = lo[i]
                summary[name][metric + "_high"] = hi[i]
        yield from summary.values()


def storage(dataset):
    sizes = []
    for name in (CACHE / dataset).glob("*.npz"):
        with np.load(name) as data:
            lengths = {len(data[f"{w}_full"]) for w in WINDOWS}
            assert len(lengths) == 1
            sizes.append(data["10_full"].nbytes)
    assert len(sizes) == 120
    return dict(dataset=dataset, recordings=len(sizes), bytes_per_index=sum(sizes),
                mean_bytes_per_recording=np.mean(sizes))


def evaluate(datasets, refit):
    records, checks, costs = [], [], []
    for dataset in datasets:
        frame = load(dataset, refit)
        checks.extend(audit(dataset, frame))
        costs.append(storage(dataset))
        table = strategies(frame, refit)
        assert len(table) == (1320 if dataset == "Covers80" else 1100)
        table.to_csv(OUTPUT / f"{dataset}_ranks.csv", index=False)
        for scope in ("all", "middle"):
            records.extend(summarize(dataset, table, scope))
    metrics = pd.DataFrame(records)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.DataFrame(checks).to_csv(OUTPUT / "replication.csv", index=False)
    pd.DataFrame(costs).to_csv(OUTPUT / "storage.csv", index=False)
    print(pd.DataFrame(checks).to_string(index=False))
    print(metrics.query("duration == 'macro' and scope == 'all'")[
        ["dataset", "method", "recall1", "recall10", "mrr", "recall1_low", "recall1_high"]
    ].round(4).to_string(index=False))


if __name__ == "__main__":
    evaluate(SETS, True)
