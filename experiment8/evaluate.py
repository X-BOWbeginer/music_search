"""Validate rankings and aggregate by cohort, duration, and method."""
import numpy as np
import pandas as pd

from experiment8.benchmark import DTW, KEYS, REPEAT, RESULTS, SETS, VECTORS, sides


def validate(data):
    assert data["rank"].between(1, 60).all()
    assert ((data["rank"] == 1) == (data.winner == data.target)).all()
    assert (data.score >= data.target_score).all()
    comparisons = []
    for dataset in SETS:
        part = data[data.dataset == dataset]
        previous = "layer_scan/results/test" if dataset == "Covers80" else "shs_transfer/results/predictions"
        for method in DTW + VECTORS + REPEAT:
            rows = part[part.method == method]
            keys = KEYS[:-1] if method in REPEAT else KEYS
            expected = {(s, k) for src, _ in sides(dataset) for s in src for k in keys}
            actual = {(r.track, f"{r.seconds}_{r.region}" if r.seconds else "full")
                      for r in rows.itertuples()}
            assert expected == actual and len(rows) == len(expected)
            for src, gallery in sides(dataset):
                subset = rows[rows.track.isin(src)]
                assert subset.winner.isin(gallery).all()
                assert (subset.target == subset.track.str[:-1] + gallery[0][-1]).all()
            if method in DTW:
                old = pd.read_csv(f"{previous}/{method}.csv").query("task == 'cross'")
                merged = rows.merge(old, on=["track", "seconds", "region", "target"], validate="1:1")
                assert len(merged) == len(old)
                comparisons.append(dict(dataset=dataset, method=method, n=len(old),
                                        equal_rank=(merged.rank_x == merged.rank_y).sum(),
                                        equal_winner=(merged.winner_x == merged.winner_y).sum()))
    pd.DataFrame(comparisons).to_csv(RESULTS / "replication.csv", index=False)
    print(pd.DataFrame(comparisons))


def summarize(data):
    return data.groupby(["dataset", "method", "seconds"], as_index=False).agg(
        queries=("rank", "size"), works=("work", "nunique"), recall1=("hit", "mean"),
        recall5=("top5", "mean"), recall10=("top10", "mean"), mrr=("rr", "mean"),
        mean_rank=("rank", "mean"), median_rank=("rank", "median"))


def intervals(data):
    rng = np.random.default_rng(812)
    output = []
    for (dataset, seconds), group in data.groupby(["dataset", "seconds"]):
        for metric in ("hit", "rr"):
            table = group.pivot_table(index="work", columns="method", values=metric)
            draws = rng.integers(len(table), size=(5000, len(table)))
            for method in table:
                delta = (table["Early9+11-z"] - table[method]).to_numpy()
                low, high = np.quantile(delta[draws].mean(1), [.025, .975])
                output.append(dict(dataset=dataset, seconds=seconds, metric=metric,
                                   reference="Early9+11-z", opponent=method,
                                   delta=delta.mean(), low=low, high=high))
    return pd.DataFrame(output)


if __name__ == "__main__":
    data = pd.concat([pd.read_csv(RESULTS / f"{d}_{m}.csv") for d in SETS
                      for m in ("dtw", "vectors", "repeat")], ignore_index=True)
    validate(data)
    data = data.assign(work=data.track.str[:-2], hit=data["rank"] == 1, top5=data["rank"] <= 5,
                       top10=data["rank"] <= 10, rr=1/data["rank"])
    audit = pd.read_csv(RESULTS / "overlap.csv")
    cohorts = {"all": data, "middle": data[data.region.isin([1, -1])]}
    for column in ("full_exact", "full_work"):
        omit = set(audit.loc[audit[column], "track"].str[:-2])
        cohorts["exclude_" + column] = data[(data.dataset == "SHS") & ~data.work.isin(omit)]
    for func, file in [(summarize, "metrics"), (intervals, "paired")]:
        result = pd.concat([func(part).assign(cohort=name) for name, part in cohorts.items()])
        result.to_csv(RESULTS / f"{file}.csv", index=False)
        if file == "metrics":
            print(result.query("cohort == 'all'").pivot(index=["dataset", "method"],
                  columns="seconds", values="recall1").round(3))
