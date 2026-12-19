"""Validate query identities and compare paired outcomes with archived baselines."""
from pathlib import Path

import numpy as np
import pandas as pd

from experiment8.benchmark import KEYS, sides
from experiment8.features import SETS

OUTPUT = Path(__file__).parent / "results"
IDS = ["track", "target", "region", "seconds"]
METRICS = ["recall1", "recall5", "recall10", "mrr"]


def baseline(dataset, method):
    method = "L9-z" if method == "L9-fixed" else method
    if method in ("L9-z", "Early9+11-z"):
        table = pd.read_csv(f"experiment8/results/{dataset}_dtw.csv")
        return table[table.method == method]
    root = "layer_scan/results/test" if dataset == "Covers80" else "shs_transfer/results/predictions"
    return pd.read_csv(f"{root}/{method}.csv").query("task == 'cross'")


def verify(dataset, data):
    assert data["rank"].between(1, 60).all() and data.dataset.eq(dataset).all()
    assert (data.score >= data.target_score).all()
    assert (data.winner.eq(data.target) == data["rank"].eq(1)).all()
    expected = set()
    for sources, gallery in sides(dataset):
        part = data[data.track.isin(sources)]
        assert part.winner.isin(gallery).all()
        for track in sources:
            for key in KEYS:
                seconds, region = key.split("_") if key != "full" else (0, -1)
                expected.add((track, track[:-1] + gallery[0][-1], int(region), int(seconds)))
    assert len(data) == len(expected) and set(data[IDS].itertuples(index=False, name=None)) == expected


def metrics(ranks):
    return pd.DataFrame(dict(recall1=ranks == 1, recall5=ranks <= 5,
                             recall10=ranks <= 10, mrr=1/ranks), dtype=float)


def evaluate(dataset, method, rng):
    data = pd.read_csv(OUTPUT / f"{dataset}_{method}.csv")
    verify(dataset, data)
    old = baseline(dataset, method)
    joined = data.merge(old[IDS + ["rank"]], on=IDS, how="left", suffixes=("", "_old"), validate="1:1")
    assert joined.rank_old.count() == len(old)
    for scope in ("all", "middle"):
        frame = joined if scope == "all" else joined[joined.region.isin([1, -1])]
        for duration in (5, 10, 20, 30, 60, 0, "5-20"):
            select = frame.seconds.isin([5, 10, 20]) if duration == "5-20" else frame.seconds == duration
            part = frame[select]
            work = part.track.str[:-2]
            current = metrics(part["rank"])
            out = dict(dataset=dataset, method=method, scope=scope, seconds=duration,
                       queries=len(part), works=work.nunique(), **current.mean().to_dict())
            if part.rank_old.notna().any():
                assert part.rank_old.notna().all()
                previous = metrics(part.rank_old)
                delta = (current - previous).groupby(work).mean()
                draws = rng.integers(len(delta), size=(5000, len(delta)))
                for metric in METRICS:
                    changes = delta[metric].to_numpy()
                    low, high = np.quantile(changes[draws].mean(1), [.025, .975])
                    out["old_" + metric] = previous[metric].mean()
                    out["delta_" + metric] = changes.mean()
                    out["low_" + metric] = low
                    out["high_" + metric] = high
            yield out


if __name__ == "__main__":
    rng = np.random.default_rng(909)
    methods = ("L7-z", "L8-z", "L9-z", "L11-z", "Early9+11-z", "L9-fixed")
    table = pd.DataFrame([row for d in SETS for m in methods for row in evaluate(d, m, rng)])
    table.to_csv(OUTPUT / "metrics.csv", index=False)
    print(table.query("scope == 'all' and seconds == '5-20'").round(4).to_string(index=False))
