"""Rank opposite-side candidates and bootstrap paired differences by work."""
import argparse

import numpy as np
import pandas as pd

from dataset import FPS
from experiment8.benchmark import rank, sides
from experiment8.features import SETS
from experiment11.evaluate import ID, METRICS, five_seconds, measures
from experiment12 import CACHE, LAYERS, OUTPUT, PHASES


def predictions(dataset, sources, gallery):
    keys = [(track, f"5_{i}") for track in sources for i in range(3)]
    columns = []
    for track in gallery:
        with np.load(CACHE / dataset / f"{track}.npz") as data:
            assert data["sources"].tolist() == sources
            assert tuple(data["layers"]) == LAYERS and tuple(data["origins"]) == PHASES
            columns.append(data["paths"])
    paths = np.stack(columns, axis=3)
    assert paths.shape == (2, len(LAYERS), len(keys), 60, 3)
    assert np.isfinite(paths).all() and (paths[..., 1] < paths[..., 2]).all()
    for mode, method in enumerate(("single", "C")):
        for i, layer in enumerate(LAYERS):
            scores = paths[mode, i]
            records = rank(dataset, method, keys, gallery, scores[:, :, 0])
            for row, values in zip(records, scores, strict=True):
                target = values[gallery.index(row["target"])]
                winner = values[gallery.index(row["winner"])]
                row.update(layer=layer, origins=1 if mode == 0 else len(PHASES),
                           start=winner[1]/FPS, end=winner[2]/FPS,
                           target_start=target[1]/FPS, target_end=target[2]/FPS)
                yield row


def archived(dataset, k, method):
    frame = five_seconds(f"experiment11/results/{dataset}_{k}.csv")
    return frame[(frame.task == "cross") & (frame.method == method)]


def audit(dataset, ranks):
    earlier = "layer_scan" if dataset == "Covers80" else "shs_transfer"
    old = five_seconds(f"{earlier}/results/cross_ranks.csv")
    assert ranks.index.equals(old.index)
    pairs = [(f"single-L{layer}", ranks["single", layer], old[f"L{layer}-z"])
             for layer in LAYERS]
    pairs.append(("C-L9", ranks["C", 9], archived(dataset, 5, "C")["rank"]))
    for label, new, previous in pairs:
        assert new.index.equals(previous.index)
        yield dict(dataset=dataset, method=label, queries=len(new),
                   equal_rank=(new == previous).sum(),
                   equal_hit1=(new.eq(1) == previous.eq(1)).sum(),
                   equal_hit10=(new.le(10) == previous.le(10)).sum(),
                   max_rank_change=(new-previous).abs().max())


def paired(dataset, ranks):
    work = ranks.index.get_level_values("track").str[:-2]
    n = work.nunique()
    assert n == (60 if dataset == "Covers80" else 50) and (work.value_counts() == 6).all()
    weights = np.random.default_rng(1212).multinomial(n, np.full(n, 1/n), 5000) / n
    previous = archived(dataset, 25, "A")["rank"]
    assert ranks.index.equals(previous.index)
    for layer in LAYERS:
        current = measures(ranks["C", layer])
        controls = {"same-layer single": ranks["single", layer],
                    "C-L9": ranks["C", 9], "A-L9-25": previous}
        for reference, before in controls.items():
            delta = current - measures(before)
            by_work = pd.DataFrame(delta).groupby(work).mean().to_numpy()
            low, high = np.quantile(weights @ by_work, [.025, .975], axis=0)
            for j, metric in enumerate(METRICS):
                yield dict(dataset=dataset, layer=layer, reference=reference, metric=metric,
                           change=delta[:, j].mean(), low=low[j], high=high[j],
                           gained=(delta[:, j] > 0).sum(), lost=(delta[:, j] < 0).sum())


def summarize(dataset, frame):
    assert frame.seconds.eq(5).all() and frame["rank"].between(1, 60).all()
    assert frame["rank"].eq(1).equals(frame.winner.eq(frame.target))
    assert frame.track.ne(frame.target).all()
    assert frame.track.str[:-2].equals(frame.target.str[:-2])
    ranks = frame.pivot(index=ID, columns=["method", "layer"], values="rank").sort_index()
    assert ranks.shape[1] == 2 * len(LAYERS) and not ranks.isna().any().any()
    results = []
    for (method, layer), series in ranks.items():
        results.append(dict(dataset=dataset, method=method, layer=layer, queries=len(series),
                            works=len(series)//6, hits=series.eq(1).sum(),
                            **dict(zip(METRICS, measures(series).mean(0)))))
    return results, list(paired(dataset, ranks)), list(audit(dataset, ranks))


def run(names):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tables = {"metrics": [], "paired": [], "replication": []}
    for name in names:
        records = [row for src, gallery in sides(name) for row in predictions(name, src, gallery)]
        frame = pd.DataFrame(records)
        for table, items in zip(tables.values(), summarize(name, frame), strict=True):
            table.extend(items)
        frame.to_csv(OUTPUT / f"{name}_predictions.csv", index=False)
    for name, records in tables.items():
        data = pd.DataFrame(records)
        data.to_csv(OUTPUT / f"{name}.csv", index=False)
        if name == "metrics":
            print(data[data.method == "C"].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", choices=SETS, default=SETS)
    run(parser.parse_args().dataset)
