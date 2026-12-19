"""Screen pairs on development data and compare shared and independent paths."""

import argparse
from itertools import combinations
import json

import numpy as np
import pandas as pd
import torch

from layer_scan import LAYERS, RESULTS
from layer_scan.benchmark import compare, layer_params, save, setup, sides
from layer_scan.prepare import read_layer


def load_scores(split, layer, mode):
    return np.load(RESULTS / split / f"L{layer}-{mode}.npy")


def ranks(scores, targets):
    """Resolve ties by the same stable catalog order as the benchmark."""
    correct = np.take_along_axis(scores, targets[..., None], axis=-1)
    earlier = np.arange(scores.shape[-1]) < targets[..., None]
    return 1 + ((scores > correct) | ((scores == correct) & earlier)).sum(axis=-1)


def select():
    targets = np.array([[ids.index(row["track"][:-1] + ids[0][-1]) for row in src]
                        for src, ids in sides("dev")]).repeat(9, axis=1)
    rows = []
    for mode in ("raw", "z"):
        scores = {k: load_scores("dev", k, mode)[..., 0] for k in LAYERS}
        for a, b in combinations(LAYERS, 2):
            r = ranks((scores[a] + scores[b])/2, targets)
            rows.append((mode, a, b, (r == 1).mean(), (r <= 5).mean(),
                         (r <= 10).mean(), (1/r).mean()))
    table = pd.DataFrame(rows, columns=["mode", "a", "b", "recall1", "recall5", "recall10", "mrr"])
    table = table.sort_values("mrr", ascending=False, kind="stable")
    table.to_csv(RESULTS / "dev_pairs.csv", index=False)
    candidates = [(6, 12), (6, 12, 18, 24)]
    for mode in ("raw", "z"):
        first = table[table["mode"] == mode].iloc[0]
        candidates.append((int(first.a), int(first.b)))
    single = {i: (1/ranks(load_scores("dev", i, "z")[..., 0], targets)).mean() for i in LAYERS}
    candidates.append(tuple(sorted(sorted(single, key=single.get, reverse=True)[:3])))
    groups = list(dict.fromkeys(candidates))
    (RESULTS / "groups.json").write_text(json.dumps(groups))
    print("Development groups", groups)


def late(split, layers, mode):
    """Average song scores and take the interval of the highest-scoring layer."""
    matches = np.stack([load_scores(split, i, mode) for i in layers])
    scores = matches[..., 0]
    best = scores.argmax(axis=0)
    out = np.take_along_axis(matches, best[None, ..., None], axis=0)[0]
    out[..., 0] = scores.mean(axis=0)
    return out


@torch.inference_mode()
def run(split):
    if split == "dev":
        select()
    stats = setup()
    groups = json.loads((RESULTS / "groups.json").read_text())
    for layers in groups + [list(LAYERS)]:
        label = "+".join(map(str, layers)) if len(layers) < 24 else "all"
        banks = None
        for mode in ("raw", "z"):
            name = f"Late{label}-{mode}"
            save(split, name, late(split, layers, mode))
            name = f"Early{label}-{mode}"
            if len(layers) == 24 or (RESULTS / split / f"{name}.csv").exists():
                continue
            if banks is None:
                banks = [read_layer(split, i) for i in layers]
            params = [layer_params(stats, i) for i in layers]
            scores = [compare(src, ids, banks, params, mode) for src, ids in sides(split)]
            save(split, name, scores)
        del banks
    if split == "dev":
        rows = []
        for path in sorted((RESULTS / "dev").glob("*.csv")):
            r = pd.read_csv(path)["rank"]
            rows.append((path.stem, (r == 1).mean(), (r <= 5).mean(), (r <= 10).mean(), (1/r).mean()))
        order = pd.DataFrame(rows, columns=["method", "recall1", "recall5", "recall10", "mrr"])
        order = order.sort_values("mrr", ascending=False, kind="stable")
        order.to_csv(RESULTS / "selection.csv", index=False)
        print("Selected", order.iloc[0].method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    run(parser.parse_args().split)
