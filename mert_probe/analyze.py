"""Select raw MERT coordinates on development pairs and test on unseen works."""

import argparse

import numpy as np
import pandas as pd

from mert_probe import CHANNELS, N_SELECTED, RESULTS, SEED
from mert_probe.representations import layer_table, ranks, read, rho, track_scores


def holm(p):
    """Return Holm-adjusted p-values in input order."""
    order = np.argsort(p)
    corrected = np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    return np.minimum(1, corrected[np.argsort(order)])


def permutation_test(a, b, count=10000):
    """Shuffle work labels together across all selected dimensions."""
    left, right = ranks(a), ranks(b)
    observed = (left * right).sum(0)
    rng = np.random.default_rng(SEED)
    exceed = np.zeros(a.shape[1], dtype=int)
    group_exceed = 0
    for i in range(0, count, 100):
        idx = [rng.permutation(len(b)) for _ in range(min(100, count-i))]
        null = np.einsum("ij,bij->bj", left, right[idx])
        exceed += (null >= observed - 1e-12).sum(0)
        group_exceed += (null.mean(1) >= observed.mean() - 1e-12).sum()
    p = (1 + exceed) / (count + 1)
    group_p = (1 + group_exceed) / (count + 1)
    return p, group_p


def discovery(layers, a, b):
    scores = rho(a, b).ravel()
    ids = np.argsort(-scores, kind="stable")[:N_SELECTED]
    dev = np.vstack([a, b]).reshape(2*len(a), -1)
    location = dev.mean(0)
    scale = np.maximum(dev.std(0), 1e-8)
    np.savez(RESULTS / "selection.npz", indices=ids, mean=location, scale=scale,
             track_layer=layers.track_mrr.idxmax(), clip_layer=layers.clip_mrr.idxmax(),
             dev_rho=scores)
    print("Development choices", layers.track_mrr.idxmax(), layers.clip_mrr.idxmax(),
          "rho range", scores[ids].min(), scores[ids].max())


def matched_sets(ids, count=1000):
    """Draw uniform random channel sets with exactly the same layer counts."""
    rng = np.random.default_rng(SEED)
    layers, sizes = np.unique(ids // CHANNELS, return_counts=True)
    for _ in range(count):
        yield np.concatenate([layer*CHANNELS + rng.choice(CHANNELS, n, replace=False)
                               for layer, n in zip(layers, sizes)])


def evaluate(a, b):
    with np.load(RESULTS / "selection.npz") as selected:
        ids = selected["indices"]
        dev = selected["dev_rho"]
        left, right = [(x.reshape(len(x), -1) - selected["mean"]) / selected["scale"]
                       for x in (a, b)]
    scores = rho(a, b).ravel()
    idx = np.arange(len(dev))
    table = pd.DataFrame(dict(layer=idx//CHANNELS+1, channel=idx%CHANNELS,
                              dev_rho=dev, test_rho=scores, selected=np.isin(idx, ids)))
    table.to_csv(RESULTS / "channels.csv", index=False)
    candidates = table.iloc[ids].copy()
    initial, _ = permutation_test(left[:, ids], right[:, ids])
    candidates["holm_10k"] = holm(initial)
    p, group_p = permutation_test(left[:, ids], right[:, ids], count=1000000)
    candidates["p"] = p
    candidates["holm_p"] = holm(p)
    candidates.to_csv(RESULTS / "candidates.csv", index=False)

    def metrics(index):
        summary, _ = track_scores(left[:, index], right[:, index])
        return dict(mean_rho=scores[index].mean(), **summary)

    rows = pd.DataFrame([metrics(ids)] + [metrics(x) for x in matched_sets(ids)])
    rows.index.name = "draw"
    rows.to_csv(RESULTS / "matched_sets.csv")
    print("Group permutation p", group_p, "Holm hits", (holm(p) < .05).sum())
    print(rows.iloc[0], rows.iloc[1:].quantile([.025, .5, .975]))
    pd.DataFrame([dict(permutation_p=group_p, **rows.iloc[0])]).to_csv(
        RESULTS / "group.csv", index=False)


def run(split):
    RESULTS.mkdir(parents=True, exist_ok=True)
    sides = read(split)
    layers, clip_ranks = layer_table(sides)
    layers.to_csv(RESULTS / f"{split}_layers.csv")
    tracks = [name for side in sides for name in side["ids"]]
    pd.DataFrame(dict(track=np.repeat(tracks, 3), region=np.tile(range(3), len(tracks)),
                      **clip_ranks)).to_csv(RESULTS / f"{split}_clip_ranks.csv", index=False)
    a, b = [side["tracks"] for side in sides]
    if split == "dev":
        discovery(layers, a, b)
    else:
        evaluate(a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    run(parser.parse_args().split)
