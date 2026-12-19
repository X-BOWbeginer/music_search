"""Read unprojected MERT states from the shared 10-second extraction."""

import hashlib

import numpy as np
from scipy.stats import rankdata

from dataset import MANIFEST, RATE, tracks
from multi_search import cache_dir, starts
from mert_probe import CHANNELS, LAYERS


def read(split):
    """Return paired sides in official song order, isolating queries from tracks."""
    rows = tracks(split)
    signature = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    sides = []
    for side in "12":
        ids, bank, queries, means = [], [], [], []
        for row in rows:
            name = row["track"]
            if not name.endswith(side):
                continue
            ids.append(name)
            with np.load(cache_dir(10) / f"{name}.npz") as cache:
                assert cache["manifest"] == signature and cache["width"] == 10
                segments = cache["layers"]
                n = len(starts(round(float(row["seconds"])*RATE), 75, 10))
                assert segments.shape == (n, LAYERS, CHANNELS)
                # The query array starts with one 10 s clip per region, followed
                # by the five overlapping segments of each 20 s query.
                q = cache["query_layers"]
                assert q.shape == (18, LAYERS, CHANNELS)
                queries.append(q[:3])
                bank.append(segments)
                means.append(segments[::4].mean(axis=0))
        sides.append(dict(ids=ids, windows=bank, query=np.concatenate(queries),
                          tracks=np.stack(means)))
    assert [i[:2] for i in sides[0]["ids"]] == [i[:2] for i in sides[1]["ids"]]
    return sides


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def ranks(x):
    """Center and normalize each channel's ranks across songs."""
    centered = rankdata(x, axis=0) - (len(x) + 1)/2
    return centered / np.maximum(np.linalg.norm(centered, axis=0), 1e-10)


def rho(a, b):
    return (ranks(a) * ranks(b)).sum(axis=0)


def track_scores(a, b):
    """Two directions per work. Rank one known version against the other list."""
    sim = unit(a) @ unit(b).T
    return rank_metrics(np.vstack((sim, sim.T)), np.tile(np.arange(len(a)), 2))


def rank_metrics(sim, truth):
    order = np.argsort(-sim, axis=1, kind="stable")
    rank = (order == truth[:, None]).argmax(axis=1) + 1
    hit = sim[np.arange(len(sim)), truth]
    off = sim[np.arange(sim.shape[1])[None, :] != truth[:, None]].reshape(len(sim), -1)
    win = (hit[:, None] > off).mean() + .5*(hit[:, None] == off).mean()
    return dict(recall1=(rank == 1).mean(), recall5=(rank <= 5).mean(), mrr=(1/rank).mean(),
                pair_win=win, same=hit.mean(), other=off.mean()), rank


def passage_scores(sides, layer):
    """Maximize segment cosine within each candidate track, in both directions."""
    all_scores = []
    for src, dst in (sides, sides[::-1]):
        query = unit(np.ascontiguousarray(src["query"][:, layer]))
        lengths = [len(x) for x in dst["windows"]]
        offsets = np.cumsum([0] + lengths[:-1])
        bank = unit(np.concatenate([x[:, layer] for x in dst["windows"]]))
        all_scores.append(np.maximum.reduceat(query @ bank.T, offsets, axis=1))
    truth = np.tile(np.repeat(np.arange(len(lengths)), 3), 2)
    return rank_metrics(np.vstack(all_scores), truth)


def layer_table(sides):
    """Compute retrieval from full recordings and short independent queries."""
    import pandas as pd
    a, b = [side["tracks"] for side in sides]
    consistency = rho(a, b)
    rows, ranks_by_layer = [], {}
    for layer in range(LAYERS):
        tracks_out, _ = track_scores(a[:, layer], b[:, layer])
        passages, rank = passage_scores(sides, layer)
        rows.append(dict(layer=layer+1, mean_rho=consistency[layer].mean(),
                         **{"track_"+k: v for k, v in tracks_out.items()},
                         **{"clip_"+k: v for k, v in passages.items()}))
        ranks_by_layer[f"layer_{layer+1}"] = rank
    return pd.DataFrame(rows).set_index("layer"), ranks_by_layer
