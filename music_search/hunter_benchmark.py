"""Compare frozen CoverHunter and MERT on the fixed Covers80 galleries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from music_search.benchmark import METRICS, load_side, measures, rank, retrieve
from music_search.coverhunter import INDEX, LONG, MODES
from music_search.covers import CACHE, REGIONS
from music_search.encoder import FPS
from music_search.hunter_features import setup
from music_search.rank_study import RESULTS, SEEDS, checkpoint

OUTPUT = Path("results/coverhunter")
KEYS = ["track", "region", "target"]


def load_index(tracks):
    from src.eval_testset import _cut_one_line_with_dur

    manifest = pd.read_csv("assets/queries.csv")
    offsets = manifest.pivot(index="track", columns="region", values="start_sample")
    assert list(offsets.columns) == list(range(REGIONS)) and offsets.shape == (160, REGIONS)
    data = {}
    for track, duration in tracks.items():
        with np.load(INDEX / f"{track}.npz") as f, np.load(CACHE / f"{track}.npz") as mert:
            np.testing.assert_array_equal(f["offsets"], offsets.loc[track])
            np.testing.assert_array_equal(f["offsets"], mert["offsets"])
            record = dict(f)
        line = json.dumps(dict(utt=track, dur_s=duration))
        blocks = _cut_one_line_with_dur(line, 135, 135)
        np.testing.assert_array_equal([json.loads(b)["start"] for b in blocks],
                                      np.arange(len(record["official"])) * LONG)
        for name, vectors in record.items():
            if name not in ("starts", "offsets"):
                np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-5)
        data[track] = record
    return data


def score_gallery(queries, gallery, data, durations, reference):
    """Rank recordings by their strongest cosine match over all block pairs."""
    matrix = np.concatenate(queries)
    offsets = np.cumsum([0] + list(map(len, queries)))[:-1]
    paths = np.empty((len(queries), len(gallery), 3))
    for j, track in enumerate(gallery):
        record = data[track]
        scores = matrix @ record[reference].T
        scores = np.maximum.reduceat(scores, offsets, axis=0)
        pos = scores.argmax(axis=1)
        if reference == "official":
            start, length = pos * 135, 135
        else:
            start, length = record["starts"][pos], 5
        paths[:, j, 0] = scores[np.arange(len(pos)), pos]
        paths[:, j, 1] = start * FPS
        paths[:, j, 2] = np.minimum(start + length, durations[track]) * FPS
    return paths


def verify_scores(queries, gallery, data, scores):
    """Compare with the upstream block-pair scorer for all official gallery searches."""
    from src.eval_testset import _generate_dist_matrix

    q = dict(enumerate(queries))
    refs = {t: data[t]["official"] for t in gallery}
    dist, _, _ = _generate_dist_matrix([(i, i) for i in q], q, [(t, t) for t in refs], refs)
    np.testing.assert_allclose(1 - dist, scores, atol=1e-6)
    np.testing.assert_array_equal(np.argsort(dist, kind="stable")[:, 0], scores.argmax(axis=1))
    return float(np.max(np.abs(1 - dist - scores)))


def evaluate_hunter(sides, durations):
    data = load_index(durations)
    rows = []
    errors = {}
    for mode, (key, ref) in {**MODES, "whole": ("official", "official")}.items():
        whole = mode == "whole"
        for sources, gallery in (sides, sides[::-1]):
            queries = [data[t][key] for t in sources]
            if not whole:
                queries = np.concatenate(queries)[:, None, :]
            paths = score_gallery(queries, gallery, data, durations, ref)
            if ref == "official":
                error = verify_scores(queries, gallery, data, paths[:, :, 0])
                errors[mode] = max(errors.get(mode, 0), error)
            rows.extend(rank(paths, sources, gallery, 1 if whole else REGIONS,
                             "whole" if whole else "5s", mode))
        print("Scored CoverHunter", mode)
    return pd.DataFrame(rows), errors


@torch.inference_mode()
def evaluate_dense(sides, pool):
    """Replay the Dense refits and the primary frozen control on identical queries."""
    with np.load(f"models/rank_{pool}.npz") as model:
        stats = tuple(torch.from_numpy(model[k]).cuda() for k in ("mean", "std"))
        deployed = model["weights"]
    features = [load_side(side, stats, False) for side in sides]
    original = pd.read_csv(RESULTS / "rankings.csv.gz")
    original = original[original.pool == pool]
    runs = {}
    seeds = (0, *SEEDS) if pool == "filtered" else SEEDS
    for seed in seeds:
        variant = "dense" if seed else "C-L9"
        weights = None
        if seed:
            with np.load(checkpoint(pool, "dense", seed)) as model:
                for vector, name in zip(stats, ("mean", "std")):
                    np.testing.assert_array_equal(vector.cpu().numpy(), model[name])
                if seed == 42:
                    np.testing.assert_array_equal(model["weights"], deployed)
                weights = torch.from_numpy(model["weights"]).cuda()
        rows = []
        for i in (0, 1):
            paths = retrieve(features[i][0], *features[1-i][1:], weights)
            rows.extend(rank(paths, sides[i], sides[1-i], REGIONS, "5s", variant))
        frame = pd.DataFrame(rows).sort_values(KEYS)
        archived = original[(original.variant == variant) & (original.seed == seed)].sort_values(KEYS)
        for key in [*KEYS, "winner", "rank"]:
            np.testing.assert_array_equal(frame[key], archived[key])
        runs[seed] = frame
        print("Reproduced", pool, variant, seed, len(rows), "target ranks and winners")
    return runs


def summarize(hunter, runs, unfiltered):
    grid = runs[0][KEYS].to_numpy()
    metrics, intervals = [], []
    draws = np.random.default_rng(42).integers(0, 80, size=(10000, 80))

    def record(method, frames, whole=False):
        values = []
        for frame in frames:
            ordered = frame.sort_values(KEYS)
            if not whole:
                np.testing.assert_array_equal(ordered[KEYS], grid)
            assert len(ordered) == (160 if whole else 1600)
            assert ordered["rank"].between(1, 80).all()
            assert ((ordered["rank"] == 1) == (ordered.winner == ordered.target)).all()
            values.append(measures(ordered["rank"]))
        scores = np.mean(values, axis=0)
        metrics.append(dict(query="whole" if whole else "5s", method=method, runs=len(frames),
                            queries=len(scores), mean_hits=scores[:, 0].sum(),
                            **dict(zip(METRICS, scores.mean(0)))))
        return scores

    dense = record("Dense-filtered", [runs[s] for s in SEEDS])
    record("Dense-filtered-42", [runs[42]])
    record("Dense-all", [unfiltered[s] for s in SEEDS])
    record("C-L9", [runs[0]])
    for mode in MODES:
        scores = record(mode, [hunter[hunter.method == mode]])
        delta = (dense - scores).reshape(80, 20, len(METRICS)).mean(1)
        low, high = np.quantile(delta[draws].mean(1), [.025, .975], axis=0)
        for j, metric in enumerate(METRICS):
            intervals.append(dict(method="Dense-filtered", against=mode, metric=metric,
                                  difference=delta[:, j].mean(), low=low[j], high=high[j]))
    record("whole", [hunter[hunter.method == "whole"]], whole=True)
    return pd.DataFrame(metrics), pd.DataFrame(intervals)


def run():
    setup()
    durations = pd.read_csv("assets/covers80.csv").set_index("track").seconds.to_dict()
    sides = [sorted(t for t in durations if t.endswith(s)) for s in ("1", "2")]
    assert list(map(len, sides)) == [80, 80]
    hunter, errors = evaluate_hunter(sides, durations)
    filtered = evaluate_dense(sides, "filtered")
    unfiltered = evaluate_dense(sides, "all")
    metrics, paired = summarize(hunter, filtered, unfiltered)
    OUTPUT.mkdir(exist_ok=True)
    hunter.to_csv(OUTPUT / "rankings.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    paired.to_csv(OUTPUT / "paired.csv", index=False)
    print("Maximum score errors against upstream", errors)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    run()
