"""Run the preselected SHS models and frozen C-L9 on matched Covers80 queries."""
import json
import time

import numpy as np
import pandas as pd
import torch

from music_search.covers import CACHE, REGIONS
from music_search.encoder import FPS, WIDTH, fuse, standardize
from music_search.gpu import align
from music_search.metric import reweight
from music_search.train import METHODS, MODELS, OUTPUT

METRICS = ["r1", "r5", "r10", "mrr"]
SCENARIOS = ("covers80", "legacy60", "overlap80")


def load_settings(scenario):
    """Use the same normalizer within each baseline and learned comparison."""
    checkpoints = ["full_shs"] if scenario == "overlap80" else METHODS
    gains = {"C-L9": None}
    with np.load("assets/covers_dev.npz") as f:
        stats = (f["mean"], f["std"]) if scenario == "legacy60" else None
    for method in checkpoints:
        with np.load(MODELS / f"{method}.npz") as model:
            if stats is None:
                stats = model["mean"], model["std"]
            if scenario != "legacy60":
                for value, key in zip(stats, ("mean", "std")):
                    np.testing.assert_array_equal(value, model[key])
            gains[method] = torch.from_numpy(model["weights"]).cuda()
    return tuple(torch.from_numpy(x).cuda() for x in stats), gains


def load_side(tracks, stats, legacy):
    refs, clips = [], []
    for track in tracks:
        with np.load(CACHE / f"{track}.npz") as f:
            refs.append(fuse(torch.from_numpy(f["views"]).cuda(), int(f["frames"]), stats))
            raw = f["queries"]
            clips.append(raw[REGIONS:] if legacy else raw[:REGIONS])
    queries = standardize(torch.from_numpy(np.concatenate(clips)).cuda(), stats)
    return queries, torch.cat(refs), np.cumsum([0] + list(map(len, refs)))


@torch.no_grad()
def retrieve(queries, bank, offsets, weights, batch_size=24):
    q = queries if weights is None else reweight(queries, weights)
    r = bank if weights is None else reweight(bank, weights)
    results = []
    for batch in q.split(batch_size):
        starts = np.arange(len(batch) + 1) * WIDTH
        scores = batch.flatten(0, 1) @ r.T
        results.append(align(scores, starts, offsets).cpu().numpy())
        del scores
    return np.concatenate(results)


def rank(paths, sources, gallery, regions, scenario, method):
    assert paths.shape == (len(sources) * regions, len(gallery), 3)
    assert np.isfinite(paths).all()
    order = np.argsort(-paths[:, :, 0], axis=1, kind="stable")
    for j, row in enumerate(order):
        i, region = divmod(j, regions)
        assert gallery[i][:-1] == sources[i][:-1] and sources[i] != gallery[i]
        score, start, end = paths[j, row[0]]
        yield dict(scenario=scenario, method=method, track=sources[i], region=region,
                   target=gallery[i], winner=gallery[row[0]], rank=int(np.flatnonzero(row == i)[0])+1,
                   score=score, target_score=paths[j, i, 0], start=start/FPS, end=end/FPS)


def measures(ranks):
    r = ranks.to_numpy()
    return np.stack([r <= 1, r <= 5, r <= 10, 1/r], axis=1)


def summarize(frame):
    metrics, intervals = [], []
    for scenario, subset in frame.groupby("scenario", sort=False):
        baseline = subset[subset.method == "C-L9"].sort_values(["track", "region"])
        works = baseline.track.str[:2].nunique()
        assert len(baseline) == (360 if scenario == "legacy60" else 1600)
        rng = np.random.default_rng(42)
        draws = rng.integers(0, works, (10000, works))
        for method, group in subset.groupby("method", sort=False):
            group = group.sort_values(["track", "region"])
            assert group[["track", "region", "target"]].to_numpy().tolist() == (
                baseline[["track", "region", "target"]].to_numpy().tolist())
            values = measures(group["rank"])
            metrics.append(dict(scenario=scenario, method=method, works=works,
                                queries=len(group), hits=int(values[:, 0].sum()),
                                **dict(zip(METRICS, values.mean(0)))))
            if method == "C-L9":
                continue
            delta = values - measures(baseline["rank"])
            grouped = delta.reshape(works, -1, 4).mean(1)
            low, high = np.quantile(grouped[draws].mean(1), [.025, .975], axis=0)
            for i, name in enumerate(METRICS):
                intervals.append(dict(scenario=scenario, method=method, metric=name,
                                      difference=delta[:, i].mean(), low=low[i], high=high[i],
                                      gained=(delta[:, i] > 0).sum(), lost=(delta[:, i] < 0).sum()))
    return pd.DataFrame(metrics), pd.DataFrame(intervals)


def compare_archive(frame):
    baseline = frame[(frame.scenario == "legacy60") & (frame.method == "C-L9")]
    archived = pd.read_csv("assets/legacy_ranks.csv")
    paired = baseline.merge(archived, on=["track", "region", "target"],
                            suffixes=("", "_old"), validate="one_to_one")
    assert len(paired) == 360
    return {"rank_changes": int((paired["rank"] != paired.rank_old).sum()),
            "winner_changes": int((paired.winner != paired.winner_old).sum())}


@torch.inference_mode()
def run():
    start = time.monotonic()
    OUTPUT.mkdir(exist_ok=True)
    selection = json.loads((MODELS / "selection.json").read_text(encoding="utf-8"))
    tracks = pd.read_csv("assets/covers80.csv")
    rows = []
    for scenario in SCENARIOS:
        legacy = scenario == "legacy60"
        use = tracks[tracks.split == "test"] if legacy else tracks
        stats, gains = load_settings(scenario)
        sides = [sorted(use[use.track.str.endswith(s)].track) for s in ("1", "2")]
        assert len(sides[0]) == len(sides[1]) == (60 if legacy else 80)
        data = [load_side(side, stats, legacy) for side in sides]
        for method, weights in gains.items():
            for i in (0, 1):
                queries = data[i][0]
                bank, offsets = data[1-i][1:]
                paths = retrieve(queries, bank, offsets, weights)
                rows.extend(rank(paths, sides[i], sides[1-i], 3 if legacy else REGIONS,
                                 scenario, method))
        del data, queries, bank
        print("Scored", scenario, "elapsed", round(time.monotonic()-start, 1))
    frame = pd.DataFrame(rows)
    metrics, intervals = summarize(frame)
    frame.to_csv(OUTPUT / "rankings.csv", index=False)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    intervals.to_csv(OUTPUT / "paired.csv", index=False)
    info = dict(selected=selection["selected"], legacy=compare_archive(frame),
                elapsed_seconds=time.monotonic()-start, torch_version=torch.__version__)
    (OUTPUT / "benchmark.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))
    print(info)


if __name__ == "__main__":
    run()
