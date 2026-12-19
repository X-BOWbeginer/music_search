"""Score every SHS rank and seed against the same two Covers80 galleries."""
import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch

from music_search.benchmark import METRICS, load_side, measures, rank, retrieve
from music_search.covers import REGIONS
from music_search.rank_study import CACHE, POOLS, RESULTS, SEEDS, VARIANTS, checkpoint
from music_search.shs import title
from music_search.train import MODELS

BASELINE = "C-L9"


def prepare(pool, info):
    """Validate the common calibration and the preselected refit epochs."""
    params = {}
    original = "residual" if pool == "filtered" else "full_shs"
    with np.load(MODELS / f"{original}.npz") as previous:
        stats = previous["mean"], previous["std"]
    for variant in VARIANTS:
        for seed in SEEDS:
            path = checkpoint(pool, variant, seed)
            with np.load(path) as model:
                for i, key in enumerate(("mean", "std")):
                    np.testing.assert_array_equal(model[key], stats[i])
                assert int(model["epoch"]) == info["epochs"][variant]
                w = model["weights"]
                assert w.shape == ((1024,) if variant == "0" else (1024, 1024))
                assert np.isfinite(w).all()
                params[variant, seed] = torch.from_numpy(w)
    return tuple(torch.from_numpy(x).cuda() for x in stats), params


def archived_rankings(pool, params):
    """Reuse the original frozen and seed-42 predictions for identical transforms."""
    scenario, method = (("covers80", "residual") if pool == "filtered"
                        else ("overlap80", "full_shs"))
    archived = pd.read_csv(RESULTS.parent / "rankings.csv", float_precision="round_trip")
    previous = archived[archived.scenario == scenario]
    matched = {BASELINE: BASELINE}
    with np.load(MODELS / f"{method}.npz") as reference:
        if np.array_equal(params["32", 42].numpy(), reference["weights"]):
            matched[method] = "32"
    rows = previous[previous.method.isin(matched)].copy()
    assert len(rows) == 1600 * len(matched)
    rows["scenario"] = pool
    rows["method"] = rows.method.map(matched)
    rows.insert(0, "seed", np.where(rows.method == BASELINE, 0, 42))
    return rows


@torch.inference_mode()
def evaluate(pool, tracks, info, resume=False):
    stats, params = prepare(pool, info)
    cache = CACHE / f"{pool}_rankings.csv.gz"
    if resume and cache.exists() and all(
            cache.stat().st_mtime > checkpoint(pool, v, s).stat().st_mtime for v, s in params):
        print("Reusing", pool, "rankings", flush=True)
        return pd.read_csv(cache, float_precision="round_trip")
    sides = [sorted(tracks[tracks.track.str.endswith(s)].track) for s in ("1", "2")]
    assert list(map(len, sides)) == [80, 80]
    data = [load_side(side, stats, False) for side in sides]
    previous = archived_rankings(pool, params) if resume else pd.DataFrame()
    reused = set(zip(previous.method, previous.seed)) if len(previous) else set()
    if reused:
        print("Reusing", pool, sorted(reused), flush=True)
    rows = previous.to_dict("records")
    start = time.monotonic()
    for (name, seed), tensor in [((BASELINE, 0), None), *params.items()]:
        if (name, seed) in reused:
            continue
        weights = None if tensor is None else tensor.cuda()
        for i in (0, 1):
            q = data[i][0]
            bank, offsets = data[1-i][1:]
            paths = retrieve(q, bank, offsets, weights)
            for result in rank(paths, sides[i], sides[1-i], REGIONS, pool, name):
                rows.append(dict(seed=seed, **result))
        if seed in (0, SEEDS[-1]):
            print("Scored", pool, name, round(time.monotonic()-start, 1), "seconds", flush=True)
    frame = pd.DataFrame(rows).rename(columns={"scenario": "pool", "method": "variant"})
    frame.to_csv(cache, index=False)
    return frame


def aggregate(frame, info):
    """Average the metrics of independent runs without combining predictions."""
    grid = pd.read_csv("assets/queries.csv").sort_values(["track", "region"])
    assert len(grid) == 1600 and grid.track.str[:2].nunique() == 80
    per_seed, summary, works = [], [], {}
    for pool in POOLS:
        side = frame[frame.pool == pool]
        for v in (BASELINE, *VARIANTS):
            seeds = (0,) if v == BASELINE else SEEDS
            cube = []
            subset = side[side.variant == v]
            assert len(subset) == len(seeds)*len(grid)
            for seed in seeds:
                run = subset[subset.seed == seed].sort_values(["track", "region"])
                assert run[["track", "region"]].reset_index(drop=True).equals(
                    grid[["track", "region"]].reset_index(drop=True))
                assert run["rank"].between(1, 80).all()
                assert ((run["rank"] == 1) == (run.winner == run.target)).all()
                scores = measures(run["rank"])
                per_seed.append(dict(pool=pool, variant=v, seed=seed,
                                     **dict(zip(METRICS, scores.mean(0)))))
                cube.append(scores.reshape(80, 20, len(METRICS)))
            cube = np.stack(cube)
            works[pool, v] = cube.mean(axis=(0, 2))
            values = cube.mean(axis=(1, 2))
            row = dict(pool=pool, variant=v, epoch=info["epochs"].get(v, 0),
                       selected=v == info["selected"], runs=len(seeds), queries_per_run=len(grid))
            for i, metric in enumerate(METRICS):
                row[metric] = values[:, i].mean()
                row[metric + "_sd"] = values[:, i].std(ddof=1) if len(seeds) > 1 else np.nan
            summary.append(row)
    return pd.DataFrame(per_seed), pd.DataFrame(summary), works


def paired(works, tracks):
    """Resample whole works after averaging seed-matched differences."""
    source = pd.read_csv(RESULTS.parent / "shs_split.csv")
    titles = {title(x) for x in source.loc[source.split == "overlap", "title"]}
    gallery = tracks.sort_values("track").drop_duplicates("track")
    names = gallery.name.str.split("/").str[0].map(title).to_numpy().reshape(80, 2)
    assert (names[:, 0] == names[:, 1]).all()
    shared = np.isin(names[:, 0], list(titles))
    rows = []

    def compare(label, variant, delta, subset="all"):
        draws = np.random.default_rng(42).integers(0, len(delta), (10000, len(delta)))
        low, high = np.quantile(delta[draws].mean(1), [.025, .975], axis=0)
        for i, metric in enumerate(METRICS):
            rows.append(dict(comparison=label, variant=variant, subset=subset, works=len(delta),
                             metric=metric, difference=delta[:, i].mean(), low=low[i], high=high[i]))

    for v in (BASELINE, *VARIANTS):
        for pool in POOLS:
            for ref in (BASELINE, "32"):
                if v != ref:
                    compare(f"{pool} minus {ref}", v, works[pool, v] - works[pool, ref])
        gap = works["all", v] - works["filtered", v]
        compare("all minus filtered", v, gap)
        compare("all minus filtered", v, gap[shared], "matching title")
        compare("all minus filtered", v, gap[~shared], "other title")
    return pd.DataFrame(rows)


def run(resume=False):
    info = json.loads((RESULTS / "selection.json").read_text(encoding="utf8"))
    tracks = pd.read_csv("assets/covers80.csv")
    frame = pd.concat([evaluate(pool, tracks, info, resume) for pool in POOLS], ignore_index=True)
    assert len(frame) == 2 * (1 + len(VARIANTS)*len(SEEDS)) * 1600
    per_seed, summary, works = aggregate(frame, info)
    intervals = paired(works, tracks)
    frame.to_csv(RESULTS / "rankings.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    intervals.to_csv(RESULTS / "paired.csv", index=False)
    per_seed.to_csv(RESULTS / "by_seed.csv", index=False)
    for pool in POOLS:
        summary[summary.pool == pool].to_csv(RESULTS / f"{pool}.csv", index=False)
        # Keep a fixed seed for deployment, independent of the test scores.
        shutil.copyfile(checkpoint(pool, info["selected"], SEEDS[0]), MODELS / f"rank_{pool}.npz")
    print(summary[["pool", "variant", "epoch", "selected", *METRICS]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Reuse rankings with unchanged inputs")
    run(parser.parse_args().resume)
