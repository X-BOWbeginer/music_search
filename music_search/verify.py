"""Audit split membership and independently replay sampled rankings on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from music_search.cpu import dtw
from music_search.shs import catalog

RESULTS = Path("results")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def reference(raw, size, mean, std):
    """Scatter individual views by timestamp instead of concatenating streams."""
    features = unit((raw - mean) / std)
    merged = np.zeros((len(raw)*5 + 25, 1024), np.float32)
    for i, window in enumerate(features):
        merged[5*i:5*i+25] += window
    return unit(merged[:size])


def check_data():
    labels = catalog()
    split = pd.read_csv(RESULTS / "shs_split.csv")
    assert split.key.nunique() == len(labels) == len(split)
    assert set(split.key) == set(labels)
    clean = split[split.split.isin(["train", "validation"])]
    assert all(not labels[k]["overlap"] for k in clean.key)
    assert not set(clean[clean.split == "train"].work) & set(clean[clean.split == "validation"].work)
    assert clean.video.nunique() == len(clean)
    all_used = split[split.split != "unused"]
    assert all_used.video.nunique() == len(all_used)
    info = json.loads(Path("models/selection.json").read_text(encoding="utf8"))
    assert info["clean_recordings"] == len(clean) and info["full_recordings"] == len(all_used)
    assert all_used.groupby("work").size().min() >= 2
    clips = pd.read_csv("assets/queries.csv")
    assert len(clips) == 1600 and clips.track.nunique() == 160
    assert clips.groupby("track").size().eq(10).all()
    assert clips.groupby("track").start_sample.diff().dropna().ge(80000).all()
    assert clips.active_bins.min() >= 8
    for model in ("triplet", "contrastive", "residual", "full_shs"):
        with np.load(f"models/{model}.npz") as f:
            assert f["std"].shape == f["mean"].shape == (1024,)
            assert np.all(f["std"] > 0) and np.isfinite(f["weights"]).all()
    print("SHS split, model and query checks passed")


def replay(scenario, group):
    legacy = scenario == "legacy60"
    method = "full_shs" if scenario in ("overlap80", "all") else "triplet"
    stats = "assets/covers_dev.npz" if legacy else f"models/{method}.npz"
    with np.load(stats) as f:
        mean, std = f["mean"], f["std"]
    result = []
    for side in ("1", "2"):
        subset = group[group.target.str.endswith(side)]
        gallery = sorted(subset.target.unique())
        assert len(gallery) == (60 if legacy else 80)
        examples = subset[subset.method == "C-L9"].sample(4, random_state=42)
        queries, refs = [], []
        for row in examples.itertuples():
            with np.load(f"data/covers/{row.track}.npz") as f:
                raw = f["queries"][(10 if legacy else 0) + row.region]
                queries.append(unit((raw - mean) / std))
        for key in gallery:
            with np.load(f"data/covers/{key}.npz") as f:
                refs.append(reference(f["views"], int(f["frames"]), mean, std))
        for name, frame in subset.groupby("method"):
            if name == "C-L9":
                weights = None
            else:
                with np.load(f"models/{name}.npz") as f:
                    weights = f["weights"]

            def transform(x):
                if weights is None:
                    return x
                return unit(x * weights if weights.ndim == 1 else x @ weights)

            q = transform(np.concatenate(queries))
            scores = np.empty((len(examples), len(gallery), 3))
            for j, ref in enumerate(refs):
                sim = q @ transform(ref).T
                for i, clip in enumerate(np.split(sim, len(examples))):
                    scores[i, j] = dtw(clip)
            for row, values in zip(examples.itertuples(), scores):
                truth = frame[(frame.track == row.track) & (frame.region == row.region)].iloc[0]
                order = np.argsort(-values[:, 0], kind="stable")
                rank = 1 + np.flatnonzero(order == gallery.index(row.target)).item()
                score, start, end = values[order[0]]
                result.append(dict(scenario=scenario, method=name, track=row.track,
                                   region=row.region, candidates=len(gallery),
                                   rank_ok=rank == truth["rank"], winner_ok=gallery[order[0]] == truth.winner,
                                   time_ok=start/5 == truth.start and end/5 == truth.end,
                                   error=abs(score - truth.score)))
    return result


def verify_study():
    """Check every seed's reported metrics and replay the two exported models."""
    directory = RESULTS / "rank_study"
    info = json.loads((directory / "selection.json").read_text(encoding="utf8"))
    results = pd.read_csv(directory / "rankings.csv.gz")
    assert len(results) == 99200
    assert (results.track.str[:2] == results.target.str[:2]).all()
    assert (results.track.str[-1] != results.winner.str[-1]).all()
    assert (results.track != results.target).all() and (results.start < results.end).all()
    keys = ["pool", "variant", "seed"]
    assert not results.duplicated(keys + ["track", "region"]).any()
    assert results.groupby(keys).size().eq(1600).all()
    metrics = ["r1", "r5", "r10", "mrr"]
    loaded = pd.read_csv(directory / "by_seed.csv").set_index(keys).sort_index()
    scores = results.groupby(keys)["rank"].agg(
        r1=lambda x: (x == 1).mean(), r5=lambda x: (x <= 5).mean(),
        r10=lambda x: (x <= 10).mean(), mrr=lambda x: (1/x).mean())
    pd.testing.assert_frame_equal(loaded[metrics], scores, atol=1e-12, rtol=0)
    original = pd.read_csv(RESULTS / "rankings.csv")
    sample = []
    for pool, scenario in (("filtered", "covers80"), ("all", "overlap80")):
        table = pd.read_csv(directory / f"{pool}.csv").set_index("variant").sort_index()
        by_variant = scores.loc[pool].groupby("variant")
        pd.testing.assert_frame_equal(table[metrics], by_variant.mean(), atol=1e-12, rtol=0)
        np.testing.assert_allclose(table[[k + "_sd" for k in metrics]], by_variant.std(),
                                   rtol=0, atol=1e-12, equal_nan=True)
        subset = results[results.pool == pool]
        frozen = subset[subset.variant == "C-L9"]
        prior = original[(original.scenario == scenario) & (original.method == "C-L9")]
        cols = ["track", "region", "target", "winner", "rank"]
        pd.testing.assert_frame_equal(frozen[cols].reset_index(drop=True),
                                      prior[cols].reset_index(drop=True))
        selected = subset[(subset.seed == info["seeds"][0]) &
                          (subset.variant == info["selected"])].copy()
        selected["variant"] = "rank_" + pool
        sample.extend([frozen, selected])
    replay_rows = pd.concat(sample).rename(columns={"pool": "scenario", "variant": "method"})
    print("Rank study metrics, standard deviations and frozen predictions passed")
    audit_rankings(replay_rows, directory)


def audit_rankings(frame, directory):
    checks = []
    for scenario, group in frame.groupby("scenario"):
        assert (group.track.str[:2] == group.target.str[:2]).all()
        assert (group.track != group.target).all()
        assert (group.track.str[-1] != group.winner.str[-1]).all()
        assert (group.start < group.end).all()
        assert group.groupby("method").size().eq(360 if scenario == "legacy60" else 1600).all()
        checks.extend(replay(scenario, group))
        print("Replayed", scenario)
    audit = pd.DataFrame(checks)
    audit.to_csv(directory / "audit.csv", index=False)
    print(len(audit), "rankings", audit.candidates.sum(), "scores", audit.error.max(), "max error")
    assert audit.rank_ok.all() and audit.winner_ok.all() and audit.time_ok.all()
    assert audit.error.max() < 2e-6


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank-study", action="store_true")
    check_data()
    if parser.parse_args().rank_study:
        verify_study()
    else:
        audit_rankings(pd.read_csv(RESULTS / "rankings.csv"), RESULTS)
