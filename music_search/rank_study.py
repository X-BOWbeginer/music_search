"""Choose the metric rank on SHS and refit each variant on two training pools."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from music_search.train import DenseMetric, EPOCHS, Metric, OUTPUT, update, validate
from music_search.training_data import epoch, load_groups, moments, training_manifest

VARIANTS = ("0", "4", "8", "16", "32", "64", "128", "256", "512", "dense")
SEEDS = (42, 123, 2026)
POOLS = ("filtered", "all")
RESULTS = OUTPUT / "rank_study"
CACHE = Path("data/rank_study")


def build_model(variant, seed):
    torch.manual_seed(seed)
    if variant == "dense":
        return DenseMetric()
    rank = int(variant)
    return Metric(residual=rank > 0, rank=rank)


def checkpoint(pool, variant, seed):
    return CACHE / f"{pool}_{seed}_{variant}.npz"


def settings():
    """Reproduce the original recording split and the order of validation works."""
    frame = training_manifest()
    groups = load_groups(frame)
    subsets = {}
    for split in ("train", "validation"):
        works = sorted(frame.loc[frame.split == split, "work"].unique())
        subsets[split] = {w: groups[w] for w in works}
    assert not subsets["train"].keys() & subsets["validation"].keys()
    subsets["filtered"] = {**subsets["train"], **subsets["validation"]}
    subsets["all"] = groups
    assert [len(subsets[x]) for x in ("train", "validation", *POOLS)] == [40, 10, 50, 116]
    assert [sum(map(len, subsets[x].values())) for x in POOLS] == [1165, 2400]
    return subsets


def fit_grid(groups, stats, seed, stage, epochs, holdout=None):
    """Share each input batch across variants, keeping parameters and Adam states separate."""
    rng = np.random.default_rng(seed)
    models = {v: build_model(v, seed).cuda() for v in VARIANTS}
    optimizers = {v: model.optimizer() for v, model in models.items()}
    rows = []
    for step in range(1, max(epochs.values()) + 1):
        start = time.monotonic()
        records = {v: [] for v in VARIANTS if step <= epochs[v]}
        for batch in epoch(groups, stats, rng):
            for v in records:
                records[v].append(update(models[v], optimizers[v], "contrastive", *batch))
            del batch
        for v, values in records.items():
            data = torch.stack(values).cpu().numpy()
            if not np.isfinite(data).all() or data[:, 1].max() > 2e-6:
                raise ValueError(f"Invalid training scores for {stage} {seed} {v} {step}")
            row = dict(stage=stage, seed=seed, variant=v, epoch=step, updates=len(values),
                       parameters=sum(p.numel() for p in models[v].parameters()),
                       loss=data[:, 0].mean(), max_path_error=data[:, 1].max())
            weights = models[v]().detach()
            if holdout is not None:
                row.update(validate(groups, holdout, stats, weights))
            elif step == epochs[v]:
                np.savez(checkpoint(stage, v, seed), weights=weights.cpu().numpy(),
                         mean=stats[0].cpu().numpy(), std=stats[1].cpu().numpy(), epoch=step)
            rows.append(row)
        pd.DataFrame(rows).to_csv(CACHE / f"{stage}_{seed}.csv", index=False)
        print(stage, seed, "epoch", step, "variants", len(records), "seconds",
              round(time.monotonic() - start, 1), flush=True)
    return pd.DataFrame(rows)


def choose(frame):
    """Select one common epoch per variant using mean SHS MRR across seeds."""
    assert not frame.duplicated(["variant", "seed", "epoch"]).any()
    assert set(frame.seed) == set(SEEDS) and set(frame.variant) == set(VARIANTS)
    assert len(frame) == len(SEEDS) * len(VARIANTS) * EPOCHS
    cols = ["val_mrr", "val_r1", "val_r10"]
    average = frame.groupby(["variant", "epoch"], sort=False)[cols].mean().reset_index()
    best = average.sort_values(["val_mrr", "val_r1", "epoch"], ascending=[False, False, True],
                               kind="stable").drop_duplicates("variant")
    return {"selected": best.iloc[0].variant, "seeds": list(SEEDS),
            "epochs": dict(zip(best.variant, best.epoch.astype(int).tolist())),
            "validation": best.set_index("variant")[cols].to_dict(orient="index")}


def run(resume=False):
    start = time.monotonic()
    torch.set_num_threads(1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    subsets = settings()
    history = []
    epochs = dict.fromkeys(VARIANTS, EPOCHS)
    for stage in ("selection", *POOLS):
        select = stage == "selection"
        groups = subsets["train" if select else stage]
        stats = moments(groups)
        holdout = subsets["validation"] if select else None
        print("Stage", stage, len(groups), "works", flush=True)
        for seed in SEEDS:
            file = CACHE / f"{stage}_{seed}.csv"
            rows = None
            if resume and file.exists():
                saved = pd.read_csv(file, dtype={"variant": str})
                if (saved.groupby("variant").size().to_dict() == epochs and
                        (select or all(checkpoint(stage, v, seed).exists() for v in VARIANTS))):
                    rows = saved
            if rows is None:
                rows = fit_grid(groups, stats, seed, stage, epochs, holdout)
            history.append(rows)
            pd.concat(history).to_csv(RESULTS / "training.csv", index=False)
        if select:
            info = choose(pd.concat(history))
            epochs = info["epochs"]
            (RESULTS / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf8")
            print("Selected on SHS", info, flush=True)
    print("Training finished in", round(time.monotonic()-start, 1), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Reuse completed seed runs with identical settings")
    run(parser.parse_args().resume)
