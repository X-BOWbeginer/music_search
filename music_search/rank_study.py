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


def cached_rows(stage, seed, epochs, stats):
    """Reuse completed variants independently, including partially finished grids."""
    path = CACHE / f"{stage}_{seed}.csv"
    if not path.exists():
        return []
    saved = pd.read_csv(path, dtype={"variant": str}, float_precision="round_trip")
    rows = []
    for v, part in saved.groupby("variant", sort=False):
        if list(part.epoch) != list(range(1, epochs[v] + 1)):
            continue
        if stage != "selection":
            file = checkpoint(stage, v, seed)
            if not file.exists():
                continue
            with np.load(file) as data:
                if int(data["epoch"]) != epochs[v]:
                    continue
                for key, value in zip(("mean", "std"), stats):
                    np.testing.assert_array_equal(data[key], value.cpu().numpy())
                assert np.isfinite(data["weights"]).all()
        assert (part.stage == stage).all() and (part.seed == seed).all()
        rows.extend(part.to_dict("records"))
    return rows


def fit_grid(groups, stats, seed, stage, epochs, holdout=None, resume=False):
    """Share each input batch across variants, keeping parameters and Adam states separate."""
    rng = np.random.default_rng(seed)
    rows = cached_rows(stage, seed, epochs, stats) if resume else []
    done = {row["variant"] for row in rows}
    if done:
        print("Reusing", stage, seed, [v for v in VARIANTS if v in done], flush=True)
    models = {v: build_model(v, seed).cuda() for v in VARIANTS if v not in done}
    if not models:
        return pd.DataFrame(rows)
    optimizers = {v: model.optimizer() for v, model in models.items()}
    state_file = CACHE / f"{stage}_{seed}.pt"
    first = 1
    if resume and state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        assert state["epochs"] == epochs
        for v, model in models.items():
            model.load_state_dict(state["models"][v])
            optimizers[v].load_state_dict(state["optimizers"][v])
        rng.bit_generator.state = state["rng"]
        first = state["step"] + 1
        rows.extend(row for row in state["rows"] if row["variant"] in models)
        del state
    last = max(epochs[v] for v in models)
    for step in range(first, last + 1):
        start = time.monotonic()
        records = {v: [] for v in models if step <= epochs[v]}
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
        if step < last:
            pending = [v for v in models if step < epochs[v]]
            state = dict(step=step, epochs=epochs, rng=rng.bit_generator.state,
                         rows=[{k: a.item() if isinstance(a, np.generic) else a
                                for k, a in row.items()} for row in rows],
                         models={v: models[v].state_dict() for v in pending},
                         optimizers={v: optimizers[v].state_dict() for v in pending})
            temp = state_file.with_suffix(".tmp")
            torch.save(state, temp)
            temp.replace(state_file)
            del state
        else:
            state_file.unlink(missing_ok=True)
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
            rows = fit_grid(groups, stats, seed, stage, epochs, holdout, resume)
            history.append(rows)
            pd.concat(history).to_csv(RESULTS / "training.csv", index=False)
        if select:
            info = choose(pd.concat(history))
            epochs = info["epochs"]
            target = RESULTS / "selection.json"
            if resume and target.exists():
                assert info == json.loads(target.read_text(encoding="utf8"))
            else:
                target.write_text(json.dumps(info, indent=2), encoding="utf8")
            print("Selected on SHS", info, flush=True)
    print("Training finished in", round(time.monotonic()-start, 1), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs and saved epoch states")
    run(parser.parse_args().resume)
