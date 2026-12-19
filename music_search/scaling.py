"""Measure how the number of labelled SHS works affects the Dense retriever."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from music_search.metric import DIM, search
from music_search.rank_study import SEEDS
from music_search.train import DenseMetric, OUTPUT, objective, update
from music_search.training_data import (
    BATCH, load_groups, make_batch, moments, training_manifest, validation,
)

SIZES = (24, 28, 32, 36, 40)
STEPS = 99
EPOCHS = 30
TEST_EPOCHS = (7, 30)
CACHE = Path("data/scaling")
RESULTS = OUTPUT / "scaling"


def work_order(groups, seed):
    return np.random.default_rng(seed).permutation(sorted(groups)).tolist()


def plan(seed, step, size):
    """Shared priorities and random draws keep overlapping examples paired."""
    rng = np.random.default_rng([seed, step, 1])
    for _ in range(STEPS):
        draws = rng.random((max(SIZES), 4))
        chosen = np.argsort(draws[:size, 0])[:BATCH]
        yield chosen, draws[chosen, 1:]


def pairs(groups, order):
    """Prefer an alternate artist when choosing the positive recording."""
    options = []
    for work in order:
        items = groups[work]
        choices = []
        for source in items:
            other = [item for item in items if item.key != source.key]
            preferred = [item for item in other if item.artist != source.artist]
            choices.append((source, preferred or other))
        options.append(choices)
    return options


def sample(options, chosen, draws, stats):
    clips, tracks = [], []
    for index, (a, b, c) in zip(chosen, draws):
        choices = options[index]
        item, positives = choices[int(a * len(choices))]
        clips.append(item.frames[item.active[int(b * len(item.active))]])
        tracks.append(positives[int(c * len(positives))])
    return make_batch(clips, tracks, stats)


@torch.no_grad()
def evaluate(groups, holdout, stats, weights):
    """Retain all 300 ranks and the hard-negative validation loss."""
    ranks, losses = [], []
    for query, refs, offsets in validation(groups, holdout, stats):
        result, sim = search(query, refs, offsets, weights)
        del sim
        scores = result[:, :, 0]
        target = torch.arange(len(holdout), device=scores.device).repeat_interleave(5)
        order = scores.argsort(dim=1, descending=True, stable=True)
        ranks.append(1 + (order == target[:, None]).int().argmax(1))
        positive = scores.gather(1, target[:, None])
        scores.scatter_(1, target[:, None], -torch.inf)
        logits = torch.cat([positive, scores.topk(5, dim=1).values], dim=1)
        losses.append(objective(logits, "contrastive"))
        del query, refs
    ranks = torch.cat(ranks).cpu().numpy()
    metrics = dict(val_loss=torch.stack(losses).mean().item(), val_r1=np.mean(ranks == 1),
                   val_r10=np.mean(ranks <= 10), val_mrr=np.mean(1 / ranks))
    return metrics, ranks


def train_epoch(model, optimizer, options, stats, seed, step, size):
    previous = model.matrix.detach().clone()
    records = []
    for chosen, draws in plan(seed, step, size):
        batch = sample(options, chosen, draws, stats)
        values = update(model, optimizer, "contrastive", *batch)
        records.append(torch.cat((values, model.matrix.grad.norm().reshape(1))))
        del batch
    records = torch.stack(records).cpu().numpy()
    if not np.isfinite(records).all() or records[:, 1].max() > 2e-6:
        raise ValueError("Invalid training score or gradient")
    matrix = model.matrix.detach()
    eye = torch.eye(DIM, device=matrix.device)
    change = (matrix - previous).norm() / previous.norm()
    distance = (matrix - eye).norm() / eye.norm()
    return dict(train_loss=records[:, 0].mean(), max_path_error=records[:, 1].max(),
                grad_norm=records[:, 2].mean(), relative_change=change.item(),
                from_identity=distance.item())


def snapshot(seed, size, step):
    return CACHE / f"{seed}_{size}_{step:02d}.npz"


def save_state(path, step, model, optimizer, rows):
    state = dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 rows=[{k: x.item() if isinstance(x, np.generic) else x for k, x in row.items()}
                       for row in rows])
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def run(cpu_cache=False):
    start = time.monotonic()
    torch.set_num_threads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True, parents=True)
    frame = training_manifest()
    keep = frame[frame.split.isin(["train", "validation"])]
    assert not keep.overlap.any() and len(keep) == 1165
    groups = load_groups(keep)
    val_ids = set(keep.loc[keep.split == "validation", "work"])
    train = {k: v for k, v in sorted(groups.items()) if k not in val_ids}
    held = {k: v for k, v in sorted(groups.items()) if k in val_ids}
    assert len(train) == 40 and len(held) == 10
    settings, membership, controls = {}, [], []
    for seed in SEEDS:
        order = work_order(train, seed)
        core = {k: train[k] for k in order[:min(SIZES)]}
        stats = moments(core)
        settings[seed] = pairs(train, order), stats
        np.savez(CACHE / f"stats_{seed}.npz", mean=stats[0].cpu().numpy(), std=stats[1].cpu().numpy())
        for i, work in enumerate(order):
            membership.append(dict(seed=seed, position=i+1, work=work, recordings=len(train[work])))
        control, _ = evaluate(train, held, stats, torch.eye(DIM, device="cuda"))
        controls.append(dict(seed=seed, **control))
    pd.DataFrame(membership).to_csv(RESULTS / "subsets.csv", index=False)
    pd.DataFrame(controls).to_csv(RESULTS / "controls.csv", index=False)
    torch.cuda.empty_cache()
    if not cpu_cache and torch.cuda.mem_get_info()[0] > 5 * 2**30:
        for items in groups.values():
            for item in items:
                item.frames = item.frames.cuda()
        print("Cached training and validation frames on GPU", flush=True)
    history = {}
    for seed in SEEDS:
        for size in SIZES:
            path = CACHE / f"{seed}_{size}.pt"
            rows = torch.load(path, map_location="cpu", weights_only=True)["rows"] if path.exists() else []
            history[seed, size] = rows
    for step in range(1, EPOCHS + 1):
        for seed in SEEDS:
            options, stats = settings[seed]
            for size in SIZES:
                rows = history[seed, size]
                if len(rows) >= step:
                    continue
                path = CACHE / f"{seed}_{size}.pt"
                model = DenseMetric().cuda()
                optimizer = model.optimizer()
                if step > 1:
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    assert saved["step"] == step-1
                    model.load_state_dict(saved["model"])
                    optimizer.load_state_dict(saved["optimizer"])
                    del saved
                row = train_epoch(model, optimizer, options, stats, seed, step, size)
                val, ranks = evaluate(train, held, stats, model().detach())
                np.savez(snapshot(seed, size, step), weights=model.matrix.detach().cpu().numpy(),
                         ranks=ranks.astype(np.uint8).reshape(6, 10, 5), works=list(held))
                row.update(seed=seed, works=size, epoch=step, updates=step*STEPS, **val)
                rows.append(row)
                save_state(path, step, model, optimizer, rows)
                del optimizer, model
                table = pd.DataFrame([r for items in history.values() for r in items])
                table.to_csv(RESULTS / "training.csv", index=False)
                print(step, seed, size, "MRR", round(float(val["val_mrr"]), 4),
                      "elapsed", round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-cache", action="store_true", help="Keep source frames in host memory")
    run(parser.parse_args().cpu_cache)
