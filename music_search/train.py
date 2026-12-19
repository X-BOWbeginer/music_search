"""Choose a retrieval metric on SHS and refit before touching Covers80."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from music_search.metric import DIM, search, training_scores
from music_search.training_data import (
    SEED, epoch, load_groups, moments, training_manifest, validation,
)

OUTPUT = Path("results")
MODELS = Path("models")
EPOCHS = 8
METHODS = ("triplet", "contrastive", "residual")
LR = 0.008
PENALTY = 0.01
TEMPERATURE = 0.05
MARGIN = 0.1
RANK = 32
MATRIX_LR = 0.0005


class Metric(torch.nn.Module):
    """A diagonal metric with an optional low-rank linear correction."""

    def __init__(self, residual=False, rank=RANK):
        super().__init__()
        self.log_gain = torch.nn.Parameter(torch.zeros(DIM))
        if residual:
            self.left = torch.nn.Parameter(torch.randn(DIM, rank) / DIM**0.5)
            self.right = torch.nn.Parameter(torch.zeros(rank, DIM))

    def forward(self):
        gains = self.log_gain.exp()
        if hasattr(self, "left"):
            return torch.diag(gains) + self.left @ self.right
        return gains

    def optimizer(self):
        optimizer = torch.optim.Adam([self.log_gain], lr=LR)
        if hasattr(self, "left"):
            optimizer.add_param_group(dict(params=[self.left, self.right], lr=MATRIX_LR))
        return optimizer

    def penalty(self):
        return PENALTY * self.log_gain.square().mean()


class DenseMetric(torch.nn.Module):
    """An unconstrained square matrix initialized to the identity."""

    def __init__(self):
        super().__init__()
        self.matrix = torch.nn.Parameter(torch.eye(DIM))

    def forward(self):
        return self.matrix

    def optimizer(self):
        return torch.optim.Adam([self.matrix], lr=MATRIX_LR)

    def penalty(self):
        return 0.0


def objective(scores, method):
    if method == "triplet":
        return F.relu(MARGIN + scores[:, 1] - scores[:, 0]).mean()
    if method in ("contrastive", "residual"):
        labels = torch.zeros(len(scores), dtype=torch.long, device=scores.device)
        return F.cross_entropy(scores / TEMPERATURE, labels)
    raise ValueError(method)


@torch.no_grad()
def validate(groups, holdout, stats, weights):
    ranks = []
    for query, refs, offsets in validation(groups, holdout, stats):
        results, sim = search(query, refs, offsets, weights)
        del sim
        order = results[:, :, 0].argsort(dim=1, descending=True, stable=True)
        target = torch.arange(len(holdout), device="cuda").repeat_interleave(5)
        ranks.extend((1 + (order == target[:, None]).int().argmax(1)).cpu().tolist())
    values = np.array(ranks)
    return dict(val_mrr=float(np.mean(1 / values)), val_r1=float(np.mean(values == 1)),
                val_r10=float(np.mean(values <= 10)))


def update(model, optimizer, method, q, r, offsets):
    scores, error = training_scores(q, r, offsets, model(), 1 if method == "triplet" else 5)
    ranking = objective(scores, method)
    loss = ranking + model.penalty()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return torch.stack((ranking.detach(), error))


def fit(groups, stats, method, epochs, stage, history, holdout=None):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    model = Metric(method == "residual").cuda()
    optimizer = model.optimizer()
    for step in range(1, epochs + 1):
        start = time.monotonic()
        records = []
        for q, r, offsets in epoch(groups, stats, rng):
            records.append(update(model, optimizer, method, q, r, offsets))
            del q, r
        values = torch.stack(records).cpu().numpy()
        if not np.isfinite(values).all() or values[:, 1].max() > 2e-6:
            raise ValueError("Invalid alignment reconstruction or gradient")
        weights = model().detach()
        record = dict(stage=stage, method=method, epoch=step, updates=len(records),
                      loss=values[:, 0].mean(), max_path_error=values[:, 1].max(),
                      fit_seconds=time.monotonic() - start)
        if holdout:
            record.update(validate(groups, holdout, stats, weights))
        history.append(record)
        pd.DataFrame(history).to_csv(OUTPUT / "training.csv", index=False)
        print(stage, method, step, "loss", round(float(record["loss"]), 5),
              "validation MRR", round(record.get("val_mrr", 0), 5),
              "time", round(time.monotonic() - start, 2), flush=True)
    return weights


def export(name, stats, weights):
    np.savez(MODELS / f"{name}.npz", mean=stats[0].cpu().numpy(),
             std=stats[1].cpu().numpy(), weights=weights.cpu().numpy())


def run():
    start = time.monotonic()
    torch.set_num_threads(1)
    OUTPUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    frame = training_manifest()
    frame[["key", "work", "video", "title", "artist", "split", "active"]].to_csv(
        OUTPUT / "shs_split.csv", index=False)
    print(frame.groupby("split").agg({"key": "size", "work": "nunique", "active": "sum"}))
    all_groups = load_groups(frame)

    def subset(split):
        return {w: all_groups[w] for w in sorted(frame[frame.split == split].work.unique())}

    train, holdout = subset("train"), subset("validation")
    assert not train.keys() & holdout.keys()
    clean = {**train, **holdout}
    stats = moments(train)
    history = []
    baseline = validate(train, holdout, stats, torch.ones(DIM, device="cuda"))
    print("SHS validation baseline", baseline)
    best = {}
    for method in METHODS:
        fit(train, stats, method, EPOCHS, "selection", history, holdout)
        rows = [r for r in history if r["method"] == method]
        selected = max(rows, key=lambda r: (r["val_mrr"], r["val_r1"], -r["epoch"]))
        best[method] = {k: selected[k] for k in ("epoch", "val_mrr", "val_r1", "val_r10")}

    winner = max(METHODS, key=lambda m: (best[m]["val_mrr"], best[m]["val_r1"]))
    print("Chosen on SHS", winner, best)
    stats = moments(clean)
    for method in METHODS:
        weights = fit(clean, stats, method, best[method]["epoch"], "refit", history)
        export(method, stats, weights)

    # The full corpus includes known title overlaps and is reported separately.
    all_stats = moments(all_groups)
    weights = fit(all_groups, all_stats, winner, best[winner]["epoch"], "overlap", history)
    export("full_shs", all_stats, weights)
    info = dict(seed=SEED, baseline=baseline, selected=winner, validation=best,
                clean_recordings=sum(map(len, clean.values())), clean_works=len(clean),
                full_recordings=sum(map(len, all_groups.values())), full_works=len(all_groups),
                seconds=time.monotonic() - start, device=torch.cuda.get_device_name(),
                peak_torch_mib=torch.cuda.max_memory_allocated() / 2**20)
    (MODELS / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    run()
