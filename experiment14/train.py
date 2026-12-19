"""Five-fold evaluation and final fitting of a shared C-L9 diagonal metric."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiment14.data import GALLERY, WORKS, load
from experiment14.model import DIM, search, triplet_scores

OUTPUT = Path(__file__).parent / "results"
SEED = 42
FOLDS = 5
EPOCHS = 8
CROPS = 12
MARGIN = 0.1
LEARNING_RATE = 0.01
REGULARIZATION = 0.01


def split_works():
    shuffled = np.random.default_rng(SEED).permutation(WORKS)
    for test in np.split(shuffled, FOLDS):
        train = np.setdiff1d(np.arange(WORKS), test)
        yield train, np.sort(test)


def batches(anchors, train, rng):
    indices = [rng.choice(len(anchors[i]), CROPS, replace=False) for i in train]
    return torch.stack([anchors[i][idx] for i, idx in zip(train, indices)]).transpose(0, 1)


def fit(sides, train, fold, history):
    rng = np.random.default_rng(SEED + fold)
    log_gain = torch.zeros(DIM, device="cuda", requires_grad=True)
    optimizer = torch.optim.Adam([log_gain], lr=LEARNING_RATE)
    banks = [side.bank(train) for side in sides]
    for epoch in range(1, EPOCHS + 1):
        start = perf_counter()
        sampled = [batches(s.anchors, train, rng) for s in sides]
        records = []
        for step in rng.permutation(2 * CROPS):
            side, batch = divmod(int(step), CROPS)
            queries = sampled[side][batch].contiguous()
            scores, error = triplet_scores(queries, *banks[side], log_gain.exp())
            gap = scores[:, 0] - scores[:, 1]
            hinge = torch.relu(MARGIN - gap).mean()
            loss = hinge + REGULARIZATION * log_gain.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            records.append(torch.stack([hinge.detach(), (gap > 0).float().mean(), error]))
        stats = torch.stack(records).cpu().numpy()
        if not np.isfinite(stats).all() or stats[:, 2].max() > 2e-6:
            raise ValueError("DTW path reconstruction or numerical check failed")
        row = dict(fold=fold, epoch=epoch, examples=2*CROPS*len(train),
                   online_hinge=stats[:, 0].mean(), online_top1=stats[:, 1].mean(),
                   path_error=stats[:, 2].max(), seconds=perf_counter() - start)
        history.append(row)
        print(f"fold={fold} epoch={epoch} hinge={row['online_hinge']:.5f} "
              f"train_top1={row['online_top1']:.3f} seconds={row['seconds']:.2f}")
    # Global scale cancels under frame normalization.
    return (log_gain.detach() - log_gain.detach().mean()).exp()


@torch.no_grad()
def evaluate(sides, ids, weights, fold):
    records = []
    for side, data in enumerate(sides, 1):
        bank = data.bank(range(GALLERY))
        queries = data.queries[ids].flatten(0, 1)
        chunks = []
        for batch in queries.split(40):
            result, sim = search(batch, *bank, weights)
            chunks.append(result[:, :, 0].cpu().numpy())
            del sim
        matrix = np.concatenate(chunks)
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite DTW scores")
        targets = np.repeat(ids, 3)
        base = data.baseline[3 * targets + np.arange(len(targets)) % 3]
        if fold == 0:
            np.testing.assert_allclose(matrix, base, rtol=0, atol=2e-6)
            assert np.array_equal(winner_ranks(matrix, targets), winner_ranks(base, targets))
            print(f"side={side} max archived score difference={abs(matrix - base).max():.2g}")
        for size, gallery in [(60, np.arange(GALLERY)),
                              (20, np.r_[ids, np.arange(WORKS, GALLERY)])]:
            if size == 20 and fold <= 0:
                continue
            assert len(gallery) == size
            restricted = matrix[:, gallery]
            ranks = winner_ranks(restricted, np.searchsorted(gallery, targets))
            winners = gallery[restricted.argmax(1)]
            for j, work in enumerate(targets):
                source = data.sources[work]
                records.append(dict(fold=fold, work=source["work"], track=source["track"],
                                    region=j % 3, gallery=size, target=f"{work:02d}_{side}",
                                    winner=f"{winners[j]:02d}_{side}", rank=ranks[j],
                                    target_score=matrix[j, work], winner_score=matrix[j, winners[j]]))
    return records


def winner_ranks(matrix, targets):
    order = np.argsort(-matrix, axis=1, kind="stable")
    return 1 + np.argmax(order == targets[:, None], axis=1)


def run():
    start = perf_counter()
    OUTPUT.mkdir(exist_ok=True)
    print("Loading cached SHS C-L9 features")
    sides = load()
    load_seconds = perf_counter() - start
    eligible = sum(len(a) for side in sides for a in side.anchors)
    print(f"{eligible} active training crops loaded in {load_seconds:.2f} s")
    all_ids = np.arange(WORKS)
    predictions = evaluate(sides, all_ids, torch.ones(DIM, device="cuda"), 0)
    splits, history = [], []
    for fold, (train, test) in enumerate(split_works(), 1):
        for i in test:
            splits.append(dict(work=sides[0].sources[i]["work"], pair=i, test_fold=fold))
        weights = fit(sides, train, fold, history)
        np.save(OUTPUT / f"fold_{fold}.npy", weights.cpu().numpy())
        predictions.extend(evaluate(sides, test, weights, fold))
        pd.DataFrame(history).to_csv(OUTPUT / "history.csv", index=False)
    pd.DataFrame(splits).to_csv(OUTPUT / "splits.csv", index=False)
    cv_seconds = perf_counter() - start - load_seconds
    print("Refitting on all 50 query works. Fold -1 is in-sample only.")
    weights = fit(sides, all_ids, -1, history)
    np.save(OUTPUT / "weights.npy", weights.cpu().numpy())
    predictions.extend(evaluate(sides, all_ids, weights, -1))
    pd.DataFrame(history).to_csv(OUTPUT / "history.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUTPUT / "predictions.csv", index=False)
    run_info = dict(seed=SEED, epochs=EPOCHS, crops_per_track=CROPS, folds=FOLDS,
                    margin=MARGIN, lr=LEARNING_RATE, penalty=REGULARIZATION,
                    device=torch.cuda.get_device_name(), torch_version=torch.__version__,
                    eligible_crops=eligible, load_seconds=load_seconds, cv_seconds=cv_seconds,
                    fit_seconds=sum(r["seconds"] for r in history),
                    full_fit_seconds=sum(r["seconds"] for r in history if r["fold"] == -1),
                    total_seconds=perf_counter()-start,
                    peak_torch_mib=torch.cuda.max_memory_allocated()/2**20)
    (OUTPUT / "run.json").write_text(json.dumps(run_info, indent=2), encoding="utf8")
    print(run_info)


if __name__ == "__main__":
    run()
