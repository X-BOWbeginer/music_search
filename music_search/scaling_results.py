"""Audit all Dense learning curves and test two fixed checkpoints on Covers80."""
import numpy as np
import pandas as pd
import torch

from music_search.benchmark import METRICS, load_side, rank, retrieve
from music_search.covers import REGIONS
from music_search.scaling import CACHE, EPOCHS, RESULTS, SEEDS, SIZES, STEPS, TEST_EPOCHS, snapshot


def metrics(ranks):
    """Keep one row per work so correlated excerpts stay together."""
    return np.stack([ranks == 1, ranks <= 5, ranks <= 10, 1 / ranks], axis=-1).mean(1)


def validation_scores():
    history = pd.read_csv(RESULTS / "training.csv").set_index(["seed", "works", "epoch"])
    assert history.index.is_unique and len(history) == EPOCHS * len(SEEDS) * len(SIZES)
    assert history.max_path_error.max() < 2e-6
    split = pd.read_csv(RESULTS.parent / "shs_split.csv")
    held = np.sort(split[split.split == "validation"].work.unique())
    subsets = pd.read_csv(RESULTS / "subsets.csv")
    results, ranks = {}, []
    identity = np.eye(1024, dtype=np.float32)
    norm = np.linalg.norm
    for seed in SEEDS:
        membership = subsets[subsets.seed == seed]
        assert len(membership) == len(set(membership.work)) == 40
        assert set(membership.work) == set(split[split.split == "train"].work)
        for size in SIZES:
            previous = identity
            for step in range(1, EPOCHS + 1):
                key = (seed, size, step)
                row = history.loc[key]
                assert row.updates == STEPS * step
                with np.load(snapshot(*key)) as data:
                    w = data["weights"]
                    assert np.isfinite(w).all() and w.shape == identity.shape
                    np.testing.assert_array_equal(data["works"], held)
                    values = data["ranks"].transpose(1, 0, 2).reshape(10, 30)
                assert values.min() >= 1 and values.max() <= 50
                scores = metrics(values)
                np.testing.assert_allclose(scores.mean(0)[[0, 2, 3]],
                                           [row.val_r1, row.val_r10, row.val_mrr], atol=1e-12)
                np.testing.assert_allclose(
                    [norm(w-previous)/norm(previous), norm(w-identity)/norm(identity)],
                    [row.relative_change, row.from_identity], rtol=2e-5)
                previous = w
                if step in TEST_EPOCHS:
                    results[key] = scores
                ranks.extend([[seed, size, step, work, *values[i]] for i, work in enumerate(held)])
    columns = ["seed", "works", "epoch", "work_id"] + [f"rank_{i}" for i in range(30)]
    pd.DataFrame(ranks, columns=columns).to_csv(RESULTS / "validation_ranks.csv.gz",
                                               index=False, compression={"method": "gzip", "mtime": 0})
    print("Checked all validation ranks and weight changes", flush=True)
    return results


@torch.inference_mode()
def covers_for_seed(seed, sides):
    with np.load(CACHE / f"stats_{seed}.npz") as f:
        stats = tuple(torch.from_numpy(f[k]).cuda() for k in ("mean", "std"))
    data = [load_side(side, stats, False) for side in sides]
    rows = []
    for step in TEST_EPOCHS:
        for size in SIZES:
            with np.load(snapshot(seed, size, step)) as f:
                weights = torch.from_numpy(f["weights"]).cuda()
            for i in (0, 1):
                q = data[i][0]
                bank, offsets = data[1-i][1:]
                paths = retrieve(q, bank, offsets, weights)
                for item in rank(paths, sides[i], sides[1-i], REGIONS, "covers80", "dense"):
                    rows.append(dict(seed=seed, works=size, epoch=step, **item))
            print("Covers80", seed, step, size, flush=True)
    return pd.DataFrame(rows).drop(columns=["scenario", "method"])


def covers_scores():
    tracks = pd.read_csv("assets/covers80.csv")
    sides = [sorted(tracks[tracks.track.str.endswith(s)].track) for s in ("1", "2")]
    assert list(map(len, sides)) == [80, 80]
    grid = pd.read_csv("assets/queries.csv").sort_values(["track", "region"])
    frame = pd.concat([covers_for_seed(seed, sides) for seed in SEEDS], ignore_index=True)
    results = {}
    for key, rows in frame.groupby(["seed", "works", "epoch"]):
        group = rows.sort_values(["track", "region"])
        np.testing.assert_array_equal(group[["track", "region"]], grid[["track", "region"]])
        assert ((group.winner == group.target) == (group["rank"] == 1)).all()
        assert group["rank"].between(1, 80).all() and (group.start < group.end).all()
        results[key] = metrics(group["rank"].to_numpy().reshape(80, 20))
    frame.to_csv(RESULTS / "covers80.csv.gz", index=False,
                 compression={"method": "gzip", "mtime": 0})
    return results


def interval(delta):
    """Bootstrap works, holding the three fitted models and gallery fixed."""
    difference = delta.mean(0)
    count = len(difference)
    draws = np.random.default_rng(42).integers(0, count, (10000, count))
    return np.quantile(difference[draws].mean(1), [.025, .975], axis=0)


def summarize(panels):
    runs, summaries, paired = [], [], []
    for panel, scores in panels.items():
        grid = {}

        def contrast(a, b):
            delta = grid[b] - grid[a]
            low, high = interval(delta)
            for i, label in enumerate(METRICS):
                by_seed = delta[:, :, i].mean(1)
                paired.append(dict(dataset=panel, before=f"{a[0]}w_{a[1]}e",
                                   after=f"{b[0]}w_{b[1]}e", metric=label,
                                   difference=by_seed.mean(), low=low[i], high=high[i],
                                   seeds_improved=(by_seed > 0).sum()))

        for step in TEST_EPOCHS:
            for size in SIZES:
                block = np.stack([scores[seed, size, step] for seed in SEEDS])
                grid[size, step] = block
                values = block.mean(axis=1)
                for seed, row in zip(SEEDS, values):
                    runs.append(dict(dataset=panel, epoch=step, works=size, seed=seed,
                                     **dict(zip(METRICS, row))))
                entry = dict(dataset=panel, epoch=step, works=size, updates=step*STEPS)
                for i, name in enumerate(METRICS):
                    entry[name] = values[:, i].mean()
                    entry[name+"_sd"] = values[:, i].std(ddof=1)
                summaries.append(entry)
            for n in (24, 32, 36):
                contrast((n, step), (40, step))
        for n in SIZES:
            contrast((n, TEST_EPOCHS[0]), (n, TEST_EPOCHS[1]))
    pd.DataFrame(runs).to_csv(RESULTS / "by_seed.csv", index=False)
    pd.DataFrame(paired).to_csv(RESULTS / "paired.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    print(summary[["dataset", "epoch", "works", *METRICS]].round(5).to_string(index=False))


if __name__ == "__main__":
    summarize({"SHS": validation_scores(), "Covers80": covers_scores()})
