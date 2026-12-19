"""Replay the exported weights with the original CPU DTW implementation."""
from pathlib import Path

import numpy as np
import pandas as pd

from frame_search.matching import dtw

RESULTS = Path(__file__).parent / "results"
CACHE = Path("data/experiment12/SHS")


def apply_weights(x, weights):
    values = x * weights
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def run():
    df = pd.read_csv(RESULTS / "predictions.csv")
    df = df[(df.fold != 0) & (df.gallery == 60)]
    checks = []
    for side in (1, 2):
        selected = df[df.target.str.endswith(f"_{side}")]
        bank = []
        for i in range(60):
            with np.load(CACHE / f"{i:02d}_{side}.npz") as f:
                layer = f["layers"].tolist().index(9)
                bank.append(f["index"][layer].copy())
                sources = f["sources"].tolist()
        queries = np.load(CACHE / f"queries_{side}.npy", mmap_mode="r")[layer]
        for fold, data in selected.groupby("fold"):
            name = "weights.npy" if fold == -1 else f"fold_{fold}.npy"
            weights = np.load(RESULTS / name)
            indices = [3 * sources.index(row.track) + row.region for row in data.itertuples()]
            q = apply_weights(queries.reshape(-1, 25, 1024)[indices], weights)
            scores = np.empty((len(indices), 60))
            for j, ref in enumerate(bank):
                sims = q.reshape(-1, 1024) @ apply_weights(ref, weights).T
                for i, matrix in enumerate(sims.reshape(len(q), 25, -1)):
                    scores[i, j] = dtw(matrix)[0]
            targets = np.array([int(key.split("_")[0]) for key in data.target])
            order = np.argsort(-scores, axis=1, kind="stable")
            ranks = 1 + (order == targets[:, None]).argmax(axis=1)
            winners = [f"{j:02d}_{side}" for j in order[:, 0]]
            target_error = abs(scores[np.arange(len(q)), targets] - data.target_score.to_numpy())
            winner_error = abs(scores.max(1) - data.winner_score.to_numpy())
            checks.append(dict(fold=fold, side=side, queries=len(q), pairs=scores.size,
                               rank_mismatches=(ranks != data["rank"].to_numpy()).sum(),
                               winner_mismatches=(winners != data.winner.to_numpy()).sum(),
                               max_target_error=target_error.max(), max_winner_error=winner_error.max()))
            print(checks[-1])
    audit = pd.DataFrame(checks)
    audit.to_csv(RESULTS / "replay.csv", index=False)
    assert audit.queries.sum() == 600
    assert audit.rank_mismatches.sum() == audit.winner_mismatches.sum() == 0
    assert max(audit.max_target_error.max(), audit.max_winner_error.max()) < 2e-6


if __name__ == "__main__":
    run()
