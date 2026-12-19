"""Separate the effect of a new time origin from combining multiple origins."""
import argparse

import numpy as np
import pandas as pd

from dataset import FPS
from experiment11.encode import CACHE, OFFSETS, OUTPUT
from experiment11.evaluate import METRICS, SETS, five_seconds, measures


def diagnose(dataset, k):
    baseline = five_seconds(OUTPUT / f"{dataset}_1.csv")
    baseline = baseline[baseline.task == "cross"]
    with np.load(CACHE / f"{dataset}_{k}.npz") as data:
        tracks = data["tracks"].tolist()
        queries = data["queries"].tolist()
        phases = data["offsets"] / FPS
        scores = data["paths"][:, :, :, 0]
    ranks, controls = [], []
    for i, (source, key) in enumerate(queries):
        row = baseline.loc[source, int(key[-1])]
        gallery = [t for t in tracks if t[-1] != source[-1]]
        index = [tracks.index(t) for t in gallery]
        order = np.argsort(-scores[:, i][:, index], axis=1, kind="stable")
        position = (order == gallery.index(row.target)).argmax(1) + 1
        assert position[0] == row["rank"]
        ranks.append(position)
        error = abs((row.query_start - phases + 2.5) % 5 - 2.5)
        self_scores = scores[:, i, tracks.index(source)]
        best, nearest = self_scores.argmax(), error.argmin()
        controls.append(dict(nearest_wins=error[best] <= error[nearest]+1e-8,
                             base_score=self_scores[0], nearest_score=self_scores[nearest],
                             best_score=self_scores[best], boundary_error_s=error[best]))
    rows = []
    for phase, values in zip(phases, np.stack(ranks).T):
        rows.append(dict(dataset=dataset, k=k, seconds_from_zero=phase,
                         **dict(zip(METRICS, measures(values).mean(0)))))
    return rows, dict(dataset=dataset, k=k, **pd.DataFrame(controls).mean().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, choices=OFFSETS, nargs="+", default=list(OFFSETS))
    args = parser.parse_args()
    origins, controls = [], []
    for name in SETS:
        for count in args.k:
            rows, details = diagnose(name, count)
            origins.extend(rows)
            controls.append(details)
    pd.DataFrame(origins).to_csv(OUTPUT / "single_offsets.csv", index=False)
    pd.DataFrame(controls).to_csv(OUTPUT / "same_audio.csv", index=False)
    print(pd.DataFrame(controls).round(5).to_string(index=False))
