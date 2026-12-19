"""Compare independent query frames with the same audio inside its source track."""
import numpy as np
import pandas as pd

from dataset import RATE, FPS
from experiment8.features import ROOT, SETS, rows
from experiment9.encode import CACHE
from experiment9.evaluate import OUTPUT


def unit(x, mean, std):
    x = (x - mean) / std
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def compare(dataset, row, method, folder, mean, std):
    center = int(row["starts"].split()[1])
    with np.load(folder / dataset / (row["track"] + ".npz")) as data:
        ref = unit(data["9_full"], mean, std)
        for length in (5, 10, 20, 30, 60):
            query = unit(data[f"9_{length}_1"], mean, std)
            offset = round((center / RATE - length / 2) * FPS)
            offset = min(max(offset, 0), len(ref) - len(query))
            matching = ref[offset:offset+len(query)]
            cosine = np.sum(matching * query, axis=1)
            yield dict(dataset=dataset, track=row["track"], seconds=length,
                       method=method, same_audio_cosine=cosine.mean())


if __name__ == "__main__":
    with np.load("frame_processing/results/All_fit.npz") as old, np.load(OUTPUT / "L9_fit.npz") as new:
        original = [old[key][8192:9216] for key in ("mean", "std")]
        refitted = [new[key] for key in ("mean", "std")]
    methods = [("5s", ROOT / "MERT", original), ("full-fixed", CACHE, original), ("full", CACHE, refitted)]
    scores = pd.DataFrame([entry for dataset in SETS for row in rows(dataset)
                           if row.get("role") != "distractor"
                           for method, folder, params in methods
                           for entry in compare(dataset, row, method, folder, *params)])
    scores.to_csv(OUTPUT / "same_audio.csv", index=False)
    print(scores.groupby(["dataset", "method", "seconds"]).same_audio_cosine.mean().unstack().round(3))
