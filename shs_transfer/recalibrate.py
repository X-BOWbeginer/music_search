"""Compare two frozen Layer 9 calibrations on the experiment 8 queries."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiment8.benchmark import KEYS, RESULTS, blocks, rank, sides
from experiment8.features import ROOT, rows
from experiment8.gpu import align
from frame_processing.benchmark import transform
from frame_processing.fit import indices

OUTPUT = Path(__file__).parent / "results"


def fit():
    tracks = rows("SHS")
    dev = [r for r in tracks if r["role"] == "distractor"]
    works = {r["work"] for r in dev}
    assert len(dev) == 20 and len(works) == 10
    assert works.isdisjoint(r["work"] for r in tracks if r["role"] == "query")
    frames = []
    for r in dev:
        with np.load(ROOT / "MERT" / "SHS" / (r["track"] + ".npz")) as data:
            frames.append(data["9_full"])
    x = np.concatenate(frames).astype(np.float64)
    shs = dict(mean=x.mean(0).astype("float32"), std=x.std(0).astype("float32"))
    assert x.shape[1] == 1024 and shs["std"].min() > 1e-6
    np.savez(OUTPUT / "l9_shs_fit.npz", **shs, n=len(x), tracks=[r["track"] for r in dev])
    with np.load("frame_processing/results/All_fit.npz") as f:
        cover = {k: f[k][indices("L9")] for k in shs}
        print("Frames", len(x), f["n"])
    return {"SHS": shs, "Covers80": cover}


def score(dataset, calibration, stats):
    params = {k: torch.from_numpy(v).cuda() for k, v in stats.items()}
    bank = {}
    for r in rows(dataset):
        track = r["track"]
        with np.load(ROOT / "MERT" / dataset / (track + ".npz")) as data:
            for key in KEYS:
                if "9_" + key in data.files:
                    x = torch.from_numpy(data["9_" + key]).cuda()
                    bank[track, key] = transform(x, params, "z")
    records = []
    for sources, gallery in sides(dataset):
        queries = [(s, k) for s in sources for k in KEYS]
        songs = [(g, "full") for g in gallery]
        scores = np.empty((len(queries), len(gallery)))
        for a, q, qa in blocks(queries, bank, 24):
            for b, g, gb in blocks(songs, bank, 12):
                scores[a, b] = align(q @ g.T, qa, gb)
        records.extend(rank(dataset, "L9-z", queries, gallery, scores))
        print(dataset, calibration, gallery[0], len(queries))
    return pd.DataFrame(records).assign(calibration=calibration)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    calibrations = fit()
    for dataset in ("SHS", "Covers80"):
        path = OUTPUT / f"l9_{dataset}_calibration.csv"
        outputs = [score(dataset, name, stats) for name, stats in calibrations.items()]
        pd.concat(outputs, ignore_index=True).to_csv(path, index=False)
        old = pd.read_csv(RESULTS / f"{dataset}_dtw.csv").query("method == 'L9-z'")
        base = pd.read_csv(path).query("calibration == 'Covers80'")
        pd.testing.assert_frame_equal(old.reset_index(drop=True), base[old.columns].reset_index(drop=True))
        print("Baseline verified", len(old))
