"""Apply the frozen Covers80 transform and DTW to new SHS100K queries."""

import time

import numpy as np
import pandas as pd
import torch

from dataset import FPS, RATE
from frame_processing.benchmark import metadata, rank_rows
from frame_processing.encode import QUERY_FRAMES
from layer_scan.benchmark import compare, layer_params, setup
from shs_transfer import LAYERS, RESULTS, SIZE
from shs_transfer.encode import folder, rows


def sides(records):
    for side in "12":
        ids = [r["track"] for r in records if r["track"].endswith(side)]
        src = [r for r in records if r["role"] == "query" and not r["track"].endswith(side)]
        assert len(ids) == SIZE and len(src) == 50
        yield src, ids


def load_layer(records, layer):
    base = folder()
    bank = {}
    for row in records:
        key = row["track"]
        x = np.load(base / f"{key}.npy", mmap_mode="r")[LAYERS.index(layer)].copy()
        n = round(row["seconds"]*RATE)*FPS//RATE
        assert len(x) == n + (QUERY_FRAMES if row["role"] == "query" else 0)
        bank[key] = (x[:n], x[n:])
    return bank


def save(records, name, scores, path):
    trials = []
    for (src, ids), matrix in zip(sides(records), scores):
        assert np.isfinite(matrix).all()
        trials.extend(rank_rows(matrix, metadata(src), ids, name))
    df = pd.DataFrame(trials)
    assert len(df) == 900 and df.task.eq("cross").all()
    temp = path.with_suffix(".partial")
    df.to_csv(temp, index=False)
    temp.replace(path)
    print(name, "hits", df["rank"].eq(1).sum(), "MRR", round((1/df["rank"]).mean(), 4))


def check_recordings(records, bank, params):
    """Use same-side queries as a separate control with known crop starts."""
    trials = []
    for _, ids in sides(records):
        src = [r for r in records if r["role"] == "query" and r["track"] in ids]
        matrix = compare(src, ids, [bank], [params], "z")
        trials.extend(rank_rows(matrix, metadata(src), ids, "L9-z"))
    df = pd.DataFrame(trials)
    assert len(df) == 900 and df.task.eq("same").all() and df.track.eq(df.target).all()
    df.to_csv(RESULTS / "same_control.csv", index=False)


@torch.inference_mode()
def run():
    stats = setup()
    records = rows()
    dest = RESULTS / "predictions"
    dest.mkdir(exist_ok=True)
    start = time.perf_counter()
    groups = [(9,), (24,), (7,), (11,), (9, 11)] + [(i,) for i in LAYERS if i not in (7, 9, 11, 24)]
    for layers in groups:
        banks = None
        params = [layer_params(stats, i) for i in layers]
        if layers == (9,) and not (RESULTS / "same_control.csv").exists():
            banks = [load_layer(records, 9)]
            check_recordings(records, banks[0], params[0])
        for mode in ("raw", "z"):
            name = f"L{layers[0]}-{mode}" if len(layers) == 1 else f"Early9+11-{mode}"
            path = dest / f"{name}.csv"
            if path.exists():
                continue
            if banks is None:
                banks = [load_layer(records, i) for i in layers]
            scores = [compare(src, ids, banks, params, mode) for src, ids in sides(records)]
            save(records, name, scores, path)
        del banks
        print("Elapsed", round(time.perf_counter()-start, 1), "s")


if __name__ == "__main__":
    run()
