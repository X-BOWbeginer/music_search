"""Exploratory checks for simple recording-level explanations of shared signals."""

import numpy as np
import pandas as pd

from dataset import RATE, tracks, waveform
from mert_probe import CHANNELS, RESULTS
from mert_probe.directions import project
from mert_probe.representations import read, rho


def descriptors(row):
    """Summarize the same complete windows used by the track probe."""
    audio = waveform(row)
    seconds = len(audio) / RATE
    n = len(audio) // (RATE*10)
    frames = audio[:n*RATE*10].reshape(-1, RATE//20)
    power = (frames**2).mean(1)
    db = 10*np.log10(power+1e-10)
    return dict(seconds=seconds, rms_db=10*np.log10(power.mean()+1e-10),
                dynamic_range_db=np.percentile(db, 90) - np.percentile(db, 10),
                zero_crossing=np.diff(np.signbit(frames), axis=1).mean())


def values(split):
    rows = {row["track"]: row for row in tracks(split)}
    sides = read(split)
    ids = [name for side in sides for name in side["ids"]]
    meta = pd.DataFrame([descriptors(rows[i]) for i in ids], index=ids)
    bank = np.vstack([s["tracks"] for s in sides])
    with np.load(RESULTS / "selection.npz") as data:
        indices = data["indices"]
    names = [f"L{i//CHANNELS+1}_D{i%CHANNELS}" for i in indices]
    table = pd.DataFrame(bank.reshape(len(bank), -1)[:, indices], columns=names, index=ids)
    for task in ("track", "clip"):
        with np.load(RESULTS / f"{task}_basis.npz") as basis:
            for method in ("paired", "pca"):
                table[f"{task}_{method}_1"] = project(bank, basis, method)[:, 0]
    return meta, table


def run():
    x, y = values("dev")
    test, features = values("test")
    center, scale = x.mean(), x.std()

    def design(frame):
        return np.column_stack([np.ones(len(frame)), (frame-center)/scale])

    coef = np.linalg.lstsq(design(x), y.to_numpy(), rcond=None)[0]
    residual = features.to_numpy() - design(test) @ coef
    table = pd.DataFrame(index=features.columns)
    table["test_rho"] = rho(*np.split(features.to_numpy(), 2))
    table["residual_rho"] = rho(*np.split(residual, 2))
    for name in test:
        table[name] = features.corrwith(test[name], method="spearman")
    table.to_csv(RESULTS / "acoustics.csv", index_label="feature")
    joined = pd.concat([test, features], axis=1)
    joined.to_csv(RESULTS / "track_values.csv", index_label="track")
    print(table.iloc[:len(y.columns)-4, :2].mean())
    print(table.iloc[-4:].round(4))
    print(joined.iloc[:, -4:].corr(method="spearman").round(3))


if __name__ == "__main__":
    run()
