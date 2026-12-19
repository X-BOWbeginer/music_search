"""Check random-coordinate sensitivity separately from development selection."""

import numpy as np
import pandas as pd

from dataset import tracks
from frame_processing import RESULTS
from frame_processing.benchmark import run
from frame_processing.encode import load
from frame_processing.evaluate import summarize
from frame_processing.fit import indices
from multi_search.evaluate import KEYS, enrich


def load_draws(spaces):
    """Extract all coordinate samples in one sequential pass over the cache."""
    if not spaces:
        return {}
    banks = {space: {} for space in spaces}
    ids = np.concatenate([indices(s) for s in spaces])
    for i, row in enumerate(tracks("test"), 1):
        full, query = load(row)
        arrays = [np.split(np.take(x, ids, axis=1), len(spaces), axis=1) for x in (full, query)]
        for space, a, b in zip(spaces, *arrays):
            banks[space][row["track"]] = (a, b)
        if i % 20 == 0:
            print("Cached draws for", i, "test tracks")
    return banks


def main():
    path = RESULTS / "seeds"
    baseline = pd.read_csv(RESULTS / "test" / "R512-z.csv")
    baseline["method"] = "Matched42-z"
    np.testing.assert_array_equal(indices("Matched42"), indices("R512"))
    spaces = [kind+str(seed) for kind in ("Matched", "Uniform") for seed in range(42, 47)
              if kind != "Matched" or seed != 42]
    with np.load(RESULTS / "All_fit.npz") as fit:
        for space in spaces:
            ix = indices(space)
            assert len(np.unique(ix)) == 512
            np.savez(RESULTS / f"{space}_fit.npz", mean=fit["mean"][ix],
                     std=fit["std"][ix], cache=fit["cache"])
    pending = [s for s in spaces if not (path / f"{s}-z.csv").exists()]
    run("test", pending, path, load_draws(pending))
    frames = [baseline]
    for space in spaces:
        df = pd.read_csv(path / f"{space}-z.csv")
        pd.testing.assert_frame_equal(df[KEYS+["target"]], baseline[KEYS+["target"]])
        frames.append(df)
    metrics = summarize(enrich(pd.concat(frames, ignore_index=True)))
    metrics.to_csv(RESULTS / "seeds.csv", index=False)
    print(metrics.query("task == 'cross' and seconds == 0").to_string(index=False))


if __name__ == "__main__":
    main()
