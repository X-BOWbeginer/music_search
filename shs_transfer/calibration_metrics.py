"""Paired changes with bootstrap intervals clustered by musical work."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent / "results"
rng = np.random.default_rng(912)
records = []
for dataset in ("SHS", "Covers80"):
    data = pd.read_csv(ROOT / f"l9_{dataset}_calibration.csv")
    ids = ["track", "seconds", "region", "target"]
    ranks = data.pivot(index=ids, columns="calibration", values="rank").reset_index()
    assert not ranks.isna().any().any()
    assert len(ranks) == (1200 if dataset == "SHS" else 1440)
    for duration in (5, 10, 20, 30, 60, 0, "5-20"):
        selected = ranks.seconds.isin([5, 10, 20]) if duration == "5-20" else ranks.seconds == duration
        part = ranks[selected]
        r = part[["Covers80", "SHS"]]
        works = part.track.str[:-2]
        draws = rng.integers(works.nunique(), size=(10000, works.nunique()))
        for metric, values in [("R1", r == 1), ("R5", r <= 5), ("R10", r <= 10), ("MRR", 1 / r)]:
            delta = values.astype(float).SHS - values.astype(float).Covers80
            diff = delta.groupby(works).mean().to_numpy()
            low, high = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            records.append(dict(dataset=dataset, seconds=duration, metric=metric, queries=len(r),
                                old=values.Covers80.mean(), new=values.SHS.mean(), change=delta.mean(),
                                low=low, high=high, improved=(delta>0).sum(), declined=(delta<0).sum()))
table = pd.DataFrame(records)
table.to_csv(ROOT / "l9_calibration_metrics.csv", index=False)
print(table[(table.metric == "R1") | (table.seconds == "5-20")].round(4).to_string(index=False))
