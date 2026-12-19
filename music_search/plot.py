"""Render the preselected SHS model against frozen C-L9 on all Covers80 works."""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from music_search.train import MODELS, OUTPUT

NAVY = "#173751"
TEAL = "#10796F"
GRID = "#DFE7EC"


def run():
    method = json.loads((MODELS / "selection.json").read_text(encoding="utf8"))["selected"]
    paired = pd.read_csv(OUTPUT / "paired.csv")
    change = paired[(paired.scenario == "covers80") & (paired.method == method)]
    rankings = pd.read_csv(OUTPUT / "rankings.csv")
    primary = rankings[rankings.scenario == "covers80"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    fig.subplots_adjust(left=.072, right=.97, bottom=.20, top=.73, wspace=.35)
    fig.text(.072, .90, "Five-second cover retrieval", fontsize=17, color=NAVY, weight="bold")
    fig.text(.072, .83, "Covers80    /    80 candidates    /    1,600 queries    /    "
             "Model selection and calibration on title-filtered SHS", color=NAVY, fontsize=10)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=NAVY)
        ax.set_axisbelow(True)
    left.grid(axis="y", color=GRID)
    k = np.arange(1, 11)
    for name, color, marker in [("C-L9", NAVY, "o"), (method, TEAL, "s")]:
        ranks = primary[primary.method == name]["rank"].to_numpy()
        rates = (ranks[:, None] <= k).mean(0)
        left.plot(k, rates, label=name.capitalize() if name == method else name, color=color,
                  marker=marker, markersize=4.5, linewidth=2)
    left.set_xticks(k)
    left.set_ylim(0, 1)
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.set_title("Recall at rank K", loc="left", color=NAVY, weight="bold", fontsize=11)
    left.set_xlabel("K", color=NAVY)
    left.legend(frameon=False, ncol=2, loc="lower right")
    right.set_title("Change in recall (percentage points)", loc="left",
                    color=NAVY, weight="bold", fontsize=11)
    right.grid(axis="x", color=GRID)
    right.axvline(0, color=NAVY, linewidth=1)
    right.set_yticks([2, 1, 0], ["R@1", "R@5", "R@10"])
    right.set_ylim(-.5, 2.7)
    for y, key in zip((2, 1, 0), ("r1", "r5", "r10")):
        row = change[change.metric == key].iloc[0]
        low, mid, high = 100*row.low, 100*row.difference, 100*row.high
        right.errorbar(mid, y, xerr=[[mid-low], [high-mid]], color=TEAL,
                       fmt="o", capsize=5, linewidth=2)
        right.text(mid, y+.2, f"{mid:+.2f}", color=NAVY, ha="center")
    right.margins(x=.15)
    fig.text(.59, .057, "95% paired bootstrap intervals, resampling whole works.",
             color=NAVY, fontsize=9)
    fig.savefig(OUTPUT / "covers80.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
