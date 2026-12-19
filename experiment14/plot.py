"""Compare optimization progress with paired retrieval changes."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).parent / "results"
NAVY = "#16364F"
TEAL = "#127C76"


def run():
    history = pd.read_csv(ROOT / "history.csv")
    intervals = pd.read_csv(ROOT / "paired_intervals.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 3.7))
    fig.subplots_adjust(left=.075, right=.97, top=.79, bottom=.23, wspace=.37)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=NAVY, pad=7)
        ax.set_axisbelow(True)
    fig.text(.075, .91, "Five-second cover retrieval on SHS", color=NAVY,
             fontsize=15, weight="bold")
    left.set_title("Training triplet loss", loc="left", color=NAVY, fontsize=12)
    for _, series in history[history.fold > 0].groupby("fold"):
        left.plot(series.epoch, series.online_hinge, color="#B3C4D1", lw=1.5)
    refit = history[history.fold == -1]
    left.plot(refit.epoch, refit.online_hinge, color=TEAL, marker="o", ms=4, lw=2)
    left.set_xticks(refit.epoch)
    left.grid(axis="y", color="#E0E8EC")
    left.set_xlabel("Epoch", color=NAVY)
    left.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    right.set_title("Held-out recall change (percentage points)", loc="left",
                    color=NAVY, fontsize=12)
    right.axvline(0, color=NAVY, lw=1)
    right.set_xlim(-5, 8)
    right.set_ylim(-0.6, 2.6)
    right.set_yticks([2, 1, 0], labels=["R@1", "R@5", "R@10"])
    right.grid(axis="x", color="#E0E8EC")
    for y, item in zip([2, 1, 0], intervals[intervals.gallery == 60].itertuples()):
        low, mid, high = 100 * item.low, 100 * item.delta, 100 * item.high
        right.errorbar(mid, y, xerr=[[mid-low], [high-mid]], color=TEAL,
                       fmt="o", capsize=5, lw=2)
        right.text(mid, y+.18, f"{mid:+.2f}", ha="center", color=NAVY)
    fig.text(.075, .035, "Teal shows the full fit. Gray lines show the five folds.",
             color=NAVY, fontsize=9)
    fig.text(.59, .035, "95% paired intervals across 50 works, 60 candidates.",
             color=NAVY, fontsize=9)
    fig.savefig(ROOT / "training.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    run()
