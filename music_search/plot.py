"""Plot the original comparison and the SHS rank study on Covers80."""
import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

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


def plot_ranks():
    directory = OUTPUT / "rank_study"
    tables = [pd.read_csv(directory / f"{pool}.csv") for pool in ("filtered", "all")]
    labels = tables[0].variant.replace({"dense": "Dense"}).tolist()
    chosen = np.flatnonzero(tables[0].selected).item()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    fig.subplots_adjust(left=.056, right=.985, bottom=.23, top=.71, wspace=.16)
    fig.text(.056, .889, "How much does the residual rank matter?",
             fontsize=18, weight="bold", color=NAVY)
    fig.text(.056, .814, "Covers80   /   1,600 five-second queries   /   80 candidates",
             fontsize=10, color=NAVY)
    for ax, metric, title in zip(axes, ("r1", "r10"), ("First-place recall", "Top-ten recall")):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID)
        ax.axvspan(chosen-.4, chosen+.4, color="#E3EEF5", zorder=0)
        for i, table in enumerate(tables):
            x = np.arange(len(labels)) + (i-.5)*.17
            color = (TEAL, "#B25317")[i]
            name = ("Filtered SHS", "All SHS")[i]
            ax.plot(x[1:-1], table[metric].iloc[1:-1], color=color, linewidth=1.5)
            ax.errorbar(x, table[metric], yerr=table[metric+"_sd"].fillna(0), color=color,
                        fmt=("o", "s")[i], ms=5, capsize=3, lw=1.3, label=name)
        ax.tick_params(length=0, pad=7, colors=NAVY)
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.set_xlim(-.55, len(labels)-.45)
        ax.yaxis.set_major_locator(MultipleLocator(.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(title, fontsize=12, loc="left", color=NAVY, weight="bold", pad=9)
        ax.set_xlabel("Residual rank", color=NAVY, labelpad=9)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(.98, .954),
               frameon=False, ncol=2, labelcolor=NAVY)
    fig.text(.056, .05, "Shading marks the SHS selection. Bars show one standard deviation "
             "across three seeds. C-L9 is frozen. Dense learns the full matrix.", color=NAVY)
    fig.savefig(directory / "ranks.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank-study", action="store_true")
    if parser.parse_args().rank_study:
        plot_ranks()
    else:
        run()
