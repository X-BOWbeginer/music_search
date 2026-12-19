"""Plot the Covers80 comparisons and SHS training studies."""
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


def scaling_axis(ax, name):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.tick_params(length=0, pad=7, colors=NAVY)
    ax.set_title(name, fontsize=11, loc="left", color=NAVY, weight="bold", pad=10)


def plot_scaling():
    directory = OUTPUT / "scaling"
    table = pd.read_csv(directory / "summary.csv")
    sizes = np.sort(table.works.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    fig.subplots_adjust(left=.066, right=.975, bottom=.23, top=.71, wspace=.24)
    fig.text(.066, .89, "Retrieval quality by training set size", color=NAVY,
             fontsize=17, weight="bold")
    fig.text(.066, .812, "Dense metric    /    five-second queries    /    99 updates per epoch",
             color=NAVY, fontsize=10)
    colors = (TEAL, "#B25317")
    for ax, name, title in zip(axes, ("SHS", "Covers80"),
                               ("SHS validation  ·  MRR", "Covers80 transfer  ·  MRR")):
        scaling_axis(ax, title)
        for i, (step, rows) in enumerate(table[table.dataset == name].groupby("epoch")):
            rows = rows.sort_values("works")
            ax.errorbar(rows.works + (i-.5)*.36, rows.mrr, yerr=rows.mrr_sd,
                        label=f"Epoch {step}", color=colors[i], linewidth=2,
                        elinewidth=1.25, capsize=4, marker="os"[i], ms=5)
        ax.set_xticks(sizes)
        ax.set_xlim(sizes[0]-1.6, sizes[-1]+1.6)
        ax.set_xlabel("SHS works used for training", color=NAVY, labelpad=9)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(.98, .95),
               ncol=2, frameon=False, labelcolor=NAVY)
    fig.text(.066, .049, "Points show three-seed means. Error bars show one standard deviation. "
             "Each panel uses its own MRR scale.", color=NAVY, fontsize=9)
    fig.savefig(directory / "scaling.png", dpi=150)
    plt.close(fig)
    plot_dynamics(directory)


def plot_dynamics(directory):
    data = pd.read_csv(directory / "training.csv")
    curves = data.groupby(["works", "epoch"]).mean(numeric_only=True).reset_index()
    panels = [("train_loss", "Training loss"), ("val_loss", "Validation loss"),
              ("val_mrr", "Validation MRR"), ("grad_norm", "Mean gradient norm"),
              ("relative_change", "Weight change since last epoch"),
              ("from_identity", "Distance from initial weights")]
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.3))
    fig.subplots_adjust(left=.062, right=.98, bottom=.145, top=.81, wspace=.29, hspace=.53)
    fig.text(.062, .923, "What changes over 30 epochs?", weight="bold", color=NAVY, fontsize=17)
    fig.text(.062, .868, "SHS validation    /    identical query and candidate sets    /    "
             "mean of three seeds", color=NAVY, fontsize=10)
    for ax, (key, label) in zip(axes.flat, panels):
        scaling_axis(ax, label)
        ax.axvline(7, color="#99ABBA", lw=1.0, ls="--")
        for size, color in [(24, "#B25317"), (32, "#7388AB"), (40, TEAL)]:
            group = curves[curves.works == size]
            ax.plot(group.epoch, group[key], color=color, label=f"{size} works", lw=1.8)
        ax.set_xlim(1, 30)
        ax.set_xticks([1, 7, 15, 20, 25, 30])
        if key in ("relative_change", "from_identity"):
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(.985, .963),
               ncol=3, frameon=False, labelcolor=NAVY)
    fig.text(.062, .041, "Horizontal axes show epochs. Dashed lines mark epoch 7. "
             "The two weight plots use relative Frobenius norms.", color=NAVY, fontsize=10)
    fig.savefig(directory / "dynamics.png", dpi=150)
    plt.close(fig)


def plot_coverhunter():
    directory = OUTPUT / "coverhunter"
    hunter = pd.read_csv(directory / "rankings.csv.gz")
    mert = pd.read_csv(OUTPUT / "rank_study" / "rankings.csv.gz")
    mert = mert[mert.pool == "filtered"]
    dense = mert[mert.variant == "dense"]
    local = hunter[hunter.method == "local-repeat"]
    orange = "#B25317"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.1))
    fig.subplots_adjust(left=.065, right=.975, bottom=.22, top=.72, wspace=.25)
    fig.text(.065, .912, "Five-second cover retrieval", color=NAVY, fontsize=17, weight="bold")
    fig.text(.065, .853, "Covers80    /    1,600 queries    /    80 candidates    /    "
             "Dense scores averaged over three title-filtered runs", color=NAVY, fontsize=10)
    scaling_axis(left, "Recall by rank")
    k = np.arange(1, 11)
    for frame, name, color in [
            (dense, "Dense", TEAL), (mert[mert.variant == "C-L9"], "Frozen C-L9", NAVY),
            (local, "CoverHunter, repeated windows", orange),
            (hunter[hunter.method == "padded"], "CoverHunter, padded", "#77869D")]:
        rates = (frame["rank"].to_numpy()[:, None] <= k).mean(0)
        left.plot(k, rates, marker="o", markersize=4, lw=2, label=name, color=color)
    left.set_xticks(k)
    left.set_ylim(0, .8)
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.legend(loc="upper left", bbox_to_anchor=(-.03, -.13), ncol=2, frameon=False,
                labelcolor=NAVY, fontsize=9)
    scaling_axis(right, "R@1 difference in percentage points by work")

    def by_work(frame):
        return frame["rank"].eq(1).groupby(frame.track.str[:2]).mean()

    delta = (100 * (by_work(dense) - by_work(local))).sort_values().round(6)
    right.bar(np.arange(len(delta)), delta, color=np.where(delta < 0, orange, TEAL), width=.84)
    right.axhline(0, color=NAVY, lw=.8)
    right.set_xlim(-1, len(delta))
    right.set_xticks([])
    right.text(0, -.20, "Dense minus CoverHunter with repeated windows", transform=right.transAxes,
               color=NAVY, fontsize=10)
    right.text(0, -.30, f"Dense leads on {(delta > 0).sum()} works, ties on {(delta == 0).sum()} "
               f"and trails on {(delta < 0).sum()}.", transform=right.transAxes, color=NAVY)
    fig.savefig(directory / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rank-study", action="store_true")
    mode.add_argument("--scaling", action="store_true")
    mode.add_argument("--coverhunter", action="store_true")
    args = parser.parse_args()
    if args.rank_study:
        plot_ranks()
    elif args.scaling:
        plot_scaling()
    elif args.coverhunter:
        plot_coverhunter()
    else:
        run()
