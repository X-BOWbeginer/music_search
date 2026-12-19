"""Plot the measured overlap trade-off and exact segment coverage."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataset import RATE
from multi_search import OVERLAPS, RESULTS, WIDTH, hop, starts

COLORS = ("#1b5488", "#d36c28", "#007767")
LABELS = ("K   Sliding", "L   FAISS voting", "M   Subsequence DTW")


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e5eb")


def coverage():
    fig, axes = plt.subplots(3, 1, figsize=(9, 4.45), sharex=True, layout="constrained")
    for ax, overlap, color in zip(axes, OVERLAPS, COLORS):
        step = hop(overlap) / RATE
        lanes = round(WIDTH / step)
        windows = list(starts(20*RATE, overlap))
        for i, start in enumerate(windows):
            ax.broken_barh([(start / RATE, WIDTH)], (i % lanes, .78), facecolor=color,
                           edgecolor="white", linewidth=1.5)
        ax.set(xlim=(0, 20), yticks=[], ylim=(lanes, -.2))
        ax.spines[:].set_visible(False)
        ax.set_title(f"{overlap}% overlap     /     {step:g} s hop     /     {len(windows)} segments",
                     loc="left", fontsize=11, weight="bold")
        ax.tick_params(length=0)
    axes[-1].set_xticks(np.arange(0, 21, 2.5))
    axes[-1].set_xlabel("Time in either audio input (s)")
    fig.savefig(RESULTS / "segments.png", dpi=155)
    plt.close(fig)


def comparison():
    df = pd.read_csv(RESULTS / "metrics.csv")
    df = df[df.top_k.isin([0, 100])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, (metric, task, title) in zip(axes, [
            ("recall1", "cross", "Cross-version Recall@1 (%)"),
            ("joint_1s", "same", "Same track + within 1 s (%)"),
            ("mean_ms", "cross", "Mean search time (ms)")]):
        style(ax)
        for method, label, color, marker in zip("KLM", LABELS, COLORS, "os^"):
            subset = df[(df.task == task) & (df.method == method) & (df.seconds == 0)]
            values = subset[metric] * (1 if metric == "mean_ms" else 100)
            ax.plot(subset.overlap, values, lw=2, color=color, marker=marker, label=label)
        ax.set(xticks=OVERLAPS, xticklabels=["0%", "50%", "75%"], ylim=(0, None))
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.06, right=.98, bottom=.22, top=.86, wspace=.32)
    fig.savefig(RESULTS / "tradeoffs.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.25), layout="constrained")
    cross = df[(df.task == "cross") & (df.seconds > 0)]
    for ax, method, label in zip(axes, "KLM", LABELS):
        grid = cross[cross.method == method].pivot(index="seconds", columns="overlap", values="recall1")
        limit = cross.recall1.max()
        ax.imshow(grid, aspect="auto", vmin=0, vmax=limit, cmap="Blues")
        ax.set_xticks(range(3), [f"{x}%" for x in grid.columns])
        ax.set_yticks(range(3), [f"{x}s" for x in grid.index])
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_title(label, loc="left", fontsize=11, weight="bold")
        for i, row in enumerate(grid.values):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value*100:.2f}", ha="center", va="center",
                        color="white" if value > limit*.58 else "#123453")
    fig.supylabel("Query length")
    fig.supxlabel("Overlap")
    fig.suptitle("Cross-version Recall@1 (%)    /    360 queries per cell", weight="bold")
    fig.savefig(RESULTS / "recall.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    coverage()
    comparison()
