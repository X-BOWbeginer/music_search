"""Render benchmark comparisons and a diagnostic alignment from a real query."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataset import DATA, FPS, LENGTHS
from frame_search import RESULTS
from frame_search.test_search import reference

FIGURES = RESULTS / "figures"
COLORS = ["#264478", "#347ccb", "#b0531b", "#008374"]
NAMES = ["A   MERT / window", "B   MERT / DTW", "C   CENS / window", "D   CENS / DTW"]


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bec8d0")
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="y", color="#e7ecf0")
    ax.set_axisbelow(True)


def comparison():
    table = pd.read_csv(RESULTS / "metrics.csv")
    table = table[table.task == "cross"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric, title in zip(axes, ["recall1", "recall5", "mrr"],
                                 ["Recall@1", "Recall@5", "Mean reciprocal rank"]):
        style(ax)
        for method, name, color in zip("ABCD", NAMES, COLORS):
            part = table[(table.method == method) & (table.seconds > 0)]
            ax.plot(part.seconds, part[metric], marker="o", label=name, lw=2, color=color)
        ax.set(xticks=LENGTHS, xticklabels=["5 s", "10 s", "20 s"], ylim=(0, None))
        ax.set_title(title, loc="left", weight="bold", pad=12)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc="lower center")
    fig.subplots_adjust(left=.06, right=.97, bottom=.22, top=.86, wspace=.32)
    fig.savefig(FIGURES / "retrieval.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    style(ax)
    for method, name, color in zip("ABCD", NAMES, COLORS):
        part = table[(table.method == method) & (table.seconds > 0)]
        ax.plot(part.mean_ms, part.recall1, marker="o", lw=1.6, color=color, label=name)
    ax.set(xlabel="Mean search time per 60 recordings (ms)", ylabel="Recall@1")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_title("Cross-version retrieval  /  5, 10 and 20 s", loc="left", weight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "latency.png", dpi=160)
    plt.close(fig)


def alignment():
    df = pd.read_csv(RESULTS / "test_predictions.csv")
    trials = df[(df.task == "cross") & (df.method == "D") & (df.seconds == 20)]
    hits = trials[trials["rank"] == 1]
    for row in hits.itertuples():
        with np.load(DATA / "cens" / (row.track + ".npz")) as cache:
            query = cache[f"20_{row.region}"]
        with np.load(DATA / "cens" / (row.target + ".npz")) as cache:
            song = cache["full"]
        sim = query @ song.T
        left, right = max(0, round(row.start*FPS)-25), min(len(song), round(row.end*FPS)+25)
        (score, start, end), path = reference(sim[:, left:right].astype(float))
        if (abs(score-row.score) < 1e-5 and (left+start)/FPS == row.start
                and (left+end)/FPS == row.end):
            break
    else:
        raise ValueError("No reproducible alignment")
    x, y = np.array(path).T
    window = sum(sim[i, i:i+len(song)-len(query)+1] for i in range(len(query))) / len(query)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.8), height_ratios=[1, 1.65])
    style(top)
    top.plot(np.arange(len(window))/FPS, window, lw=1.3, color=COLORS[0])
    top.axvspan(row.start, row.end, color=COLORS[3], alpha=.16)
    top.set(xlabel="Candidate start in reference (s)", ylabel="Mean cosine", xlim=(0, len(song)/FPS))
    top.set_title(f"C   Fixed window   /   {row.track} to {row.target}   /   shaded region from D",
                  loc="left", weight="bold")
    bottom.imshow(1-sim[:, left:right], aspect="auto", origin="lower", cmap="magma_r",
                  extent=[left/FPS, right/FPS, 0, 20], interpolation="nearest")
    bottom.plot((y+left+.5)/FPS, (x+.5)/FPS, color="#00ebee", lw=2)
    bottom.set(xlabel="Reference time (s)", ylabel="Query time (s)")
    bottom.set_title(f"D   DTW path   /   {row.start:.1f} to {row.end:.1f} s   /   estimated alignment",
                     loc="left", weight="bold")
    fig.tight_layout(h_pad=1.6)
    fig.savefig(FIGURES / "alignment.png", dpi=155)
    print("Plot example:", row)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    comparison()
    alignment()
