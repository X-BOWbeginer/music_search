"""Plot the effect of five-origin fusion separately for each layer and dataset."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import pandas as pd

from experiment12 import LAYERS, OUTPUT

METRICS = {"recall1": "Recall@1", "recall10": "Recall@10", "mrr": "MRR"}
TEAL = "#087567"
SLATE = "#667990"
INK = "#152e41"


def main():
    data = pd.read_csv(OUTPUT / "metrics.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8))
    fig.subplots_adjust(top=.78, left=.105, right=.97, wspace=.30, hspace=.46, bottom=.125)
    fig.text(.03, .93, "Five-second cover retrieval by MERT layer", size=22, weight="bold",
             color=INK)
    fig.text(.03, .882, "Each layer is searched separately. Only the number of reference time origins changes.",
             size=11, color=SLATE)
    for i, (dataset, group) in enumerate(data.groupby("dataset")):
        fig.text(.024, [.64, .26][i], dataset, ha="center", va="center", rotation=90,
                 size=14, weight="bold", color=INK)
        for ax, (metric, title) in zip(axes[i], METRICS.items()):
            scores = group.pivot(index="layer", columns="method", values=metric)
            ax.set_title(title, loc="left", size=12, color=INK, weight="bold", pad=10)
            ax.plot(LAYERS, scores.single, "--o", color=SLATE, lw=1.6, ms=5, label="One origin")
            ax.plot(LAYERS, scores.C, "-o", color=TEAL, lw=2.3, ms=6, label="C · Five origins")
            best = scores.C.max()
            leaders = scores.index[scores.C == best]
            ax.scatter(leaders, scores.C.loc[leaders], s=102, facecolor="none", edgecolor=TEAL,
                       lw=1.3, zorder=5)
            text = f"{best:.4f}" if metric == "mrr" else f"{best:.2%}"
            ax.text(1, 1.055, text, transform=ax.transAxes, ha="right", va="bottom",
                    color=TEAL, weight="bold", size=11)
            ax.set_xticks(LAYERS, [f"L{n}" for n in LAYERS])
            ax.yaxis.set_major_locator(MaxNLocator(5))
            if metric != "mrr":
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, labelsize=9, colors="#354d61")
            ax.margins(x=.065, y=.14)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d8e1e9", lw=.7)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="center right",
               bbox_to_anchor=(.98, .84), ncol=2, frameon=False, fontsize=10)
    fig.text(.5, .045, "Circles mark the best C result in each panel. Each query has 60 candidates. Covers80 has 360 queries and SHS has 300.",
             ha="center", size=10, color=SLATE)
    fig.savefig(OUTPUT / "layers.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
