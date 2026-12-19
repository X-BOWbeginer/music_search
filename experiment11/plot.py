"""Plot five-second retrieval quality against the number of indexing origins."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import pandas as pd

from experiment11.encode import OUTPUT

STYLES = {
    "A": ("#096b62", "o", "Best DTW"),
    "B": ("#cf5c1a", "s", "Best cell"),
    "C": ("#355dc2", "^", "Mean vector"),
    "D": ("#92549d", "D", "Center-weighted"),
}
COLUMNS = {"recall1": "Recall@1", "recall10": "Recall@10", "mrr": "MRR"}


def main():
    data = pd.read_csv(OUTPUT / "metrics.csv")
    previous = pd.read_csv(OUTPUT / "previous.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8))
    fig.subplots_adjust(top=.76, left=.088, right=.975, wspace=.27, hspace=.38, bottom=.14)
    fig.text(.028, .934, "Five-second cover retrieval", size=22, weight="bold", color="#152d40")
    fig.text(.028, .885, "Each point uses the same queries. Only the reference time origins and combination rule change.",
             fontsize=11, color="#3c5063")
    for i, (dataset, rows) in enumerate(data.groupby("dataset")):
        fig.text(.023, [.64, .28][i], dataset, rotation=90, ha="center", va="center",
                 fontsize=14, weight="bold", color="#152d40")
        ticks = sorted(rows.k.unique())
        for ax, (metric, title) in zip(axes[i], COLUMNS.items()):
            ax.set_title(title, fontsize=12, color="#152d40", loc="left", weight="bold", pad=10)
            old = previous.loc[previous.dataset == dataset, metric].max()
            for method, (color, marker, label) in STYLES.items():
                values = rows[rows.method.isin(["L9", method])].sort_values("k")
                ax.plot(range(len(ticks)), values[metric], color=color, label=f"{method}   {label}",
                        lw=2, marker=marker, ms=6, mec="white", mew=.7, markevery=(1, 1))
            ax.axhline(old, ls=(0, (4, 4)), color="#5d6b78", label="Earlier best", lw=1.35)
            ax.scatter(0, rows.loc[rows.k == 1, metric].item(), s=55, zorder=8, color="#192e3a")
            ax.set_xticks(range(len(ticks)), ticks)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            if metric.startswith("recall"):
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            ax.margins(y=.14, x=.06)
            ax.spines[:].set_visible(False)
            ax.tick_params(axis="both", length=0, colors="#3c5063", pad=6, labelsize=10)
            ax.grid(axis="y", color="#d9e2e8", lw=.7)
            ax.set_axisbelow(True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="center left", frameon=False,
               bbox_to_anchor=(.02, .836), ncol=5, fontsize=10)
    fig.text(.5, .064, "Number of time origins per recording", ha="center", size=11, weight="bold")
    fig.text(.5, .024, "K = 1 is the common L9 baseline. Dashed lines show the highest earlier value for each metric, including SHS recalibration.",
             ha="center", size=9, color="#445968")
    fig.savefig(OUTPUT / "comparison.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
