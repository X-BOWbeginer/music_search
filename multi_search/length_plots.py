"""Plot the length sweep on common 10 s and 20 s queries."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from multi_search import RESULTS, OVERLAPS, WIDTHS
from multi_search.plots import LABELS


def run():
    data = pd.read_csv(RESULTS / "length_metrics.csv")
    data = data[data.seconds == 0]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2))
    fig.subplots_adjust(left=.09, right=.97, wspace=.28, hspace=.75, top=.78, bottom=.13)
    fig.text(.08, .935, "Window length and overlap", weight="bold", size=18, color="#153048")
    fig.text(.08, .89, "Covers80   /   720 queries per setting   /   10 s and 20 s excerpts",
             color="#46586a", size=11)
    for i, (task, metric, label, color) in enumerate([
        ("cross", "recall1", "Cross-version    /    Recall@1 (%)", "#104c78"),
        ("same", "joint_1s", "Same recording    /    Top 1 within one second (%)", "#00604f"),
    ]):
        part = data[data.task == task]
        fig.text(.08, (.825, .399)[i], label, weight="bold", color=color, size=11)
        cmap = LinearSegmentedColormap.from_list("ramp", ["#f0f5f9", color])
        lo, hi = 100*part[metric].min(), 100*part[metric].max()
        for ax, method, title in zip(axes[i], "KLM", LABELS):
            table = part[part.method == method].pivot(index="width", columns="overlap", values=metric)
            x = 100*table.loc[list(WIDTHS), list(OVERLAPS)].to_numpy()
            ax.imshow(x, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
            for (r, c), value in np.ndenumerate(x):
                ax.text(c, r, f"{value:.1f}", ha="center", va="center", size=12,
                        color="white" if value > lo+.56*(hi-lo) else "#142a38")
            ax.set(xticks=range(3), xticklabels=[f"{v}%" for v in OVERLAPS],
                   yticks=range(3), yticklabels=[f"{v:g} s" for v in WIDTHS])
            ax.set_title(title, fontsize=10, color="#263746", loc="left", pad=5)
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
    fig.text(.08, .032, "Rows show window length. Columns show overlap. Colors share a scale within each row of panels.",
             color="#46586a", size=9)
    fig.savefig(RESULTS / "lengths.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    run()
