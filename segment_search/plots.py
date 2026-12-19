"""Plot all window lengths on identical scales for the cross-version task."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from segment_search import RESULTS

NAMES = ["E   Melody", "F   Rhythm", "G   Timbre", "H   Melody + rhythm",
         "I    MERT / five layers", "J   MERT / layer 24"]


def plot():
    df = pd.read_csv(RESULTS / "metrics.csv")
    df = df[(df.task == "cross") & (df.seconds > 0)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.3), layout="constrained")
    limit = df.recall1.max()
    for ax, method, name in zip(axes.flat, "EFGHIJ", NAMES):
        grid = df[df.method == method].pivot(index="seconds", columns="window", values="recall1")
        ax.imshow(grid, aspect="auto", vmin=0, vmax=limit, cmap="Blues")
        ax.set_xticks(range(5), grid.columns)
        ax.set_yticks(range(3), grid.index)
        ax.tick_params(length=0, pad=6)
        ax.set_title(name, loc="left", weight="bold", pad=9, color="#173955")
        for edge in ax.spines.values():
            edge.set_visible(False)
        for i, row in enumerate(grid.values):
            for j, val in enumerate(row):
                ax.text(j, i, f"{val*100:.1f}", ha="center", va="center",
                        color="white" if val > limit*0.58 else "#123453")
    fig.suptitle("Cross-version Recall@1 (%)   /   360 queries per cell", weight="bold", fontsize=14)
    fig.supxlabel("Database window (s)")
    fig.supylabel("Query (s)")
    fig.savefig(RESULTS / "window_sweep.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
