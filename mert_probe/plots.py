"""Summarize cross-version retrieval and the independent order controls."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mert_probe import RESULTS
from multi_search.plots import style


def layers():
    data = pd.read_csv(RESULTS / "test_layers.csv")
    group = pd.read_csv(RESULTS / "matched_sets.csv")
    blue, teal, accent = "#174d7c", "#007466", "#be550b"
    fig, (ax, control) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(wspace=.28, top=.75, left=.07, bottom=.21, right=.97)
    fig.text(.065, .90, "Cross-version consistency on 60 held-out songs",
             size=16, weight="bold", color="#153048")
    for panel in (ax, control):
        style(panel)
    with np.load(RESULTS / "selection.npz") as selection:
        for task, color, label in [("track", blue, "Whole track"), ("clip", teal, "10 s query")]:
            y = data[task + "_recall1"] * 100
            ax.plot(data.layer, y, label=label, color=color, lw=2)
            idx = int(selection[task + "_layer"])
            ax.scatter(idx, y.iloc[idx-1], s=60, color=color, edgecolor="white", zorder=3)
    ax.set(xticks=[1, 4, 8, 12, 16, 20, 24], xlabel="MERT layer", ylim=(0, ax.get_ylim()[1]*1.25))
    ax.set_title("Recall@1 (%)", loc="left", size=11, weight="bold")
    ax.axhline(100/60, ls=":", color="#879aab")
    ax.legend(ncol=2, frameon=False, loc="upper center", fontsize=9)
    scores = group.mean_rho
    control.hist(scores.iloc[1:], bins=26, color="#91bbce", label="1,000 matched random sets")
    control.axvline(scores.iloc[0], lw=2.5, color=accent, label="32 selected coordinates")
    control.set_title("Number of sets", loc="left", size=11, weight="bold")
    control.set_xlabel("Mean Spearman correlation")
    control.set_ylim(0, control.get_ylim()[1]*1.45)
    control.legend(frameon=False, fontsize=9, loc="upper center")
    fig.text(.065, .036, "Dots mark layers selected by development MRR. The dotted line is random retrieval. Random sets preserve layer counts.",
             color="#46586a", size=9)
    fig.savefig(RESULTS / "consistency.png", dpi=175)
    plt.close(fig)


def controls():
    df = pd.read_csv(RESULTS / "synthetic.csv")
    with np.load(RESULTS / "selection.npz") as selected:
        a, b = int(selected["track_layer"]), int(selected["clip_layer"])
    names = [f"layer_{a}", f"layer_{b}", "selected_32", "track_paired", "clip_paired",
             "merit_mel", "merit_rhy", "merit_tim"]
    labels = [f"Layer {a}", f"Layer {b}", "32 coordinates", f"8 paired (L{a})", f"8 paired (L{b})",
              "MERIT melody", "MERIT rhythm", "MERIT timbre"]
    tasks = df.task.unique()
    tasks_short = ["Order across\ntimbre", "Order across\ntiming", "Order across\nboth", "Timing across\norder", "Timbre across\norder"]
    x = df.pivot(index="feature", columns="task", values="accuracy").loc[names, tasks]*100
    sig = df.pivot(index="feature", columns="task", values="holm_p").loc[names, tasks] < .05
    fig, ax = plt.subplots(figsize=(9.2, 5.5))
    fig.subplots_adjust(top=.75, bottom=.14, left=.21, right=.96)
    fig.text(.05, .90, "Matching synthetic phrase pairs", size=17, weight="bold", color="#153048")
    ax.imshow(x, vmin=35, vmax=100, cmap="GnBu", aspect="auto")
    ax.set(xticks=range(len(tasks)), xticklabels=tasks_short, yticks=range(len(names)), yticklabels=labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    for (i, j), v in np.ndenumerate(x.to_numpy()):
        ax.text(j, i, f"{v:.1f}" + ("*" if sig.iloc[i, j] else ""), ha="center", va="center",
                color="white" if v > 78 else "#102b3f", size=11)
    fig.text(.05, .05, "Accuracy (%) over 128 trials. Chance is 50%.  * Holm-adjusted one-sided p < 0.05 across all probes.",
             color="#46586a", size=9)
    fig.savefig(RESULTS / "controls.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    layers()
    controls()
