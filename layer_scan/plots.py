"""Draw the full layer scan with the three query durations aligned."""

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from layer_scan import LAYERS, RESULTS

INK = "#18344B"
GREEN = "#007661"
BROWN = "#A95425"


def run():
    data = pd.read_csv(RESULTS / "singles.csv")
    cross = data[data.task == "cross"].pivot(index="method", columns="seconds", values="recall1")
    z = cross.loc[[f"L{i}-z" for i in LAYERS]] * 100
    raw = cross.loc[[f"L{i}-raw" for i in LAYERS]] * 100
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, (ax, heat) = plt.subplots(2, figsize=(13.2, 7.3), height_ratios=[2.9, 1])
    fig.subplots_adjust(left=.08, right=.97, top=.81, bottom=.155, hspace=.35)
    fig.text(.053, .924, "实验六   /   哪一层最适合跨版本片段检索？", size=19, weight="bold", color=INK)
    fig.text(.053, .868, "Covers80    ·    每层 1,024 维    ·    60 首候选    ·    每个配置 1,080 条跨版本查询",
             size=11, color="#536678")
    for frame, color, label, marker in [(raw, BROWN, "原始特征 + L2", "s"),
                                        (z, GREEN, "逐维标准化 + L2", "o")]:
        vals = frame[0].values
        ax.plot(LAYERS, vals, color=color, label=label, lw=2.5, marker=marker, ms=5)
        k = vals.argmax()
        ax.annotate(f"L{k+1}   {vals[k]:.2f}%", (k+1, vals[k]), xytext=(0, 12),
                    textcoords="offset points", ha="center", color=color, weight="bold")
    ax.set(xlim=(.5, 24.5), xticks=list(LAYERS), ylim=(8, 50), yticks=[10, 20, 30, 40, 50])
    ax.set_ylabel("Recall@1（%）", color=INK, labelpad=10)
    ax.legend(loc="lower right", frameon=False, ncol=2, fontsize=10)
    ax.grid(axis="y", color="#e2e9ec")
    ax.set_axisbelow(True)
    vals = z[[5, 10, 20]].values.T
    colors = LinearSegmentedColormap.from_list("levels", ["#edf5f4", "#83c5b8", "#005648"])
    heat.imshow(vals, cmap=colors, aspect="auto")
    heat.set(yticks=[0, 1, 2], yticklabels=["5 秒", "10 秒", "20 秒"],
             xticks=range(24), xticklabels=list(LAYERS))
    heat.set_title("逐维标准化后的 Recall@1（%）    ·    每种时长各 360 条", loc="left", color=INK, pad=10, size=11)
    for (i, j), value in np.ndenumerate(vals):
        heat.text(j, i, f"{value:.1f}", ha="center", va="center", size=8.6,
                  color="white" if value > vals.min()+.7*np.ptp(vals) else INK,
                  weight="bold" if value == vals[i].max() else "normal")
    for panel in (ax, heat):
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6, colors=INK, labelsize=10)
    heat.set_xlabel("MERT 层号", color=INK, labelpad=8)
    fig.text(.053, .028, "图中标注各曲线在测试集上的最高值。开发集按 MRR 选出的单层为第 9 层。", size=10, color="#536678")
    fig.savefig(RESULTS / "layers.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
