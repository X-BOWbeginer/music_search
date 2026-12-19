"""Plot performance by normalization, representation, and query duration."""

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from frame_processing import RESULTS

INK = "#19354b"
MUTED = "#506574"
plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def run():
    data = pd.read_csv(RESULTS / "metrics.csv")
    cross = data[data.task == "cross"].pivot(index="method", columns="seconds", values="recall1")
    fig, (ax, lines) = plt.subplots(1, 2, figsize=(12, 5.8), gridspec_kw={"width_ratios": [1, 1.12]})
    fig.subplots_adjust(left=.13, right=.96, bottom=.21, top=.72, wspace=.26)
    fig.text(.055, .905, "实验五   /   对齐前怎样处理 MERT 的每一帧？", color=INK, size=18, weight="bold")
    fig.text(.055, .83, "跨版本 Recall@1（%）    ·    60 首候选    ·    每种设置 1,080 次检索，按时长拆分后各 360 次",
             color=MUTED, size=11)
    spaces = ["L24", "R512", "All"]
    methods = ["raw", "center", "scale", "z", "drop5"]
    values = np.array([[100*cross.at[s+"-"+m, 0] for s in spaces] for m in methods])
    cmap = LinearSegmentedColormap.from_list("scale", ["#edf4f8", "#006452"])
    ax.imshow(values, cmap=cmap, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:.2f}", va="center", ha="center", size=12,
                color="white" if v>values.min()+.55*np.ptp(values) else INK)
    ax.set(yticks=range(5), yticklabels=["仅 L2", "去均值", "除标准差", "Z-score", "去前 5 个主成分"],
           xticks=range(3), xticklabels=["末层 1,024", "随机 512", "全层 24,576"])
    ax.set_title("同一组坐标，改变处理方式", loc="left", size=11, color=INK, pad=14)
    lines.set_title("固定 Z-score，改变特征来源", loc="left", size=11, color=INK, pad=14)
    for name, label, color, marker in [
        ("L6", "第 6 层", "#225a93", "o"), ("L12", "第 12 层", "#a54d19", "s"),
        ("L18", "第 18 层", "#8496aa", "x"), ("L24", "第 24 层", "#894e92", "^"),
        ("R512", "随机 512", "#cc911a", "D"), ("All", "全部 24 层", "#00765e", "v"),
    ]:
        rates = cross.loc[name+"-z", [5, 10, 20]]
        lines.plot(range(3), rates*100, marker=marker, lw=2, color=color, label=label)
    lines.set(xticks=range(3), xticklabels=["5 秒", "10 秒", "20 秒"], xlim=(-.12, 2.12))
    lines.set_axisbelow(True)
    lines.grid(axis="y", color="#dbe4e8")
    lines.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.09),
                 fontsize=9, handlelength=1.3, columnspacing=1.1)
    for panel in (ax, lines):
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=7, colors=INK)
    fig.text(.055, .036, "所有设置最后都做逐帧 L2 归一化。去前 5 个主成分先做中心化。左图颜色越深，首位命中率越高。",
             color=MUTED, size=9)
    fig.savefig(RESULTS / "processing.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    run()
