"""Compare matched configurations on the two 60-candidate benchmarks."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shs_transfer import LAYERS, RESULTS

INK = "#18344b"
GREEN = "#006f5d"
RUST = "#ab572c"
BLUE = "#557aa1"


def run():
    shs = pd.read_csv(RESULTS / "metrics.csv")
    covers = pd.read_csv(Path("layer_scan/results/metrics.csv"))
    scores = shs.pivot(index="method", columns="seconds", values="recall1")*100
    previous = covers[(covers.task == "cross") & (covers.seconds == 0)].set_index("method")
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(left=.063, right=.975, bottom=.24, top=.739, wspace=.19)
    fig.text(.05, .909, "实验七   /   换一批作品，逐维标准化还有效吗？", color=INK, size=19, weight="bold")
    fig.text(.05, .839, "SHS100K-A2A 子集    ·    50 首作品，900 条跨版本查询    ·    每条查询在 60 首候选中检索",
             color="#516579", size=11)
    ax.set_title("各层的 Recall@1（%）", color=INK, loc="left", pad=14, size=12)
    x = np.arange(len(LAYERS))
    for mode, color, marker, label in [("raw", RUST, "s", "SHS 原始"), ("z", GREEN, "o", "SHS 标准化")]:
        values = scores.loc[[f"L{i}-{mode}" for i in LAYERS], 0].to_numpy()
        ax.plot(x, values, color=color, lw=2.4, ms=6, marker=marker, label=label)
    prev = previous.loc[[f"L{i}-z" for i in LAYERS], "recall1"]*100
    ax.plot(x, prev, color=BLUE, marker="D", linestyle="--", ms=4, lw=1.6, label="Covers80 标准化")
    ax.set(xticks=x, xticklabels=LAYERS, xlim=(-.4, len(x)-.6))
    ax.set_xlabel("MERT 层号（选测 12 层）", color=INK, labelpad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=3, frameon=False, fontsize=10)
    bars.set_title("SHS 第 9 层按查询时长分组（%）", color=INK, loc="left", pad=14, size=12)
    times = [5, 10, 20]
    for dx, mode, color in [(-.19, "raw", RUST), (.19, "z", GREEN)]:
        b = bars.bar(np.arange(3)+dx, scores.loc["L9-"+mode, times], width=.35, color=color)
        bars.bar_label(b, fmt="%.1f", padding=4, color=color, fontsize=10)
    bars.set(xticks=range(3), xticklabels=[f"{t} 秒" for t in times])
    bars.set_xlabel("每种时长 300 条查询", color=INK, labelpad=8)
    top = 10*np.ceil((max(scores[0].max(), prev.max(), scores.loc["L9-z", times].max())+6)/10)
    for panel in (ax, bars):
        panel.set_ylim(0, top)
        panel.grid(axis="y", color="#dfe8eb")
        panel.set_axisbelow(True)
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, colors=INK, pad=6)
    fig.text(.05, .04, "两组数据都用 Covers80 开发集的均值和标准差，最终逐帧做 L2。两组作品不同，虚线仅供比较趋势。",
             color="#516579", size=10)
    fig.savefig(RESULTS / "transfer.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
