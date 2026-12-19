"""Plot retrieval metrics on identical test queries and paired frame comparisons."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from frame_search import RESULTS as FRAMES

OUT = Path("results")
INK = "#19354b"
TEAL = "#007863"
BLUE = "#296397"
OCHRE = "#b9591e"
MUTED = "#506574"
GRID = "#dbe4e8"
plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def compare(data):
    choices = {
        "A": "A · MERT 滑窗", "B": "B · MERT DTW", "C": "C · CENS 滑窗",
        "D": "D · CENS DTW", "E/10s": "E · 旋律", "F/10s": "F · 节奏",
        "G/10s": "G · 音色", "H/10s": "H · 旋律 + 节奏", "I/10s": "I · MERT 五层",
        "J/10s": "J · MERT 末层", "K/5s/50%": "K · 顺序滑动", "L/5s/50%/k100": "L · 偏移投票",
        "M/5s/50%": "M · 分片 DTW", "R512": "R512 · 随机坐标", "S512": "S512 · 筛选坐标",
    }
    df = data.loc[list(choices)]
    y = np.arange(len(df), dtype=float)
    for start in (4, 10, 13):
        y[start:] += .45
    fig, ax = plt.subplots(figsize=(10, 8.2))
    fig.subplots_adjust(left=.24, right=.96, top=.795, bottom=.1)
    fig.text(.055, .925, "跨版本检索    /    正确歌曲排在前几名？", color=INK, size=18, weight="bold")
    fig.text(.055, .878, "60 首候选     ·     1,080 条相同查询     ·     5、10、20 秒各占三分之一", color=MUTED, size=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID)
    ax.hlines(y, 100*df.recall1, 100*df.recall10, color="#c7d6de", lw=2)
    for col, color, k in [("recall1", TEAL, 1), ("recall5", BLUE, 5), ("recall10", OCHRE, 10)]:
        ax.scatter(df[col]*100, y, color=color, s=47, zorder=3, label=f"Recall@{k}")
    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(row.recall1*100-1.3, y[i], f"{row.recall1*100:.1f}", ha="right", va="center",
                color=TEAL, weight="bold", size=9)
        ax.text(77, y[i], f"{row.mrr:.3f}", ha="right", va="center", color=INK, size=10)
    ax.set(yticks=y, yticklabels=list(choices.values()), ylim=(y[-1]+.7, -1.0),
           xticks=np.arange(0, 71, 10), xlim=(0, 78))
    ax.text(77, -.85, "MRR", ha="right", weight="bold", color=INK, size=10)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(-.02, 1.08), frameon=False, fontsize=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=INK)
    fig.text(.055, .024, "横轴为命中率（%）。E–J 使用 10 秒库窗口，K–M 使用 5 秒切片、50% 交叠，L 每片取前 100 个近邻。", size=9, color=MUTED)
    fig.savefig(OUT / "retrieval.png", dpi=160)
    plt.close(fig)


def dtw(data, intervals, timed):
    fig, (ax, ci) = plt.subplots(1, 2, figsize=(11.4, 5.2))
    fig.subplots_adjust(left=.08, right=.96, wspace=.46, top=.73, bottom=.2)
    fig.text(.06, .90, "帧级 DTW    /    哪些维度对检索有帮助？", color=INK, size=17, weight="bold")
    fig.text(.06, .84, "同一批查询、相同对齐算法。左图拆分查询时长，右图合并三种时长。", size=11, color=MUTED)
    for name, color, marker in [("B", MUTED, "o"), ("S32", OCHRE, "v"), ("S128", BLUE, "s"),
                                ("S512", TEAL, "D"), ("R512", "#844a91", "^")]:
        rates = timed.loc[name, ["5s", "10s", "20s"]]*100
        ax.plot([0, 1, 2], rates, label=name, color=color, marker=marker, lw=2)
    ax.set(xticks=[0, 1, 2], xticklabels=["5 秒", "10 秒", "20 秒"], xlim=(-.13, 2.13))
    ax.set_title("首位命中率（%）", loc="left", size=11, color=INK)
    ax.set_ylim(0, max(46, ax.get_ylim()[1]+1))
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, ncol=5, loc="lower center", fontsize=8, columnspacing=.8, handlelength=1)
    sel = intervals.query("metric == 'r1' and right == 'B' and queries == 'all'").set_index("left")
    names = ["S32", "S128", "S512", "R32", "R512", "B+S32", "B+S512", "D+S32", "B+D", "B+D+S32"]
    sel = sel.loc[names]
    for i, row in enumerate(sel.itertuples()):
        color = TEAL if row.low > 0 else (OCHRE if row.high < 0 else MUTED)
        ci.hlines(i, 100*row.low, 100*row.high, color=color, lw=2)
        ci.scatter(100*row.delta, i, s=28, color=color, zorder=3)
        np.testing.assert_allclose(row.delta, data.loc[row.Index, "recall1"]-data.loc["B", "recall1"], atol=1e-9)
    ci.axvline(0, color="#718da0", lw=1, ls="--")
    ci.set(yticks=range(len(names)), yticklabels=names, ylim=(len(names)-.4, -.6))
    ci.set_title("相对 B 的首位命中率变化（百分点）", loc="left", size=11, color=INK)
    ci.grid(axis="x", color=GRID)
    for panel in [ax, ci]:
        panel.set_axisbelow(True)
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6, colors=INK)
    fig.text(.06, .055, "S 为开发集筛选坐标，R 为同层随机坐标。区间为按 60 对歌曲进行 10,000 次配对重采样得到的 95% 区间。", size=9, color=MUTED)
    fig.savefig(FRAMES / "results_dtw.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    table = pd.read_csv(OUT / "test_metrics.csv")
    cross = table[table.task == "cross"]
    all_lengths = cross[cross.queries == "all"].set_index("config")
    compare(all_lengths)
    dtw(all_lengths, pd.read_csv(OUT / "paired_intervals.csv"),
        cross.pivot(index="config", columns="queries", values="recall1"))
