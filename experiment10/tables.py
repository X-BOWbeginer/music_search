"""Format comparison matrices with units and baseline differences."""
import pandas as pd

from experiment10.encode import OUTPUT, WINDOWS

DURATIONS = (5, *WINDOWS)
POLICIES = {
    **{f"single-{w}": f"Single {w} s" for w in DURATIONS},
    **{f"dual5-{w}": f"Route 5 + {w} s" for w in WINDOWS},
    "fusion5-10": "Fuse 5 + 10 s",
    "match": "Exact match",
    "match-refit": "Exact match, refit",
}


def matrix(table, metric):
    yield "| Query | 5 s | 10 s | 20 s | 30 s | 60 s | Full |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for duration in DURATIONS:
        values = [table.loc[(str(duration), f"natural-{w}"), metric] for w in (*DURATIONS, 0)]
        cells = [f"**{v:.2%}**" if v == max(values) else f"{v:.2%}" for v in values]
        yield f"| {duration} s | " + " | ".join(cells) + " |"


def policies(table, duration):
    yield "| Strategy | R@1 | R@5 | R@10 | MRR | ΔR@1, pp | 95% interval, pp |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for key, label in POLICIES.items():
        row = table.loc[duration, key]
        yield (f"| {label} | {row.recall1:.2%} | {row.recall5:.2%} | {row.recall10:.2%} | "
               f"{row.mrr:.4f} | {100*row.recall1_change:+.2f} | "
               f"[{100*row.recall1_low:+.2f}, {100*row.recall1_high:+.2f}] |")


if __name__ == "__main__":
    data = pd.read_csv(OUTPUT / "metrics.csv", dtype={"duration": str})
    rows = ["# Experiment 10 · Benchmark tables", "",
            "[Protocol](../README.md) · [Dashboard](index.html) · [Metrics](metrics.csv)", "",
            "The first two matrices keep the query intact. Bold values mark row maxima. "
            "The policy tables allow query segmentation. The 5 s single index is the reference. "
            "Changes are in percentage points with paired work-level bootstrap intervals."]
    for dataset in ("Covers80", "SHS"):
        t = data[(data.dataset == dataset) & (data.scope == "all")].set_index(["duration", "method"]).sort_index()
        rows += ["", f"## {dataset}", "", "### Recall@1 by reference window", "",
                 *matrix(t, "recall1"), "", "### Recall@10 by reference window", "", *matrix(t, "recall10")]
        for d, label in [("macro", "Five durations, equal weight"), ("short", "Short queries, 5–20 s")]:
            rows += ["", f"### {label}", "", *policies(t, d)]
    (OUTPUT / "tables.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
