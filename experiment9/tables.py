"""Generate all-duration metric tables from the validated rankings."""
import pandas as pd

from experiment9.evaluate import OUTPUT

data = pd.read_csv(OUTPUT / "metrics.csv", dtype={"seconds": str})
lines = [
    "# Whole-context results",
    "",
    "Recall values are percentages. Changes are percentage points relative to the same method with five-second contexts. L9-fixed uses the original statistics. All other configurations refit the statistics. A dash indicates an unavailable reference.",
    "",
    "[Dashboard](index.html) · [Metrics and paired intervals](metrics.csv) · [Protocol](../README.md)",
]
for dataset in ("Covers80", "SHS"):
    for seconds in ("5-20", "5", "10", "20", "30", "60", "0"):
        title = "Full track" if seconds == "0" else seconds + " s"
        subset = data[(data.dataset == dataset) & (data.scope == "all") & (data.seconds == seconds)]
        lines += ["", f"## {dataset} · {title} · {subset.queries.iloc[0]} queries", "",
                  "| Method | R@1 | ΔR@1 | R@5 | R@10 | ΔR@10 | MRR |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in subset.itertuples():
            d1 = f"{100*r.delta_recall1:+.2f}" if pd.notna(r.delta_recall1) else "—"
            d10 = f"{100*r.delta_recall10:+.2f}" if pd.notna(r.delta_recall10) else "—"
            lines.append(f"| {r.method} | {r.recall1*100:.2f} | {d1} | {r.recall5*100:.2f} | "
                         f"{r.recall10*100:.2f} | {d10} | {r.mrr:.4f} |")
(OUTPUT / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
