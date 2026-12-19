"""Embed the measured benchmarks in an offline comparison page."""
from pathlib import Path

import pandas as pd

from experiment10.encode import OUTPUT

if __name__ == "__main__":
    html = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    metrics = pd.read_csv(OUTPUT / "metrics.csv", dtype={"duration": str})
    storage = pd.read_csv(OUTPUT / "storage.csv")
    html = html.replace("__DATA__", metrics.to_json(orient="records"))
    html = html.replace("__BYTES__", str(storage.bytes_per_index.sum()))
    (OUTPUT / "index.html").write_text(html, encoding="utf-8")
