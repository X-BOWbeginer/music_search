"""Build comparable Covers80 tables directly from per-query ranks."""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import MANIFEST
from frame_search import RESULTS as FRAMES
from frame_search.probe_dtw import CONTROLS, EXPLORATORY, METHODS
from mert_probe import RESULTS as PROBES
from mert_probe.representations import read, track_scores
from multi_search import RESULTS as MULTI
from segment_search import RESULTS as SEGMENTS

OUT = Path("results")
KEYS = ["task", "track", "region", "seconds"]
METRICS = ["r1", "r5", "r10", "rr"]
POOLS = {"all": [5, 10, 20], "common": [10, 20], "5s": [5], "10s": [10], "20s": [20]}


def trials(split):
    """Validate query identity before allowing different methods to share a table."""
    original = pd.read_csv(FRAMES / f"{split}_predictions.csv")
    original["config"] = original.method
    if split == "dev":
        original["config"] += "/" + original.feature
    reference = original[original.config == original.config.iloc[0]].set_index(KEYS)
    assert reference.index.is_unique
    original["experiment"] = "1"
    probe = pd.read_csv(FRAMES / f"probe_{split}_predictions.csv")
    if split == "test":
        probe = pd.concat([probe, pd.read_csv(FRAMES / "raw_test_predictions.csv")], ignore_index=True)
    probe["config"] = probe.method
    probe["experiment"] = "1-DTW"
    if split == "test":
        assert set(probe.method) == set(METHODS + CONTROLS)
    pooled = pd.read_csv(SEGMENTS / f"{split}_predictions.csv")
    pooled["config"] = pooled.method + "/" + pooled.window.astype(str) + "s"
    pooled["experiment"] = "2"
    matched = pooled[pooled.window == pooled.seconds].copy()
    matched["config"] = matched.method + "/matched"
    frames = [original, probe, pooled, matched]
    for suffix in ("", "_2.5s", "_10s"):
        multi = pd.read_csv(MULTI / f"{split}{suffix}_predictions.csv")
        multi["experiment"] = "3"
        multi["config"] = (multi.method + "/" + multi.width.map("{:g}".format) + "s/"
                            + multi.overlap.astype(str) + "%"
                            + np.where(multi.method == "L", "/k" + multi.top_k.astype(str), ""))
        frames.append(multi)
    data = pd.concat(frames, ignore_index=True)
    assert not data.duplicated(["config", *KEYS]).any()
    ref = reference[["target", "query_start"]]
    check = data.join(ref, on=KEYS, rsuffix="_ref")
    assert check.target.eq(check.target_ref).all()
    np.testing.assert_allclose(check.query_start, check.query_start_ref, atol=1e-7)
    assert data["rank"].between(0, 60 if split == "test" else 20).all()
    assert data.loc[data["rank"] == 0, "method"].eq("L").all()
    assert data.winner.eq(data.target).eq(data["rank"] == 1).all()
    durations = pd.read_csv(MANIFEST).set_index("track").seconds
    for prefix, name in [("target_", "target"), ("", "winner")]:
        valid = data[data[name].notna()]
        if prefix:
            valid = valid[valid["rank"] > 0]
        begin, end = valid[prefix+"start"], valid[prefix+"end"]
        assert begin.ge(0).all() and end.gt(begin).all() and end.le(valid[name].map(durations)).all()
    data["pair"] = data.track.str[:2]
    data["coverage"] = data["rank"] > 0
    data["rr"] = 1/data["rank"].replace(0, np.inf)
    for k in (1, 5, 10):
        data[f"r{k}"] = data["rank"].between(1, k).astype(float)
    data["error"] = (data.target_start-data.query_start).abs()
    data["joint"] = ((data.error <= 1) & data.r1.eq(1)).astype(float)
    data.loc[data.task == "cross", ["error", "joint"]] = np.nan
    return data


def summarize(data, split):
    rows = []
    for label, lengths in POOLS.items():
        d = data[data.seconds.isin(lengths)]
        if 5 in lengths:
            d = d[d.width.ne(10)]
        table = d.groupby(["experiment", "task", "config"], sort=False).agg(
            n=("rr", "size"), hits=("r1", "sum"), recall1=("r1", "mean"),
            recall5=("r5", "mean"), recall10=("r10", "mean"), mrr=("rr", "mean"),
            coverage=("coverage", "mean"), joint_1s=("joint", "mean"),
            median_error_s=("error", "median"), median_ms=("ms", "median"))
        assert table.n.eq((360 if split == "test" else 120)*len(lengths)).all()
        rows.append(table.reset_index().assign(queries=label))
    result = pd.concat(rows, ignore_index=True)
    result["hits"] = result.hits.astype(int)
    result["post_hoc"] = result.config.isin(EXPLORATORY)
    result.to_csv(OUT / f"{split}_metrics.csv", index=False)
    if split == "test":
        result[result.experiment.eq("1-DTW")].to_csv(FRAMES / "probe_metrics.csv", index=False)
    return result


def probe_summary():
    """Recover Recall@10 for every layer, retaining the original task definitions."""
    sides = read("test")
    a, b = [s["tracks"] for s in sides]
    whole = {}
    for i in range(a.shape[1]):
        _, whole[f"layer_{i+1}"] = track_scores(a[:, i], b[:, i])
    ranks = pd.DataFrame(whole)
    ranks.insert(0, "track", [t for s in sides for t in s["ids"]])
    ranks.to_csv(OUT / "whole_layer_ranks.csv", index=False)
    clips = pd.read_csv(PROBES / "test_clip_ranks.csv")
    layers = pd.read_csv(PROBES / "test_layers.csv").set_index("layer")
    rows = []
    for task, raw in [("track", ranks), ("clip", clips)]:
        other = pd.read_csv(PROBES / f"{task}_ranks.csv")
        with np.load(PROBES / "selection.npz") as model:
            chosen = int(model[task+"_layer"])
        assert raw.track.equals(other.track)
        if task == "clip":
            assert raw.region.equals(other.region)
        assert raw[f"layer_{chosen}"].equals(other.raw)
        ranks_only = raw.filter(regex="^layer_").join(other.drop(columns=["track", "region", "raw"]))
        for name, r in ranks_only.items():
            assert r.between(1, 60).all()
            values = dict(n=len(r), hits=(r == 1).sum(), recall1=(r == 1).mean(),
                          recall5=(r <= 5).mean(), recall10=(r <= 10).mean(), mrr=(1/r).mean())
            if name.startswith("layer_"):
                layer = int(name.split("_")[1])
                for field in ("recall1", "recall5", "mrr"):
                    np.testing.assert_allclose(values[field], layers.loc[layer, task+"_"+field])
            rows.append(dict(task=task, config=name, selected_layer=chosen, **values))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "probe_metrics.csv", index=False)
    return result


def intervals(data):
    """Bootstrap paired score differences over whole works, keeping both directions."""
    cross = data[data.task.eq("cross")]
    pairs = [(m, "B") for m in METHODS + CONTROLS]
    pairs += [("S32", "R32"), ("S512", "R512"), ("S512", "S32"),
              ("S512", "S128"), ("S512", "B+S512"), ("S512", "H/10s"),
              ("S512", "K/5s/50%"), ("B", "A"), ("H/10s", "B"),
              ("R512", "R512-raw"), ("S512", "S512-raw"), ("R512", "K/5s/50%")]
    sample = np.random.default_rng(42).integers(0, 60, (10000, 60))
    rows = []
    for label, lengths in POOLS.items():
        part = cross[cross.seconds.isin(lengths)]
        table = part.groupby(["pair", "config"])[METRICS].mean().unstack("config")
        assert len(table) == 60
        for left, right in pairs:
            for metric in METRICS:
                delta = (table[metric, left] - table[metric, right]).to_numpy()
                assert np.isfinite(delta).all()
                low, high = np.quantile(delta[sample].mean(1), [.025, .975])
                rows.append([label, left, right, metric, delta.mean(), low, high])
    result = pd.DataFrame(rows, columns=["queries", "left", "right", "metric", "delta", "low", "high"])
    result.round(12).to_csv(OUT / "paired_intervals.csv", index=False)


def paired_ranks(raw):
    cross = raw[raw.task.eq("cross")]
    ranks = cross.pivot(index=["track", "region", "seconds"], columns="config", values="rank")
    assert len(ranks) == 1080 and ranks.loc[:, list(METHODS)].notna().all().all()
    ranks.to_csv(OUT / "cross_ranks.csv")
    hits = ranks[["B", "S32", "S128", "S512", "R512", "B+S512", "H/10s", "K/5s/50%"]].eq(1)
    by_work = hits.groupby(hits.index.get_level_values("track").str[:2]).sum()
    by_work.index.name = "pair"
    by_work.to_csv(OUT / "hits_by_work.csv")


def dashboard(dev, test, probes):
    dev = dev.assign(task="dev")
    lengths = {0: "all", -1: "common", 5: "5s", 10: "10s", 20: "20s"}
    folder = Path("frame_processing/results")
    if (folder / "metrics.csv").exists() and (folder / "dev_metrics.csv").exists():
        extra = pd.read_csv(folder / "metrics.csv")
        fit = pd.read_csv(folder / "dev_metrics.csv").assign(task="dev")
        tables = [extra, fit]
        if (folder / "seeds.csv").exists():
            tables.append(pd.read_csv(folder / "seeds.csv"))
        for table in tables:
            table["queries"] = table.seconds.map(lengths)
            table["config"] = "P5/" + table.method
            table["experiment"] = "5"
            table["post_hoc"] = False
        dev = pd.concat([dev, fit], ignore_index=True)
        if len(tables) == 3:
            tables[2]["experiment"] = "5-R"
        test = pd.concat([test, extra, *tables[2:]], ignore_index=True)
    folder = Path("layer_scan/results")
    if (folder / "metrics.csv").exists() and (folder / "dev_metrics.csv").exists():
        fit = pd.read_csv(folder / "dev_metrics.csv").assign(task="dev")
        extra = pd.read_csv(folder / "metrics.csv")
        for table in (fit, extra):
            table["queries"] = table.seconds.map(lengths)
            table["config"] = "P6/" + table.method
            table["experiment"] = np.where(table.method.str.startswith(("Early", "Late")), "6-F", "6")
            table["post_hoc"] = False
        dev = pd.concat([dev, fit], ignore_index=True)
        test = pd.concat([test, extra], ignore_index=True)
    probes = probes.assign(experiment="4", post_hoc=False,
                           queries=np.where(probes.task.eq("clip"), "10s", "track"))
    probes.loc[probes.task == "clip", "task"] = "cross"
    data = pd.concat([test, dev, probes], ignore_index=True)
    transfer = Path("shs_transfer/results/metrics.csv")
    if transfer.exists():
        external = pd.read_csv(transfer)
        external["task"] = "shs"
        external["queries"] = external.seconds.map(lengths)
        external["config"] = "P7/" + external.method
        external["experiment"] = "7"
        external["post_hoc"] = False
        data = pd.concat([data, external], ignore_index=True)
    columns = ["experiment", "config", "task", "queries", "n", "hits", "recall1",
               "recall5", "recall10", "mrr", "joint_1s", "median_error_s", "post_hoc"]
    assert not data.duplicated(["config", "task", "queries"]).any()
    template = Path("benchmark_template.html.in").read_text(encoding="utf-8")
    payload = data[columns].to_json(orient="records", double_precision=12)
    initial = test[(test.task == "cross") & (test.queries == "all")]
    rows = []
    for row in initial.sort_values("mrr", ascending=False).itertuples():
        flag = " †" if row.post_hoc else ""
        cells = [row.experiment, row.config + flag, row.hits, f"{row.recall1:.2%}",
                 f"{row.recall5:.2%}", f"{row.recall10:.2%}", f"{row.mrr:.4f}"]
        rows.append("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in cells) + "</tr>")
    page = template.replace("__INITIAL_ROWS__", "\n".join(rows)).replace("__DATA__", payload)
    (OUT / "benchmark.html").write_text(page, encoding="utf-8")


def appendix(test, probes):
    """Keep an accessible text copy of every retrieval configuration."""
    lines = ["# 全部检索配置", "", "[总报告](../report.md) · [可筛选表格](benchmark.html) · "
             "[逐时长及同录音结果](test_metrics.csv) · [开发集对照](dev_metrics.csv)", "",
             "各节内使用同一批查询，按 MRR 降序。† 标记使用过测试集选坐标的探索性结果。"
             "实验四的完整单层已包含开发集选中的层，表中不重复列出。", ""]
    cross = test[test.task == "cross"]
    sections = [
        ("5、10、20 秒跨版本查询，每种配置 1,080 条", cross[cross.queries == "all"]),
        ("10、20 秒跨版本查询，实验三每种配置 720 条",
         cross[(cross.queries == "common") & (cross.experiment == "3")]),
        ("实验四，10 秒跨版本查询，每种配置 360 条", probes[probes.task == "clip"]),
        ("实验四，整曲跨版本，每种配置 120 条", probes[probes.task == "track"]),
    ]
    for title, part in sections:
        lines.extend(["## " + title, "", "| 配置 | 首位命中 | R@1 | R@5 | R@10 | MRR |",
                      "|---|---:|---:|---:|---:|---:|"])
        for r in part.sort_values("mrr", ascending=False).itertuples():
            flag = " †" if r.config in EXPLORATORY else ""
            lines.append(f"| {r.config}{flag} | {r.hits} | {r.recall1:.2%} | {r.recall5:.2%} "
                         f"| {r.recall10:.2%} | {r.mrr:.4f} |")
        lines.append("")
    (OUT / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def run():
    OUT.mkdir(exist_ok=True)
    dev = summarize(trials("dev"), "dev")
    raw = trials("test")
    test = summarize(raw, "test")
    probes = probe_summary()
    intervals(raw)
    paired_ranks(raw)
    dashboard(dev, test, probes)
    appendix(test, probes)
    print("Rows", len(dev), len(test), len(probes))
    main = test.query("queries == 'all' and task == 'cross'").sort_values("mrr", ascending=False)
    main.to_csv(OUT / "cross_all.csv", index=False)
    print(main[["config", "hits", "recall1", "recall5", "recall10", "mrr"]].head(15).round(4))


if __name__ == "__main__":
    run()
