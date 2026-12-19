"""Compare the paired five-second results with the archived systems."""
import argparse

import numpy as np
import pandas as pd

from experiment8.features import SETS
from experiment11.encode import OFFSETS, OUTPUT

ID = ["track", "region"]
METRICS = ["recall1", "recall5", "recall10", "mrr"]


def five_seconds(path):
    frame = pd.read_csv(path)
    return frame[frame.seconds == 5].set_index(ID).sort_index()


def history(name):
    folder = "layer_scan" if name == "Covers80" else "shs_transfer"
    layers = five_seconds(f"{folder}/results/cross_ranks.csv")
    context = five_seconds(f"experiment10/results/{name}_ranks.csv")
    refit = five_seconds(f"shs_transfer/results/l9_{name}_calibration.csv")
    methods = layers[["L6-z", "L7-z", "L8-z", "L9-z", "Early9+11-z"]].copy()
    methods["L9-10s"] = context["natural-10"]
    methods["L9-fusion"] = context["fusion5-10"]
    methods["L9-SHS-fit"] = refit[refit.calibration == "SHS"]["rank"]
    return methods


def measures(ranks):
    return np.column_stack([ranks == 1, ranks <= 5, ranks <= 10, 1 / ranks])


def verify(name, baseline):
    old = five_seconds(f"experiment8/results/{name}_dtw.csv")
    old = old[old.method == "L9-z"]
    pd.testing.assert_frame_equal(old[["target", "rank", "winner"]],
                                  baseline[["target", "rank", "winner"]])
    delta = (old.target_score - baseline.target_score).abs().max()
    assert delta < 1e-5
    return dict(dataset=name, identical_ranks=len(old), identical_winners=len(old),
                max_target_score_error=delta)


def evaluate(name, counts, tables):
    prior = history(name)
    base = five_seconds(OUTPUT / f"{name}_1.csv")
    base = base[base.task == "cross"]
    assert prior.index.equals(base.index)
    assert not prior.isna().any().any()
    tables["replication"].append(verify(name, base))
    work = base.index.get_level_values("track").str[:-2]
    n = work.nunique()
    assert n == (60 if name == "Covers80" else 50) and (work.value_counts() == 6).all()
    weights = np.random.default_rng(1111).multinomial(n, np.full(n, 1/n), 5000) / n
    controls = {"L9": base["rank"], **dict(prior.items())}
    for count, method in ((5, "A"), (5, "C"), (10, "A")):
        if count in counts:
            data = five_seconds(OUTPUT / f"{name}_{count}.csv")
            reference = data[(data.task == "cross") & (data.method == method)]
            assert reference.index.equals(base.index)
            controls[f"{method}-{count}"] = reference["rank"]
    for label, ranks in prior.items():
        tables["previous"].append(dict(dataset=name, method=label, queries=len(ranks),
                                       **dict(zip(METRICS, measures(ranks).mean(0)))))
    for k in counts:
        data = five_seconds(OUTPUT / f"{name}_{k}.csv")
        assert len(data) == len(base) * 2 * (1 if k == 1 else 4)
        assert data["rank"].between(1, 60).all()
        assert data.winner.eq(data.target).equals(data["rank"].eq(1))
        for (task, method), frame in data.groupby(["task", "method"]):
            assert frame.index.equals(base.index)
            header = dict(dataset=name, k=k, method=method, queries=len(frame), works=n)
            ranks = frame["rank"]
            if task == "same":
                assert frame.target.eq(frame.index.get_level_values("track")).all()
                error = (frame.start - frame.query_start).abs()
                joint = ranks.eq(1) & error.le(1)
                tables["localization"].append(dict(**header, recall1=ranks.eq(1).mean(),
                                                   joint_1s=joint.mean(), hits=joint.sum(),
                                                   median_error_s=error[ranks == 1].median()))
                continue
            assert frame.target.equals(base.target)
            values = measures(ranks)
            tables["metrics"].append(dict(**header, hits=ranks.eq(1).sum(),
                                          **dict(zip(METRICS, values.mean(0)))))
            if k == 1:
                continue
            # Only A takes the maximum after the length-normalized DTW score.
            if method == "A":
                assert (frame.target_score >= base.target_score - 1e-6).all()
                assert (frame.best_negative >= base.best_negative - 1e-6).all()
            target = frame.target_score - base.target_score
            negative = frame.best_negative - base.best_negative
            tables["diagnostics"].append(dict(**header, target_change=target.mean(),
                                              best_negative_change=negative.mean(),
                                              margin_change=(target-negative).mean(),
                                              rank_improved=(ranks < base["rank"]).sum(),
                                              rank_worse=(ranks > base["rank"]).sum()))
            for label, before in controls.items():
                if label == f"{method}-{k}":
                    continue
                delta = values - measures(before)
                by_work = pd.DataFrame(delta).groupby(work).mean().to_numpy()
                lo, hi = np.quantile(weights @ by_work, [.025, .975], axis=0)
                for j, metric in enumerate(METRICS):
                    tables["paired"].append(dict(**header, reference=label, metric=metric,
                                                 change=delta[:, j].mean(), low=lo[j], high=hi[j],
                                                 gained=(delta[:, j] > 0).sum(),
                                                 lost=(delta[:, j] < 0).sum()))


def costs(counts):
    sizes = pd.read_csv("experiment10/results/storage.csv")
    for k in counts:
        for row in sizes.itertuples():
            missing = sum(OFFSETS[k]) * row.recordings * 1024 * 4
            for method in "ABCD" if k > 1 else ["L9"]:
                multi = method in ("A", "B")
                size = k * row.bytes_per_index - missing if multi else row.bytes_per_index
                yield dict(dataset=row.dataset, k=k, method=method, bytes=size,
                           index_ratio=size/row.bytes_per_index, cosine_passes=k if multi else 1,
                           dtw_passes=k if method == "A" else 1)


def run(counts):
    tables = {key: [] for key in ("metrics", "localization", "diagnostics", "paired",
                                 "previous", "replication")}
    for name in SETS:
        evaluate(name, counts, tables)
    tables["storage"] = list(costs(counts))
    for key, rows in tables.items():
        result = pd.DataFrame(rows)
        result.to_csv(OUTPUT / (key + ".csv"), index=False)
        if key == "metrics":
            print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, choices=OFFSETS, nargs="+", default=list(OFFSETS))
    run(parser.parse_args().k)
