"""Search only the new half-second index and compare with archived one-second C."""
import numpy as np
import pandas as pd
import torch

from dataset import FPS
from experiment8.benchmark import rank, sides
from experiment8.features import SETS
from experiment11.benchmark import match, query_bank
from experiment11.evaluate import ID, METRICS, five_seconds, measures
from experiment13.encode import CACHE, OUTPUT, parameters
from frame_search.matching import dtw


def baseline(name):
    old = five_seconds(f"experiment11/results/{name}_5.csv")
    return old[(old.task == "cross") & (old.method == "C")]


@torch.inference_mode()
def search(name):
    queries, starts = query_bank(name, parameters())
    groups = queries.view(-1, 5*FPS, 1024)
    index = {key: i for i, key in enumerate(starts)}
    records, checks = [], []
    frames = old_windows = new_windows = 0
    for sources, gallery in sides(name):
        keys = [(s, f"5_{j}") for s in sources for j in range(3)]
        q = groups[[index[key] for key in keys]].flatten(0, 1)
        columns = []
        for j, track in enumerate(gallery):
            ref = np.load(CACHE / name / (track + ".npy"))
            assert ref.shape[1] == 1024 and ref.dtype == np.float32
            frames += len(ref)
            old_windows += len(range(0, len(ref)*4800, 24000))
            new_windows += len(range(0, len(ref)*4800, 12000))
            paths = match(q @ torch.from_numpy(ref).cuda().T).cpu().numpy()
            columns.append(paths)
            if j in (0, 29, 59):
                for i in (0, len(keys)//2, len(keys)-1):
                    sim = q[i*25:(i+1)*25].cpu().numpy() @ ref.T
                    score, begin, end = dtw(sim)
                    assert tuple(paths[i, 1:]) == (begin, end)
                    checks.append(abs(paths[i, 0]-score))
        results = np.stack(columns, axis=1)
        ranked = rank(name, "C", keys, gallery, results[:, :, 0])
        for i, row in enumerate(ranked):
            winner = results[i, gallery.index(row["winner"])]
            target = results[i, gallery.index(row["target"])]
            row.update(query_start=starts[keys[i]], start=winner[1]/FPS, end=winner[2]/FPS,
                       target_start=target[1]/FPS, target_end=target[2]/FPS, hop_s=0.5)
        records.extend(ranked)
    assert max(checks) < 2e-6
    size = frames * 1024 * 4
    storage = pd.read_csv("experiment11/results/storage.csv")
    previous = storage[(storage.dataset == name) & (storage.k == 5) & (storage.method == "C")]
    assert size == previous.bytes.item()
    costs = dict(dataset=name, frames=frames, bytes_per_index=size, windows_1s=old_windows,
                 windows_05s=new_windows, encoded_now=new_windows-old_windows,
                 paths_checked=len(checks), max_cpu_score_error=max(checks))
    frame = pd.DataFrame(records).set_index(ID).sort_index()
    return frame, costs


def compare(name, frame):
    old = baseline(name)
    assert old.index.equals(frame.index) and old.target.equals(frame.target)
    np.testing.assert_allclose(old.query_start, frame.query_start, rtol=0, atol=1e-8)
    assert frame["rank"].eq(1).equals(frame.winner.eq(frame.target))
    work = frame.index.get_level_values("track").str[:-2]
    n = work.nunique()
    assert (work.value_counts() == 6).all() and n == (60 if name == "Covers80" else 50)
    frame["rank_1s"] = old["rank"]
    frame.to_csv(OUTPUT / f"{name}_predictions.csv")
    metrics, paired = [], []
    for hop, ranks in [(1.0, old["rank"]), (.5, frame["rank"])]:
        metrics.append(dict(dataset=name, hop_s=hop, queries=len(frame), works=n,
                            hits1=ranks.eq(1).sum(), hits10=ranks.le(10).sum(),
                            **dict(zip(METRICS, measures(ranks).mean(0)))))
    delta = measures(frame["rank"]) - measures(old["rank"])
    by_work = pd.DataFrame(delta).groupby(work).mean().to_numpy()
    draws = np.random.default_rng(1313).multinomial(n, np.full(n, 1/n), 5000) / n
    low, high = np.quantile(draws @ by_work, [.025, .975], axis=0)
    for i, metric in enumerate(METRICS):
        paired.append(dict(dataset=name, metric=metric, change=delta[:, i].mean(),
                           low=low[i], high=high[i], gained=(delta[:, i] > 0).sum(),
                           lost=(delta[:, i] < 0).sum()))
    return metrics, paired


def run():
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics, paired, costs = [], [], []
    for name in SETS:
        frame, cost = search(name)
        results, changes = compare(name, frame)
        metrics.extend(results)
        paired.extend(changes)
        costs.append(cost)
    for stem, table in [("metrics", metrics), ("paired", paired), ("cost", costs)]:
        data = pd.DataFrame(table)
        data.to_csv(OUTPUT / f"{stem}.csv", index=False)
        print(data.round(6).to_string(index=False))


if __name__ == "__main__":
    run()
