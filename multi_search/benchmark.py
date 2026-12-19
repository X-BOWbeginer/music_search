"""Compare three search algorithms with identical query and gallery segmentation."""

import argparse
import hashlib
from time import perf_counter

import faiss
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dataset import LENGTHS, MANIFEST, RATE, tracks
from multi_search import OVERLAPS, RESULTS, WIDTH, WIDTHS, cache_dir, hop, starts
from multi_search.matching import Gallery

# Main voting budget is constant. Extra runs control for the denser bank.
CONFIGS = (("K", 0), ("L", 100), ("M", 0), ("L", 25), ("L", 50))


def select_grid(embeddings, samples, overlap, width=WIDTH):
    """Take the exact requested start times from the independently encoded grid."""
    positions = starts(samples, overlap, width)
    finest = starts(samples, max(OVERLAPS), width)
    assert positions.step % finest.step == 0
    assert len(embeddings) == len(finest)
    result = np.ascontiguousarray(embeddings[::positions.step // finest.step])
    assert result.shape == (len(positions), 256)
    return result


def load(rows, width=WIDTH):
    signature = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    data = {}
    for row in rows:
        with np.load(cache_dir(width) / (row["track"] + ".npz")) as file:
            assert file["manifest"] == signature and file["width"] == width
            data[row["track"]] = {k: file[k] for k in file.files if "layers" not in k}
    return data


def grid(rows, data, overlap, width=WIDTH):
    records, queries = {}, []
    for row in rows:
        track = row["track"]
        cache = data[track]
        samples = round(float(row["seconds"]) * RATE)
        records[track] = select_grid(cache["full"], samples, overlap, width)
        for region, center in enumerate(row["starts"].split()):
            for length in LENGTHS:
                if length < width:
                    continue
                q = select_grid(cache[f"{length}_{region}"], length * RATE, overlap, width)
                queries.append((track, region, length, int(center)/RATE - length/2, q))
    return records, queries


def prediction(scores, ids, track, step, width=WIDTH):
    target = ids.index(track[:-1] + ids[0][-1])
    order = np.argsort(-scores[:, 0], kind="stable")
    order = order[np.isfinite(scores[order, 0])]
    row = dict(target=ids[target], candidates=len(order), rank=0, winner="")
    for index, prefix in [(target, "target_"), (order[0] if len(order) else None, "")]:
        if index is None or not np.isfinite(scores[index, 0]):
            continue
        value, first, last = scores[index]
        row[prefix + "score"] = value
        row[prefix + "start"] = first * step
        row[prefix + "end"] = (last - 1) * step + width
    if len(order):
        row["winner"] = ids[order[0]]
    if np.isfinite(scores[target, 0]):
        row["rank"] = order.tolist().index(target) + 1
    return row


def measure(records, queries, side, overlap, split, width=WIDTH):
    gallery = Gallery({t: x for t, x in records.items() if t.endswith(side)})
    step = hop(overlap, width) / RATE
    for method, k in CONFIGS:
        if width != WIDTH and k in (25, 50):
            continue
        # Exclude JIT compilation, index construction and initial memory allocation.
        for q in queries[:3]:
            gallery.search(q[-1], method, k)
        for track, region, length, start, query in queries:
            task = "same" if track.endswith(side) else "cross"
            if split == "dev" and task == "same":
                continue
            t = perf_counter()
            scores = gallery.search(query, method, k)
            ms = (perf_counter() - t) * 1000
            result = prediction(scores, gallery.ids, track, step, width)
            yield dict(method=method, top_k=k, width=width, overlap=overlap,
                       hop=step, gallery_segments=len(gallery.bank), task=task,
                       track=track, region=region, seconds=length, query_start=start,
                       query_segments=len(query), ms=ms, **result)


def run(split, smoke=False, width=WIDTH):
    faiss.omp_set_num_threads(1)
    rows = tracks(split)
    if smoke:
        rows = rows[:6]
    RESULTS.mkdir(exist_ok=True)
    data = load(rows, width)
    trials = []
    name = "smoke" if smoke else split
    if width != WIDTH:
        name = f"{name}_{width:g}s"
    with threadpool_limits(limits=1):
        for overlap in OVERLAPS:
            records, queries = grid(rows, data, overlap, width)
            for side in "12":
                trials.extend(measure(records, queries, side, overlap, split, width))
                print(name, overlap, side, len(trials), "trials")
    frame = pd.DataFrame(trials)
    frame.to_csv(RESULTS / f"{name}_predictions.csv", index=False)
    if split == "dev" and not smoke:
        main = frame[frame.top_k.isin([0, 100])].copy()
        main["rr"] = 1 / main["rank"].replace(0, np.inf)
        dev = main.groupby(["method", "overlap"]).rr.mean().unstack()
        filename = "development.csv" if width == WIDTH else f"development_{width:g}s.csv"
        dev.to_csv(RESULTS / filename)
        choice = dev.stack().idxmax()
        print(dev, "Best development MRR", choice)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--width", type=float, choices=WIDTHS, default=WIDTH)
    run(**vars(parser.parse_args()))
