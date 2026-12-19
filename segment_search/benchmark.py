"""Search a grid of database window sizes with fixed-length pooled queries."""

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

from dataset import LENGTHS, MANIFEST, RATE, tracks
from segment_search import CACHE, RESULTS, WINDOWS
from segment_search.heads import CHECKSUMS, load_head, project

WEIGHTS = (0.25, 0.50, 0.75)


def pool(x, width):
    """Compute raw window means at every whole second within one track."""
    return x.unfold(0, width, 1).mean(-1)


def load(rows):
    fingerprint = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    records, queries, metadata = {}, [], []
    for row in rows:
        track = row["track"]
        with np.load(CACHE / f"{track}.npz") as cache:
            assert cache["manifest"] == fingerprint
            assert cache["layers"].tolist() == [3, 4, 5, 6, 23, 24]
            records[track] = torch.from_numpy(cache["full"])
            for region, center in enumerate(row["starts"].split()):
                for seconds in LENGTHS:
                    queries.append(cache[f"{seconds}_{region}"])
                    metadata.append((track, region, seconds, int(center) / RATE - seconds/2))
    return records, torch.from_numpy(np.stack(queries)), metadata


def match(query, bank, weights):
    """Combine melody and rhythm at the same position before choosing a maximum."""
    mel = query["E"] @ bank["E"].T
    rhy = query["F"] @ bank["F"].T
    yield "E", mel
    yield "F", rhy
    for weight in weights:
        yield f"H{weight}", torch.lerp(rhy, mel, weight)
    for name in ("G", "I", "J"):
        yield name, query[name] @ bank[name].T


def collect(sim, counts):
    """Return each song's maximum and its track-relative time in seconds."""
    winners = [s.max(dim=1) for s in sim.split(counts, dim=1)]
    scores = torch.stack([s.values for s in winners], dim=1)
    starts = torch.stack([s.indices for s in winners], dim=1)
    return scores.cpu().numpy(), starts.cpu().numpy()


def predictions(scores, starts, ids, metadata, width, method, split):
    order = np.argsort(-scores, axis=1, kind="stable")
    for i, (track, region, seconds, query_start) in enumerate(metadata):
        same = track[-1] == ids[0][-1]
        if same and split == "dev":
            continue
        target = ids.index(track[:-1] + ids[0][-1])
        best = order[i, 0]
        rank = order[i].tolist().index(target) + 1
        yield dict(method=method, task="same" if same else "cross", window=width,
                   track=track, region=region, seconds=seconds, query_start=query_start,
                   target=ids[target], rank=rank, winner=ids[best],
                   score=scores[i, best], start=starts[i, best], end=starts[i, best]+width,
                   target_score=scores[i, target], target_start=starts[i, target],
                   target_end=starts[i, target]+width)


def select(dev):
    scores = dev.assign(rr=1/dev["rank"]).groupby(["method", "window"]).rr.mean().unstack()
    scores["mean"] = scores.mean(axis=1)
    scores.to_csv(RESULTS / "development.csv")
    fusion = scores.loc[scores.index.str.startswith("H"), "mean"].idxmax()
    active = scores.loc[["E", "F", "G", fusion, "I", "J"], list(WINDOWS)]
    window = active.mean(axis=0).idxmax()
    return {"melody_weight": float(fusion[1:]), "common_window": int(window)}


@torch.inference_mode()
def run(split, smoke=False):
    RESULTS.mkdir(exist_ok=True)
    selection = RESULTS / "selection.json"
    name = "smoke" if smoke else split
    weights = WEIGHTS if split == "dev" else (json.loads(selection.read_text())["melody_weight"],)
    heads = {key: load_head(key).cuda() for key in CHECKSUMS}
    rows = tracks(split)
    if smoke:
        rows = rows[:6]
    records, queries, metadata = load(rows)
    query = project(queries.cuda(), heads)
    results = []
    start = time.perf_counter()
    for side in "12":
        ids = [track for track in records if track.endswith(side)]
        for width in WINDOWS:
            counts = [len(records[t])-width+1 for t in ids]
            raw = torch.cat([pool(records[t], width) for t in ids]).cuda()
            bank = project(raw, heads)
            del raw
            for method, sim in match(query, bank, weights):
                if split == "test" and method.startswith("H"):
                    method = "H"
                scores, starts = collect(sim, counts)
                results.extend(predictions(scores, starts, ids, metadata, width, method, split))
            del bank, sim
            print(name, side, width, "seconds per window,", round(time.perf_counter()-start, 2), "s elapsed")
    frame = pd.DataFrame(results)
    frame.to_csv(RESULTS / f"{name}_predictions.csv", index=False)
    if split == "dev" and not smoke:
        config = select(frame)
        selection.write_text(json.dumps(config, indent=2))
        print(config)
    print(len(frame), "trials. Peak CUDA MiB", torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--smoke", action="store_true")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(**vars(parser.parse_args()))
