"""Score fixed five-second queries against complete, shifted reference streams."""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dataset import FPS, RATE
from experiment8.benchmark import rank, sides
from experiment8.features import SETS, rows
from experiment10.benchmark import parameters
from experiment11.encode import CACHE, OFFSETS, OUTPUT, WIDTH, original, shifted
from frame_processing.benchmark import transform
from layer_scan.gpu import align


def query_bank(dataset, params):
    clips = {}
    starts = {}
    for row in rows(dataset):
        if row.get("role") == "distractor":
            continue
        track = row["track"]
        with np.load(original(dataset, track)) as data:
            for region, center in enumerate(row["starts"].split()):
                key = track, f"5_{region}"
                clips[key] = data["9_" + key[1]]
                starts[key] = int(center) / RATE - 2.5
    x = np.stack(list(clips.values()))
    assert x.shape[1:] == (WIDTH, 1024)
    q = transform(torch.from_numpy(x.reshape(-1, 1024)).cuda(), params, "z")
    return q, starts


def references(dataset, track, offsets, params):
    with np.load(original(dataset, track)) as data:
        base = data["9_full"]
    for phase in offsets:
        x = base if phase == 0 else np.load(shifted(dataset, track, phase))
        assert x.shape == (len(base) - phase, 1024)
        yield phase, transform(torch.from_numpy(x).cuda(), params, "z")


def center_weights(n, device):
    local = torch.arange(n, device=device) % WIDTH + 0.5
    return torch.minimum(local, WIDTH - local)[:, None]


def match(sim, phase=0):
    queries = np.arange(0, len(sim) + 1, WIDTH)
    result = align(sim, queries, np.array([0, sim.size(1)]))[:, 0]
    result[:, 1:] += phase
    return result


def score(q, streams):
    """Fuse at the song, similarity-cell or embedding level on a shared clock."""
    paths = []
    for phase, ref in streams:
        sim = q @ ref.T
        paths.append(match(sim, phase))
        if phase == 0:
            maximum = sim
            total = torch.zeros_like(ref)
            weighted = torch.zeros_like(ref)
        else:
            torch.maximum(maximum[:, phase:], sim, out=maximum[:, phase:])
        total[phase:] += ref
        weighted[phase:] += ref * center_weights(len(ref), ref.device)

    paths = torch.stack(paths)
    best = paths[:, :, 0].argmax(0)
    result = {
        "A": paths[best, torch.arange(len(best), device=q.device)],
        "B": match(maximum),
        "C": match(q @ F.normalize(total, dim=1).T),
        "D": match(q @ F.normalize(weighted, dim=1).T),
    }
    return torch.stack(list(result.values())), paths


def predictions(dataset, k, starts, tracks, scores, paths):
    index = {key: i for i, key in enumerate(starts)}
    for sources, gallery in sides(dataset):
        for task in ("cross", "same"):
            side = gallery[0][-1] if task == "cross" else sources[0][-1]
            candidates = [t for t in tracks if t.endswith(side)]
            queries = [(s, f"5_{region}") for s in sources for region in range(3)]
            qi = [index[key] for key in queries]
            gi = [tracks.index(t) for t in candidates]
            for m, method in enumerate("ABCD" if k > 1 else ["L9"]):
                values = scores[m][np.ix_(qi, gi)]
                matrix = values[:, :, 0]
                records = rank(dataset, method, queries, candidates, matrix)
                for i, row in enumerate(records):
                    target = candidates.index(row["target"])
                    winner = candidates.index(row["winner"])
                    row.update(k=k, task=task, query_start=starts[queries[i]],
                               start=values[i, winner, 1] / FPS, end=values[i, winner, 2] / FPS,
                               target_start=values[i, target, 1] / FPS,
                               target_end=values[i, target, 2] / FPS,
                               best_negative=np.delete(matrix[i], target).max())
                    if method == "A":
                        j = paths[:, qi[i], gi[target], 0].argmax()
                        row["target_offset"] = OFFSETS[k][j] / FPS
                    yield row


@torch.inference_mode()
def run(dataset, k):
    start = time.monotonic()
    params = parameters(5, False)
    q, starts = query_bank(dataset, params)
    tracks = [r["track"] for r in rows(dataset)]
    scores, paths = [], []
    for i, track in enumerate(tracks, 1):
        result, individual = score(q, references(dataset, track, OFFSETS[k], params))
        scores.append(result.cpu().numpy())
        paths.append(individual.cpu().numpy())
        if i == 1 or i % 30 == 0:
            print(dataset, k, i, "elapsed", round(time.monotonic()-start, 2))
    scores = np.stack(scores, axis=2)
    paths = np.stack(paths, axis=2)
    assert np.isfinite(scores).all() and np.isfinite(paths).all()
    assert (scores[0, :, :, 0] == paths[:, :, :, 0].max(0)).all()
    if k == 1:
        np.testing.assert_allclose(scores[:, :, :, 0], np.broadcast_to(
            scores[0, :, :, 0], scores[:, :, :, 0].shape), atol=2e-6)
    stem = f"{dataset}_{k}"
    np.savez(CACHE / f"{stem}.npz", scores=scores, paths=paths, tracks=tracks,
             queries=list(starts), offsets=OFFSETS[k])
    frame = pd.DataFrame(predictions(dataset, k, starts, tracks, scores, paths))
    temp = OUTPUT / f"{stem}.tmp"
    frame.to_csv(temp, index=False)
    temp.replace(OUTPUT / f"{stem}.csv")
    cross = frame[frame.task == "cross"]
    print(cross.assign(r1=cross["rank"] == 1, r10=cross["rank"] <= 10,
                       mrr=1/cross["rank"]).groupby("method")[["r1", "r10", "mrr"]].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=SETS, nargs="+", default=SETS)
    parser.add_argument("--k", type=int, choices=OFFSETS, nargs="+", default=list(OFFSETS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    for count in args.k:
        for name in args.dataset:
            run(name, count)
