"""Exhaustive frame retrieval with blockwise cosine matrices and the original DTW."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import time

import numba
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dataset import FPS, LENGTHS, RATE, tracks
from frame_processing import RESULTS
from frame_processing.encode import directory, load
from frame_processing.fit import SMALL, SPACES, indices, methods
from frame_search.matching import dtw


def parameters(space):
    with np.load(RESULTS / f"{space}_fit.npz") as f:
        assert f["cache"] == directory().name
        return {k: torch.from_numpy(f[k]).cuda() for k in f.files if k not in ("cache", "n")}


def transform(x, params, method):
    """Apply one development-fitted transformation followed by frame L2."""
    if method not in ("raw", "scale"):
        x = x - params["mean"]
    if method in ("scale", "z"):
        x = x / params["std"]
    if method == "drop5":
        top = params["basis"][:, :5]
        x = x - (x @ top) @ top.T
    if method.startswith(("white", "pca")):
        k = 512 if method.endswith("512") else x.shape[1]
        x = x @ params["basis"][:, :k]
        if method.startswith("white"):
            values = params["values"][:k]
            x = x * torch.rsqrt(values + 1e-6*values[0])
    return F.normalize(x, dim=1)


@numba.njit(parallel=True, nogil=True, cache=True)
def align(sim, queries, songs):
    """Align each query with each track independently, never across a boundary."""
    nq, ns = len(queries)-1, len(songs)-1
    result = np.empty((nq, ns, 3))
    for pos in numba.prange(nq*ns):
        i, j = pos//ns, pos%ns
        block = sim[queries[i]:queries[i+1], songs[j]:songs[j+1]]
        score, start, end = dtw(block)
        result[i, j, 0] = score
        result[i, j, 1] = start
        result[i, j, 2] = end
    return result


def metadata(rows):
    """Match the time order in dataset.clips and the raw feature files."""
    return [(r["track"], region, length, int(center)/RATE - length/2)
            for r in rows for length in LENGTHS
            for region, center in enumerate(r["starts"].split())]


def load_bank(rows, space):
    ix = indices(space)
    bank = {}
    for row in rows:
        full, query = load(row)
        if isinstance(ix, np.ndarray):
            full, query = np.take(full, ix, axis=1), np.take(query, ix, axis=1)
        elif space != "All":
            full, query = full[:, ix].copy(), query[:, ix].copy()
        bank[row["track"]] = (full, query)
    return bank


def encode(arrays, params, method):
    """Transform a block without keeping the full gallery in GPU memory."""
    x = torch.from_numpy(np.concatenate(arrays)).cuda()
    return transform(x, params, method)


def blocks(count, size):
    for start in range(0, count, size):
        yield slice(start, min(start+size, count))


def gallery_blocks(gallery, limit=9000):
    """Keep whole tracks together under a soft frame limit."""
    first = 0
    count = 0
    for j, track in enumerate(gallery):
        if count and count + len(track) > limit:
            yield slice(first, j)
            count, first = 0, j
        count += len(track)
    yield slice(first, len(gallery))


def compare(queries, gallery, params, method, worker):
    """Stage queries on the host. Batch only complete queries and songs."""
    lengths = np.tile(np.repeat(np.array(LENGTHS)*FPS, 3), len(queries))
    offsets = np.concatenate(([0], lengths.cumsum()))
    assert offsets[-1] == sum(map(len, queries))
    qblocks = []
    for sl in blocks(len(queries), 5):
        part = slice(sl.start*9, sl.stop*9)
        bounds = offsets[part.start:part.stop+1] - offsets[part.start]
        features = encode(queries[sl], params, method)
        qblocks.append((part, bounds, features.cpu()))
        del features
    scores = np.empty((len(lengths), len(gallery), 3))
    pending = None
    for sl in gallery_blocks(gallery):
        refs = gallery[sl]
        ends = np.cumsum([0] + [len(x) for x in refs])
        bank = torch.empty((ends[-1], qblocks[0][2].shape[1]), device="cuda")
        for j, track in enumerate(refs):
            bank[ends[j]:ends[j+1]] = encode([track], params, method)
        for part, bounds, q in qblocks:
            sim = (q.cuda() @ bank.T).cpu().numpy()
            if pending:
                scores[dest] = pending.result()
            dest = (part, sl)
            pending = worker.submit(align, sim, bounds, ends)
        del bank
    scores[dest] = pending.result()
    assert np.isfinite(scores).all()
    return scores


def rank_rows(scores, meta, ids, config):
    order = np.argsort(-scores[:, :, 0], axis=1, kind="stable")
    for i, (track, region, length, begin) in enumerate(meta):
        task = "same" if track.endswith(ids[0][-1]) else "cross"
        target = ids.index(track[:-1]+ids[0][-1])
        best = order[i, 0]
        hit, left, right = scores[i, best]
        score, a, b = scores[i, target]
        yield dict(method=config, task=task, track=track, region=region, seconds=length,
                   query_start=begin, target=ids[target], rank=order[i].tolist().index(target)+1,
                   winner=ids[best], score=hit, start=left/FPS, end=right/FPS,
                   target_score=score, target_start=a/FPS, target_end=b/FPS)


@torch.inference_mode()
def run(split, spaces, output=None, banks=None):
    if split == "test" and "All" in spaces:
        from frame_processing.wide import run as run_wide
        run_wide()
        spaces = [space for space in spaces if space != "All"]
        if not spaces:
            return
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    threads = min(8, numba.config.NUMBA_NUM_THREADS)
    numba.set_num_threads(threads)
    align(np.eye(25, 100, dtype=np.float32), np.array([0, 25]), np.array([0, 100]))
    rows = tracks(split)
    path = output or RESULTS / split
    path.mkdir(exist_ok=True)
    with ThreadPoolExecutor(1, initializer=numba.set_num_threads, initargs=(threads,)) as worker:
        evaluate(spaces, rows, split, path, worker, banks)


def evaluate(spaces, rows, split, path, worker, banks):
    for space in spaces:
        params = parameters(space)
        bank = banks.get(space) if banks else None
        for method in methods(space):
            config = space+"-"+method
            dest = path / f"{config}.csv"
            if dest.exists():
                continue
            if bank is None:
                bank = load_bank(rows, space)
            t = time.perf_counter()
            trials = []
            for side in "12":
                ids = [track for track in bank if track.endswith(side)]
                src = [r for r in rows if split == "test" or not r["track"].endswith(side)]
                query = [bank[r["track"]][1] for r in src]
                gallery = [bank[k][0] for k in ids]
                scores = compare(query, gallery, params, method, worker)
                trials.extend(rank_rows(scores, metadata(src), ids, config))
            df = pd.DataFrame(trials)
            assert len(df) == (2160 if split == "test" else 360)
            temp = dest.with_suffix(".partial")
            df.to_csv(temp, index=False)
            temp.replace(dest)
            rank = df[df.task.eq("cross")]["rank"]
            print(split, config, "hits", (rank == 1).sum(), "MRR", round((1/rank).mean(), 4),
                  "elapsed", round(time.perf_counter()-t, 1), "s")
        del bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--spaces", nargs="+", choices=SPACES+SMALL, default=SPACES+SMALL)
    run(**vars(parser.parse_args()))
