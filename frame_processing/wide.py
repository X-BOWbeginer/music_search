"""Stream complete 24-layer features and reuse dot products across variants."""

from concurrent.futures import ThreadPoolExecutor
import time

import numba
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dataset import FPS, LENGTHS, RATE, tracks
from frame_processing import DIM, RESULTS
from frame_processing.benchmark import align, blocks, gallery_blocks, metadata, parameters, rank_rows
from frame_processing.encode import QUERY_FRAMES, load
from frame_processing.fit import methods


def prepare(x, params):
    """Store sufficient statistics for exact flat-vector cosine calculations."""
    mean, std = params["mean"], params["std"]
    centered = x - mean
    scaled = centered / std
    pc = centered @ params["basis"]
    values = params["values"]
    return dict(center=centered, z=scaled, pc=pc, mean=centered @ mean + .5*mean.dot(mean),
                offset=scaled @ (mean/std) + .5*(mean/std).square().sum(),
                pca512=F.normalize(pc, dim=1),
                white512=F.normalize(pc*torch.rsqrt(values + 1e-6*values[0]), dim=1),
                raw_norm=x.norm(dim=1), scale_norm=(x/std).norm(dim=1),
                center_norm=centered.norm(dim=1), z_norm=scaled.norm(dim=1),
                drop5_norm=(centered - pc[:, :5] @ params["basis"][:, :5].T).norm(dim=1))


def similarities(a, b):
    """Compute seven similarities using two high-dimensional matrix products."""
    def cosine(dot, name):
        norm = name + "_norm"
        return dot / a[norm][:, None].clamp_min(1e-12) / b[norm].clamp_min(1e-12)

    dot = a["center"] @ b["center"].T
    yield "raw", cosine(dot + a["mean"][:, None] + b["mean"], "raw")
    yield "center", cosine(dot, "center")
    dot.addmm_(a["pc"][:, :5], b["pc"][:, :5].T, alpha=-1)
    yield "drop5", cosine(dot, "drop5")
    dot = a["z"] @ b["z"].T
    yield "scale", cosine(dot + a["offset"][:, None] + b["offset"], "scale")
    yield "z", cosine(dot, "z")
    for name in ("pca512", "white512"):
        yield name, a[name] @ b[name].T


def pack(rows, queries):
    """Release each file mapping immediately after copying the required frames."""
    sizes = [QUERY_FRAMES if queries else round(float(r["seconds"])*RATE)*FPS//RATE
             for r in rows]
    bounds = np.cumsum([0] + sizes)
    out = np.empty((bounds[-1], DIM), dtype=np.float32)
    for i, row in enumerate(rows):
        out[bounds[i]:bounds[i+1]] = load(row)[int(queries)]
    return torch.from_numpy(out), bounds


def compare(rows, refs, params, worker):
    queries, _ = pack(rows, True)
    lengths = np.tile(np.repeat(np.array(LENGTHS)*FPS, 3), len(rows))
    ends = np.cumsum([0, *lengths])
    results = {m: np.empty((len(lengths), len(refs), 3)) for m in methods("All")}
    sizes = [range(round(float(r["seconds"])*RATE)*FPS//RATE) for r in refs]
    groups = list(gallery_blocks(sizes, limit=5200))
    checkpoints = RESULTS / "test" / "blocks"
    checkpoints.mkdir(exist_ok=True)
    pending = None
    start = time.perf_counter()
    for i, songs in enumerate(groups, 1):
        path = checkpoints / f"{refs[songs.start]['track']}_{songs.stop}.npz"
        if path.exists():
            with np.load(path) as saved:
                for name in results:
                    results[name][:, songs] = saved[name]
            continue
        full, bounds = pack(refs[songs], False)
        gallery = prepare(full.cuda(), params)
        del full
        for batch in blocks(len(rows), 5):
            clips = slice(batch.start*9, batch.stop*9)
            qbounds = ends[clips.start:clips.stop+1] - ends[clips.start]
            query = prepare(queries[ends[clips.start]:ends[clips.stop]].cuda(), params)
            for name, matrix in similarities(query, gallery):
                sim = matrix.cpu().numpy()
                if pending:
                    dest[:] = pending.result()
                dest = results[name][clips, songs]
                pending = worker.submit(align, sim, qbounds, bounds)
            del query
        dest[:] = pending.result()
        pending = None
        del gallery, matrix
        torch.cuda.empty_cache()
        temp = path.with_suffix(".partial.npz")
        np.savez(temp, **{k: x[:, songs] for k, x in results.items()})
        temp.replace(path)
        print(refs[0]["track"][-1], i, "/", len(groups), round(time.perf_counter()-start, 1),
              "s, peak MiB", round(torch.cuda.max_memory_allocated()/2**20))
    return results


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.46)
    torch.backends.cuda.matmul.allow_tf32 = False
    threads = min(8, numba.config.NUMBA_NUM_THREADS)
    numba.set_num_threads(threads)
    align(np.eye(25, 100, dtype=np.float32), np.array([0, 25]), np.array([0, 100]))
    path = RESULTS / "test"
    path.mkdir(exist_ok=True)
    params = parameters("All")
    rows = tracks("test")
    out = {m: [] for m in methods("All")}
    with ThreadPoolExecutor(1, initializer=numba.set_num_threads, initargs=(threads,)) as worker:
        for side in "12":
            refs = [r for r in rows if r["track"].endswith(side)]
            ids = [r["track"] for r in refs]
            cache = path / f"side_{side}.npz"
            if not cache.exists():
                scores = compare(rows, refs, params, worker)
                temp = cache.with_suffix(".partial.npz")
                np.savez(temp, **scores)
                temp.replace(cache)
            with np.load(cache) as data:
                for name in out:
                    assert np.isfinite(data[name]).all()
                    out[name].extend(rank_rows(data[name], metadata(rows), ids, "All-"+name))
    for name, trials in out.items():
        df = pd.DataFrame(trials)
        assert len(df) == 2160
        df.to_csv(path / f"All-{name}.csv", index=False)
        r = df.loc[df.task == "cross", "rank"]
        print(name, (r == 1).sum(), round((1/r).mean(), 4))


if __name__ == "__main__":
    run()
