"""Exhaustively score 24 layers and store per-candidate alignments."""

import argparse
import time

import numpy as np
import pandas as pd
import torch

from dataset import FPS, LENGTHS, tracks
from frame_processing import RESULTS as PREVIOUS
from frame_processing.benchmark import blocks, gallery_blocks, metadata, rank_rows, transform
from frame_processing.encode import directory
from frame_processing.fit import indices
from layer_scan import LAYERS, RESULTS
from layer_scan.gpu import align
from layer_scan.prepare import read_layer


def setup():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.5)
    with np.load(PREVIOUS / "All_fit.npz") as stats:
        assert stats["cache"] == directory().name
        return {k: torch.from_numpy(stats[k]).cuda() for k in ("mean", "std")}


def sides(split):
    rows = tracks(split)
    for side in "12":
        ids = [r["track"] for r in rows if r["track"].endswith(side)]
        src = [r for r in rows if split == "test" or not r["track"].endswith(side)]
        yield src, ids


def compare(src, ids, banks, params, mode):
    """Average per-layer frame cosines before a shared alignment."""
    lengths = np.tile(np.repeat(np.array(LENGTHS)*FPS, 3), len(src))
    bounds = np.concatenate(([0], lengths.cumsum()))
    queries = [r["track"] for r in src]
    sizes = [banks[0][key][0] for key in ids]

    def encode(keys, part):
        inputs = []
        for bank, stats in zip(banks, params):
            x = torch.from_numpy(np.concatenate([bank[k][part] for k in keys])).cuda()
            inputs.append(transform(x, stats, mode))
        return torch.cat(inputs, dim=1) if len(inputs) > 1 else inputs[0]

    scores = torch.empty((len(lengths), len(ids), 3), dtype=torch.float64, device="cuda")
    for batch in blocks(len(src), 20):
        clips = slice(batch.start*9, batch.stop*9)
        offsets = bounds[clips.start:clips.stop+1] - bounds[clips.start]
        query = encode(queries[batch], 1)
        for group in gallery_blocks(sizes, limit=12000):
            ends = np.cumsum([0] + [len(x) for x in sizes[group]])
            gallery = encode(ids[group], 0)
            sim = query @ gallery.T
            if len(banks) > 1:
                sim.div_(len(banks))
            scores[clips, group] = align(sim, offsets, ends)
            del sim, gallery
        del query
    return scores.cpu().numpy()


def save(split, name, scores):
    folder = RESULTS / split
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.csv"
    rows = []
    for (src, ids), matrix in zip(sides(split), scores):
        assert np.isfinite(matrix).all()
        rows.extend(rank_rows(matrix, metadata(src), ids, name))
    df = pd.DataFrame(rows)
    assert len(df) == (2160 if split == "test" else 360)
    temp = path.with_suffix(".partial")
    df.to_csv(temp, index=False)
    temp.replace(path)
    ranks = df.loc[df.task == "cross", "rank"]
    print(split, name, "hits", (ranks == 1).sum(), "MRR", round((1 / ranks).mean(), 5))


def layer_params(stats, layer):
    ix = indices(f"L{layer}")
    return {k: v[ix] for k, v in stats.items()}


@torch.inference_mode()
def scan(split):
    stats = setup()
    folder = RESULTS / split
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for layer in LAYERS:
        bank = None
        params = layer_params(stats, layer)
        for mode in ("raw", "z"):
            name = f"L{layer}-{mode}"
            cache = folder / f"{name}.npy"
            if cache.exists() and (folder / f"{name}.csv").exists():
                continue
            if bank is None:
                bank = read_layer(split, layer)
            scores = np.stack([compare(src, ids, [bank], [params], mode)
                               for src, ids in sides(split)])
            np.save(cache, scores)
            save(split, name, scores)
        del bank
        print("Layer", layer, "elapsed", round(time.perf_counter()-start, 1), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    scan(parser.parse_args().split)
