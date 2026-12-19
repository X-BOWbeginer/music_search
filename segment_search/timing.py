"""Measure single-query fixed-window search with the gallery on the GPU."""

import json
import time

import pandas as pd
import torch

from dataset import tracks
from segment_search import RESULTS
from segment_search.benchmark import load, pool
from segment_search.heads import CHECKSUMS, load_head, project


def vector(features, method, weight):
    if method == "H":
        return torch.cat([features["E"] * weight**0.5,
                          features["F"] * (1-weight)**0.5], dim=1)
    return features[method]


@torch.inference_mode()
def run():
    config = json.loads((RESULTS / "selection.json").read_text())
    width, weight = config["common_window"], config["melody_weight"]
    heads = {key: load_head(key).cuda() for key in CHECKSUMS}
    records, queries, meta = load(tracks("test"))
    vectors = project(queries.cuda(), heads)
    trials = []
    for side in "12":
        ids = [key for key in records if key.endswith(side)]
        counts = [len(records[t]) - width + 1 for t in ids]
        bank = project(torch.cat([pool(records[t], width) for t in ids]).cuda(), heads)
        ranges = torch.repeat_interleave(torch.arange(len(ids)), torch.tensor(counts)).cuda()
        selected = [i for i, item in enumerate(meta) if item[0][-1] != side]
        for method in "EFGHIJ":
            gallery = vector(bank, method, weight).contiguous()
            inputs = vector(vectors, method, weight).cpu().numpy()
            output = torch.empty(len(ids), device="cuda")
            for step, idx in enumerate(selected[:10] + selected):
                start = time.perf_counter()
                scores = gallery @ torch.from_numpy(inputs[idx]).cuda()
                output.fill_(-torch.inf).scatter_reduce_(0, ranges, scores, reduce="amax")
                output.cpu()
                elapsed = (time.perf_counter() - start) * 1000
                if step >= 10:
                    trials.append((method, side, idx, elapsed, gallery.nbytes))
    frame = pd.DataFrame(trials, columns=["method", "side", "query", "ms", "bytes"])
    results = frame.groupby("method").agg(
        n=("ms", "size"), mean_ms=("ms", "mean"), median_ms=("ms", "median"),
        p95_ms=("ms", lambda x: x.quantile(.95)), mean_gallery_mib=("bytes", lambda x: x.mean()/2**20))
    print(results)
    results.to_csv(RESULTS / "timing.csv")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
