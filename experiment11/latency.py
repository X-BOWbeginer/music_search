"""Time a warm, single-query search on the five-origin reference bank."""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiment8.benchmark import sides
from experiment8.features import SETS
from experiment10.benchmark import parameters
from experiment11.benchmark import center_weights, query_bank, references
from experiment11.encode import OFFSETS, OUTPUT, WIDTH
from layer_scan.gpu import align


def build(dataset, gallery, method, params):
    offsets = OFFSETS[1 if method == "L9" else 5]
    banks = [[] for _ in offsets] if method in ("A", "B") else [[]]
    for track in gallery:
        for i, (p, ref) in enumerate(references(dataset, track, offsets, params)):
            if method == "A":
                banks[i].append(ref)
            elif method == "B":
                banks[i].append(F.pad(ref, (0, 0, p, 0)))
            elif method == "L9":
                banks[0].append(ref)
            else:
                if i == 0:
                    total = torch.zeros_like(ref)
                if method == "D":
                    ref = ref * center_weights(len(ref), ref.device)
                total[p:] += ref
        if method in ("C", "D"):
            banks[0].append(F.normalize(total, dim=1))
    bounds = np.cumsum([0] + [len(x) for x in banks[0]])
    if method == "A":
        bounds = np.cumsum([0] + [len(x) for bank in banks for x in bank])
    bank = torch.cat([x for bank in banks for x in bank])
    invalid = None
    if method == "B":
        mask = np.zeros((len(offsets), bounds[-1]), dtype=bool)
        for i, p in enumerate(offsets):
            for start in bounds[:-1]:
                mask[i, start:start+p] = True
        invalid = torch.from_numpy(mask).cuda()
    return bank, bounds, invalid


def search(q, method, bank, bounds, invalid):
    sim = q @ bank.T
    if method == "B":
        sim = sim.view(WIDTH, 5, -1).masked_fill_(invalid, -torch.inf).amax(dim=1)
    values = align(sim, np.array([0, WIDTH]), bounds)[0, :, 0]
    if method == "A":
        values = values.reshape(5, -1).amax(dim=0)
    return values.argsort(descending=True, stable=True).cpu().numpy()


@torch.inference_mode()
def measure(dataset, method):
    sources, gallery = next(sides(dataset))
    params = parameters(5, False)
    queries, starts = query_bank(dataset, params)
    queries = dict(zip(starts, queries.split(WIDTH)))
    bank = build(dataset, gallery, method, params)
    for _ in range(10):
        search(queries[sources[0], "5_0"], method, *bank)
    timings = []
    ranks = []
    for track in sources:
        for region in range(3):
            q = queries[track, f"5_{region}"]
            t = time.perf_counter()
            order = search(q, method, *bank)
            timings.append(1000 * (time.perf_counter() - t))
            target = gallery.index(track[:-1] + gallery[0][-1])
            ranks.append(order.tolist().index(target) + 1)
    k = 1 if method == "L9" else 5
    frame = pd.read_csv(OUTPUT / f"{dataset}_{k}.csv")
    expected = frame[(frame.method == method) & (frame.task == "cross") & frame.track.isin(sources)]
    np.testing.assert_array_equal(ranks, expected["rank"])
    return dict(dataset=dataset, k=k, method=method, queries=len(ranks), candidates=len(gallery),
                median_ms=np.median(timings), p95_ms=np.percentile(timings, 95))


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name())
    results = []
    for name in SETS:
        for label in ("L9", "A", "B", "C", "D"):
            row = measure(name, label)
            print(row)
            results.append(row)
    pd.DataFrame(results).to_csv(OUTPUT / "latency.csv", index=False)
