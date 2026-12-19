"""Check native MERT frames and reproduce sampled alignments independently on CPU."""
import numpy as np
import pandas as pd
import soxr
import torch

from dataset import FPS, RATE
from experiment8.benchmark import sides
from experiment8.features import SETS, excerpts, rows
from experiment12 import CACHE, LAYERS, OUTPUT
from frame_search.matching import dtw


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@torch.inference_mode()
def check_vectors(model, dataset, row, source):
    """Rebuild the first, interior and last frames from the covering windows."""
    folder = CACHE / dataset
    track = row["track"]
    with np.load(folder / f"{track}.npz") as file:
        bank = file["index"]
        assert source["track"] == file["sources"][0]
    query = np.load(folder / f"queries_{track[-1]}.npy", mmap_mode="r")
    audio = next(excerpts(row))[1]
    samples = np.pad(soxr.resample(audio, RATE, 24000), (0, 120080))
    n = len(audio) * FPS // RATE
    assert bank.shape == (len(LAYERS), n, 1024)
    times = (0, 37, n-1)
    chunks, locations = [], []
    for frame in times:
        current = []
        for second in range(max(0, frame//FPS-4), frame//FPS+1):
            start = second * 24000
            current.append((len(chunks), frame - second*FPS))
            chunks.append(samples[start:start+120080])
        locations.append(current)
    clip = next(x for key, x in excerpts(source) if key == "5_0")
    chunks.append(np.pad(soxr.resample(clip, RATE, 24000), (0, 80)))
    states = model(torch.from_numpy(np.stack(chunks)), output_hidden_states=True).hidden_states
    with np.load("frame_processing/results/All_fit.npz") as file:
        means, stds = [file[k].reshape(24, 1024) for k in ("mean", "std")]
    for i, layer in enumerate(LAYERS):
        x = states[layer].numpy().reshape(len(chunks), 25, 15, 1024).mean(2)
        z = unit((x - means[layer-1]) / stds[layer-1])
        expected = unit(np.stack([np.mean([z[j, t] for j, t in loc], axis=0) for loc in locations]))
        ref_cos = (expected * bank[i, list(times)]).sum(1).min()
        query_cos = (z[-1] * query[i, :25]).sum(1).min()
        assert min(ref_cos, query_cos) > .999
        yield dict(dataset=dataset, layer=layer, track=track, min_reference_cosine=ref_cos,
                   min_query_cosine=query_cos)


def check_paths(dataset, gallery, sources):
    side = gallery[0][-1]
    folder = CACHE / dataset
    queries = np.load(folder / f"queries_{side}.npy", mmap_mode="r")
    errors = [[] for _ in LAYERS]
    for j in (0, len(sources)//2, len(sources)-1, len(gallery)-1):
        with np.load(folder / (gallery[j] + ".npz")) as file:
            bank, paths = file["index"], file["paths"][1]
        assert np.allclose(np.linalg.norm(bank, axis=2), 1, atol=2e-6)
        for i, layer in enumerate(LAYERS):
            for q in (0, 3*(j % len(sources))+1, len(sources)*3-1):
                sim = queries[i, 25*q:25*(q+1)] @ bank[i].T
                value, start, end = dtw(sim)
                expected = paths[i, q]
                assert (start, end) == tuple(expected[1:])
                errors[i].append(abs(value-expected[0]))
    for layer, values in zip(LAYERS, errors, strict=True):
        assert max(values) < 2e-6
        yield dict(dataset=dataset, layer=layer, gallery=side, paths=len(values),
                   max_error=max(values), interval_mismatches=0)


def run():
    from data.model.modeling_MERT import MERTModel

    torch.set_num_threads(2)
    model = MERTModel.from_pretrained("data/model").eval()
    vectors, paths = [], []
    for name in SETS:
        catalog = {r["track"]: r for r in rows(name)}
        for sources, gallery in sides(name):
            vectors.extend(check_vectors(model, name, catalog[gallery[0]], catalog[sources[0]]))
            paths.extend(check_paths(name, gallery, sources))
    pd.DataFrame(vectors).to_csv(OUTPUT / "vectors.csv", index=False)
    pd.DataFrame(paths).to_csv(OUTPUT / "paths.csv", index=False)
    print(pd.DataFrame(vectors).groupby("dataset").min(numeric_only=True))
    print("Checked", sum(r["paths"] for r in paths), "paths")


if __name__ == "__main__":
    run()
