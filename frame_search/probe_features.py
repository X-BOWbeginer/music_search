"""Cache raw 5 Hz MERT coordinates chosen from development correlations."""

import hashlib
import time

import numpy as np
import torch

from dataset import DATA, FPS, MANIFEST, RATE, clips, tracks, waveform
from frame_search.features import Mert, mert_chunks
from mert_probe import CHANNELS, LAYERS, RESULTS as PROBE_RESULTS, SEED

CACHE = DATA / "frame_probe"
WIDTH = 512


def coordinates(seed=SEED):
    """Match the layer of every selected coordinate with a random control."""
    with np.load(PROBE_RESULTS / "selection.npz") as selection:
        chosen = np.argsort(-selection["dev_rho"], kind="stable")[:WIDTH]
        np.testing.assert_array_equal(chosen[:32], selection["indices"])
    rng = np.random.default_rng(seed)
    random_ids = np.empty_like(chosen)
    for layer in range(LAYERS):
        mask = chosen // CHANNELS == layer
        random_ids[mask] = layer*CHANNELS + rng.choice(CHANNELS, mask.sum(), replace=False)
    return np.concatenate([chosen, random_ids])


def signature(ids):
    return hashlib.sha256(MANIFEST.read_bytes() + ids.tobytes()).hexdigest()


@torch.inference_mode()
def extract(batch, model, channels, order):
    inputs = torch.from_numpy(batch.copy()).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        states = model(inputs, output_hidden_states=True).hidden_states
    parts = [states[layer].index_select(2, idx) for layer, idx in channels.items()]
    frames = torch.cat(parts, dim=2).reshape(-1, 15, len(order)).mean(1, dtype=torch.float32)
    return frames.index_select(1, order).cpu().numpy()


def run():
    CACHE.mkdir(exist_ok=True)
    ids = coordinates()
    key = signature(ids)
    by_layer = ids // CHANNELS
    channels = {int(i)+1: torch.as_tensor(ids[by_layer == i] % CHANNELS, device="cuda")
                for i in np.unique(by_layer)}
    order = torch.as_tensor(np.argsort(np.argsort(by_layer, kind="stable")), device="cuda")
    model = Mert().model
    start = time.perf_counter()
    for i, row in enumerate(tracks("dev") + tracks("test"), 1):
        path = CACHE / (row["track"] + ".npz")
        if path.exists():
            with np.load(path) as old:
                if old["signature"] == key:
                    continue
        data = {}
        for name, clip in clips(waveform(row), row):
            chunks = mert_chunks(clip)
            parts = [extract(chunks[j:j+12], model, channels, order)
                     for j in range(0, len(chunks), 12)]
            size = len(clip)*FPS//RATE
            x = np.concatenate(parts)[:size]
            assert x.shape == (size, len(ids)) and np.isfinite(x).all()
            data[name] = x
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp, **data, signature=key)
        tmp.replace(path)
        if i == 1 or i % 10 == 0:
            print(i, "tracks in", round(time.perf_counter()-start, 1), "s")


if __name__ == "__main__":
    run()
