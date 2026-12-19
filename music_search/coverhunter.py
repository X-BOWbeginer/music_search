"""Build and search the frozen CoverHunter index on Covers80."""
import argparse
import io
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
import soxr
import torch

from music_search.covers import SOURCE_RATE
from music_search.hunter_features import FEATURES, ROOT, WEIGHTS, prepare, setup, transform
from music_search.search import read_clip

INDEX = ROOT / "index"
FPS = 25
SHORT = 5 * FPS
LONG = 135 * FPS
MODES = {
    "padded": ("pad", "official"),
    "repeat": ("repeat", "official"),
    "direct": ("direct", "official"),
    "local": ("direct", "local"),
    "local-repeat": ("repeat", "local_repeat"),
}


def load_model():
    import yaml
    from src.model import Model

    with tarfile.open(WEIGHTS) as archive:
        config = yaml.safe_load(archive.extractfile("pretrain_model/config/hparams.yaml"))
        data = archive.extractfile("pretrain_model/pt_model/g_00000040").read()
    assert config["mean_size"] == 3 and config["chunk_frame"][0] * 3 == LONG
    assert config["input_dim"] == 96 and config["chunk_s"] * FPS == LONG
    model = Model(config)
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    model.load_state_dict(state["generator"])
    return model.eval().requires_grad_(False).cuda()


def official_blocks(cqt, seconds):
    # The upstream duration test is strict for all blocks after the first.
    count = max(1, int(np.ceil(seconds / 135)) - 1)
    size = count * LONG
    blocks = np.pad(cqt[:size], ((0, max(0, size - len(cqt))), (0, 0)), constant_values=-100)
    return blocks.reshape(count, LONG, 96)


def local_blocks(cqt):
    """Use the reference CQT with a one-second hop and include the final valid window."""
    last = len(cqt) - SHORT
    starts = np.unique(np.r_[np.arange(0, last, FPS), last])
    blocks = cqt[starts[:, None] + np.arange(SHORT)]
    blocks -= blocks.max(axis=(1, 2), keepdims=True)
    return blocks, starts / FPS


def model_input(blocks, mode):
    if mode == "pad":
        blocks = np.pad(blocks, ((0, 0), (0, LONG - SHORT), (0, 0)), constant_values=-100)
    elif mode == "repeat":
        blocks = np.tile(blocks, (1, LONG // SHORT, 1))
    elif mode != "direct":
        raise ValueError(mode)
    length = blocks.shape[1] // 3
    return blocks[:, :3 * length].reshape(len(blocks), length, 3, 96).mean(2).astype(np.float32)


@torch.inference_mode()
def encode(model, blocks, mode):
    batch = 192 if mode == "direct" and blocks.shape[1] == SHORT else 24
    vectors = []
    for start in range(0, len(blocks), batch):
        features = model_input(blocks[start:start + batch], mode)
        embeddings = model.compute_embed(torch.from_numpy(features).cuda())
        vectors.append(torch.nn.functional.normalize(embeddings).cpu().numpy())
    output = np.concatenate(vectors)
    assert output.shape == (len(blocks), 128) and np.isfinite(output).all()
    return output


def build():
    prepare()
    model = load_model()
    started = time.monotonic()
    INDEX.mkdir(exist_ok=True)
    tracks = pd.read_csv("assets/covers80.csv")
    for i, row in enumerate(tracks.itertuples(index=False), 1):
        source = FEATURES / f"{row.track}.npz"
        dest = INDEX / source.name
        if dest.exists() and dest.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            continue
        with np.load(source) as data:
            full, queries, offsets = data["full"], data["queries"], data["offsets"]
        local, starts = local_blocks(full)
        result = {mode: encode(model, queries, mode) for mode in ("pad", "repeat", "direct")}
        result["official"] = encode(model, official_blocks(full, row.seconds), "direct")
        result["local"] = encode(model, local, "direct")
        result["local_repeat"] = encode(model, local, "repeat")
        temp = dest.with_suffix(".tmp.npz")
        np.savez(temp, offsets=offsets, starts=starts, **result)
        temp.replace(dest)
        if i == 1 or i % 10 == 0:
            print("Indexed tracks", i, "seconds", round(time.monotonic() - started, 1))


def search(path, start, mode):
    audio, rate = read_clip(path, start)
    if rate != SOURCE_RATE:
        audio = soxr.resample(audio, rate, SOURCE_RATE)
    query_mode, reference = MODES[mode]
    cqt = transform(setup(), audio)
    query = encode(load_model(), cqt[None], query_mode)[0]
    matches = []
    for row in pd.read_csv("assets/covers80.csv").itertuples(index=False):
        with np.load(INDEX / f"{row.track}.npz") as data:
            scores = data[reference] @ query
            pos = int(scores.argmax())
            begin = pos * 135 if reference == "official" else data["starts"][pos]
            duration = 135 if reference == "official" else 5
            matches.append(dict(track=row.track, name=row.name, score=float(scores[pos]),
                                start=begin, end=min(row.seconds, begin + duration)))
    return sorted(matches, key=lambda item: -item["score"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("audio", nargs="?", type=Path)
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--mode", choices=MODES, default="padded")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.build:
        build()
    if args.audio:
        results = search(args.audio, args.start, args.mode)
        print(pd.DataFrame(results[:args.top]).to_string(index=False))
    elif not args.build:
        parser.error("Supply an audio file or use --build")
