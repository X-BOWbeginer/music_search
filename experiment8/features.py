"""Shared independent query audio and frozen MERT features."""
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from dataset import RATE, FPS, clips, tracks, waveform
from frame_search.features import Mert, mert_chunks

ROOT = Path("data/experiment8")
SETS = ("Covers80", "SHS")
LAYERS = (3, 4, 5, 6, 23, 9, 11)


def rows(name):
    if name == "Covers80":
        return tracks("test")
    with open("shs_transfer/results/tracks.csv", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def excerpts(row):
    if "key" in row:
        audio, rate = sf.read(f"data/shs_sample/audio/{row['key']}.flac", dtype="float32")
        assert rate == RATE and audio.ndim == 1
    else:
        audio = waveform(row)
    if row.get("role") == "distractor":
        yield "full", audio
        return
    yield from clips(audio, row)
    center = int(row["starts"].split()[1])
    for seconds in (30, 60):
        size = seconds * RATE
        start = max(0, min(len(audio) - size, center - size // 2))
        assert len(audio) >= size
        yield f"{seconds}_1", audio[start:start + size]


def extract(model, row):
    audio = dict(excerpts(row))
    groups = [mert_chunks(x) for x in audio.values()]
    chunks = np.concatenate(groups)
    batches = [model.encode(chunks[i:i+8], LAYERS) for i in range(0, len(chunks), 8)]
    result = {}
    for layer in LAYERS:
        frames = np.concatenate([b[layer] for b in batches])
        start = 0
        for (key, clip), group in zip(audio.items(), groups):
            part = frames[start:start + len(clip) * FPS // RATE]
            start += len(group) * 25
            if not np.isfinite(part).all():
                raise ValueError(row["track"])
            if layer in (9, 11):
                result[f"{layer}_{key}"] = part
            else:
                result[key] = np.append(result.get(key, np.empty(0, np.float32)), part.mean(0))
    return result


def run(method, encoder):
    for name in SETS:
        folder = ROOT / method / name
        folder.mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(rows(name)):
            path = folder / (row["track"] + ".npz")
            if not path.exists():
                temp = path.with_suffix(".tmp.npz")
                np.savez(temp, **encoder(row))
                temp.replace(path)
            if i % 10 == 9:
                print(method, name, i + 1)


if __name__ == "__main__":
    from data.model.modeling_MERT import MERTModel
    import torch
    model = Mert.__new__(Mert)
    model.torch = torch
    model.model = MERTModel.from_pretrained("data/model").eval()
    for module in model.model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            module.half()
    torch.cuda.set_per_process_memory_fraction(.35)
    model.model.cuda()
    run("MERT", lambda row: extract(model, row))




