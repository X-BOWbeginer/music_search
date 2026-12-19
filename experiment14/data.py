"""Read the local SHS recordings, L9 training crops and frozen retrieval cache."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from experiment14.model import DIM, FRAMES

CACHE = Path("data/experiment12/SHS")
MANIFEST = Path("shs_transfer/results/tracks.csv")
WORKS = 50
GALLERY = 60


@dataclass
class Side:
    sources: list
    anchors: list
    queries: torch.Tensor
    references: list
    baseline: np.ndarray

    def bank(self, ids):
        tracks = [self.references[i] for i in ids]
        return torch.cat(tracks), np.cumsum([0] + [len(r) for r in tracks])


def training_crops(row, mean, std):
    """The original full-track cache is a concatenation of 5 s MERT passes."""
    audio, rate = sf.read(f"data/shs_sample/audio/{row['key']}.flac", dtype="float32")
    n = len(audio) // (5 * rate)
    blocks = audio[:n * 5 * rate].reshape(n, 10, -1)
    rms = np.sqrt(np.mean(blocks ** 2, axis=-1))
    keep = (rms > 0.003).sum(1) >= 8
    assert keep.any()
    with np.load(f"data/experiment8/MERT/SHS/{row['track']}.npz") as data:
        raw = data["9_full"][:n * FRAMES].reshape(n, FRAMES, DIM)[keep]
    return F.normalize((torch.from_numpy(raw).cuda() - mean) / std, dim=-1)


def load():
    with MANIFEST.open(encoding="utf-8-sig") as file:
        rows = {r["track"]: r for r in csv.DictReader(file)}
    assert len(rows) == len({r["sha256"] for r in rows.values()}) == GALLERY * 2
    assert len({r["work"] for r in rows.values()}) == GALLERY
    with np.load("frame_processing/results/All_fit.npz") as stats:
        mean, std = [torch.from_numpy(stats[k][8 * DIM:9 * DIM]).cuda()
                     for k in ("mean", "std")]
    sides = []
    for side in (1, 2):
        sources = [rows[f"{i:02d}_{3-side}"] for i in range(WORKS)]
        assert all(r["role"] == "query" for r in sources)
        anchors = [training_crops(r, mean, std) for r in sources]
        query = np.load(CACHE / f"queries_{side}.npy", mmap_mode="r")
        references, scores = [], []
        for i in range(GALLERY):
            key = f"{i:02d}_{side}"
            assert rows[key]["work"] == rows[f"{i:02d}_{3-side}"]["work"]
            assert (rows[key]["role"] == "distractor") == (i >= WORKS)
            with np.load(CACHE / f"{key}.npz") as data:
                assert data["sources"].tolist() == [r["track"] for r in sources]
                assert data["origins"].tolist() == [0, 5, 10, 15, 20]
                assert data["layers"].tolist() == list(range(5, 12))
                layer = data["layers"].tolist().index(9)
                references.append(torch.from_numpy(data["index"][layer]).cuda())
                scores.append(data["paths"][1, layer, :, 0])
        queries = torch.from_numpy(query[layer].copy()).cuda().view(WORKS, 3, FRAMES, DIM)
        sides.append(Side(sources, anchors, queries, references, np.stack(scores, axis=1)))
    return sides
