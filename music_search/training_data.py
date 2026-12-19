"""Build work-disjoint SHS splits and batches of five-second retrieval tasks."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from music_search.download import DATA
from music_search.encoder import standardize
from music_search.metric import DIM

SEED = 42
BATCH = 24


@dataclass
class Recording:
    key: str
    artist: str
    frames: torch.Tensor
    active: np.ndarray


def training_manifest():
    frame = pd.read_csv(DATA / "tracks.csv")
    assert frame.key.nunique() == len(frame) == 2404
    assert frame.groupby("work").overlap.nunique().max() == 1
    frame["eligible"] = (frame.active > 0) & ~frame.video.duplicated() & ~frame.sha256.duplicated()
    counts = frame.groupby("work").eligible.transform("sum")
    frame["eligible"] &= counts >= 2
    allowed = frame[frame.eligible & ~frame.overlap]
    works = np.sort(allowed.work.unique())
    valid = np.random.default_rng(SEED).permutation(works)[:10]
    frame["split"] = np.select(
        [~frame.eligible, frame.overlap, frame.work.isin(valid)],
        ["unused", "overlap", "validation"], default="train")
    assert frame.groupby("video").work.nunique().max() == 1
    assert frame.groupby("sha256").work.nunique().max() == 1
    return frame


def load_groups(manifest):
    groups = {}
    for work, rows in manifest[manifest.eligible].groupby("work"):
        group = []
        for row in rows.itertuples():
            with np.load(DATA / "l9" / f"{row.key}.npz") as data:
                x = torch.from_numpy(data["frames"])
                active = np.flatnonzero(data["active"])
                assert len(active) and x.shape == (row.blocks, 25, DIM)
                group.append(Recording(row.key, row.artist, x, active))
        groups[work] = group
    return groups


def moments(groups):
    """Fit the frozen normalizer using only the supplied SHS works."""
    total = torch.zeros(DIM, dtype=torch.float64, device="cuda")
    square = torch.zeros_like(total)
    count = 0
    for recordings in groups.values():
        for item in recordings:
            x = item.frames.flatten(0, 1).cuda().float()
            total += x.sum(0, dtype=torch.float64)
            square += x.square().sum(0, dtype=torch.float64)
            count += len(x)
    mean = total / count
    std = (square / count - mean.square()).clamp_min(1e-12).sqrt()
    assert torch.isfinite(std).all() and std.min() > 1e-6
    return mean.float(), std.float()


def partner(recordings, source, rng):
    others = [item for item in recordings if item.key != source.key]
    preferred = [item for item in others if item.artist != source.artist]
    choices = preferred or others
    return choices[rng.integers(len(choices))]


def make_batch(clips, tracks, stats):
    lengths = [len(item.frames) * 25 for item in tracks]
    refs = torch.cat([item.frames.flatten(0, 1) for item in tracks])
    queries = torch.stack(clips)
    return (standardize(queries.cuda().float(), stats),
            standardize(refs.cuda().float(), stats), np.cumsum([0] + lengths))


def epoch(groups, stats, rng):
    """Visit every source, topping up small groups to keep each batch work-distinct."""
    works = np.array(sorted(groups))
    assert BATCH <= len(works)
    queues = {w: rng.permutation(len(groups[w])).tolist() for w in works}
    while any(queues.values()):
        # Draw from the largest remaining groups first, with random tie breaking.
        counts = np.array([len(queues[w]) for w in works])
        chosen = works[np.argsort(counts + rng.random(len(works)))[-BATCH:]]
        clips, tracks = [], []
        for w in chosen:
            recordings = groups[w]
            i = queues[w].pop() if queues[w] else rng.integers(len(recordings))
            source = recordings[i]
            clips.append(source.frames[rng.choice(source.active)])
            tracks.append(partner(recordings, source, rng))
        yield make_batch(clips, tracks, stats)


def validation(groups, holdout, stats):
    """Use held-out anchors and positives with additional training-work distractors."""
    rng = np.random.default_rng(SEED + 1)
    for _ in range(6):
        clips, tracks = [], []
        for recordings in holdout.values():
            source = recordings[rng.integers(len(recordings))]
            indices = rng.choice(source.active, 5, replace=len(source.active) < 5)
            clips.extend(source.frames[i] for i in indices)
            tracks.append(partner(recordings, source, rng))
        tracks.extend(r[rng.integers(len(r))] for r in groups.values())
        yield make_batch(clips, tracks, stats)
