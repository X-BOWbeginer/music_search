"""Prepare paired recordings and deterministic independent crop instructions."""

import csv
import hashlib
from pathlib import Path
import tarfile

import numpy as np
import soundfile as sf

from download import FILES

DATA = Path("data")
MANIFEST = Path("tracks.csv")
RATE = 16000
FPS = 5
LENGTHS = (5, 10, 20)
LAYERS = (6, 12, 18, 24)


def tracks(split):
    with MANIFEST.open() as file:
        return [r for r in csv.DictReader(file) if r["split"] == split]


def waveform(row):
    audio, rate = sf.read(DATA / "audio" / (row["track"] + ".mp3"), dtype="float32")
    assert rate == RATE and audio.ndim == 1
    return audio


def clips(audio, row):
    yield "full", audio
    starts = np.array(row["starts"].split(), dtype=int)
    for length in LENGTHS:
        for i, start in enumerate(starts):
            offset = start - length * RATE // 2
            yield f"{length}_{i}", audio[offset:offset + length * RATE]


def centers(audio, rng):
    margin = 10 * RATE
    edges = np.linspace(margin, len(audio) - margin, 4, dtype=int)
    result = []
    for left, right in zip(edges, edges[1:]):
        for _ in range(100):
            center = int(rng.integers(left, right))
            excerpt = audio[center - margin:center + margin]
            rms = np.sqrt(np.mean(excerpt.reshape(40, -1) ** 2, axis=1))
            if all((rms[20-n:20+n] > 0.003).mean() >= 0.8 for n in LENGTHS):
                result.append(str(center))
                break
        else:
            raise ValueError("No sufficiently active passage in this region")
    return " ".join(result)


def prepare():
    (DATA / "audio").mkdir(exist_ok=True)
    archive = DATA / "covers80.tgz"
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != FILES[archive.name]:
            raise ValueError("Covers80 archive checksum mismatch")
    lists = [(DATA / f"list{i}.txt").read_text().splitlines() for i in (1, 2)]
    assert len(set(lists[0] + lists[1])) == 160
    rng = np.random.default_rng(42)
    dev = set(rng.permutation(80)[:20])
    with tarfile.open(archive) as source, MANIFEST.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["track", "split", "name", "seconds", "starts"])
        writer.writeheader()
        for pair, names in enumerate(zip(*lists, strict=True)):
            assert names[0].split("/")[0] == names[1].split("/")[0]
            for side, name in enumerate(names, 1):
                track = f"{pair:02d}_{side}"
                member = source.extractfile(f"coversongs/covers32k/{name}.mp3")
                (DATA / "audio" / f"{track}.mp3").write_bytes(member.read())
                row = dict(track=track, split="dev" if pair in dev else "test", name=name)
                audio = waveform(row)
                writer.writerow(dict(row, seconds=len(audio)/RATE, starts=centers(audio, rng)))
    print("Ready:", len(tracks("dev")), "dev and", len(tracks("test")), "test recordings")


if __name__ == "__main__":
    prepare()
