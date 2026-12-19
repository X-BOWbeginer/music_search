"""Sample independent SHS works and verify the audio key of every download."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import re

import av
import numpy as np
import pandas as pd
import soundfile as sf
import soxr

from dataset import RATE, centers
from shs_transfer import CACHE, RESULTS, SEED, SIZE
from shs_transfer.source import LOG, fetch, footer, labels, shard


def normalize(title):
    return re.sub("[^a-z0-9]", "", title.lower())


def index():
    meta = {}
    for line in (CACHE / "list").read_text(encoding="utf-8").splitlines():
        work, version, title, artist, url, _ = line.split("\t")
        meta[work+"__"+version] = (title, artist, url.split("=")[-1])
    relations = labels()
    ids = relations["query-id"].drop_duplicates().str.removeprefix("q-").tolist()
    groups = defaultdict(list)
    offset = 0
    for i in range(52):
        info = footer(i)
        for j in range(info.num_row_groups):
            group = info.row_group(j)
            for k in range(group.num_rows):
                key = ids[offset]
                title, artist, video = meta[key]
                groups[key.split("__")[0]].append(dict(key=key, title=title, artist=artist,
                                                       video=video, shard=i, group=j, row=k))
                offset += 1
    assert offset == len(ids)
    return groups


def plan():
    with open("tracks.csv", encoding="utf-8") as f:
        titles = {normalize(r["name"].split("/")[0]): r["split"] for r in csv.DictReader(f)}
    fresh, extra = [], []
    for work, records in index().items():
        overlap = {titles[normalize(r["title"])] for r in records if normalize(r["title"]) in titles}
        if not overlap:
            fresh.append((work, records))
        elif overlap == {"test"} and normalize(records[0]["title"]) != "america":
            extra.append((work, records))
    assert len(fresh) == 50
    rng = np.random.default_rng(SEED)
    rng.shuffle(extra)
    chosen = fresh + extra[:SIZE-len(fresh)]
    pairs = []
    for n, (work, records) in enumerate(chosen):
        rng.shuffle(records)
        for r in records:
            r.update(work=work, role="query" if n < len(fresh) else "distractor")
        pairs.append(records)
    return pairs


def location(record):
    """Read only small page headers and the plain M4A filename column."""
    i, j, k = record["shard"], record["group"], record["row"]
    g = footer(i).row_group(j)
    audio, paths = g.column(1), g.column(2)
    assert audio.compression == paths.compression == "UNCOMPRESSED"
    path = CACHE / "index" / f"{i}_{j}.path"
    raw = fetch(shard(i), path, paths.total_compressed_size, paths.data_page_offset)
    names = re.findall(rb"([a-zA-Z0-9_-]{11})\.m4a", raw)
    if len(names) != g.num_rows or names[k].decode() != record["video"]:
        raise ValueError((i, j, k, record["key"], record["video"], names))
    pos = audio.data_page_offset
    stop = pos + audio.total_compressed_size
    for page in range(k+1):
        header = fetch(shard(i), CACHE / "index" / f"{i}_{j}_{page}.hdr", 96, pos)
        # A PLAIN page can contain more than one length-prefixed M4A.
        begin = header.index(b"ftyp") - 4
        if begin != 4:
            assert 24 <= begin < 64 and header[begin-10:begin-6] == b"\x02\x00\x00\x00"
            assert header[begin-5] == 2 and header[begin-6] % 2 == 0
        size = int.from_bytes(header[begin-4:begin], "little")
        start = pos + begin
        pos = start + size
        assert 1000 < size and pos <= stop
    return start, size


def download(record):
    dest = CACHE / "audio" / (record["key"]+".flac")
    if dest.exists():
        return sf.read(dest, dtype="float32")[0]
    start, size = location(record)
    if size > 32_000_000:
        return None
    path = CACHE / "raw" / (record["key"]+".m4a")
    fetch(shard(record["shard"]), path, size, start)
    with av.open(str(path)) as f:
        stream = f.streams.audio[0]
        rate = stream.rate
        parts = [frame.to_ndarray().mean(axis=0) for frame in f.decode(stream)]
    audio = soxr.resample(np.concatenate(parts).astype("float32"), rate, RATE)
    dest.parent.mkdir(exist_ok=True)
    temp = dest.with_suffix(".tmp.flac")
    sf.write(temp, audio, RATE, subtype="PCM_24")
    temp.replace(dest)
    return sf.read(dest, dtype="float32")[0]


def pair(item):
    n, candidates = item
    chosen = []
    for r in candidates:
        if chosen and (r["artist"] == chosen[0]["artist"] or r["video"] == chosen[0]["video"]):
            continue
        audio = download(r)
        if audio is None or len(audio) < 60*RATE or len(audio) > 600*RATE:
            continue
        try:
            starts = centers(audio, np.random.default_rng([SEED, n, len(chosen)]))
        except ValueError:
            continue
        digest = hashlib.sha256(audio.tobytes()).hexdigest()
        if chosen and digest == chosen[0]["sha256"]:
            continue
        chosen.append(dict(r, track=f"{n:02d}_{len(chosen)+1}", starts=starts,
                           seconds=len(audio)/RATE, sha256=digest))
        if len(chosen) == 2:
            print(n, r["work"], [v["key"] for v in chosen])
            return chosen
    raise ValueError(candidates[0]["work"])


def run():
    RESULTS.mkdir(exist_ok=True)
    groups = plan()
    with ThreadPoolExecutor(5) as pool:
        rows = [r for p in pool.map(pair, enumerate(groups)) for r in p]
    table = pd.DataFrame(rows)
    assert len(table) == SIZE*2 and table.sha256.is_unique and table.video.is_unique
    rel = labels()
    pairs = set(zip(rel["query-id"], rel["corpus-id"]))
    for a, b in zip(rows[::2], rows[1::2]):
        assert ("q-"+a["key"], b["key"]) in pairs and ("q-"+b["key"], a["key"]) in pairs
    table.to_csv(RESULTS / "tracks.csv", index=False)
    print("Transfer budget charged", sum(int(s.split()[0]) for s in LOG.read_text().splitlines()))


if __name__ == "__main__":
    run()
