"""Audit exact video matches and links through other versions of a work."""
import json

import pandas as pd

from experiment8.benchmark import RESULTS
from experiment8.features import ROOT, rows


def audit():
    tracks = pd.DataFrame(rows("SHS"))
    for split in ("TRAIN", "TEST"):
        ids = {line.replace("\t", "__") for line in (ROOT / split).read_text().splitlines()}
        works = {s.split("__")[0] for s in ids}
        tracks[split] = tracks.key.isin(ids)
        assert (tracks.work.isin(works) == (split == "TEST")).all()
        assert (tracks[split] == (split == "TEST")).all()
    videos = {work: set() for work in tracks.work}
    for line in open("data/shs_sample/list", encoding="utf-8"):
        row = line.rstrip().split("\t")
        if row[0] in videos:
            videos[row[0]].add(row[4].split("v=")[-1])
    for split in ("train", "full"):
        data = json.loads((ROOT / f"discogs_{split}.json").read_bytes())
        ids = {v["youtube_id"] for group in data.values() for v in group}
        tracks[split + "_exact"] = tracks.video.isin(ids)
        tracks[split + "_work"] = tracks.work.map(lambda work: bool(videos[work] & ids))
    assert (~tracks.full_exact | tracks.full_work).all()
    RESULTS.mkdir(exist_ok=True)
    tracks.to_csv(RESULTS / "overlap.csv", index=False)
    print(tracks.groupby("role")[["train_exact", "train_work", "full_exact", "full_work"]].sum())
    return tracks


if __name__ == "__main__":
    audit()
