"""Trace the winning and target offsets for one cross-version query."""

import argparse

import faiss
import numpy as np
import pandas as pd

from dataset import LENGTHS, RATE, tracks
from multi_search import OVERLAPS, RESULTS, hop
from multi_search.benchmark import grid, load
from multi_search.matching import Gallery, vote


def trace(gallery, query, target, step):
    distances, ids = gallery.index.search(query, 100)
    results = vote(distances, ids, gallery.owners, gallery.offsets)
    winner = int(results[:, 0].argmax())
    for song in sorted({winner, target}):
        score, start, _ = results[song]
        if not np.isfinite(score):
            continue
        offset = int(start)
        base = gallery.offsets[song] + offset
        for i, q in enumerate(query):
            pos = base + i
            hit = np.flatnonzero(ids[i] == pos)
            yield dict(song=gallery.ids[song], winner=song == winner, target=song == target,
                       query_time=i*step, song_time=(i+offset)*step, offset=offset*step,
                       cosine=q @ gallery.bank[pos], neighbor_rank=hit[0]+1 if hit.size else None,
                       vote=distances[i, hit[0]] if hit.size else 0., song_score=score)


def run(track, region, seconds):
    faiss.omp_set_num_threads(1)
    rows = tracks("test")
    data = load(rows)
    examples = []
    for overlap in OVERLAPS:
        records, queries = grid(rows, data, overlap)
        gallery = Gallery({s: x for s, x in records.items() if s[-1] != track[-1]})
        target = next(i for i, t in enumerate(gallery.ids) if t[:2] == track[:2])
        q = next(x for x in queries if x[:3] == (track, region, seconds))
        for row in trace(gallery, q[-1], target, hop(overlap)/RATE):
            examples.append(dict(track=track, region=region, seconds=seconds, query_start=q[3],
                                 overlap=overlap, **row))
    frame = pd.DataFrame(examples)
    stats = frame.groupby(["overlap", "song"]).agg(
        votes=("neighbor_rank", "count"), score=("song_score", "first"),
        mean_vote=("vote", "mean"), offset=("offset", "first"))
    np.testing.assert_allclose(stats.score, stats.mean_vote, atol=1e-6)
    print(stats)
    frame.to_csv(RESULTS / f"votes_{track}_{region}_{seconds}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", default="05_2")
    parser.add_argument("--region", type=int, choices=range(3), default=0)
    parser.add_argument("--seconds", type=int, choices=LENGTHS, default=20)
    run(**vars(parser.parse_args()))
