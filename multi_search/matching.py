"""Ordered, sparse-vote and elastic matching on a shared segment grid."""

import faiss
from numba import njit
import numpy as np

from frame_search.matching import dtw, sliding


@njit(cache=True)
def ordered(sim, offsets, warp):
    """Apply the frame matchers to sequences of segment embeddings."""
    result = np.empty((len(offsets)-1, 3))
    for song in range(len(result)):
        section = sim[:, offsets[song]:offsets[song+1]]
        if warp:
            score, first, last = dtw(section)
        else:
            score, first, last = sliding(section)
        result[song, 0] = score
        result[song, 1] = first
        result[song, 2] = last
    return result


@njit(cache=True)
def vote(similarities, indices, owners, offsets):
    """Accumulate sparse inner products by song and exact start offset.

    Only offsets supporting the full query are valid. A missing song gets
    negative infinity and no timestamp, never an arbitrary rank.
    """
    m, k = indices.shape
    scores = np.zeros(len(owners))
    counts = np.zeros(len(owners), dtype=np.int32)
    result = np.full((len(offsets)-1, 3), -np.inf)
    for i in range(m):
        for j in range(k):
            index = indices[i, j]
            if index < 0:
                continue
            song = owners[index]
            start = index - i
            if start < offsets[song] or start + m > offsets[song+1]:
                continue
            scores[start] += similarities[i, j]
            counts[start] += 1
    for song in range(len(result)):
        for start in range(offsets[song], offsets[song+1] - m + 1):
            if counts[start] and scores[start] / m > result[song, 0]:
                result[song, 0] = scores[start] / m
                result[song, 1] = start - offsets[song]
                result[song, 2] = result[song, 1] + m
    return result


class Gallery:
    """One direction of the benchmark, with no transitions between songs."""

    def __init__(self, records):
        self.ids = list(records)
        counts = [len(x) for x in records.values()]
        self.offsets = np.cumsum([0] + counts)
        self.owners = np.repeat(np.arange(len(counts)), counts)
        self.bank = np.ascontiguousarray(np.concatenate(list(records.values())), dtype=np.float32)
        self.index = faiss.IndexFlatIP(self.bank.shape[1])
        self.index.add(self.bank)

    def search(self, query, method, top_k=0):
        if method == "L":
            values, positions = self.index.search(query, top_k)
            return vote(values, positions, self.owners, self.offsets)
        if method not in ("K", "M"):
            raise ValueError(method)
        return ordered(query @ self.bank.T, self.offsets, method == "M")
