"""Exact fixed-window and constrained subsequence matching on cosine matrices."""

from numba import njit, prange
import numpy as np


@njit(cache=True)
def sliding(sim):
    m, n = sim.shape
    sums = np.zeros(n - m + 1, dtype=np.float64)
    for i in range(m):
        for j in range(len(sums)):
            sums[j] += sim[i, i + j]
    start = np.argmax(sums)
    return sums[start] / m, start, start + m


@njit(cache=True)
def dtw(sim):
    """Use slope-constrained steps. Return a half-open reference interval.

    Every step traverses a diagonal and optionally one more cell. Each endpoint
    retains its minimum cumulative cost path. Rank endpoints by cost per cell.
    """
    m, n = sim.shape
    costs = np.full((3, n + 2), np.inf)
    starts = np.zeros((3, n + 2), dtype=np.int32)
    lengths = np.zeros((3, n + 2), dtype=np.int32)
    for j in range(n):
        costs[0, j + 2] = max(0., 1. - sim[0, j])
        starts[0, j + 2] = j
        lengths[0, j + 2] = 1
    for i in range(1, m):
        cur, prev, older = i % 3, (i - 1) % 3, (i - 2) % 3
        for j in range(1, n):
            k = j + 2
            row, col = prev, k - 1
            best = costs[row, col]
            wide = costs[prev, k-2] + max(0., 1. - sim[i, j-1])
            tall = costs[older, k-1] + max(0., 1. - sim[i-1, j])
            if wide < best:
                best, col = wide, k-2
            if tall < best:
                best, row, col = tall, older, k-1
            costs[cur, k] = best + max(0., 1. - sim[i, j])
            starts[cur, k] = starts[row, col]
            lengths[cur, k] = lengths[row, col] + (1 if row == prev and col == k-1 else 2)
        costs[cur, 2] = np.inf
    last = (m - 1) % 3
    score, start, end = -np.inf, 0, 0
    for k in range(2, n + 2):
        if np.isfinite(costs[last, k]):
            value = 1. - costs[last, k] / lengths[last, k]
            if value > score:
                score, start, end = value, starts[last, k], k - 1
    return score, start, end


@njit(parallel=True, cache=True)
def search(sim, offsets, warp):
    result = np.empty((len(offsets) - 1, 3))
    for i in prange(len(result)):
        section = sim[:, offsets[i]:offsets[i+1]]
        if warp:
            score, start, end = dtw(section)
        else:
            score, start, end = sliding(section)
        result[i, 0] = score
        result[i, 1] = start
        result[i, 2] = end
    return result
