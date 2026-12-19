"""Apply a shared metric and learn from the selected DTW paths."""
import numpy as np
from numba import njit
import torch
from torch.nn import functional as F

from music_search.gpu import align

DIM = 1024
FRAMES = 25
MAX_PATH = 2 * FRAMES - 1


def reweight(frames, weights):
    """Apply once to both query frames and fused reference frames."""
    x = frames * weights if weights.ndim == 1 else frames @ weights
    return F.normalize(x, dim=-1)


@torch.no_grad()
def search(queries, references, offsets, weights):
    """Find the best endpoint for every query and song with the original DTW."""
    q = reweight(queries.flatten(0, 1), weights)
    r = reweight(references, weights)
    similarity = q @ r.T
    starts = np.arange(len(queries) + 1) * FRAMES
    return align(similarity, starts, offsets), similarity


@njit(cache=True)
def trace_paths(windows, widths):
    """Recover the cheapest path ending at the last column of each window."""
    paths = np.zeros((len(windows), MAX_PATH, 2), np.int64)
    counts = np.zeros(len(windows), np.int64)
    costs = np.empty((FRAMES, MAX_PATH), np.float64)
    steps = np.empty((FRAMES, MAX_PATH), np.int8)
    for k in range(len(windows)):
        left = MAX_PATH - widths[k]
        costs[:] = np.inf
        for j in range(left, MAX_PATH):
            costs[0, j] = max(0., 1. - windows[k, 0, j])
        for i in range(1, FRAMES):
            for j in range(left + 1, MAX_PATH):
                best, step = costs[i - 1, j - 1], 0
                if j >= left + 2:
                    wide = costs[i - 1, j - 2] + max(0., 1. - windows[k, i, j - 1])
                    if wide < best:
                        best, step = wide, 1
                if i >= 2:
                    tall = costs[i - 2, j - 1] + max(0., 1. - windows[k, i - 1, j])
                    if tall < best:
                        best, step = tall, 2
                costs[i, j] = best + max(0., 1. - windows[k, i, j])
                steps[i, j] = step
        i, j, n = FRAMES - 1, MAX_PATH - 1, 0
        assert np.isfinite(costs[i, j])
        while True:
            paths[k, n, 0], paths[k, n, 1] = i, j
            n += 1
            if i == 0:
                break
            step = steps[i, j]
            if step:
                i -= int(step == 2)
                j -= int(step == 1)
                paths[k, n, 0], paths[k, n, 1] = i, j
                n += 1
            i, j = i - 1, j - 1
        counts[k] = n
    return paths, counts


@torch.no_grad()
def mine(queries, references, offsets, weights, negatives):
    """Each row has its positive on the diagonal and all other works as negatives."""
    batch = len(queries)
    assert batch == len(offsets) - 1 and batch > 1
    result, sim = search(queries, references, offsets, weights)
    scores = result[:, :, 0].clone()
    scores.fill_diagonal_(-torch.inf)
    row = torch.arange(batch, device=queries.device)
    hardest = scores.topk(min(negatives, batch - 1), dim=1).indices
    songs = torch.cat((row[:, None], hardest), dim=1)
    selected = result[row[:, None], songs].flatten(0, 1)
    ends = selected[:, 2].long()
    absolute = torch.as_tensor(offsets, device=row.device)[songs.flatten()] + ends

    # No legal path can span more than 49 reference frames for a 25-frame query.
    cols = absolute[:, None] - MAX_PATH + torch.arange(MAX_PATH, device=row.device)
    qi = row.repeat_interleave(songs.shape[1])
    windows = sim.view(batch, FRAMES, -1).transpose(1, 2)[qi[:, None], cols.clamp_min(0)]
    paths, counts = trace_paths(windows.transpose(1, 2).contiguous().cpu().numpy(),
                                ends.clamp_max(MAX_PATH).cpu().numpy())
    paths = torch.as_tensor(paths, device=row.device)
    counts = torch.as_tensor(counts, device=row.device)
    valid = torch.arange(MAX_PATH, device=row.device) < counts[:, None]
    query_index = qi[:, None] * FRAMES + paths[:, :, 0]
    ref_index = cols.gather(1, paths[:, :, 1]).clamp_min(0)
    return query_index, ref_index, valid, selected[:, 0]


def training_scores(queries, references, offsets, weights, negatives=1):
    """Differentiate the best positive path and the strongest competing paths."""
    qi, ri, valid, selected = mine(queries, references, offsets, weights, negatives)
    q = reweight(queries.flatten(0, 1)[qi], weights)
    r = reweight(references[ri], weights)
    cells = (q * r).sum(-1).clamp_max(1.)
    scores = (cells * valid).sum(1) / valid.sum(1)
    error = (scores.detach() - selected).abs().max()
    return scores.view(len(queries), -1), error
