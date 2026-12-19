"""Run the same constrained DTW on PyTorch tensors using a CuPy raw kernel."""

from pathlib import Path

import cupy as cp
import numpy as np
import torch

KERNEL = cp.RawKernel(Path(__file__).with_name("alignment.cu").read_text(), "align")


def align(sim, queries, songs):
    """Return the best score, start and exclusive end for each segment pair."""
    assert sim.dtype == torch.float32 and sim.is_contiguous() and sim.is_cuda
    assert sim.shape == (queries[-1], songs[-1]) and sim.numel() < 2**31
    assert np.diff(queries).max() <= 256 and np.diff(queries).min() > 0
    assert np.diff(songs).min() >= np.diff(queries).max()
    q = torch.as_tensor(queries, dtype=torch.int32, device="cuda")
    s = torch.as_tensor(songs, dtype=torch.int32, device="cuda")
    shape = (len(queries) - 1, len(songs) - 1)
    out = torch.empty((*shape, 3), dtype=torch.float64, device="cuda")
    args = [np.uint64(a.data_ptr()) for a in (sim, q, s)]
    args.extend([np.int32(sim.shape[1]), np.uint64(out.data_ptr())])
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    KERNEL(shape, (512,), tuple(args), stream=stream)
    return out
