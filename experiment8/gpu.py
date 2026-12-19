"""Apply the constrained recurrence without a fixed maximum clip length."""
from pathlib import Path

import cupy as cp
import numpy as np
import torch

KERNEL = cp.RawKernel(Path(__file__).with_name("dtw.cu").read_text(), "score")


def align(sim, a, b):
    assert sim.is_contiguous() and sim.dtype == torch.float32
    width = max(np.diff(a).max(), np.diff(b).max())
    shape = (len(a)-1, len(b)-1)
    offsets = [torch.as_tensor(x, device="cuda", dtype=torch.int32) for x in (a, b)]
    costs = torch.empty((*shape, 3, width), device="cuda", dtype=torch.float64)
    lengths = torch.empty_like(costs, dtype=torch.int32)
    result = torch.empty(shape, device="cuda", dtype=torch.float64)
    args = [np.uint64(t.data_ptr()) for t in (sim, *offsets)]
    args.extend([np.int32(sim.shape[1]), np.int32(width)])
    args.extend(np.uint64(t.data_ptr()) for t in (costs, lengths, result))
    KERNEL(shape, (256,), tuple(args), stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream))
    return result.cpu().numpy()
