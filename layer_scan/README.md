# Experiment 6 · Layer scan and fusion

[Chinese report](report.md) · [Single layers](../results/benchmark.html#experiment6) · [Fusion](../results/benchmark.html#fusion) · [Test metrics](results/metrics.csv) · [Development metrics](results/dev_metrics.csv)

## Reproduction

Start from the [shared environment](../README.md) and completed [experiment 5](../frame_processing/README.md). The scan uses its original MERT-v1-330M float32 frame cache, development moments and matched reference results. Preparation transposes the cache into per-layer files under `data/layer_scan` for fast sequential reads. Allow about 28 GB of temporary disk space. The transposed files can be discarded after the scan. Run preparation again before recomputing alignments.

Run in PowerShell from the project root. CuPy is a temporary uv dependency for NVRTC kernel compilation. The Windows PyTorch wheel provides the runtime DLLs. If a CUDA 12.8 toolkit is already configured, keep that CUDA_PATH instead. Each invocation uses the existing uv environment as a base.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:CUDA_PATH = "$PWD/.venv/Lib/site-packages/torch"
$env:PATH = "$env:CUDA_PATH/lib;$env:PATH"
uv run --no-sync python -m layer_scan.prepare
uv run --no-sync --with cupy-cuda12x==13.6.0 python -m layer_scan.benchmark dev
uv run --no-sync --with cupy-cuda12x==13.6.0 python -m layer_scan.fusion dev
uv run --no-sync --with cupy-cuda12x==13.6.0 python -m layer_scan.benchmark test
uv run --no-sync --with cupy-cuda12x==13.6.0 python -m layer_scan.fusion test
uv run --no-sync python -m layer_scan.evaluate
uv run --no-sync python -m layer_scan.plots
uv run --no-sync --with cupy-cuda12x==13.6.0 python -m unittest -q
uv run --no-sync python benchmark_summary.py
```

Single-layer candidate scores and intervals are saved as NumPy arrays. Each CSV contains one row per query, including the correct rank, winner, score and intervals. An interrupted run can resume on the same data. Use a fresh result directory after changing the model, candidate order, split, preprocessing or scoring rule.

## Protocol

- Each of the 24 transformer blocks contributes 1,024 dimensions at 5 Hz. Both modes use per-frame L2. The z mode first subtracts development means and divides by development population standard deviations. Query and gallery use identical fixed parameters.
- The GPU implementation uses the same steps, path costs, tie-breaking and half-open intervals as the [original DTW](../frame_search/matching.py). Each tile overlaps the preceding tile by twice the number of query steps, so all allowed paths to its new endpoints fit. CUDA handles separate query and track pairs. The maximum supported query length is 256 frames. This scan uses 25, 50 and 100 frames. Similarities use float32 with TF32 disabled and DTW accumulates in float64.
- [Pair screening](results/dev_pairs.csv) covers each unordered pair in both modes using independent paths on development recordings. Retain each mode's MRR winner, the three strongest standardized individual layers by development MRR, plus layers 6+12 and 6+12+18+24. Assess both modes and both fusion rules on those [groups](results/groups.json). Include an all-layer late fusion control in each mode. [Selection](results/selection.csv) ranks the retained configurations by development MRR.
- Early fusion concatenates individually L2-normalized frames and divides their dot product by the layer count. A single DTW path follows this mean cosine matrix. Late fusion averages independently aligned song scores. For localization only, use the interval from the component with the highest score for that song, breaking ties by layer order.
- [Metrics](results/metrics.csv) report pooled queries (seconds=0), the 10/20 s pool (−1) and individual durations. [Cross ranks](results/cross_ranks.csv) preserve query pairing. [Intervals](results/intervals.csv) are exploratory paired percentile intervals over 10,000 resamples of the 60 works with seed 42, without multiplicity correction. Avg denotes a descriptive mean across single-layer metrics, not a retrieval method. All-z refers to the global concatenation from experiment 5.
