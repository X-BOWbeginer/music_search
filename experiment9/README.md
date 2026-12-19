# Experiment 9 · Whole-recording MERT inference

Run from the project root using the existing Python 3.11 uv environment, PyTorch CUDA build and MERT-v1-330M checkpoint. Inputs are the existing Covers80 and SHS manifests and audio. Prior results from experiments 5 through 8 provide reference statistics, frame counts and rankings.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:CUDA_PATH="$PWD/.venv/Lib/site-packages/torch"
$env:PATH="$env:CUDA_PATH/lib;$env:PATH"
$env:PYTORCH_CUDA_ALLOC_CONF='backend:cudaMallocAsync'
uv run --no-sync python -u -m experiment9.encode
uv run --no-sync python -u -m experiment9.check
uv run --no-sync --with cupy-cuda12x==13.6.0 python -u -m experiment9.benchmark
uv run --no-sync python -m experiment9.evaluate
uv run --no-sync python -m experiment9.dashboard
uv run --no-sync python -m experiment9.tables
uv run --no-sync python -m experiment9.diagnostic
```

The encoder resumes by recording in data/experiment9. The benchmark resumes by dataset and method in experiment9/results. Use a fresh cache and output directory after changing models, inputs or scoring.

## Design

- Feed the full waveform of every recording to MERT once. Each excerpt is independently encoded from its audio without context outside its boundaries. No temporal chunking, window voting or repeated audio is used. The last 80 zero samples at 24 kHz allow the convolution to emit the final frame.
- Use the same 330M checkpoint in evaluation mode. Stop after block 11, the last selected block. For long recordings the first convolution processes groups of 32 output channels. Every group uses the full time axis. Normalization operates separately on each channel. Attention has no window mask.
- Average 15 successive model frames into one 5 Hz retrieval frame. Drop any incomplete final group. Apply coordinate-wise z-scoring and frame L2 normalization. Estimate the mean and population standard deviation from all frames of the 40 newly encoded Covers80 development recordings. Freeze these statistics for both collections. L9-fixed reuses experiment 5 statistics to isolate the encoding change.
- Use the archived paired galleries, query offsets and constrained subsequence DTW from experiment 8. Early9+11 averages per-layer cosines before alignment. For full-track comparisons the shorter sequence is aligned inside the longer one.
- The CSV duration code 0 denotes entire recordings. The 5-20 summary pools the three short durations. The original protocol uses three query locations for 5, 10 and 20 seconds and one for 30 and 60. The middle analysis keeps only the middle region across short queries. The 30 and 60 second crops can shift at recording boundaries.
- The paired deltas subtract results of archived five-second encoding. For L9 and Early9+11 the archive is experiment 8. For L7, L8 and L11 only 5, 10 and 20 second queries were evaluated in experiments 6 and 7. Missing baselines are blank. Small numerical differences across mixed-precision runs are possible.
- Intervals resample musical works 5,000 times with both directions and all query locations retained. Layer choices use prior benchmark results. Treat comparisons as exploratory, with no correction for multiple testing.
- The optional diagnostic compares middle-region queries with the same audio inside the source recording, using the nearest 5 Hz frame offset. These scores are independent of retrieval and do not use the other version.
