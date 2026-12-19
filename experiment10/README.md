# Experiment 10 · Encoder context and index storage

[Results](report.md) · [Offline comparison](results/index.html) · [Metrics](results/metrics.csv)

## Questions

1. If each query is encoded in one pass, does matching the reference window to its duration maximize retrieval quality?
2. Does storing several reference indexes improve on an existing five-second index when the query can also use five-second contexts?
3. How much space would the alternatives require?

## Protocol

Use the original 60-pair Covers80 holdout and the same SHS sample with 50 query works and 10 distractor works. Search 60 opposite-side recordings, with one target per query. Use three positions for 5, 10 and 20 seconds and the middle region for 30 and 60. The middle-only analysis holds the region constant. Query durations are finite, with whole recordings used as a reference condition.

Use MERT-330M layer 9 before the final normalization of the full network. Average 15 consecutive frames per 200 ms step, standardize coordinates, L2-normalize each frame and run the original subsequence DTW over the entire concatenated sequence. The DTW path can cross encoder window boundaries. All fixed comparisons use the five-second development statistics from experiment 5.

- Natural queries come from experiment 9. Encode each excerpt in one pass. Hold its exact feature matrix fixed while varying the database encoding context across 5, 10, 20, 30 and 60 seconds and whole tracks.
- Single-window systems use a common window limit. Queries at or below the limit are encoded intact. Longer queries use the database segmentation rule. Fixed-size windows start at time zero, do not overlap, and pad the final partial window with zeros. Discard padded output frames. As in experiment 8, the convolution uses 80 additional samples of receptive-field support.
- Query and database time origins are independent. Matching the duration does not force a phrase to fall at the same offset inside an encoder window.
- The routing control stores 5 s and W s indexes. It selects W for queries of at least W seconds and 5 otherwise. Exact matching keeps five indexes. Each routing policy searches just one index per query.
- The fusion control uses two capped searches at 5 s and 10 s, then averages the raw DTW scores by recording. It costs two searches. The primary comparison uses no fusion.
- Refit is a sensitivity control. For each database window, re-estimate the layer statistics using only the same 40 development recordings (49,136 frames). Use the resulting parameters on both sides. The five-second condition retains the original parameters.
- Results use an unweighted mean over durations. The short summary includes 5, 10 and 20 s. The macro summary includes all five. Both first average over query locations and directions for each work at each duration. Each work has the same number of eligible locations within a duration. Intervals use 5,000 paired bootstrap samples of works, keeping all locations and directions together. These are exploratory estimates without adjustment for multiple comparisons.
- Storage is the L9 float32 payload at 5 Hz over all recordings, including both sides. It excludes file headers, auxiliary indexes, candidate score caches and query embeddings. A single directional gallery holds roughly half the total payload. The offline page can estimate other library sizes.

## Reproduce

Start at the project root with the existing uv environment and experiment 5, 8 and 9 inputs and caches. New features reside in data/experiment10. The encoder resumes by recording, while scoring resumes by condition. Use fresh output and cache paths after changing input data or settings.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:CUDA_PATH="$PWD/.venv/Lib/site-packages/torch"
$env:PATH="$env:CUDA_PATH/lib;$env:PATH"
$env:PYTORCH_CUDA_ALLOC_CONF='backend:cudaMallocAsync'
uv run --no-sync python -u -m experiment10.encode
foreach ($name in 'Covers80','SHS') {
    uv run --no-sync --with cupy-cuda12x==13.6.0 python -u -m experiment10.benchmark $name
    uv run --no-sync --with cupy-cuda12x==13.6.0 python -u -m experiment10.benchmark $name --refit
}
uv run --no-sync python -m experiment10.check
uv run --no-sync python -m experiment10.evaluate
uv run --no-sync python -m experiment10.dashboard
uv run --no-sync python -m experiment10.tables
```

The check script compares an interior block at every new length with the native 24-layer model. The same-audio diagnostic compares a middle query to the corresponding position of its own recording at the nearest 5 Hz frame. It is separate from cross-version retrieval. The replication table reports agreement with archived 5 s and whole-reference scores. In CSV filenames window 0 denotes the whole reference. Changes and intervals in metrics.csv use the single 5 s capped system as the reference.
