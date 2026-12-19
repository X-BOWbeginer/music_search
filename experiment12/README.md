# Experiment 12 · Choosing a single MERT layer for method C

[Results](report.md) · [Metrics](results/metrics.csv) · [Paired changes](results/paired.csv) · [Replication audit](results/replication.csv)

## Layer selection

The experiment uses the five highest-MRR standardized single layers from the previous five-second cross-version runs on each collection. The [Covers80 sweep](../layer_scan/results/metrics.csv) ranked L7, L6, L5, L8 and L9 highest. The [SHS sweep](../shs_transfer/results/metrics.csv) ranked L9, L8, L10, L7 and L11 highest. Their union gives L5 through L11. This exploratory shortlist uses earlier test results. A transfer test on unseen works would be needed to evaluate a final layer choice independently.

## Fixed settings

- Every query is an independent five-second crop. Each work contributes three positions in both directions. The gallery consists of the 60 recordings on the opposite side, with one relevant version per query. Covers80 provides 60 held-out works and 360 queries. The local SHS100K sample provides 50 query works and 300 queries, with ten further distractor works.
- Use frozen MERT-v1-330M. Each layer supplies its own 1,024-dimensional frame representations and its own development mean and standard deviation from experiment 5. Average 15 successive model outputs per 200 ms frame, standardize each coordinate, then L2-normalize each frame.
- For method C, start five streams at 0, 1, 2, 3 and 4 seconds. Each stream advances by five seconds. Align vectors by absolute time, sum the available normalized vectors at a frame and normalize the sum to unit length. This equals normalizing their uniform mean. Right-pad the last window and trim its output to the true recording duration. Only streams which have begun contribute near the start.
- The control uses the stream starting at zero. Both conditions use the same queries, zero-origin frames and slope-constrained subsequence DTW. Resolve equal song scores by the existing stable gallery order. The output interval is a prediction on the opposite recording. No paired passage annotations are available.
- Run the encoder once per batch through layer 11 and read seven intermediate outputs. Each index and alignment uses exactly one layer. A deployment can stop at its selected layer and retain just that index. The benchmark cache contains all seven for analysis.

## Output files

[Per-query Covers80 rankings](results/Covers80_predictions.csv) and [SHS rankings](results/SHS_predictions.csv) give the top candidate, its predicted time interval, the correct candidate, its rank and its predicted interval in seconds. R@1, R@5, R@10 and MRR come from the full 60-way rankings. A hit means the correct song ranked first.

For each C layer, the paired table compares with the same-layer one-origin control, the new C-L9 run and the archived L9 method A with 25 origins. The last reference is a higher-storage comparator. Each dataset uses 5,000 paired bootstrap draws of complete works with all six queries grouped. Changes are fractions and intervals are 95% percentile intervals. Gained and lost count individual queries. Intervals are exploratory, without multiple-comparison correction.

The [audit](results/replication.csv) compares control ranks with experiments 6 and 7 and C-L9 with experiment 11. Small numerical differences are possible from mixed precision and GPU batch size. The [vector checks](results/vectors.csv) compare the optimized extraction with the full 24-layer float32 model on CPU, including the first, interior and last reference frame and an independent query per direction. The [alignment checks](results/paths.csv) recompute selected DTWs on CPU.

## Reproduce

Run from the project root in the existing uv environment with the local checkpoint, audio and archived comparisons. Features, query tensors and per-candidate scores reside under `data/experiment12`. A completed recording is saved atomically. Start with a fresh cache after changing inputs or settings.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:CUDA_PATH="$PWD/.venv/Lib/site-packages/torch"
$env:PATH="$env:CUDA_PATH/lib;$env:PATH"
uv run --no-sync --with cupy-cuda12x==13.6.0 python -u -m experiment12.benchmark
uv run --no-sync python -m experiment12.evaluate
uv run --no-sync python -m experiment12.check
uv run --no-sync python -m experiment12.plot
```
