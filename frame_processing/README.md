# Experiment 5 · MERT frame post-processing

[Chinese report](report.md) · [Test metrics](results/metrics.csv) · [Development metrics](results/dev_metrics.csv) · [Paired intervals](results/intervals.csv) · [Interactive comparison](../results/benchmark.html)

## Reproduction

Run the [shared setup](../README.md) first, including the original A–D benchmark and the experiment 4 development selection. R512 reuses the same layer-matched draw as the [experiment 1 extension](../frame_search/README.md). The baseline checks require `frame_search/results/{dev,test}_predictions.csv`. The final dashboard rebuild needs the other benchmark results.

```powershell
$env:OPENBLAS_NUM_THREADS = "4"
$env:OMP_NUM_THREADS = "4"
uv run --no-sync python -m frame_processing.encode
uv run --no-sync python -m frame_processing.fit
uv run --no-sync python -m frame_processing.benchmark dev
uv run --no-sync python -m frame_processing.benchmark test --spaces L24 L12 L6 L18 R512
uv run --no-sync python -m frame_processing.wide
$env:OPENBLAS_NUM_THREADS = "1"
uv run --no-sync python -m frame_processing.evaluate
uv run --no-sync python -m frame_processing.sensitivity
uv run --no-sync python -m frame_processing.plots
uv run --no-sync python -m unittest frame_processing.test_processing -v
uv run --no-sync python benchmark_summary.py
```

The default `benchmark test` runs both test steps in sequence. The commands above isolate GPU allocations. Use an NVIDIA GPU compatible with the shared environment. Keep about 30 GB of free disk space for the float32 cache. The wide run buffers about 6.2 GB of test query frames in RAM. It restricts the PyTorch allocator to 46% of device memory and writes checkpoints per gallery block. The cache path uses a manifest fingerprint. If changing the encoder or preprocessing, use a fresh cache. When changing the split, transforms, or DTW settings, rebuild affected fitted parameters, predictions, side files and blocks together. Existing completed per-method outputs are reused on restart.

## Representation and transforms

Every recording and crop uses the original 5 s MERT contexts and 5 Hz frame averaging. Concatenate the 24 block outputs in order, before L2 normalization. Each array stores all complete track frames and then 525 independent query frames, ordered by duration and region. All fit parameters use the 49,136 development track frames only, with longer recordings contributing more frames. The counts include neither queries nor test recordings.

- **All** uses 24,576 coordinates. **L6, L12, L18, L24** each use all 1,024 coordinates of one block. **R512** uses the existing 512 layer-matched random coordinates in their original order.
- **raw** uses only final frame L2 normalization. **center**, **scale** and **z** respectively subtract the coordinate mean, divide by population standard deviation, or do both. Every variant ends with the same frame L2 normalization.
- **drop5** centers and subtracts the projections onto the top five covariance eigenvectors. It keeps the original output width.
- **white** centers, projects onto all eigenvectors and scales by the inverse square root of the eigenvalues plus a ridge of 10⁻⁶ times the largest eigenvalue. **pca512** and **white512** use the same leading 512 PCs without and with this scaling. Whitening is a rotation and rescaling in the PC basis. The projections use centered raw frames.
- The L24 and R512 covariance eigendecompositions are exact up to floating point. All uses a randomized rank-512 approximation with a 576-column initial Gaussian matrix, three covariance iterations with QR, a final projected eigendecomposition and seed 42. The other All variants use every input coordinate. The three additional single-layer controls test z only.

## Scoring and outputs

Rank one relevant track among 20 development candidates or 60 test candidates in both directions with the original constrained subsequence DTW. Training-free preprocessing is shared across queries and candidates. Development MRR selects one configuration, with all test settings retained for analysis.

The wide path shares dot products for algebraically related scores. For centered vectors u and v and mean m, the original dot product is u·v + u·m + v·m + m·m. The scaled path uses the same identity with mean m/σ and standardized vectors. For drop5 subtract the dot product on the removed PCs from the centered dot product. Norms correspond to the actual transformed vectors. Separate 512-D matrix products score PCA and whitening. No similarity matrix crosses song boundaries in the DTW recurrence. The unit tests compare these formulas against explicit transforms.

- [Selection](results/selection.csv) ranks configurations by development MRR. The fitted arrays are in `results/*_fit.npz`.
- [Metrics](results/metrics.csv) uses seconds=0 for the three-duration pool and seconds=−1 for the 10/20 s pool. Other rows use individual query durations. The [rank matrix](results/cross_ranks.csv) and [hits by work](results/hits_by_work.csv) retain pairing. Full predictions are in `results/dev/` and `results/test/`.
- [Intervals](results/intervals.csv) are left minus right. Resample 60 song pairs with replacement 10,000 times, keeping all excerpts and directions together. The seed is 42. Percentile intervals are exploratory without multiplicity correction. Wins and losses count works whose mean score differs, excluding ties.
- [Energy](results/energy.csv) measures the fraction of mean squared vector norm contributed by each layer before final L2 normalization on development tracks. It describes feature scale, not musical importance.
- [Random draws](results/seeds.csv) compare five layer-matched and five globally uniform samples without replacement (seeds 42–46), all standardized with development parameters. Matched42 reuses R512-z. The nine additional test runs are a sensitivity analysis after the main comparison. They do not participate in selection. The dashboard lists them and the reference under 5-R.
- The [project dashboard](../results/benchmark.html) prefixes this experiment with `P5/`. Earlier tables remain historical snapshots. Timing is omitted because several transforms share matrix products and two test processes overlapped.
