# Multi-segment retrieval on Covers80

[Chinese report](report.md) · [Comparison](results/comparison.csv) · [Full grid](results/metrics.csv) · [Earlier experiments](../README.md)

## Reproduce

From the project root, follow [shared setup](../README.md) and then run the commands below. The comparison step reads the existing A–D and E–J test predictions. Extraction, search and unit tests can run independently of the other experiments' results.

```powershell
uv run --no-sync python -m multi_search.encode
uv run --no-sync python -m unittest multi_search.test_search -v
uv run --no-sync python -m multi_search.benchmark dev --smoke
uv run --no-sync python -m multi_search.benchmark dev
uv run --no-sync python -m multi_search.benchmark test
uv run --no-sync python -m multi_search.evaluate
uv run --no-sync python -m multi_search.plots
uv run --no-sync python -m multi_search.vote_trace
```

The extraction stage can resume per recording. Its cache checks the split manifest and window width. Start with a fresh `data/multi_search/` cache if changing the encoder, heads, signal processing or densest hop.

## Window length study

[Chinese length report](length_report.md) · [Metrics](results/length_metrics.csv) · [Paired intervals](results/length_intervals.csv) · [Development MRR](results/length_selection.csv)

Run the original 5 s benchmark above first. The extra widths use distinct caches and output files. The 10 s cache also contains unprojected layer means for [experiment 4](../mert_probe/README.md).

```powershell
foreach ($width in 10, 2.5) {
    uv run --no-sync python -m multi_search.encode --width $width
    uv run --no-sync python -m multi_search.benchmark dev --width $width
    uv run --no-sync python -m multi_search.benchmark test --width $width
}
uv run --no-sync python -m multi_search.lengths
uv run --no-sync python -m multi_search.length_plots
```

Each run fixes width w and step h = w × (1 − overlap) on both sides. Replace 5 with w in the endpoint formula below. Only complete windows are allowed. The primary comparison uses 10 s and 20 s queries, 720 per task per configuration. Rows with seconds=0 pool these two durations. The additional 5 s query rows cover only 2.5 s and 5 s windows. L keeps 100 neighbors throughout. Differences are A minus B with 10,000 paired song bootstrap draws. The comparison column distinguishes equal overlap, equal hop and the comparison with the earlier 5 s / 50% setting. The development selection table uses mean reciprocal rank on the common query set.

## Original 5 s segmentation

The queries are independently cropped waveforms. Both inputs use the same raw sample grid defined by `starts()`. Every five-second segment is extracted at 16 kHz, resampled independently to 24 kHz and encoded without padding or neighbor context. Every grid starts at sample zero relative to its own input and drops incomplete tails. Hops are 80,000, 40,000 and 20,000 samples at 16 kHz. All three grids are nested. We encode once on the densest grid and select every fourth, second or first embedding respectively on both sides. The query is never averaged across segments.

Mean-pool MERT layers 3, 4, 5, 6 and 23 within each segment, concatenate the means, apply the two frozen MERIT heads and normalize each output. Concatenation scaled by the square root of 0.5 gives a 256-dimensional unit vector. Inner products then equal the average of melody and rhythm cosine similarity. The weights come from the E–J development experiment.

## Matching

- **K** slides the complete query along each track and maximizes mean aligned cosine similarity.
- **L** uses CPU FAISS IndexFlatIP. Each query segment retrieves its global top-k neighbors. Votes use the song and integer difference of segment indices as their key. Only alignments containing the entire query are valid. For each song take the largest sum of retained cosines divided by the number of query segments. A missing hit contributes zero to that offset. A song without any valid votes is unranked. The main setting keeps 100 neighbors, with 25 and 50 as controls. This is exact segment search with sparse aggregation.
- **M** reuses the constrained subsequence DTW implementation from A–D on the segment vectors. It allows steps (1,1), (1,2) and (2,1), with costs for the intermediate cells. Endpoint selection uses the mean cost on the minimum cumulative cost path. Intervals extend through the last matched window.

All three methods operate within track boundaries. For steps of size h seconds a half-open segment index interval [i, j) becomes [i*h, (j-1)*h+5) seconds. Ties between tracks use manifest order. K and M use NumPy plus Numba. L uses FAISS plus Numba. Matching is timed on CPU with one thread, warm kernels and resident vectors. Index construction, encoding, final sorting and result serialization are excluded.

## Outputs

- [Development](results/development.csv) contains cross-version MRR of the three main settings. Select the best method and overlap on this split only.
- [Predictions](results/test_predictions.csv) contains 32,400 records covering both tasks and all settings. K and M use top_k=0 as a label for exhaustive matching. In L, rank=0 indicates that the correct song received no valid vote. This counts as a miss and reciprocal rank zero, with undefined target timestamps.
- [Metrics](results/metrics.csv) reports each configuration. Rows with seconds=0 pool query lengths. Cross-version localization fields are empty. Same-recording median error and IoU describe the best target interval when available. The joint metric requires correct top-1 and an absolute start error of at most one second, counting every query.
- [Grid limits](results/grid_limits.csv) reports the best possible one-second start accuracy of a fixed-span grid and average float32 bank size per direction.
- [Comparison](results/comparison.csv) includes the previous B and H baselines. K, L and M have an overlap percentage suffix. [Paired intervals](results/intervals.csv) use 10,000 song-pair bootstrap samples with seed 42. [Cross-version ranks](results/cross_ranks.csv) has one row per query across all main settings.
- [Vote trace](results/votes_05_2_0_20.csv) explains the 20 s America query. Each row describes a potential match at the winning or correct track's best offset. A missing neighbor rank means that the segment did not enter the nearest 100. Use the optional arguments `--track 05_2 --region 0 --seconds 20` to inspect another query.
