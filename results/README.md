# Consolidated benchmark

The interactive table includes [experiment 5](../frame_processing/README.md) once its development and test metrics are available. [Group 5](benchmark.html#experiment5) contains 24 post-processing settings including three replications. [Group 5-R](benchmark.html#seeds) compares ten 512-coordinate draws, including the reference from group 5. The original experiment 1–4 tables are retained separately.

[Experiment 6](../layer_scan/README.md) adds [48 single-layer settings](benchmark.html#experiment6) and [22 fusion settings](benchmark.html#fusion). The interactive table embeds both the development and test results. Its experiment 6 download includes all test durations and both tasks.

[Experiment 7](../shs_transfer/README.md) has a separate [SHS100K task](benchmark.html#experiment7). Its 900 queries across 50 works are kept separate from the 1,080 Covers80 queries. Each uses 60 candidates.

Rebuild after completing the experiments, including the [frame DTW extension](../frame_search/README.md). Run from the root directory.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
uv run --no-sync python benchmark_summary.py
uv run --no-sync python benchmark_plots.py
uv run --no-sync python -m unittest -q
```

Open [benchmark.html](benchmark.html) directly in a browser. It embeds the results and does not require a server. The [report](../report.md) describes this run. The summary script regenerates the tables and explorer. The narrative and its representative rows are maintained separately.

If your editor blocks scripts, open the file in Edge or Chrome. You can also run `uv run --no-sync python serve_benchmark.py` from the project root and open the printed local URL. Press Ctrl+C to stop the server. Previews without JavaScript show the main table. The root `benchmark_template.html` redirects to the generated report. Edit `benchmark_template.html.in` to change the layout.

- [test_metrics.csv](test_metrics.csv) covers frame, pooled and multi-segment retrieval for both tasks. [cross_all.csv](cross_all.csv) has one row per configuration eligible for all three query lengths. [dev_metrics.csv](dev_metrics.csv) uses the separate development gallery of 20 works. Its additional layers and head weights were only used on development pairs.
- [probe_metrics.csv](probe_metrics.csv) covers the 24 layer probes and four transformations for each of two tasks in experiment 4. Each task's untransformed selected layer is already among the 24 layers. [whole_layer_ranks.csv](whole_layer_ranks.csv) contains the recomputed whole-track ranks. The script checks Recall@1, Recall@5 and MRR against the original layer table.
- [cross_ranks.csv](cross_ranks.csv) aligns cross-version ranks by track, region and query length. A blank means the configuration does not support this query. Rank zero denotes a failed vote and contributes zero to all retrieval metrics.
- [hits_by_work.csv](hits_by_work.csv) counts first-place matches per work out of 18. [paired_intervals.csv](paired_intervals.csv) gives left minus right, resampling 60 song pairs jointly with replacement 10,000 times. The seed is 42. The 95% percentile intervals are exploratory and unadjusted for multiple comparisons.
- [retrieval.png](retrieval.png) compares representative configurations on 1,080 common queries.

`all` pools 5, 10 and 20 s equally. `common` pools 10 and 20 s only. Other labels select one duration. Recall, MRR, coverage and joint metrics are fractions. The joint score requires a rank-one result and a start error of at most one second. Median error describes the best target interval if one exists. The duration field `median_ms` covers the search portion when recorded per query. Experiment 2 provides [independent timing measurements](../segment_search/results/timing.csv). Devices, concurrency and timing boundaries differ across experiments.

Configurations marked `post_hoc` directly use coordinates selected from earlier test results. The unmarked settings also include retrospective comparisons. The benchmark is a small, reused evaluation set, so comparisons should be validated on a new collection.
