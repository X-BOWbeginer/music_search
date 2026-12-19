# Experiment 9 · Whole-recording context for cover retrieval

[All benchmarks](results/tables.md) · [Interactive comparison](results/index.html) · [Metrics and paired intervals](results/metrics.csv) · [Run instructions](README.md)

## Results

**Whole-recording encoding reduced retrieval accuracy on both collections.** For L9 with the original standardization, Recall@1 and Recall@10 fell at every tested duration. Pooling the 5, 10 and 20 second queries, the paired Recall@1 change was −11.20 percentage points on Covers80 (95% interval −14.35 to −7.96) and −6.33 on SHS (−9.56 to −3.44). The same trend holds when restricted to middle-region queries.

| Dataset | L9 encoding and statistics | R@1 | R@10 | MRR |
|---|---|---:|---:|---:|
| Covers80 | 5 s baseline | 43.15% | 73.15% | .5279 |
| Covers80 | Full, fixed statistics | 31.94% | 58.80% | .4119 |
| Covers80 | Full, refitted statistics | 12.31% | 35.56% | .2049 |
| SHS | 5 s baseline | 17.56% | 44.89% | .2663 |
| SHS | Full, fixed statistics | 11.22% | 36.78% | .1988 |
| SHS | Full, refitted statistics | 4.67% | 25.00% | .1186 |

Refitting on full recordings amplified the loss on short excerpts. With refitted statistics L7 had the highest pooled short-query R@1 among the five layer configurations on both collections (19.81% and 8.00%). Only L9 was tested with fixed statistics. The fixed-statistics control is the most direct comparison to the previous pipeline. Retain the five-second encoder windows for this benchmark.

## Design

Each query and every candidate recording went through MERT independently with attention across its entire duration. A 20-second excerpt therefore sees 20 seconds of audio while the candidate can see several minutes. We kept the 5 Hz retrieval sequence and the same DTW recurrence. The earlier reference used independent five-second encoder contexts on both sides. Identical query locations, catalog order and gallery size make the results comparable. Each query has one designated positive among 60 candidates.

Layers 7, 8, 9 and 11 and early fusion of 9 and 11 were selected from earlier exploratory results. The main comparison refits normalization on the same 40 development recordings. L9-fixed retains the original mean and standard deviation to separate the effect of normalization. Across L9 coordinates the median absolute change in development mean is 0.410 original standard deviations.

## Diagnostic · Same audio in different contexts

For each middle-region excerpt, compare its L9 frames with the matching frames in the very same recording at the nearest 200 ms offset. The table shows the mean frame cosine averaged over recordings. No cover-version matching or DTW is involved in this check.

| Dataset and context | 5 s | 10 s | 20 s | 30 s | 60 s |
|---|---:|---:|---:|---:|---:|
| Covers80 · 5 s windows | .690 | .720 | .727 | .731 | .735 |
| Covers80 · full | .316 | .474 | .630 | .711 | .818 |
| Covers80 · full, original statistics | .325 | .526 | .697 | .774 | .866 |
| SHS · 5 s windows | .720 | .727 | .730 | .733 | .734 |
| SHS · full | .356 | .511 | .662 | .735 | .825 |
| SHS · full, original statistics | .357 | .550 | .714 | .786 | .866 |

The same five-second signal changes substantially when heard in isolation versus inside the full track. At 60 seconds full-context features agree better with the source recording. This measures consistency for identical audio. Retrieval across performances also requires discriminating against other recordings and tolerating changes in tempo, key, instrumentation and structure.

## Checks and limits

- All 2,660 encoded sequences, including 20 distractor recordings, contain finite features and match the original retrieval frame counts. All 660 five-second L9 control queries have a mean frame cosine above .99999 against the original encoding.
- A 117.828-second recording passed through the native 24-layer forward method as a separate check. Across retained layers the lowest per-frame cosine against the memory-saving implementation exceeded .99999. The longest input lasted 595.368 seconds.
- For 5-second queries in the L9-fixed comparison, the main change is the candidate's context. For longer queries both sides change. Several components depend on input duration, including convolutional group normalization and attention. The experiment cannot determine which component is responsible, or isolate the effect of the pretraining duration.
- Headline short-query results pool 5, 10 and 20 seconds, using three locations each. Longer durations use one position. The dashboard includes a middle-only comparison. Intervals describe paired changes with works as the resampling unit. The comparisons are exploratory.
