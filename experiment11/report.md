# Experiment 11 · Can shifted reference windows improve five-second cover retrieval?

[Protocol and code](README.md) · [Metrics](results/metrics.csv) · [Paired intervals](results/paired.csv) · [Previous systems](results/previous.csv) · [Index size](results/storage.csv)

**Multiple reference origins help on both collections.** With windows starting at 0, 1, 2, 3 and 4 seconds, method A put the correct cover first for 157 of 360 Covers80 queries and 54 of 300 SHS queries. The original L9 system found 129 and 45. Method C recorded one fewer top-one hit on each collection compared with A and keeps a single index at search time.

## The primary comparison

Each query is a single independent five-second excerpt. The candidate set contains 60 recordings with one other performance of the same work. The same 360 Covers80 queries and 300 SHS queries are used throughout. All four systems share frozen MERT-330M layer 9, the original Covers80 development statistics, 5 Hz frames and subsequence DTW. Only the database time origins and the way their evidence is combined change.

| Five origins | Covers80 R@1 | R@5 | R@10 | MRR | SHS R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original L9, one origin | 35.83% | 55.56% | 67.50% | .4597 | 15.00% | 29.33% | 41.33% | .2357 |
| A · Best DTW per song | **43.61%** | 60.83% | 70.56% | **.5285** | **18.00%** | **32.67%** | **45.33%** | **.2658** |
| B · Best cosine per cell | **43.61%** | 60.56% | **70.83%** | .5207 | 17.00% | 32.00% | 41.33% | .2598 |
| C · Mean vector | 43.33% | **61.94%** | 69.72% | .5212 | 17.67% | 32.33% | 42.33% | .2634 |
| D · Center-weighted vector | 41.39% | 59.72% | 69.72% | .5084 | 17.67% | 32.00% | 41.33% | .2608 |

A computes one DTW per origin and keeps the best score for each song. B allows a different origin at every cell of the cosine matrix. C and D align the reference vectors on the original time axis and average them before retrieval. D gives more weight to vectors near the center of each window. All four methods allow an alignment to cross a five-second boundary.

## Comparing against previous project results

The earlier best values came from different systems. All rows below use five-second queries. The 10 s setting changes the reference only. The SHS calibration uses 20 recordings from distractor works, so it has access to target-domain statistics. Experiment 11 uses the original Covers80 statistics on both collections.

| Collection | Previous system | R@1 | R@5 | R@10 | MRR |
|---|---|---:|---:|---:|---:|
| Covers80 | L7 + Z-score | **39.17%** | 55.28% | 69.17% | **.4857** |
| Covers80 | L9, 10 s reference | 38.06% | 58.33% | **70.28%** | .4773 |
| Covers80 | L9, 5 s and 10 s score average | 38.33% | **59.17%** | 69.17% | .4791 |
| SHS | L8 + Z-score | **15.00%** | 30.00% | 40.33% | .2346 |
| SHS | L7 + Z-score | 14.00% | 27.33% | 42.00% | .2279 |
| SHS | L9, SHS calibration | **15.00%** | **30.67%** | **43.33%** | **.2429** |

At five origins, A gained 16 top-one hits relative to L7 on Covers80 and nine relative to the SHS-calibrated L9 on SHS. Its top-ten gains against the previous best were one and six queries. These are internal comparisons on repeatedly inspected test sets. The historical leaders and the highest values in the offset sweep are exploratory.

### How much uncertainty remains?

Each paired bootstrap draw samples complete works with their two recordings and three excerpts per recording. The table gives percentage-point differences in recall and 95% intervals over 5,000 draws. The sample sizes are 60 Covers80 works and 50 SHS works. The intervals do not account for multiple comparisons.

| A with five origins versus | R@1 change | R@10 change |
|---|---:|---:|
| Covers80, original L9 | +7.78 [4.17, 11.39] | +3.06 [−1.11, 7.22] |
| Covers80, L7 | +4.44 [1.39, 7.78] | +1.39 [−2.50, 5.00] |
| Covers80, L9 with 10 s reference | +5.56 [1.94, 9.44] | +0.28 [−3.33, 3.89] |
| SHS, original L9 | +3.00 [−0.33, 6.67] | +4.00 [0.33, 8.00] |
| SHS, L9 with SHS calibration | +3.00 [−0.67, 6.67] | +2.00 [−2.33, 6.67] |

The strongest evidence is for Covers80 top-one retrieval. On SHS, A moved 15 previously missed queries into first place and moved six previous hits out. The positive net result is compatible with a small or zero population gain. Evaluating a frozen choice on new works would test whether the improvement generalizes.

## What changed when the origin moved?

The [individual-origin controls](results/single_offsets.csv) search one stream at a time. Of the five integer origins, the highest R@1 came from starting at one second on both collections, reaching 40.28% on Covers80 and 16.67% on SHS. A with all five origins exceeded even this retrospective single-origin choice on each collection.

The [score changes](results/diagnostics.csv) explain how the methods differ. On Covers80, A increased the correct cover's score by .0259 on average and the best incorrect score by .0135. C lowered the correct score by .0121 and the best incorrect score by .0232. Both improved the gap between the correct candidate and its strongest competitor. On SHS the mean gap increased by .0048 for A and .0024 for C.

### Same-recording control

The source recording supplies a known start time. Under A with five origins, the nearest window boundary gave the highest score on the true source recording for 97.22% of Covers80 excerpts and 95.00% of SHS excerpts. Requiring both the right recording at rank one and a predicted start within one second raised the joint hit rate from 97.78% to 99.17% on Covers80 and from 94.67% to 96.33% on SHS. This supports sensitivity to context boundaries for identical audio. Cross-version passage locations remain unverified because the collections label works without paired timestamps.

[Source-recording results](results/localization.csv) · [Window agreement](results/same_audio.csv)

## How many origins are useful?

![Comparison across origins and earlier records](results/comparison.png)

For Covers80, A reached 39.72%, 43.61%, 45.56% and 46.67% R@1 at 2, 5, 10 and 25 origins. The last step added four net hits. The paired 95% interval for this step spans 0.00 to 2.50 percentage points. Relative to L7, A at 25 origins gained 27 net hits, or 7.50 points [3.89, 11.11]. Its R@10 reached 71.11%. The highest R@10, 71.39%, occurred with A at two origins and B at ten.

For SHS, A reached 17.33%, 18.00%, 18.00% and 19.00% R@1. At 25 origins it gained 12 net top-one hits over the earlier SHS-calibrated L9 system, or 4.00 points [0.67, 7.67]. Its R@10 tied the five-origin result at 45.33%. The improvement over five origins in R@1 was just three hits, or 1.00 point [−0.67, 3.00].

**For maximum observed R@1 and MRR, choose A with 25 origins. For a single compact index, choose C with five.** The strongest single origin, selected separately for each test collection from all 25 choices, reached 41.39% on Covers80 and 16.67% on SHS. C with five origins exceeded both. Its search cost stayed close to the original L9 system in the warm timing run.

The offline cost of C and D grows with the number of origins, but the fused database always occupies 1.13 GiB in float32 across the 240 recordings. A and B retain multiple streams. They require 2.25, 5.61, 11.22 and 28.03 GiB for 2, 5, 10 and 25 origins. The experiment retains the per-origin caches for reuse, even when evaluating a single fused index.

### All five-second results

Every row uses the same independent queries. The columns for each dataset are R@1, R@5, R@10 and MRR. The [raw table](results/metrics.csv) also reports the number of first-place hits.

| Origins | Method | Covers80 R@1 | R@5 | R@10 | MRR | SHS R@1 | R@5 | R@10 | MRR |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | L9 | 35.83% | 55.56% | 67.50% | 0.4597 | 15.00% | 29.33% | 41.33% | 0.2357 |
| 2 | A | 39.72% | 58.89% | 71.39% | 0.4946 | 17.33% | 29.33% | 41.33% | 0.2530 |
| 2 | B | 40.83% | 59.17% | 70.83% | 0.5061 | 16.67% | 30.67% | 41.00% | 0.2527 |
| 2 | C | 41.11% | 58.89% | 70.00% | 0.5035 | 17.00% | 32.00% | 41.67% | 0.2574 |
| 2 | D | 41.94% | 60.28% | 70.56% | 0.5122 | 17.67% | 31.67% | 41.67% | 0.2597 |
| 5 | A | 43.61% | 60.83% | 70.56% | 0.5285 | 18.00% | 32.67% | 45.33% | 0.2658 |
| 5 | B | 43.61% | 60.56% | 70.83% | 0.5207 | 17.00% | 32.00% | 41.33% | 0.2598 |
| 5 | C | 43.33% | 61.94% | 69.72% | 0.5212 | 17.67% | 32.33% | 42.33% | 0.2634 |
| 5 | D | 41.39% | 59.72% | 69.72% | 0.5084 | 17.67% | 32.00% | 41.33% | 0.2608 |
| 10 | A | 45.56% | 63.89% | 70.56% | 0.5439 | 18.00% | 32.33% | 44.67% | 0.2673 |
| 10 | B | 44.44% | 61.67% | 71.39% | 0.5307 | 17.33% | 32.67% | 42.00% | 0.2654 |
| 10 | C | 42.78% | 62.50% | 70.28% | 0.5195 | 17.33% | 31.33% | 41.67% | 0.2615 |
| 10 | D | 41.94% | 60.83% | 69.72% | 0.5107 | 17.67% | 31.67% | 41.67% | 0.2610 |
| 25 | A | 46.67% | 63.89% | 71.11% | 0.5500 | 19.00% | 33.67% | 45.33% | 0.2765 |
| 25 | B | 45.00% | 61.11% | 70.83% | 0.5341 | 18.33% | 33.00% | 41.67% | 0.2668 |
| 25 | C | 43.06% | 62.50% | 70.83% | 0.5208 | 17.67% | 31.67% | 42.00% | 0.2621 |
| 25 | D | 42.22% | 61.39% | 70.28% | 0.5139 | 17.33% | 31.67% | 41.00% | 0.2597 |

### Warm search latency

The [timing run](results/latency.csv) uses an RTX 4060 Ti with one preloaded gallery of 60 recordings for each dataset, 180 Covers80 queries and 150 SHS queries. The single-query wall clock includes scoring, DTW, sorting and transfer of the ranked list to the host. Query encoding, index loading and offline fusion are excluded. Each candidate ranking was checked against the batch result at the target position.

| Method | Origins | Covers80 median | P95 | SHS median | P95 |
|---|---:|---:|---:|---:|---:|
| L9 | 1 | 1.91 ms | 5.04 ms | 2.02 ms | 4.93 ms |
| A | 5 | 8.16 ms | 14.12 ms | 9.57 ms | 16.01 ms |
| B | 5 | 7.99 ms | 14.19 ms | 7.91 ms | 13.21 ms |
| C | 5 | 1.88 ms | 5.27 ms | 1.92 ms | 5.59 ms |
| D | 5 | 1.98 ms | 5.73 ms | 1.89 ms | 4.43 ms |

### Verification

The original L9 run recovered [all 660 target ranks and winners](results/replication.csv) from experiment 8. On eight interior blocks from both collections, the lowest cosine between a cached L9 frame and the full 24-layer model exceeded 0.9999997. The [independent CPU checks](results/checks.csv) covered 765 alignments. All start and end frames matched the GPU result and the largest score difference was 2.31e-07.
