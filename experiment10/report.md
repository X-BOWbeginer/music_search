# Experiment 10 · Does each query length need a separate index?

[Interactive comparison](results/index.html) · [Complete tables](results/tables.md) · [Metrics and intervals](results/metrics.csv) · [Protocol and code](README.md)

**Keep one 5 s index for the current L9 + DTW pipeline.** A long query can reuse this index by encoding consecutive 5 s blocks, concatenating the frame sequences and running DTW once over the full query. This preserves the query duration. Across both collections this approach achieved higher Recall@1 and Recall@10 than exact duration routing at all four longer durations. At 5 s the two strategies coincide.

## Two comparisons

For a 20 s Covers80 query encoded in one pass, changing from a 5 s to a 20 s index improved Recall@1 from 29.72% to 40.56%. Keeping the original index and encoding the query in four 5 s contexts reached 50.00%. On SHS the same three results were 11.33%, 16.00% and 19.67%. The query-side change costs no extra index.

With uninterrupted queries, the best observed Recall@1 occurred at the matching reference duration for 2 of 5 lengths on each dataset. When queries can use shorter encoding contexts, the 5 s single index also outperformed every tested two-index routing policy on mean Recall@1.

## Storage strategies

Each duration receives 20% weight in this table. Each result is Recall@1 / Recall@10. A lookup runs one complete 60-candidate search. Fusion averages scores from two lookups.

| Policy | Indexes | Lookups | Covers80 | SHS |
|---|---:|---:|---:|---:|
| 5 s single | 1 | 1 | 47.56% / 74.72% | 18.73% / 45.93% |
| 10 s single | 1 | 1 | 43.78% / 70.39% | 16.00% / 44.00% |
| 5 + 10 s fusion | 2 | 2 | 47.28% / 73.22% | 17.07% / 46.07% |
| Exact match | 5 | 1 | 38.78% / 64.89% | 14.40% / 41.53% |
| Exact match with refitted statistics | 5 | 1 | 41.39% / 69.83% | 14.47% / 42.87% |

Exact matching changed Recall@1 relative to the single 5 s index by −8.78 percentage points on Covers80 (paired 95% interval −12.94 to −5.11) and −4.33 on SHS (−7.54 to −1.47). The five-second index also leads on the original short-query average across 5, 10 and 20 seconds. It reached 43.15% vs 38.52% on Covers80 and 17.56% vs 14.67% on SHS. The small SHS Recall@10 increase with fusion is insufficient to recommend twice the storage and two searches.

These findings are specific to the sampled works, the window policy, MERT L9, and this alignment method. The tests did not explore every possible learned combination of indexes or overlap schedule.

## What changes when we match the window?

Take a fixed excerpt and locate the corresponding segment inside its own recording at the nearest 200 ms offset. This check uses the middle region only. Across both collections and all five durations, the highest mean frame cosine occurs at the matching window. In some cases the gap is narrow. For example, a 20 s query on Covers80 scores .814 with a 20 s reference and .812 with a 30 s reference.

| Collection | Query | 5 s index | 10 s | 20 s | 30 s | 60 s | Whole |
|---|---:|---:|---:|---:|---:|---:|---:|
| Covers80 | 5 s | **.690** | .645 | .537 | .476 | .400 | .325 |
| Covers80 | 10 s | .662 | **.762** | .727 | .684 | .612 | .526 |
| Covers80 | 20 s | .554 | .732 | **.814** | .812 | .771 | .697 |
| Covers80 | 30 s | .492 | .691 | .817 | **.844** | .834 | .774 |
| Covers80 | 60 s | .410 | .616 | .775 | .837 | **.884** | .866 |
| SHS | 5 s | **.720** | .662 | .565 | .512 | .435 | .357 |
| SHS | 10 s | .674 | **.762** | .741 | .701 | .633 | .550 |
| SHS | 20 s | .575 | .749 | **.826** | .821 | .785 | .714 |
| SHS | 30 s | .519 | .706 | .821 | **.848** | .840 | .786 |
| SHS | 60 s | .443 | .637 | .784 | .841 | **.885** | .866 |

Cross-version retrieval additionally requires invariance to performance changes and separation from 59 competing recordings. Better similarity for identical audio does not guarantee a better target rank. This experiment changes inference context and cannot establish whether the pretraining duration caused the pattern.

## Storage and verification

The 240 local recordings occupy 1,215,553,536 bytes per L9 frame bank in float32, or 1.13 GiB. Two contexts cost 2.26 GiB. Five cost 5.66 GiB. The 5 Hz output rate is unchanged, so doubling the encoder context does not halve storage. For 10,000 four-minute recordings, the same calculation gives 45.78 GiB per index and 228.88 GiB for five, before metadata or search structures.

For a native model check we encoded an interior block from one recording at every new duration with all 24 transformer layers present. The lowest L9 frame cosine against the optimized encoder exceeded .99999. Across 2,420 searches the single 5 s baseline reproduced all archived winners. Three target ranks shifted by one position. Two shifts across the top-ten cutoff canceled, preserving overall R@10. The 5 s query features come from the one-pass cache to keep the query identical throughout each comparison. The whole-reference baseline reproduced all target ranks.
