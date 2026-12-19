# Experiment 12 · Which MERT layer works best with method C?

[Retrieval metrics](results/metrics.csv) · [Paired changes](results/paired.csv) · [Protocol and code](README.md) · [Replication audit](results/replication.csv)

**Use L9 for the default single-layer system.** It achieved the highest Recall@1 and MRR on both collections and the highest Recall@10 on SHS. L6 led Covers80 Recall@10. All seven layers achieved higher Recall@1 and MRR with method C than with their own one-origin controls on both collections.

## The comparison

Each five-second query is encoded once. The index uses five time origins at 0, 1, 2, 3 and 4 seconds. For a given MERT layer, method C averages the standardized, unit-length reference vectors available at each timestamp and normalizes the result. DTW searches that one sequence of 1,024-dimensional frames.

L5 through L11 were the union of the five highest-MRR single layers on each collection in the earlier five-second benchmark. Each layer was tested independently. The controls use exactly the same queries and only the zero-origin reference. Every query has 60 candidates. The 360 Covers80 queries represent 60 works. The 300 SHS queries represent 50 works, with ten additional works in each gallery as distractors.

## Method C results

| Layer | Covers80 R@1 | R@5 | R@10 | MRR | SHS R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L5 | 38.89% | 57.78% | 70.00% | 0.4886 | 12.33% | 28.67% | 38.67% | 0.2140 |
| L6 | 40.28% | 60.28% | **71.39%** | 0.5040 | 14.33% | 29.67% | 41.33% | 0.2342 |
| L7 | 40.56% | 60.00% | 70.56% | 0.5073 | 15.33% | 31.33% | 40.67% | 0.2444 |
| L8 | 40.83% | 57.22% | 70.00% | 0.4976 | 15.67% | **32.33%** | 40.33% | 0.2513 |
| L9 | **43.33%** | **61.94%** | 69.72% | **0.5211** | **17.67%** | **32.33%** | **42.33%** | **0.2634** |
| L10 | 41.39% | 61.11% | 71.11% | 0.5104 | 17.00% | 29.67% | 42.00% | 0.2548 |
| L11 | 39.72% | 58.33% | 68.33% | 0.4934 | 17.00% | 31.00% | 40.67% | 0.2544 |

### Gains over the same layer with one origin

The table shows the change in recall in percentage points and the absolute change in MRR. Values use the unrounded results from this run.

| Layer | Covers80 ΔR@1 | ΔR@10 | ΔMRR | SHS ΔR@1 | ΔR@10 | ΔMRR |
|---|---:|---:|---:|---:|---:|---:|
| L5 | +1.67 | +3.06 | +0.0208 | +1.00 | +1.33 | +0.0108 |
| L6 | +1.67 | +1.39 | +0.0230 | +2.00 | +1.33 | +0.0200 |
| L7 | +1.39 | +1.39 | +0.0211 | +1.33 | -1.33 | +0.0165 |
| L8 | +3.61 | +1.11 | +0.0313 | +0.67 | +0.00 | +0.0168 |
| L9 | +7.50 | +2.50 | +0.0615 | +2.67 | +1.00 | +0.0277 |
| L10 | +6.11 | +2.22 | +0.0540 | +3.00 | +1.00 | +0.0268 |
| L11 | +3.89 | +2.50 | +0.0417 | +2.67 | +1.67 | +0.0282 |

![Layer comparisons for five-second queries](results/layers.png)

## What changed on Covers80?

L7 led the one-origin control with 141 top-one hits. L9 had 129. With method C, L7 reached 146 and L9 reached 156. The 27 extra hits for L9 were the net result of 36 gains and nine losses. This changes the ordering of the layers.

C-L6 achieved the highest Recall@10 with 257 hits, six more than C-L9. It ranked 11 fewer correct versions first. C-L10 was one top-ten hit behind C-L6 and ranked four more versions first. Relative to C-L9, the 95% interval for C-L6's top-ten advantage was −1.11 to +4.17 percentage points. The size of this advantage remains uncertain.

## What transferred to SHS?

C-L9 placed 53 of 300 correct versions first and 127 in the top ten. L10 and L11 each placed 51 first. The advantage over L10 was two top-one hits and one top-ten hit. The paired 95% interval for the top-one difference was −1.00 to +2.67 percentage points. The small gap gives limited evidence for a lasting advantage over these neighboring layers.

Compared with the one-origin L9 control, C-L9 gained 14 top-one hits and lost six. Its MRR improved by 0.0277 with a paired interval of +0.0068 to +0.0502. The layer with the largest top-one gain was L10 at +3.00 points, starting from a lower baseline.

## Replication and scope

The C-L9 rerun matched all 660 top-one and top-ten hit decisions from experiment 11. Four target ranks differed by one position, two on each collection. The rerun used a smaller batch size and mixed precision. These small numerical differences changed the fourth decimal place of Covers80 MRR. The one-origin control comparisons use this run's matching queries and reference frames. The [audit](results/replication.csv) also lists rank differences from the earlier one-origin sweeps.

The full float32 CPU model and the GPU extraction agreed to a minimum [sampled frame cosine](results/vectors.csv) above 0.99999. All [336 sampled DTW paths](results/paths.csv) had identical start and end frames on CPU and GPU.

One deployed layer needs the same 5 Hz index as C-L9, about 1.13 GiB in float32 for all 240 recordings across both directions. The benchmark saved the layer outputs, scores and queries for reuse, totaling 8.38 GiB. An encoder for one chosen layer can stop at that transformer block.

All comparisons use repeated evaluation on previously inspected works. The 95% intervals resample complete works 5,000 times and have no correction for the number of comparisons. These results measure retrieval of the correct recording. The predicted timestamps have no paired ground truth across versions.
