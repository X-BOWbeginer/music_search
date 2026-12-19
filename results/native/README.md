# Linux migration and retrieval checks

The default index uses the existing title-filtered Dense checkpoint at seed 42. The checks separate the effects of changing the operating system, rewriting retrieval, re-encoding audio and fitting new weights.

## Covers80 results

Each row uses the same 1,600 five-second queries. Every query is scored against 80 recordings from the opposite side of the collection. The only correct answer is the paired version. Each link opens the individual predictions.

| Features and model | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| [Original features, frozen filtered calibration](frozen.csv) | 35.8125% | 50.1250% | 59.2500% | 0.435322 |
| [Original features, filtered Dense](filtered.csv) | 49.3125% | 62.7500% | 69.8125% | 0.563610 |
| [Original features, all Dense](rank_all.csv) | 51.5000% | 64.9375% | 71.3750% | 0.583596 |
| [C++ MP3 re-encoding, filtered Dense](raw.csv) | 49.3125% | 62.7500% | 69.8125% | 0.563618 |
| [C++ MP3 re-encoding, all Dense](raw_all.csv) | 51.5000% | 64.9375% | 71.3750% | 0.583584 |
| [Original features, new C++ filtered refit](refit_filtered.csv) | 48.3125% | 62.2500% | 69.3750% | 0.554619 |
| [Original features, new C++ all refit](refit_all.csv) | 52.8750% | 64.8750% | 71.0000% | 0.592592 |

Filtered training uses 50 SHS works after excluding title matches. The all pool contains 116 works and allows title overlap with Covers80. These are single runs. The [original three-seed results](../rank_study/by_seed.csv) summarize variation across fits. We kept the original default checkpoint throughout migration.

## Checks in order

1. **Windows to WSL.** All 4,299 transferred files matched their SHA-256 digests, excluding local environments and generated caches from the transfer manifest. A separate check covered all 3,823 original files under `data/` (41,389,510,656 bytes). The Linux Python environment passed 18 tests. On the same features, all 99,200 rank-study rows agreed in first choice, target rank and playback interval across 62 configurations. All 8,160 CoverHunter rows agreed in first choice and target rank.
2. **Python to C++ with fixed features.** Two frozen controls and six Dense checkpoints across the two pools and three seeds reproduced every target rank, winner and predicted interval in 12,800 comparisons. The [regression script](../../scripts/check-native.sh) also checks winning and target scores to absolute tolerance 0.000001. The checks passed after building with the virtual environments removed.
3. **From audio.** Re-encoding 160 MP3s took 402.9 seconds on an RTX 4060 Ti. Relative to the original features, mean frame cosine similarity was 0.999999918 for 40,000 query frames and 0.999999928 for 1,002,475 reference-view frames. The latter count includes overlap. The final index contains 200,163 fused frames.
4. **Cross-check with the new features.** Feeding the same newly encoded features into both retrieval implementations reproduced all 3,200 winners, ranks and intervals. The largest absolute score difference was below 0.000000065. The small end-to-end changes appeared when the encoder outputs changed. They do not establish a difference in DTW behavior.

### Effect of re-encoding

| Pool | Rank changed | Winner changed | R@1 / R@5 / R@10 hit flags changed | MRR change |
|---|---:|---:|---:|---:|
| Filtered | 16 / 1,600 | 1 / 1,600 | 0 / 0 / 0 | +0.0000078 |
| All | 14 / 1,600 | 2 / 1,600 | 0 / 0 / 0 | −0.0000121 |

Every changed target rank moved by one position. All three changed first choices were misses in both runs. Some playback intervals also moved, including a 0.4-second shift of the start for the correct match in track `47_1`, region 7. The benchmark checks whether implementations predict the same intervals. It cannot measure true localization error.

## Native Dense refits

Both runs recomputed 1,024 means and standard deviations from the cached SHS features. All four arrays matched their archived counterparts byte for byte. Each matrix started at the identity. The [epoch log](training.csv) records 99 updates per epoch on 1,165 filtered recordings and 132 on all 2,400 eligible recordings. Seven epochs took 49.0 and 68.5 seconds respectively, including loading and saving. Each gradient update used the positive alignment and five hard negatives, with the recovered score checked against GPU DTW.

The C++ sampler and historical NumPy sampler draw different batches for seed 42. These refits test the training pipeline independently of the fixed-weight comparisons. Their local outputs are `data/native/refit_filtered.npz` and `data/native/refit_all.npz`. See the [run instructions](../../README.md) for training and evaluation.
