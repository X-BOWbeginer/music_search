# C++ retrieval and training results

This archived 25-frame experiment used a title-filtered Dense checkpoint at seed 42. See the [current results](../pool5_int4/README.md) for the 75-frame model. We measured how re-encoding the audio and fitting new weights affect retrieval on Covers80.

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

Filtered training uses 50 SHS works after excluding title matches. The all pool contains 116 works and allows title overlap with Covers80. These are single runs. The [original three-seed results](../rank_study/by_seed.csv) summarize variation across fits.

## Re-encoding the audio

Re-encoding 160 MP3s took 402.9 seconds on an RTX 4060 Ti. Relative to the original features, mean frame cosine similarity was 0.999999918 for 40,000 query frames and 0.999999928 for 1,002,475 reference-view frames. The latter count includes overlap. The final index contains 200,163 fused frames.

| Pool | Rank changed | Winner changed | R@1 / R@5 / R@10 hit flags changed | MRR change |
|---|---:|---:|---:|---:|
| Filtered | 16 / 1,600 | 1 / 1,600 | 0 / 0 / 0 | +0.0000078 |
| All | 14 / 1,600 | 2 / 1,600 | 0 / 0 / 0 | −0.0000121 |

Every changed target rank moved by one position. All three changed first choices were misses in both runs. Some playback intervals also moved, including a 0.4-second shift of the start for the correct match in track `47_1`, region 7. Without annotated phrase boundaries these comparisons cannot measure true localization error.

## Native Dense refits

Both runs recomputed 1,024 means and standard deviations from the cached SHS features. All four arrays matched their archived counterparts byte for byte. Each matrix started at the identity. The [epoch log](training.csv) records 99 updates per epoch on 1,165 filtered recordings and 132 on all 2,400 eligible recordings. Seven epochs took 49.0 and 68.5 seconds respectively, including loading and saving. Each gradient update used the positive alignment and five hard negatives, with the recovered score checked against GPU DTW.

These refits used a new draw of training batches. The tables link to the archived predictions. The [data bundle](../../README.md#first-run) contains the current Dense checkpoint at `data/models/pool5_int4.npz`.
