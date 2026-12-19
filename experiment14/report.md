# Experiment 14 · Learning frame weights for five-second song retrieval

**Keep the original C-L9 system as the default.** The learned weights recovered seven additional top-ten hits but lost three top-one hits on balance. All paired 95% intervals included zero. This small experiment gives limited evidence that the improvement on training works carries over to other songs.

[Training protocol](README.md) · [Retrieval results](results/metrics.csv) · [Paired changes](results/paired_intervals.csv) · [Training history](results/history.csv) · [Exported weights](results/weights.npy)

## Song retrieval

Every five-second excerpt is searched against the 60 recordings on the opposite side of the existing SHS subset. Each query has one relevant recording. The original three positions per recording and both directions give 300 test queries across 50 works. The other 10 works contribute distractors only.

| System | First hits | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Frozen C-L9 | 53 / 300 | 17.67% | 32.33% | 42.33% | 0.2634 |
| Learned weights, out of fold | 50 / 300 | 16.67% | 35.00% | 44.67% | 0.2648 |
| Full refit, evaluated on its own works | 67 / 300 | 22.33% | 41.67% | 56.33% | 0.3341 |

Each out-of-fold prediction uses a model that saw neither recording of the query work during fitting. The full refit uses all 50 query works. Its row is an in-sample diagnostic and overstates performance on unfamiliar works. Earlier experiments already used this collection to select layer 9 and method C, so a new collection would still be needed for independent evaluation of the complete system.

![Training loss fell over eight epochs. All paired recall intervals cross zero.](results/training.png)

The left panel tracks mean triplet loss before the regularization penalty. The full fit draws negatives from 49 other songs and each fold draws from 39, so the two training tasks differ in difficulty. The right panel compares held-out queries against frozen C-L9. For each metric, we resampled the 50 works in pairs across systems 10,000 times with their six queries kept together. These descriptive intervals condition on the fitted models and omit variation from retraining and changing folds.

| Metric | Paired change | 95% interval | Gained | Lost |
|---|---:|---:|---:|---:|
| R@1 | −1.00 pp | −3.67 to +1.67 pp | 7 | 10 |
| R@5 | +2.67 pp | −1.00 to +6.00 pp | 17 | 9 |
| R@10 | +2.33 pp | −1.67 to +6.67 pp | 20 | 13 |
| MRR | +0.0014 | −0.0186 to +0.0221 | 121 | 111 |

For MRR, gains and losses count queries where the correct song moved up or down. [Individual rankings](results/paired_60.csv) include the predicted song, target and ranks from both methods.

## How much does the gallery matter?

The 60-song comparison keeps the historical candidate set, including 40 works used to learn the weights for each fold. As a separate check, we removed those 40 candidates for both systems. Only the 10 held-out works and 10 distractors remain. In this [20-song comparison](results/paired_20.csv), R@1 changed from 26.00% to 26.33%, R@10 from 72.67% to 73.00%, and MRR from 0.3960 to 0.4087. The smaller gallery makes retrieval easier. Only compare systems within each gallery size.

## Runtime and verification

On an NVIDIA GeForce RTX 4060 Ti, loading the existing features took 9.95 seconds. Five-fold validation including the baseline took 30.45 seconds. The final eight-epoch fit took 7.31 seconds. The [training run](results/run.json) completed in 48.00 seconds including scoring and saving the models. These times exclude the earlier MERT feature extraction, process startup, plots and independent CPU audit. Peak allocated PyTorch GPU memory was about 2.17 GiB.

- Unit weights reproduced the archived C-L9 target ranks for all 300 queries.
- Across 48,000 training triplets, the largest difference between the GPU search score and the score recomputed along a selected path was below 0.0000002.
- An [independent CPU replay](results/replay.csv) loaded the six exported models and recomputed 36,000 query–recording comparisons. The top song and the target rank agreed with GPU results for all 300 out-of-fold and 300 in-sample queries.

The experiment uses work identity alone. An excerpt can be missing from the other performance, or the highest-scoring passage can contain different musical material. The results measure song retrieval and provide no evidence about timestamp accuracy or which coordinates represent melody.
