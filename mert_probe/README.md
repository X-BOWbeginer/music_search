# Experiment 4 · Cross-version probes in MERT

[Chinese report](report.md) · [Layer metrics](results/test_layers.csv) · [Candidate coordinates](results/candidates.csv) · [Retrieval](results/directions.csv) · [Synthetic controls](results/synthetic.csv)

## Reproduction

Run [shared setup](../README.md) from the project root. The 10 s extraction is shared with experiment 3. It can be skipped if the complete cache is present. The development steps freeze every choice used for confirmation. The test steps do not fit representations.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
uv run --no-sync python -m multi_search.encode --width 10
uv run --no-sync python -m mert_probe.analyze dev
uv run --no-sync python -m mert_probe.directions dev
uv run --no-sync python -m mert_probe.analyze test
uv run --no-sync python -m mert_probe.directions test
uv run --no-sync python -m mert_probe.acoustics
uv run --no-sync python -m mert_probe.synthetic
uv run --no-sync python -m mert_probe.plots
uv run --no-sync python -m unittest mert_probe.test_probe -v
```

The model runs in evaluation mode with CUDA mixed precision and float32 time averages. The raw bank in `data/multi_search/10s/` stores the 24 transformer outputs before the MERIT projections. The synthetic cache in `data/mert_probe/` is resumable by trial. Use a new cache if changing the signal generator, model or preprocessing.

## Definitions

- **Layer** refers to the output of a transformer block, numbered 1 to 24. **Channel** refers to a coordinate, numbered 0 to 1023. Each 10 s segment gives 24 vectors of length 1024 after temporal averaging. A **direction** is a linear combination within a layer.
- **Track search** compares averages over complete non-overlapping windows. **Clip search** uses three independently cropped 10 s queries per track and the maximum cosine over gallery windows spaced 2.5 s apart. Both tasks use the opposite recording list and both search directions. Each test query has one relevant track among 60 candidates. Pair win rate compares it with each distractor, assigning half credit to ties.
- **Selection** uses 20 development pairs. Pick the layer with highest development MRR separately for each task. Rank all 24,576 coordinates by positive Spearman correlation of track means across versions. Take the first 32, with lower flat index breaking ties. Standardize them using the pooled development track means and standard deviations. [selection.npz](results/selection.npz) stores the frozen choices.
- **Confirmation** uses 60 other works. Shuffle the second list 1,000,000 times with the same permutation for all channels. The one-sided test compares positive correlations and the group mean against the shuffled values. Apply Holm correction to the 32 individual tests. The initial 10,000-draw check is retained in `holm_10k` because several values were close to 0.05. [matched_sets.csv](results/matched_sets.csv) has the selected group in row zero and 1,000 random groups with the same channel counts per layer. These groups control for layer composition.
- **Directions** use the two development track matrices X and Y after removing a shared mean. Compute the eight leading eigenvectors of XᵀY + YᵀX. The PCA baseline uses XᵀX + YᵀY. Both are solved in the span of the 40 tracks. Apply the same frozen transform to both sides of retrieval. The [direction tests](results/direction_correlations.csv) evaluate track correlations for all 32 directions across the two layer choices and two fits, with a separate Holm correction. [Recall intervals](results/directions.csv) are 95% percentile bootstrap intervals over 10,000 draws of 60 song pairs, keeping directions and excerpts together. All sampling uses seed 42.

## Acoustic checks

The exploratory [recording analysis](results/acoustics.csv) fits least squares on development recordings only. Predict each coordinate and the leading directions from recording duration, RMS level in dB, the 90th minus 10th percentile of frame power in dB, and zero-crossing rate. Audio statistics use complete 10 s windows and 50 ms frames. Evaluate cross-version Spearman correlation on residuals for the 60 test pairs. The remaining columns correlate raw features with individual descriptors across all 120 test recordings. This is a sensitivity check with correlated descriptors. It cannot identify a causal effect. The direction tests use 10,000 permutations for the separate family of 32 directions.

## Synthetic controls

Each of 128 trials renders eight combinations of two pitch orders, two onset patterns and two timbres. The second order shuffles the interior notes, preserving both endpoints and the pitch histogram. Each tone lasts 280 ms, with fixed energy in a 500 ms slot. The second pattern delays nine interior notes by 160 ms. Timbres use either a sine wave or a sum of four harmonics. Each factor has the same values on both sides of a match. The trial randomizes the base timbre and timing.

To match two pairs (a, b) and (c, d), compare direct and swapped assignments. A positive dot product of a−b with c−d favors the direct match. Vectors use cosine similarity after normalization. For a scalar, the sign measures whether its ordering is preserved. Ties score 0.5. A one-sided exact binomial test on non-ties uses 50% chance. Holm adjustment spans every synthetic task and feature in the table, including reference MERIT heads. The individual task CSV files contain trial-level scores. No synthetic labels enter model selection.

Passing the pitch-order test only demonstrates sensitivity under these controlled changes. Temporal averaging, synthetic sounds and the lack of aligned real melody annotations limit attribution to a musical concept.
