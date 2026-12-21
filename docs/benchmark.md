# SHS training and Covers80 evaluation

This document describes the earlier 25-frame experiments. For the 75-frame INT4 model, see the [current benchmark](../results/pool5_int4/README.md).

## Primary question

Can a learned similarity function rank an alternate performance above unrelated recordings more often than C-L9? Each query in the primary benchmark lasts exactly five seconds. A matched comparison changes only the transformation applied to the query and the fused reference frames. The MERT encoder stays frozen and all MERT variants use the same subsequence DTW scoring rule. A separate [CoverHunter comparison](#coverhunter-comparison) evaluates complete retrieval systems.

## Source separation

The [SHS100K-A2A corpus](https://huggingface.co/datasets/Wissam42/SHS100K-A2A/tree/c03fd2822b509053a25b42b8cbdbd582e683e736) supplies training audio. The loader verifies every ID and checks the complete set of relevance relationships against the work IDs. Its 2,404 recordings belong to 116 works. The corpus already contains the query recordings. We create five-second crops directly from the corpus.

We compare each performance title in the [SHS metadata](https://github.com/NovaFrost/SHS100K/tree/afabd073ebb71b4e0f75a70c2d44beb4888ccb26) with all Covers80 titles after lowercasing and removing non-alphanumeric ASCII separators. If a title matches, we exclude the entire SHS work from primary training, validation and calibration. This flags 66 work IDs. The remaining 50 contain 1,167 recordings before deduplication. We drop repeated video IDs, repeated audio payloads and tracks without usable excerpts. See [recording membership](../assets/shs_split.csv). Title matching may miss aliases or exclude different compositions with the same title.

Across the full corpus, three repeated video IDs and one recording without an active five-second crop were excluded. The resulting pools are as follows.

| Pool | Work IDs | Recordings | Eligible five-second crops |
|---|---:|---:|---:|
| Fit during selection | 40 | 972 | 46,818 |
| SHS validation | 10 | 193 | 8,802 |
| Primary refit on both groups | 50 | 1,165 | 55,620 |
| Additional works with matching titles | 66 | 1,235 | 57,355 |
| Diagnostic refit on all eligible works | 116 | 2,400 | 112,975 |

The original SHS release calls its partition test. Here it is a source of training data. All reported retrieval tests use [Covers80](https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/). Earlier project work used Covers80 to design the retrieval pipeline, so this benchmark is a transfer experiment with an existing collection. It cannot establish performance on a previously untouched collection.

## Learning a frame metric

Each SHS recording is decoded to 24 kHz mono audio. MERT processes separate five-second blocks. After averaging groups of 15 consecutive outputs, each complete block contributes 25 ordered layer-9 vectors. We keep raw frame caches in float16 and compute the per-coordinate mean and standard deviation from training frames with double-precision accumulation. A query block needs at least eight active half-second bins out of ten, each with RMS above 0.003.

Training uses non-overlapping blocks to cover the full corpus at lower encoding cost. A reference concatenates all complete blocks of another recording of the work. Retrieval uses method C with a one-second hop for every Covers80 system. This creates a difference in reference context between training and deployment. Training labels give song identity only. A five-second passage may be absent in the positive performance.

A batch contains 24 distinct works, one excerpt per work and a different performance as the positive. The sampler prefers a different artist when available. It covers each eligible source recording in each epoch and resamples to complete work-distinct batches. Every update finds fresh DTW paths. During backpropagation we hold those path choices fixed and differentiate the cosine scores of the visited frame pairs.

| Model | Parameters | Ranking loss |
|---|---|---|
| C-L9 | Frozen unit weights | None |
| Triplet | 1,024 positive gains | Hinge loss with margin 0.1 against the highest-scoring wrong song |
| Contrastive | 1,024 positive gains | Softmax cross-entropy over the positive and five hardest negatives at temperature 0.05 |
| Residual | 1,024 gains and two rank-32 factors | The same six-way contrastive loss |

For standardized unit-length frames $x$, a learned model computes $f(x)=\operatorname{normalize}(xW)$. The diagonal model uses $W=\operatorname{diag}(\exp(\theta))$. The residual variant adds $UV$ with $U$ of shape $1024\times32$ and $V$ of shape $32\times1024$. All models start at the identity. Gains act on each query frame and on the final reference frame after fusion. The optimizer is Adam with learning rate 0.008 for log gains and 0.0005 for the factors. The penalty is 0.01 times the mean squared log gain.

## Selection before testing

A fixed seed of 42 splits the 50 retained works into 40 training works and 10 validation works. At each of eight epochs the same validation queries search 50 candidates, one per work. Six independent gallery draws with five clips per held-out work give 300 validation queries. Only SHS validation MRR chooses the epoch and method, with R@1 breaking ties. Every method is then refit from scratch using its selected epoch count and all 50 eligible works. The [selection record](../results/selection.json) is written before Covers80 evaluation.

A separate fit trains the selected method on all eligible SHS works, including known title overlaps. It has its own normalization statistics and an identically calibrated frozen control. Its results diagnose the effect of changing the training pool and cannot be treated as performance on unseen works.

## Three evaluation tables

| Table | Works | Candidates | Queries | Normalization |
|---|---:|---:|---:|---|
| `covers80` · primary | 80 | 80 | 1,600 | Title-filtered SHS only |
| `legacy60` · historical comparison | 60 | 60 | 360 | Original frozen Covers80 development statistics |
| `overlap80` · diagnostic | 80 | 80 | 1,600 | Full eligible SHS including overlapping titles |

In the primary and diagnostic tables we partition each of 160 recordings into ten equal time regions. Within each region, a seeded generator draws up to 128 candidate start samples and selects the first active clip. If a region lacks an active clip, we repartition that recording from its first to last active half-second bin and repeat. This avoids a silent query at the end of the Phil Collins recording of *Tomorrow Never Knows*. All crops must pass the activity rule. We store the exact [crop instructions](../assets/queries.csv).

Both directions are evaluated. Each query is encoded from its own waveform. The candidate set contains only recordings from the opposite side, with one designated correct version. The legacy comparison reuses [three historical crop locations](../assets/covers80.csv) and checks the frozen system against the [saved ranks](../assets/legacy_ranks.csv). Its learned variants apply the same SHS-trained transformations to the fixed historical calibration.

R@1, R@5 and R@10 measure the fraction of queries whose target appears within the cutoff. MRR averages the reciprocal of the target rank. Stable candidate order resolves ties. We estimate paired 95% percentile intervals with 10,000 bootstrap resamples of complete works. All directions and query positions for a work stay together. Intervals condition on the trained models and the fixed gallery. Alternatives beyond the preselected SHS winner are exploratory. Predicted playback intervals use a 200 ms time grid with an exclusive end. No timestamp labels are available for measuring cross-version localization.

## Verification

The [historical comparison](../results/benchmark.json) found zero changes in target rank or first-place identity across 360 historical C-L9 queries. An independent CPU implementation rebuilt fused references by timestamp, recomputed DTW for 5,760 query-recording pairs and [replayed 80 rankings](../results/audit.csv) across methods, tables and search directions. All sampled target ranks, first-place predictions and winning intervals matched. The maximum absolute difference in winning score was below 0.00000007. This verifies numerical agreement. The correctness of a cross-version playback interval still requires human annotations.

## Residual rank study

This follow-up keeps the initial single-seed runs above intact. It uses the same five-second queries, reference fusion, encoder, DTW, SHS splits and loss as the original contrastive comparison. Every rank shares the same sampled audio batch for a given seed and update. The models have independent parameters, optimizer states and alignment paths.

* Rank 0 trains the 1,024 diagonal gains alone. C-L9 keeps all gains fixed at one.
* Ranks 4, 8, 16, 32, 64, 128, 256 and 512 train the gains plus two factors with a total of 1,024 + 2,048r parameters. The rank limit applies to the correction. Every output frame still has 1,024 coordinates.
* Dense directly trains all 1,048,576 entries of a square matrix initialized to the identity. It uses the same Adam learning rate of 0.0005 as the factors. This model has no log gains, so the log-gain penalty does not apply. The dense comparison changes the parameterization as well as the rank constraint.

### Shared selection

Seeds 42, 123 and 2026 vary the initialization and the training samples. Each seed uses a fixed set of 40 training and ten validation works and the same 300 validation queries. For each variant we average SHS validation MRR across the three seeds at each of eight epochs. We choose one epoch per variant using this mean, then mean R@1 and then the earlier epoch. We use the same validation criterion to choose a single variant for both benchmarks. The [selection record](../results/rank_study/selection.json) precedes both sets of refits.

### Two Covers80 benchmarks

| Table | SHS refit and calibration | Fixed test |
|---|---|---|
| [Filtered](../results/rank_study/filtered.csv) | 1,165 recordings from 50 work IDs after title filtering | 1,600 queries against 80 candidates each |
| [All](../results/rank_study/all.csv) | 2,400 eligible recordings from 116 work IDs including title matches | The same 1,600 queries and galleries |

Each variant starts from scratch with its chosen epoch count in both pools. The larger pool has more updates per epoch. Both pools have their own frozen C-L9 control with the same calibration used by their learned models. We report the mean and sample standard deviation of three [individual runs](../results/rank_study/by_seed.csv). C-L9 is deterministic and has a single score. Reported values average metrics across seeds. A deployed model uses seed 42, fixed in advance.

The [paired comparisons](../results/rank_study/paired.csv) average differences across seeds for each work and bootstrap whole works 10,000 times. They show the difference from the matched frozen control, from rank 32, and between training pools. The between-pool calculation also splits Covers80 by title match. The 66 flagged SHS work IDs correspond to 62 Covers80 titles, leaving 18 without a match. These comparisons describe a simultaneous change in training material, calibration and number of optimizer updates. They cannot isolate a causal effect of title overlap. The intervals condition on the three seeds and the fixed gallery. Only the SHS selection is the primary model. Other comparisons are exploratory.

## Training set size and optimization

The scaling study starts with the same 50 title-filtered SHS works as the rank study. We reserve ten for validation. For each of seeds 42, 123 and 2026, we permute the remaining 40 once. The first 24, 28, 32, 36 and 40 entries give five [nested training sets](../results/scaling/subsets.csv). Each work brings all of its eligible recordings. The per-seed normalizer uses only the first 24 works and stays fixed across sizes. The three seeds therefore test different subset orders, calibrations and sampling sequences.

Every run starts with the same identity matrix and uses the existing Dense loss and optimizer. Each of 30 epochs contains 99 updates of 24 distinct works, giving 2,970 updates per run. We draw fresh random priorities for all 40 works and take the 24 lowest among the eligible prefix. Shared works at the same step use the same random draws for source, crop and positive. Each work is equally likely to appear within a size. Increasing the pool lets the model see more works and more recordings while reducing repetitions of individual works. This design cannot separate the effects of additional works and additional performances per work.

Each epoch records training loss, mean minibatch gradient norm, change from the previous matrix relative to its norm, distance from the identity relative to its norm, and validation loss, R@1, R@10 and MRR. The two weight measures use Frobenius norms. Training and validation use the hardest five negatives out of 23 and 49 respectively. Compare loss trends within each split. Validation uses the same 300 queries and fixed gallery draws as the rank study. Only the ten query works are held out. Some distractors belong to the training pool.

We use two fixed checkpoints for the transfer comparison. Epoch 7 follows the earlier SHS decision for Dense and epoch 30 measures the effect of prolonged training. Each checkpoint searches the same 1,600 Covers80 queries with method C. The 40-work run differs from the 50-work refit in the rank study in training set, calibration and sampling. Earlier experiments influenced the pipeline, so Covers80 remains a transfer check on a familiar collection.

We evaluate the change from 24 to 40 works at fixed update counts, plus smaller increments and the change from epoch 7 to 30. For each query work we average the paired differences over its excerpts and the three seeds. Paired 95% percentile intervals resample works with replacement 10,000 times, retaining the original gallery and training runs. SHS has only ten validation works and Covers80 has 80. Neither interval estimates uncertainty over new training sets. Comparisons beyond the main 24-to-40 contrast at epoch 7 are exploratory.

## CoverHunter comparison

We use the [published implementation and pretrained generator](https://github.com/Liu-Feng-deeplearning/CoverHunter/tree/8ab82d040f779195ff652afbc624aa3fce2ea6b0#evaluation) at revision `8ab82d04` and checkpoint `g_00000040`. The authors report SHS100K training with Covers80 excluded. We did not independently reconstruct their training set. All CoverHunter weights stay frozen.

For each [query timestamp](../assets/queries.csv), the input is the same 80,000 mono samples at 16 kHz used before MERT resampling. Each crop is independently peak-normalized and transformed by the published PyCqt code at a 40 ms hop. The index builder also transforms each complete reference. The model uses 96 frequency bins, averages consecutive non-overlapping triples of frames and outputs one 128-dimensional vector per block. We normalize each vector to unit length and rank recordings by the maximum cosine over query and reference block pairs.

The published configuration uses 135-second blocks with a 135-second hop. It always retains the first block, pads short inputs at −100 dB and retains subsequent blocks only when their end falls strictly before the recording ends. That yields 225 reference blocks covering 75.74% of the combined duration. The local variants use every 125-frame reference window on a 25-frame hop plus the last valid window, giving 39,482 windows. Each window uses the full recording's CQT with the window maximum shifted to 0 dB. Only the gallery can use surrounding waveform context.

| Mode | Query input | Reference input |
|---|---|---|
| `padded` | 125 frames plus 3,250 padding frames | Published blocks |
| `repeat` | Repeat 125 frames 27 times | Published blocks |
| `direct` | 125 frames, leaving 41 complete triples | Published blocks |
| `local` | Same as direct | Five-second windows with 41 complete triples |
| `local-repeat` | Same as repeat | Each five-second window repeated 27 times |

The last four modes are our exploratory adaptations. Repetition happens before averaging triples. All five modes use identical galleries, target labels, ties and metrics. The extra `whole` check uses the published block rule for both sides and one query per recording. We exclude it from the five-second comparison. We evaluate recording retrieval only. A winning block does not establish a correct time alignment.

The benchmark checks each timestamp against the manifest and cached MERT inputs. It checks reference starts against the upstream cutter and compares the score matrices and first choices for every search using the published reference blocks against the upstream scorer. It also checks the target rank and winner of each replayed MERT run against the [rank study](../results/rank_study/rankings.csv.gz). The [paired intervals](../results/coverhunter/paired.csv) subtract CoverHunter from the mean of the three title-filtered Dense runs, average the 20 queries within each work and resample 80 works with replacement 10,000 times. These intervals condition on the training runs and galleries. They are descriptive for the best of several configurations selected on Covers80.
