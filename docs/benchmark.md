# SHS training and Covers80 evaluation

## Primary question

Can a learned similarity function rank an alternate performance above unrelated recordings more often than C-L9? Every query lasts exactly five seconds. A matched comparison changes only the transformation applied to the query and the fused reference frames. The encoder stays frozen and all methods use the same subsequence DTW scoring rule.

## Source separation

The [SHS100K-A2A corpus](https://huggingface.co/datasets/Wissam42/SHS100K-A2A/tree/c03fd2822b509053a25b42b8cbdbd582e683e736) supplies training audio. The loader verifies every ID and checks the complete set of relevance relationships against the work IDs. Its 2,404 recordings belong to 116 works. The corpus already contains the query recordings. We create five-second crops directly from the corpus.

We compare each performance title in the [SHS metadata](https://github.com/NovaFrost/SHS100K/tree/afabd073ebb71b4e0f75a70c2d44beb4888ccb26) with all Covers80 titles after lowercasing and removing non-alphanumeric ASCII separators. If a title matches, we exclude the entire SHS work from primary training, validation and calibration. This flags 66 work IDs. The remaining 50 contain 1,167 recordings before deduplication. We drop repeated video IDs, repeated audio payloads and tracks without usable excerpts. See [recording membership](../results/shs_split.csv). Title matching may miss aliases or exclude different compositions with the same title.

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

A fixed seed of 42 splits the 50 retained works into 40 training works and 10 validation works. At each of eight epochs the same validation queries search 50 candidates, one per work. Six independent gallery draws with five clips per held-out work give 300 validation queries. Only SHS validation MRR chooses the epoch and method, with R@1 breaking ties. Every method is then refit from scratch using its selected epoch count and all 50 eligible works. The [selection record](../models/selection.json) is written before Covers80 evaluation.

A separate fit trains the selected method on all eligible SHS works, including known title overlaps. It has its own normalization statistics and an identically calibrated frozen control. Its results diagnose the effect of changing the training pool and cannot be treated as performance on unseen works.

## Three evaluation tables

| Table | Works | Candidates | Queries | Normalization |
|---|---:|---:|---:|---|
| `covers80` · primary | 80 | 80 | 1,600 | Title-filtered SHS only |
| `legacy60` · regression | 60 | 60 | 360 | Original frozen Covers80 development statistics |
| `overlap80` · diagnostic | 80 | 80 | 1,600 | Full eligible SHS including overlapping titles |

In the primary and diagnostic tables we partition each of 160 recordings into ten equal time regions. Within each region, a seeded generator draws up to 128 candidate start samples and selects the first active clip. If a region lacks an active clip, we repartition that recording from its first to last active half-second bin and repeat. This avoids a silent query at the end of the Phil Collins recording of *Tomorrow Never Knows*. All crops must pass the activity rule. We store the exact [crop instructions](../assets/queries.csv).

Both directions are evaluated. Each query is encoded from its own waveform. The candidate set contains only recordings from the opposite side, with one designated correct version. The legacy comparison reuses [three historical crop locations](../assets/covers80.csv) and checks the frozen system against the [saved ranks](../assets/legacy_ranks.csv). Its learned variants apply the same SHS-trained transformations to the fixed historical calibration.

R@1, R@5 and R@10 measure the fraction of queries whose target appears within the cutoff. MRR averages the reciprocal of the target rank. Stable candidate order resolves ties. We estimate paired 95% percentile intervals with 10,000 bootstrap resamples of complete works. All directions and query positions for a work stay together. Intervals condition on the trained models and the fixed gallery. Alternatives beyond the preselected SHS winner are exploratory. Predicted playback intervals use a 200 ms time grid with an exclusive end. No timestamp labels are available for measuring cross-version localization.

## Verification

The [regression check](../results/benchmark.json) found zero changes in target rank or first-place identity across 360 historical C-L9 queries. An independent CPU implementation rebuilt fused references by timestamp, recomputed DTW for 5,760 query-recording pairs and [replayed 80 rankings](../results/audit.csv) across methods, tables and search directions. All sampled target ranks, first-place predictions and winning intervals matched. The maximum absolute difference in winning score was below 0.00000007. This verifies numerical agreement. The correctness of a cross-version playback interval still requires human annotations.
