# Five-second music search on Covers80

Each of the [1,600 queries](../../assets/queries.csv) is a five-second excerpt from one recording. The system searches 80 recordings, one per work. The other performance of the same work is the only correct answer. The benchmark reads the MP3s with FFmpeg and uses the models and DuckDB index in the [data bundle](../../README.md#data-layout).

| Metric | Hits | Result |
|---|---:|---:|
| R@1 | 927 | 57.9375% |
| R@5 | 1,094 | 68.3750% |
| R@10 | 1,197 | 74.8125% |
| MRR | — | 0.634591 |

The [per-query results](rankings.csv) include the winning recording, the correct recording's rank and the suggested playback interval. Covers80 labels identify the work, so these scores measure retrieval accuracy. The playback intervals have no reference annotations.

## Reproduce the results

Follow the [benchmark instructions](../../README.md#4-run-the-covers80-benchmark). The [metrics file](metrics.json) lists the settings and SHA-256 checksums of the models, index and rankings.

The index contains 600,658 frames. Each frame uses 512 bytes for the INT4 codes and 32 bytes for FP16 scales. The vectors occupy 311.6 MiB of GPU memory. The DuckDB file occupies 314.0 MiB on disk.

## Training

The [SHS100K-A2A subset](../../assets/shs_split.csv) contains 2,400 recordings of 116 works. Some titles may overlap with Covers80. Of 115,356 five-second blocks, 112,975 met the activity threshold. We estimated the mean and standard deviation of each coordinate over 8,651,700 frames.

The [training run](training.csv) used seed 42 and seven epochs. The dense linear transformation started at the identity matrix. MERT stayed frozen. Each query and reference passes through the learned transformation and L2 normalization before INT4 quantization.
