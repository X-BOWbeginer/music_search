# Five-second music search with Pooling 5 and INT4

The web checkpoint ranked the correct recording first for **920 of 1,600 queries**. The gallery is built from the 160 original Covers80 recordings. Each query searches 80 recordings from the opposite side of the catalog. See the [per-query results](rankings.csv), [metrics and checksums](metrics.json), [training log](training.csv) and [reproduction steps](../../README.md#4-run-the-covers80-benchmark).

The checksums in `metrics.json` describe the original benchmark files. The [release bundle](../../README.md#data-layout) stores both models under `data/models/`. Updating the audio directory stored in DuckDB changed the database checksum and size. Before the FFmpeg migration, replaying all 1,600 queries from the extracted bundle reproduced `rankings.csv` byte for byte.

With the same models, bundled index and query offsets, FFmpeg decoding and resampling yielded 927 first-place hits (57.9375%), 1,197 top-ten hits (74.8125%) and an MRR of 0.634591. The top result changed for 52 queries. The files and comparison below preserve the original experiment.

## Comparison

Both C++ runs fit Dense on the full local SHS subset with seed 42. The earlier results come from [archived predictions](../native/refit_all.csv). They are used only for comparison.

| Run | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| Earlier, 25 frames and FP32 index | 52.875% | 64.875% | 71.000% | 0.592592 |
| Current, 75 frames and INT4 index | 57.500% | 68.500% | 74.9375% | 0.633574 |
| Additional hits | 74 | 58 | 63 | — |

The new run improved the top-one hit count on 44 works, tied on 26 and lost on 10. In 10,000 paired bootstrap samples of 80 works, keeping the 20 queries per work together, the central 95% intervals for the differences were 3.00 to 6.31 percentage points for R@1, 2.19 to 5.81 for R@10 and 0.0272 to 0.0556 for MRR. These intervals describe variation across works with fixed checkpoints. They do not measure variation across training seeds.

Time resolution, feature extraction, quantization and arithmetic changed together. This comparison measures their combined effect. The full subset permits title overlap with Covers80. Song identity provides no ground truth for the playback interval.

## Storage and runtime

| Resource | Earlier | Current | Reduction |
|---|---:|---:|---:|
| Packed or floating gallery payload | 781.9 MiB | 311.6 MiB | 60.15% |
| Closed seed DuckDB file | 678.5 MiB | 313.8 MiB | 53.76% |

There are 600,658 frames in the new gallery. Each frame contains 512 bytes of codes and 32 bytes of FP16 scales. The earlier gallery had 200,163 frames of 4,096 bytes each. The web service reported exactly 326,757,952 bytes of resident gallery vectors. Model weights, input audio, working copies and temporary allocations are separate.

| Stage on the RTX 4060 Ti (8 GiB) | Wall time |
|---|---:|
| Extract full SHS subset from Parquet | 21 min 51 s |
| Fit statistics, quantize and verify training inputs | 1 min 02 s |
| Load, train seven epochs and save the model | 1 min 24 s |
| Extract Covers80 reference windows and queries | 7 min 46 s |
| Build the DuckDB seed | 1 min 10 s |
| Evaluate from cached queries | 11 s |
| Evaluate directly from original MP3s | 39 s |

The two evaluation paths produced byte-identical CSVs, including scores and intervals. Timings are single runs under WSL 2 with Docker. Some preprocessing overlapped other work.

## Data and arithmetic

- The [split manifest](../../assets/shs_split.csv) supplied 2,400 recordings of 116 works. The 52 local Parquet shards were mounted read-only. The SHA-256 of the frozen MERT L9 source export was `afb783a9691f6151d5c5bd4f10d1ab4327ce3f875a6596c89327ddfe6d9487ba`. The conversion changed the pooling shape and output metadata.
- The importer decoded all recordings again at 24 kHz mono. Of 115,356 five-second blocks, 112,975 met the activity criterion. We fitted 1,024 means and standard deviations on all 8,651,700 frames. Every INT4 training file was read back and compared before its intermediate FP16 copy was released. The packed training files occupy 4.39 GiB.
- Dense started at the identity and ran 132 updates per epoch, with 24 works per batch and five hard negatives per query. FP16 mixed-precision matrix products use FP32 accumulation. The optimizer keeps FP32 master weights and moments. DTW accumulates in FP64. No fitted model, normalization statistics, index or audio features were imported from prior runs.
- The query and the merged reference both pass through Dense and L2 normalization before quantization. The runtime restores unit length on unpacking. All gallery codes remain on the device. A reusable 32 MiB buffer supplies FP16 operands for similarity computation.
- All 26 native tests and eight browser tests passed. The browser used a temporary working library and a simulated microphone for the recording test.
