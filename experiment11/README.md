# Experiment 11 · Multiple time origins for five-second queries

[Findings](report.md) · [Retrieval metrics](results/metrics.csv) · [Earlier systems](results/previous.csv) · [Paired comparisons](results/paired.csv) · [Localization](results/localization.csv)

## Protocol

The question is whether encoding a reference recording from several time origins helps recover a different performance of a five-second excerpt. The primary condition uses the proposed five integer offsets. The remaining counts measure sensitivity to how densely the recording is sampled.

Each query uses a single independent five-second crop from experiment 8. The model is frozen MERT-v1-330M, layer 9, with 1,024 coordinates and 25 frames per query. Average 15 consecutive model outputs per frame. Use the same per-coordinate mean and standard deviation from the 40 Covers80 development recordings on both sides, then L2-normalize each frame. The zero-offset reference and all query features are reused from experiment 8.

Each query competes against 60 recordings, including exactly one other performance of the same work. Search in both directions at three fixed positions. Covers80 contributes 60 held-out works and 360 queries. The SHS100K sample contributes 50 query works and 300 queries, with ten additional distractor works in each gallery. No new audio, labels or fitted parameters are required.

## Reference construction

At five frames per second the offsets are integer frame indices `floor(25 i / K)` for `0 <= i < K`.

| K | Origins in seconds |
|---:|---|
| 1 | 0 |
| 2 | 0, 2.4 |
| 5 | 0, 1, 2, 3, 4 |
| 10 | 0, 0.4, 1, 1.4, 2, 2.4, 3, 3.4, 4, 4.4 |
| 25 | 0 through 4.8, every 0.2 |

For example, the 1 s stream starts windows at 1, 6, 11 and 16 s. Resample the track once to 24 kHz. Give every five-second block 80 extra samples of convolutional support, following experiment 8. Pad the last partial block on the right and discard padded frames. A stream starting at frame p contributes only from p onward. Its frame j belongs at absolute frame p + j. The zero-offset stream covers the full timeline.

Run the existing slope-constrained subsequence DTW on the continuous sequence of frames. Paths may span encoding boundaries. Rank songs by descending score with a stable sort. The query is identical in all conditions.

| Method | Combination rule | Online work per song |
|---|---|---|
| A | Compute a DTW score for each complete stream. Keep that song's highest score and its interval. | K cosine matrices and K DTWs |
| B | At each query frame and absolute reference frame, keep the largest available cosine. Align this matrix. | K cosine matrices and one DTW |
| C | Sum the normalized reference vectors at each absolute time, then L2-normalize the sum. This is equivalent to normalizing their mean. | One cosine matrix and one DTW |
| D | As in C, weight frame j within a block by its distance from the nearer edge, `min(j + 0.5, 24.5 - j)` for j from 0 to 24. | One cosine matrix and one DTW |

C and D can be precomputed. The benchmark retains the individual raw streams under `data/experiment11` so they can be reused across methods. The [storage table](results/storage.csv) counts the float32 vectors needed by a deployed system across both directions. It excludes query caches, temporary streams, scores and metadata.

## Reading the outputs

- `results/{dataset}_{K}.csv` gives each retrieval result. Use task `cross` for the main benchmark and `same` for the separate same-recording control. Intervals are in seconds and exclude the final endpoint. Cross-version times are predictions. The datasets do not supply corresponding passage labels across performances.
- The [same-recording control](results/localization.csv) counts a joint hit when the winning recording is correct and the absolute start error is at most one second. Median errors use correct top-one recordings. [Boundary agreement](results/same_audio.csv) compares the best-scoring stream on the known source recording with the nearest five-second window boundary.
- [Single origins](results/single_offsets.csv) search each time origin alone. [Score diagnostics](results/diagnostics.csv) compare the correct version, highest-scoring incorrect candidate and their difference with K = 1.
- [Paired intervals](results/paired.csv) use 5,000 resamples of works within a dataset, preserving both directions and all three locations. Changes are fractions for recalls and absolute differences for MRR. Multiply recall changes by 100 for percentage points. Gained and lost count queries. Intervals are exploratory and unadjusted for testing multiple settings.
- In paired results, L9 is the rerun of the experiment 8 baseline. L9-z refers to the archived layer sweep, which can differ slightly in numerical precision. L9-10s uses a 10 s reference window with a 5 s query, L9-fusion averages 5 s and 10 s reference scores, and L9-SHS-fit uses statistics from 20 SHS distractor recordings. A-5, A-10 and C-5 are within-experiment comparisons with the indicated number of origins. Historical leaders were identified by inspecting test results.
- The [baseline audit](results/replication.csv) checks every query against experiment 8. The [path checks](results/checks.csv) independently construct the aligned matrices on CPU and compare scores and endpoints with GPU outputs.

## Reproduce

Use the existing uv environment and local experiment 5, 6, 7, 8 and 10 artifacts from the project root. The encoder resumes by recording and offset. Use a fresh cache when changing inputs or inference settings.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:CUDA_PATH="$PWD/.venv/Lib/site-packages/torch"
$env:PATH="$env:CUDA_PATH/lib;$env:PATH"
$env:PYTORCH_CUDA_ALLOC_CONF='backend:cudaMallocAsync'
uv run --no-sync python -u -m experiment11.encode
uv run --no-sync --with cupy-cuda12x==13.6.0 python -u -m experiment11.benchmark
uv run --no-sync python -m experiment11.evaluate
uv run --no-sync python -m experiment11.offsets
uv run --no-sync python -m experiment11.check --audio
uv run --no-sync --with cupy-cuda12x==13.6.0 python -u -m experiment11.latency
uv run --no-sync python -m experiment11.plot
```

The latency test uses one direction on each collection with all 60 candidates in GPU memory. Warm up ten times and search each eligible query separately. Include cosine scores, DTW and transfer of the ranked list to the host. Exclude loading the index, preprocessing, encoding, and offline vector fusion. Measure after the feature extraction and benchmark jobs finish. The script checks all target ranks against the batch run.
