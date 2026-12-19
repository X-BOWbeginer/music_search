# Experiment 7 · Transfer to a small SHS100K sample

[Chinese report](report.md) · [Sample manifest](results/tracks.csv) · [Metrics](results/metrics.csv) · [Explorer](../results/benchmark.html#experiment7)

## Data and limits

Use the public [SHS100K-A2A corpus](https://huggingface.co/datasets/Wissam42/SHS100K-A2A/tree/c03fd2822b509053a25b42b8cbdbd582e683e736) and the [SHS100K metadata list](https://github.com/NovaFrost/SHS100K/tree/afabd073ebb71b4e0f75a70c2d44beb4888ccb26). The test corpus contains 2,404 versions across 116 work IDs. This is a custom transfer experiment with one target per query. Its metrics are specific to the sample and candidate construction.

The source reader uses HTTP ranges against the pinned Parquet revision. It fetches footers, relevance labels and small page headers. The relevance file gives the ordered IDs. The reader checks row-group minima and maxima against that order and verifies each selected audio filename against the original video ID. It reads only selected M4A payloads from the corpus, skipping the duplicate queries split. It rejects unbounded responses, files over 32 MB and transfers beyond a cumulative 1.8 GB budget. The local transfer log counts data payloads and conservatively charges a range before reading. It excludes package downloads and HTTP overhead.

The sampling unit is a work ID. Remove a group from query eligibility if any member title equals a Covers80 title after lowercasing and stripping characters outside ASCII letters and digits. All 50 remaining groups contribute two recordings each. Ten extra groups matching only the Covers80 test partition provide distractors. Avoid the ambiguous title America in this pool. Shuffle with seed 42, require distinct artist strings, video IDs and waveform hashes, 60–600 seconds and usable crops in three regions. Validate both directions against the published relevance labels. Title matching cannot exclude undocumented aliases or errors in the source labels.

## Reproduction

Use the existing [project setup](../README.md) and the fitted development moments from [experiment 5](../frame_processing/README.md). Run in PowerShell from the project root. The optional packages are isolated by uv.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:CUDA_PATH = "$PWD/.venv/Lib/site-packages/torch"
$env:PATH = "$env:CUDA_PATH/lib;$env:PATH"
function Invoke-ShsExperiment {
    uv run --no-sync --with pyarrow==19.0.1 --with av==16.1.0 --with cupy-cuda12x==13.6.0 python -u @args
    if ($LASTEXITCODE -ne 0) { throw "Experiment command failed" }
}
Invoke-ShsExperiment -m shs_transfer.source
Invoke-ShsExperiment -m shs_transfer.sample
Invoke-ShsExperiment -m shs_transfer.encode
Invoke-ShsExperiment -m shs_transfer.benchmark
Invoke-ShsExperiment -m shs_transfer.evaluate
Invoke-ShsExperiment -m shs_transfer.plots
Invoke-ShsExperiment -m unittest -q
Invoke-ShsExperiment benchmark_summary.py
```

Selected audio is cached as 16 kHz mono FLAC under `data/shs_sample/audio`. Inference follows the same 24 kHz MERT input, five-second context and 5 Hz output as [experiment 6](../layer_scan/README.md). The original M4A files and the temporary feature tensors can be discarded after verification. With the FLACs, manifest and frozen moments in place, encoding and scoring can run offline. Use a fresh prediction directory if changing the sample, code or preprocessing. Allow about 13 GB of temporary free space during a fresh run.

## Evaluation

The separate [same-recording control](results/same_control.csv) checks the crop positions and retrieval pipeline for L9-z using 60 candidates from the same side. It is excluded from cross-version metrics.

The primary single-layer system is L9-z and the primary two-layer system is Early9+11-z, fixed by Covers80 development MRR. Early averages the two layer cosine matrices before DTW. All z variants reuse the original development means and population standard deviations. Every variant ends with frame L2 normalization. Score 50 works in both directions at three positions per recording for 5, 10 and 20 seconds against 60 candidates. Only these 50 works supply queries. No SHS moments, model updates or hyperparameter fitting are used.

[Per-query ranks](results/cross_ranks.csv) retain the same targets across 26 settings. [Hits by pair](results/hits_by_pair.csv) aggregate 18 queries per work. [Intervals](results/intervals.csv) resample complete works with replacement 10,000 times, using seed 42. Differences are left minus right and intervals are unadjusted. For metrics use seconds=0 for the full pool, −1 for 10/20 s, or a positive query duration. Cross-version time alignment lacks verified reference timestamps.
