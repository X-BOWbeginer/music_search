# Experiment 13 · Does a 0.5 s hop help C-L9?

[Metrics](results/metrics.csv) · [Paired changes](results/paired.csv) · [Index size and work](results/cost.csv) · [Energy reading](results/energy.csv)

**Keep the one-second hop for C-L9.** On both collections the half-second hop recovered slightly more covers in the top ten, while Recall@1 and MRR fell slightly. All paired 95% intervals included zero. The observed differences give little reason to double the number of windows encoded during indexing.

| Collection | Hop | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Covers80 | 1 s | 43.33% | 61.94% | 69.72% | 0.5212 |
| Covers80 | 0.5 s | 43.06% | 61.11% | 70.56% | 0.5190 |
| SHS | 1 s | 17.67% | 32.33% | 42.33% | 0.2634 |
| SHS | 0.5 s | 17.00% | 32.33% | 42.67% | 0.2610 |

Among the [360 Covers80 queries](results/Covers80_predictions.csv), two gained first place and three lost it. Four entered the top ten and one left. Among the [300 SHS queries](results/SHS_predictions.csv), one gained first place and three lost it. Two entered the top ten and one left. The paired intervals use 5,000 bootstrap samples of complete works, keeping both directions and all three excerpts together. The result does not establish equivalence.

## Storage and energy

Each deployed configuration uses exactly 296,766 frames across the 240 recordings. That is 1,215,553,536 bytes of float32 vectors, or 1.13 GiB, before file headers. Keeping the new experimental index alongside the old caches uses an additional 1.13 GiB on disk. Online query encoding, matrix dimensions and DTW count are unchanged. Online energy was not measured.

From scratch, the reference encoder processes 118,797 windows at 0.5 s versus 59,447 at 1 s. This run reused the integer starts. Computing the 59,350 new windows and writing the fused index took 480.02 seconds. The RTX 4060 Ti energy counter advanced by 17.87 Wh over this interval. This measures the entire GPU board including concurrent activity during the incremental build. It excludes the earlier cached encoding, CPU, storage and retrieval. A full-build energy ratio cannot be inferred from this reading.

The [sample-level alignment check](results/alignment.csv) rebuilt twelve vectors with the full float32 model on CPU. Minimum cosine agreement exceeded 0.99999. All 36 sampled CPU DTW intervals matched the GPU output with a maximum score difference under 0.00000004.

## What changed

The only new configuration is a 0.5 s reference hop. The one-second reference results come from method C with five origins in [experiment 11](../experiment11/report.md). Its cached vectors supply all integer-second starts here. Reuse the same five-second query tensors, original Covers80 development statistics, layer 9 of MERT-330M, and subsequence DTW against 60 opposite-side candidates. Every query has one relevant cover. Both directions and three regions per recording contribute 360 Covers80 queries and 300 SHS queries.

The 0.5 s hop determines where five-second encoding windows begin. The final index still has one 1,024-dimensional vector every 200 ms. The previous ten-origin sweep used alternating 0.4 s and 0.6 s gaps after rounding to whole output frames. Here, window starts are exactly 12,000 samples apart at 24 kHz.

## Time alignment

An exact half-second spans 2.5 index frames. For the additional streams starting at 0.5, 1.5, 2.5, 3.5 and 4.5 s, concatenate each stream's native 75 Hz outputs before pooling. The first full 200 ms bin starts 100 ms into each additional stream. For example, the first complete bin for the 0.5 s stream runs from 0.6 to 0.8 s. It covers native frames 7 through 22 with half weights on the two endpoints and unit weights on the 14 interior frames. This gives the same total weight as 15 native frames.

Standardize each pooled frame with the original per-coordinate mean and standard deviation, then normalize to unit length. At each timestamp, take the uniform mean over streams that cover the complete bin and normalize again. Store only that fused vector. Near the recording start, fewer streams are available. Final windows use the existing right-padding convention and the index ends at the last complete bin.

## Reproduce

Use the local uv environment, the frozen MERT checkpoint and the existing experiment 8 and 11 caches. The [encoder](encode.py) resumes by track. The optional [meter](meter.py) wraps it to read the NVIDIA board energy counter on Windows. For an unmetered run use `experiment13.encode` in place of `experiment13.meter`. A complete energy reading requires starting with an empty experiment 13 index cache. The previous one-second baseline is read from disk.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:CUDA_PATH="$PWD/.venv/Lib/site-packages/torch"
$env:PATH="$env:CUDA_PATH/lib;$env:PATH"
uv run --no-sync python -m experiment13.meter
uv run --no-sync python -m experiment13.check
uv run --no-sync --with cupy-cuda12x==13.6.0 python -m experiment13.benchmark
```
