# Five-second cover song retrieval

Find another performance of a song from five seconds of audio. The Linux implementation uses C++17, CUDA and ONNX Runtime. Audio decoding, MERT layer 9 inference, index construction, Dense training, matching and evaluation run without a Python interpreter.

[Project report](docs/final_report.md) · [Protocol](docs/benchmark.md) · [Native comparison](results/native/README.md) · [Three-seed study](results/rank_study/ranks.png)

## Search in WSL

The migrated Ubuntu 22.04 checkout contains the model, local data, compiled binaries and a ready-to-use title-filtered Dense index. Run commands from the Linux project root. The example uses the first query from the benchmark manifest.

```bash
cd ~/web_search_engine/final
./build/music-search search \
  "data/audio/coversongs/covers32k/A_Whiter_Shade_Of_Pale/annie_lennox+Medusa+03-A_Whiter_Shade_Of_Pale.mp3" \
  --start 2.3805625 --top 5
```

The first hit should be `00_1`, at 2.4–7.4 seconds. Interactive search includes all 160 recordings, including the recording used as the query. The benchmark excludes that side of the collection. The reported interval identifies the best alignment on a 0.2-second grid. Covers80 provides no ground truth for the interval.

Pass one or more files to share the loaded model and GPU index. Each must contain at least five seconds after the chosen start time. To index your own MP3, WAV, FLAC or Ogg recordings, give the new index its own path.

```bash
./build/music-search build --folder ~/Music --index data/native/mine.idx
./build/music-search search query.wav --start 0 --top 10 --index data/native/mine.idx
```

## Build and test

Use an NVIDIA GPU. This checkout was tested with an RTX 4060 Ti, CMake, Ninja, GCC 12, CUDA 12.8, cuBLAS, cuDNN 9, ONNX Runtime GPU 1.22.0, libsndfile with MP3 support, libsoxr and libarchive. Set the CUDA architecture to match your GPU.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

The local installations live under `~/.local/opt/`. CMake looks for `cuda-12.8.1`, `onnxruntime-linux-x64-gpu-1.22.0` and `music-search` there. Other machines can set `CMAKE_CUDA_COMPILER`, `ONNXRUNTIME_ROOT` and `MUSIC_DEPS` with CMake's `-D` option. The last directory contains native headers and libraries under `include/` and `lib/`. The build embeds these paths for the CUDA provider.

The local `data/` directory is outside Git. Copy it separately when moving to another machine. Raw audio encoding requires `data/onnx/mert-l9.onnx`. This fixed-shape export of MERT-v1-330M accepts 120,080 mono samples at 24 kHz and produces 25 vectors of 1,024 values. It includes the first nine transformer layers and temporal reduction. Its SHA-256 is `afb783a9691f6151d5c5bd4f10d1ab4327ce3f875a6596c89327ddfe6d9487ba`.

## Rebuild and evaluate

```bash
./build/music-search build
./build/music-search benchmark --output build/filtered.csv
./build/music-search build --method rank_all
./build/music-search benchmark --index data/native/rank_all.idx --output build/all.csv
bash scripts/check-native.sh --all-seeds
```

The default build uses the original `data/covers/` feature cache. Each reference gets five-second windows at one-second intervals. The system standardizes and normalizes each view, sums coincident frames, normalizes again, and applies the chosen metric. Each query has a single five-second context with 80 zero samples of right support. The CUDA implementation ranks recordings by constrained subsequence DTW. The index stores the metric, track names and one fused frame sequence per track. It must fit in GPU memory with the model and search buffers.

| Build method | Metric |
|---|---|
| `rank_filtered` (default) | Seed 42 Dense, trained on 50 SHS works after title filtering |
| `rank_all` | Seed 42 Dense, all 116 eligible SHS works including title matches |
| `frozen`, `frozen_all` | Corresponding SHS Z-scores without a learned transform |
| `C-L9` | Earlier Covers80 development calibration |
| `triplet`, `contrastive`, `residual`, `full_shs` | Earlier saved transformations |
| `path/to/model.npz` | Explicit checkpoint with mean, standard deviation and weights. Supply `--index`. |

Named methods build `data/native/METHOD.idx`. Pass an explicit `--index` to search or benchmark any non-default index. The regression script compares target ranks, winners, intervals and scores to the archived predictions. The default script checks seed 42 and both frozen controls. The optional `--all-seeds` also reads the local `data/rank_study/` checkpoints.

To start from the original audio, use a separate feature directory and index. The encoder resumes existing files. Use a fresh directory when changing inputs or the encoder.

```bash
./build/music-encode
./build/music-search build --features data/native/features --index data/native/onnx.idx
./build/music-search benchmark --features data/native/features \
  --index data/native/onnx.idx --output build/reencoded.csv
```

## Refit the Dense model

The C++ trainer reads the frozen [SHS split](results/shs_split.csv) and half-precision MERT features in `data/shs/l9/`. Select `filtered` or `all`. The last two arguments are epochs and seed. Use a new output file for each run. The trained weights stay separate from the archived benchmarks.

```bash
./build/music-train filtered data/native/new.npz 7 42
./build/music-search build --method data/native/new.npz --index data/native/new.idx
./build/music-search benchmark --index data/native/new.idx --output build/new.csv
```

Each run recomputes the per-coordinate mean and variance and starts from the identity matrix. Each batch contains 24 distinct works. The objective contrasts a positive version against the five hardest negatives at temperature 0.05. Adam updates the shared matrix at a learning rate of 0.0005. Every selected path is checked against GPU DTW. The C++ sampler uses `std::mt19937`. A seed identifies an experiment within this implementation. Use the original checkpoints to reproduce the published project tables.

The historical Python experiments, upstream downloaders, CoverHunter scripts and plotting tools are available through the Git tag `python-wsl-baseline`. The earlier research snapshot is tagged `pre-consolidation`. The active tree retains the reports, model checkpoints, splits and measured results.
