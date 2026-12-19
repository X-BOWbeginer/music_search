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

## Project layout

The WSL checkout on `main` is the development copy. Run the programs from the repository root so the relative paths to the model and manifests resolve correctly.

| Directory | Purpose |
|---|---|
| [apps](apps) | Command-line parsing and output for `music-search`, `music-encode` and `music-train` |
| [include/music](include/music) | C++ interfaces, including [SearchEngine](include/music/retrieval/search.h) |
| [src/audio](src/audio) | Audio decoding, resampling and MERT inference |
| [src/io](src/io) | Covers80 manifests and NPZ files |
| [src/cuda](src/cuda) | Normalization, reference fusion, matrix products and subsequence DTW |
| [src/retrieval](src/retrieval) | Persistent indexes and ranked search |
| [src/training](src/training) | SHS data loading, sampling, gradients and optimization |
| [src/evaluation](src/evaluation) | Covers80 feature generation and evaluation |
| [cmake](cmake) · [tests](tests) · [scripts](scripts) | Dependency setup, GoogleTest cases and benchmark regression checks |
| [assets](assets) · [models](models) · [results](results) | Fixed inputs, trained metrics and recorded outputs |
| `data/` · `build/` | Local datasets and runtime models, build products and fetched dependencies. Both directories are ignored by Git. |

## Build and test

Use an NVIDIA GPU. This checkout was tested with an RTX 4060 Ti, CMake 3.22.1, Ninja, GCC 12, CUDA 12.8, cuBLAS, cuDNN 9, ONNX Runtime GPU 1.22.0, libsndfile with MP3 support, libsoxr and libarchive. Set the CUDA architecture to match your GPU.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

### Dependencies

[Dependencies.cmake](cmake/Dependencies.cmake) pins each downloaded archive by version and SHA-256. The first configure needs a network connection for missing archives. CMake stores the sources in `build/_deps/`. To reuse an existing source tree, set the corresponding FetchContent override, such as `-DFETCHCONTENT_SOURCE_DIR_CLI11=/path/to/CLI11`.

| Dependency | Purpose | Acquisition |
|---|---|---|
| [CLI11 2.5.0](https://github.com/CLIUtils/CLI11/tree/v2.5.0) | Command names, arguments, validation and help | FetchContent |
| [rapidcsv 8.84](https://github.com/d99kris/rapidcsv/tree/v8.84) | Covers80 and SHS input tables, including quoted artist names | FetchContent |
| [GoogleTest 1.17.0](https://github.com/google/googletest/tree/v1.17.0) | Unit tests discovered by CTest | FetchContent when `BUILD_TESTING=ON` |
| [ONNX Runtime GPU 1.22.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0) | MERT inference | Local SDK or [FetchContent fallback](cmake/OnnxRuntime.cmake) for Linux x86-64 |
| CUDA 12, cuBLAS and cuDNN 9 | GPU kernels, matrix products and the ONNX CUDA provider | Installed toolkit and runtime libraries |
| libsndfile, libsoxr and libarchive | Audio decoding, sample rate conversion and ZIP containers for NPZ | Installed headers and libraries |

The local installations live under `~/.local/opt/`. The default paths are `cuda-12.8.1`, `onnxruntime-linux-x64-gpu-1.22.0` and `music-search`. Override them with `-DCMAKE_CUDA_COMPILER=/path/to/nvcc`, `-DONNXRUNTIME_ROOT=/path/to/sdk` and `-DMUSIC_DEPS=/path/to/prefix`. The prefix holds native headers and libraries under `include/` and `lib/`. Use `-DONNXRUNTIME_ROOT=` to explicitly fetch the GPU SDK. The build embeds native library paths for the CUDA provider.

For a smaller build, configure with `-DBUILD_TESTING=OFF` and request only the desired target, for example `cmake --build build --target music-search`. Training from cached SHS features uses no ONNX session. The benchmark measures ranking quality. The [CUDA alignment kernel](src/cuda/alignment.cu) implements the project-specific step constraints and tie breaking.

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

The C++ trainer reads the frozen [SHS split](assets/shs_split.csv) and half-precision MERT features in `data/shs/l9/`. Select `filtered` or `all`. The last two arguments are epochs and seed. Use a new output file for each run. The trained weights stay separate from the archived benchmarks.

```bash
./build/music-train filtered data/native/new.npz 7 42
./build/music-search build --method data/native/new.npz --index data/native/new.idx
./build/music-search benchmark --index data/native/new.idx --output build/new.csv
```

Each run recomputes the per-coordinate mean and variance and starts from the identity matrix. Each batch contains 24 distinct works. The objective contrasts a positive version against the five hardest negatives at temperature 0.05. Adam updates the shared matrix at a learning rate of 0.0005. Every selected path is checked against GPU DTW. The C++ sampler uses `std::mt19937`. A seed identifies an experiment within this implementation. Use the original checkpoints to reproduce the published project tables.

The historical Python experiments, upstream downloaders, CoverHunter scripts and plotting tools are available through the Git tag `python-wsl-baseline`. The earlier research snapshot is tagged `pre-consolidation`. The active tree retains the reports, model checkpoints, splits and measured results.
