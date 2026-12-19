# Five-second cover song retrieval

Build and run a C++17 music search engine on Linux or WSL 2. Give it five seconds of audio and it returns ranked recordings with suggested playback intervals.

**Course submission** · [Final Report (PDF)](output/pdf/final_report.pdf) · [Editable report (Markdown)](FINAL_REPORT.md)

The report explains the design, experiments, results and limitations. This guide covers setup and use.

## 1. Build and test

Run commands from the repository root. The existing WSL checkout is at `~/web_search_engine/final`. If it already has `build/music-search` and `data/native/rank_filtered.idx`, skip to [Run a search](#3-run-a-search).

You need an NVIDIA GPU, a C++17 compiler, CMake 3.22 or newer, Ninja, CUDA 12, cuBLAS, cuDNN 9 and development files for libsndfile with MP3 support, libsoxr and libarchive. The tested WSL environment uses Ubuntu 22.04, GCC 12, CUDA 12.8 and an RTX 4060 Ti. Change `89` to the CUDA architecture of your GPU.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

The first configure downloads missing dependencies. [FetchContent](cmake/Dependencies.cmake) pins CLI11, rapidcsv and GoogleTest by version and SHA-256. [ONNX Runtime GPU 1.22.0](cmake/OnnxRuntime.cmake) uses a local SDK when available and downloads the Linux x86-64 archive otherwise. To build only the search tool, configure with `-DBUILD_TESTING=OFF` and run `cmake --build build --target music-search`.

| Optional CMake setting | When to use it |
|---|---|
| `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` | Select another CUDA toolkit. The WSL installation is under `~/.local/opt/cuda-12.8.1`. |
| `-DMUSIC_DEPS=/path/to/prefix` | Supply native headers and libraries under `include/` and `lib/`. The WSL default is `~/.local/opt/music-search`. |
| `-DONNXRUNTIME_ROOT=/path/to/sdk` | Use an existing GPU SDK. Set the value to an empty string to force the download. |
| `-DFETCHCONTENT_SOURCE_DIR_CLI11=/path/to/CLI11` | Reuse an unpacked source tree. The corresponding names for the other libraries are `RAPIDCSV` and `GOOGLETEST`. |

## 2. Prepare the inputs

Git includes the [manifests](assets) and [learned metrics](models). The local `data/` directory is excluded. On a fresh checkout, copy the files needed for your task from the prepared WSL workspace. CMake downloads the inference runtime separately from the MERT model.

| Task | Required local files |
|---|---|
| Search the prepared collection | `data/onnx/mert-l9.onnx` and `data/native/rank_filtered.idx` |
| Index and search your own recordings | `data/onnx/mert-l9.onnx` and your audio folder |
| Build the default Covers80 index and run the benchmark | Cached features in `data/covers/` |
| Regenerate Covers80 features | `data/onnx/mert-l9.onnx` and MP3s in `data/audio/coversongs/covers32k/` |
| Refit the Dense metric | SHS features in `data/shs/l9/` |

The ONNX export accepts 120,080 mono samples at 24 kHz and returns 25 frames of 1,024 values. Supply a different compatible export with `--model FILE` when indexing raw audio and searching. The prepared model's SHA-256 is `afb783a9691f6151d5c5bd4f10d1ab4327ce3f875a6596c89327ddfe6d9487ba`.

## 3. Run a search

If you have the cached Covers80 features and need the default index, run `./build/music-search build` once. Try this example from the prepared collection.

```bash
./build/music-search search \
  "data/audio/coversongs/covers32k/A_Whiter_Shade_Of_Pale/annie_lennox+Medusa+03-A_Whiter_Shade_Of_Pale.mp3" \
  --start 2.3805625 --top 5
```

The first hit should be `00_1` at 2.4 to 7.4 seconds. This checks that the source recording can be found. Interactive search includes all indexed tracks. Each result gives the rank, track ID, score, suggested start and end times in seconds, and recording name.

To use your own MP3, WAV, FLAC or Ogg recordings, choose a separate index file. The index and model must fit in GPU memory together with the search buffers.

```bash
./build/music-search build --folder ~/Music --index data/native/mine.idx
./build/music-search search query.wav --start 0 --top 10 --index data/native/mine.idx
```

Pass several query files in one command to reuse the loaded model and index. Each file needs at least five seconds after `--start`. Use `./build/music-search search --help` for the available options.

## 4. Run the Covers80 benchmark

The benchmark searches the opposite recording set for each query. With the default index and original feature cache, expect 1,600 queries and 789 first-place hits. The [benchmark protocol](docs/benchmark.md) explains the galleries and metrics.

```bash
./build/music-search benchmark --output build/filtered.csv
./build/music-search build --method rank_all
./build/music-search benchmark --index data/native/rank_all.idx --output build/all.csv
bash scripts/check-native.sh
```

The default model is `rank_filtered`. Named methods write `data/native/METHOD.idx`. For other models, pass the matching `--index` when searching or benchmarking. Other available methods are `frozen`, `frozen_all`, `C-L9`, `triplet`, `contrastive`, `residual` and `full_shs`.

The regression script checks seed 42 and both frozen controls against the archived rankings. With the additional checkpoints under `data/rank_study/`, run `bash scripts/check-native.sh --all-seeds` to include seeds 123 and 2026.

### Regenerate features from MP3s

```bash
./build/music-encode
./build/music-search build --features data/native/features --index data/native/onnx.idx
./build/music-search benchmark --features data/native/features \
  --index data/native/onnx.idx --output build/reencoded.csv
```

The encoder resumes compatible feature files. Use a fresh directory after changing inputs or models. Use the same feature directory to build the index and evaluate it.

## 5. Refit the Dense metric

Choose `filtered` or `all` from the [SHS split](assets/shs_split.csv), a new output filename, the number of epochs and a seed. Training refuses to overwrite an existing checkpoint.

```bash
./build/music-train filtered data/native/new.npz 7 42
./build/music-search build --method data/native/new.npz --index data/native/new.idx
./build/music-search benchmark --index data/native/new.idx --output build/new.csv
```

Use the archived weights to reproduce the report tables. The C++ and historical NumPy samplers draw different batches for the same seed. See the [native comparison](results/native/README.md) for details.

## Source map

The [CLI programs](apps) call the [public C++ interfaces](include/music). The implementation separates [audio encoding](src/audio), [file formats](src/io), [CUDA kernels](src/cuda), [retrieval](src/retrieval), [training](src/training) and [evaluation](src/evaluation). See [tests](tests) for unit tests and [scripts](scripts) for regression checks. Historical experiments remain available at the Git tags `python-wsl-baseline` and `pre-consolidation`.
