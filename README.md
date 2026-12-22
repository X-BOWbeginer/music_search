# music_search

[![Linux or WSL 2](https://img.shields.io/badge/OS-Linux_%7C_WSL_2-E8B529?logo=linux&logoColor=FCC624)](#first-run) [![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=93C5FD)](https://github.com/X-BOWbeginer/music_search/blob/main/CMakeLists.txt) [![Docker Compose](https://img.shields.io/badge/Docker-Compose-1675C9?logo=docker&logoColor=60C4FF)](https://github.com/X-BOWbeginer/music_search/blob/main/compose.yaml) [![CUDA 12.8.1](https://img.shields.io/badge/CUDA-12.8.1-76B900?logo=nvidia&logoColor=9BE036)](https://github.com/X-BOWbeginer/music_search/blob/main/Dockerfile) [![ONNX Runtime 1.22.0](https://img.shields.io/badge/ONNX_Runtime-1.22.0-65549C?logo=onnx&logoColor=CCBDFF)](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/OnnxRuntime.cmake) [![DuckDB 1.4.4](https://img.shields.io/badge/DuckDB-1.4.4-FFDB00?logo=duckdb&logoColor=FFDB00)](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/Server.cmake) [![FFmpeg 8.1.4](https://img.shields.io/badge/FFmpeg-8.1.4-167D39?logo=ffmpeg&logoColor=82E7A6)](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/FFmpeg.cmake)

**English** · [简体中文](https://github.com/X-BOWbeginer/music_search/blob/main/README.zh-CN.md) · [README (PDF)](https://github.com/X-BOWbeginer/music_search/blob/main/README.pdf)

Music Search uses five seconds of audio to retrieve other performances of the same song. It ranks the recordings in a library and estimates the start and end of the matching phrase in each one. The C++17 implementation builds and runs in Docker on Linux or WSL 2.

[User guide — Run the web app](#user-guide) · [Project structure](#project-structure) · [Developer guide — Open the Dev Container](#developer-guide)

**Project report** · [English submission (PDF)](https://github.com/X-BOWbeginer/music_search/blob/main/output/pdf/final_report.pdf) · [简体中文 PDF](https://github.com/X-BOWbeginer/music_search/blob/main/output/pdf/final_report.zh-CN.pdf)

## User guide

### First run

Use a Linux or WSL 2 terminal. You need an x86-64 machine with an NVIDIA GPU and a compatible driver, Git, GNU Make and Docker with [Compose GPU support](https://docs.docker.com/reference/compose-file/container-spec/#gpus). The first build needs internet access.

- **Linux** — Configure Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- **WSL 2** — Enable [Docker Desktop’s WSL 2 backend](https://docs.docker.com/desktop/features/gpu/) and [integration with your distribution](https://docs.docker.com/desktop/features/wsl/). Keep the project in the Linux filesystem.

If you have `music_search.zip`, extract it, open the directory containing `Makefile` and skip the clone step. If you have repository access, you can also clone the source.

```bash
git clone https://github.com/X-BOWbeginer/music_search.git
cd music_search
```

Run these commands from the project root. `make download` fetches the models and sample library (about 657 MiB) and overwrites matching files in `data/`.

```bash
make image
make download  # Skip for manual setup or if data/ is already complete.
make serve
```

For **manual setup**, [download data.zip from Google Drive](https://drive.google.com/file/d/1qJmCPiw2APOy4RDhZPU4CEB5jUviM2v6/view?usp=sharing) and extract it into the **project root** before running `make serve`. The `data/` directory should sit next to `Makefile` and contain `models/` and `covers80/`.

Once the server starts, leave the terminal open and go to [localhost:8080](http://localhost:8080). Open **Library**, choose a recording and click **Use as query**. Drag the five-second selection, click **Search library** and select a result to hear the match.

Press `Ctrl+C` to stop the server. **Next time, run only `make serve`.** If port 8080 is busy, run `make serve PORT=8081` and open [localhost:8081](http://localhost:8081).

### Search in the browser

You can also select **Upload audio** to open a file or **Record audio** to use your microphone. Record for at least five seconds before selecting **Stop recording**. Microphone access requires localhost or HTTPS and your permission.

Preview the selection before searching. Only the selected five seconds are sent for a search. You can play the full recording from any result.

### Library management

Open **Library** in the header to browse recordings, filter by title or artist, sort the list and play a track. **Use as query** opens the five-second editor. **Upload audio** on the search page sends only a temporary query.

| Action | Effect on the working library |
|---|---|
| **Add music** | Save full recordings and index them in the background. Choose up to 32 files totaling at most 80 MiB per batch. |
| **Edit** | Change the title or artist of one recording. Other versions keep their labels. |
| **Delete** | Confirm removal of the recording, its frame vectors and any copy of its audio no longer in use. An empty library stays empty across restarts. |
| **Reset Library** | Restore the original 160 recordings. This permanently discards uploads and edits and brings back deleted recordings. |

**Add music** accepts MP3, PCM WAV, FLAC, Ogg (Vorbis or Opus) and WebM (Vorbis or Opus). Each recording must be 5 seconds to 15 minutes long, at 8–96 kHz with up to eight channels. The importer skips byte-identical files and reports invalid files individually. Closing the dialog lets the import continue. Restarting the server interrupts it.

The first launch copies the database and 160 MP3s to `local/library/` (about 470 MiB). All browsers connected to the server share that library. The server needs all 160 source MP3s for initialization and reset.

To back up your changes, stop the server and copy the entire `local/library/` directory, including hidden files. Only one server can use that directory at a time.

### Common first-run errors

| Message | What to check |
|---|---|
| `Missing Covers80 audio` | Restore the indicated MP3 from the same archive before initialization or reset. |
| `A complete, closed seed database is required` | Check `data/covers80/music.duckdb` and close any processes writing to it. |
| `Model mismatch` | Use the ONNX file and Dense weights from the same bundle as the database. |

## Project structure

The [web client](https://github.com/X-BOWbeginer/music_search/blob/main/web/src/main.tsx) sends a clip to [POST /api/search](https://github.com/X-BOWbeginer/music_search/blob/main/modules/server/server.cc). The [search engine](https://github.com/X-BOWbeginer/music_search/blob/main/modules/retrieval/search.cc) returns ranked matches and timestamps.

```text
music_search/
├── web/src/          # Record, trim and play audio
├── apps/             # Server and command-line entry points
└── modules/
    ├── server/       # Handle HTTP requests
    ├── audio/        # Decode audio and extract MERT features
    ├── cuda/         # Align sequences on the GPU with DTW
    ├── retrieval/    # Rank recordings and locate matches
    ├── library/      # Import, edit and remove recordings
    ├── database/     # Store metadata and features in DuckDB
    ├── training/     # Learn retrieval weights from SHS
    └── evaluation/   # Measure accuracy on Covers80
```

## Developer guide

### 1. Develop in Docker

1. **On the host**, check the [prerequisites](#first-run). If you already tried the app, stop it with `Ctrl+C` and reuse the image and data. For a new checkout, follow [First run](#first-run) to build the image and install the data automatically or manually.
2. **In VS Code**, install the [Dev Containers extension](https://code.visualstudio.com/docs/devcontainers/create-dev-container) and open the repository from Linux or WSL 2. Press `Ctrl+Shift+P` and select **Dev Containers: Reopen in Container**.
3. **In the container**, wait for the automatic `make build` to finish. Open the integrated terminal in `/workspace` and run `make test`. To try the web app, run `make serve` and open the forwarded port 8080 in your browser.

The [Dev Container configuration](https://github.com/X-BOWbeginer/music_search/blob/main/.devcontainer/devcontainer.json) opens the [Compose](https://github.com/X-BOWbeginer/music_search/blob/main/compose.yaml) `dev` service. It configures C++ IntelliSense with `/workspace/build/docker/compile_commands.json` and forwards port 8080. The service mounts the project root at `/workspace`, so the editor and CMake see the same paths. Your source, build outputs, `data/` and `local/` stay in the host checkout.

The [development image](https://github.com/X-BOWbeginer/music_search/blob/main/Dockerfile) includes Ubuntu 24.04, CUDA 12.8.1, cuDNN 9.7.1, GCC, CMake, Ninja, GDB, clang-format and Node.js. Docker, CMake and npm install the [third-party dependencies](#third-party-dependencies) during the first build.

#### Commands in the Dev Container

Run these commands in `/workspace`. Plain `make` builds the project. Run `make help` to see which [targets](https://github.com/X-BOWbeginer/music_search/blob/main/Makefile) are available in each environment.

| Command | Action |
|---|---|
| `make build` | Incrementally compile C++ and CUDA into `build/docker/` with the [dev preset](https://github.com/X-BOWbeginer/music_search/blob/main/CMakePresets.json). |
| `make clean` | Clean compiled targets while keeping downloaded dependencies and data. |
| `make test` | Build the project and run CTest. |
| `make serve` | Build only the web client and server, then start the app on port 8080 by default. |
| `make benchmark` | Run the [Covers80 benchmark](#4-run-the-covers80-benchmark) and write per-query rankings to `build/rankings.csv`. |
| `make prepare` | Build the optional SHS importer and extract [training features](#5-refit-the-dense-metric). |

Run `nvidia-smi` in the container to check GPU access. CTest uses the GPU. Install the data bundle to include the model and library tests. After building, use `ctest --preset dev -R help` to run only the CLI help tests.

#### Commands on the host

Use a Linux or WSL 2 terminal in the project root. Plain `make` and `make help` list the available commands.

| Command | Action |
|---|---|
| `make image` | Build the development image. |
| `make download` | Download and extract the models and sample library, overwriting matching files. You can also [install them manually](#first-run). |
| `make serve` | Start the app in Docker. Set `PORT=8081` to change the host port. |
| `make e2e` | Run the [browser tests](https://github.com/X-BOWbeginer/music_search/tree/main/web/tests) against the running app with Playwright. |
| `make package` | Package the models, index and 160 MP3s in `build/data.zip`. |
| `make release` | Build the [deployment image](#3-build-a-deployment-image). |

For an end-to-end test, run `make serve` in one host terminal and `make e2e` in another. If you changed the port, pass the same `PORT` value to both commands. Playwright runs in a separate container and submits real searches, so the library needs playable recordings.

#### Data layout

`make download` saves [data.zip from Google Drive](https://drive.google.com/file/d/1qJmCPiw2APOy4RDhZPU4CEB5jUviM2v6/view?usp=sharing) to `build/data.zip` and extracts the `data/` directory into the project root. It contains both models, a ready-to-search DuckDB index and all 160 MP3 recordings of the 80 works in [Covers80](https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/).

```text
data/
├── models/
│   ├── mert-l9-pool5.onnx
│   └── pool5_int4.npz
└── covers80/
    ├── music.duckdb
    └── audio/<song>/<recording>.mp3
```

| Path | Purpose |
|---|---|
| `data/models/` | Encoder and Dense retrieval weights shared by the CLI and server |
| `data/covers80/` | Read-only source database and MP3s for initialization and reset |
| `local/library/` | Working database, audio files and a hidden lock marker |
| `local/research/` and `local/logs/` | Optional experiments, training data and saved logs |

For distribution, `make package` writes `build/data.zip` using an explicit list of 163 files. It excludes the working library, SHS training files, feature caches and logs.

### 2. Search and API

#### Search from the command line

The Dev Container adds `build/docker/` to `PATH`. Run the tools directly from `/workspace`. After editing C++ or CUDA, run `make build` first. This example searches the original Covers80 database with a bundled MP3.

```bash
music_search search data/covers80/audio/A_Whiter_Shade_Of_Pale/annie_lennox+Medusa+03-A_Whiter_Shade_Of_Pale.mp3 --start 2.38 --top 10
```

For your own query, place a recording of at least five seconds at `local/query.wav` and run `music_search search local/query.wav --top 10`. Use the browser to search the working library with your additions and edits.

Each result gives the rank, track ID, similarity score, suggested start and end times in seconds, and recording name. The engine reads five seconds starting at `--start`. Pass several query paths in one command to reuse the model and index. Interactive search includes the source recording when it is in the index.

Use `music_search search --help` to list options. Quote paths that contain spaces, as in `music_search search "local/my query.wav" --top 5`.

#### Local HTTP API

Run `make serve` in the Dev Container. Run the `curl` examples on the host using the forwarded port (8080 by default). Set `SPDLOG_LEVEL=debug` to log encoding and matching times. Service logs go to stderr and CLI search results go to stdout.

| Method and path | Behavior |
|---|---|
| `GET /api/health` | Readiness, recording count and library revision |
| `GET /api/library/stats` | Recording and frame counts, database and audio sizes, GPU vector bytes and the latest import job |
| `GET /api/recordings` | Browse 12 entries per page with optional `q`, `page` and `sort` (title, artist or duration) |
| `POST /api/recordings` | Send one multipart `audio` file per recording and receive a job ID with HTTP 202 |
| `GET /api/jobs/{id}` | Poll the latest batch for progress, added recordings, duplicates and per-file errors |
| `PATCH /api/recordings/{id}` | Send a JSON object with `title` and `artist` for this recording |
| `DELETE /api/recordings/{id}` | Remove one recording from the working copy |
| `POST /api/library/reset` | Send `{"confirm":true}` to restore the seed and discard working changes |
| `POST /api/search` | Send a raw `audio/wav` body. Receive up to ten ranked matches, playback intervals and elapsed milliseconds. |
| `GET /api/recordings/{id}/audio` | Stream the original file with byte-range support using its `audio_url`. |

Library writes require the `X-Music-Search: library` header. Browser requests must come from the same origin. During an import, further changes return HTTP 409. Search and playback remain available. Job progress lasts for the current server session.

The query must be exactly five seconds of mono 16-bit PCM WAV at 8–192 kHz. The search request limit is 2 MiB. The browser decodes the selected file locally, mixes channels and sends the selected five seconds. The backend reads the clip from memory and resamples to 24 kHz with FFmpeg. Browser input and playback support depend on the installed codecs. A higher score indicates a closer alignment. Scores are not calibrated probabilities.

```bash
curl --fail http://127.0.0.1:8080/api/health
curl --fail -H 'Content-Type: audio/wav' --data-binary @local/five-seconds.wav \
  http://127.0.0.1:8080/api/search
```

This is a local application. It has no accounts or access control. Only mount trusted libraries and recordings you intend to make available to the listener.

The server keeps one encoder and one gallery in memory. Concurrent searches share the same GPU buffers and execute one at a time. Health checks, metadata and playback run separately. The browser checks for changes when you open Library, return to the tab and every five seconds while the page is visible. A new library revision clears outdated matches.

Only new recordings go through MERT. After each import batch the server prepares the replacement GPU gallery before committing the update, so it needs temporary memory for both galleries. The GPU figure in the dialog covers the resident frame vectors alone. Model and workspace allocations are additional. Removing a recording frees its unshared audio file. DuckDB can retain allocated space after deleting rows.

#### GPU compatibility

Use the same `mert-l9-pool5.onnx` across supported GPUs. The file contains the model graph and weights in standard ONNX format (opset 17). [ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/) selects the implementation of each operation for the available hardware.

The current search application requires an NVIDIA GPU. The [encoder](https://github.com/X-BOWbeginer/music_search/blob/main/modules/audio/encoder.cc) uses the [CUDA execution provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), and the [DTW search](https://github.com/X-BOWbeginer/music_search/tree/main/modules/cuda) uses CUDA kernels. When switching GPU architectures, keep the model file. Use a deployment image that supports the target GPU or rebuild the development binaries with `make clean && make build` on the new machine.

#### Encoder format

The ONNX encoder contains the first nine transformer layers of [MERT-v1-330M by Li et al.](https://huggingface.co/m-a-p/MERT-v1-330M) under the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/). It averages each group of five consecutive feature vectors. The 24 kHz input `audio` has shape `[1, 120080]` and the output `frames` has shape `[1, 75, 1024]`. When loading a library, the application checks that the encoder and retrieval weights match the index.

### 3. Build a deployment image

Run these commands **on the host** when preparing a release. The [deployment image](https://github.com/X-BOWbeginer/music_search/blob/main/Dockerfile) contains `music_search_server`, the `music_search` CLI, runtime libraries, the two Covers80 manifests and the web client. Use the Dev Container for feature extraction and training. Mount `data/` read-only and give the server write access to `local/library/`. Stop any other server using that working directory first.

```bash
make release
mkdir -p local/library
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -p 127.0.0.1:8080:8080 \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/local/library:/app/local/library" \
  --entrypoint music_search_server music_search:local --host 0.0.0.0
```

The deployment build targets multiple GPU architectures because the image builder can run without a GPU. To build for one [compute capability](https://developer.nvidia.com/cuda/gpus), run a command such as `make release CUDA_ARCHITECTURES=89`.

### 4. Run the Covers80 benchmark

Run the benchmark **in the Dev Container**. The bundle contains the complete search index and the MP3s used for the benchmark. The [catalog](https://github.com/X-BOWbeginer/music_search/blob/main/assets/covers80.csv) selects 160 recordings and the [query manifest](https://github.com/X-BOWbeginer/music_search/blob/main/assets/queries.csv) fixes each five-second excerpt.

```bash
make benchmark
```

`make benchmark` encodes the five-second queries directly from the original MP3s. It prints aggregate metrics and overwrites `build/rankings.csv`. To rebuild the index for research, run `music_search_encode` to cache only the reference windows in `local/research/covers80/features/`, then `music_search build` to write `local/research/covers80/music.duckdb`. Evaluate this copy with `music_search benchmark --database local/research/covers80/music.duckdb`.

Each of the 1,600 queries searches 80 recordings. The correct version ranked first for **927 queries** and in the top ten for **1,197**. See [Section 5.2 of the project report](https://github.com/X-BOWbeginer/music_search/blob/main/output/pdf/final_report.pdf) for the comparison.

### 5. Refit the Dense metric

To refit the retrieval weights, work **in the Dev Container**. After installing the data bundle, put the 52 `test-*-of-00052.parquet` files from [SHS100K-A2A / corpus](https://huggingface.co/datasets/Wissam42/SHS100K-A2A/tree/main/corpus) directly in `local/research/shs/corpus/` (about 24.7 GB). Only the `corpus` directory is needed. The [manifest](https://github.com/X-BOWbeginer/music_search/blob/main/assets/shs_split.csv) selects 2,400 recordings, including works whose titles may overlap Covers80. MERT stays frozen.

```bash
make prepare
music_search_pack --discard-intermediate
music_search_train local/research/shs/refit.npz 7 42
```

Evaluate the new weights against Covers80 using a separate research database.

```bash
music_search_encode
music_search build --checkpoint local/research/shs/refit.npz --database local/research/covers80/refit.duckdb
music_search benchmark --database local/research/covers80/refit.duckdb --output build/refit.csv
```

- `make prepare` builds the importer, decodes M4A from Parquet and saves temporary FP16 frames under `local/research/shs/pool5/`.
- `music_search_pack` fits per-coordinate statistics on the full SHS subset and writes normalized INT4 inputs under `local/research/shs/int4/`. The optional flag removes each intermediate only after verifying its packed copy. The source audio stays intact.
- `music_search_train` starts Dense from the identity matrix. It refuses to overwrite an existing checkpoint. The web server continues to use the weights in `data/models/pool5_int4.npz`.

### Third-party dependencies

#### C++ and CUDA

The [Dockerfile](https://github.com/X-BOWbeginer/music_search/blob/main/Dockerfile) supplies the GPU runtime and Ubuntu 24.04 libraries. System libraries without a listed version use the package version available when the image is built. [CMake](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/Dependencies.cmake) fetches source dependencies by Git release tag and uses prebuilt Linux libraries for [DuckDB](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/Server.cmake) and [ONNX Runtime GPU](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/OnnxRuntime.cmake) by default.

| Library and version | Use in this project |
|---|---|
| ONNX Runtime GPU 1.22.0 | Runs the MERT encoder with the CUDA execution provider. |
| CUDA Runtime, cuBLAS (CUDA 12.8.1) | Manage GPU memory and multiply matrices for training and frame similarity. The project implements [subsequence DTW](https://github.com/X-BOWbeginer/music_search/blob/main/modules/cuda/alignment.cu) in CUDA. |
| cuDNN 9.7.1.26 | Provides neural network operations for ONNX Runtime on the GPU. |
| [FFmpeg n8.1.4](https://github.com/X-BOWbeginer/music_search/blob/main/cmake/FFmpeg.cmake) | Decodes audio, reads metadata and resamples audio for search, library imports and training. |
| DuckDB 1.4.4 | Stores recording metadata and frame vectors. The offline importer also uses it to read Parquet files. |
| libarchive | Reads and writes the ZIP containers used by NPZ weights and feature files. |
| zlib (`zlib1g`) | Provides compression support in the deployment image. |
| rapidcsv 8.84 | Parses the Covers80 catalog, query offsets and SHS training manifest. |
| CLI11 2.5.0, spdlog 1.17.0 | Parse command-line options and log application events, respectively. |
| cpp-httplib 0.28.0, nlohmann/json 3.12.0 | Serve the web app and HTTP API, and parse and serialize JSON. |
| GoogleTest 1.17.0 | Runs the C++ and CUDA unit tests when `BUILD_TESTING` is enabled. |

#### Web client and browser tests

The frontend builds with Node.js 22. This table lists the direct dependencies in [package.json](https://github.com/X-BOWbeginer/music_search/blob/main/web/package.json). The [lockfile](https://github.com/X-BOWbeginer/music_search/blob/main/web/package-lock.json) also records the versions of transitive dependencies.

| Library and version | Use in this project |
|---|---|
| `react` 18.3.1, `react-dom` 18.3.1 | Render the search interface and library controls. |
| `wavesurfer.js` 7.11.1, `@wavesurfer/react` 1.0.12 | Display waveforms, record audio and select five seconds with the Record and Regions plugins. |
| `audiobuffer-to-wav` 1.0.0 | Encodes the selected audio as WAV for preview and search. |
| `lucide-react` 0.468.0 | Provides interface icons. |
| `@fontsource-variable/dm-sans` 5.3.1, `@fontsource-variable/space-grotesk` 5.3.1 | Bundle the two interface fonts locally. |
| `typescript` 5.9.3, `vite` 7.3.5 | Type-check the client and build static web assets. |
| `@types/react` 18.3.27, `@types/react-dom` 18.3.7, `@types/audiobuffer-to-wav` 1.0.4 | Supply TypeScript declarations during development. |
| `@playwright/test` 1.56.1 | Runs the browser tests with `make e2e`. |
