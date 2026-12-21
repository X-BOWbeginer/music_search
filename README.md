# music_search

**English** · [简体中文](README.zh-CN.md)

Music Search uses five seconds of audio to retrieve other performances of the same song. It ranks the recordings in a library and estimates the start and end of the matching phrase in each one. The C++17 implementation builds and runs in Docker on Linux or WSL 2.

## Project report

**English course submission** · [Earlier PDF](output/pdf/final_report.pdf) · [Markdown](FINAL_REPORT.md)

**简体中文** · [Earlier PDF](output/pdf/final_report.zh-CN.pdf) · [Markdown](FINAL_REPORT.zh-CN.md)

The report covers the design, experiments and limitations. For setup, see [First run](#first-run).

## First run

Use a Linux or WSL 2 shell with Git, GNU Make, Docker Compose and an NVIDIA GPU. See [Docker setup](#1-develop-in-docker) for prerequisites. If you already have the source, run the last two commands from the project root.

```bash
git clone https://github.com/X-BOWbeginer/music_search.git
cd music_search
make image
make run CMD=nvidia-smi
```

Once your GPU appears, run the commands below. `make download` retrieves [data.zip from Google Drive](https://drive.google.com/file/d/1qJmCPiw2APOy4RDhZPU4CEB5jUviM2v6/view?usp=sharing) (657 MiB) and installs it. The archive contains both models, a ready-to-search DuckDB index and all 160 MP3 recordings of the 80 works in [Covers80](https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/).

```bash
make download
make serve
```

If Google Drive asks for confirmation or limits automated downloads, save the ZIP from the link above as `build/data.zip` and rerun `make download`. The command reuses the local file without contacting Drive.

Open [localhost:8080](http://localhost:8080). Select **Library → Use as query** on a recording, choose five seconds and click **Search library**. Stop the server with Ctrl+C. For later sessions, run `make serve`.

### Data layout

`make download` checks the archive against the [catalog](assets/covers80.csv) and installs the following tree. It refuses to overwrite an existing `data/`. If you already extracted the archive into the project root, go directly to `make serve`.

```text
data/
├── models/
│   ├── mert-l9-pool5.onnx
│   └── pool5_int4.npz
└── covers80/
    ├── music.duckdb
    └── audio/<song>/<recording>.mp3
```

Every new installation starts with the same 160 recordings. The first launch copies the database and MP3s into `local/library/`. Edits, uploads and deletions persist there. **Reset Library** discards those changes and restores the original 160 recordings.

For distribution, `make package` writes `build/data.zip` using an explicit list of 163 files. It excludes the working library, SHS training files, feature caches and logs. To fetch a ZIP from a direct URL, use `make download DATA_URL='…'` in a fresh checkout.

## 1. Develop in Docker

Run commands from the repository root in a Linux or WSL 2 shell. The host needs GNU Make, Docker with [Compose GPU support](https://docs.docker.com/reference/compose-file/container-spec/#gpus), an x86-64 CPU and an NVIDIA GPU with a compatible driver.

- On Windows, enable [Docker Desktop's WSL 2 backend](https://docs.docker.com/desktop/features/gpu/) and [integration with your distribution](https://docs.docker.com/desktop/features/wsl/). Keep the checkout in the Linux filesystem.
- On Linux, configure Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

The [development image](Dockerfile) supplies Ubuntu 24.04, CUDA 12.8.1, cuDNN 9.7.1, GCC, CMake, Ninja, GDB and clang-format. All compilation and testing run inside Docker.

After the [initial setup](#first-run), use `make test` to build the project and run the native tests.

The first build needs internet access. CMake [FetchContent](cmake/Dependencies.cmake) checks out CLI11, rapidcsv, GoogleTest, [spdlog, cpp-httplib and nlohmann/json](cmake/Server.cmake) by Git release tag. It downloads prebuilt Linux libraries from the [DuckDB 1.4.4](cmake/Server.cmake) and [ONNX Runtime GPU 1.22.0](cmake/OnnxRuntime.cmake) releases. The test suite uses the GPU. Tests that need the encoder or sample library run when their inputs are present.

### Daily commands

| Command | Action |
|---|---|
| `make` or `make build` | Configure and incrementally compile the C++ and CUDA targets. |
| `make test` | Build and run CTest. Use `make test ARGS='-R help'` to run only the CLI help tests. |
| `make clean` | Clean compiled targets while keeping downloaded dependencies and data. |
| `make shell` | Open Bash in the GPU container. Type `exit` to leave. |
| `make run CMD='music_search --help'` | Run a command in the development environment. |
| `make image` | Refresh the development image from the host after a toolchain change. |
| `make web` | Build the static browser client in Docker without using a GPU. |
| `make download` | Install the cached `build/data.zip` or fetch it from Google Drive. |
| `make package` | Package the two models, Covers80 index and 160 MP3s in `build/data.zip`. |
| `make serve` | Open the persistent library and start the web app. |
| `make e2e` | Run Playwright against the running service. |
| `make release` | Build the deployment image from the host. |

The [Makefile](Makefile) runs development commands in a [temporary Compose container](https://docs.docker.com/reference/cli/docker/compose/run/) with your Linux user and group IDs. [Compose](compose.yaml) mounts this checkout at `/workspace`. Edits, build outputs and files in `data/` and `local/` persist on the host. Use paths relative to the checkout for file arguments.

The [dev preset](CMakePresets.json) uses the visible GPU, debug symbols and a separate `build/docker/` directory. After switching GPU architectures, run `make build BUILD_ARGS=--clean-first` to recompile the CUDA kernels. The `index`, `search`, `benchmark`, `encode` and `train` targets build the tools first. Pass their options with `ARGS`, for example `make search ARGS='"local/my query.wav" --top 5'`.

### Common first-run errors

| Message | What to check |
|---|---|
| `Refusing to overwrite an existing data directory` | Check the layout above. Skip installation if the bundle is already complete. |
| `Missing Covers80 audio` | Restore the indicated MP3 from the same archive before initialization or reset. |
| `A complete, closed seed database is required` | Check `data/covers80/music.duckdb` and close any processes writing to it. |
| `Model mismatch` | Use the ONNX file and Dense weights from the same bundle as the database. |

### VS Code

Open the Linux checkout in VS Code and select **Dev Containers: Reopen in Container**. The [Dev Container configuration](.devcontainer/devcontainer.json) uses the same Compose service, runs `make build` on creation and configures C++ IntelliSense from `build/docker/compile_commands.json`. In the [Dev Container](https://code.visualstudio.com/docs/devcontainers/create-dev-container) terminal, Make runs development commands directly in the active container.

## 2. Search your own music

### Search from the command line

The CLI searches the original Covers80 database by default. To try a bundled MP3, run

```bash
make search ARGS='data/covers80/audio/A_Whiter_Shade_Of_Pale/annie_lennox+Medusa+03-A_Whiter_Shade_Of_Pale.mp3 --start 2.38 --top 10'
```

For your own query, place a recording of at least five seconds at `local/query.wav` and run `make search ARGS='local/query.wav --top 10'`. Use the browser to search the working library with your additions and edits.

Each result gives the rank, track ID, similarity score, suggested start and end times in seconds, and recording name. The engine reads five seconds starting at `--start`. Pass several query paths in one command to reuse the model and index. Interactive search includes the source recording when it is in the index.

### Search in the browser

The [first run](#first-run) starts the browser app. `make serve` builds the frontend in Docker automatically.

Open [Music Search on localhost](http://localhost:8080). Select **Record audio** and record for at least five seconds. Select **Stop recording** when you finish. You can also upload an audio file or open **Library** and select **Use as query** on a recording. All three inputs use the same waveform editor. Drag the highlighted five-second window, preview the selection and select **Search library**. Only the selected five seconds are sent to the server. Choose a result to hear the estimated match. The player can also seek through the full recording. Browser microphone access requires localhost or HTTPS and permission from the user.

The default host port is 8080. Use `make serve PORT=8081` to change it. The host command publishes the service on loopback. In a VS Code Dev Container, forward port 8080. Set `SPDLOG_LEVEL=debug` to include encoding and matching times. Service logs go to stderr. CLI search results remain on stdout.

The server keeps one encoder and one gallery in memory. Concurrent searches share the same GPU buffers and execute one at a time. Health checks, metadata and playback run separately. The browser reflects completed library changes immediately. For a browser smoke test, start the service with playable recordings, then run `make e2e` from another WSL terminal. This starts a separate Playwright container and submits real search requests.

#### Library management

Open **Library** in the header to browse recordings, filter by title or artist, sort the list and play a track. **Use as query** opens the five-second editor. **Upload audio** on the search page sends only a temporary query.

| Action | Effect on the working library |
|---|---|
| **Add music** | Save full recordings and index them in the background. Choose up to 32 MP3, WAV, FLAC or Ogg files totaling 80 MiB per batch. Each recording must be 5 seconds to 15 minutes long, at 8–96 kHz with up to eight channels. |
| **Edit** | Change the title or artist of one recording. Other versions keep their labels. |
| **Delete** | Confirm removal of the recording, its frame vectors and any copy of its audio no longer in use. An empty library stays empty across restarts. |
| **Reset Library** | Confirm restoration from the seed. This brings back deleted recordings and permanently discards uploads and edits in the working library. |

Allow about 470 MiB for a new working copy. The server requires every source MP3 for initialization and reset. All tabs connected to the same server share one working library.

| Path | Purpose |
|---|---|
| `data/models/` | Encoder and Dense retrieval weights shared by the CLI and server |
| `data/covers80/` | Read-only source database and MP3s for initialization and reset |
| `local/library/` | Working database, audio files and a hidden lock marker |
| `local/research/` and `local/logs/` | Optional experiments, training data and saved logs |

Keep the working directory on persistent storage. To back it up, stop the server and copy the entire directory, including hidden files. Only one server can manage a given directory at a time.

Only new recordings go through MERT. The importer skips byte-identical files, reports invalid files individually and updates search once per batch. Closing the dialog does not stop an import. A server restart interrupts an unfinished batch. The server prepares the replacement GPU gallery before committing an update, so it needs temporary memory for both galleries. The GPU figure in the dialog covers the resident frame vectors alone. Model and workspace allocations are additional. Removing a recording frees its unshared audio file. DuckDB can retain allocated space after deleting rows.

#### Local HTTP API

| Method and path | Behavior |
|---|---|
| `GET /api/health` | Readiness and number of indexed recordings |
| `GET /api/library/stats` | Recording and frame counts, database and audio sizes, GPU vector bytes and the latest import job |
| `GET /api/recordings` | Browse 12 entries per page with optional `q`, `page` and `sort` (title, artist or duration) |
| `POST /api/recordings` | Send one multipart `audio` file per recording and receive a job ID with HTTP 202 |
| `GET /api/jobs/{id}` | Poll the latest batch for progress, added recordings, duplicates and per-file errors |
| `PATCH /api/recordings/{id}` | Send a JSON object with `title` and `artist` for this recording |
| `DELETE /api/recordings/{id}` | Remove one recording from the working copy |
| `POST /api/library/reset` | Send `{"confirm":true}` to restore the seed and discard working changes |
| `POST /api/search` | Send `audio/wav` or a multipart file named `audio`. Receive up to ten ordered results and elapsed milliseconds. |
| `GET /api/recordings/{id}` | Title, artist, duration, availability and playback URL |
| `GET /api/recordings/{id}/audio` | Stream the original recording with byte-range support |

Library writes require the `X-Music-Search: library` header. Browser requests must come from the same origin. During an import, further changes return HTTP 409. Search and playback remain available. Job progress lasts for the current server session.

The query must be exactly five seconds of mono 16-bit PCM WAV at 8–192 kHz. The search request limit is 2 MiB. The browser decodes the selected file locally, mixes channels and sends the selected five seconds. The backend reads the clip from memory and resamples to 24 kHz with libsoxr. Browser input and playback support depend on the installed codecs. A higher score indicates a closer alignment. Scores are not calibrated probabilities.

```bash
curl --fail http://127.0.0.1:8080/api/health
curl --fail -H 'Content-Type: audio/wav' --data-binary @local/five-seconds.wav \
  http://127.0.0.1:8080/api/search
```

This is a local application. It has no accounts or access control. Only mount trusted libraries and recordings you intend to make available to the listener.

### GPU compatibility

Use the same `mert-l9-pool5.onnx` across supported GPUs. The file contains the model graph and weights in standard ONNX format (opset 17). [ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/) selects the implementation of each operation for the available hardware.

The current search application requires an NVIDIA GPU. The [encoder](modules/audio/encoder.cc) uses the [CUDA execution provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), and the [DTW search](modules/cuda) uses CUDA kernels. When switching GPU architectures, keep the model file. Use a deployment image that supports the target GPU or rebuild the development binaries with `make build BUILD_ARGS=--clean-first` on the new machine.

### Encoder format

The ONNX encoder contains the first nine transformer layers of [MERT-v1-330M by Li et al.](https://huggingface.co/m-a-p/MERT-v1-330M) under the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/). It averages each group of five consecutive feature vectors. The 24 kHz input `audio` has shape `[1, 120080]` and the output `frames` has shape `[1, 75, 1024]`. When loading a library, the application checks that the encoder and retrieval weights match the index.

## 3. Build a deployment image

The [deployment image](Dockerfile) contains the executables, runtime libraries, catalog and web client. Mount `data/` read-only and give the server write access to `local/library/`. Stop any other server using that working directory first.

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

## 4. Run the Covers80 benchmark

The bundle contains the complete search index and the MP3s used for the benchmark. The [catalog](assets/covers80.csv) selects 160 recordings and the [query manifest](assets/queries.csv) fixes each five-second excerpt.

```bash
make benchmark ARGS='--output build/rankings.csv'
```

To rebuild the index for research, run `make encode` to cache features in `local/research/covers80/features/`, then `make index` to write `local/research/covers80/music.duckdb`. Select this copy with `make benchmark ARGS='--database local/research/covers80/music.duckdb'`.

Each of the 1,600 queries searches 80 recordings. The [measured run](results/pool5_int4/README.md) ranked the correct version first for 920 queries and in the top ten for 1,199. The [per-query results](results/pool5_int4/rankings.csv) include playback intervals.

## 5. Refit the Dense metric

This step is optional. After installing the data bundle, put the 52 `test-*-of-00052.parquet` files from [SHS100K-A2A / corpus](https://huggingface.co/datasets/Wissam42/SHS100K-A2A/tree/main/corpus) directly in `local/research/shs/corpus/` (about 24.7 GB). Only the `corpus` directory is needed. The [manifest](assets/shs_split.csv) selects 2,400 recordings, including works whose titles may overlap Covers80. MERT stays frozen.

```bash
make prepare
make pack ARGS='--discard-intermediate'
make train ARGS='local/research/shs/refit.npz 7 42'
```

Evaluate the new weights against Covers80 using a separate research database.

```bash
make encode
make index ARGS='--method local/research/shs/refit.npz --database local/research/covers80/refit.duckdb'
make benchmark ARGS='--database local/research/covers80/refit.duckdb --output build/refit.csv'
```

- `make prepare` enables [FFmpeg](cmake/ShsAudio.cmake) only for the offline importer. CMake fetches the source at Git tag `n8.1.4`. The importer decodes M4A from Parquet and saves temporary FP16 frames under `local/research/shs/pool5/`.
- `make pack` fits per-coordinate statistics on the full SHS subset and writes normalized INT4 inputs under `local/research/shs/int4/`. The optional flag removes each intermediate only after verifying its packed copy. The source audio stays intact.
- `make train` starts Dense from the identity matrix. It refuses to overwrite an existing checkpoint. The web server continues to use the weights in `data/models/pool5_int4.npz`.

## Source map

The [command-line programs](apps) and [web app](web) are the entry points. Each C++ module keeps its headers, implementation, CMake target and any unit tests together. For example, [audio](modules/audio) contains `audio.h`, `audio.cc` and `audio_test.cc`. Run `make test` to check the modules and the [CLI](apps/tests.cmake).

| Module | Responsibility |
|---|---|
| [audio](modules/audio) | Decode audio, resample it and run the MERT encoder. |
| [retrieval](modules/retrieval) | Build the index, rank recordings and estimate match intervals. |
| [cuda](modules/cuda) | Fuse overlapping windows and align frame sequences on the GPU. |
| [database](modules/database) | Read and write recordings and frame vectors in DuckDB. |
| [library](modules/library) | Manage working copies, imports, recording edits, file cleanup and resets. |
| [server](modules/server) | Serve the web app, library API, search and audio playback. |
| [io](modules/io) | Read catalogs and exchange features and weights in NPZ files. |
| [training](modules/training) | Sample SHS recordings and train the similarity metric. |
| [evaluation](modules/evaluation) | Encode and benchmark Covers80. |
| [common](modules/common) | Share feature dimensions, metric parameters and logging setup. |
