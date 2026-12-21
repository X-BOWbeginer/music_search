# music_search

**English** · [简体中文](README.zh-CN.md)

Music Search uses five seconds of audio to retrieve other performances of the same song. It ranks the recordings in a library and estimates the start and end of the matching phrase in each one. The C++17 implementation builds and runs in Docker on Linux or WSL 2.

## Project report

**English course submission** · [Earlier PDF](output/pdf/final_report.pdf) · [Markdown](FINAL_REPORT.md)

**简体中文** · [Earlier PDF](output/pdf/final_report.zh-CN.pdf) · [Markdown](FINAL_REPORT.zh-CN.md)

The report explains the design, experiments, results and limitations. This guide covers setup and use.

## Start with the prepared library

The default pipeline uses a 75-frame MERT encoder, one Dense checkpoint trained on the full SHS subset and an INT4 DuckDB library. When upgrading from the 25-frame pipeline, keep the old seed and working library separate. Rebuild the index from the original audio and reimport personal recordings.

1. Download the [original MERT L9 export](https://drive.google.com/file/d/1vzcyFxUnKU82LvzA71A2mP722p-BWdSn/view?usp=drive_link) to `data/onnx/mert-l9.onnx`.
2. Use the included [Dense checkpoint](models/pool5_int4.npz). If you have the matching Pooling 5 seed, put it at `data/music.duckdb`. Otherwise build a [custom library](#2-search-your-own-music) or [rebuild Covers80](#4-run-the-covers80-benchmark).
3. Run these commands from the repository root in Linux or WSL 2.

```bash
make image
make encoder
make serve
```

After conversion, `make encoder` verifies the existing `mert-l9-pool5.onnx` by its SHA-256 digest. The original export is only needed to generate it.

Open [localhost:8080](http://localhost:8080). The seed holds metadata and vectors. To enable playback, supply the original Covers80 MP3s at `data/audio/coversongs/covers32k/` before starting the service. The first launch creates a [persistent working library](#library-management) in `data/library/`.

## 1. Develop in Docker

Run commands from the repository root in a Linux or WSL 2 shell. The host needs GNU Make, Docker with [Compose GPU support](https://docs.docker.com/reference/compose-file/container-spec/#gpus), an x86-64 CPU and an NVIDIA GPU with a compatible driver.

- On Windows, enable [Docker Desktop's WSL 2 backend](https://docs.docker.com/desktop/features/gpu/) and [integration with your distribution](https://docs.docker.com/desktop/features/wsl/). Keep the checkout in the Linux filesystem.
- On Linux, configure Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

The [development image](Dockerfile) supplies Ubuntu 24.04, CUDA 12.8.1, cuDNN 9.7.1, GCC, CMake, Ninja, GDB and clang-format. All compilation and testing run inside Docker.

```bash
make image
make run CMD=nvidia-smi
make test
```

The first build needs internet access. CMake [FetchContent](cmake/Dependencies.cmake) downloads pinned archives for CLI11, rapidcsv, GoogleTest plus [spdlog, cpp-httplib, nlohmann/json and DuckDB](cmake/Server.cmake) and [ONNX Runtime GPU 1.22.0](cmake/OnnxRuntime.cmake). The standard tests work without a model download or research data. CTest adds a real audio search when the sample MP3, model and Covers80 index are present.

### Daily commands

| Command | Action |
|---|---|
| `make` or `make build` | Configure and incrementally compile the C++ and CUDA targets. |
| `make test` | Build and run CTest. Use `make test ARGS='-R help'` for just the four CLI help tests. |
| `make clean` | Clean compiled targets while keeping downloaded dependencies and data. |
| `make shell` | Open Bash in the GPU container. Type `exit` to leave. |
| `make run CMD='music_search --help'` | Run a command in the development environment. |
| `make image` | Refresh the development image from the host after a toolchain change. |
| `make web` | Build the static browser client in Docker without using a GPU. |
| `make serve` | Start the browser app with the local library and GPU search service. |
| `make e2e` | Run Playwright against the running service. |
| `make release` | Build the deployment image from the host. |

The [Makefile](Makefile) runs development commands in a [temporary Compose container](https://docs.docker.com/reference/cli/docker/compose/run/) with your Linux user and group IDs. [Compose](compose.yaml) mounts this checkout at `/workspace`. Edits, build outputs and files in `data/` persist on the host. Use paths relative to the checkout for file arguments.

The [dev preset](CMakePresets.json) uses the visible GPU, debug symbols and a separate `build/docker/` directory. After switching GPU architectures, run `make build BUILD_ARGS=--clean-first` to recompile the CUDA kernels. The `index`, `search`, `benchmark`, `encode` and `train` targets build the tools first. Pass their options with `ARGS`, for example `make search ARGS='"data/my query.wav" --top 5'`.

### VS Code

Open the Linux checkout in VS Code and select **Dev Containers: Reopen in Container**. The [Dev Container configuration](.devcontainer/devcontainer.json) uses the same Compose service, runs `make build` on creation and configures C++ IntelliSense from `build/docker/compile_commands.json`. In the [Dev Container](https://code.visualstudio.com/docs/devcontainers/create-dev-container) terminal, Make runs development commands directly in the active container.

## 2. Search your own music

This section is optional when using the prepared library.

**[Download mert-l9.onnx from Google Drive](https://drive.google.com/file/d/1vzcyFxUnKU82LvzA71A2mP722p-BWdSn/view?usp=drive_link)** (about 242 MiB).

```bash
mkdir -p data/onnx data/music
```

Save the download as `data/onnx/mert-l9.onnx`. Put one or more recordings in `data/music/` and a separate query in `data/query.wav`. For a quick test, you can use a recording from the music folder as the query. Use MP3, WAV, FLAC or Ogg files with at least five seconds of audio each.

Run `make encoder` to derive `data/onnx/mert-l9-pool5.onnx` from the original export. The repository includes the [learned retrieval weights](models/pool5_int4.npz). Build a local index once for your collection. Repeat the search command for each query. Rebuild the index when you change the collection or the retrieval weights.

```bash
make index ARGS='--folder data/music --database data/native/mine.duckdb'
make search ARGS='data/query.wav --start 0 --top 10 --database data/native/mine.duckdb'
```

Each result gives the rank, track ID, similarity score, suggested start and end times in seconds, and recording name. The engine reads five seconds starting at `--start`. Pass several query paths in one command to reuse the model and index. Interactive search includes the source recording when it is in the index.

### Search in the browser

Use the same Docker workflow for the web app. The frontend build uses a separate Node container. A local Node installation is optional.

```bash
make web
make serve ARGS='--database data/native/mine.duckdb'
```

Open [Music Search on localhost](http://localhost:8080). Select **Record audio** and record for at least five seconds. Select **Stop recording** when you finish. You can also upload an audio file or open **Library** and select **Use as query** on a recording. All three inputs use the same waveform editor. Drag the highlighted five-second window, preview the selection and select **Search library**. Only the selected five seconds are sent to the server. Choose a result to hear the estimated match. The player can also seek through the full recording. Browser microphone access requires localhost or HTTPS and permission from the user.

For the existing Covers80 collection, put the audio files under `data/audio/coversongs/covers32k/`. If you already have `data/music.duckdb`, skip the first line. Otherwise the first command needs the cached features described in section 4.

```bash
make index
make serve
```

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

The server copies the seed database and available indexed audio once. With the complete Covers80 audio folder, allow about 833 MiB for the initial working copy. All browser tabs connected to this server share that copy. The default layout keeps the source and working files separate.

| Path | Purpose |
|---|---|
| `data/music.duckdb` and `data/audio/coversongs/covers32k/` | Read-only sources for initialization and reset |
| `data/library/music.duckdb` | Persistent catalog, per-recording metadata and frame vectors |
| `data/library/audio/` | Managed copies of the audio, named by content hash |

Keep the entire working directory on a persistent volume. Only one server can own it at a time. To back it up, stop the server and copy the entire directory, including its hidden files. A custom seed such as `--database data/native/mine.duckdb` uses `data/native/mine.library/` by default. Select a different, dedicated directory with `--library DIR`. Use a separate directory for each seed. Changing the seed or restarting the container leaves the working copy intact.

Supply `--audio-root DIR` before initialization to override the seed audio directory. If some audio is unavailable, its recordings remain searchable without playback. To enable playback later, mount the audio and start with a new `--library` directory, or back up your working copy and reset it. Reset requires a closed seed database and at least as many accessible source files as the previous initialization.

Only new recordings go through MERT. The importer skips byte-identical files, reports invalid files individually and updates search once per batch. Closing the dialog does not stop an import. A server restart interrupts an unfinished batch. The server prepares the replacement GPU gallery before committing an update, so it needs temporary memory for both galleries. The GPU figure in the dialog covers the resident frame vectors alone. Model and workspace allocations are additional. Removing a recording frees its unshared audio file. DuckDB can retain allocated space after deleting rows.

#### Maintaining a CLI seed

The CLI manages the source index separately. To update a custom seed from its folder, stop the server and run the original `make index` command. The [database layer](modules/database) tracks hashes, works, recordings and one BLOB per recording with 544 bytes per frame. Unchanged recordings reuse their embeddings. A recording ID stays stable while its relative path stays the same.

Use `make index ARGS='--folder data/music --database data/native/mine.duckdb --prune'` to remove missing entries from the seed after intentionally removing or renaming source files. CLI builds require a nonempty folder and roll back on failure. Use a new database path after changing the model, metric or source root. To use a rebuilt seed in the browser, choose a fresh working directory or reset after backing up your changes.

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
curl --fail -H 'Content-Type: audio/wav' --data-binary @data/five-seconds.wav \
  http://127.0.0.1:8080/api/search
```

This is a local application. It has no accounts or access control. Only mount trusted libraries and recordings you intend to make available to the listener.

### GPU compatibility

Use the same `mert-l9-pool5.onnx` across supported GPUs. The file contains the model graph and weights in standard ONNX format (opset 17). [ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/) selects the implementation of each operation for the available hardware.

The current search application requires an NVIDIA GPU. The [encoder](modules/audio/encoder.cc) uses the [CUDA execution provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), and the [DTW search](modules/cuda) uses CUDA kernels. When switching GPU architectures, keep the model file. Use a deployment image that supports the target GPU or rebuild the development binaries with `make build BUILD_ARGS=--clean-first` on the new machine.

### Encoder format and integrity

This project exports the first nine transformer layers of [MERT-v1-330M by Li et al.](https://huggingface.co/m-a-p/MERT-v1-330M) to ONNX. The export retains the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/). The [conversion tool](tools/pool5.mjs) changes the final grouping from 15 to 5 and preserves the pretrained weights. The input is 24 kHz `audio` of shape `[1, 120080]`. The output `frames` has shape `[1, 75, 1024]`. The application checks the encoder and checkpoint hashes against the seed.

You can check the downloaded file against the SHA-256 digest of the original export.

```bash
echo 'afb783a9691f6151d5c5bd4f10d1ab4327ce3f875a6596c89327ddfe6d9487ba  data/onnx/mert-l9.onnx' | sha256sum -c -
```

## 3. Build a deployment image

The [multi-stage Dockerfile](Dockerfile) compiles a Release build using the same toolchain as development. Its final stage contains the four executables, runtime libraries, manifests and retrieval weights. Mount `data/` for the encoder, audio and index. The [build context](.dockerignore) excludes local data, build outputs and Git history.

```bash
make release
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/app/data" music_search:local \
  build --folder data/music --database data/native/mine.duckdb
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/app/data:ro" music_search:local \
  search data/query.wav --start 0 --top 10 --database data/native/mine.duckdb
```

Skip the index build if section 2 already produced `data/native/mine.duckdb`. The image runs `music_search` by default. To run the other tools, set `--entrypoint music_search_encode` or `--entrypoint music_search_train` before the image name.

Run the web app with a read-only seed and one writable host directory. The example shares the default working copy with `make serve`. Stop the development server first. For a custom seed add `--database data/native/mine.duckdb` and mount its own working directory at `/app/library`.

```bash
mkdir -p data/library
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -p 127.0.0.1:8080:8080 -v "$PWD/data:/app/data:ro" \
  -v "$PWD/data/library:/app/library" \
  --entrypoint music_search_server music_search:local --host 0.0.0.0 --library /app/library
```

The deployment build targets multiple GPU architectures because the image builder can run without a GPU. To build for one [compute capability](https://developer.nvidia.com/cuda/gpus), run a command such as `make release CUDA_ARCHITECTURES=89`.

## 4. Run the Covers80 benchmark

Place the original 160 MP3s under `data/audio/coversongs/covers32k/`. The [catalog](assets/covers80.csv) and [five-second crops](assets/queries.csv) fix the evaluation. Use the included [Dense checkpoint](models/pool5_int4.npz).

```bash
make encode
make index
make benchmark ARGS='--output build/rankings.csv'
```

The encoder writes temporary unprojected features to `data/native/features/`. Building creates `data/music.duckdb`. With the seed and MP3s present, run just the last command. It reads the original MP3s directly. Pass `--features data/native/features` to use the cached queries instead. The benchmark ranks the opposite 80 recordings for each of 1,600 queries. The [measured run](results/pool5_int4/README.md) ranked 920 queries first and placed 1,199 in the top ten. The [reference predictions](results/pool5_int4/rankings.csv) include ranks and playback intervals. The service only needs the seed database, model files and optional playback audio.

## 5. Refit the Dense metric

Place the 52 original SHS Parquet shards in `data/shs/corpus/` under a fresh checkout. The [manifest](assets/shs_split.csv) supplies identifiers and work membership. The run uses all 2,400 eligible recordings, including works whose titles may overlap Covers80. The frozen MERT export is the only initial model. The loader ignores archived checkpoints.

```bash
make prepare
make pack ARGS='--discard-intermediate'
make train ARGS='data/native/refit.npz 7 42'
make encode
make index ARGS='--method data/native/refit.npz --database data/native/refit.duckdb'
make benchmark ARGS='--database data/native/refit.duckdb --output build/refit.csv'
```

- `make prepare` enables [FFmpeg](cmake/ShsAudio.cmake) only for the offline importer. CMake FetchContent pins the source and verifies its digest. The importer decodes M4A from Parquet and saves temporary FP16 frames under `data/shs/pool5/`.
- `make pack` fits per-coordinate statistics on the full SHS subset and writes normalized INT4 inputs under `data/shs/int4/`. The optional flag removes each intermediate only after verifying its packed copy. The source audio stays intact.
- `make train` starts Dense from the identity matrix. It refuses to overwrite an existing checkpoint. The server uses `models/pool5_int4.npz` by default. To serve a new fit, run `make serve ARGS='--database data/native/refit.duckdb'`.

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
