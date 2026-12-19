# Five-second cover song retrieval

Search the Covers80 recordings with a five-second audio clip. The frozen C-L9 system uses MERT-v1-330M layer 9, development-set Z-scores, uniform fusion of overlapping five-second windows at one-second intervals and constrained subsequence DTW. It returns a ranked list with a suggested playback interval for each recording.

[Project report](docs/final_report.md) · [Benchmark protocol](docs/benchmark.md) · [Recorded metrics](results/metrics.csv) · [SHS model selection](models/selection.json)

**Results on 1,600 five-second Covers80 queries.** SHS validation selected a directly trained dense matrix. In the [three-seed study](docs/final_report.md#9-how-large-should-the-correction-be), it reached 49.81% R@1, 69.56% R@10 and 0.5662 MRR with title filtering. Using all eligible SHS works, including matching titles, gave 51.19% R@1, 70.96% R@10 and 0.5807 MRR. [See both benchmarks](results/rank_study/ranks.png).

The [earlier single-seed comparison](results/covers80.png) used a fixed rank of 32 and the same title-filtered SHS normalization. It raised R@1 from 35.81% to 46.69%, R@10 from 59.25% to 66.19% and MRR from 0.4353 to 0.5365.

On the same queries, the strongest of [five CoverHunter configurations](docs/final_report.md#11-coverhunter-on-the-same-five-second-queries) reached 22.56% R@1, 49.88% R@10 and 0.3230 MRR. With whole recordings as queries, the published checkpoint reached 91.88% R@1 in a separate check.

## Directory guide

| Path | Contents |
|---|---|
| [music_search](music_search) | Audio preparation, encoder, C-L9 search, metric learning, evaluation and verification |
| [assets](assets) | Covers80 pairs, query timestamps, frozen legacy calibration and regression ranks |
| [models](models) | Reusable learned transformations and the selection made on SHS |
| [results](results) | Splits, training history, rankings, paired intervals and CPU replay |
| [tests](tests) | Deterministic grid, path, sampling and gradient tests |
| [docs](docs) | Report, project proposal, course handouts and editable PlantUML figures |
| `data/` | Local recordings, pinned MERT, SHS Parquet shards, feature caches and search index. Excluded from Git. |

## Environment

Use Python 3.11, uv and an NVIDIA GPU. The lock file supports Linux x86-64 and Windows x64 with PyTorch for CUDA 12.8.

### Linux and WSL 2

Run these commands in Bash from the repository root. On WSL, keep the checkout on the Linux filesystem. The Linux virtual environment is independent of the Windows one.

```bash
export PATH="$HOME/.local/bin:$PATH"
uv sync --locked --extra coverhunter
source scripts/activate-linux.sh
python -m unittest discover -s tests -v
```

For subsequent sessions, run `source scripts/activate-linux.sh` from the repository root. The script exposes the environment's NVIDIA libraries to CuPy and native tools. For an existing migrated cache, no data download, feature extraction or retraining is required.

```bash
python -m music_search.search query.wav --start 0 --method rank_filtered --top 5
```

The optional native toolchain uses `$HOME/.local/opt/cuda-12.8.1` for the CUDA compiler and `$HOME/.local/opt/onnxruntime-linux-x64-gpu-1.22.0` for ONNX Runtime C++. Set `CUDA_HOME` and `ONNXRUNTIME_ROOT` before sourcing the script to use other installations. The Python environment supplies cuBLAS and cuDNN. The native development tools are installed separately from uv.

### Windows

Run the commands from the repository root in PowerShell. CuPy uses the CUDA libraries distributed with PyTorch.

```powershell
uv sync --frozen
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:CUDA_PATH="$PWD/.venv/Lib/site-packages/torch"
$env:PATH="$env:CUDA_PATH/lib;$env:PATH"
$env:PYTORCH_CUDA_ALLOC_CONF='backend:cudaMallocAsync'
uv run --no-sync python -m unittest discover -s tests -v
```

## Run a search

With the local caches available, supply a file readable by libsndfile and the start time of a five-second excerpt. The first search builds a local index for that parameter set. The search command considers all 160 recordings, so it can also return the source recording. The benchmark uses a separate opposite-side gallery for every query.

```powershell
uv run --no-sync python -m music_search.search "query.wav" --start 0 --top 5
uv run --no-sync python -m music_search.search "query.wav" --method selected
```

The default `C-L9` uses the original frozen calibration. The `selected` option loads the method chosen by validation on SHS and its own SHS calibration. For a matched comparison, use the benchmark tables.

## Rebuild inputs and train

The commands skip available feature files. Keep the data directory local. Rebuild the relevant caches after changing the checkpoint, sample rate, crop schedule or encoder settings.

```powershell
uv run --no-sync python -m music_search.inputs
uv run --no-sync python -u -m music_search.download
uv run --no-sync python -u -m music_search.shs
uv run --no-sync python -u -m music_search.covers
uv run --no-sync python -u -m music_search.train
```

The input command checks the model and Covers80 archive against pinned checksums. The downloader fetches the [SHS100K-A2A corpus and labels](https://huggingface.co/datasets/Wissam42/SHS100K-A2A/tree/c03fd2822b509053a25b42b8cbdbd582e683e736) plus [recording metadata](https://github.com/NovaFrost/SHS100K/tree/afabd073ebb71b4e0f75a70c2d44beb4888ccb26). It skips the duplicate query audio. Each of the 52 corpus files is validated against its published SHA-256. The SHS encoder can run concurrently with the downloader using `--wait`.

On the reference RTX 4060 Ti, downloading SHS took 4 min 48 s, building the SHS features took 28 min 26 s and building Covers80 features took about 14 min. Those stages ran concurrently. Once the features were cached, model selection and all refits took 4 min 39 s. The three GPU benchmark tables took another 24 s. To reuse the features, start at `music_search.train`.

## Reproduce the benchmark

The benchmark consumes the saved model files and the Covers80 features. Training and evaluation have separate entry points. Evaluation never updates model parameters.

```powershell
uv run --no-sync python -u -m music_search.benchmark
uv run --no-sync python -u -m music_search.verify
uv run --no-sync python -m music_search.plot
```

See [the protocol](docs/benchmark.md) for overlap handling, model selection, query counts and the historical comparison. The Git tag `pre-consolidation` identifies the research code snapshot before the workspace cleanup. Raw audio and large intermediate tensors are outside version control.

## Reproduce the rank study

This follow-up compares diagonal gains, eight residual ranks and a direct dense matrix in two training pools. See the [title-filtered benchmark](results/rank_study/filtered.csv), [all-recording benchmark](results/rank_study/all.csv) and [paired differences](results/rank_study/paired.csv). The same SHS validation decision governs both tables.

After preparing the inputs above, run the following commands. The first step refits 60 models and uses the cached embeddings. The second step scores the fixed Covers80 queries. Model selection uses only SHS validation scores.

```powershell
uv run --no-sync python -u -m music_search.rank_study
uv run --no-sync python -u -m music_search.rank_benchmark
uv run --no-sync python -u -m music_search.verify --rank-study
uv run --no-sync python -m music_search.plot --rank-study
```

The intermediate checkpoints are local to `data/rank_study/`. With unchanged inputs and settings, add `--resume` to the training command to skip complete variants and recover the model, Adam and sampling state after the last saved epoch. Add `--resume` to the benchmark command to reuse complete pool rankings and matching archived predictions. Omit these flags after changing inputs or training settings.

Use `--method rank_filtered` or `--method rank_all` with the search command for the two exported seed-42 models. The earlier `selected` option still loads the original single-seed model.

## Reproduce the training size study

The [scaling protocol](docs/benchmark.md#training-set-size-and-optimization) uses 24 to 40 training works at a fixed update budget. With the same SHS and Covers80 caches, run these commands in sequence.

At 693 updates, increasing the training set from 24 to 40 works improved Covers80 R@1 by 2.94 percentage points and MRR by 0.0271. See the [learning curves](results/scaling/scaling.png) and [weight and loss trajectories](results/scaling/dynamics.png).

```powershell
uv run --no-sync python -u -m music_search.scaling
uv run --no-sync python -u -m music_search.scaling_results
uv run --no-sync python -m music_search.plot --scaling
```

Training resumes from completed epochs under `data/scaling/`. Keep the inputs and settings unchanged when resuming. Add `--cpu-cache` to the first command if GPU memory is limited. Each local snapshot contains a Dense matrix and all validation ranks. The [epoch log](results/scaling/training.csv) records optimization and validation measures. The [summary](results/scaling/summary.csv) compares checkpoints at epochs 7 and 30 across both collections.

## Run CoverHunter locally

Use the PowerShell environment above with `data/covers80.tgz` in place. The first command installs optional dependencies. The build verifies the upstream code and pretrained checkpoint and caches the index in `data/coverhunter/`. It needs no SHS features or new training.

```powershell
uv sync --frozen --extra coverhunter
uv run --no-sync python -u -m music_search.coverhunter --build
uv run --no-sync python -m music_search.coverhunter .\song.mp3 --start 15 --mode local-repeat --top 5
```

The search command ranks all 160 recordings. It prints the winning reference block in seconds. Use the default `padded` for the published block settings or `local-repeat` for the strongest five-second adaptation in this experiment. The [protocol](docs/benchmark.md#coverhunter-comparison) explains all five modes.

To replay the matched benchmark, first complete the Covers80 cache and the rank study above. Evaluation checks every query offset and replays the three Dense refits in each training pool plus the title-filtered frozen control. See [scores](results/coverhunter/metrics.csv), [paired differences](results/coverhunter/paired.csv) and [the chart](results/coverhunter/comparison.png).

```powershell
uv run --no-sync python -u -m music_search.hunter_benchmark
uv run --no-sync python -m music_search.plot --coverhunter
```
