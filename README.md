# Five-second cover song retrieval

Search the Covers80 recordings with a five-second audio clip. The frozen C-L9 system uses MERT-v1-330M layer 9, development-set Z-scores, uniform fusion of overlapping five-second windows at one-second intervals and constrained subsequence DTW. It returns a ranked list with a suggested playback interval for each recording.

[Project report](docs/final_report.md) · [Benchmark protocol](docs/benchmark.md) · [Recorded metrics](results/metrics.csv) · [SHS model selection](models/selection.json)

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

Use Python 3.11 on Windows x64 with uv and an NVIDIA GPU. Run the commands from the repository root in PowerShell. The lock file pins PyTorch for CUDA 12.8. CuPy uses the CUDA libraries distributed with PyTorch.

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

## Reproduce the benchmark

The benchmark consumes the saved model files and the Covers80 features. Training and evaluation have separate entry points. Evaluation never updates model parameters.

```powershell
uv run --no-sync python -u -m music_search.benchmark
uv run --no-sync python -u -m music_search.verify
uv run --no-sync python -m music_search.plot
```

See [the protocol](docs/benchmark.md) for overlap handling, model selection, query counts and the historical comparison. The Git tag `pre-consolidation` identifies the research code snapshot before the workspace cleanup. Raw audio and large intermediate tensors are outside version control.
