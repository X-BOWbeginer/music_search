# Experiment 8

Open [the report](report.md) or [the offline dashboard](results/index.html). All commands run from the project root in PowerShell. Use the existing uv environment, CUDA-enabled PyTorch, local MERT and MERIT weights, Covers80 split, experiment 5 fit, and experiment 7 audio and manifests.

## Upstream inputs

Skip this section if the model directories are present. Use a fresh destination when rebuilding. The archives contain code and checkpoints. The Windows-safe extraction renames the reserved aux module and adjusts its imports.

```powershell
git clone --no-checkout https://github.com/raraz15/Discogs-VINet.git data/vinet
git -C data/vinet -c core.protectNTFS=false archive --format=zip -o ../main.zip 7975d06eafec59347560893ae9ffb296be608c41
git -C data/vinet -c core.protectNTFS=false archive --format=zip -o ../old.zip 3029d61c6f8e6ef9991acd2f0e4743e748134d9a
uv run --no-sync python -m experiment8.unpack
git clone https://github.com/Liu-Feng-deeplearning/CoverHunter.git data/hunter
git -C data/hunter checkout 8ab82d040f779195ff652afbc624aa3fce2ea6b0
uv run --no-sync --with gdown gdown 1rDZ9CDInpxQUvXRLv87mr-hfDfnV7Y-j -O data/hunter.zip
if ((Get-FileHash data/hunter.zip).Hash -ne 'D1919252E5E43D251D687EC07CEDF9499FF4A4ADDF1F46D8BA10E8A559FDF9D1') { throw 'Unexpected checkpoint archive' }
tar -xf data/hunter.zip -C data/hunter
```

## Run

Feature extraction resumes by filename. Use a fresh cache under data/experiment8 if changing inputs, weights or preprocessing. The metadata step uses range requests for two small manifests in the pinned Discogs-VI archive and checks each CRC. No additional music is needed.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:CUDA_PATH="$PWD/.venv/Lib/site-packages/torch"
$env:PATH="$env:CUDA_PATH/lib;$env:PATH"
uv run --no-sync python -m experiment8.metadata
uv run --no-sync python -m experiment8.audit
uv run --no-sync python -m experiment8.features
uv run --no-sync python -m experiment8.cqt
uv run --no-sync --with typeguard==2.13.3 python -m experiment8.specialists
uv run --no-sync --with typeguard==2.13.3 python -m experiment8.specialists --repeat
foreach ($dataset in 'Covers80','SHS') {
    uv run --no-sync --with cupy-cuda12x==13.6.0 python -m experiment8.benchmark $dataset dtw
    uv run --no-sync python -m experiment8.benchmark $dataset vectors
    uv run --no-sync python -m experiment8.benchmark $dataset repeat
}
uv run --no-sync python -m experiment8.evaluate
uv run --no-sync python -m experiment8.dashboard
```

The six per-query CSV files contain target rank, top prediction, and their scores. The duration code 0 denotes a full track. Region 1 is the middle region and −1 denotes full tracks. The evaluation checks the query set, catalog membership, target IDs, ranks, and prior results. The dashboard embeds the metric table and works offline.
