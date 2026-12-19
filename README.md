# Short-passage music search

[Experiments 1–4](report.md) · [Experiment 5](frame_processing/report.md) · [Experiment 6](layer_scan/report.md) · [Offline benchmark explorer](results/benchmark.html) · [Earlier configurations](results/tables.md) · [Short-query metrics](results/test_metrics.csv) · [Layer and whole-track metrics](results/probe_metrics.csv)

The first six experiments use the same Covers80 split, crop centers and MERT-v1-330M checkpoint. [Experiment 7](shs_transfer/report.md) applies the frozen settings to a small external SHS100K sample. Run all commands from this directory on Windows x64 with Python 3.11, uv and a CUDA 12.8 compatible NVIDIA driver.

| Experiment | Representation | Results |
|---|---|---|
| [A–D · Frame search](frame_search/README.md) | MERT, CENS, coordinate selection and mixed representations matched by sliding cosine or subsequence DTW | [Chinese report](frame_search/report.md) · [Baseline metrics](frame_search/results/metrics.csv) · [DTW extension](frame_search/results/probe_metrics.csv) |
| [E–J · Segment search](segment_search/README.md) | MERIT heads and raw MERT on mean-pooled windows | [Chinese report](segment_search/report.md) · [Comparison](segment_search/results/comparison.csv) |
| [K–M · Multi-segment search](multi_search/README.md) | Symmetric 2.5, 5 and 10 s windows at three overlaps, with sliding cosine, FAISS offset voting and DTW | [Original 5 s report](multi_search/report.md) · [Length study](multi_search/length_report.md) · [Metrics](multi_search/results/length_metrics.csv) |
| [4 · MERT probes](mert_probe/README.md) | Cross-version consistency of layers, coordinates and learned directions, with synthetic pitch-order controls | [Chinese report](mert_probe/report.md) · [Results](mert_probe/results/directions.csv) |
| [5 · Frame post-processing](frame_processing/README.md) | Single layers, R512 and all 24,576 dimensions with centering, scaling, PCA and whitening before DTW | [Chinese report](frame_processing/report.md) · [Metrics](frame_processing/results/metrics.csv) |
| [6 · Layer scan](layer_scan/README.md) | All 24 layers before and after standardization, with shared and independent DTW paths for layer combinations | [Chinese report](layer_scan/report.md) · [Metrics](layer_scan/results/metrics.csv) |
| [7 · External transfer](shs_transfer/README.md) | SHS100K-A2A, 50 query works with 60 candidates, fixed Covers80 parameters | [Chinese report](shs_transfer/report.md) · [Metrics](shs_transfer/results/metrics.csv) |
| [8 · Specialist models](experiment8/README.md) | Compare local alignment with MERIT, CoverHunter and Discogs-VINet | [Report](experiment8/report.md) · [Metrics](experiment8/results/metrics.csv) |
| [9 · Whole-recording inference](experiment9/README.md) | Evaluate one-pass MERT encoding for recordings and queries | [Report](experiment9/report.md) · [Metrics](experiment9/results/metrics.csv) |
| [10 · Encoder context](experiment10/README.md) | Compare reference duration, routing and fusion | [Report](experiment10/report.md) · [Metrics](experiment10/results/metrics.csv) |
| [11 · Multiple time origins](experiment11/README.md) | Five-second queries, shifted MERT windows and four ways of combining them | [Report](experiment11/report.md) · [Metrics](experiment11/results/metrics.csv) |
| [12 · Single layers for method C](experiment12/README.md) | Compare L5 through L11 independently using five time origins and a one-origin control | [Report](experiment12/report.md) · [Metrics](experiment12/results/metrics.csv) |
| [13 · Half-second reference hop](experiment13/report.md) | C-L9 with exact 0.5 s window starts and the same 5 Hz index | [Report](experiment13/report.md) · [Metrics](experiment13/results/metrics.csv) |
| [14 · Triplet learning](experiment14/README.md) | Learn 1,024 frame weights on SHS and evaluate five-second queries by held-out work | [Report](experiment14/report.md) · [Metrics](experiment14/results/metrics.csv) · [Weights](experiment14/results/weights.npy) |

## Setup

Reproduction order is A–D, E–J, K–M including the length sweep, experiment 4, the [frame DTW extension](frame_search/README.md), [experiment 5](frame_processing/README.md), [experiment 6](layer_scan/README.md) and the [consolidated benchmark](results/README.md). The extension and experiment 5 use the development selection from experiment 4.

The existing workspace already contains the environment, downloads and feature caches. On a fresh checkout run the following commands once.

```powershell
uv sync --locked --link-mode copy
uv run --no-sync python download.py
uv run --no-sync python dataset.py
uv run --no-sync python -m segment_search.heads
uv run --no-sync python -m unittest -v
```

[tracks.csv](tracks.csv) holds the canonical manifest. Its column `starts` contains three centers in 16 kHz samples per recording. The first two ID digits identify the song pair. The suffix identifies the official recording list.

Each experiment writes to its own `results/`. For paired comparisons, E–J reads the frame predictions and K–M reads predictions from both earlier experiments. Reproduce them in that order if the prediction files are missing. Keep `data/` local. It contains shared audio and weights, frame caches, `segment_search/means/` and `multi_search/`. Rebuild affected caches after changing the model or preprocessing code.
