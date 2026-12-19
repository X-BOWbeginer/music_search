# Pooled segment search

This experiment tests pretrained [MERIT heads](https://huggingface.co/amaai-lab/merit/tree/a85df30eca1ba112eb594285f3ba1d96488e7883) against their unprojected input and the last layer of MERT-v1-330M. Read the [Chinese report](report.md) or open the [window sweep](results/window_sweep.png).

## Reproduce

Follow the [shared setup](../README.md). Run these commands from the project root. A–D predictions must exist for the last evaluation and comparison step.

```powershell
uv run --no-sync python -m segment_search.heads
uv run --no-sync python -m segment_search.encode
uv run --no-sync python -m segment_search.benchmark dev --smoke
uv run --no-sync python -m segment_search.benchmark dev
uv run --no-sync python -m segment_search.benchmark test
uv run --no-sync python -m segment_search.evaluate
uv run --no-sync python -m segment_search.plots
uv run --no-sync python -m segment_search.timing
```

The encoder resumes from per-track files in `data/segment_search/means/`. It checks the shared manifest and layer IDs. Rebuild the cache after changing the model or preprocessing. Test scoring reads the development selection, with no fitting on test records.

## Design

- MERT uses the same independent five-second contexts as A–D. For aligned full seconds we save means of 75 unnormalized frames per layer. The mean of these equal-sized groups equals the full window mean up to rounding. The gallery uses complete integer-second windows at a one-second hop. Each query is independently encoded at its own length.
- Concatenate layers 3, 4, 5, 6 and 23 before the three official projection heads. E, F and G use melody, rhythm and timbre. H mixes melody and rhythm cosine scores at each window before selecting the maximum per track. I and J use the normalized five-layer input and the normalized layer-24 mean, respectively.
- Development selects the melody weight by mean cross-version MRR over all query and window sizes, then the common window by mean MRR across the six methods. Fixed uses this common window. Matched uses query-length windows. Each policy uses the same A–D results without changing their original matching.
- The original [MERIT example](https://github.com/AMAAI-Lab/MERIT) pads or truncates to 30 seconds. This experiment varies the pooling span with fixed encoder context and does not reproduce their triplet test.

## Results

- [Selection](results/selection.json) and [development MRR](results/development.csv)
- [All test trials](results/test_predictions.csv) and [metrics](results/metrics.csv). The column `seconds` gives query length, with zero for the pooled summary. The column `window` gives the reference window length. All time intervals are half-open.
- [A–J comparison](results/comparison.csv), [cross-version ranks](results/cross_ranks.csv) and [paired bootstrap intervals](results/intervals.csv). Resample song pairs 10,000 times with seed 42. The intervals are exploratory and unadjusted.
- [Single-query timings](results/timing.csv) use an already resident GPU bank, ten warmups per direction and method, then 1,080 timed cross-version searches per method. The clock includes vector upload, cosine scoring, per-song maximum and score download. It excludes audio encoding, projection, sorting and retrieving timestamps. H uses the equivalent square-root-weighted concatenation. The timings differ from the full frame pipeline.
