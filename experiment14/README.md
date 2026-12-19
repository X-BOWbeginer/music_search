# Learning a diagonal metric on SHS

[Report](report.md) · [Training](train.py) · [Metric and alignment](model.py) · [Data](data.py) · [Fold assignments](results/splits.csv)

## Model

Use the frozen MERT-v1-330M layer 9 outputs, the original Covers80 development statistics and the existing one-second-hop method C index. For each normalized query frame or fused reference frame $x$, apply

$$
f_\theta(x) = \frac{\exp(\theta)\odot x}{\lVert \exp(\theta)\odot x\rVert_2}.
$$

The 1,024 trainable log gains start at zero. Applying gains **after** reference fusion lets us reuse the frozen index and keeps the default system identical at initialization. Applying them to every window before fusion would change each window's normalization and give a different model.

For a given direction, a batch contains one five-second query per training work. The positive is the entire other recording of the same work. The negative is the highest-scoring incorrect training recording in that direction. Every update recomputes the best constrained subsequence DTW alignments and the hardest negative. The loss is the batch average of

$$
\max(0, 0.1 + S(q,n) - S(q,p))
$$

plus $0.01$ times the mean squared log gain. We differentiate the cosine scores along the selected paths while holding the discrete decisions fixed for that update. The training labels contain no timestamps. The existing GPU kernel supplies the best endpoints. A CPU traceback uses at most the last 49 reference frames because a 25-frame query can advance at most twice per step. Training checks the reconstructed scores against the search scores at each update.

## Sampling and evaluation

- Use the [local SHS manifest](../shs_transfer/results/tracks.csv). Seed 42 assigns the 50 query works to five folds. Only the 40 training works supply queries, positives and negatives in a fold. The 10 existing distractor works never contribute gradients.
- Read intact five-second blocks from the experiment 8 layer-9 full-track cache, which concatenates five-second encoder passes. Keep blocks with at least eight of ten half-second bins above RMS 0.003. Discard incomplete blocks. This yields a pool of 4,695 crops across both versions of the 50 works.
- Sample 12 distinct blocks per training recording per epoch. Blocks may recur in later epochs. Shuffle 24 batches per epoch across both directions. Each fold sees 960 triplets per epoch. The full fit sees 1,200.
- Fit with Adam at learning rate 0.01 for eight epochs. Keep the final epoch for every run. There is no test-driven checkpoint selection. The five folds start from separate all-zero vectors. The final fit also starts from zero.
- Evaluate the three original independent five-second queries per source recording using the experiment 12 cache. Retain the original stable gallery order. The 60-candidate gallery supports direct comparison with the earlier benchmark. A second gallery excludes every training work.
- In [predictions.csv](results/predictions.csv), fold 0 denotes the frozen system, folds 1–5 the out-of-fold models and fold −1 the final refit. The history records online training metrics against training works only.

## Reproduce

Run from the project root with the existing uv environment, CUDA GPU, local SHS audio and the caches from experiments 5, 8 and 12. These commands replace only the outputs in this experiment's results directory.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:CUDA_PATH="$PWD/.venv/Lib/site-packages/torch"
$env:PATH="$env:CUDA_PATH/lib;$env:PATH"
uv run --offline --no-sync --with cupy-cuda12x==13.6.0 python -B -u -m experiment14.train
uv run --offline --no-sync python -B -m experiment14.evaluate
uv run --offline --no-sync python -B -m experiment14.plot
$env:OPENBLAS_NUM_THREADS='4'
uv run --offline --no-sync python -B -u -m experiment14.check
```

## Use the fitted weights

[weights.npy](results/weights.npy) contains the 1,024 positive float32 gains from the full refit. Their geometric mean is one. The [CSV export](results/weights.csv) uses zero-based coordinate indices. Each fold has its own file named `fold_1.npy` through `fold_5.npy`. Keep the original index for the baseline. Apply the full refit to a separate copy of the fused reference frames and to every query frame before cosine similarity and DTW.

```python
import numpy as np

def apply_metric(frames, weights):
    weighted = frames * weights
    norms = np.linalg.norm(weighted, axis=-1, keepdims=True)
    return weighted / np.maximum(norms, 1e-12)

weights = np.load("experiment14/results/weights.npy")
query = apply_metric(query_frames, weights)
reference = apply_metric(fused_reference_frames, weights)
similarity = query @ reference.T
```
