"""Layer-by-layer MERT retrieval with fixed preprocessing and DTW."""

from pathlib import Path

from dataset import DATA

RESULTS = Path(__file__).parent / "results"
CACHE = DATA / "layer_scan"
LAYERS = range(1, 25)
