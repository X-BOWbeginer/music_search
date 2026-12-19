"""Mean-pooled segment retrieval E-J."""

from pathlib import Path

from dataset import DATA

CACHE = DATA / "segment_search" / "means"
RESULTS = Path(__file__).parent / "results"
WINDOWS = (2, 5, 10, 20, 30)
