"""External transfer of the frozen Covers80 retrieval rules to SHS100K."""

from pathlib import Path

CACHE = Path("data/shs_sample")
RESULTS = Path(__file__).parent / "results"
SEED = 42
SIZE = 60
LAYERS = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 18, 24)
