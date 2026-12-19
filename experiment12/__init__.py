"""Single-layer comparisons for uniform reference fusion."""
from pathlib import Path

from experiment11.encode import OFFSETS

LAYERS = tuple(range(5, 12))
PHASES = OFFSETS[5]
CACHE = Path("data/experiment12")
OUTPUT = Path(__file__).parent / "results"
