"""Independent tests of cross-version consistency in frozen MERT."""

from pathlib import Path

from dataset import DATA

RESULTS = Path(__file__).parent / "results"
CACHE = DATA / "mert_probe"
CHANNELS = 1024
LAYERS = 24
N_SELECTED = 32
SEED = 42
