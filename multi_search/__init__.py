"""Symmetric segmentation with one width and hop per retrieval run."""

from pathlib import Path

from dataset import DATA, RATE

RESULTS = Path(__file__).parent / "results"
CACHE = DATA / "multi_search"
WIDTH = 5
WIDTHS = (2.5, 5, 10)
OVERLAPS = (0, 50, 75)


def cache_dir(width):
    return CACHE if width == WIDTH else CACHE / f"{width:g}s"


def hop(overlap, width=WIDTH):
    if overlap not in OVERLAPS:
        raise ValueError("Unknown overlap percentage")
    return round(width * RATE * (100 - overlap) / 100)


def starts(samples, overlap, width=WIDTH):
    """Return every complete window, starting at local sample zero."""
    return range(0, samples - round(width * RATE) + 1, hop(overlap, width))
