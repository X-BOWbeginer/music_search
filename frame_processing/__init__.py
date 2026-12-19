"""Experiment 5: MERT frame post-processing for DTW retrieval."""

from pathlib import Path

from dataset import DATA

CACHE = DATA / "frame_processing"
RESULTS = Path(__file__).parent / "results"
CHANNELS = 1024
DIM = 24 * CHANNELS
