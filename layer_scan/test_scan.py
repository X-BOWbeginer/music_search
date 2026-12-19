"""Regression tests for GPU path equivalence and the pair screening rules."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import torch


@unittest.skipUnless(importlib.util.find_spec("cupy") and torch.cuda.is_available(),
                     "Requires the optional CuPy runtime and a CUDA device")
class ScanTest(unittest.TestCase):
    def test_alignment(self):
        from frame_processing.benchmark import align as cpu
        from layer_scan.gpu import align

        rng = np.random.default_rng(4)
        queries = np.cumsum([0]+[25, 50, 100]*5)
        songs = np.cumsum([0, 400, 512, 513, 1000, 1200, 2976])
        sim = rng.uniform(-1, 1, (queries[-1], songs[-1])).astype("float32")
        for x in (sim, np.round(sim), np.ones_like(sim)):
            scores = align(torch.from_numpy(x).cuda(), queries, songs).cpu().numpy()
            np.testing.assert_allclose(scores, cpu(x, queries, songs), atol=1e-12, rtol=0)

    def test_stable_ranks(self):
        from layer_scan.fusion import ranks

        scores = np.array([[.7, .7, .1], [.2, .8, .2]])
        np.testing.assert_array_equal(ranks(scores, np.array([1, 2])), [2, 3])

    def test_late_path(self):
        from layer_scan.fusion import late

        first = np.array([[[[.2, 1, 4], [.8, 7, 9]]]])
        second = np.array([[[[.6, 3, 6], [.4, 5, 7]]]])
        with patch("layer_scan.fusion.load_scores", side_effect=[first, second]):
            out = late("dev", [6, 12], "z")
        np.testing.assert_allclose(out, [[[[.4, 3, 6], [.6, 7, 9]]]])


if __name__ == "__main__":
    unittest.main()
