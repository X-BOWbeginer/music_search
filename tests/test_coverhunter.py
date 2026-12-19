"""Check CoverHunter time grids, input lengths and recording-level aggregation."""
import unittest

import numpy as np

from music_search.coverhunter import LONG, SHORT, local_blocks, model_input, official_blocks
from music_search.encoder import FPS
from music_search.hunter_benchmark import score_gallery


class CoverHunterTest(unittest.TestCase):
    def test_official_tail_and_padding(self):
        short = np.zeros((SHORT, 96))
        block = official_blocks(short, 5)
        self.assertEqual(block.shape, (1, LONG, 96))
        np.testing.assert_array_equal(block[0, :SHORT], short)
        self.assertTrue((block[0, SHORT:] == -100).all())
        full = np.zeros((2 * LONG, 96))
        self.assertEqual(len(official_blocks(full, 270)), 1)
        self.assertEqual(len(official_blocks(full, 270.01)), 2)

    def test_query_pooling(self):
        clip = np.repeat(np.arange(SHORT, dtype=float).reshape(1, SHORT, 1), 96, axis=2)
        direct = model_input(clip, "direct")
        np.testing.assert_array_equal(direct[0, :, 0], np.arange(1, 123, 3))
        padded = model_input(clip, "pad")
        self.assertEqual(padded.shape, (1, 1125, 96))
        self.assertTrue((padded[0, 42:] == -100).all())
        repeated = model_input(clip, "repeat")
        self.assertAlmostEqual(repeated[0, 41, 0], (123 + 124 + 0) / 3, places=5)
        self.assertEqual(repeated[0, -1, 0], 123)

    def test_local_tail(self):
        cqt = np.arange(SHORT + 30, dtype=float).reshape(-1, 1)
        blocks, starts = local_blocks(cqt)
        np.testing.assert_allclose(starts, [0, 1, 1.2])
        np.testing.assert_array_equal(blocks.max(axis=1), np.zeros((3, 1)))
        self.assertEqual(cqt[-1, 0], SHORT + 29)

    def test_max_over_all_block_pairs(self):
        queries = [np.eye(2), np.array([[-1., 0.]])]
        gallery = ["a", "b"]
        data = {"a": {"official": np.array([[0.6, 0.8], [0., 1.]])},
                "b": {"official": np.array([[1., 0.]])}}
        paths = score_gallery(queries, gallery, data, {"a": 350, "b": 117}, "official")
        np.testing.assert_array_equal(paths[:, :, 0], [[1., 1.], [0., -1.]])
        np.testing.assert_array_equal(paths[0, 0, 1:] / FPS, [135, 270])
        np.testing.assert_array_equal(paths[0, 1, 1:] / FPS, [0, 117])


if __name__ == "__main__":
    unittest.main()
