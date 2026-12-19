"""Regression tests for symmetric slicing, offset voting and ranking."""

import unittest

import faiss
import numpy as np

from dataset import RATE
from multi_search import OVERLAPS, WIDTHS, hop, starts
from multi_search.benchmark import prediction, select_grid
from multi_search.matching import Gallery, vote


class SearchTest(unittest.TestCase):
    def setUp(self):
        faiss.omp_set_num_threads(1)

    def test_symmetric_grid(self):
        for seconds, expected in [(5, [1, 1, 1]), (10, [2, 3, 5]), (20, [4, 7, 13])]:
            x = np.arange(expected[-1] * 256).reshape(-1, 256)
            for overlap, size in zip(OVERLAPS, expected):
                positions = list(starts(seconds*RATE, overlap))
                self.assertEqual(len(positions), size)
                self.assertEqual(positions[-1] + 5*RATE, seconds*RATE)
                sampled = select_grid(x, seconds*RATE, overlap)
                self.assertEqual(len(sampled), size)
                self.assertEqual(positions, list(starts(90*RATE, overlap))[:size])
                np.testing.assert_array_equal(sampled[:, 0] // 256,
                                              np.array(positions) // hop(75))
        self.assertEqual(list(starts(5*RATE - 1, 75)), [])
        self.assertEqual(list(starts(10*RATE - 1, 0)), [0])

    def test_all_widths_and_overlaps(self):
        for width in WIDTHS:
            length = round(width * RATE)
            self.assertEqual(list(starts(length - 1, 75, width)), [])
            fine = list(starts(20*RATE, 75, width))
            features = np.repeat(np.array(fine)[:, None], 256, axis=1)
            for overlap in OVERLAPS:
                step = hop(overlap, width)
                positions = list(starts(20*RATE, overlap, width))
                self.assertEqual(positions, list(range(0, 20*RATE-length+1, step)))
                self.assertEqual(positions, list(starts(60*RATE, overlap, width))[:len(positions)])
                selected = select_grid(features, 20*RATE, overlap, width)
                np.testing.assert_array_equal(selected[:, 0], positions)
                scores = np.array([[.8, 2, 2+len(positions)]])
                row = prediction(scores, ["00_1"], "00_2", step/RATE, width)
                self.assertEqual(row["end"] - row["start"], 20)

    def test_crossing_track_boundary_is_invalid(self):
        scores = vote(np.ones((2, 1)), np.array([[2], [3]]),
                      np.array([0, 0, 0, 1, 1, 1]), np.array([0, 3, 6]))
        self.assertTrue(np.isneginf(scores[:, 0]).all())
        row = prediction(scores, ["00_1", "01_1"], "01_2", 5)
        self.assertEqual((row["rank"], row["winner"], row["candidates"]), (0, "", 0))

    def test_consistent_offsets_beat_louder_isolated_hits(self):
        neighbors = np.array([[0, 6], [2, 7], [4, 8]])
        scores = vote(np.array([[.99, .72]] * 3), neighbors,
                      np.repeat([0, 1], 5), np.array([0, 5, 10]))
        np.testing.assert_allclose(scores[:, 0], [.33, .72])
        row = prediction(scores, ["00_1", "01_1"], "01_2", 2.5)
        self.assertEqual((row["rank"], row["start"], row["end"]), (1, 2.5, 12.5))

    def test_full_vote_equals_sliding(self):
        rng = np.random.default_rng(42)
        bank = rng.random((37, 8), dtype=np.float32)
        bank /= np.linalg.norm(bank, axis=1, keepdims=True)
        gallery = Gallery({"00_1": bank[:18], "01_1": bank[18:]})
        q = bank[20:27]
        exact = gallery.search(q, "K")
        votes = gallery.search(q, "L", 37)
        np.testing.assert_allclose(votes, exact, atol=1e-6)
        for method in ("K", "L", "M"):
            scores = gallery.search(q, method, 5)
            row = prediction(scores, gallery.ids, "01_2", 2.5)
            self.assertEqual((row["rank"], row["start"], row["end"]), (1, 5, 25))

    def test_single_query_matches_max_cosine(self):
        x = np.eye(8, dtype=np.float32)
        gallery = Gallery({"00_1": x[:4], "01_1": x[4:]})
        for method in ("K", "L", "M"):
            scores = gallery.search(x[6:7], method, 1)
            row = prediction(scores, gallery.ids, "01_2", 1.25)
            self.assertEqual((row["winner"], row["start"], row["end"]), ("01_1", 2.5, 7.5))


if __name__ == "__main__":
    unittest.main()
