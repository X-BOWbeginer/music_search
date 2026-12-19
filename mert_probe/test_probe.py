"""Tests of pairing, multiplicity correction, projection and synthesis."""

import unittest

import numpy as np

from mert_probe.analyze import holm, matched_sets, permutation_test
from mert_probe.directions import fit
from mert_probe.representations import rho, track_scores
from mert_probe.synthetic import RATE, agreement, design, render


class ProbeTest(unittest.TestCase):
    def test_rank_correlation(self):
        x = np.arange(12)[:, None]
        a = np.hstack([x, x, x*0])
        b = np.hstack([x**2, -x, x])
        np.testing.assert_allclose(rho(a, b), [1., -1., 0.])
        p, _ = permutation_test(a, b, count=200)
        self.assertLess(p[0], .01)
        self.assertEqual(p[1], 1.)
        np.testing.assert_allclose(holm([.03, .01, .02, .4]), [.06, .04, .06, .4])

    def test_pair_order(self):
        a = np.eye(10)
        summary, rank = track_scores(a, a)
        self.assertEqual(len(rank), 20)
        self.assertEqual(summary["recall1"], 1)
        self.assertEqual(summary["pair_win"], 1)
        summary, _ = track_scores(a, np.roll(a, 1, axis=0))
        self.assertEqual(summary["recall1"], 0)

    def test_matched_controls(self):
        ids = np.array([1, 2, 3, 1024, 2049, 2050])
        for draw in matched_sets(ids, count=10):
            np.testing.assert_array_equal(draw//1024, ids//1024)
            self.assertEqual(len(np.unique(draw)), len(ids))

    def test_paired_projection(self):
        a = np.random.default_rng(0).normal(size=(12, 50))
        fitted = fit(a, a, dim=4)
        x, y = fitted["paired"], fitted["pca"]
        np.testing.assert_allclose(x.T @ x, np.eye(4), atol=1e-10)
        np.testing.assert_allclose(x @ x.T, y @ y.T, atol=1e-10)

    def test_design_controls(self):
        params = design(np.random.default_rng(0))
        a, b = params[0], params[4]
        self.assertEqual(sorted(a[0]), sorted(b[0]))
        np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual(a[2], b[2])
        self.assertFalse(np.array_equal(a[0], b[0]))
        self.assertNotEqual(a[2], params[1][2])
        self.assertFalse(np.array_equal(a[1], params[2][1]))
        signals = np.stack([render(*p) for p in params])
        self.assertEqual(signals.shape, (8, 10*RATE))
        self.assertLess(np.abs(signals).max(), 1.)
        self.assertLess(np.std((signals**2).mean(1)), 1e-7)

    def test_choice(self):
        x = np.array([[0, 1, 2, 3], [0, 1, 3, 2], [1, 1, 2, 3]])[:, :, None]
        np.testing.assert_array_equal(agreement(x, (0, 1, 2, 3)), [1, 0, .5])


if __name__ == "__main__":
    unittest.main()
