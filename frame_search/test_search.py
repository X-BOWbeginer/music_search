"""Regression tests for retrieval, path geometry and evaluation splits."""

import unittest

import numpy as np

from frame_search.matching import dtw, search, sliding


def reference(sim):
    """Slow full-matrix implementation for checking the rolling buffers."""
    m, n = sim.shape
    states = {}
    for j in range(n):
        states[0, j] = (1 - sim[0, j], [(0, j)])
    for i in range(1, m):
        for j in range(1, n):
            options = []
            for di, dj in ((1, 1), (1, 2), (2, 1)):
                prior = states.get((i - di, j - dj))
                if prior:
                    cost, path = prior
                    if di + dj == 3:
                        a, b = i - di + 1, j - dj + 1
                        cost += 1 - sim[a, b]
                        path = path + [(a, b)]
                    options.append((cost + 1 - sim[i, j], path + [(i, j)]))
            if options:
                states[i, j] = min(options, key=lambda x: x[0])
    cost, path = min((v for (i, _), v in states.items() if i == m - 1),
                     key=lambda x: x[0] / len(x[1]))
    return (1 - cost / len(path), path[0][1], path[-1][1] + 1), path


class MatchingTest(unittest.TestCase):
    def test_exact_boundaries(self):
        for offset in (0, 4, 8):
            sim = np.eye(5, 13, k=offset)
            for match in (sliding, dtw):
                self.assertEqual(match(sim), (1., offset, offset+5))

    def test_slope_steps(self):
        for seq in ([0, 1, 1, 2], [0, 1, 2, 2, 3, 4]):
            sim = np.eye(max(seq)+1)[:, seq]
            self.assertEqual(dtw(sim), (1., 0, len(seq)))
            self.assertEqual(dtw(sim.T), (1., 0, max(seq)+1))

    def test_reference(self):
        rng = np.random.default_rng(3)
        for size in (1, 2, 3, 5, 10, 17):
            sim = rng.uniform(-1, 1, (size, 24))
            np.testing.assert_allclose(dtw(sim), reference(sim)[0])
            scores = [np.diag(sim[:, j:]).mean() for j in range(25-size)]
            self.assertAlmostEqual(sliding(sim)[0], max(scores))

    def test_gallery_boundaries(self):
        sim = np.eye(5, 20, k=8, dtype=np.float32)
        for warp in (False, True):
            scores = search(sim, np.array([0, 10, 20]), warp)
            self.assertTrue((scores[:, 0] < 1).all())


if __name__ == "__main__":
    unittest.main()
