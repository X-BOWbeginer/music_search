"""Regression tests for post-processing and batched subsequence retrieval."""

import unittest

import numpy as np
import torch

from frame_processing import DIM
from frame_processing.benchmark import align, gallery_blocks, metadata, rank_rows, transform
from frame_processing.fit import exact_pca, indices
from frame_processing.wide import prepare, similarities
from frame_search.matching import dtw


class ProcessingTest(unittest.TestCase):
    def test_uniform_draw(self):
        sample = indices("Uniform42")
        self.assertEqual(len(sample), 512)
        self.assertEqual(len(np.unique(sample)), 512)
        self.assertTrue(((sample >= 0) & (sample < DIM)).all())
        np.testing.assert_array_equal(indices("Uniform42"), sample)
        self.assertFalse(np.array_equal(indices("Uniform43"), sample))

    def test_transforms(self):
        x = torch.tensor([[1., 3.], [4., 2.]])
        params = {"mean": torch.tensor([1., 2.]), "std": torch.tensor([3., 1.])}
        for method, expected in [("raw", [4, 2]), ("scale", [4/3, 2]),
                                 ("center", [3, 0]), ("z", [1, 0])]:
            y = transform(x, params, method)
            np.testing.assert_allclose(y[1], expected/np.linalg.norm(expected), atol=1e-6)
        self.assertEqual(indices("L24"), slice(23552, 24576))

    def test_whitening_and_removal(self):
        x = np.random.default_rng(1).normal(size=(300, 12))*np.arange(1, 13)
        x -= x.mean(0)
        values, basis = exact_pca(x)
        whitened = (x @ basis) / np.sqrt(values)
        np.testing.assert_allclose(whitened.T @ whitened/len(x), np.eye(12), atol=1e-10)
        params = dict(mean=torch.zeros(12), basis=torch.tensor(basis), values=torch.tensor(values))
        residual = transform(torch.tensor(x), params, "drop5").numpy()
        np.testing.assert_allclose(residual @ basis[:, :5], 0, atol=1e-10)
        expected = (x @ basis) / np.sqrt(values + values[0]*1e-6)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(transform(torch.tensor(x), params, "white"), expected)

    def test_boundaries(self):
        sim = np.random.default_rng(3).uniform(-1, 1, (12, 65)).astype("float32")
        q = np.array([0, 5, 12])
        s = np.array([0, 20, 35, 65])
        result = align(sim, q, s)
        for i in range(2):
            for j in range(3):
                np.testing.assert_array_equal(result[i, j], dtw(sim[q[i]:q[i+1], s[j]:s[j+1]]))
        slices = list(gallery_blocks([range(n) for n in [20, 15, 30, 50]], 36))
        self.assertEqual(slices, [slice(0, 2), slice(2, 3), slice(3, 4)])

    def test_reused_dot_products(self):
        rng = np.random.default_rng(9)
        x = torch.tensor(rng.normal(size=(37, 12)))
        values, basis = exact_pca((x-x.mean(0)).numpy())
        params = dict(mean=x.mean(0), std=x.std(0), basis=torch.tensor(basis),
                      values=torch.tensor(values))
        a, b = x[:9], x[9:]
        for name, derived in similarities(prepare(a, params), prepare(b, params)):
            direct = transform(a, params, name) @ transform(b, params, name).T
            np.testing.assert_allclose(derived, direct, atol=1e-12)

    def test_query_metadata(self):
        rows = [dict(track="04_1", starts="160000 320000 480000")]
        meta = metadata(rows)
        self.assertEqual([r[2] for r in meta], [5]*3+[10]*3+[20]*3)
        self.assertEqual(meta[3], ("04_1", 0, 10, 5.))
        scores = np.array([[[.7, 5, 30], [.9, 10, 35]]])
        row = next(rank_rows(scores, meta[:1], ["04_2", "08_2"], "test"))
        self.assertEqual((row["rank"], row["start"], row["target_start"]), (2, 2, 1))


if __name__ == "__main__":
    unittest.main()
