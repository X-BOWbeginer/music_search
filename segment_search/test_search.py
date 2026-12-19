"""Check segment pooling, projection, fusion, localization and gallery separation."""

import unittest

import numpy as np
import torch

from segment_search.benchmark import collect, match, pool, predictions
from segment_search.heads import CHECKSUMS, load_head, project


class SegmentTests(unittest.TestCase):
    def test_pooling(self):
        raw = torch.randn(8, 75, 7)
        windows = pool(raw.mean(1), 3)
        direct = torch.stack([raw[i:i+3].mean((0, 1)) for i in range(6)])
        torch.testing.assert_close(windows, direct)

    def test_projection(self):
        heads = {key: load_head(key) for key in CHECKSUMS}
        x = torch.randn(4, 6144)
        vectors = project(x, heads)
        for key, size in zip("EFGIJ", (128, 128, 128, 5120, 1024)):
            self.assertEqual(vectors[key].shape, (4, size))
            torch.testing.assert_close(vectors[key].norm(dim=1), torch.ones(4))
        shifted = x.clone()
        shifted[:, 5120:] *= -1
        changed = project(shifted, heads)
        for key in "EFGI":
            torch.testing.assert_close(changed[key], vectors[key])
        torch.testing.assert_close(changed["J"], -vectors["J"])

    def test_fusion_same_position(self):
        query = dict.fromkeys("EFGIJ", torch.tensor([[1., 0.]]))
        bank = dict.fromkeys("EFGIJ", torch.eye(2))
        bank["F"] = torch.flip(torch.eye(2), dims=(0,))
        fusion = dict(match(query, bank, (0.5, 0.25)))
        torch.testing.assert_close(fusion["H0.5"], torch.tensor([[0.5, 0.5]]))
        torch.testing.assert_close(fusion["H0.25"], torch.tensor([[0.25, 0.75]]))

    def test_offsets_and_rank(self):
        scores, starts = collect(torch.tensor([[0.1, 0.7, 0.8, 0.4, 0.5]]), [2, 3])
        np.testing.assert_array_equal(starts, [[1, 0]])
        row = next(predictions(scores, starts, ["01_1", "02_1"],
                               [("01_2", 0, 5, 3.3)], 2, "G", "test"))
        self.assertEqual((row["task"], row["rank"], row["start"], row["target_end"]),
                         ("cross", 2, 0, 3))


if __name__ == "__main__":
    unittest.main()
