"""Check frame probe ordering, scalar distances and score fusion."""

import unittest

import numpy as np
import torch

from frame_search.benchmark import similarity
from frame_search.probe_dtw import represent, vectors
from frame_search.features import mert_chunks
from dataset import RATE


class FrameProbeTest(unittest.TestCase):
    def test_scalar_has_magnitude(self):
        x = torch.tensor([[1.], [2.]])
        sim = similarity(x, x)
        np.testing.assert_allclose(sim.numpy(), [[1., np.exp(-.5)], [np.exp(-.5), 1.]])
        self.assertEqual(x[0].item(), 1.)

    def test_fusion(self):
        x = np.array([[2, 0, 1], [-1, 1, 0]], np.float32)
        ref = {"B": {"01_1": {"full": np.eye(2, dtype=np.float32)}}}
        data = {"01_1": {"full": x}}
        groups = {"S": slice(0, 2)}
        y = vectors("B+S", data, ref, groups)["01_1"]["full"]
        z = represent(x, groups["S"])
        np.testing.assert_allclose(y @ y.T, (np.eye(2)+z @ z.T)/2, atol=1e-6)
        np.testing.assert_array_equal(represent(x, slice(0, 1)), x[:, :1])

    def test_context_lengths(self):
        for seconds in (5, 10, 20):
            chunks = mert_chunks(np.zeros(seconds*RATE, dtype=np.float32))
            self.assertEqual(chunks.shape, (seconds//5, 120080))


if __name__ == "__main__":
    unittest.main()
