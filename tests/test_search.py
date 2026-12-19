"""Regression tests for retrieval, supervision and the C-L9 timestamp grid."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from music_search.benchmark import rank
from music_search.covers import SAMPLES, starts
from music_search.cpu import dtw
from music_search.encoder import fuse, standardize
from music_search.metric import DIM, FRAMES, reweight, search, training_scores
from music_search.train import METHODS, Metric, objective


class SearchTest(unittest.TestCase):
    def test_uniform_fusion(self):
        torch.manual_seed(7)
        frames = 62
        raw = torch.randn(13, 25, 8)
        stats = torch.zeros(8), torch.ones(8)
        views = standardize(raw, stats)
        result = fuse(raw, frames, stats)
        for time in range(frames):
            values = [view[time - 5*i] for i, view in enumerate(views)
                      if 0 <= time - 5*i < 25]
            expected = F.normalize(torch.stack(values).mean(0), dim=0)
            torch.testing.assert_close(result[time], expected)

    def test_stratified_crops(self):
        audio = np.ones(SAMPLES * 20, dtype="float32")
        crops = starts(audio, 42)
        self.assertEqual(crops, starts(audio, 42))
        self.assertEqual(len(crops), 10)
        for i, (start, bins) in enumerate(crops):
            self.assertEqual(bins, 10)
            self.assertGreaterEqual(start, 2 * i * SAMPLES)
            self.assertLessEqual(start + SAMPLES, 2 * (i + 1) * SAMPLES)

    def test_half_open_interval(self):
        sim = np.zeros((25, 74), dtype=np.float32)
        sim[:, 30:55] = np.eye(25)
        self.assertEqual(dtw(sim), (1.0, 30, 55))

    def test_silent_tail(self):
        audio = np.ones(SAMPLES * 20, dtype="float32")
        audio[-4 * SAMPLES:] = 0
        positions = starts(audio, 42)
        self.assertEqual(len(positions), 10)
        self.assertTrue(all(start + SAMPLES <= 16*SAMPLES for start, _ in positions))

    def test_tie_order(self):
        paths = np.ones((2, 2, 3))
        records = list(rank(paths, ["00_1", "01_1"], ["00_2", "01_2"], 1, "test", "C"))
        self.assertEqual([r["rank"] for r in records], [1, 2])

    def test_identity_initialization(self):
        x = F.normalize(torch.randn(25, DIM), dim=-1)
        for method in METHODS:
            metric = Metric(method == "residual")
            torch.testing.assert_close(x, reweight(x, metric()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_alignment_and_gradients(self):
        torch.manual_seed(17)
        queries = torch.randn(7, FRAMES, DIM, device="cuda")
        offsets = np.cumsum([0, 25, 49, 50, 130, 522, 1050, 90])
        refs = torch.randn(int(offsets[-1]), DIM, device="cuda")
        for method in METHODS:
            model = Metric(method == "residual").cuda()
            weights = model()
            out, sim = search(queries, refs, offsets, weights)
            cpu = sim.cpu().numpy().reshape(7, FRAMES, -1)
            expected = np.array([[dtw(sample[:, a:b].copy()) for a, b in
                                  zip(offsets[:-1], offsets[1:])] for sample in cpu])
            np.testing.assert_allclose(out.cpu().numpy(), expected, atol=2e-6)
            n = 1 if method == "triplet" else 5
            scores, error = training_scores(queries, refs, offsets, weights, n)
            self.assertLess(error.item(), 2e-6)
            target = expected[:, :, 0].copy()
            positive = target.diagonal().copy()
            np.fill_diagonal(target, -np.inf)
            negative = -np.sort(-target, axis=1)[:, :n]
            np.testing.assert_allclose(scores.detach().cpu().numpy(),
                                       np.column_stack((positive, negative)), atol=2e-6)
            objective(scores, method).backward()
            self.assertTrue(torch.isfinite(model.log_gain.grad).all())
            self.assertGreater(model.log_gain.grad.norm().item(), 0)
            if method == "residual":
                self.assertGreater(model.right.grad.norm().item(), 0)


if __name__ == "__main__":
    unittest.main()
