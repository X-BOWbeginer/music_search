"""Check that changing training size preserves sampling and measurement rules."""
import unittest

import numpy as np

from music_search.scaling import BATCH, SEEDS, SIZES, STEPS, plan, work_order
from music_search.scaling_results import interval, metrics


class ScalingTest(unittest.TestCase):
    def test_nested_experiments(self):
        for seed in SEEDS:
            order = work_order(dict.fromkeys(range(40)), seed)
            self.assertEqual(set(order), set(range(40)))
            self.assertEqual(work_order(dict.fromkeys(range(40)), seed), order)
            schedules = [list(plan(seed, 7, size)) for size in SIZES]
            for size, schedule in zip(SIZES, schedules):
                self.assertEqual(len(schedule), STEPS)
                used = set()
                for (ids, draws), (first_ids, first_draws) in zip(schedule, schedules[0]):
                    self.assertEqual(len(set(ids)), BATCH)
                    self.assertTrue((ids < size).all())
                    used.update(ids)
                    _, a, b = np.intersect1d(ids, first_ids, return_indices=True)
                    np.testing.assert_array_equal(draws[a], first_draws[b])
                self.assertEqual(used, set(range(size)))

    def test_distinct_seeds_and_epochs(self):
        draws = [next(plan(seed, epoch, 40))[1] for seed in SEEDS for epoch in (1, 2)]
        self.assertEqual(len({d.tobytes() for d in draws}), len(draws))

    def test_work_metrics_and_paired_interval(self):
        ranks = np.array([[1, 5, 10, 11], [2, 2, 2, 2]], dtype=np.uint8)
        values = metrics(ranks)
        np.testing.assert_allclose(values[0], [.25, .50, .75, (1+.2+.1+1/11)/4])
        np.testing.assert_allclose(values[1], [0., 1., 1., .5])
        delta = np.broadcast_to(values[0], (3, 10, 4))
        low, high = interval(delta)
        np.testing.assert_allclose(low, values[0])
        np.testing.assert_allclose(high, values[0])


if __name__ == "__main__":
    unittest.main()
