"""Check rank parameterization, recovery, model selection and seed-level aggregation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from music_search.metric import DIM
from music_search import rank_study
from music_search.rank_benchmark import BASELINE, aggregate, paired
from music_search.rank_study import EPOCHS, POOLS, SEEDS, VARIANTS, build_model, choose


class RankStudyTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_resume_after_partial_grid(self):
        def batch(groups, stats, rng):
            samples = torch.from_numpy(rng.standard_normal((6, 50, DIM), dtype=np.float32)).cuda()
            yield samples[:, :25], samples.flatten(0, 1), np.arange(0, 301, 50)

        def interrupt(groups, stats, rng):
            if (Path(directory) / "filtered_42.pt").exists():
                raise RuntimeError("interrupted")
            return batch(groups, stats, rng)

        epochs = {"0": 1, "4": 2}
        stats = torch.zeros(DIM), torch.ones(DIM)
        with tempfile.TemporaryDirectory() as directory, patch.object(
                rank_study, "CACHE", Path(directory)), patch.object(
                rank_study, "VARIANTS", tuple(epochs)):
            args = ({}, stats, 42, "filtered", epochs)
            with patch.object(rank_study, "epoch", side_effect=batch):
                reference = rank_study.fit_grid(*args)
            with np.load(rank_study.checkpoint("filtered", "4", 42)) as f:
                expected = f["weights"]
            with patch.object(rank_study, "epoch", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    rank_study.fit_grid(*args)
            with patch.object(rank_study, "epoch", side_effect=batch) as batches:
                resumed = rank_study.fit_grid(*args, resume=True)
                self.assertEqual(batches.call_count, 1)
            with np.load(rank_study.checkpoint("filtered", "4", 42)) as f:
                np.testing.assert_allclose(f["weights"], expected, rtol=0, atol=1e-6)
            pd.testing.assert_frame_equal(reference, resumed, check_dtype=False)

    def test_initialization_and_count(self):
        x = torch.randn(2, DIM)
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = build_model(variant, SEEDS[0])
                weights = model()
                n = sum(p.numel() for p in model.parameters())
                expected = DIM**2 if variant == "dense" else DIM * (1 + 2*int(variant))
                self.assertEqual(n, expected)
                output = x * weights if variant == "0" else x @ weights
                torch.testing.assert_close(x, output)
                optimizer = model.optimizer()
                initial = weights.detach().clone()
                (output.sum() + model.penalty()).backward()
                optimizer.step()
                self.assertFalse(torch.equal(initial, model().detach()))

    def test_common_epoch(self):
        data = []
        for v in VARIANTS:
            for seed in SEEDS:
                for i in range(1, EPOCHS+1):
                    # An isolated seed peak must lose to a consistently better epoch.
                    mrr = 0.9 if seed == SEEDS[0] and i == 1 else 0.15
                    if i in (4, 5):
                        mrr = 0.6 if v == "8" else 0.5
                    data.append(dict(variant=v, seed=seed, epoch=i, val_mrr=mrr,
                                     val_r1=0.1, val_r10=0.8))
        info = choose(pd.DataFrame(data))
        self.assertEqual(info["selected"], "8")
        self.assertEqual(set(info["epochs"].values()), {4})

    def test_aggregation_and_intervals(self):
        grid = pd.read_csv("assets/queries.csv")[["track", "region"]]
        rows = []
        for pool in POOLS:
            for variant in (BASELINE, *VARIANTS):
                for seed in ((0,) if variant == BASELINE else SEEDS):
                    hit = pool == "all" and seed == SEEDS[0]
                    rows.append(grid.assign(pool=pool, variant=variant, seed=seed,
                                            rank=1 if hit else 2, target="target",
                                            winner="target" if hit else "other"))
        info = {"epochs": dict.fromkeys(VARIANTS, 1), "selected": "32"}
        per_seed, summary, works = aggregate(pd.concat(rows), info)
        self.assertEqual(len(per_seed), 62)
        self.assertEqual(len(summary), 22)
        mean = summary[(summary.pool == "all") & summary.selected].iloc[0]
        self.assertAlmostEqual(mean.r1, 1/3)
        self.assertAlmostEqual(mean.r1_sd, np.sqrt(1/3))
        self.assertAlmostEqual(mean.mrr, 2/3)
        table = paired(works, pd.read_csv("assets/covers80.csv"))
        matched = table[(table.comparison == "all minus filtered") &
                        (table.variant == "32") & (table.metric == "r1")]
        self.assertEqual(sorted(matched.works), [18, 62, 80])
        np.testing.assert_allclose(matched[["difference", "low", "high"]], 1/3)


if __name__ == "__main__":
    unittest.main()
