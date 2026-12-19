"""Offline checks for bounded reads, title screening and frozen statistics."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from frame_processing.benchmark import transform


class TransferTest(unittest.TestCase):
    def test_frozen_moments(self):
        x = torch.tensor([[4., 7.], [35., 12.]])
        params = {"mean": torch.tensor([1., 3.]), "std": torch.tensor([3., 2.])}
        expected = np.array([1., 2.])/np.sqrt(5)
        np.testing.assert_allclose(transform(x, params, "z")[0], expected)
        np.testing.assert_allclose(transform(x[:1], params, "z")[0], expected)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Needs PyArrow")
    def test_refuses_whole_shard(self):
        from shs_transfer.source import fetch

        with patch("shs_transfer.source.requests.get") as get:
            reply = get.return_value.__enter__.return_value
            reply.status_code = 200
            with self.assertRaises(ValueError):
                fetch("https://example.org/test", Path("never_created.parquet"), 8192, -1)
            reply.raw.read.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Needs PyArrow")
    def test_refuses_over_budget(self):
        from shs_transfer.source import BUDGET, fetch

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "transfers.tsv"
            log.write_text(f"{BUDGET}\tprevious\n")
            with patch("shs_transfer.source.LOG", log), patch("shs_transfer.source.requests.get") as get:
                reply = get.return_value.__enter__.return_value
                reply.status_code = 206
                reply.headers = {"Content-Range": "bytes 0-7/100"}
                with self.assertRaises(ValueError):
                    fetch("https://example.org/test", Path(directory)/"sample", 8)
                reply.raw.read.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("av") and importlib.util.find_spec("pyarrow"),
                         "Needs the optional data packages")
    def test_title_normalization(self):
        from shs_transfer.sample import normalize

        self.assertEqual(normalize("I'm Not in Love"), normalize("I_m_Not_In_Love"))
        self.assertNotEqual(normalize("Yesterday"), normalize("Yesterdays"))


if __name__ == "__main__":
    unittest.main()
