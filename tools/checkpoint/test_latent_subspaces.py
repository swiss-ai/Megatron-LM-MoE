"""Run with python tools/checkpoint/test_latent_subspaces.py."""
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp

from latent_subspaces import analyze, basis, compare, pair_weights, read_blocks, resolve


class SubspaceTest(unittest.TestCase):
    def test_geometry(self):
        a, b = torch.eye(8, dtype=torch.double).chunk(2, dim=1)
        self.assertAlmostEqual(compare(a, a.flip(1))["overlap"], 1)
        self.assertAlmostEqual(compare(a, b)["median_angle_deg"], 90)
        self.assertAlmostEqual(compare(a, b)["excess"], -0.5)
        self.assertAlmostEqual(compare(a, basis(a + b))["excess"], 0)
        self.assertEqual(basis(a[:, [0, 0]]).size(1), 1)
        with self.assertRaises(ValueError):
            basis(a * float("nan"))

    def test_checkpoint(self):
        a, b = torch.eye(8, dtype=torch.bfloat16).chunk(2, dim=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "iter_0001000"
            (root / "latest_checkpointed_iteration.txt").write_text("1000")
            weights = {"decoder.layers.1.block_linear_fc1.weight": a.T.contiguous(),
                       "decoder.layers.2.block_linear_fc2.weight": b.contiguous(),
                       "decoder.layers.3.block_linear_fc1.weight": b.T.contiguous(),
                       "decoder.layers.3.block_linear_fc2.weight": a.contiguous(),
                       "optimizer.state.decoder.layers.1.block_linear_fc1.weight": a.T.contiguous()}
            dcp.save(weights, checkpoint_id=path)
            blocks = read_blocks(resolve(root))
            self.assertEqual([(i, j) for i, j, _, _ in blocks], [(2, 3), (4, 4)])
            rows = list(analyze(blocks, 2))
            self.assertEqual(len(rows), 10)
            self.assertEqual(rows[1]["comparison"], "write-read")
            self.assertEqual(rows[1]["overlap"], 1)
            self.assertEqual(rows[2]["overlap"], 0)
            self.assertEqual(rows[-1]["random_expected"], 0.25)

    def test_stacked(self):
        weights = {"decoder.layers.block_linear_fc1.weight": torch.randn(2, 4, 8),
                   "decoder.layers.block_linear_fc2.weight": torch.randn(2, 8, 4)}
        self.assertEqual(len(pair_weights(weights)), 2)
        weights.pop("decoder.layers.block_linear_fc1.weight")
        with self.assertRaises(ValueError):
            pair_weights(weights)


if __name__ == "__main__":
    unittest.main()
