"""Run with python tools/checkpoint/test_latent_subspaces.py."""
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp

from latent_subspaces import analyze, basis, compare, pair_weights, read_blocks, read_checkpoint, resolve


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

    def test_baselines(self):
        eye = torch.eye(8)
        weights = {}
        for i in [1, 2]:
            prefix = f"model.decoder.layers.{i}.mlp."
            weights[prefix + "fc1_latent_proj.weight"] = eye[:4].clone()
            weights[prefix + "fc2_latent_proj.weight"] = eye[:4].T.contiguous()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dcp.save(weights, checkpoint_id=root / "gqa")
            name, blocks, attention = read_checkpoint(root / "gqa")
            self.assertEqual((name, len(blocks), attention), ("gqa-lmoe", 2, {}))
            for i in [0, 1, 2]:
                prefix = f"model.decoder.layers.{i}.self_attention."
                weights[prefix + "linear_q_down_proj.weight"] = eye[:4].clone()
                weights[prefix + "linear_kv_down_proj.weight"] = torch.cat((eye[4:6], eye[:2]))
            dcp.save(weights, checkpoint_id=root / "mla")
            name, blocks, attention = read_checkpoint(root / "mla")
            self.assertEqual(name, "mla-lmoe")
            self.assertEqual(list(attention), [2, 3])
            rows = list(analyze(blocks, 2, attention, rope_dim=2))
            same = {r["comparison"]: r for r in rows if r["space"] == "full"}
            self.assertEqual(same["q-moe"]["overlap"], 1)
            self.assertEqual(same["q-kv"]["overlap"], 0.5)
            self.assertEqual(same["q-content"]["overlap"], 0)
            self.assertEqual(same["content-moe"]["rank_a"], 2)
            self.assertEqual(same["content-moe"]["random_expected"], 0.5)
            self.assertEqual(sum(r["comparison"] == "q-moe" and r["block_distance"] == 1
                                 for r in rows), 2)


if __name__ == "__main__":
    unittest.main()
