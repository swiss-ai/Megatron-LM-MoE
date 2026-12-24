"""CPU-only regression tests for multi-rank analysis and held-out capture."""
import runpy
import tempfile
import unittest
from pathlib import Path

import torch

from latent_ladder import energy, random_control
from latent_runs import checkpoints
from latent_subspaces import analyze
from submit_latent_capture import flags
from report_lb_ablations import fold_gains
from unittest.mock import patch

attach = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                            "megatron/core/models/gpt/latent_capture.py"))["attach"]


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Module()])
        self.decoder.layers[1].block_linear_fc2 = torch.nn.Linear(2, 4, bias=False)

    def forward(self, input_ids, padding_mask=None):
        layer = self.decoder.layers[1]
        x = layer.block_linear_fc2(input_ids.float().view(-1, 1).expand(-1, 2))
        return getattr(layer, "block_output_layernorm", torch.nn.Identity())(x)


class LadderTest(unittest.TestCase):
    @patch.dict("os.environ", LB_BOUNDARY_PROBE="sandwich")
    def test_outer(self):
        model = Tiny().eval()
        layer = model.decoder.layers[1]
        layer.latent_block_norms = False
        layer.block_linear_fc1 = torch.nn.Linear(4, 2)
        layer.block_input_layernorm = torch.nn.RMSNorm(4)
        layer.block_output_layernorm = torch.nn.RMSNorm(4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outer.pt"
            attach(model, path, "test")
            with torch.no_grad():
                layer.block_output_layernorm.weight.copy_(torch.arange(1., 5.))
                y = model(torch.ones(1, 32768))
            data = torch.load(path, weights_only=True)
            torch.testing.assert_close(data["post"][2], y.T@y, rtol=.001, atol=.001)
            b = [(2, 2, layer.block_linear_fc1.weight, layer.block_linear_fc2.weight)]
            u = fold_gains(b, data)[0][3]
            torch.testing.assert_close(u, torch.arange(1., 5.)[:, None] * b[0][3])
        self.assertIn("norm-position sandwich", flags("3b", "lb-outer"))
        self.assertEqual(flags("3b", "lb-576").split().count("576"), 11)

    def test_sweep(self):
        blocks = [(i, i, torch.randn(4, 8), torch.randn(8, 4)) for i in (2, 3)]
        att = {i: (torch.randn(4, 8), torch.randn(4, 8)) for i in (2, 3)}
        rows = list(analyze(blocks, 0, att, 1, sweep=[2, 4, 8]))
        reference = list(analyze(blocks, 2, att, 1))
        for row, old in zip(rows, reference):
            self.assertAlmostEqual(row["overlap"], old["overlap"])
        self.assertFalse(any(r["space"] == "top8" for r in rows))
        self.assertFalse(any(r["space"] == "top4" and "content" in r["comparison"] for r in rows))
        self.assertTrue(torch.equal(random_control(blocks, att, 1)[0][0][2],
                                    random_control(blocks, att, 1)[0][0][2]))

    def test_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Tiny().eval()
            path = Path(tmp) / "test.pt"
            attach(model, path, "test")
            x = torch.ones(1, 8192, dtype=torch.long)
            for _ in range(4):
                y = model(x)
            data = torch.load(path, weights_only=True)
            self.assertEqual(data["tokens"], 32768)
            self.assertFalse(model._forward_hooks)
            torch.testing.assert_close(data["moments"][2], 4*y.T@y, rtol=.001, atol=.001)
            down = torch.diag(torch.tensor([2., 1., 0., 0.]))[:2]
            rows = list(energy([(2, 2, down, down.T)], data["moments"], [1, 16]))
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(rows[1]["overlap"],
                                   (y[:, 0].square().sum()/y.square().sum()).item(), places=4)

    def test_matched(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/name for name in ("a", "b")]
            for path in paths:
                for step in (2000, 4000, 6000):
                    p = path / f"iter_{step:07d}"
                    p.mkdir(parents=True)
                    (p / ".metadata").touch()
            (paths[0] / "iter_0004000/.metadata").unlink()
            self.assertEqual(checkpoints(paths, 8000, [.25, .5, .75]), [2000, 6000, 8000])
        self.assertIn("--shared-latent-block-pair-layers", flags("3b", "double-lb"))
        self.assertEqual(flags("3b", "gqa-lmoe"), "--no-rope-fusion")


if __name__ == "__main__":
    unittest.main()
