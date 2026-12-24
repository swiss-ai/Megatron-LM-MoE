"""CPU checks for projection controls and matched changes."""
import runpy
import unittest
from pathlib import Path

import torch

probe = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                           "megatron/core/models/gpt/latent_intervention.py"))


class InterventionTest(unittest.TestCase):
    def test_controls(self):
        torch.manual_seed(22)
        r = torch.randn(64, 128)
        f = torch.randn_like(r)
        state = torch.get_rng_state()
        spaces = probe["bases"](r, f, 8, 11)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertLess(float((r @ spaces["null"]).abs().max()), 1e-5)
        self.assertGreater(float((r @ spaces["next"]).norm()), float((r @ spaces["random"]).norm()))
        x = torch.randn(300, 1, 128)
        x[0] = 0
        self.assertIs(probe["perturb"](x, spaces, "clean", .1), x)
        for dtype in (torch.float32, torch.bfloat16):
            y = x.to(dtype)
            norms = []
            for mode in spaces:
                changed = probe["perturb"](y, spaces, mode, .1)
                self.assertEqual(changed.dtype, dtype)
                norms.append((changed.float()-y.float()).norm(dim=-1))
            for other in norms[1:]:
                if dtype == torch.float32:
                    torch.testing.assert_close(norms[0], other)
                self.assertAlmostEqual(norms[0].norm().item()/other.norm().item(), 1, delta=.02)


if __name__ == "__main__":
    unittest.main()
