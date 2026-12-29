"""Small CPU regression for the read intervention and residual bypass."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from probe_nor_paths import intervene, probe
from nor_diagnostics import gate_rows, retention, collect


class Router(nn.Module):
    def forward(self, x):
        p = x.softmax(-1)
        mask = p == p.amax(-1, keepdim=True)
        return p * mask, mask


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = Router()

    def forward(self, x):
        self.router(x)
        return 2 * x, None


class Layer:
    def __init__(self):
        self.mlp = Experts()

    def _forward_attention(self, x):
        return x.flip(-1), None

    def _forward_pre_mlp_layernorm(self, x):
        return x, x

    def _forward_mlp(self, y):
        read, residual = self._forward_pre_mlp_layernorm(y)
        return residual + self.mlp(read)[0]


class Gate(nn.Module):
    gate = 0.8

    def coefficients(self, gate):
        return 0.6, gate

    def forward(self, x, y):
        return 0.6 * x + self.gate * y


class TestPaths(unittest.TestCase):
    def test_matched(self):
        layer = Layer()
        x = torch.tensor([[1., 2.]])
        def loss():
            return layer._forward_mlp(layer._forward_attention(x)[0])[0, 0].item()
        for kind in ("matched", "random"):
            value, state = intervene(layer, loss, kind, 0.2, seed=11)
            self.assertAlmostEqual(state["read_change"], .2, places=5)
            self.assertAlmostEqual(value, 2 + state["write"][0, 0].item(), places=5)

    def test_direct_gate_products(self):
        gate = SimpleNamespace(gate=None, coefficients=lambda _: (torch.tensor([.5, .8]), None))
        layer = SimpleNamespace(post_attn_residual_gate=gate, post_mlp_residual_gate=gate,
                                outer_residual=None, pair_residual=SimpleNamespace(write_gate=gate))
        rows = list(gate_rows([layer, layer], "nor7"))
        self.assertAlmostEqual(rows[0]["cumulative_mean"], .65)
        self.assertAlmostEqual(rows[-1]["cumulative_mean"], (.5**4+.8**4)/2)
        layer.outer_residual = layer.pair_residual
        self.assertAlmostEqual(list(gate_rows([layer]*2, "nested"))[-1]["cumulative_mean"],
                               (.5**2+.8**2)/2)

    def test_retention(self):
        generator = torch.Generator().manual_seed(11)
        tokens = torch.randint(0, 30, (8, 256), generator=generator)
        x = torch.randn(30, 8, generator=generator)[tokens.flatten()]
        states = dict(input=x, attention1=x.flip(1), layer1=x.roll(2, 1),
                      layer2=torch.randn(x.shape, generator=generator))
        good, bad = retention(states, tokens)
        self.assertGreater(good["input_r2"], .99)
        self.assertGreater(good["attention1_r2"], .99)
        self.assertEqual(good["retrieval"], 1.)
        self.assertLess(bad["input_r2"], .1)

    def test_global_capture(self):
        from contextlib import ExitStack
        first = nn.Identity()
        first.self_attention = nn.Identity()
        first.pair_residual = nn.Identity()
        decoder = nn.Identity()
        x = torch.ones(5, 1, 4)
        with ExitStack() as stack:
            states = collect(stack, decoder, [first], "nor7", torch.arange(5))
            decoder(x)
            first.self_attention(x)
            first(x * 2)
            first.pair_residual(x * 3)
        self.assertEqual(states["pre_global"].mean().item(), 2)
        self.assertEqual(states["post_global"].mean().item(), 3)

    def test_paths(self):
        layer = Layer()
        x = torch.tensor([[1., 2.]])

        def loss():
            return layer._forward_mlp(layer._forward_attention(x)[0])[0, 0].item()

        for name, expected in dict(attention=3, moe=2, both=1, path=4).items():
            self.assertEqual(intervene(layer, loss, name, 1.)[0], expected)
            self.assertEqual(loss(), 6)
        rows = list(probe([None, layer], loss, "gated", False))
        self.assertEqual(rows[0]["path"], -1)
        self.assertEqual(rows[1]["overlap"], 0)
        self.assertEqual(rows[1]["interaction"], -2)

    def test_skip(self):
        gate = Gate()
        first = SimpleNamespace(pair_residual=SimpleNamespace(write_gate=gate))
        def loss():
            return gate(torch.tensor(2.), torch.tensor(5.)).item()

        row, = probe([first], loss, "nor7", True)
        self.assertAlmostEqual(row["drop_skip"], -1.2, places=5)
        self.assertAlmostEqual(row["write_only"], -0.2, places=5)


if __name__ == "__main__":
    unittest.main()
