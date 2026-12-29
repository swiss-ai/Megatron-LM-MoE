"""Small CPU regression for the read intervention and residual bypass."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from probe_nor_paths import intervene, probe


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
