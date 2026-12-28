"""Local CPU check of both probe paths using the production gate and toy sublayers."""
import argparse
import csv
import runpy
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
probe = runpy.run_path(str(ROOT / "tools/probe_nor.py"))
gates = runpy.run_path(str(ROOT / "megatron/core/transformer/residual_gate.py"))


class Layer(torch.nn.Module):
    def __init__(self, nested):
        super().__init__()
        cfg = argparse.Namespace(hidden_size=16, layernorm_epsilon=1e-5,
                                 sequence_parallel=False, residual_gate_temperature=.3)
        self.post_attn_residual_gate = gates["ResidualGate"](16)
        self.post_mlp_residual_gate = gates["ResidualGate"](16)
        self.outer_residual = None
        if nested:
            self.outer_residual = gates["NestedResidualGate"](
                cfg, lambda config, hidden_size, eps: torch.nn.RMSNorm(hidden_size, eps=eps))

    def forward(self, hidden_states):
        x = self.outer_residual.enter(hidden_states) if self.outer_residual else hidden_states
        x = self.post_attn_residual_gate(x, x.sin())
        x = self.post_mlp_residual_gate(x, x.cos())
        return (self.outer_residual(hidden_states, x) if self.outer_residual else x), None


def test_nor_probe(tmp_path):
    torch.manual_seed(42)
    rows = torch.randn(3, 12, 1, 16)
    for nested in (False, True):
        layers = [Layer(nested) for _ in range(7)]
        def loss(x):
            x = x.detach().requires_grad_()
            for layer in layers:
                x = layer(hidden_states=x)[0]
            return x.square().mean()

        stats = probe["probe"](layers, rows, loss, 2)
        assert len(stats) == 3 * 7 * (4 if nested else 3)
        for r in stats:
            assert r["grad_input_rms"] > 0 and r["grad_output_rms"] > 0
            if r["site"] != "block":
                assert r["beta_mean"] == 0.5
                assert ("bypass_delta_nll" in r) == (r["window"] < 2)
        assert not any(m._forward_hooks for l in layers for m in l.modules())
        mode = "nested" if nested else "gated"
        probe["save"](tmp_path, mode, stats, dict(mode=mode, checkpoint="toy", windows=3,
                      step=1, length=12, bypass=2, tokens_sha256="test"))
    runpy.run_path(str(ROOT / "tools/report_nor.py"))["report"](tmp_path)
    with (tmp_path / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 49
    assert sum(bool(r["inner_only_delta_nll"]) for r in summary) == 7


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        test_nor_probe(Path(directory))
