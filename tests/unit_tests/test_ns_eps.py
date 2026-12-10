"""--muon-ns-eps: the Newton-Schulz normalization epsilon is configurable (emerging_optimizers fixes 1e-7)."""

import pytest
import torch

eo = pytest.importorskip("emerging_optimizers")
from emerging_optimizers.orthogonalized_optimizers.muon_utils import newton_schulz_tp

from megatron.core.optimizer.md_decoupling import _newton_schulz_tp_eps


def _x(scale):
    g = torch.Generator().manual_seed(0)
    return torch.randn(64, 256, generator=g, dtype=torch.float32) * scale


def test_default_eps_matches_emerging_optimizers():
    for scale in (1.0, 1e-9):
        x = _x(scale) / _x(1.0).norm()
        ref = newton_schulz_tp(x, steps=5, coefficient_type="polar_express", tp_group=None, partition_dim=None)
        out = _newton_schulz_tp_eps(x, 5, "polar_express", None, None, eps=1e-7)
        torch.testing.assert_close(out, ref)


def test_small_eps_removes_the_shrink_of_tiny_inputs():
    x = _x(1.0)
    full = _newton_schulz_tp_eps(x / x.norm(), 5, "polar_express", None, None, eps=1e-15)
    tiny = x / x.norm() * 1e-10                         # Frobenius norm 1e-10, far below 1e-7
    shrunk = _newton_schulz_tp_eps(tiny, 5, "polar_express", None, None, eps=1e-7)
    fixed = _newton_schulz_tp_eps(tiny, 5, "polar_express", None, None, eps=1e-15)
    assert shrunk.norm() < 0.2 * full.norm()            # the 1e-7 floor shrinks the update
    torch.testing.assert_close(fixed, full, rtol=1e-3, atol=1e-4)   # scale-free with 1e-15
