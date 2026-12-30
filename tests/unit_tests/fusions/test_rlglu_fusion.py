"""Tests for the fused RLGLU kernels (``fused_bias_rlglu.py``).

RLGLU is a gated linear unit whose gate is ``f(x) = relu(x) - 0.5 * ln(1 + |x|)``. The fusion is
built like SwiGLU/SSGLU (``@jit_fuser`` forward plus hand-derived analytic backward wrapped in
torch.autograd.Function), so the tests mirror ``test_ssglu_fusion.py``. The defining property
exploited by the fused backward -- ``f'(x)`` equals the SSGLU gate ``0.5 * (1 + softsign(x))``
(softsign rescaled to (0, 1)) -- gets its own explicit check. CUDA-gated like the other fusion
tests; run on the cluster GPU.
"""
import pytest
import torch
import torch.nn.functional as F

from megatron.core.fusions.fused_bias_rlglu import (
    bias_rlglu_impl,
    rlglu,
    weighted_bias_rlglu_impl,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _gate(x):
    # Smooth piecewise form equal to relu(x) - 0.5 * log1p(|x|) everywhere, without
    # PyTorch autograd returning the 0 subgradient at x == 0 (d/dx relu(0) = d/dx |0| = 0,
    # whereas the function is C^1 at 0 with gate'(0) = 0.5 from both sides).
    pos = x >= 0
    xp = torch.where(pos, x, torch.zeros_like(x))
    xn = torch.where(pos, torch.zeros_like(x), x)
    return torch.where(pos, xp - 0.5 * torch.log1p(xp), -0.5 * torch.log1p(-xn))


def _ref(x, bias=None):
    """Pure-torch autograd reference: gate(y1) * y2 with gate(x) = relu(x) - 0.5*ln(1+|x|)."""
    if bias is not None:
        x = x + bias
    y_1, y_2 = torch.chunk(x, 2, -1)
    return _gate(y_1) * y_2


def test_rlglu_gate_derivative_is_ssglu_gate():
    """f'(x) == softsign rescaled to (0, 1) == the SSGLU gate -- the key backward-reuse property."""
    x = torch.cat(
        [
            torch.zeros(1, dtype=torch.float64, device="cuda"),
            torch.randn(4095, dtype=torch.float64, device="cuda"),
        ]
    ).requires_grad_(True)
    _gate(x).sum().backward()
    ssglu_gate = 0.5 * (1 + F.softsign(x))
    assert torch.allclose(x.grad, ssglu_gate, rtol=1e-10, atol=1e-10)
    # gate derivative is softsign rescaled to (0, 1)
    assert ssglu_gate.min() > 0 and ssglu_gate.max() < 1


def test_rlglu_matches_gate_definition():
    x = torch.randn(16, 64, dtype=torch.float64, device="cuda")
    y_1, y_2 = torch.chunk(x, 2, -1)
    assert torch.allclose(rlglu(x), _gate(y_1) * y_2)


@pytest.mark.parametrize("input_dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_bias", [False, True])
def test_bias_rlglu_against_autograd_reference(input_dtype, use_bias):
    if input_dtype == torch.bfloat16:
        tols = dict(rtol=2.0e-2, atol=1.0e-3)
    else:
        tols = dict(rtol=1.0e-6, atol=1.0e-6)

    torch.manual_seed(0)
    x = torch.randn(16, 64, dtype=input_dtype, device="cuda", requires_grad=True)
    # Like the fused SwiGLU original, the fused backward returns the unreduced (per-row) grad in
    # the bias slot, so the bias must not itself require grad through the autograd.Function here.
    bias = torch.randn(64, dtype=input_dtype, device="cuda") if use_bias else None
    g = torch.randn(16, 32, dtype=input_dtype, device="cuda")

    # Compute the bf16 reference in fp32 and cast back to input_dtype: @jit_fuser (Inductor) keeps
    # intermediate elementwise math in fp32 registers and rounds once at the output, whereas eager
    # bf16 rounds every intermediate op in 7-bit mantissa precision.
    ref_dtype = torch.float32 if input_dtype == torch.bfloat16 else input_dtype
    x_ref = x.detach().to(ref_dtype).requires_grad_(True)
    bias_ref = bias.detach().to(ref_dtype) if bias is not None else None
    g_ref = g.detach().to(ref_dtype)
    y_ref = _ref(x_ref, bias_ref)
    y_ref.backward(g_ref)
    y_ref = y_ref.to(input_dtype)
    grad_ref = x_ref.grad.to(input_dtype)

    x_2 = x.detach().requires_grad_(True)
    y = bias_rlglu_impl(x_2, bias)
    y.backward(g)

    assert y.dtype == y_ref.dtype
    assert torch.allclose(y, y_ref, **tols)
    assert torch.allclose(x_2.grad, grad_ref, **tols)


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_weighted_bias_rlglu(input_dtype):
    if input_dtype == torch.float32:
        tols = dict(rtol=1.0e-6, atol=1.0e-6)
    elif input_dtype == torch.bfloat16:
        tols = dict(rtol=2.0e-2, atol=1.0e-3)
    else:
        raise ValueError(f"Invalid input dtype: {input_dtype}")

    x = torch.randn(16, 64, dtype=input_dtype, device="cuda")
    x.requires_grad = True
    weights = torch.randn(16, 1, dtype=torch.float32, device="cuda")
    weights.requires_grad = True
    bwd_input = torch.randn(16, 32, dtype=input_dtype, device="cuda")

    y = bias_rlglu_impl(x, None) * weights
    y = y.to(input_dtype)
    y.backward(bwd_input)

    x_2 = x.detach()
    x_2.requires_grad = True
    weights_2 = weights.detach()
    weights_2.requires_grad = True
    bwd_input_2 = bwd_input.detach()

    y_2 = weighted_bias_rlglu_impl(x_2, None, weights_2)
    y_2.backward(bwd_input_2)

    assert y_2.dtype == y.dtype
    assert torch.allclose(y, y_2, **tols)
    assert x_2.grad.dtype == x.grad.dtype
    assert torch.allclose(x.grad, x_2.grad, **tols)
    assert weights_2.grad.dtype == weights.grad.dtype
    if input_dtype == torch.float32:
        assert torch.allclose(weights.grad, weights_2.grad, **tols)
