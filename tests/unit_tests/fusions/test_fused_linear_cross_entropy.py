# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Fused output layer + cross entropy (MEGATRON_FUSED_LINEAR_CE=1) against the unfused path."""

import os

import pytest
import torch

from megatron.core.fusions import fused_linear_cross_entropy as flce

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel")

# fp32 GEMMs run in TF32 where the environment forces it (NVIDIA containers set
# TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1); the fused and unfused paths then round differently.
_TF32 = os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    """Chunks of 256 rows; restore the seeded random generators for later tests."""
    monkeypatch.setattr(flce, "CHUNK", 256)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        yield


def _operands(dtype, n=700, v=5003, h=64):
    """n is not a multiple of the chunk size, v not a multiple of the kernel's block."""
    torch.manual_seed(0)
    hidden = torch.randn(n, h, device="cuda").to(dtype)
    weight = (torch.randn(v, h, device="cuda") * 4.0 / h**0.5).to(dtype)
    target = torch.randint(0, v, (n,), device="cuda")
    target[:3] = torch.tensor([0, v - 1, 4096], device="cuda")  # vocabulary and block edges
    mask = (torch.rand(n, device="cuda") > 0.1).float()
    return hidden, weight, target, mask


def _loss_and_grads(fused, hidden, weight, target, mask, attrs=None):
    """Per-token loss and the gradients of the training loss sum(loss * mask) / sum(mask)."""
    hh = hidden.detach().clone().requires_grad_()
    ww = weight.detach().clone().requires_grad_()
    for name, value in (attrs or {}).items():
        setattr(ww, name, value)
    if fused:
        loss = flce._FusedLinearCrossEntropy.apply(hh, ww, target, mask)
    else:
        logits = torch.matmul(hh, ww.t()).float()
        loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    (loss * mask).sum().div(mask.sum()).backward()
    return loss.detach(), hh.grad, ww


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize(
    "dtype,tol", [(torch.float32, 1e-3 if _TF32 else 1e-4), (torch.bfloat16, 2e-2)]
)
def test_matches_unfused_path(dtype, tol):
    ops = _operands(dtype)
    loss_ref, dh_ref, w_ref = _loss_and_grads(False, *ops)
    loss, dh, w = _loss_and_grads(True, *ops)
    torch.testing.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-4)
    assert _rel(dh, dh_ref) < tol and _rel(w.grad, w_ref.grad) < tol
    assert dh[ops[3] == 0].abs().max().item() == 0.0  # masked tokens get no gradient


@pytest.mark.parametrize("zero_out_wgrad", [False, True])
def test_weight_gradient_goes_into_main_grad(zero_out_wgrad):
    """With main_grad present (DistributedDataParallel) the gradient is added there in fp32."""
    ops = _operands(torch.bfloat16)
    _, _, w_ref = _loss_and_grads(False, *ops)
    start = torch.full(ops[1].shape, 0.5, device="cuda")
    attrs = dict(main_grad=start.clone(), grad_added_to_main_grad=False)
    attrs["zero_out_wgrad"] = zero_out_wgrad
    _, _, w = _loss_and_grads(True, *ops, attrs=attrs)
    assert w.grad_added_to_main_grad is True
    assert _rel(w.main_grad - start, w_ref.grad) < 2e-2
    if zero_out_wgrad:  # weights shared with the embedding: DDP adds .grad to main_grad too
        assert w.grad.abs().max().item() == 0.0


def test_gpt_model_same_loss_and_gradients(monkeypatch):
    pytest.importorskip("transformer_engine")
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            use_cpu_initialization=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            cross_entropy_loss_fusion=True,
            cross_entropy_fusion_impl='native',
        )
        spec = get_gpt_layer_with_transformer_engine_spec()
        model = GPTModel(config, spec, vocab_size=300, max_sequence_length=16).cuda().train()
        calls = []
        original = flce.fused_linear_cross_entropy
        monkeypatch.setattr(
            flce, "fused_linear_cross_entropy", lambda *a, **k: calls.append(1) or original(*a, **k)
        )

        def loss_and_grads():
            torch.manual_seed(1)
            tokens, labels = (torch.randint(0, 300, (3, 16), device="cuda") for _ in range(2))
            position_ids = torch.arange(16, device="cuda").repeat(3, 1)
            mask = (torch.rand(3, 16, device="cuda") > 0.2).float()
            model.zero_grad()
            loss = model(tokens, position_ids, None, labels=labels, loss_mask=mask)
            (loss * mask).sum().div(mask.sum()).backward()
            grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            return loss.detach(), grads

        monkeypatch.delenv("MEGATRON_FUSED_LINEAR_CE", raising=False)
        loss_ref, grads_ref = loss_and_grads()
        monkeypatch.setenv("MEGATRON_FUSED_LINEAR_CE", "1")
        loss, grads = loss_and_grads()
        assert len(calls) == 1
        torch.testing.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-4)
        assert grads.keys() == grads_ref.keys()
        for name, grad_ref in grads_ref.items():
            assert _rel(grads[name], grad_ref) < 1e-3, name
    finally:
        Utils.destroy_model_parallel()
