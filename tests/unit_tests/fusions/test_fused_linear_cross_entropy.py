# Copyright (c) 2026, Swiss AI Initiative.

"""Tests for chunked fused output linear + cross-entropy loss."""

import argparse
import os

import pytest
import torch

from megatron.core.fusions import fused_linear_cross_entropy as flce
from megatron.core.transformer.transformer_config import TransformerConfig

# fp32 GEMMs run in TF32 where the environment forces it (NVIDIA containers set
# TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1); the fused and unfused paths then round differently.
_TF32 = os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
_CUDA_ONLY = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton CUDA kernel")


@pytest.fixture(autouse=True)
def _rng_guard():
    """Preserve global/CUDA RNG state across tests."""
    if torch.cuda.is_available():
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            yield
    else:
        with torch.random.fork_rng(devices=[]):
            yield


def _operands(dtype, n=700, v=5003, h=64, seed=0):
    """n is not a multiple of chunk_size, v is not a multiple of BLOCK_V (4096)."""
    torch.manual_seed(seed)
    hidden = torch.randn(n, h, device="cuda").to(dtype)
    weight = (torch.randn(v, h, device="cuda") * 4.0 / h**0.5).to(dtype)
    target = torch.randint(0, v, (n,), device="cuda")
    if n >= 3 and v > 4096:
        target[:3] = torch.tensor([0, v - 1, 4096], device="cuda")
    mask = (torch.rand(n, device="cuda") > 0.1).float()
    return hidden, weight, target, mask


def _loss_and_grads(
    mode,
    hidden,
    weight,
    target,
    token_weights,
    *,
    mask=None,
    chunk_size=256,
    gradient_accumulation_fusion=True,
    attrs=None,
    weight_requires_grad=True,
    hidden_requires_grad=True,
):
    hh = hidden.detach().clone().requires_grad_(hidden_requires_grad)
    ww = weight.detach().clone().requires_grad_(weight_requires_grad)
    for name, value in (attrs or {}).items():
        setattr(ww, name, value)
    if mode == "recompute":
        loss = flce._FusedLinearCrossEntropy.apply(
            hh, ww, target, chunk_size, gradient_accumulation_fusion
        )
    elif mode == "forward":
        loss_mask = token_weights if mask is None else mask
        loss = flce._FusedLinearCrossEntropyForwardGrad.apply(
            hh, ww, target, loss_mask, chunk_size, gradient_accumulation_fusion
        )
    else:
        logits = torch.matmul(hh, ww.t()).float()
        loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    (loss * token_weights).sum().backward()
    return loss.detach(), hh.grad, ww


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_config_and_cli_arguments():
    cfg = TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4)
    assert cfg.fused_linear_cross_entropy is False
    assert cfg.fused_linear_cross_entropy_chunk_size == 4096
    assert cfg.fused_linear_cross_entropy_mode == "recompute"

    with pytest.raises(ValueError, match="fused_linear_cross_entropy_chunk_size"):
        TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            fused_linear_cross_entropy=True,
            fused_linear_cross_entropy_chunk_size=0,
        )

    with pytest.raises(ValueError, match="fused_linear_cross_entropy_mode"):
        TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            fused_linear_cross_entropy=True,
            fused_linear_cross_entropy_mode="invalid",
        )

    from megatron.training.arguments import add_megatron_arguments

    parser = argparse.ArgumentParser()
    add_megatron_arguments(parser)
    args = parser.parse_args(
        [
            "--fused-linear-cross-entropy",
            "--fused-linear-cross-entropy-chunk-size",
            "1024",
            "--fused-linear-cross-entropy-mode",
            "forward",
        ]
    )
    assert args.fused_linear_cross_entropy is True
    assert args.fused_linear_cross_entropy_chunk_size == 1024
    assert args.fused_linear_cross_entropy_mode == "forward"


@_CUDA_ONLY
@pytest.mark.parametrize("mode", ["recompute", "forward"])
@pytest.mark.parametrize(
    "dtype,tol", [(torch.float32, 1e-3 if _TF32 else 1e-4), (torch.bfloat16, 2e-2)]
)
def test_matches_unfused_path(mode, dtype, tol):
    hidden, weight, target, mask = _operands(dtype)
    token_weights = mask / mask.sum()
    loss_ref, dh_ref, w_ref = _loss_and_grads("unfused", hidden, weight, target, token_weights)
    loss, dh, w = _loss_and_grads(mode, hidden, weight, target, token_weights, mask=mask)
    torch.testing.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-4)
    assert _rel(dh, dh_ref) < tol
    assert _rel(w.grad, w_ref.grad) < tol
    assert dh[mask == 0].abs().max().item() == 0.0


@_CUDA_ONLY
def test_non_uniform_token_weights():
    """Recompute mode handles arbitrary per-token upstream gradients (not just c * mask)."""
    hidden, weight, target, _ = _operands(torch.float32)
    torch.manual_seed(7)
    token_weights = torch.rand(hidden.shape[0], device="cuda") * 3.0
    token_weights[::4] = 0.0
    loss_ref, dh_ref, w_ref = _loss_and_grads("unfused", hidden, weight, target, token_weights)
    loss, dh, w = _loss_and_grads("recompute", hidden, weight, target, token_weights)
    tol = 1e-3 if _TF32 else 1e-4
    torch.testing.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-4)
    assert _rel(dh, dh_ref) < tol
    assert _rel(w.grad, w_ref.grad) < tol
    assert dh[token_weights == 0].abs().max().item() == 0.0


@_CUDA_ONLY
@pytest.mark.parametrize("mode", ["recompute", "forward"])
def test_dominant_target_logit_precision(mode):
    """Loss and target gradient stay accurate past the fp32 1 + others rounding cliff (~16.6)."""
    torch.manual_seed(11)
    n, v, h = 16, 4200, 32
    # Orthogonal one-hot rows so each row has only its own target at +24.0 (exact even under TF32).
    hidden = torch.zeros(n, h, device="cuda", dtype=torch.float32)
    hidden[torch.arange(n, device="cuda"), torch.arange(n, device="cuda")] = 1.0
    weight = torch.randn(v, h, device="cuda", dtype=torch.float32) * 0.1
    target = torch.tensor([0, 1, 4095, 4096, v - 1] + list(range(5, n)), device="cuda")
    for i in range(n):
        weight[target[i], i] = 24.0

    logits_fp32 = torch.matmul(hidden, weight.t())
    logits64 = logits_fp32.double().detach().requires_grad_(True)
    loss64 = torch.nn.functional.cross_entropy(logits64, target, reduction="none")
    loss64.sum().backward()
    dh_ref = torch.matmul(logits64.grad, weight.double())
    dw_ref = torch.matmul(logits64.grad.t(), hidden.double())

    ones = torch.ones(n, device="cuda", dtype=torch.float32)
    loss, dh, ww = _loss_and_grads(mode, hidden, weight, target, ones, mask=ones, chunk_size=8)

    assert (loss > 0).all()
    torch.testing.assert_close(loss.double(), loss64, rtol=1e-4, atol=1e-12)
    tol = 2e-3 if _TF32 else 1e-4
    assert _rel(dh, dh_ref) < tol
    assert _rel(ww.grad, dw_ref) < tol


@_CUDA_ONLY
@pytest.mark.parametrize("mode", ["recompute", "forward"])
def test_out_of_bounds_targets_do_not_access_invalid_memory(mode):
    """Negative (ignore_index=-100) and >= V targets must not OOB-read and must match MCore CE."""
    from megatron.core.tensor_parallel.cross_entropy import vocab_parallel_cross_entropy
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        hidden, weight, target, mask = _operands(torch.float32, n=64, v=5003, h=32)
        target = target.clone()
        target[0] = -100
        target[1] = -1
        target[2] = 5003
        target[3] = 999999
        mask = mask.clone()
        mask[0] = 0.0
        mask[2] = 0.0
        mask[1] = 1.0
        mask[3] = 1.0

        hh_ref = hidden.detach().clone().requires_grad_(True)
        ww_ref = weight.detach().clone().requires_grad_(True)
        logits_ref = torch.matmul(hh_ref, ww_ref.t()).unsqueeze(1)
        loss_ref = vocab_parallel_cross_entropy(logits_ref, target.unsqueeze(1)).squeeze(1)
        (loss_ref * mask).sum().backward()

        loss, dh, ww = _loss_and_grads(mode, hidden, weight, target, mask, mask=mask, chunk_size=32)
        torch.cuda.synchronize()

        assert torch.isfinite(loss).all()
        torch.testing.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-4)
        tol = 1e-3 if _TF32 else 1e-4
        assert _rel(dh, hh_ref.grad) < tol
        assert _rel(ww.grad, ww_ref.grad) < tol
        assert dh[mask == 0].abs().max().item() == 0.0
    finally:
        Utils.destroy_model_parallel()


@_CUDA_ONLY
@pytest.mark.parametrize("mode", ["recompute", "forward"])
@pytest.mark.parametrize("zero_out_wgrad", [False, True])
@pytest.mark.parametrize("grad_accum_fusion", [True, False])
def test_weight_gradient_accumulates_into_main_grad(mode, zero_out_wgrad, grad_accum_fusion):
    """Multiple microbatches accumulate into existing fp32 main_grad."""
    h1, w0, t1, m1 = _operands(torch.bfloat16, seed=0)
    h2, _, t2, m2 = _operands(torch.bfloat16, seed=1)
    tw1 = m1 / m1.sum()
    tw2 = m2 / m2.sum()

    _, _, w_ref1 = _loss_and_grads("unfused", h1, w0, t1, tw1)
    _, _, w_ref2 = _loss_and_grads("unfused", h2, w0, t2, tw2)
    expected_dw = w_ref1.grad.float() + w_ref2.grad.float()

    start = torch.full(w0.shape, 0.5, device="cuda", dtype=torch.float32)
    ww = w0.detach().clone().requires_grad_(True)
    ww.main_grad = start.clone()
    ww.grad_added_to_main_grad = False
    ww.zero_out_wgrad = zero_out_wgrad

    for hh_in, tgt, msk, tw in [(h1, t1, m1, tw1), (h2, t2, m2, tw2)]:
        hh = hh_in.detach().clone().requires_grad_(True)
        if mode == "forward":
            loss = flce._FusedLinearCrossEntropyForwardGrad.apply(
                hh, ww, tgt, msk, 256, grad_accum_fusion
            )
        else:
            loss = flce._FusedLinearCrossEntropy.apply(hh, ww, tgt, 256, grad_accum_fusion)
        (loss * tw).sum().backward()

    assert ww.grad_added_to_main_grad is True
    assert _rel(ww.main_grad - start, expected_dw) < 2e-2
    if zero_out_wgrad:
        assert ww.grad.abs().max().item() == 0.0


@_CUDA_ONLY
@pytest.mark.parametrize("mode", ["recompute", "forward"])
def test_frozen_weight_no_grad_and_empty_batch(mode):
    """Frozen weight skips wgrad/main_grad mutation; no_grad and N=0 behave cleanly."""
    hidden, weight, target, mask = _operands(torch.bfloat16, n=128, v=5003, h=32)
    tw = mask / mask.sum()

    start = torch.full(weight.shape, 0.25, device="cuda", dtype=torch.float32)
    attrs = dict(main_grad=start.clone(), grad_added_to_main_grad=False)
    loss_ref, dh_ref, _ = _loss_and_grads(
        "unfused", hidden, weight, target, tw, weight_requires_grad=False
    )
    loss, dh, ww = _loss_and_grads(
        mode, hidden, weight, target, tw, mask=mask, attrs=attrs, weight_requires_grad=False
    )
    torch.testing.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-4)
    assert _rel(dh, dh_ref) < 2e-2
    assert ww.grad is None
    assert ww.grad_added_to_main_grad is False
    torch.testing.assert_close(ww.main_grad, start)

    with torch.no_grad():
        loss_ng = flce.fused_linear_cross_entropy(
            hidden.view(16, 8, 32),
            weight,
            target.view(16, 8).t().contiguous(),
            chunk_size=32,
            loss_mask=mask.view(16, 8).t().contiguous(),
            mode=mode,
        )
    assert not loss_ng.requires_grad
    torch.testing.assert_close(loss_ng.t().reshape(-1), loss_ref, rtol=1e-4, atol=1e-4)

    empty_h = torch.empty((0, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    empty_w = weight.detach().clone().requires_grad_(True)
    empty_t = torch.empty((0,), device="cuda", dtype=torch.long)
    empty_m = torch.empty((0,), device="cuda", dtype=torch.float32)
    if mode == "forward":
        empty_loss = flce._FusedLinearCrossEntropyForwardGrad.apply(
            empty_h, empty_w, empty_t, empty_m, 32, True
        )
    else:
        empty_loss = flce._FusedLinearCrossEntropy.apply(empty_h, empty_w, empty_t, 32, True)
    assert empty_loss.shape == (0,)
    empty_loss.sum().backward()
    assert empty_h.grad.shape == (0, 32)
    assert empty_w.grad.abs().max().item() == 0.0


@_CUDA_ONLY
@pytest.mark.parametrize("mode", ["recompute", "forward"])
def test_gpt_model_same_loss_and_gradients(monkeypatch, mode):
    pytest.importorskip("transformer_engine")
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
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
            cross_entropy_fusion_impl="native",
            fused_linear_cross_entropy=False,
            fused_linear_cross_entropy_chunk_size=16,
            fused_linear_cross_entropy_mode=mode,
        )
        spec = get_gpt_layer_with_transformer_engine_spec()
        model = GPTModel(config, spec, vocab_size=300, max_sequence_length=16).cuda().train()
        calls = []
        original = flce.fused_linear_cross_entropy
        monkeypatch.setattr(
            flce, "fused_linear_cross_entropy", lambda *a, **k: calls.append(1) or original(*a, **k)
        )

        def loss_and_grads(non_uniform=False):
            torch.manual_seed(1)
            tokens, labels = (torch.randint(0, 300, (3, 16), device="cuda") for _ in range(2))
            position_ids = torch.arange(16, device="cuda").repeat(3, 1)
            mask = (torch.rand(3, 16, device="cuda") > 0.2).float()
            if non_uniform:
                mask = mask * torch.rand(3, 16, device="cuda")
            model.zero_grad()
            loss = model(tokens, position_ids, None, labels=labels, loss_mask=mask)
            (loss * mask).sum().div(mask.sum()).backward()
            grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            return loss.detach(), grads

        weightings = (False, True) if mode == "recompute" else (False,)
        for non_uniform in weightings:
            model.config.fused_linear_cross_entropy = False
            loss_ref, grads_ref = loss_and_grads(non_uniform=non_uniform)
            calls.clear()
            model.config.fused_linear_cross_entropy = True
            loss, grads = loss_and_grads(non_uniform=non_uniform)
            assert len(calls) == 1
            torch.testing.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-4)
            assert grads.keys() == grads_ref.keys()
            for name, grad_ref in grads_ref.items():
                assert _rel(grads[name], grad_ref) < 1e-3, name

        # Eval mode with labels also uses chunked fused forward without materializing full logits.
        model.eval()
        torch.manual_seed(2)
        tokens, labels = (torch.randint(0, 300, (3, 16), device="cuda") for _ in range(2))
        position_ids = torch.arange(16, device="cuda").repeat(3, 1)
        with torch.no_grad():
            model.config.fused_linear_cross_entropy = False
            eval_ref = model(tokens, position_ids, None, labels=labels)
            calls.clear()
            model.config.fused_linear_cross_entropy = True
            eval_loss = model(tokens, position_ids, None, labels=labels)
        assert len(calls) == 1
        torch.testing.assert_close(eval_loss, eval_ref, rtol=1e-4, atol=1e-4)
    finally:
        Utils.destroy_model_parallel()


@_CUDA_ONLY
def test_gpt_model_guards_fallback(monkeypatch):
    """GPTModel falls back to unfused path when z-loss, MuP, hooks, or deferred wgrad are active."""
    pytest.importorskip("transformer_engine")
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            use_cpu_initialization=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            cross_entropy_loss_fusion=True,
            cross_entropy_fusion_impl="native",
            fused_linear_cross_entropy=True,
            fused_linear_cross_entropy_chunk_size=16,
            output_z_loss_coeff=1e-4,
        )
        spec = get_gpt_layer_with_transformer_engine_spec()
        model = GPTModel(config, spec, vocab_size=300, max_sequence_length=16).cuda().train()
        calls = []
        original = flce.fused_linear_cross_entropy
        monkeypatch.setattr(
            flce, "fused_linear_cross_entropy", lambda *a, **k: calls.append(1) or original(*a, **k)
        )

        tokens, labels = (torch.randint(0, 300, (2, 16), device="cuda") for _ in range(2))
        position_ids = torch.arange(16, device="cuda").repeat(2, 1)
        mask = torch.ones(2, 16, device="cuda")

        out_z = model(tokens, position_ids, None, labels=labels, loss_mask=mask)
        assert len(calls) == 0
        assert out_z.shape == (2, 16, 2)

        model.config.output_z_loss_coeff = 0.0
        handle = model.output_layer.register_forward_hook(lambda mod, inp, out: out)
        try:
            _ = model(tokens, position_ids, None, labels=labels, loss_mask=mask)
            assert len(calls) == 0
        finally:
            handle.remove()

        _ = model(tokens, position_ids, None, labels=labels, loss_mask=mask)
        assert len(calls) == 1
    finally:
        Utils.destroy_model_parallel()
