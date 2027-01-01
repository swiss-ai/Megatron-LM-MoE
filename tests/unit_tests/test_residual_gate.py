"""Tests for --residual-gate: the gate / pre-affine modules and the exact conversion of a plain residual stream."""

import argparse
import math

import pytest
import torch

from megatron.core.transformer.residual_gate import (
    AdditiveResidual,
    DepthRetrieval,
    DepthWeightedAverage,
    NestedResidualGate,
    PreAffine,
    ResidualGate,
    SigmoidDepthRetrieval,
    residual_gate_plan,
)
from megatron.core.transformer.transformer_config import TransformerConfig

H, K, C = 24, 8, 1.0 / math.sqrt(8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nor_post_gate_norm(dtype):
    config = argparse.Namespace(
        hidden_size=H, sequence_parallel=False, layernorm_epsilon=1e-5,
        nor_skip_entry_norm=True, nor_skip_exit_norm=False, residual_gate_temperature=0.3,
        nor_post_gate_norm=True,
    )
    outer = NestedResidualGate(
        config, lambda hidden_size, eps, **kw: torch.nn.RMSNorm(hidden_size, eps=eps)
    ).to(dtype)
    assert not outer.output_norm.weight.requires_grad
    x = torch.randn(4, H, dtype=dtype, requires_grad=True)
    h = (3 * torch.randn_like(x)).requires_grad_()
    y = outer(x, h)
    torch.testing.assert_close(y, outer.output_norm(outer.write_gate(x, h)))
    torch.testing.assert_close(y.float().square().mean(-1), torch.ones(4), atol=0.02, rtol=0)
    for g in torch.autograd.grad(y.float().sum(), (x, h, outer.write_gate.gate)):
        assert torch.isfinite(g).all() and g.abs().sum() > 0


@pytest.mark.parametrize("mode", ["none", "half", "learned", "full", "corrected"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nor_alignment(mode, dtype):
    config = argparse.Namespace(
        hidden_size=H, sequence_parallel=True, layernorm_epsilon=1e-5,
        nor_skip_entry_norm=True, nor_skip_exit_norm=False, residual_gate_temperature=0.3,
        nor_alignment=mode,
    )

    def norm_factory(hidden_size, eps, **kwargs):
        return torch.nn.RMSNorm(hidden_size, eps=eps)

    outer = NestedResidualGate(config, norm_factory).to(dtype)
    gate = outer.write_gate
    with torch.no_grad():
        gate.gate.copy_(torch.linspace(-0.4, 0.4, H))
    rng = torch.Generator().manual_seed(123)
    x = torch.randn(5, 2, H, generator=rng).to(dtype)
    h = torch.randn(5, 2, H, generator=rng).to(dtype) + x
    x[0] = 0
    h[1], h[2] = x[1], -x[2]
    x.requires_grad_()
    h.requires_grad_()
    y = outer(x, h)
    assert y.dtype == dtype
    alpha, beta = gate.coefficients(gate.gate)
    if mode == "corrected":
        write = beta * outer.output_norm(h).float()
        torch.testing.assert_close(y[0], write[0].to(dtype))
        skip = alpha * x[1:].float()
        a = skip.square().mean(-1, keepdim=True)
        b = (skip * write[1:]).mean(-1, keepdim=True)
        c = write[1:].square().mean(-1, keepdim=True) - 1
        expected = write[1:] + skip * ((b.square() - a*c).sqrt() - b) / a
        torch.testing.assert_close(y[1:], expected.to(dtype))
    else:
        strength = {"none": 0, "half": 0.5, "learned": 0.5, "full": 1}[mode]
        unit = torch.nn.functional.normalize(x.float(), dim=-1)
        proj = (h.float() * unit).sum(-1, keepdim=True) * unit
        raw = (h.float() - strength * proj).to(dtype)
        # Parallel inputs have a zero projection remainder in exact arithmetic.
        if mode == "full":
            raw[1:3] = 0
        expected = alpha * x.float() + beta * outer.output_norm(raw).float()
        torch.testing.assert_close(y, expected.to(dtype))
    y.float().sum().backward()
    for p in (x, h, gate.gate):
        assert torch.isfinite(p.grad).all()
    if mode == "learned":
        assert outer.projection_logit.sequence_parallel
        assert torch.isfinite(outer.projection_logit.grad).all()
        assert outer.projection_logit.grad.abs().item() > 0
    else:
        assert "projection_logit" not in outer.state_dict()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fast_residual_gate(dtype):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gate = ResidualGate(H).to(device=device, dtype=dtype)
    with torch.no_grad():
        gate.gate.copy_(torch.linspace(-4, 4, H, device=device))
    x = torch.randn(9, 2, H, device=device, dtype=dtype, requires_grad=True)
    h = torch.randn_like(x, requires_grad=True)
    grad = torch.randn_like(x)
    norm = torch.nn.RMSNorm(H, eps=1e-5, device=device, dtype=dtype)
    norm.requires_grad_(False)

    def run(fast):
        gate.fast = fast
        y = gate(x, norm(h), h, norm)
        return (y, *torch.autograd.grad(y, (x, h, gate.gate), grad))

    for actual, reference in zip(run(True), run(False)):
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nor_fixed_outer_gate(dtype):
    config = argparse.Namespace(
        hidden_size=H, sequence_parallel=False, layernorm_epsilon=1e-5,
        nor_skip_entry_norm=True, nor_skip_entry_scale=True, nor_skip_exit_norm=False,
        residual_gate_temperature=0.3, nor_fixed_outer_gate=True,
    )

    def make_norm(hidden_size, **kwargs):
        return torch.nn.RMSNorm(hidden_size, eps=1e-5)

    outer = NestedResidualGate(config, make_norm).to(dtype)
    config.nor_fixed_outer_gate = False
    learned = NestedResidualGate(config, make_norm).to(dtype)
    assert not any(p.requires_grad for p in outer.parameters())
    assert learned.write_gate.gate.requires_grad
    x = torch.randn(3, H, dtype=dtype, requires_grad=True)
    inner = ResidualGate(H).to(dtype)
    h = inner(outer.enter(x), torch.randn_like(x))
    fixed_y = outer(x, h)
    ref_y = learned(x, h)
    torch.testing.assert_close(fixed_y, ref_y)
    grads = torch.autograd.grad(fixed_y.sum(), (x, inner.gate), retain_graph=True)
    ref = torch.autograd.grad(ref_y.sum(), (x, inner.gate))
    for actual, expected in zip(grads, ref):
        torch.testing.assert_close(actual, expected)
        assert actual.abs().sum() > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nor_equal_init(dtype):
    config = argparse.Namespace(
        hidden_size=H, sequence_parallel=False, layernorm_epsilon=1e-5,
        nor_skip_entry_norm=True, nor_skip_exit_norm=False, residual_gate_temperature=0.3,
        nor_equal_init=True,
    )
    def make_norm(hidden_size, **kwargs):
        return torch.nn.RMSNorm(hidden_size)

    terms = torch.ones(1, H)
    for layer in range(1, 8):
        outer = NestedResidualGate(config, make_norm, layer_number=layer).to(dtype)
        gate = outer.write_gate
        assert gate.gate.requires_grad
        alpha, beta = gate.coefficients(gate.gate)
        terms = torch.cat((alpha * terms, beta.unsqueeze(0)))
        expected = torch.full_like(terms, 1 / math.sqrt(layer + 1))
        torch.testing.assert_close(terms, expected, atol=1e-3 if dtype == torch.bfloat16 else 1e-6, rtol=0)

    config.nor_equal_init = False
    gate = NestedResidualGate(config, make_norm, layer_number=1).write_gate
    torch.testing.assert_close(gate.coefficients(gate.gate)[1], torch.full((H,), 0.5))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("per_channel", [False, True])
def test_zero_start_outer_skip(dtype, per_channel):
    config = argparse.Namespace(
        hidden_size=H, sequence_parallel=False, layernorm_epsilon=1e-5,
        nor_skip_entry_norm=True, nor_skip_exit_norm=True, nor_skip_entry_scale=True,
        nor_zero_start=True, nor_zero_start_per_channel=per_channel,
    )
    outer = NestedResidualGate(config, None).to(dtype)
    assert list(outer.state_dict()) == ["write_gate.gate"]
    gate = outer.write_gate.gate
    assert gate.numel() == (H if per_channel else 1)
    x = torch.ones(2, 1, H, dtype=dtype)
    if per_channel:
        x[..., ::2] = -1  # Opposite gradients would cancel with a scalar gate.
    x.requires_grad_()
    z = torch.randn_like(x, requires_grad=True)
    assert outer.enter(x) is x
    for enabled in [False, True]:
        outer.write_gate.enabled = enabled
        y = outer(x, z)
        assert torch.equal(y, z)
        dx, dz, dg = torch.autograd.grad(y.sum(), (x, z, gate))
        assert dx.count_nonzero() == 0 and torch.equal(dz, torch.ones_like(z))
        expected = x.sum(dim=(0, 1)) if per_channel else x.sum().reshape(1)
        assert torch.equal(dg, expected if enabled else torch.zeros_like(gate))
    with torch.no_grad():
        gate.fill_(0.5)
        if per_channel:
            gate[::2] = 0
    expected = (z.float() + gate.float() * x.float()) / torch.sqrt(1 + gate.float().square())
    torch.testing.assert_close(outer(x, z), expected.to(dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_depth_weighted_average(dtype):
    mixers = [DepthWeightedAverage(i, False) for i in range(1, 8)]
    assert sum(m.weights.numel() for m in mixers) == 35
    states = tuple(torch.randn(5, 2, H, dtype=dtype, requires_grad=True) for _ in range(8))
    for i, mixer in enumerate(mixers, 1):
        torch.testing.assert_close(mixer(states[:i + 1]), states[i], rtol=0, atol=0)
    mixer = mixers[-1]
    init_grad, = torch.autograd.grad(mixer(states).sum(), mixer.weights)
    torch.testing.assert_close(init_grad, torch.stack([s.float().sum() for s in states]))
    with torch.no_grad():
        mixer.weights.copy_(torch.arange(-4, 4) / 8)
    actual = mixer(states)
    ref = (torch.stack(states).float() * mixer.weights[:, None, None, None]).sum(0).to(dtype)
    torch.testing.assert_close(actual, ref)
    params = (*states, mixer.weights)
    for a, b in zip(torch.autograd.grad(actual.sum(), params), torch.autograd.grad(ref.sum(), params)):
        torch.testing.assert_close(a, b)


def test_local_noentry():
    config = argparse.Namespace(
        hidden_size=H, layernorm_epsilon=1e-5, sequence_parallel=False,
        nor_skip_entry_norm=True, nor_skip_exit_norm=False, nor_additive_merges=True,
        nor_local_weighted_average=True,
    )
    def make_block():
        return NestedResidualGate(config, lambda **kw: torch.nn.RMSNorm(H, eps=kw["eps"]))

    blocks = [make_block() for _ in range(7)]
    assert sum(b.local_mix.weights.numel() for b in blocks) == 21
    x, attn, inner = [torch.randn(3, H, requires_grad=True) for _ in range(3)]
    block = blocks[-1]
    out = block(x, inner, post_attention=attn)
    torch.testing.assert_close(out, x + block.output_norm(inner), rtol=0, atol=0)
    grad, = torch.autograd.grad(out.sum(), block.local_mix.weights)
    torch.testing.assert_close(grad[1], attn.sum())
    with torch.no_grad():
        block.local_mix.weights.copy_(torch.tensor([0., 1., 0.]))
    torch.testing.assert_close(block(x, inner, post_attention=attn), attn)
    torch.testing.assert_close(blocks[0](x, inner, post_attention=attn), out)


def test_local_raw_states():
    config = argparse.Namespace(
        hidden_size=H, layernorm_epsilon=1e-5, sequence_parallel=False,
        nor_skip_entry_norm=True, nor_skip_exit_norm=True, nor_additive_merges=True,
        nor_local_weighted_average=True,
    )
    block = NestedResidualGate(config, None)
    x, attn, inner = [torch.randn(3, H, requires_grad=True) for _ in range(3)]
    out = block(x, inner, post_attention=attn)
    torch.testing.assert_close(out, inner, rtol=0, atol=0)
    out.sum().backward()
    torch.testing.assert_close(block.local_mix.weights.grad, torch.stack([x.sum(), attn.sum(), inner.sum()]))
    with torch.no_grad():
        block.local_mix.weights.copy_(torch.tensor([0.25, -0.5, 2.0]))
    torch.testing.assert_close(block(x, inner, post_attention=attn), 0.25 * x - 0.5 * attn + 2 * inner)


def test_additive_noentry():
    config = argparse.Namespace(
        hidden_size=H, layernorm_epsilon=1e-5, sequence_parallel=False,
        nor_skip_entry_norm=True, nor_skip_exit_norm=False, nor_additive_merges=True,
    )
    outer = NestedResidualGate(config, lambda **kw: torch.nn.RMSNorm(H, eps=kw["eps"]))
    assert isinstance(outer.write_gate, AdditiveResidual)
    assert not any(name.endswith(".gate") for name, _ in outer.named_parameters())
    assert not outer.output_norm.weight.requires_grad
    x, attn, moe = [torch.randn(3, H, requires_grad=True) for _ in range(3)]
    add = AdditiveResidual()
    hidden = add(outer.enter(x), attn, x, outer.output_norm)
    actual = outer(x, add(hidden, moe))
    expected = x + outer.output_norm(x * outer.block_pre_affine.weight + attn + moe)
    torch.testing.assert_close(actual, expected)
    params = (x, attn, moe, outer.block_pre_affine.weight)
    for a, b in zip(torch.autograd.grad(actual.sum(), params), torch.autograd.grad(expected.sum(), params)):
        torch.testing.assert_close(a, b)


def test_sigmoid_depth_retrieval():
    x, y, write = [torch.randn(4, 2, H, requires_grad=True) for _ in range(3)]
    mixer = SigmoidDepthRetrieval(H, 1, True, 0.3)
    outer = ResidualGate(H)
    outer.init_write_fraction(0.5)
    gate = mixer.gates[0].gate
    assert gate.sequence_parallel
    assert SigmoidDepthRetrieval(H, 0, False, 0.3)(x, ()) is x
    actual = outer(mixer(y, (x,)), write)
    torch.testing.assert_close(actual, 0.5 * (x + y) + math.sqrt(0.5) * write)
    outer.init_write_fraction(1 / 3)
    torch.testing.assert_close(outer(mixer(y, (x,)), write), (x + y + write) / math.sqrt(3))
    with torch.no_grad():
        gate.uniform_(-0.4, 0.4)
        outer.gate.uniform_(-0.4, 0.4)
    a, b = torch.sigmoid(gate / 0.3), torch.sigmoid(outer.gate / 0.3)
    ref = (1 - b.square()).sqrt() * ((1 - a.square()).sqrt() * x + a * y) + b * write
    actual = outer(mixer(y, (x,)), write)
    torch.testing.assert_close(actual, ref)
    params = (x, y, write, gate, outer.gate)
    for u, v in zip(torch.autograd.grad(actual.sum(), params), torch.autograd.grad(ref.sum(), params)):
        torch.testing.assert_close(u, v)


def test_paired_gate_equivalence():
    from types import SimpleNamespace

    cfg = SimpleNamespace(hidden_size=H, sequence_parallel=False, layernorm_epsilon=1e-5,
                          nor_skip_entry_norm=True, nor_skip_exit_norm=False,
                          residual_gate_temperature=0.3)
    for dtype in (torch.float32, torch.bfloat16):
        history = ResidualGate(H)
        history.init_write_fraction(0.5)
        outer = NestedResidualGate(cfg, lambda **kw: torch.nn.RMSNorm(H, eps=kw["eps"])).to(dtype)
        outer.write_gate.init_write_fraction(0.5)
        x, y, z = [torch.randn(8, 2, H, dtype=dtype, requires_grad=True) for _ in range(3)]
        for randomized in (False, True):
            if randomized:
                with torch.no_grad():
                    history.gate.uniform_(-0.7, 0.7)
                    outer.write_gate.gate.uniform_(-0.7, 0.7)
            ref = outer(history(x, y), z)
            actual = outer(y, z, (x, history))
            torch.testing.assert_close(actual, ref)
            params = (x, y, z, history.gate, outer.write_gate.gate)
            grad = torch.randn_like(ref)
            expected = torch.autograd.grad(ref, params, grad)
            for a, b in zip(torch.autograd.grad(actual, params, grad), expected):
                torch.testing.assert_close(a, b)


def test_depth_retrieval():
    mixer = DepthRetrieval(H, 3, True)
    inputs = tuple(torch.randn(4, 2, H, requires_grad=True) for _ in range(4))
    current, older = inputs[-1], inputs[:-1]
    assert torch.equal(mixer(current, older), current)
    for grad in torch.autograd.grad(mixer(current, older).sum(), mixer.weights):
        assert grad.abs().sum() > 0
    with torch.no_grad():
        for w in mixer.weights:
            w.uniform_(-1, 1)
    weights = torch.stack([*mixer.weights, torch.ones(H)])
    coeff = torch.nn.functional.normalize(weights, dim=0)
    ref = (torch.stack(inputs) * coeff[:, None, None, :]).sum(0)
    actual = mixer(current, older)
    torch.testing.assert_close(actual, ref)
    params = [*inputs, *mixer.weights]
    for a, b in zip(torch.autograd.grad(actual.sum(), params), torch.autograd.grad(ref.sum(), params)):
        torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs Transformer Engine on CUDA")
@pytest.mark.parametrize(
    "span,stacked,skip_norm,wrappers,variant",
    [(1, False, False, 14, ""), (2, False, False, 7, ""), (2, False, True, 7, ""),
     (4, False, False, 4, ""), (4, True, False, 10, ""), (8, False, False, 3, ""),
     (14, False, False, 1, ""), (8, False, False, 3, "noentry142"),
     (8, False, False, 7, "dense142"), (4, False, False, 7, "dense1222"),
     (2, False, False, 7, "innergated"), (2, False, False, 7, "outergated"),
     (4, False, False, 7, "sigmoid1222"), (4, False, False, 7, "equal1222"),
     (14, False, False, 1, "global7"), (2, False, False, 8, "localglobal"),
     (4, False, False, 8, "sigmoidglobal")],
)
def test_nor_spans(span, stacked, skip_norm, wrappers, variant):
    """Compare the actual forward call order to an explicit seven-layer schedule."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.transformer_block import TransformerBlock
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        sigmoid = variant in ("sigmoid1222", "equal1222", "sigmoidglobal")
        global_skip = variant in ("localglobal", "sigmoidglobal")
        dense = sigmoid or variant in ("dense142", "dense1222")
        cfg = TransformerConfig(
            num_layers=7, hidden_size=128, num_attention_heads=4, normalization="RMSNorm",
            hidden_dropout=0.0, attention_dropout=0.0, residual_gate=True, sandwich_norm=True,
            nested_residual_gate=True, nested_residual_span=span,
            nested_residual_stack=stacked,
            nor_additive_inner=variant == "outergated",
            nor_additive_outer=variant == "innergated",
            nor_global_skip=global_skip,
            nor_equal_split=variant == "equal1222", nor_sigmoid_history=sigmoid,
            nor_dense_history=dense, nor_skip_entry_norm=bool(variant),
            nor_skip_attn_norm=skip_norm, qk_layernorm=True,
            attention_backend=AttnBackend.unfused, gradient_accumulation_fusion=False,
        )
        block = TransformerBlock(
            cfg, get_gpt_layer_with_transformer_engine_spec(
                sandwich_norm=True, nor_skip_attn_norm=skip_norm, qk_layernorm=True
            )
        ).cuda()
        order = []
        gates = []
        for i, layer in enumerate(block.layers, 1):
            if sigmoid:
                gate = layer.outer_residual.write_gate
                beta = gate.coefficients(gate.gate)[1]
                fraction = 1 / 3 if variant == "equal1222" else 0.5
                expected_fraction = fraction if i in (3, 5, 7) else 0.25
                torch.testing.assert_close(beta.square(), torch.full_like(beta, expected_fraction))
            attn = layer.self_attention
            assert hasattr(attn.linear_qkv, "layer_norm_weight") == (not skip_norm)
            assert hasattr(attn.q_layernorm, "weight") and hasattr(attn.k_layernorm, "weight")
            if variant in ("innergated", "outergated"):
                inner_cls = ResidualGate if variant == "innergated" else AdditiveResidual
                outer_cls = ResidualGate if variant == "outergated" else AdditiveResidual
                assert isinstance(layer.post_attn_residual_gate, inner_cls)
                assert isinstance(layer.post_mlp_residual_gate, inner_cls)
                assert isinstance(layer.outer_residual.write_gate, outer_cls)
                assert layer.outer_residual.output_norm is not None
            for name, module in layer.named_modules():
                if isinstance(module, (ResidualGate, AdditiveResidual)):
                    label = f"{i}.{name}"
                    gates.append(module)
                    module.register_forward_hook(lambda *args, key=label: order.append(key))
        expected = []
        for i in range(1, 8):
            if sigmoid and i in (3, 5, 7):
                expected.append(f"{i}.depth_retrieval.gates.0")
            expected.append(f"{i}.post_attn_residual_gate")
            if span == 1:
                expected.append(f"{i}.outer_residual.write_gate")
            expected.append(f"{i}.post_mlp_residual_gate")
            if span == 1:
                expected.append(f"{i}.ffn_outer_residual.write_gate")
            elif span == 2 or (i == 1 and span in (4, 8)) or stacked or dense:
                expected.append(f"{i}.outer_residual.write_gate")
            if span == 4 and not dense and i > 1 and i % 2:
                expected.append(f"{i-1}.pair_residual.write_gate")
            if span == 8 and not dense and i in (5, 7):
                start = 2 if i == 5 else 6
                expected.append(f"{start}.pair_residual.write_gate")
            if span == 14 and i == 7:
                expected.append("1.pair_residual.write_gate")
        if global_skip:
            expected.append("1.global_residual.write_gate")
        assert len(gates) == 14 + wrappers + (3 if sigmoid else 0)
        x = torch.randn(32, 2, 128, device="cuda", requires_grad=True)
        y = block(x, attention_mask=None)
        assert order == expected
        y.backward(torch.randn_like(y))
        if dense:
            counts = [0, 0, 1, 0, 1, 0, 1] if span == 4 else [0, 0, 1, 2, 3, 0, 1]
            assert [layer.depth_retrieval.older_count for layer in block.layers] == counts
            for layer in block.layers:
                for w in layer.depth_retrieval.parameters():
                    assert w.grad is not None and torch.isfinite(w.grad).all()
        if skip_norm:
            for layer in block.layers:
                assert layer.attn_pre_affine.weight.grad is not None
                assert layer.outer_residual.input_norm.weight.grad is not None
        for g in gates:
            if isinstance(g, ResidualGate):
                assert g.gate.grad is not None and torch.isfinite(g.gate.grad).all()
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("skip_entry,skip_scale", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("skip_exit", [False, True])
def test_nested_residual_full_state_and_gradients(skip_entry, skip_exit, skip_scale):
    config = argparse.Namespace(
        hidden_size=H, layernorm_epsilon=1e-5, sequence_parallel=False,
        residual_gate_temperature=0.3,
        nor_skip_entry_norm=skip_entry, nor_skip_exit_norm=skip_exit,
        nor_skip_entry_scale=skip_scale,
    )
    def norm(config, hidden_size, eps):
        return torch.nn.RMSNorm(hidden_size, eps=eps)

    outer = NestedResidualGate(config, norm)
    assert isinstance(outer.input_norm, torch.nn.Identity) == skip_entry
    assert (outer.output_norm is None) == skip_exit
    if not skip_exit:
        assert not outer.output_norm.weight.requires_grad
    gates = [ResidualGate(H), ResidualGate(H), outer.write_gate]
    with torch.no_grad():
        for i, gate in enumerate(gates):
            gate.gate.fill_(0.1 * (i - 1))
    x = torch.linspace(-2, 2, 3 * H).reshape(3, H).requires_grad_()
    inner = outer.enter(x)
    inner = gates[0](inner, torch.sin(inner))
    inner = gates[1](inner, torch.cos(inner))
    actual = outer(x, inner)

    def mix(gate, skip, write):
        beta = torch.sigmoid(gate.gate / config.residual_gate_temperature)
        return torch.sqrt(1 - beta.square()) * skip + beta * write

    assert isinstance(outer.block_pre_affine, torch.nn.Identity) == skip_scale
    ref = x if skip_scale else x * outer.block_pre_affine.weight
    if not skip_entry:
        ref = outer.input_norm(ref)
    ref = mix(gates[0], ref, torch.sin(ref))
    ref = mix(gates[1], ref, torch.cos(ref))
    expected = mix(gates[2], x, ref if skip_exit else outer.output_norm(ref))
    torch.testing.assert_close(actual, expected)
    params = [x, *outer.block_pre_affine.parameters()] + [g.gate for g in gates]
    if not skip_entry:
        params.append(outer.input_norm.weight)
    for got, want in zip(torch.autograd.grad(actual.sum(), params),
                         torch.autograd.grad(expected.sum(), params)):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


def _rms(x):
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def _toy(seed=0):
    g = torch.Generator().manual_seed(seed)
    gammas = [torch.randn(H, generator=g, dtype=torch.float64) for _ in range(K)]
    gammas[0][:6] = torch.tensor([-0.7, 0.0, 1e-6, -1e-4, 3.0, 0.02], dtype=torch.float64)   # signs, dead and big gains
    mats = [torch.randn(H, H, generator=g, dtype=torch.float64) for _ in range(K)]
    pre = [torch.randn(H, generator=g, dtype=torch.float64) for _ in range(K)]
    x0 = torch.randn(5, H, generator=g, dtype=torch.float64)
    block = lambda k, stream_in: _rms(torch.tanh((pre[k] * _rms(stream_in)) @ mats[k].T))   # weightless post-norm output
    return gammas, block, x0


def _plain(gammas, block, x0):
    y, reads = x0.clone(), []
    for k in range(K):
        reads.append(_rms(y)); y = y + C * gammas[k] * block(k, y)
    return _rms(y), reads


def _gated(gammas, block, x0, dtype):
    gates = [ResidualGate(H) for _ in range(K)]
    values, signs, affines, final_affine, s = residual_gate_plan([C * g for g in gammas], gates, dtype)
    x, reads = x0.clone(), []
    for k in range(K):
        lam = PreAffine(H).double(); lam.weight.data.copy_(affines[k].double())
        gates[k].gate.data = values[k].clone()
        alpha, beta = gates[k].coefficients(gates[k].gate)
        reads.append(_rms(affines[k].double() * x))
        h = signs[k].double() * block(k, affines[k].double() * x)
        x = alpha.double() * x + beta.double() * h
    return _rms(final_affine.double() * x), reads, s


def test_conversion_reproduces_the_plain_stream_in_fp64():
    gammas, block, x0 = _toy()
    out_p, reads_p = _plain(gammas, block, x0)
    out_g, reads_g, s = _gated(gammas, block, x0, torch.float64)
    for a, b in zip(reads_p, reads_g):
        torch.testing.assert_close(b, a, rtol=0, atol=2e-5)      # fp32 sigmoid in the gate: ~1e-7 per sublayer
    torch.testing.assert_close(out_g, out_p, rtol=0, atol=2e-5)
    assert (s > 0).all() and (s <= 1).all()                       # the gated stream only shrinks


def test_plan_reports_writes_the_clamps_change():
    """With a normal stream scale every write is realized within 1%; with a huge initial scale (a tiny
    embedding norm gain) the alpha clamp caps the writes and the plan reports it; a zero write gain is
    counted apart (it becomes a tiny positive write)."""
    gains = [torch.full((H,), 0.1, dtype=torch.float64) for _ in range(4)]
    gains[0][0] = 0.0
    stats = {}
    residual_gate_plan(gains, [ResidualGate(H) for _ in range(4)], torch.float64, stats=stats)
    assert stats["writes_off_1pct"] == 0 and stats["write_rel_err_max"] < 0.01 and stats["zero_writes"] == 1
    stats = {}
    residual_gate_plan(gains, [ResidualGate(H) for _ in range(4)], torch.float64,
                       initial_scale=torch.full((H,), 1000.0, dtype=torch.float64), stats=stats)
    assert stats["writes_off_1pct"] > 0 and stats["write_rel_err_max"] > 0.5


def test_conversion_with_bf16_parameters_does_not_accumulate_rounding():
    """bf16 rounds every stored value by up to 0.4%; the plan is built from the rounded gates, so every
    sublayer still reads the plain stream to within that rounding, at the last sublayer as at the first."""
    gammas, block, x0 = _toy(1)
    out_p, reads_p = _plain(gammas, block, x0)
    out_g, reads_g, _ = _gated(gammas, block, x0, torch.bfloat16)
    err = [float((b - a).abs().max() / a.abs().max()) for a, b in zip(reads_p, reads_g)]
    assert max(err) < 0.03 and err[-1] < 0.03
    assert float((out_g - out_p).abs().max() / out_p.abs().max()) < 0.03


def test_gate_matches_the_reference_formula_and_is_variance_preserving():
    torch.manual_seed(0)
    gate = ResidualGate(H, temperature=0.3)
    gate.gate.data = torch.randn(H)
    residual, hidden = torch.randn(3, H), torch.randn(3, H)
    beta = torch.sigmoid(gate.gate / 0.3)
    torch.testing.assert_close(gate(residual, hidden), torch.sqrt(1 - beta ** 2) * residual + beta * hidden, rtol=1e-5, atol=1e-6)
    alpha, beta = gate.coefficients(gate.gate)
    torch.testing.assert_close(alpha ** 2 + beta ** 2, torch.ones(H), rtol=1e-5, atol=0)
    out = gate(residual.bfloat16(), hidden.bfloat16())
    assert out.dtype == torch.bfloat16
    affine = PreAffine(H)
    assert torch.equal(affine(residual), residual) and affine(residual.bfloat16()).dtype == torch.bfloat16


def test_plan_signs_and_dead_gains():
    gates = [ResidualGate(4)]
    values, signs, affines, final_affine, s = residual_gate_plan([torch.tensor([-0.5, 0.0, 0.5, 2.0], dtype=torch.float64)], gates)
    assert signs[0].tolist() == [-1.0, 1.0, 1.0, 1.0] and affines[0].tolist() == [1.0] * 4
    beta = gates[0].coefficients(values[0])[1].double()
    torch.testing.assert_close(beta[[0, 2, 3]], torch.tensor([0.5 / math.sqrt(1.25), 0.5 / math.sqrt(1.25), 2 / math.sqrt(5)], dtype=torch.float64), rtol=1e-5, atol=0)
    assert 0 < beta[1] < 1e-6 and torch.isfinite(values[0]).all()                 # a zero gain becomes a (nearly) closed gate
    torch.testing.assert_close(final_affine.double(), 1 / s, rtol=1e-6, atol=0)
    torch.testing.assert_close(s[[0, 2, 3]], torch.tensor([1 / math.sqrt(1.25), 1 / math.sqrt(1.25), 1 / math.sqrt(5)], dtype=torch.float64), rtol=1e-5, atol=0)


def test_arguments_and_defaults():
    from megatron.training.arguments import add_megatron_arguments

    parser = add_megatron_arguments(argparse.ArgumentParser(allow_abbrev=False))
    a = parser.parse_args([])
    assert a.residual_gate is False and a.residual_gate_temperature == 0.3 and a.residual_gate_convert_iteration is None
    a = parser.parse_args(["--residual-gate", "--residual-gate-convert-iteration", "4000"])
    assert a.residual_gate is True and a.residual_gate_convert_iteration == 4000
    assert TransformerConfig.__dataclass_fields__["residual_gate"].default is False


def test_custom_backward_matches_autograd():
    """The gate and the pre-affine keep only their inputs for backward; their hand-written backward
    equals autograd of the plain formula (fp64), for stream-shaped [s, b, h] inputs."""
    import megatron.core.transformer.residual_gate as rg

    torch.manual_seed(0)
    gate = ResidualGate(H, temperature=0.3).double(); gate.gate.data = torch.randn(H, dtype=torch.float64) * 3
    gate.gate.data[:2] = torch.tensor([-40.0, 40.0], dtype=torch.float64)       # clamped alpha, saturated beta
    r = torch.randn(6, 2, H, dtype=torch.float64, requires_grad=True); h = torch.randn(6, 2, H, dtype=torch.float64, requires_grad=True)
    G = torch.randn(6, 2, H, dtype=torch.float64)
    (gate(r, h) * G).sum().backward()
    g2 = gate.gate.detach().clone().requires_grad_(); r2 = r.detach().clone().requires_grad_(); h2 = h.detach().clone().requires_grad_()
    a, b = gate.coefficients(g2); ((a * r2 + b * h2) * G).sum().backward()
    for x, y in ((gate.gate.grad, g2.grad), (r.grad, r2.grad), (h.grad, h2.grad)):
        torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-6)
    aff = PreAffine(H).double(); aff.weight.data = torch.randn(H, dtype=torch.float64)
    x = torch.randn(6, 2, H, dtype=torch.float64, requires_grad=True)
    (aff(x) * G).sum().backward()
    w2 = aff.weight.detach().clone().requires_grad_(); x2 = x.detach().clone().requires_grad_()
    ((x2 * w2) * G).sum().backward()
    torch.testing.assert_close(aff.weight.grad, w2.grad, rtol=1e-6, atol=1e-6)        # computed in fp32
    torch.testing.assert_close(x.grad, x2.grad, rtol=1e-6, atol=1e-6)
    # bf16 stream: output and input grads stay bf16, parameter grads in the parameter's dtype
    gb = ResidualGate(H); xb = torch.randn(4, H, dtype=torch.bfloat16, requires_grad=True); yb = torch.randn(4, H, dtype=torch.bfloat16, requires_grad=True)
    out = gb(xb, yb); out.float().sum().backward()
    assert out.dtype == torch.bfloat16 and xb.grad.dtype == torch.bfloat16 and gb.gate.grad.dtype == torch.float32


def test_sequence_parallel_flag():
    assert ResidualGate(H, sequence_parallel=True).gate.sequence_parallel is True
    assert PreAffine(H, sequence_parallel=True).weight.sequence_parallel is True
    assert ResidualGate(H).gate.sequence_parallel is False and PreAffine(H).weight.sequence_parallel is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Transformer Engine layer)")
@pytest.mark.parametrize("bad", [None, "layernorm", "post_attn_norm_zero_init", "temperature", "cuda_graph"])
def test_gated_layer_rejects_unsupported_settings(bad):
    """A gated sandwich-RMSNorm layer builds (pre-affines, gates, frozen post-norm gains); settings
    the gated update or the conversion do not handle are refused at construction."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_submodules
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_layer import TransformerLayer
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        kw = dict(num_layers=2, hidden_size=12, num_attention_heads=4, use_cpu_initialization=True,
                  normalization="RMSNorm", hidden_dropout=0.0, sandwich_norm=True, residual_gate=True)
        if bad == "layernorm":
            kw["normalization"] = "LayerNorm"
        elif bad == "post_attn_norm_zero_init":
            kw["post_attn_norm_zero_init"] = True
        elif bad == "temperature":
            kw["residual_gate_temperature"] = 0.0
        spec = get_gpt_layer_with_transformer_engine_submodules(sandwich_norm=True)
        if bad == "cuda_graph":           # set after validation: only the gated layer's check is tested
            cfg = TransformerConfig(**kw)
            cfg.cuda_graph_impl = "transformer_engine"
            with pytest.raises(AssertionError, match="CUDA graphs"):
                TransformerLayer(cfg, spec)
        elif bad is None:
            layer = TransformerLayer(TransformerConfig(**kw), spec)
            assert layer.residual_gate and layer.residual_output_scale is None
            assert not layer.post_self_attn_layernorm.weight.requires_grad
            assert not layer.post_mlp_layernorm.weight.requires_grad
            assert layer.attn_pre_affine.weight.requires_grad and layer.post_mlp_residual_gate.gate.requires_grad
        else:
            with pytest.raises(AssertionError):
                TransformerLayer(TransformerConfig(**kw), spec)
    finally:
        Utils.destroy_model_parallel()


class _Norm(torch.nn.Module):
    def __init__(self, w):
        super().__init__(); self.weight = torch.nn.Parameter(w.clone(), requires_grad=False)


class _Layer(torch.nn.Module):
    def __init__(self, number, g_attn, g_mlp):
        super().__init__()
        self.layer_number, self.residual_gate, self.residual_gate_plain_scale = number, True, C
        self.post_self_attn_layernorm, self.post_mlp_layernorm = _Norm(g_attn), _Norm(g_mlp)
        self.attn_pre_affine, self.mlp_pre_affine = PreAffine(H), PreAffine(H)
        self.post_attn_residual_gate, self.post_mlp_residual_gate = ResidualGate(H), ResidualGate(H)


class _Decoder(torch.nn.Module):
    def __init__(self, layers, last):
        super().__init__(); self.layers = torch.nn.ModuleList(layers); self.final_pre_affine = PreAffine(H) if last else None


class _Model(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__(); self.decoder = decoder


def test_pipeline_split_conversion_equals_single_stage(monkeypatch):
    """Two pipeline stages (layers 1-2 and 3-4), each seeing only its own layers, give the same gates,
    pre-affines and final pre-affine as one stage holding all four, once the write gains are gathered."""
    import megatron.core.transformer.residual_gate as rg

    gammas, _, _ = _toy(2)
    full = _Model(_Decoder([_Layer(i + 1, gammas[2 * i], gammas[2 * i + 1]) for i in range(4)], last=True))
    s1 = _Model(_Decoder([_Layer(i + 1, gammas[2 * i], gammas[2 * i + 1]) for i in range(2)], last=False))
    s2 = _Model(_Decoder([_Layer(i + 1, gammas[2 * i], gammas[2 * i + 1]) for i in range(2, 4)], last=True))
    rg.convert_to_residual_gates(full)
    class _Stop(Exception):
        pass
    parts = []
    def capture(local, group):                                       # what each stage contributes
        parts.append(dict(local)); raise _Stop
    monkeypatch.setattr(rg, "_gather_write_gains", capture)
    for st in (s1, s2):
        with pytest.raises(_Stop):
            rg.convert_to_residual_gates(st, "pp")
    assert sorted(parts[0]) == [0, 1, 2, 3] and sorted(parts[1]) == [4, 5, 6, 7]
    merged = {**parts[0], **parts[1]}
    monkeypatch.setattr(rg, "_gather_write_gains", lambda local, group: merged)   # what the exchange returns
    rg.convert_to_residual_gates(s1, "pp"); rg.convert_to_residual_gates(s2, "pp")
    layers = list(s1.decoder.layers) + list(s2.decoder.layers)
    for a, b in zip(full.decoder.layers, layers):
        for n in ("attn_pre_affine", "mlp_pre_affine"):
            assert torch.equal(getattr(a, n).weight, getattr(b, n).weight)
        for n in ("post_attn_residual_gate", "post_mlp_residual_gate"):
            assert torch.equal(getattr(a, n).gate, getattr(b, n).gate)
        assert torch.equal(a.post_self_attn_layernorm.weight, b.post_self_attn_layernorm.weight)
    assert torch.equal(full.decoder.final_pre_affine.weight, s2.decoder.final_pre_affine.weight)
    assert not torch.equal(layers[2].attn_pre_affine.weight, torch.ones(H))           # stage 1 starts from a shrunk stream


def test_conversion_folds_an_embedding_norm_gain_into_the_stream_scale():
    """Plain stream starts at g * n(e); the gated one at sign(g) * n(e) with s_0 = 1/|g| (the gain goes
    into the first pre-affine and the gates). Every read and the output stay the same."""
    gammas, block, e = _toy(2)
    g = torch.randn(H, generator=torch.Generator().manual_seed(7), dtype=torch.float64) * 2
    g[:3] = torch.tensor([-0.5, 4.0, 0.05], dtype=torch.float64)
    out_p, reads_p = _plain(gammas, block, g * _rms(e))
    gates = [ResidualGate(H) for _ in range(K)]
    values, signs, affines, final_affine, s = residual_gate_plan([C * x for x in gammas], gates, torch.float64,
                                                                 initial_scale=1.0 / g.abs())
    assert torch.allclose(affines[0], g.abs())                    # the first pre-affine takes |g|
    x, reads = torch.where(g < 0, -1.0, 1.0) * _rms(e), []
    for k in range(K):
        gates[k].gate.data = values[k].clone()
        alpha, beta = gates[k].coefficients(gates[k].gate)
        reads.append(_rms(affines[k] * x))
        x = alpha.double() * x + beta.double() * signs[k] * block(k, affines[k] * x)
    for a, b in zip(reads_p, reads):
        torch.testing.assert_close(b, a, rtol=0, atol=2e-5)
    torch.testing.assert_close(_rms(final_affine * x), out_p, rtol=0, atol=2e-5)


class _Cfg:
    def __init__(self, embedding_norm):
        self.embedding_norm, self.layernorm_zero_centered_gamma = embedding_norm, False


class _Embedding(torch.nn.Module):
    def __init__(self, g):
        super().__init__(); self.embedding_norm, self.config = _Norm(g), _Cfg(True)


def _emb_stage(numbers, gammas, g, last):
    """A pipeline stage of a model with --embedding-norm; only the first stage (g given) holds the embedding."""
    model = _Model(_Decoder([_Layer(i + 1, gammas[2 * i], gammas[2 * i + 1]) for i in numbers], last=last))
    model.decoder.config = _Cfg(True)
    if g is not None:
        model.embedding = _Embedding(g)
    return model


def test_pipeline_split_conversion_with_embedding_norm_equals_single_stage(monkeypatch):
    """With --embedding-norm the stage that holds the embedding gathers s_0 = 1/|g| to every stage: two
    stages give the same gates and pre-affines as one, the first pre-affine is |g|, the embedding norm
    gain keeps only its sign, and a stage that does not receive s_0 refuses to convert."""
    import megatron.core.transformer.residual_gate as rg

    gammas, _, _ = _toy(2)
    g = torch.randn(H, generator=torch.Generator().manual_seed(7), dtype=torch.float64) * 0.05
    g[:4] = torch.tensor([-0.5, 4.0, 1e-4, -3e-9], dtype=torch.float64)       # sign, big, tiny, below the floor
    full = _emb_stage(range(4), gammas, g, last=True)
    s1, s2 = _emb_stage(range(2), gammas, g, last=False), _emb_stage(range(2, 4), gammas, None, last=True)
    summary = rg.convert_to_residual_gates(full)
    assert summary["embedding_gain_negative"] == int((g < 0).sum()) and summary["embedding_gain_below_floor"] == 1
    lam0 = full.decoder.layers[0].attn_pre_affine.weight.double()
    torch.testing.assert_close(lam0, g.abs().clamp_min(1e-6), rtol=1e-6, atol=0)   # lambda_0 = |g| (fp32 parameter)
    assert torch.equal(full.embedding.embedding_norm.weight.double(), torch.where(g < 0, -1.0, 1.0))
    class _Stop(Exception):
        pass
    parts = []
    def capture(local, group):
        parts.append(dict(local)); raise _Stop
    monkeypatch.setattr(rg, "_gather_write_gains", capture)
    for st in (s1, s2):
        with pytest.raises(_Stop):
            rg.convert_to_residual_gates(st, "pp")
    assert sorted(parts[0]) == [-1, 0, 1, 2, 3] and sorted(parts[1]) == [4, 5, 6, 7]   # -1: the embedding scale
    assert torch.equal(s1.embedding.embedding_norm.weight.double(), g)     # untouched until the plan is complete
    monkeypatch.setattr(rg, "_gather_write_gains", lambda local, group: dict(local))   # stage 2 alone: no s_0
    with pytest.raises(AssertionError, match="embedding"):
        rg.convert_to_residual_gates(s2, "pp")
    merged = {**parts[0], **parts[1]}
    monkeypatch.setattr(rg, "_gather_write_gains", lambda local, group: dict(merged))
    rg.convert_to_residual_gates(s1, "pp"); rg.convert_to_residual_gates(s2, "pp")
    layers = list(s1.decoder.layers) + list(s2.decoder.layers)
    for a, b in zip(full.decoder.layers, layers):
        for n in ("attn_pre_affine", "mlp_pre_affine"):
            assert torch.equal(getattr(a, n).weight, getattr(b, n).weight)
        for n in ("post_attn_residual_gate", "post_mlp_residual_gate"):
            assert torch.equal(getattr(a, n).gate, getattr(b, n).gate)
        assert torch.equal(a.post_self_attn_layernorm.weight, b.post_self_attn_layernorm.weight)
    assert torch.equal(full.decoder.final_pre_affine.weight, s2.decoder.final_pre_affine.weight)
    assert torch.equal(full.embedding.embedding_norm.weight, s1.embedding.embedding_norm.weight)
    # and the result differs from a conversion that ignores the embedding gain
    monkeypatch.undo()
    plain = _Model(_Decoder([_Layer(i + 1, gammas[2 * i], gammas[2 * i + 1]) for i in range(4)], last=True))
    rg.convert_to_residual_gates(plain)
    assert not torch.equal(plain.decoder.layers[2].attn_pre_affine.weight, layers[2].attn_pre_affine.weight)


def test_stage_with_only_the_final_norm_sets_the_final_pre_affine(monkeypatch):
    """A pipeline layout whose last stage holds no decoder layer, only the final norm: that stage
    still sets the final pre-affine from the whole plan, as a single stage would."""
    import megatron.core.transformer.residual_gate as rg

    gammas, _, _ = _toy(4)
    full = _Model(_Decoder([_Layer(i + 1, gammas[2 * i], gammas[2 * i + 1]) for i in range(4)], last=True))
    s1 = _Model(_Decoder([_Layer(i + 1, gammas[2 * i], gammas[2 * i + 1]) for i in range(4)], last=False))
    s2 = _Model(_Decoder([], last=True))
    rg.convert_to_residual_gates(full)
    parts = []
    def capture(local, group):
        parts.append(dict(local)); raise RuntimeError("stop")
    monkeypatch.setattr(rg, "_gather_write_gains", capture)
    for st in (s1, s2):
        with pytest.raises(RuntimeError, match="stop"):
            rg.convert_to_residual_gates(st, "pp")
    assert parts[1] == {}
    merged = {**parts[0], **parts[1]}
    monkeypatch.setattr(rg, "_gather_write_gains", lambda local, group: dict(merged))
    rg.convert_to_residual_gates(s1, "pp"); rg.convert_to_residual_gates(s2, "pp")
    assert torch.equal(s2.decoder.final_pre_affine.weight, full.decoder.final_pre_affine.weight)
    assert not torch.equal(s2.decoder.final_pre_affine.weight, torch.ones(H))


def test_conversion_refuses_a_model_with_mtp_layers():
    """MTP layers are outside the conversion plan: a model holding them is refused."""
    import megatron.core.transformer.residual_gate as rg

    gammas, _, _ = _toy(5)
    m = _Model(_Decoder([_Layer(i + 1, gammas[2 * i], gammas[2 * i + 1]) for i in range(4)], last=True))
    m.mtp = torch.nn.Module()
    with pytest.raises(AssertionError, match="MTP"):
        rg.convert_to_residual_gates(m)


def test_conversion_refuses_a_sharded_main_copy():
    """Under --use-distributed-optimizer the fp32 main copy is a slice of the parameter: the
    conversion must stop with a clear message instead of a shape error or a wrong copy."""
    from megatron.core.transformer.residual_gate import _set

    p = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    p.main_param = torch.zeros(3)
    with pytest.raises(AssertionError, match="shard"):
        _set(p, torch.full((8,), 2.0))
    q = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    q.main_param = torch.zeros(8)
    _set(q, torch.full((8,), 2.0))
    assert torch.equal(q.main_param, torch.full((8,), 2.0))


def test_conversion_sets_the_final_pre_affine_and_the_fp32_main_copies(monkeypatch):
    """Checked against residual_gate_plan itself (not against another conversion): every gate, pre-affine
    and the final pre-affine hold the plan's values, on one stage and on two, with and without an embedding
    norm; and a parameter that has an fp32 main copy in the optimizer gets that copy updated too."""
    import megatron.core.transformer.residual_gate as rg

    gammas, _, _ = _toy(3)
    g = torch.randn(H, generator=torch.Generator().manual_seed(11), dtype=torch.float64) * 0.3
    for emb in (None, g):
        gates = [ResidualGate(H) for _ in range(K)]
        values, signs, affines, final_affine, _ = residual_gate_plan(
            [C * x for x in gammas], gates, torch.float32, None if emb is None else 1.0 / emb.abs().clamp_min(1e-6))
        build = (lambda nums, last, first: _emb_stage(nums, gammas, emb if first else None, last)) if emb is not None else (
            lambda nums, last, first: _Model(_Decoder([_Layer(i + 1, gammas[2 * i], gammas[2 * i + 1]) for i in nums], last=last)))
        full = build(range(4), True, True)
        s1, s2 = build(range(2), False, True), build(range(2, 4), True, False)
        params = [q for m in (full, s1, s2) for q in m.parameters() if q.requires_grad]
        for q in params:                                   # what the distributed optimizer attaches
            q.main_param = torch.nn.Parameter(torch.full_like(q.data, 123.0, dtype=torch.float32))
        rg.convert_to_residual_gates(full)
        parts = []
        def capture(local, group):
            parts.append(dict(local)); raise RuntimeError("stop")
        monkeypatch.setattr(rg, "_gather_write_gains", capture)
        for st in (s1, s2):
            with pytest.raises(RuntimeError, match="stop"):
                rg.convert_to_residual_gates(st, "pp")
        merged = {**parts[0], **parts[1]}
        monkeypatch.setattr(rg, "_gather_write_gains", lambda local, group: dict(merged))
        rg.convert_to_residual_gates(s1, "pp"); rg.convert_to_residual_gates(s2, "pp")
        monkeypatch.undo()
        for layers, final in ((list(full.decoder.layers), full.decoder.final_pre_affine),
                              (list(s1.decoder.layers) + list(s2.decoder.layers), s2.decoder.final_pre_affine)):
            for i, layer in enumerate(layers):
                for j, (aff, gate, norm) in enumerate(((layer.attn_pre_affine, layer.post_attn_residual_gate, layer.post_self_attn_layernorm),
                                                       (layer.mlp_pre_affine, layer.post_mlp_residual_gate, layer.post_mlp_layernorm))):
                    k = 2 * i + j
                    assert torch.equal(aff.weight.data, affines[k]) and torch.equal(gate.gate.data, values[k])
                    assert torch.equal(norm.weight.data.double(), signs[k].double())
            assert torch.equal(final.weight.data, final_affine)              # the final norm's pre-affine
            assert not torch.equal(final.weight.data, torch.ones(H))
        assert s1.decoder.final_pre_affine is None
        for q in params:                                   # fp32 main copies follow the model parameters
            assert torch.equal(q.main_param.data, q.data.float()), "main copy not updated"


def _world_size():
    import os

    return int(os.environ.get("WORLD_SIZE", "1"))


@pytest.mark.skipif(not torch.cuda.is_available() or _world_size() < 2, reason="needs 2 GPUs (torchrun)")
def test_sequence_parallel_gradients_summed_over_tp_equal_full_sequence():
    """TP=2 with sequence parallelism: each rank holds half of the sequence. After the TP sum that
    finalize_model_grads applies to params flagged `sequence_parallel`, the gate and pre-affine
    gradients equal those of the full sequence on one device."""
    from megatron.core import parallel_state as ps
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        tp, rank, group = ps.get_tensor_model_parallel_world_size(), ps.get_tensor_model_parallel_rank(), ps.get_tensor_model_parallel_group()
        gen = torch.Generator().manual_seed(3); S, Bt = 8, 2
        r, h, G = (torch.randn(S, Bt, H, generator=gen).cuda() for _ in range(3))
        g0 = torch.randn(H, generator=gen).cuda(); w0 = torch.randn(H, generator=gen).cuda()
        gate = ResidualGate(H, sequence_parallel=True).cuda(); aff = PreAffine(H, sequence_parallel=True).cuda()
        with torch.no_grad():
            gate.gate.copy_(g0); aff.weight.copy_(w0)
        sl = slice(rank * S // tp, (rank + 1) * S // tp)
        (gate(aff(r[sl]), h[sl]) * G[sl]).sum().backward()
        grads = [gate.gate.grad.clone(), aff.weight.grad.clone()]
        for p, gr in zip((gate.gate, aff.weight), grads):
            assert p.sequence_parallel
            torch.distributed.all_reduce(gr, group=group)
        ref_gate = ResidualGate(H).cuda(); ref_aff = PreAffine(H).cuda()
        with torch.no_grad():
            ref_gate.gate.copy_(g0); ref_aff.weight.copy_(w0)
        (ref_gate(ref_aff(r), h) * G).sum().backward()
        torch.testing.assert_close(grads[0], ref_gate.gate.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(grads[1], ref_aff.weight.grad, rtol=1e-4, atol=1e-4)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available() or _world_size() < 2, reason="needs 2 GPUs (torchrun)")
def test_write_gains_cross_the_pipeline_group_bit_for_bit_without_a_gather(monkeypatch):
    """Two pipeline stages: every stage gets every stage's write gains (and the embedding stream scale)
    bit for bit, a sublayer no stage holds stays missing, and a sublayer held twice is refused. Only
    small all-reduces run: the first gather or larger all-reduce on a process group makes NCCL keep
    more GPU memory for the whole job."""
    import megatron.core.transformer.residual_gate as rg
    from megatron.core import parallel_state as ps
    from tests.unit_tests.test_utilities import Utils

    def no_gather(*args, **kwargs):
        raise AssertionError("the conversion must not gather")

    for name in ("all_gather", "all_gather_object", "all_gather_into_tensor"):
        monkeypatch.setattr(torch.distributed, name, no_gather)
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=2)
    try:
        stage, group = ps.get_pipeline_model_parallel_rank(), ps.get_pipeline_model_parallel_group()
        gen = torch.Generator().manual_seed(11)
        values = {k: torch.randn(300, generator=gen, dtype=torch.float64) * 10.0 ** (k - 2) for k in range(-1, 5)}
        values[1][:4] = torch.tensor([0.0, -0.0, 1e-300, -1e300], dtype=torch.float64)
        held = [(-1, 0, 1), (2, 4)][stage]                                 # nobody holds sublayer 3
        sizes = []
        all_reduce = torch.distributed.all_reduce

        def sized_all_reduce(tensor, *args, **kwargs):
            sizes.append(tensor.numel() * tensor.element_size())
            return all_reduce(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.distributed, "all_reduce", sized_all_reduce)
        merged = rg._gather_write_gains({k: values[k] for k in held}, group)
        monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
        assert len(sizes) == 5 and max(sizes) <= 4096     # the shape, then 6 x 301 values in four messages
        assert sorted(merged) == [-1, 0, 1, 2, 4]
        for k, v in merged.items():
            assert v.dtype == torch.float64 and v.device.type == "cpu" and torch.equal(v, values[k]), k
        with pytest.raises(AssertionError, match="held by 2 pipeline stages"):
            rg._gather_write_gains({0: values[0]}, group)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (compiled path)")
@pytest.mark.parametrize("act_dtype,param_dtype", [(torch.bfloat16, torch.bfloat16),
                                                   (torch.bfloat16, torch.float32),
                                                   (torch.float32, torch.float32)])
def test_compiled_gate_and_pre_affine_match_autograd_of_the_formula(act_dtype, param_dtype):
    """On CUDA (the compiled path), gate(pre_affine(x), y) and its gradients equal autograd of the
    plain formula in fp32, rounded where the modules round: outputs and input gradients up to a rare
    last-bit difference, parameter gradients up to the fp32 summation order."""
    from megatron.core.transformer import residual_gate as rg

    gen = torch.Generator().manual_seed(7)
    S, B, Hc = 33, 2, 96
    r, h, up = (torch.randn(S, B, Hc, generator=gen).to("cuda", act_dtype) for _ in range(3))
    gate, aff = ResidualGate(Hc).cuda(), PreAffine(Hc).cuda()
    with torch.no_grad():
        gate.gate.copy_(torch.randn(Hc, generator=gen))
        gate.gate[:2] = torch.tensor([-12.0, 12.0])                 # saturated beta, clamped alpha
        aff.weight.copy_(torch.rand(Hc, generator=gen) + 0.5)
    gate.to(param_dtype); aff.to(param_dtype)

    x, y = r.clone().requires_grad_(), h.clone().requires_grad_()
    out = gate(aff(x), y)
    out.backward(up)
    assert {rg._gate_forward, rg._gate_backward, rg._affine_forward, rg._affine_backward} <= set(rg._COMPILED)

    g2, w2 = gate.gate.detach().clone().requires_grad_(), aff.weight.detach().clone().requires_grad_()
    x2, y2 = r.clone().requires_grad_(), h.clone().requires_grad_()
    alpha, beta = gate.coefficients(g2)
    xa = (x2.float() * w2.float()).to(act_dtype)
    ref = (alpha * xa.float() + beta * y2.float()).to(act_dtype)
    ref.backward(up)

    for name, a, b in (("out", out, ref), ("d_x", x.grad, x2.grad), ("d_hidden", y.grad, y2.grad)):
        assert a.dtype == b.dtype == act_dtype, name
        if act_dtype == torch.bfloat16:   # fp32 math rounded once to bf16: almost every value is equal
            differing = (a != b).float().mean().item()
            assert differing <= 0.01, f"{name}: {differing:.2%} of the values differ"
        torch.testing.assert_close(a, b, msg=name)
    for name, a, b in (("d_gate", gate.gate.grad, g2.grad), ("d_pre_affine", aff.weight.grad, w2.grad)):
        assert a.dtype == b.dtype == param_dtype, name
        tol = dict(rtol=1e-5, atol=1e-5) if param_dtype == torch.float32 else {}
        torch.testing.assert_close(a, b, msg=name, **tol)


class _SignNorm(torch.nn.Module):
    """RMS norm with a frozen +-1 gain, as the gated post-norms (deterministic, keeps its input)."""

    def __init__(self, hidden, signs):
        super().__init__()
        self.weight = torch.nn.Parameter(signs.clone(), requires_grad=False)

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)
        return y.to(x.dtype) * self.weight


class _MatmulNorm(_SignNorm):
    """A norm whose output depends on autocast (it ends in a matmul, which autocast runs in bf16)."""

    def forward(self, x):
        y = super().forward(x)
        return y @ torch.eye(y.shape[-1], device=y.device, dtype=y.dtype)


def _saved_storages(fn):
    """Run fn() and return (its result, {storage data_ptr: nbytes} of every tensor autograd saved)."""
    saved = {}

    def pack(t):
        st = t.untyped_storage()
        saved[st.data_ptr()] = st.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, saved


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gate_backward_recomputes_the_post_norm_output_from_its_input(device):
    """With norm_input / norm the gate keeps the norm's input instead of its output and recomputes the
    output in backward: same forward, bit-identical gradients, and the norm output is no longer kept."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    gen = torch.Generator().manual_seed(11)
    S, B, Hc = 17, 2, 64
    dt = torch.bfloat16 if device == "cuda" else torch.float32
    r0, a0, up = (torch.randn(S, B, Hc, generator=gen).to(device, dt) for _ in range(3))
    g0 = torch.randn(Hc, generator=gen)
    norm = _SignNorm(Hc, torch.where(torch.randn(Hc, generator=gen) < 0, -1.0, 1.0)).to(device, dt)

    def run(keep_input):
        gate = ResidualGate(Hc).to(device)
        gate.gate.data.copy_(g0)
        gate.to(dt)
        r, a = r0.clone().requires_grad_(), a0.clone().requires_grad_()

        def fwd():
            h = norm(a)
            return (gate(r, h, a, norm) if keep_input else gate(r, h)), h

        (out, h), saved = _saved_storages(fwd)
        out.backward(up)
        return [out, r.grad, a.grad, gate.gate.grad], h.untyped_storage().data_ptr() in saved

    old, old_keeps_h = run(False)
    new, new_keeps_h = run(True)
    for name, x, y in zip(("out", "d_residual", "d_norm_input", "d_gate"), old, new):
        assert x.dtype == y.dtype and torch.equal(x, y), name
    assert old_keeps_h and not new_keeps_h
    with pytest.raises(AssertionError):
        ResidualGate(Hc)(r0, a0, a0, None)
    # a norm weight changed between forward and backward is refused, not silently used
    gate = ResidualGate(Hc).to(device, dt)
    a = a0.clone().requires_grad_()
    out = gate(r0, norm(a), a, norm)
    with torch.no_grad():
        norm.weight.mul_(-1)
    with pytest.raises(AssertionError, match="changed between forward and backward"):
        out.backward(up)
    # a weight whose storage was replaced (as by resharding) is refused too
    gate = ResidualGate(Hc).to(device, dt)
    a = a0.clone().requires_grad_()
    out = gate(r0, norm(a), a, norm)
    norm.weight.data = norm.weight.data.clone()
    with pytest.raises(AssertionError, match="changed between forward and backward"):
        out.backward(up)


@pytest.mark.parametrize("case", ["autocast", "output_hook", "no_grad", "inference_mode"])
def test_gate_keeps_the_norm_output_when_it_cannot_be_replayed(case):
    """Under autocast or with a forward hook on the norm, norm.forward in the backward pass would not
    replay the forward's norm output: the gate keeps that output instead (gradients equal the
    previous code bit for bit). Without a backward pass nothing is kept (no_grad, inference_mode)."""
    import contextlib

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator().manual_seed(12)
    S, B, Hc = 11, 2, 64
    r0, a0, up = (torch.randn(S, B, Hc, generator=gen).to(device) for _ in range(3))
    g0 = torch.randn(Hc, generator=gen)
    signs = torch.where(torch.randn(Hc, generator=gen) < 0, -1.0, 1.0)
    norm = (_MatmulNorm if case == "autocast" else _SignNorm)(Hc, signs).to(device)
    if case == "output_hook":
        norm.register_forward_hook(lambda module, inputs, output: -output)
    ctx = (lambda: torch.autocast(device, dtype=torch.bfloat16)) if case == "autocast" else contextlib.nullcontext

    if case in ("no_grad", "inference_mode"):
        with (torch.no_grad() if case == "no_grad" else torch.inference_mode()):
            gate, norm = ResidualGate(Hc).to(device), _SignNorm(Hc, signs).to(device)   # inference tensors
            a = a0.clone()
            torch.testing.assert_close(gate(r0, norm(a), a, norm), gate(r0, norm(a)))
        return

    def run(keep_input):
        gate = ResidualGate(Hc).to(device)
        gate.gate.data.copy_(g0)
        r, a = r0.clone().requires_grad_(), a0.clone().requires_grad_()
        with ctx():
            h = norm(a)
            out = gate(r, h, a, norm) if keep_input else gate(r, h)
        out.float().backward(up)
        return [out, r.grad, a.grad, gate.gate.grad]

    for name, x, y in zip(("out", "d_residual", "d_norm_input", "d_gate"), run(False), run(True)):
        assert torch.equal(x, y), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Transformer Engine)")
def test_te_rmsnorm_recompute_is_bit_identical():
    """The gate's backward relies on norm.forward(x) giving the forward's output bit for bit; checked
    for Transformer Engine's RMSNorm at a stream shape of 4096 tokens x 8192 channels."""
    te = pytest.importorskip("transformer_engine.pytorch")
    torch.manual_seed(0)
    norm = te.RMSNorm(8192, eps=1e-5, params_dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.where(torch.randn(8192, device="cuda") < 0, -1.0, 1.0))
    norm.weight.requires_grad_(False)
    x = (torch.randn(4096, 1, 8192, device="cuda") * 3).bfloat16().requires_grad_()
    y = norm(x)
    with torch.no_grad():
        y2 = norm.forward(x)
    assert torch.equal(y, y2)


def _te_layer_runs(monkeypatch, residual_gate, previous_code=False, hidden=256, seq=128, batch=2,
                   input_requires_grad=True, microbatches=1):
    """One TE transformer layer (sandwich RMSNorm, bf16, recompute modules as in the large runs) run
    forward and backward: returns (output, grads by name, input grad, bytes held after the forward, layer).
    previous_code: the gate keeps the post-norm output and the pre-affine output is not a checkpoint."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_submodules
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.transformer_layer import TransformerLayer
    from megatron.core.transformer import residual_gate as rg

    if previous_code:
        import megatron.core.transformer.transformer_layer as tl

        class _NoCheckpoint:
            def __init__(self, fp8=False):
                pass

            def checkpoint(self, fn, *args):
                return fn(*args)

            def discard_output_and_register_recompute(self, hook_tensor):
                pass

        orig = rg.ResidualGate.forward
        monkeypatch.setattr(rg.ResidualGate, "forward",
                            lambda self, residual, hidden_states, norm_input=None, norm=None:
                            orig(self, residual, hidden_states))
        monkeypatch.setattr(tl.tensor_parallel, "CheckpointWithoutOutput", _NoCheckpoint)
    model_parallel_cuda_manual_seed(123)
    torch.manual_seed(123)
    cfg = TransformerConfig(num_layers=2, hidden_size=hidden, num_attention_heads=4, use_cpu_initialization=True,
                            normalization="RMSNorm", hidden_dropout=0.0, attention_dropout=0.0,
                            sandwich_norm=True, residual_gate=residual_gate, bf16=True,
                            params_dtype=torch.bfloat16, attention_backend=AttnBackend.unfused,
                            recompute_granularity="selective", recompute_modules=["layernorm"],
                            gradient_accumulation_fusion=True)
    layer = TransformerLayer(cfg, get_gpt_layer_with_transformer_engine_submodules(sandwich_norm=True)).cuda()
    if residual_gate:
        with torch.no_grad():
            g = torch.Generator().manual_seed(5)
            for p in (layer.post_attn_residual_gate.gate, layer.post_mlp_residual_gate.gate):
                p.copy_(torch.randn(p.shape, generator=g))
            for p in (layer.attn_pre_affine.weight, layer.mlp_pre_affine.weight):
                p.copy_(torch.rand(p.shape, generator=g) + 0.5)
            for p in (layer.post_self_attn_layernorm.weight, layer.post_mlp_layernorm.weight):
                p.copy_(torch.where(torch.randn(p.shape, generator=g) < 0, -1.0, 1.0))
    gen = torch.Generator().manual_seed(9)
    x = torch.randn(seq, batch, hidden, generator=gen).cuda().bfloat16().requires_grad_(input_requires_grad)
    up = torch.randn(seq, batch, hidden, generator=gen).cuda().bfloat16()
    for p in layer.parameters():                         # as DDP: TE adds weight gradients into main_grad
        p.main_grad = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
        p.grad_added_to_main_grad = False
    hooks = []
    for p in layer.parameters():                         # and DDP's hook on each gradient accumulator
        if p.requires_grad:
            grad_acc = p.expand_as(p).grad_fn.next_functions[0][0]

            def ddp_hook(*unused, p=p):
                assert p.grad is not None, "param.grad being None is not safe when overlap_grad_reduce is True"
                if not p.grad_added_to_main_grad:
                    p.main_grad.add_(p.grad.data)
                p.grad = None

            grad_acc.register_hook(ddp_hook)
            hooks.append(grad_acc)
    layer(x)[0].backward(up)                             # warm-up: one-time workspaces, compiles
    layer.zero_grad(set_to_none=True)
    for p in layer.parameters():
        p.main_grad.zero_()
        p.grad_added_to_main_grad = False
    x.grad = None
    if microbatches > 1:     # as pipeline parallelism: all forwards first, backwards in another order
        xs = [x] + [(x * (i + 2)).detach().requires_grad_(input_requires_grad) for i in range(1, microbatches)]
        outs = [layer(xi)[0] for xi in xs]
        for i in [1, 0] + list(range(2, microbatches)):
            outs[i].backward(up)
        out, kept = torch.cat([o.detach() for o in outs]), None
        x_grad = torch.cat([xi.grad for xi in xs]) if input_requires_grad else None
    else:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        out = layer(x)[0]
        kept = torch.cuda.memory_allocated() - before    # output + everything kept for backward
        out.backward(up)
        x_grad = x.grad
    # every gradient went through the DDP-like hook into main_grad (TE weights add theirs directly and
    # hand the hook a dummy .grad)
    grads = {n: p.main_grad.clone() for n, p in layer.named_parameters() if p.requires_grad}
    return out.detach(), grads, (x_grad.clone() if x_grad is not None else None), kept, layer


def _same_layer_results(new, old):
    assert torch.equal(new[0], old[0])
    assert (new[2] is None and old[2] is None) or torch.equal(new[2], old[2])
    assert new[1].keys() == old[1].keys()
    for name in new[1]:
        assert torch.equal(new[1][name], old[1][name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Transformer Engine layer)")
def test_gated_te_layer_keeps_no_more_than_the_plain_layer(monkeypatch):
    """A gated TE layer (pre-norms fused into the next linear, as in the GPT TE spec; weight gradients
    added into main_grad, as under DDP) gives bit for bit the output and gradients of the previous
    code, which kept the two post-norm outputs and, through the fused norms, the two pre-affine
    outputs; it now keeps no more memory for backward than the same layer with the plain residual."""
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        hidden, seq, batch = 256, 128, 2
        act = hidden * seq * batch * 2                    # one bf16 activation, bytes
        new = _te_layer_runs(monkeypatch, True, False, hidden, seq, batch)
        with monkeypatch.context() as m:
            old = _te_layer_runs(m, True, True, hidden, seq, batch)
        plain = _te_layer_runs(monkeypatch, False, False, hidden, seq, batch)
        _same_layer_results(new, old)
        # the two post-norm outputs and the two pre-affine outputs are no longer kept
        assert old[3] - new[3] == 4 * act, (old[3], new[3], act)
        assert new[3] <= plain[3] + act // 8, (new[3], plain[3], act)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Transformer Engine layer)")
def test_gated_te_layer_with_a_detached_input(monkeypatch):
    """With an input that needs no gradient the pre-affine is an ordinary op (the checkpoint's
    backward runs through the stream only): the weights, pre-affines included, get the previous
    code's gradients."""
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        new = _te_layer_runs(monkeypatch, True, False, input_requires_grad=False)
        with monkeypatch.context() as m:
            old = _te_layer_runs(m, True, True, input_requires_grad=False)
        _same_layer_results(new, old)
        assert any("pre_affine" in n for n in new[1])
    finally:
        Utils.destroy_model_parallel()



def test_ddp_param_gather_pre_hook_keeps_the_norm_replayable():
    """Megatron DDP's all-gather wait (forward pre-hook on every module with overlap_param_gather)
    does not block the norm replay; any other hook does."""
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
    from megatron.core.transformer.residual_gate import norm_output_recomputable

    norm = _SignNorm(8, torch.ones(8))
    assert norm_output_recomputable(norm)
    handle = norm.register_forward_pre_hook(DistributedDataParallel._make_forward_pre_hook(object()))
    assert norm_output_recomputable(norm)
    handle.remove()
    norm.register_forward_pre_hook(lambda module, args: None)
    assert not norm_output_recomputable(norm)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Transformer Engine layer)")
def test_gated_te_layer_with_microbatches_in_flight(monkeypatch):
    """Three forwards before any backward, then backwards in the order 2nd, 1st, 3rd (as pipeline
    parallelism does): each microbatch keeps its own pre-affine checkpoint, and outputs and gradients
    equal the previous code's bit for bit."""
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        new = _te_layer_runs(monkeypatch, True, False, microbatches=3)
        with monkeypatch.context() as m:
            old = _te_layer_runs(m, True, True, microbatches=3)
        _same_layer_results(new, old)
    finally:
        Utils.destroy_model_parallel()


def test_zero_start_checkpoint_slots():
    from megatron.core.dist_checkpointing.dict_utils import dict_list_map_inplace, merge
    from megatron.core.dist_checkpointing.mapping import ShardedTensor
    from megatron.core.dist_checkpointing.state_dict_utils import load_preprocess
    from megatron.training.checkpointing import _seed_outer_skips

    def shard(key, value):
        return ShardedTensor.from_rank_offsets(key, torch.tensor([float(value)]))

    key = "decoder.layers.0.outer_residual.write_gate.gate"
    template = {
        "model": {"inner": shard("inner", 7), "outer": shard(key, 8)},
        "optimizer": {
            "masters": {0: [shard("a", 1), shard("fp32." + key, 9), shard("b", 2)]},
            "state": {3: {"exp_avg": shard("exp_avg." + key, 10)}},
        },
    }
    restore = _seed_outer_skips(template, 1)
    persistent, local, _ = load_preprocess(template)
    dict_list_map_inplace(lambda item: item.data, persistent)
    loaded = merge(local, persistent)
    restore(loaded)
    assert loaded["model"]["inner"].item() == 7
    assert loaded["model"]["outer"].item() == 0
    assert [p.item() for p in loaded["optimizer"]["masters"][0]] == [1, 0, 2]
    assert loaded["optimizer"]["state"][3]["exp_avg"].item() == 0
