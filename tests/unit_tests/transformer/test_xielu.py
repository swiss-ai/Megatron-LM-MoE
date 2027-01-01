# Copyright (c) 2026, Swiss AI / NVIDIA CORPORATION. All rights reserved.

import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.activations import XIELU
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
from megatron.core.optimizer import get_standard_config_overrides
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args
from tests.unit_tests.test_utilities import Utils


def _xielu_reference(
    x: torch.Tensor,
    alpha_p_raw: torch.Tensor,
    alpha_n_raw: torch.Tensor,
    beta: float = 0.5,
    eps: float = -1e-6,
) -> torch.Tensor:
    alpha_p = F.softplus(alpha_p_raw)
    alpha_n = beta + F.softplus(alpha_n_raw)
    return torch.where(
        x > 0,
        alpha_p * x * x + beta * x,
        alpha_n * torch.expm1(torch.clamp(x, max=eps)) - alpha_n * x + beta * x,
    )


def test_xielu_init_and_formula_parity():
    act = XIELU(alpha_p_init=0.8, alpha_n_init=0.8, beta=0.5, eps=-1e-6)
    assert act.alpha_p.shape == (1,)
    assert act.alpha_n.shape == (1,)
    assert torch.allclose(F.softplus(act.alpha_p), torch.tensor([0.8]), atol=1e-6)
    assert torch.allclose(act.beta + F.softplus(act.alpha_n), torch.tensor([0.8]), atol=1e-6)

    # Include negative, zero, positive, and large positive values (which would overflow expm1
    # without eps clamping).
    x = torch.tensor([-5.0, -1.0, -1e-7, 0.0, 1e-7, 1.5, 100.0], dtype=torch.float32, requires_grad=True)
    y = act(x)
    assert torch.isfinite(y).all()

    x_ref = x.detach().clone().requires_grad_(True)
    ap_ref = act.alpha_p.detach().clone().requires_grad_(True)
    an_ref = act.alpha_n.detach().clone().requires_grad_(True)
    y_ref = _xielu_reference(x_ref, ap_ref, an_ref, beta=act.beta, eps=act.eps)

    assert torch.allclose(y, y_ref, atol=1e-6, rtol=1e-6)

    grad_out = torch.linspace(-1.0, 1.0, x.numel())
    y.backward(grad_out)
    y_ref.backward(grad_out)

    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(act.alpha_p.grad).all()
    assert torch.isfinite(act.alpha_n.grad).all()
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(act.alpha_p.grad, ap_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(act.alpha_n.grad, an_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("param_dtype,input_dtype", [
    (torch.float32, torch.float32),
    (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.bfloat16),
])
def test_xielu_dtype_preservation(param_dtype, input_dtype):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    act = XIELU(dtype=param_dtype).to(device)
    x = torch.tensor([-3.0, -0.1, 0.0, 0.5, 50.0], dtype=input_dtype, device=device, requires_grad=True)
    y = act(x)
    assert y.dtype == input_dtype
    assert y.device == x.device
    assert torch.isfinite(y).all()

    y.sum().backward()
    assert x.grad.dtype == input_dtype
    assert act.alpha_p.grad.dtype == param_dtype
    assert act.alpha_n.grad.dtype == param_dtype
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(act.alpha_p.grad).all()
    assert torch.isfinite(act.alpha_n.grad).all()


def test_xielu_grouped_moe_tokens_per_expert():
    act = XIELU(num_local_experts=3)
    with torch.no_grad():
        act.alpha_p.copy_(torch.tensor([-0.5, 0.2, 0.9]))
        act.alpha_n.copy_(torch.tensor([-0.2, 0.4, 1.1]))

    x = torch.randn(5, 8, requires_grad=True)
    tokens_per_expert = [2, 0, 3]

    with pytest.raises(ValueError, match="tokens_per_expert"):
        act(x)

    y = act(x, tokens_per_expert=tokens_per_expert)
    y_e0 = _xielu_reference(x[:2], act.alpha_p[0:1], act.alpha_n[0:1])
    y_e2 = _xielu_reference(x[2:], act.alpha_p[2:3], act.alpha_n[2:3])
    assert torch.allclose(y, torch.cat([y_e0, y_e2], dim=0), atol=1e-6, rtol=1e-6)

    y.sum().backward()
    assert act.alpha_p.grad[1].item() == 0.0
    assert act.alpha_n.grad[1].item() == 0.0
    assert act.alpha_p.grad[0].abs().item() > 0.0
    assert act.alpha_p.grad[2].abs().item() > 0.0


def test_xielu_transformer_config_validation():
    base = dict(num_layers=2, hidden_size=16, num_attention_heads=4)
    cfg = TransformerConfig(**base, xielu=True, bias_activation_fusion=False)
    assert cfg.xielu is True

    with pytest.raises(ValueError, match="gated_linear_unit"):
        TransformerConfig(**base, xielu=True, gated_linear_unit=True, bias_activation_fusion=False)

    with pytest.raises(ValueError, match="bias_activation_fusion"):
        TransformerConfig(**base, xielu=True, bias_activation_fusion=True)

    with pytest.raises(ValueError, match="use_te_activation_func"):
        TransformerConfig(
            **base, xielu=True, bias_activation_fusion=False, use_te_activation_func=True
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        TransformerConfig(**base, xielu=True, xr2=True, bias_activation_fusion=False)


def test_xielu_cli_args():
    cli_base = [
        "prog",
        "--num-layers", "2",
        "--hidden-size", "16",
        "--num-attention-heads", "4",
        "--seq-length", "32",
        "--max-position-embeddings", "32",
        "--micro-batch-size", "1",
        "--global-batch-size", str(max(1, Utils.world_size)),
        "--train-iters", "10",
        "--lr", "1e-4",
        "--bf16",
        "--xielu",
    ]
    with patch.object(sys, "argv", cli_base):
        args = parse_args(ignore_unknown_args=True)
    validate_args(args)
    cfg = core_transformer_config_from_args(args)
    assert cfg.xielu is True
    assert cfg.gated_linear_unit is False
    assert cfg.bias_activation_fusion is False

    with patch.object(sys, "argv", cli_base + ["--swiglu"]):
        args_bad = parse_args(ignore_unknown_args=True)
    validate_args(args_bad)
    with pytest.raises(AssertionError, match="--xielu"):
        core_transformer_config_from_args(args_bad)


class TestXIELUParallelMLP:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.config = TransformerConfig(
            num_layers=2,
            hidden_size=16,
            ffn_hidden_size=32,
            num_attention_heads=4,
            xielu=True,
            bias_activation_fusion=False,
            use_cpu_initialization=True,
        )
        self.mlp = MLP(self.config, get_gpt_layer_local_submodules().mlp.submodules)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_state_dict_keys_and_wd_override(self):
        assert isinstance(self.mlp.activation_func, XIELU)
        sd = self.mlp.state_dict()
        assert "activation_func.alpha_p" in sd
        assert "activation_func.alpha_n" in sd
        assert sd["activation_func.alpha_p"].shape == (1,)
        assert sd["activation_func.alpha_n"].shape == (1,)

        # 1D parameters (including alpha_p/alpha_n) receive wd_mult=0.0 under standard overrides.
        overrides = get_standard_config_overrides(OptimizerConfig())
        for name, param in self.mlp.named_parameters():
            if name in ("activation_func.alpha_p", "activation_func.alpha_n"):
                matched = [ov for key, ov in overrides.items() if key.matches(param, name)]
                assert any(ov.get("wd_mult") == 0.0 for ov in matched), f"No wd_mult=0.0 for {name}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_forward_backward(self):
        mlp = self.mlp.cuda()
        hidden_states = torch.randn(8, 2, self.config.hidden_size, device="cuda", requires_grad=True)
        output, output_bias = mlp(hidden_states)
        assert output.shape == hidden_states.shape
        assert torch.isfinite(output).all()

        (output + output_bias).sum().backward()
        assert mlp.activation_func.alpha_p.grad is not None
        assert mlp.activation_func.alpha_n.grad is not None
        assert torch.isfinite(mlp.activation_func.alpha_p.grad).all()
        assert torch.isfinite(mlp.activation_func.alpha_n.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_xielu_tp_grad_sync():
    if Utils.world_size < 2:
        pytest.skip("Requires at least 2 ranks for TP=2 gradient sync test")

    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)
    try:
        tp_group = parallel_state.get_tensor_model_parallel_group()
        tp_rank = parallel_state.get_tensor_model_parallel_rank()

        torch.manual_seed(42)
        x_full = torch.randn(4, 2, 16, device="cuda")
        grad_full = torch.randn_like(x_full)

        # TP=1 reference on full feature dimension.
        ref_act = XIELU().cuda()
        x_ref = x_full.clone().requires_grad_(True)
        y_ref = ref_act(x_ref)
        y_ref.backward(grad_full)

        # TP=2 sharded along the last (FFN) dimension.
        x_local = x_full.chunk(2, dim=-1)[tp_rank].contiguous().requires_grad_(True)
        grad_local = grad_full.chunk(2, dim=-1)[tp_rank].contiguous()
        tp_act = XIELU(tp_group=tp_group).cuda()
        y_local = tp_act(x_local)
        y_local.backward(grad_local)

        assert torch.allclose(y_local, y_ref.chunk(2, dim=-1)[tp_rank], atol=1e-6, rtol=1e-6)
        assert torch.allclose(tp_act.alpha_p.grad, ref_act.alpha_p.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(tp_act.alpha_n.grad, ref_act.alpha_n.grad, atol=1e-5, rtol=1e-5)
    finally:
        Utils.destroy_model_parallel()
