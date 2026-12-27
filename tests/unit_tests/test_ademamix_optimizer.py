# Copyright (c) 2026, Swiss AI / NVIDIA CORPORATION. All rights reserved.

import math
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import (
    AdEMAMix,
    AdemamixOptimizerConfig,
    OptimizerConfig,
    _get_megatron_optimizer_based_on_param_groups,
    get_megatron_optimizer,
)
from megatron.core.optimizer.ademamix import (
    linear_hl_warmup_scheduler,
    linear_warmup_scheduler,
)
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer, FP32Optimizer
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import parse_args, validate_args
from megatron.training.training import get_megatron_optimizer_config
from tests.unit_tests.test_utilities import Utils


class _SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(16, 32)
        self.linear2 = nn.Linear(32, 8)

    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


class _SimpleMegatronModel(MegatronModule):
    def __init__(self, config: TransformerConfig):
        super().__init__(config=config)
        self.linear1 = nn.Linear(16, 32, bias=False)
        self.linear2 = nn.Linear(32, 16, bias=False)

    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


def _ademamix_reference_step(
    p,
    grad,
    m_fast,
    m_slow,
    v,
    step,
    lr,
    beta1,
    beta2,
    beta3_final,
    alpha_final,
    beta3_warmup,
    alpha_warmup,
    eps,
    weight_decay,
):
    alpha = (
        linear_warmup_scheduler(step, alpha_end=alpha_final, alpha_start=0.0, warmup=alpha_warmup)
        if alpha_warmup is not None and alpha_warmup > 0
        else alpha_final
    )
    beta3 = (
        linear_hl_warmup_scheduler(step, beta_end=beta3_final, beta_start=beta1, warmup=beta3_warmup)
        if beta3_warmup is not None and beta3_warmup > 0
        else beta3_final
    )
    if beta1 != 0.0:
        m_fast = beta1 * m_fast + (1.0 - beta1) * grad
    else:
        m_fast = grad
    m_slow = beta3 * m_slow + (1.0 - beta3) * grad
    v = beta2 * v + (1.0 - beta2) * (grad * grad)

    bc1 = 1.0 - (beta1**step)
    bc2 = 1.0 - (beta2**step)
    denom = (v.sqrt() / math.sqrt(bc2)) + eps
    update = (m_fast / bc1 + alpha * m_slow) / denom + weight_decay * p
    p = p - lr * update
    return p, m_fast, m_slow, v


@pytest.mark.parametrize(
    "beta1,alpha_warmup,beta3_warmup",
    [
        (0.9, 4, 4),
        (0.9, None, None),
        (0.9, -1, 0),
        (0.0, 3, 3),
    ],
)
def test_ademamix_exact_math_and_warmups(beta1, alpha_warmup, beta3_warmup):
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(12, 8, dtype=torch.float64))
    p_ref = p.detach().clone()
    m_fast = torch.zeros_like(p_ref)
    m_slow = torch.zeros_like(p_ref)
    v = torch.zeros_like(p_ref)

    lr, beta2, beta3, alpha, eps, wd = 1e-2, 0.99, 0.999, 5.0, 1e-8, 0.1
    opt = AdEMAMix(
        [p],
        lr=lr,
        betas=(beta1, beta2, beta3),
        alpha=alpha,
        alpha_warmup=alpha_warmup,
        beta3_warmup=beta3_warmup,
        eps=eps,
        weight_decay=wd,
    )

    for step in range(1, 7):
        g = torch.randn_like(p)
        p.grad = g.clone()
        opt.step()

        p_ref, m_fast, m_slow, v = _ademamix_reference_step(
            p_ref,
            g,
            m_fast,
            m_slow,
            v,
            step,
            lr,
            beta1,
            beta2,
            beta3,
            alpha,
            beta3_warmup,
            alpha_warmup,
            eps,
            wd,
        )
        assert torch.allclose(p.detach(), p_ref, atol=1e-12, rtol=1e-12)

    state = opt.state[p]
    assert "exp_avg_slow" in state and "exp_avg_sq" in state
    if beta1 == 0.0:
        assert "exp_avg_fast" not in state
    else:
        assert "exp_avg_fast" in state


def test_ademamix_alpha_zero_matches_adamw():
    torch.manual_seed(7)
    p_mix = nn.Parameter(torch.randn(16, 16, dtype=torch.float64))
    p_adamw = nn.Parameter(p_mix.detach().clone())

    opt_mix = AdEMAMix(
        [p_mix], lr=1e-3, betas=(0.9, 0.999, 0.9999), alpha=0.0, eps=1e-8, weight_decay=0.05
    )
    opt_adamw = torch.optim.AdamW(
        [p_adamw], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05
    )

    for _ in range(5):
        g = torch.randn_like(p_mix)
        p_mix.grad = g.clone()
        p_adamw.grad = g.clone()
        opt_mix.step()
        opt_adamw.step()
        assert torch.allclose(p_mix.detach(), p_adamw.detach(), atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("beta1", [0.9, 0.0])
@pytest.mark.parametrize("numel", [1023, 1024, 100003])
def test_ademamix_fused_triton_matches_eager(beta1, numel):
    torch.manual_seed(123)
    p_fused = nn.Parameter(torch.randn(numel, device="cuda", dtype=torch.float32))
    p_eager = nn.Parameter(p_fused.detach().clone())

    common = dict(
        lr=1e-2,
        betas=(beta1, 0.999, 0.9999),
        alpha=8.0,
        alpha_warmup=4,
        beta3_warmup=4,
        eps=1e-8,
        weight_decay=0.1,
    )
    opt_fused = AdEMAMix([p_fused], fused=True, **common)
    opt_eager = AdEMAMix([p_eager], fused=False, **common)

    for _ in range(6):
        g = torch.randn_like(p_fused)
        p_fused.grad = g.clone()
        p_eager.grad = g.clone()
        opt_fused.step()
        opt_eager.step()

    assert torch.allclose(p_fused.detach(), p_eager.detach(), atol=1e-6, rtol=1e-5)
    for key in ("exp_avg_slow", "exp_avg_sq") + (("exp_avg_fast",) if beta1 != 0.0 else ()):
        assert torch.allclose(
            opt_fused.state[p_fused][key],
            opt_eager.state[p_eager][key],
            atol=1e-6,
            rtol=1e-5,
        )
    if beta1 == 0.0:
        assert "exp_avg_fast" not in opt_fused.state[p_fused]


def test_ademamix_config_validation_and_cli():
    cfg = AdemamixOptimizerConfig(
        lr=1e-4,
        adam_beta1=0.9,
        adam_beta2=0.999,
        ademamix_alpha=8.0,
        ademamix_beta3=0.9999,
        ademamix_alpha_warmup=1000,
        ademamix_beta3_warmup=2000,
    )
    assert cfg.optimizer == "ademamix"
    assert cfg.ademamix_alpha == 8.0
    assert cfg.ademamix_beta3 == 0.9999

    with pytest.raises(NotImplementedError, match="Precision-aware"):
        AdemamixOptimizerConfig(lr=1e-4, use_precision_aware_optimizer=True)

    with pytest.raises(NotImplementedError, match="CPU offloading"):
        AdemamixOptimizerConfig(lr=1e-4, optimizer_cpu_offload=True)

    with pytest.raises(NotImplementedError, match="CUDA graph"):
        AdemamixOptimizerConfig(lr=1e-4, optimizer_cuda_graph=True)

    cli = [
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
        "--optimizer", "ademamix",
        "--ademamix-alpha", "8",
        "--ademamix-beta3", "0.9999",
        "--ademamix-beta3-warmup", "100000",
        "--ademamix-alpha-warmup", "100000",
    ]
    with patch.object(sys, "argv", cli):
        args = parse_args(ignore_unknown_args=True)
    validate_args(args)
    opt_cfg, _ = get_megatron_optimizer_config(args)
    assert isinstance(opt_cfg, AdemamixOptimizerConfig)
    assert opt_cfg.optimizer == "ademamix"
    assert opt_cfg.ademamix_alpha == 8.0
    assert opt_cfg.ademamix_beta3 == 0.9999
    assert opt_cfg.ademamix_beta3_warmup == 100000
    assert opt_cfg.ademamix_alpha_warmup == 100000


@pytest.mark.parametrize("beta1", [0.9, 0.0])
def test_ademamix_factory_and_init_state_fn(beta1):
    model = _SimpleModel()
    config = OptimizerConfig(
        optimizer="ademamix",
        lr=3e-4,
        weight_decay=0.05,
        adam_beta1=beta1,
        adam_beta2=0.999,
        adam_eps=1e-8,
        ademamix_alpha=8.0,
        ademamix_beta3=0.9999,
        ademamix_alpha_warmup=100,
        ademamix_beta3_warmup=200,
    )
    optimizer = _get_megatron_optimizer_based_on_param_groups(
        config=config,
        model_chunks=[model],
        param_groups=[{"params": list(model.parameters()), "is_expert_parallel": False}],
        pg_collection=SimpleNamespace(tp=None),
    )
    assert isinstance(optimizer, FP32Optimizer)
    inner = optimizer.optimizer
    assert isinstance(inner, AdEMAMix)
    group = inner.param_groups[0]
    assert group["betas"] == (beta1, 0.999, 0.9999)
    assert group["alpha"] == 8.0
    assert group["alpha_warmup"] == 100
    assert group["beta3_warmup"] == 200

    optimizer.init_state_fn(inner)
    for p in model.parameters():
        assert "exp_avg_slow" in inner.state[p]
        assert "exp_avg_sq" in inner.state[p]
        if beta1 == 0.0:
            assert "exp_avg_fast" not in inner.state[p]
        else:
            assert "exp_avg_fast" in inner.state[p]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("beta1", [0.9, 0.0])
def test_ademamix_distributed_optimizer_step_and_checkpoint_roundtrip(beta1):
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        tf_config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=4,
            bf16=True,
            params_dtype=torch.bfloat16,
        )
        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=True,
            overlap_grad_reduce=False,
            use_distributed_optimizer=True,
        )
        opt_config = AdemamixOptimizerConfig(
            lr=1e-2,
            weight_decay=0.05,
            bf16=True,
            use_distributed_optimizer=True,
            adam_beta1=beta1,
            adam_beta2=0.999,
            ademamix_alpha=8.0,
            ademamix_beta3=0.9999,
            ademamix_alpha_warmup=10,
            ademamix_beta3_warmup=10,
        )

        def build():
            torch.manual_seed(42)
            base = _SimpleMegatronModel(tf_config).to(dtype=torch.bfloat16, device="cuda")
            ddp = DistributedDataParallel(
                config=tf_config, ddp_config=ddp_config, module=base
            )
            opt = get_megatron_optimizer(opt_config, [ddp])
            return ddp, opt

        ddp1, opt1 = build()
        assert isinstance(opt1, ChainedOptimizer)
        dist_opt1 = opt1.chained_optimizers[0]
        assert isinstance(dist_opt1, DistributedOptimizer)
        expected_keys = (
            ("param", "exp_avg_slow", "exp_avg_fast", "exp_avg_sq")
            if beta1 != 0.0
            else ("param", "exp_avg_slow", "exp_avg_sq")
        )
        assert dist_opt1.optimizer_keys == expected_keys

        # Run 3 training steps.
        dp_rank = parallel_state.get_data_parallel_rank()
        for step_idx in range(3):
            torch.manual_seed(100 + step_idx * 17 + dp_rank)
            x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
            ddp1.zero_grad_buffer()
            opt1.zero_grad()
            loss = ddp1(x).float().pow(2).mean()
            loss.backward()
            ddp1.finish_grad_sync()
            update_successful, _, _ = opt1.step()
            assert update_successful

        # Check sharded_state_dict exposes AdEMAMix state keys (fully_reshardable & dp_reshardable).
        for sharding_type in ("fully_reshardable", "dp_reshardable"):
            sharded_sd = opt1.sharded_state_dict(
                ddp1.sharded_state_dict(),
                metadata={"distrib_optim_sharding_type": sharding_type},
            )
            flat_keys = str(sharded_sd)
            assert "exp_avg_slow" in flat_keys
            assert "exp_avg_sq" in flat_keys
            if beta1 != 0.0:
                assert "exp_avg_fast" in flat_keys
            else:
                assert "exp_avg_fast" not in flat_keys

        # Save state_dict + dp_zero param state and restore into a fresh model/optimizer.
        saved_opt_sd = opt1.state_dict()
        saved_param_state = dist_opt1.get_parameter_state_dp_zero()
        saved_model_sd = {k: v.detach().clone() for k, v in ddp1.module.state_dict().items()}

        ddp2, opt2 = build()
        dist_opt2 = opt2.chained_optimizers[0]
        ddp2.module.load_state_dict(saved_model_sd)
        opt2.load_state_dict(saved_opt_sd)
        dist_opt2.load_parameter_state_from_dp_zero(saved_param_state)

        # Continue training 2 more steps on both and verify exact parity.
        for step_idx in range(3, 5):
            torch.manual_seed(100 + step_idx * 17 + dp_rank)
            x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
            for ddp, opt in ((ddp1, opt1), (ddp2, opt2)):
                ddp.zero_grad_buffer()
                opt.zero_grad()
                loss = ddp(x).float().pow(2).mean()
                loss.backward()
                ddp.finish_grad_sync()
                ok, _, _ = opt.step()
                assert ok

        for (n1, p1), (n2, p2) in zip(
            ddp1.module.named_parameters(), ddp2.module.named_parameters()
        ):
            assert n1 == n2
            assert torch.equal(p1, p2), f"Mismatch after checkpoint resume on {n1}"
    finally:
        Utils.destroy_model_parallel()
