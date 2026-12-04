# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Param norm with the LayerWise optimizer (port of the test from NVIDIA/Megatron-LM#7132).

Upstream builds Muon with ``get_megatron_optimizer(optimizer="muon")``; the fork's
``dist_muon`` goes through ``get_megatron_muon_optimizer``, so the test uses that. It also runs
on the LayerWise param layout, where the non-Muon params belong to a DistributedOptimizer.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.optimizer import OptimizerConfig
from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
from megatron.core.optimizer.muon import get_megatron_muon_optimizer, muon_manages_param
from megatron.core.optimizer.optimizer import ChainedOptimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training import utils as training_utils
from tests.unit_tests.test_utilities import Utils


def _build_tiny_moe_gpt(expert_parallel_size: int) -> GPTModel:
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=4,
        ffn_hidden_size=16,
        num_moe_experts=2,
        moe_ffn_hidden_size=16,
        moe_shared_expert_intermediate_size=16,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        tensor_model_parallel_size=1,
        expert_model_parallel_size=expert_parallel_size,
        expert_tensor_parallel_size=1,
        use_cpu_initialization=True,
        add_bias_linear=False,
        normalization="RMSNorm",
        moe_grouped_gemm=True,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(
            num_experts=config.num_moe_experts, moe_grouped_gemm=True
        ),
        vocab_size=16,
        max_sequence_length=8,
        position_embedding_type="rope",
    )
    return model.cuda()


@pytest.mark.parametrize("use_param_layout", (False, True))
@pytest.mark.parametrize("expert_parallel_size", (1, 2))
def test_layer_wise_param_norm_counts_owners_before_param_sync(
    monkeypatch, expert_parallel_size, use_param_layout
):
    """Norms use updated owner weights while non-owner model copies remain stale."""
    if Utils.world_size < 4 or Utils.world_size % 2 != 0:
        pytest.skip("test requires an even world size of at least four")

    monkeypatch.setattr(
        training_utils, "get_args", lambda: SimpleNamespace(use_megatron_fsdp=False, bf16=True)
    )
    try:
        Utils.initialize_model_parallel(expert_model_parallel_size=expert_parallel_size)
        model = _build_tiny_moe_gpt(expert_parallel_size).bfloat16()
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(1.0)
        expected_numel = sum(
            p.numel() * (1 if getattr(p, "allreduce", True) else expert_parallel_size)
            for p in model.parameters()
        )

        # overlap_param_gather needs buckets, which DDP builds only with overlap_grad_reduce.
        ddp_config = DistributedDataParallelConfig(
            overlap_param_gather=True, overlap_grad_reduce=True
        )
        if use_param_layout:
            from megatron.training.training import wrap_model_chunks_with_ddp

            model = wrap_model_chunks_with_ddp(
                [model],
                model.config,
                ddp_config,
                use_layer_wise_distributed_optimizer=True,
                layer_wise_param_predicate=muon_manages_param,
            )[0]
        else:
            model = DistributedDataParallel(model.config, ddp_config, model)

        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(with_context_parallel=True)
        pg_collection.expt_dp = parallel_state.get_expert_data_parallel_group()
        optimizer = get_megatron_muon_optimizer(
            OptimizerConfig(
                optimizer="muon",
                lr=0.0,
                bf16=True,
                use_distributed_optimizer=False,
                overlap_param_gather=True,
                muon_tp_mode="duplicated",
            ),
            [model],
            use_gloo_process_groups=False,
            layer_wise_distributed_optimizer=True,
            pg_collection=pg_collection,
        )
        layer_wise = (
            optimizer.chained_optimizers[0]
            if use_param_layout and isinstance(optimizer, ChainedOptimizer)
            else optimizer
        )
        assert isinstance(layer_wise, LayerWiseDistributedOptimizer)
        if not use_param_layout:
            assert layer_wise.overlap_param_gather

        params = list(model.parameters())
        assert all(getattr(p, "main_param_sharded", False) for p in params)
        calc = training_utils.calc_params_l2_norm
        assert calc(model) == pytest.approx(math.sqrt(expected_numel))
        assert calc(model, force_create_fp32_copy=True) == pytest.approx(
            math.sqrt(expected_numel)
        )

        # Simulate an optimizer update before DDP's next parameter gather. Use an
        # exactly representable value, so rounding cannot explain a norm mismatch.
        with torch.no_grad():
            for param in params:
                main_param = getattr(param, "main_param", None)
                if main_param is not None:
                    main_param.fill_(2.0)
                else:
                    # Not the owner: the model copy stays stale and the norm skips it.
                    torch.testing.assert_close(param, torch.ones_like(param))
        assert calc(model) == pytest.approx(2.0 * math.sqrt(expected_numel))
        # Explicit model-copy mode must continue to read the unsynchronized copies.
        assert calc(model, force_create_fp32_copy=True) < 2.0 * math.sqrt(expected_numel)
    finally:
        Utils.destroy_model_parallel()
