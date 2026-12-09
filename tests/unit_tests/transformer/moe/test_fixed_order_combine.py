# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.moe.moe_utils import fixed_order_moe_sum
from megatron.core.transformer.moe.token_dispatcher import MoEAllGatherTokenDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
def test_dispatcher_sums_in_expert_order(device):
    slots = torch.tensor([1, 0, 1, 1, 3], device=device)
    rows = torch.tensor(
        [[256.0, 4.0], [2.0, 3.0], [1.0, 5.0], [-256.0, 6.0], [7.0, 8.0]],
        dtype=torch.bfloat16,
        device=device,
    )
    dispatcher = MoEAllGatherTokenDispatcher.__new__(MoEAllGatherTokenDispatcher)
    dispatcher.config = SimpleNamespace(moe_allgather_fixed_order_combine=True)
    dispatcher.reversed_local_input_permutation_mapping = slots
    dispatcher.hidden_shape_before_permute = (4, 2)
    dispatcher.router_topk = 3
    expected = rows.new_tensor([[2.0, 3.0], [0.0, 15.0], [0.0, 0.0], [7.0, 8.0]])
    assert torch.equal(dispatcher.combine_preprocess(rows), expected)


def test_expert_credit_and_empty_dispatch():
    slots = torch.tensor([1, 0, 1])
    rows = torch.ones(3, 2, requires_grad=True)
    coeff = torch.arange(1.0, 7.0).reshape(3, 2)
    (fixed_order_moe_sum(rows, slots, 3, 2) * coeff).sum().backward()
    assert torch.equal(rows.grad, coeff.index_select(0, slots))

    empty = torch.empty(0, 2, requires_grad=True)
    result = fixed_order_moe_sum(empty, slots[:0], 3, 2)
    assert torch.equal(result, torch.zeros_like(coeff))
    result.sum().backward()
    assert empty.grad is not None and empty.grad.shape == empty.shape


@pytest.mark.parametrize(
    "kwargs", [{"moe_token_dispatcher_type": "alltoall"}, {"moe_permute_fusion": True}]
)
def test_fixed_order_combine_rejects_unsupported_modes(kwargs):
    with pytest.raises(ValueError, match="unfused allgather"):
        TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            num_moe_experts=4,
            moe_allgather_fixed_order_combine=True,
            **kwargs,
        )
