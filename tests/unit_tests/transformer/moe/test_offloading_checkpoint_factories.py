from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.moe.expert_checkpoint_utils import (
    EXPERT_CKPT_HAS_TE_EXTRA_STATE_KEY,
    EXPERT_CKPT_SCHEMA_KEY,
    EXPERT_CKPT_SCHEMA_LEGACY_OFFLOADING,
    make_legacy_offloading_load_factory,
)
from megatron.training.checkpointing import _uses_offloading_experts


@pytest.mark.parametrize("gated", [False, True])
def test_legacy_factory_stages_old_layout_on_cpu_and_transposes_back(gated):
    canonical = torch.arange(24, dtype=torch.bfloat16).view(8, 3)
    expected = torch.arange(100, 124, dtype=torch.bfloat16).view_as(canonical)
    canonical_shard = ShardedTensor.from_rank_offsets(
        "layers.0.mlp.experts.linear_fc1.weight",
        canonical,
        (0, 1, 4),
        replica_id=(0, 0, 0),
        prepend_axis_num=1,
    )
    factory = make_legacy_offloading_load_factory(canonical_shard, "linear_fc1", gated=gated)

    legacy_shards = factory.build()
    assert len(legacy_shards) == (2 if gated else 1)
    legacy = legacy_shards[0]
    assert legacy.key == "layers.0.mlp.experts.weight1"
    assert legacy.local_shape == ((3, 4) if gated else (3, 8))
    assert legacy.global_shape == (4, 3, 8)
    assert legacy.global_offset == (1, 0, 0)
    assert all(shard.data.device.type == "cpu" for shard in legacy_shards)
    assert all(shard.data.is_contiguous() for shard in legacy_shards)
    assert all(shard.data.dtype == canonical.dtype for shard in legacy_shards)

    expected_parts = torch.chunk(expected, 2, dim=-2) if gated else (expected,)
    for shard, expected_part in zip(legacy_shards, expected_parts):
        shard.data.copy_(expected_part.transpose(-2, -1))
    if gated:
        assert legacy_shards[1].global_offset == (1, 0, 4)

    merged = factory.merge_fn([shard.data for shard in legacy_shards])
    assert merged.device.type == "cpu"
    assert merged.dtype == canonical.dtype
    assert merged.is_contiguous()
    assert torch.equal(merged, expected)
    assert torch.equal(canonical, torch.arange(24, dtype=torch.bfloat16).view_as(canonical))


@pytest.mark.parametrize("gated", [False, True])
def test_legacy_factory_supports_etp_sharding(gated):
    full_canonical = torch.arange(8 * 3, dtype=torch.float32).view(8, 3)
    full_legacy = full_canonical.transpose(-2, -1).contiguous()  # (3, 8)
    etp_size = 2
    local_out = 4

    for etp_rank in range(etp_size):
        local_canonical = torch.zeros(local_out, 3, dtype=torch.float32)
        if gated:
            canonical_shard = ShardedTensor.from_rank_offsets(
                "layers.0.mlp.experts.linear_fc1.weight",
                local_canonical,
                (0, 1, 4),
                (1, etp_rank, etp_size),
                replica_id=(0, 0, 0),
                prepend_axis_num=1,
            )
            factory = make_legacy_offloading_load_factory(
                canonical_shard, "linear_fc1", gated=True
            )
            legacy_shards = factory.build()
            assert len(legacy_shards) == 2
            assert legacy_shards[0].global_shape == (4, 3, 8)
            assert legacy_shards[0].global_offset == (1, 0, etp_rank * 2)
            assert legacy_shards[1].global_offset == (1, 0, 4 + etp_rank * 2)
            assert legacy_shards[0].axis_fragmentations == (4, 1, 4)
            assert legacy_shards[1].axis_fragmentations == (4, 1, 4)
            for shard in legacy_shards:
                col_start = shard.global_offset[-1]
                shard.data.copy_(full_legacy[:, col_start : col_start + shard.local_shape[-1]])
            merged = factory.merge_fn([shard.data for shard in legacy_shards])
            expected_w = full_canonical[etp_rank * 2 : (etp_rank + 1) * 2]
            expected_v = full_canonical[4 + etp_rank * 2 : 4 + (etp_rank + 1) * 2]
            assert torch.equal(merged, torch.cat([expected_w, expected_v], dim=0))
        else:
            canonical_shard = ShardedTensor.from_rank_offsets(
                "layers.0.mlp.experts.linear_fc2.weight",
                local_canonical,
                (0, 1, 4),
                (1, etp_rank, etp_size),
                replica_id=(0, 0, 0),
                prepend_axis_num=1,
            )
            factory = make_legacy_offloading_load_factory(
                canonical_shard, "linear_fc2", gated=False
            )
            legacy_shards = factory.build()
            assert len(legacy_shards) == 1
            assert legacy_shards[0].key == "layers.0.mlp.experts.weight2"
            assert legacy_shards[0].global_shape == (4, 3, 8)
            assert legacy_shards[0].global_offset == (1, 0, etp_rank * 4)
            assert legacy_shards[0].axis_fragmentations == (4, 1, 2)
            col_start = legacy_shards[0].global_offset[-1]
            legacy_shards[0].data.copy_(full_legacy[:, col_start : col_start + 4])
            merged = factory.merge_fn([legacy_shards[0].data])
            assert merged.is_contiguous()
            assert torch.equal(merged, full_canonical[etp_rank * 4 : (etp_rank + 1) * 4])


def test_legacy_factory_uses_replacement_optimizer_dtype():
    canonical = torch.zeros(8, 3, dtype=torch.bfloat16)
    canonical_shard = ShardedTensor.from_rank_offsets(
        "layers.0.mlp.experts.linear_fc1.weight",
        canonical,
        (0, 1, 4),
        replica_id=(0, 0, 0),
        prepend_axis_num=1,
    )
    model_factory = make_legacy_offloading_load_factory(canonical_shard, "linear_fc1", gated=True)
    optimizer = torch.arange(24, dtype=torch.float32).view_as(canonical)
    optimizer_factory = replace(model_factory, key=f"optimizer.{model_factory.key}", data=optimizer)

    expected = torch.arange(100, 124, dtype=torch.float32).view_as(optimizer)
    legacy_shards = optimizer_factory.build()
    expected_parts = torch.chunk(expected, 2, dim=-2)
    for shard, expected_part in zip(legacy_shards, expected_parts):
        shard.data.copy_(expected_part.transpose(-2, -1))

    assert all(shard.data.dtype == optimizer.dtype for shard in legacy_shards)
    assert torch.equal(
        optimizer_factory.merge_fn([shard.data for shard in legacy_shards]), expected
    )


class _DummyTELinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(4, 3))

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        return {
            f"{prefix}weight": ShardedTensor.from_rank_offsets(
                f"{prefix}weight", self.weight, replica_id=(0, 0, 0)
            ),
            f"{prefix}_extra_state": "te_extra_state_sentinel",
        }


@pytest.mark.parametrize("is_expert", [False, True])
def test_non_expert_mlp_preserves_te_extra_state_when_flag_false(is_expert):
    mlp = MLP.__new__(MLP)
    torch.nn.Module.__init__(mlp)
    mlp.config = SimpleNamespace(gated_linear_unit=False, add_bias_linear=False)
    mlp.is_expert = is_expert
    mlp.linear_fc1 = _DummyTELinear()
    mlp.linear_fc2 = _DummyTELinear()

    sd = mlp.sharded_state_dict(
        prefix="mlp.", metadata={EXPERT_CKPT_HAS_TE_EXTRA_STATE_KEY: False}
    )
    has_extra = any("_extra_state" in k for k in sd)
    assert has_extra is (not is_expert)


def test_legacy_offloading_compatibility_emits_deprecation_warning():
    assert getattr(make_legacy_offloading_load_factory, "_deprecated", False)
    canonical = torch.zeros(8, 3, dtype=torch.bfloat16)
    canonical_shard = ShardedTensor.from_rank_offsets(
        "layers.0.mlp.experts.linear_fc1.weight",
        canonical,
        (0, 0, 1),
        replica_id=(0, 0, 0),
        prepend_axis_num=1,
    )
    with pytest.warns(DeprecationWarning, match="make_legacy_offloading_load_factory is deprecated"):
        make_legacy_offloading_load_factory(canonical_shard, "linear_fc1", gated=False)

    mlp = MLP.__new__(MLP)
    torch.nn.Module.__init__(mlp)
    mlp.config = SimpleNamespace(gated_linear_unit=False, add_bias_linear=False)
    mlp.is_expert = True
    mlp.linear_fc1 = _DummyTELinear()
    mlp.linear_fc2 = _DummyTELinear()
    with pytest.warns(DeprecationWarning, match="make_legacy_offloading_load_factory is deprecated"):
        mlp.sharded_state_dict(
            prefix="layers.0.mlp.experts.",
            metadata={EXPERT_CKPT_SCHEMA_KEY: EXPERT_CKPT_SCHEMA_LEGACY_OFFLOADING},
        )


@pytest.mark.parametrize(
    ("ckpt_args", "expected"),
    [
        (None, False),
        (SimpleNamespace(moe_use_offloading_experts=False, moe_grouped_gemm=True), False),
        (
            SimpleNamespace(
                moe_use_offloading_experts=True,
                moe_grouped_gemm=False,
                transformer_impl="transformer_engine",
            ),
            False,
        ),
        (
            SimpleNamespace(
                moe_use_offloading_experts=True,
                moe_grouped_gemm=True,
                transformer_impl="transformer_engine",
            ),
            True,
        ),
        (
            SimpleNamespace(
                moe_use_offloading_experts=True,
                moe_grouped_gemm=False,
                transformer_impl="local",
            ),
            True,
        ),
    ],
)
def test_uses_offloading_experts_matches_spec_providers(ckpt_args, expected):
    assert _uses_offloading_experts(ckpt_args) is expected
