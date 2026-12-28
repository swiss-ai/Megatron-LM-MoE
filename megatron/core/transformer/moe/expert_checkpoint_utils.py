"""Checkpoint layout adapters shared by MoE expert implementations."""

from dataclasses import replace

import torch

from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.core.transformer.mlp import apply_swiglu_sharded_factory
from megatron.core.utils import deprecated

EXPERT_CKPT_SCHEMA_KEY = 'moe_expert_checkpoint_schema'
EXPERT_CKPT_SCHEMA_LEGACY_OFFLOADING = 'legacy_offloading'
EXPERT_CKPT_HAS_TE_EXTRA_STATE_KEY = 'moe_expert_checkpoint_has_te_extra_state'
EXPERT_CKPT_SWAPS_ROW_COL_GAINS_KEY = 'moe_expert_checkpoint_swaps_row_col_gains'


def is_legacy_offloading_checkpoint(metadata) -> bool:
    """Whether model sharding should request the pre-canonical offloading schema."""
    return (
        metadata is not None
        and metadata.get(EXPERT_CKPT_SCHEMA_KEY) == EXPERT_CKPT_SCHEMA_LEGACY_OFFLOADING
    )


def _expert_key_and_offsets(
    runtime_prefix: str,
    leaf_name: str,
    global_expert_idx: int,
    num_global_experts: int,
    sharded_offsets: tuple,
    singleton_local_shards: bool,
) -> tuple[str, tuple]:
    """Build the on-disk key and prepended expert sharding offsets for one expert tensor."""
    if singleton_local_shards:
        return f'{runtime_prefix}experts.{global_expert_idx}.{leaf_name}', sharded_offsets
    return (
        f'{runtime_prefix}experts.{leaf_name}',
        (*sharded_offsets, (len(sharded_offsets), global_expert_idx, num_global_experts)),
    )


def _swap_last_two(values: tuple) -> tuple:
    """Swap the trailing two spatial entries of a shape, offset, or fragmentation tuple."""
    return (*values[:-2], values[-1], values[-2])


def _build_canonical_expert_shards(
    runtime_prefix: str,
    linear_name: str,
    data: torch.Tensor,
    global_expert_idx: int,
    num_global_experts: int,
    sharded_offsets: tuple,
    replica_id,
    singleton_local_shards: bool,
    gated: bool,
) -> list[ShardedTensor]:
    """Emit canonical Sequential/TE expert ShardedTensor(s) for one [out, in] expert weight."""
    checkpoint_key, offsets = _expert_key_and_offsets(
        runtime_prefix,
        f'{linear_name}.weight',
        global_expert_idx,
        num_global_experts,
        sharded_offsets,
        singleton_local_shards,
    )
    canonical_shard = ShardedTensor.from_rank_offsets(
        checkpoint_key,
        data,
        *offsets,
        replica_id=replica_id,
        prepend_axis_num=len(offsets),
    )
    if not gated:
        return [canonical_shard]
    return apply_swiglu_sharded_factory(canonical_shard, offsets, singleton_local_shards).build()


def make_offloading_expert_canonical_factory(
    parameter: torch.Tensor,
    prefix: str,
    parameter_name: str,
    linear_name: str,
    *,
    global_expert_idx: int,
    num_global_experts: int,
    sharded_offsets: tuple,
    replica_id,
    singleton_local_shards: bool,
    gated: bool = False,
) -> ShardedTensorFactory:
    """Map one 2D [in, out] offloading expert weight to canonical [out, in] Sequential/TE shards."""

    @torch.no_grad()
    def build_fn(key, tensor, rep_id, flattened_range):
        assert flattened_range is None, "flattening unsupported for offloaded experts"
        assert key.endswith(parameter_name), (key, parameter_name)
        runtime_prefix = key[: -len(parameter_name)]
        return _build_canonical_expert_shards(
            runtime_prefix,
            linear_name,
            tensor.transpose(-2, -1).contiguous(),
            global_expert_idx,
            num_global_experts,
            sharded_offsets,
            rep_id,
            singleton_local_shards,
            gated,
        )

    def _shared_key(key: str, _expert_idx: int = 0) -> str:
        assert key.endswith(parameter_name), (key, parameter_name)
        return _expert_key_and_offsets(
            key[: -len(parameter_name)],
            f'{linear_name}.weight',
            global_expert_idx,
            num_global_experts,
            sharded_offsets,
            singleton_local_shards,
        )[0]

    # Preserved across dataclasses.replace(...) so MDDecoupling knows axes (0, 1) are swapped,
    # swaps row_gain<->col_gain to canonical [out, in] orientation, and maps non-split gains
    # to the canonical expert checkpoint key.
    build_fn._transposes_2d_axes = True
    build_fn._swaps_row_col_gains = True
    build_fn._shared_key_fn = _shared_key

    @torch.no_grad()
    def merge_fn(loaded_shards):
        data = torch.cat(loaded_shards, dim=0) if gated else loaded_shards[0]
        return data.transpose(-2, -1).contiguous()

    return ShardedTensorFactory(
        f'{prefix}{parameter_name}', parameter, build_fn, merge_fn, replica_id
    )


def make_fused_offloading_experts_canonical_factory(
    fused_weight: torch.Tensor,
    prefix: str,
    parameter_name: str,
    linear_name: str,
    *,
    num_local_experts: int,
    local_expert_indices_offset: int,
    num_global_experts: int,
    sharded_offsets: tuple,
    replica_id,
    singleton_local_shards: bool,
    gated: bool = False,
) -> ShardedTensorFactory:
    """Map a fused [local_expert, out, in] master to canonical Sequential/TE expert shards."""

    @torch.no_grad()
    def build_fn(key, tensor, rep_id, flattened_range):
        assert flattened_range is None, "flattening unsupported for offloaded experts"
        assert key.endswith(parameter_name), (key, parameter_name)
        runtime_prefix = key[: -len(parameter_name)]
        shards = []
        for local_idx in range(num_local_experts):
            shards.extend(
                _build_canonical_expert_shards(
                    runtime_prefix,
                    linear_name,
                    tensor[local_idx],
                    local_expert_indices_offset + local_idx,
                    num_global_experts,
                    sharded_offsets,
                    rep_id,
                    singleton_local_shards,
                    gated,
                )
            )
        return shards

    def _shared_key(key: str, local_idx: int) -> str:
        assert key.endswith(parameter_name), (key, parameter_name)
        return _expert_key_and_offsets(
            key[: -len(parameter_name)],
            f'{linear_name}.weight',
            local_expert_indices_offset + local_idx,
            num_global_experts,
            sharded_offsets,
            singleton_local_shards,
        )[0]

    build_fn._shared_key_fn = _shared_key

    @torch.no_grad()
    def merge_fn(loaded_shards):
        if gated:
            experts = [
                torch.cat(loaded_shards[i : i + 2], dim=0)
                for i in range(0, len(loaded_shards), 2)
            ]
        else:
            experts = loaded_shards
        return torch.stack(experts, dim=0).contiguous()

    return ShardedTensorFactory(
        f'{prefix}{parameter_name}', fused_weight, build_fn, merge_fn, replica_id
    )


def _transpose_sharded_tensor_meta(
    sh_ten: ShardedTensor,
    *,
    key: str,
    data: torch.Tensor,
    global_offset: tuple,
    axis_fragmentations: tuple,
    replica_id,
) -> ShardedTensor:
    """Return a ShardedTensor copy whose trailing two spatial axes are transposed."""
    return replace(
        sh_ten,
        key=key,
        data=data,
        dtype=data.dtype,
        local_shape=tuple(data.shape),
        global_shape=_swap_last_two(sh_ten.global_shape),
        global_offset=_swap_last_two(global_offset),
        axis_fragmentations=_swap_last_two(axis_fragmentations),
        replica_id=replica_id,
    )


@deprecated(
    version="0.17.0",
    reason=(
        "Legacy OffloadingExpertsMLP checkpoints (experts.weight1/weight2) are deprecated; "
        "this compatibility loader for SequentialMLP and TEGroupedMLP will be removed in a "
        "future release."
    ),
)
def make_legacy_offloading_load_factory(
    canonical_sharded_tensor: ShardedTensor,
    linear_name: str,
    gated: bool = False,
    swaps_row_col_gains: bool = False,
) -> ShardedTensorFactory:
    """Load a legacy [in, out] offloading weight through CPU staging for a canonical param."""
    legacy_weight_name = {'linear_fc1': 'weight1', 'linear_fc2': 'weight2'}[linear_name]
    canonical_suffix = f'{linear_name}.weight'

    def _legacy_key(key: str) -> str:
        assert key.endswith(canonical_suffix), (key, canonical_suffix)
        return f'{key[: -len(canonical_suffix)]}{legacy_weight_name}'

    @torch.no_grad()
    def build_fn(key, tensor, replica_id, flattened_range):
        assert flattened_range is None, "flattening unsupported for legacy offloaded experts"
        legacy_key = _legacy_key(key)
        if gated:
            local_out = canonical_sharded_tensor.local_shape[-2]
            assert local_out % 2 == 0, canonical_sharded_tensor.local_shape
            half_out = local_out // 2
            out_axis = len(canonical_sharded_tensor.global_shape) - 2
            axis_frag = canonical_sharded_tensor.axis_fragmentations[out_axis]
            assert canonical_sharded_tensor.global_offset[out_axis] % local_out == 0
            rank_offset = canonical_sharded_tensor.global_offset[out_axis] // local_out
            part_shape = (*tensor.shape[:-2], half_out, tensor.shape[-1])
            canonical_parts = []
            for part_rank in (rank_offset, rank_offset + axis_frag):
                global_offset = list(canonical_sharded_tensor.global_offset)
                axis_fragmentations = list(canonical_sharded_tensor.axis_fragmentations)
                global_offset[out_axis] = part_rank * half_out
                axis_fragmentations[out_axis] = axis_frag * 2
                canonical_parts.append(
                    (part_shape, tuple(global_offset), tuple(axis_fragmentations))
                )
        else:
            canonical_parts = [
                (
                    tuple(tensor.shape),
                    canonical_sharded_tensor.global_offset,
                    canonical_sharded_tensor.axis_fragmentations,
                )
            ]

        legacy_parts = []
        for part_shape, global_offset, axis_fragmentations in canonical_parts:
            # Load-only CPU staging buffer avoids reading uninitialized GPU weights over PCIe
            # and avoids allocating a second temporary CPU copy during DCP load.
            staged = torch.empty(_swap_last_two(part_shape), dtype=tensor.dtype, device='cpu')
            legacy_parts.append(
                _transpose_sharded_tensor_meta(
                    canonical_sharded_tensor,
                    key=legacy_key,
                    data=staged,
                    global_offset=global_offset,
                    axis_fragmentations=axis_fragmentations,
                    replica_id=replica_id,
                )
            )
        return legacy_parts

    # Preserved across dataclasses.replace(...) so optimizer gain projection knows the
    # emitted template leaves transpose the trailing two spatial axes and translate the key.
    build_fn._transposes_2d_axes = True
    build_fn._swaps_row_col_gains = swaps_row_col_gains
    build_fn._shared_key_fn = lambda key, expert_idx=0: _legacy_key(key)

    @torch.no_grad()
    def merge_fn(loaded_shards):
        if gated:
            return torch.cat([shard.transpose(-2, -1) for shard in loaded_shards], dim=-2)
        return loaded_shards[0].transpose(-2, -1).contiguous()

    return ShardedTensorFactory(
        canonical_sharded_tensor.key,
        canonical_sharded_tensor.data,
        build_fn,
        merge_fn,
        canonical_sharded_tensor.replica_id,
    )


@deprecated(
    version="0.17.0",
    alternative="make_offloading_expert_canonical_factory",
    reason=(
        "Legacy OffloadingExpertsMLP checkpoints (experts.weight1/weight2) are deprecated "
        "and will be removed in a future release."
    ),
)
def build_offloading_expert_sharded_tensor(
    weight_slice: torch.Tensor,
    prefix: str,
    weight_name: str,
    global_expert_idx: int,
    *,
    sharded_offsets: tuple,
    num_global_experts: int,
    replica_id,
    singleton_local_shards: bool,
    transpose: bool,
) -> ShardedTensor:
    """Build one shard in the legacy offloading expert schema."""
    data = weight_slice.transpose(0, 1).contiguous() if transpose else weight_slice
    key, offsets = _expert_key_and_offsets(
        prefix,
        weight_name,
        global_expert_idx,
        num_global_experts,
        sharded_offsets,
        singleton_local_shards,
    )
    return ShardedTensor.from_rank_offsets(
        key,
        data,
        *offsets,
        replica_id=replica_id,
        prepend_axis_num=len(offsets),
    )


@deprecated(
    version="0.17.0",
    alternative="make_fused_offloading_experts_canonical_factory",
    reason=(
        "Legacy OffloadingExpertsMLP checkpoints (experts.weight1/weight2) are deprecated "
        "and will be removed in a future release."
    ),
)
def make_fused_experts_sharded_factory(
    fused_weight: torch.Tensor,
    prefix: str,
    weight_name: str,
    *,
    num_local_experts: int,
    local_expert_indices_offset: int,
    num_global_experts: int,
    sharded_offsets: tuple,
    replica_id,
    singleton_local_shards: bool,
) -> ShardedTensorFactory:
    """Map a fused inplace-FP8 master to the legacy offloading schema."""

    @torch.no_grad()
    def build_fn(key, tensor, rep_id, flattened_range):
        assert flattened_range is None, "flattening unsupported for offloaded experts"
        assert key.endswith(weight_name), (key, weight_name)
        runtime_prefix = key[: -len(weight_name)]
        return [
            build_offloading_expert_sharded_tensor(
                tensor[local_idx],
                runtime_prefix,
                weight_name,
                local_expert_indices_offset + local_idx,
                sharded_offsets=sharded_offsets,
                num_global_experts=num_global_experts,
                replica_id=rep_id,
                singleton_local_shards=singleton_local_shards,
                transpose=True,
            )
            for local_idx in range(num_local_experts)
        ]

    def _shared_key(key: str, local_idx: int) -> str:
        assert key.endswith(weight_name), (key, weight_name)
        ckpt_key, _ = _expert_key_and_offsets(
            key[: -len(weight_name)],
            weight_name,
            local_expert_indices_offset + local_idx,
            num_global_experts,
            sharded_offsets,
            singleton_local_shards,
        )
        return ckpt_key

    build_fn._transposes_2d_axes = True
    build_fn._shared_key_fn = _shared_key

    @torch.no_grad()
    def merge_fn(loaded_shards):
        return torch.stack(
            [shard.transpose(0, 1) for shard in loaded_shards], dim=0
        ).contiguous()

    return ShardedTensorFactory(
        f'{prefix}{weight_name}', fused_weight, build_fn, merge_fn, replica_id
    )
