# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# NOTE: should we remove this copyright notice? as it is from EPFL this implementation and not from NVIDIA (even though we derive things from the Muon implementation from NVIDIA)

"""MDDecoupling optimizer (magnitude-direction decoupling).

Decouples a 2D weight into a *direction* (hypersphere-normalized weight) and a *magnitude*
(learnable per-axis gains), with an optional Muon-style orthogonalized update on the direction:

  - Direction: post-step L2-sphere projection of the weight (modes: row, col, flat, embed),
    optionally per-class for embedding/output and router weights.
  - Magnitude: optional learnable per-axis gains as a fused reparameterization
    (p = normalized_w * phi(gains)); ``gain_parametrization`` selects phi ∈ {direct, softplus}.
  - Update: AdamW by default, or Muon orthogonalized updates (``use_orthogonal_updates``).

1D params (biases / norms) and (optionally) embedding/output params are routed to a chained
external AdamW by :func:`get_megatron_mddecoupling_optimizer` — the ``MDDecoupling`` class itself
only ever steps on 2D params. Setting ``hypersphere_gains_mode=None`` disables the gain
machinery, so a single class covers both the gains and no-gains cases.
"""

import logging
import math
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

import torch

from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.core.dist_checkpointing.optimizer import (
    _project_replica_id,
    make_sharded_optimizer_tensor_for_axes,
)
from megatron.core.optimizer_param_scheduler import ParamGroupOverride
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import get_pg_size, log_single_rank

# NOTE: these package-level imports are safe because this module is only imported lazily from
# megatron.training.training (never from this package's __init__), so megatron.core.optimizer is
# fully initialized by the time this module loads — same pattern as muon.py.
from . import (
    HAVE_EMERGING_OPTIMIZERS,
    HAVE_EO_V03,
    _get_param_groups,
    check_layer_wise_buffer_routing,
    ddp_uses_layer_wise_param_layout,
    get_distributed_optimizer_for_non_layer_wise_params,
    get_megatron_optimizer,
    get_standard_config_overrides,
)
from .layer_wise_optimizer import LayerWiseDistributedOptimizer
from .muon_logging import _gain_log_family, _norm_log_component, _split_matrix_dp_group
from .optimizer import (
    ChainedOptimizer,
    Float16OptimizerWithFloat16Params,
    FP32Optimizer,
    MegatronOptimizer,
)
from .optimizer_config import OptimizerConfig, ParamKey, ParamPredicate

try:
    import emerging_optimizers
    from emerging_optimizers.orthogonalized_optimizers import (
        get_muon_scale_factor as _emerging_get_muon_scale_factor,
    )
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import (
        newton_schulz,
        newton_schulz_tp,
    )
except ImportError:
    emerging_optimizers = None


logger = logging.getLogger(__name__)


@torch.compile(dynamic=True)
def _local_squared_norm(tensor: torch.Tensor) -> torch.Tensor:
    """Return a local FP32 squared Frobenius norm in a compiled graph."""
    return tensor.float().square().sum()


@torch.compile(dynamic=True)
def _scale_update_to_fixed_norm(
    update: torch.Tensor,
    update_squared_norm: torch.Tensor,
    fixed_weight_norm: torch.Tensor,
) -> torch.Tensor:
    """Scale an update to a fixed norm, mapping a zero update to zero."""
    scale = torch.where(
        update_squared_norm > 0,
        fixed_weight_norm / torch.sqrt(update_squared_norm),
        torch.zeros_like(update_squared_norm),
    )
    return update * scale


_MD_GAIN_STATE_KINDS = {
    "row_gain": "row",
    "row_gain_m": "row",
    "row_gain_v": "row",
    "col_gain": "col",
    "col_gain_m": "col",
    "col_gain_v": "col",
    "flat_gain": "flat",
    "flat_gain_m": "flat",
    "flat_gain_v": "flat",
}

def _normalize_embedding_mode(mode):
    return None if mode == "external" else mode


def md_manages_param(param: torch.Tensor, emb_in_md: bool) -> bool:
    """True for a param that MDDecoupling steps, False for one left to the chained Adam.

    MDDecoupling owns every 2-D matrix except the KDA decay params, plus the embedding and
    output layer when a hypersphere embedding mode is set (``emb_in_md``), plus merged 3-D
    offloaded expert weights. This is also the LayerWise buffer-ownership rule for
    md_decoupling (see :func:`md_layer_wise_param_predicate`), so both must stay in sync.
    """
    if param.ndim == 2:
        is_emb = getattr(param, 'is_embedding_or_output_parameter', False)
        return (not is_emb or emb_in_md) and not getattr(param, 'is_kda_decay_parameter', False)
    return param.ndim == 3 and getattr(param, 'merged_offload_expert', False)


def md_layer_wise_param_predicate():
    """Buffer-ownership rule for LayerWise-managed MDDecoupling matrices.

    Hypersphere embedding/output params return ``False`` (they are routed exclusively to a
    dim0-sharded :class:`DistributedOptimizer`). 3-D expert tensors return ``True`` here and
    in :func:`md_dim0_sharded_param_predicate` so :func:`tag_params_for_buffer_routing`
    dim0-shards them when they fit across DP and falls back to LayerWise otherwise.
    """
    return lambda param: md_manages_param(param, emb_in_md=False)


def md_dim0_sharded_param_predicate(hypersphere_embedding_mode):
    """Buffer-ownership rule for MDDecoupling params sharded on whole dim-0 slices in a
    :class:`DistributedOptimizer` (hypersphere embedding/output layers and 3-D expert tensors)."""
    emb_in_md = _normalize_embedding_mode(hypersphere_embedding_mode) is not None
    return lambda param: (
        (
            emb_in_md
            and md_manages_param(param, emb_in_md=True)
            and not md_manages_param(param, emb_in_md=False)
        )
        or (param.ndim == 3 and getattr(param, 'merged_offload_expert', False))
    )


def _glu_fc1_split_dim(name: str, p: torch.Tensor, gated_linear_unit: bool) -> Optional[int]:
    """Return the fused gate/up dimension for every supported GLU FC1 implementation."""
    if not gated_linear_unit:
        return None
    if p.ndim == 2 and 'linear_fc1.weight' in name:
        # Dense/shared MLP, SequentialMLP experts, and TEGroupedMLP expert weights.
        return 0
    if 'experts.weight1' in name and p.ndim in (2, 3):
        # Offloaded experts store the fused output dimension at tensor dim 1.
        return 1
    return None


def _split_glu_fc1(x: torch.Tensor, split_dim: int):
    """Split a fused GLU FC1 tensor and return its logical matrices plus a merge function."""
    if x.size(split_dim) % 2 != 0:
        raise ValueError(
            f"Fused GLU FC1 dimension {split_dim} must be even, got shape {tuple(x.shape)}"
        )
    if x.ndim == 2:
        return (
            list(torch.chunk(x, 2, dim=split_dim)),
            lambda parts: torch.cat(parts, dim=split_dim),
        )
    if x.ndim == 3 and split_dim == 1:
        parts = [part for expert in x.unbind(0) for part in torch.chunk(expert, 2, dim=0)]
        return (
            parts,
            lambda parts: torch.stack(
                [torch.cat(parts[i:i + 2], dim=0) for i in range(0, len(parts), 2)],
                dim=0,
            ),
        )
    raise ValueError(
        f"Unsupported fused GLU FC1 layout: shape {tuple(x.shape)}, split dim {split_dim}"
    )


def _get_muon_scale_factor(size_out: int, size_in: int, mode: str = "spectral") -> float:
    """Muon orthogonalization scale factor.

    ``shape_up`` (= max(d_out/d_in, d_in/d_out)**0.5) and ``none`` (= 1.0) are handled here;
    all other modes delegate to the emerging_optimizers implementation.
    """
    if mode == "shape_up":
        return max(size_out / size_in, size_in / size_out) ** 0.5
    if mode == "none":
        return 1.0
    return _emerging_get_muon_scale_factor(size_out, size_in, mode=mode)


def _global_rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _is_revived_pre_norm_gain(name: str, param: torch.Tensor, scope: str = "softmax",
                              dense_mlp_in: bool = False, moe_mlp_in: bool = False) -> bool:
    """The pre-norm gains the --md-attention-in-gain-* revive and pull act on: the norm gain fused
    in front of an input projection, which multiplies the same per-input-channel axis as that
    projection's MDDecoupling column gain (the matrices of :meth:`MDDecoupling._is_revived_matrix`).

    ``scope`` selects which attention variants count: ``"softmax"`` (default) is the global softmax
    attention only (TELayerNormColumnParallel linear_qkv); ``"all"`` adds the KDA/GDN in_proj.
    ``dense_mlp_in`` adds the gamma fused in front of the dense MLP linear_fc1 (the dense layers of
    a hybrid dense/MoE stack; MoE experts and shared experts have no fused norm and are excluded by
    the ``.mlp.linear_fc1`` suffix), which collapses the same way as the attention-in gamma.
    ``moe_mlp_in`` adds the standalone pre-MLP norm gamma (``pre_mlp_layernorm``) in front of the
    MoE block. It is shared by the router, the shared expert and the expert / latent input
    projections, so only the gamma is in scope, not their column gains.
    """
    if param.ndim != 1:
        return False
    if dense_mlp_in and name.endswith(".mlp.linear_fc1.layer_norm_weight"):
        return True
    if moe_mlp_in and name.endswith(".pre_mlp_layernorm.weight"):
        return True
    if ".self_attention." not in name:
        return False
    if name.endswith("linear_qkv.layer_norm_weight"):
        return True
    return scope == "all" and name.endswith("in_proj.layer_norm_weight")


def _is_sandwich_post_norm_gain(name: str, param: torch.Tensor) -> bool:
    """The sandwich-norm output gammas (--sandwich-norm): the standalone post_self_attn_layernorm
    and post_mlp_layernorm of a layer. With md_post_norm_gain_pull_coeff > 0 they get the
    decay-to-target pull with that coefficient (no revive)."""
    return param.ndim == 1 and (name.endswith(".post_self_attn_layernorm.weight")
                                or name.endswith(".post_mlp_layernorm.weight"))


# (matrix suffix, suffix of the same layer's standalone norm next to it) for the row/col gain pull.
_ROWCOL_PULL_NORM_PAIRS = (
    (".self_attention.linear_proj.weight", ".post_self_attn_layernorm.weight"),
    (".self_attention.out_proj.weight", ".post_self_attn_layernorm.weight"),
    (".mlp.linear_fc2.weight", ".post_mlp_layernorm.weight"),
)
_MOE_LATENT_PULL_NORM_PAIRS = (
    (".mlp.fc1_latent_proj.weight", ".pre_mlp_layernorm.weight"),
    (".mlp.fc2_latent_proj.weight", ".post_mlp_layernorm.weight"),
)


# QK norms (standalone, MLA's kv_layernorm, and the MLA Q / KV norms fused into the up-projections
# by Transformer Engine) and the KDA/GDN output norm.
_LAYER_PULL_SKIPPED_NORMS = ("q_layernorm", "k_layernorm", "kv_layernorm", "linear_q_up_proj",
                             "linear_kv_up_proj", "out_norm")


def _in_decoder_layer(name: str) -> bool:
    """True for a parameter of a decoder (transformer) layer: not the embedding, the output layer,
    the final norm or the MTP block."""
    return name.startswith("decoder.layers.") or ".decoder.layers." in name


def _is_layer_pull_gamma(name: str) -> bool:
    """Norm gammas that --md-gain-pull-scope layers pulls: every norm gamma of a decoder layer
    (pre-norms fused into the input projections, standalone pre-norms, sandwich post-norms) except
    the QK norms (including MLA's, standalone or fused into linear_q_up_proj / linear_kv_up_proj)
    and the KDA/GDN output norm (out_norm) inside the attention block."""
    module = name.rpartition(".")[0].rpartition(".")[2]
    return _in_decoder_layer(name) and module not in _LAYER_PULL_SKIPPED_NORMS


def _gain_pull_skipped(name: str, skip: Optional[str]) -> bool:
    """True when the parameter name contains one of the comma-separated substrings of
    md_gain_pull_skip: no gain pull (norm gamma, row / column gains) touches that parameter."""
    return any(part and part in name for part in (skip or "").split(","))


def _rowcol_gain_pull_norm_name(name: str, param: torch.Tensor,
                                moe_latent: bool = False) -> Optional[str]:
    """Name of the norm gamma next to an MDDecoupling matrix whose gains md_rowcol_gain_pull_coeff
    pulls when that gamma is pulled, None for every other param: the gamma fused into the input
    projection (linear_qkv, KDA/GDN in_proj, dense linear_fc1) and the same layer's sandwich
    post-norm in front of the output projection (linear_proj, KDA/GDN out_proj ->
    post_self_attn_layernorm; dense linear_fc2 -> post_mlp_layernorm). With ``moe_latent`` (scope
    "moe-latent") also the MoE latent projections (fc1_latent_proj -> pre_mlp_layernorm,
    fc2_latent_proj -> post_mlp_layernorm). Other MoE matrices have none."""
    if param.ndim != 2:
        return None
    if name.endswith((".self_attention.linear_qkv.weight", ".self_attention.in_proj.weight",
                      ".mlp.linear_fc1.weight")):
        return name[:-len("weight")] + "layer_norm_weight"
    pairs = _ROWCOL_PULL_NORM_PAIRS + (_MOE_LATENT_PULL_NORM_PAIRS if moe_latent else ())
    for suffix, norm in pairs:
        if name.endswith(suffix):
            return name[:-len(suffix)] + norm
    return None


@torch.no_grad()
def _revive_pre_norm_gains(torch_optimizer: torch.optim.Optimizer, threshold: float,
                           mean_mode: str = "all") -> Optional[torch.Tensor]:
    """Reset the collapsed entries of every pre-norm gamma tagged ``md_revived_pre_norm_gain`` in
    ``torch_optimizer`` (the chained Adam): entries whose effective gain (stored value + the
    zero-centered offset) is below ``threshold`` in magnitude are set to the mean effective gain of
    their vector and their Adam moments are zeroed. The gamma is replicated across TP and whole per
    rank under the layer-wise optimizer, so the mean is local. Returns the number of entries reset
    (a GPU scalar) or None when no tagged gamma lives in this optimizer."""
    total = None
    for group in torch_optimizer.param_groups:
        for p in group["params"]:
            if not getattr(p, "md_revived_pre_norm_gain", False):
                continue
            offset = float(getattr(p, "md_layernorm_gain_offset", 0.0))
            eff = p + offset if offset else p
            dead = eff.abs() < threshold
            weight = torch.ones_like(eff) if mean_mode == "all" else (~dead).to(eff.dtype)
            mean_eff = (eff * weight).sum() / weight.sum().clamp_min(1.0)
            p.copy_(torch.where(dead, (mean_eff - offset).to(p.dtype), p))
            opt_state = torch_optimizer.state.get(p)
            if opt_state:
                keep = ~dead
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in opt_state and torch.is_tensor(opt_state[key]) and opt_state[key].shape == p.shape:
                        opt_state[key].mul_(keep.to(opt_state[key].dtype))
            n = dead.sum()
            total = n if total is None else total + n
    return total


@torch.no_grad()
def revive_collapsed_gains(optimizer, threshold: float, mean_mode: str = "all") -> int:
    """One-shot revive of collapsed input gains, run once right after the checkpoint is loaded
    (see --md-attention-in-gain-revive-iteration in training.py).

    Resets, on the fp32 main params that the optimizers step on, the collapsed entries of
      - the pre-norm gammas tagged ``md_revived_pre_norm_gain`` (chained Adam), and
      - the MDDecoupling column gains of the matrices in :meth:`MDDecoupling._is_revived_matrix`,
    zeroes their moments, then publishes the new values to the model params: main -> model copy
    on every wrapper, then the layer-wise all-gather so every DP rank sees the owner's values.
    Returns the number of entries reset on this rank.
    """
    from .distrib_optimizer import DistributedOptimizer

    wrappers = list(getattr(optimizer, "chained_optimizers", [optimizer]))
    total = None
    for wrapper in wrappers:
        # The DistributedOptimizer shards 1-D params across DP ranks: a per-vector mean would be
        # computed on a fragment. The MD path uses the layer-wise optimizer (whole params).
        assert not isinstance(wrapper, DistributedOptimizer), (
            "the gain revive needs whole parameters per rank (layer-wise or non-distributed "
            "optimizer), not the DistributedOptimizer; omit --use-layer-wise-param-layout")
        if getattr(wrapper, "is_stub_optimizer", False):
            continue
        inner = wrapper.optimizer
        if isinstance(inner, MDDecoupling):
            n = inner.revive_collapsed_col_gains(threshold, mean_mode)
        else:
            n = _revive_pre_norm_gains(inner, threshold, mean_mode)
        if n is not None:
            total = n if total is None else total + n
    for wrapper in wrappers:
        if not getattr(wrapper, "is_stub_optimizer", False) and hasattr(
            wrapper, "_copy_main_params_to_model_params"
        ):
            wrapper._copy_main_params_to_model_params()
    if hasattr(optimizer, "allgather_params"):
        optimizer.allgather_params()
    n = int(total) if total is not None else 0
    if n:
        # Every rank that owns a revived gain prints (under the layer-wise optimizer rank 0 may
        # own none, and only rank 0 has INFO logging).
        print(f"[rank {_global_rank()}] gain revive: {n} entries reset", flush=True)
    return n


def _tp_partition_dim(p: torch.Tensor) -> Optional[int]:
    """Dimension along which TP shards ``p``, or None when ``p`` is not TP-sharded.

    TE stamps ``partition_dim=0`` on duplicated-mode weights (e.g. the MoE latent projections)
    that Megatron marks ``tensor_model_parallel=False``: every TP rank holds the full matrix.
    """
    if getattr(p, "tensor_model_parallel", None) is False:
        return None
    partition_dim = getattr(p, "partition_dim", None)
    return None if partition_dim == -1 else partition_dim


def _md_gain_retained_axes(gain_kind: str, model_ndim: int) -> tuple[int, ...]:
    """Return model-local axes represented by an MD gain tensor."""
    if model_ndim == 2:
        return {"row": (0,), "col": (1,), "flat": ()}[gain_kind]
    if model_ndim == 3:
        # Merged experts use [local_experts, out, in]. The expert axis is always logical state.
        return {"row": (0, 1), "col": (0, 2), "flat": (0,)}[gain_kind]
    raise ValueError(f'MD gain checkpointing expects a 2D or merged 3D weight, got {model_ndim}D')


def _projected_metadata_signature(
    model_shard: ShardedTensor, retained_axes: tuple[int, ...]
) -> tuple:
    """Metadata used to verify that factory leaves project to the same gain shard."""
    prefix = model_shard.prepend_axis_num
    global_axes = (*range(prefix), *(prefix + axis for axis in retained_axes))
    return (
        prefix,
        tuple(model_shard.global_shape[axis] for axis in global_axes),
        tuple(model_shard.global_offset[axis] for axis in global_axes),
        None
        if model_shard.axis_fragmentations is None
        else tuple(model_shard.axis_fragmentations[axis] for axis in global_axes),
    )


def _build_md_gain_factory(
    model_factory: ShardedTensorFactory,
    gain: torch.Tensor,
    gain_kind: str,
    key: str,
    dim0_shard_offset: Optional[int] = None,
    distributed_optimizer_instance_id: int = 0,
) -> ShardedTensorFactory:
    """Build a gain-specific factory from a model parameter factory.

    Known model factories either split a 2D weight along dim 0 or expose a merged 3D expert
    parameter as one transposed 2D shard per expert. Row gains follow the dim-0 split, while
    column and flat gains are shared by all dim-0 pieces. Merged expert gains retain the expert
    axis and project each per-expert leaf independently.
    """
    model_ndim = model_factory.data.ndim
    if model_ndim not in (2, 3):
        raise ValueError(
            f'Unsupported {model_ndim}D factory-backed parameter for MD gain {key}'
        )

    @torch.no_grad()
    def build_fn(runtime_key, data, replica_id, flattened_range):
        if flattened_range is not None or model_factory.flattened_range is not None:
            raise ValueError(f'Flattened factory-backed MD gains are not supported for {key}')

        template_state = model_factory.build_fn(
            runtime_key,
            model_factory.data,
            replica_id,
            model_factory.flattened_range,
        ) # original model factory build_fn to get the template state for the gain
        template_shards = list(nested_values(template_state))
        if not template_shards or not all(
            isinstance(shard, ShardedTensor) for shard in template_shards
        ):
            raise TypeError(f'Model factory for {key} did not produce ShardedTensor leaves')

        if model_ndim == 3:
            # Fused expert factories store one transposed [in, out] tensor per expert.
            if dim0_shard_offset is not None:
                end_idx = dim0_shard_offset + data.size(0)
                if end_idx > len(template_shards):
                    raise ValueError(
                        f'dim0-sharded expert slice [{dim0_shard_offset}, {end_idx}) exceeds '
                        f'{len(template_shards)} factory shards for {key}'
                    )
                template_shards = template_shards[dim0_shard_offset:end_idx]
            elif len(template_shards) != data.size(0):
                raise ValueError(
                    f'Expected one factory shard per local expert for {key}: '
                    f'{len(template_shards)} != {data.size(0)}'
                )
            expected_leaf_shape = tuple(reversed(model_factory.data.shape[1:]))
            if any(template.local_shape != expected_leaf_shape for template in template_shards):
                raise ValueError(
                    f'Expected transposed per-expert factory shards shaped '
                    f'{expected_leaf_shape} for {key}'
                )
            retained_leaf_axes = {"row": (1,), "col": (0,), "flat": ()}[gain_kind]
            return [
                make_sharded_optimizer_tensor_for_axes(
                    template,
                    data[expert_idx],
                    template.key,
                    retained_leaf_axes,
                    allow_shape_mismatch=(
                        template.allow_shape_mismatch and gain_kind == "row"
                    ),
                )
                for expert_idx, template in enumerate(template_shards)
            ]

        if not all(shard.data.ndim == 2 for shard in template_shards):
            raise ValueError(f'Expected 2D leaves from model factory for {key}')

         # Row gains: one projected shard for each dim-0 W/V leaf. Example: weight [8, 4] (w: [4, 4], v: [4, 4]) then row gain [8] splits into [4] and [4].
        if gain_kind == "row":
            gain_shards = []
            row_offset = 0
            for template in template_shards:
                row_count = template.local_shape[0]
                gain_shards.append(
                    make_sharded_optimizer_tensor_for_axes(
                        template,
                        data.narrow(0, row_offset, row_count),
                        template.key,
                        (0,),
                        allow_shape_mismatch=template.allow_shape_mismatch,
                    )
                )
                row_offset += row_count
            if row_offset != data.size(0):
                raise ValueError(
                    f'Factory row shards for {key} only cover {row_offset} values, '
                    f'expected {data.size(0)}'
                )
            return gain_shards

        # Column and flat gains: one shard shared (the same gain is used by both W and V leaves) by all W/V leaves.
        retained_axes = (1,) if gain_kind == "col" else ()
        expected_signature = _projected_metadata_signature(template_shards[0], retained_axes)
        if any(
            _projected_metadata_signature(template, retained_axes) != expected_signature
            for template in template_shards[1:]
        ):
            raise ValueError(
                f'Model factory leaves do not share one {gain_kind} gain layout for {key}'
            )
        return [
            make_sharded_optimizer_tensor_for_axes(
                template_shards[0], data, runtime_key, retained_axes
            )
        ]

    @torch.no_grad()
    def merge_fn(loaded_shards):
        if model_ndim == 3:
            return torch.stack(loaded_shards, dim=0)
        if gain_kind == "row":
            return torch.cat(loaded_shards, dim=0)
        if len(loaded_shards) != 1:
            raise ValueError(f'Expected one loaded {gain_kind} gain shard for {key}')
        return loaded_shards[0]

    factory_replica_id = model_factory.replica_id
    if model_ndim == 3 and dim0_shard_offset is not None:
        if isinstance(factory_replica_id, tuple) and len(factory_replica_id) == 3:
            factory_replica_id = (*factory_replica_id[:2], distributed_optimizer_instance_id)
        else:
            factory_replica_id = distributed_optimizer_instance_id
    return ShardedTensorFactory(
        key,
        gain,
        build_fn,
        merge_fn,
        factory_replica_id,
    )


class _MDDecouplingBase(torch.optim.Optimizer):
    """AdamW + optional Muon orthogonalized updates + L2 hypersphere post-step weight clipping."""

    supports_dim0_sharded_distopt = True

    def __init__(
        self,
        params,
        # Common.
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        # Adam.
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        # Hypersphere (L2, post-step weight projection only).
        hypersphere_mode: Optional[Literal["row", "col", "flat", "embed"]] = None,
        hypersphere_embedding_mode: Optional[Literal["row", "col", "flat", "embed", "none", "external"]] = None,
        hypersphere_router_mode: Optional[Literal["row", "col", "flat", "embed", "none"]] = None,
        hypersphere_eps: float = 1e-8,
        # Tangential-gradient / preserve-init options (off by default).
        hypersphere_tangential_grad: bool = False,
        hypersphere_preserve_init: bool = False,
        # When True, scale the hypersphere target radius for is_out_proj params (linear_proj,
        # linear_fc2) by 1/sqrt(2 * num_layers) — matches scaled_init_method_normal so the
        # constraint preserves Megatron's depth-aware init for residual-out projections.
        hypersphere_scale_out_proj_init: bool = False,
        num_layers: Optional[int] = None,
        # Where to place the sphere, relative to the shape-native radius (unit row/col slices,
        # sqrt(max(d_out,d_in)) for flat). See _init_radius_scale / _target_slice_radius.
        #   "shape_native": unchanged.
        #   "init":         flat-mode sphere at the init Frobenius norm (init_std=1/sqrt(hidden)),
        #                   fixing narrow matrices (MLA lora, MoE fc2, GQA K/V) whose smaller dim
        #                   != hidden and would otherwise be pulled off init.
        #   "fan_in":       sphere at init_std=1/sqrt(d_in), i.e. ||W||_F = sqrt(d_out) for any
        #                   shape (unit rows), independent of hidden_size.
        hypersphere_radius_mode: Literal["shape_native", "init", "fan_in"] = "shape_native",
        hidden_size: Optional[int] = None,
        # Muon (orthogonalized updates).
        use_orthogonal_updates: bool = False,
        momentum_beta: float = 0.95,
        use_nesterov: bool = True,
        split_qkv: bool = True,
        split_fc1: bool = True,
        qkv_split_shapes: Optional[Sequence[int]] = None,
        qkv_dim: Optional[int] = None,
        is_qkv_fn: Optional[Callable[[torch.Tensor], bool]] = None,
        is_kda_in_proj_fn: Optional[Callable[[torch.Tensor], bool]] = None,
        is_dense_fc1_fn: Optional[Callable[[torch.Tensor], bool]] = None,
        is_kv_up_proj_fn: Optional[Callable[[torch.Tensor], bool]] = None,
        kv_up_proj_split_shapes: Optional[tuple[int, int]] = None,
        is_qkv_down_proj_fn: Optional[Callable[[torch.Tensor], bool]] = None,
        qkv_down_proj_split_shapes: Optional[tuple[int, int]] = None,
        split_mla_per_head: bool = False,
        is_q_up_proj_fn: Optional[Callable[[torch.Tensor], bool]] = None,
        q_up_proj_head_dim: Optional[int] = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        router_scale_mode: str = "none",
        normalize_update_to_weight_norm: bool = False,
        batched_step_size: int = 1,
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed"] = "duplicated",
    ):
        self.fp32_matmul_prec = fp32_matmul_prec
        self.use_nesterov = use_nesterov

        self.hypersphere_mode = hypersphere_mode
        self.hypersphere_embedding_mode = _normalize_embedding_mode(hypersphere_embedding_mode)
        self.hypersphere_router_mode = hypersphere_router_mode
        self.hypersphere_eps = hypersphere_eps
        self.hypersphere_tangential_grad = hypersphere_tangential_grad
        self.hypersphere_preserve_init = hypersphere_preserve_init
        if hypersphere_scale_out_proj_init:
            assert num_layers is not None and num_layers > 0, (
                "hypersphere_scale_out_proj_init=True requires num_layers"
            )
            self.out_proj_radius_scale = 1.0 / math.sqrt(2 * num_layers)
        else:
            self.out_proj_radius_scale = 1.0

        self.hypersphere_radius_mode = hypersphere_radius_mode
        self.hidden_size = hidden_size

        self.split_qkv = split_qkv
        self.split_fc1 = split_fc1
        self.is_qkv_fn = is_qkv_fn if is_qkv_fn is not None else (lambda p: False)
        self.qkv_split_shapes = qkv_split_shapes
        self.qkv_dim = qkv_dim
        self.is_kda_in_proj_fn = (
            is_kda_in_proj_fn if is_kda_in_proj_fn is not None else (lambda p: False)
        )
        self.is_dense_fc1_fn = (
            is_dense_fc1_fn if is_dense_fc1_fn is not None else (lambda p: False)
        )
        self.is_kv_up_proj_fn = (
            is_kv_up_proj_fn if is_kv_up_proj_fn is not None else (lambda p: False)
        )
        self.kv_up_proj_split_shapes = kv_up_proj_split_shapes
        self.is_qkv_down_proj_fn = (
            is_qkv_down_proj_fn if is_qkv_down_proj_fn is not None else (lambda p: False)
        )
        self.qkv_down_proj_split_shapes = qkv_down_proj_split_shapes
        self.split_mla_per_head = split_mla_per_head
        self.is_q_up_proj_fn = (
            is_q_up_proj_fn if is_q_up_proj_fn is not None else (lambda p: False)
        )
        self.q_up_proj_head_dim = q_up_proj_head_dim

        self.coefficient_type = coefficient_type
        self.num_ns_steps = num_ns_steps
        self.scale_mode = scale_mode
        self.router_scale_mode = router_scale_mode
        self.normalize_update_to_weight_norm = normalize_update_to_weight_norm
        if batched_step_size < 1:
            raise ValueError(f"batched_step_size must be at least 1, got {batched_step_size}")
        if batched_step_size > 1 and not HAVE_EO_V03:
            raise ValueError("--muon-ns-batch-size > 1 needs emerging-optimizers >= 0.3.0.")
        self.batched_step_size = batched_step_size
        self.extra_scale_factor = extra_scale_factor
        self._fixed_weight_norms: Dict[torch.Tensor, tuple[torch.Tensor, ...]] = {}

        self.pg_collection = pg_collection
        self.tp_mode = tp_mode

        self._validate_radius_mode()

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            beta1=betas[0],
            beta2=betas[1],
            momentum_beta=momentum_beta,
            step=0,
            eps=eps,
            use_orthogonal_updates=use_orthogonal_updates,
        )
        super().__init__(params, defaults)

        # Ckpt-resume workaround: Megatron's _filter_and_reorder_param_groups (optimizer.py) keys
        # saved groups by (wd_mult, lr_mult, is_expert_parallel, is_decoupled_lr). MDDecoupling's
        # overrides differ only in max_lr / min_lr / use_orthogonal_updates, so multiple groups
        # (matrix, embedding, LM-head, router, ...) collide on that tuple. The loader's dict-based
        # map then silently overwrites colliding entries and reassigns the surviving group's
        # `params` repeatedly, which trips torch.optim.Optimizer.load_state_dict's per-group size
        # check. lr_mult is unused at runtime (OptimizerParamScheduler reads max_lr/min_lr), so a
        # unique tag per group disambiguates the loader without touching training math. Save/load
        # round-trip works because both jobs run this same code in the same param-group order.
        for _i, _g in enumerate(self.param_groups):
            _g['lr_mult'] = float(_i + 1)

        # Normalize parameters at init so the first forward sees on-sphere weights. When
        # hypersphere_preserve_init=True we skip this so the model's init magnitude survives into
        # training (gains absorb the magnitude downstream in MDDecoupling._maybe_init_gain_state).
        if (not self.hypersphere_preserve_init
                and (self.hypersphere_mode is not None
                     or self.hypersphere_embedding_mode is not None
                     or self.hypersphere_router_mode is not None)):
            with torch.no_grad():
                for group in self.param_groups:
                    for p in group["params"]:
                        if p.ndim != 2 and not (len(p.shape) == 3 and getattr(p, "merged_offload_expert", False)):
                            continue
                        is_qkv = self.is_qkv_fn(p)
                        is_out_proj = getattr(p, "is_out_proj", False)
                        is_embedding = getattr(p, "is_embedding_or_output_parameter", False)
                        is_router = getattr(p, "is_router", False)
                        is_merged_offload_expert = getattr(p, "merged_offload_expert", False)
                        self._normalize(p, p, is_qkv=is_qkv, is_out_proj=is_out_proj,
                                        is_embedding=is_embedding, is_router=is_router,
                                        is_merged_offload_expert=is_merged_offload_expert)

    def load_state_dict(self, state_dict):
        """Load optimizer state, keeping this run's per-group LR bounds.

        Param groups (including max_lr / min_lr) are saved in the checkpoint, and
        torch.optim.Optimizer.load_state_dict restores the saved values, so a changed
        --matrix-lr / --router-lr / --output-lr on resume would be silently ignored. The
        scheduler recomputes group['lr'] from max_lr / min_lr every step, so restoring the
        configured bounds after the load is enough. Groups are matched by position, which is
        how torch pairs saved and current groups.
        """
        configured = [(g.get('max_lr'), g.get('min_lr')) for g in self.param_groups]
        super().load_state_dict(state_dict)
        for i, (group, (max_lr, min_lr)) in enumerate(zip(self.param_groups, configured)):
            for key, value in (('max_lr', max_lr), ('min_lr', min_lr)):
                if value is None:
                    continue
                if group.get(key) != value:
                    logger.info(
                        f"MDDecoupling param group {i}: {key} {group.get(key)} from checkpoint "
                        f"-> {value} from current config"
                    )
                group[key] = value

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            group["step"] += 1
            if "momentum_beta" not in group:  # Old checkpoint compat.
                group["momentum_beta"] = group["beta1"]
            for p in group["params"]:
                if p.grad is not None:
                    self._param_step(p, group)

        return loss

    def _param_step(self, p, group):
        grad = p.grad
        state = self.state[p]

        if "exp_avg" not in state:  # row_gain may already be present from gains.
            state["exp_avg"] = torch.zeros_like(grad)
            if not group["use_orthogonal_updates"] and group["beta2"] != 0:
                state["exp_avg_sq"] = torch.zeros_like(grad)

        exp_avg = state["exp_avg"]
        beta1 = group["beta1"]
        momentum_beta = group["momentum_beta"]
        is_qkv = self.is_qkv_fn(p)
        is_out_proj = getattr(p, "is_out_proj", False)
        is_embedding = getattr(p, "is_embedding_or_output_parameter", False)
        is_router = getattr(p, "is_router", False)
        is_merged_offload_expert = getattr(p, "merged_offload_expert", False)

        if group["use_orthogonal_updates"] and self.normalize_update_to_weight_norm:
            # Cache before decoupled weight decay so preserve-init captures the actual first-step
            # weight norm and ordinary hypersphere mode captures its projected fixed radius.
            self._cache_fixed_weight_norms(
                p,
                is_qkv,
                is_embedding,
                is_router,
                is_merged_offload_expert,
            )
        # A hypersphere-normalized matrix is projected back onto its fixed-radius sphere at the
        # end of this step (see the post-step normalization below), which discards any global
        # rescaling of `p`. Weight decay on such a param does NOT decay it — it only re-weights
        # the direction update to an effective lr/(1 - wd*lr). Skip WD for those: magnitude is
        # carried by the gains (decayed via gains_weight_decay) and the non-normalized params are
        # decayed by the chained Adam. `_will_normalize` mirrors the guard on the post-step
        # normalization so the two stay in lockstep.
        _will_normalize = (
            (p.ndim == 2 or (p.ndim == 3 and is_merged_offload_expert))
            and self._resolve_mode(is_embedding, is_router) is not None
        )

        # Strip the radial component of grad before it feeds any momentum buffer or 2nd-moment
        # estimate (applies to both Muon and AdamW).
        if self.hypersphere_tangential_grad:
            self._project_tangent_inplace(
                p, grad, is_qkv=is_qkv, is_out_proj=is_out_proj,
                is_embedding=is_embedding, is_router=is_router,
                is_merged_offload_expert=is_merged_offload_expert,
            )

        if group["use_orthogonal_updates"]:  # Muon branch.
            if _split_matrix_dp_group(p) is not None:
                raise ValueError(
                    "dim0-sharded 2-D matrices don't support Muon orthogonal updates; "
                    "Newton-Schulz requires the full matrix on one rank."
                )
            assert emerging_optimizers is not None, (
                "emerging_optimizers package required for --use-orthogonal-updates"
            )
            if not _will_normalize:
                self._apply_weight_decay_inplace(p, group)
            exp_avg.lerp_(grad, 1 - momentum_beta)
            if self.use_nesterov:
                grad = grad.lerp(exp_avg, momentum_beta)
            else:
                grad = exp_avg
            use_radius_scale = self._use_radius_scale(
                self._resolve_mode(is_embedding, is_router), is_router
            )
            with emerging_optimizers.utils.fp32_matmul_precision(self.fp32_matmul_prec):
                update = self._orthogonalize_param(
                    p,
                    grad,
                    is_qkv=is_qkv,
                    use_radius_scale=use_radius_scale,
                    is_merged_offload_expert=is_merged_offload_expert,
                    is_router=is_router,
                )
            # Shrink Muon update for is_out_proj params to match the smaller target sphere. Muon's
            # shape_up (and spectral) scale targets the natural RMS of a unit-row/col matrix; with
            # target radius 1/sqrt(2L) the bare update needs the same shrink factor. Fixed-norm
            # updates are already normalized per logical block, which supersedes this scale.
            radius_scale = self._resolve_radius_scale(is_out_proj)
            if radius_scale != 1.0 and not self.normalize_update_to_weight_norm:
                update = update * radius_scale
        else:  # AdamW branch.
            beta2 = group["beta2"]
            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            bias_correction1 = 1.0 - (beta1 ** group["step"])

            if beta2 == 0:  # plain SGD with momentum (no exp_avg_sq).
                update = exp_avg / bias_correction1
            else:  # Adam.
                exp_avg_sq = state["exp_avg_sq"]
                bias_correction2 = 1.0 - (beta2 ** group["step"])
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
                update = exp_avg.div(bias_correction1) / denom

            if not _will_normalize:
                self._apply_weight_decay_inplace(p, group)

        # Apply update.
        p.add_(update, alpha=-group["lr"])

        # Post-step hypersphere normalization (matrix clipping).
        if _will_normalize:
            self._normalize(p, p, is_qkv=is_qkv, is_out_proj=is_out_proj,
                            is_embedding=is_embedding, is_router=is_router,
                            is_merged_offload_expert=is_merged_offload_expert)

    def _apply_weight_decay_inplace(self, p, group):
        weight_decay = group["weight_decay"]
        if weight_decay != 0:
            p.add_(p, alpha=-weight_decay * group["lr"])

    def _split_param_tensor(self, p, x, is_qkv: bool = False):
        """Return logical matrix parts and a merge function for fused projection weights."""
        if self.split_qkv and is_qkv:
            assert self.qkv_split_shapes is not None
            return (
                _split_qkv(x, self.qkv_split_shapes),
                lambda parts: _merge_qkv(parts, x.shape, self.qkv_split_shapes),
            )
        if self.split_qkv and self.is_kda_in_proj_fn(p):
            shapes = getattr(p, "kda_split_shapes", None)
            if shapes is None:
                raise ValueError("KDA in_proj is missing kda_split_shapes metadata")
            shapes = self._local_dim0_split_shapes(p, x, shapes, allow_groups=False)
            if sum(shapes) != x.size(0):
                raise ValueError(
                    f"KDA split shapes {shapes} do not match tensor shape {x.shape}"
                )
            return (
                list(torch.split(x, shapes, dim=0)),
                lambda parts: torch.cat(parts, dim=0),
            )
        glu_split_dim = getattr(p, "glu_split_dim", None)
        if self.split_fc1 and glu_split_dim is not None:
            return _split_glu_fc1(x, glu_split_dim)
        if self.split_qkv and self.is_qkv_down_proj_fn(p):
            assert self.qkv_down_proj_split_shapes is not None
            shapes = self._local_dim0_split_shapes(
                p, x, self.qkv_down_proj_split_shapes, allow_groups=False
            )
            return (
                list(torch.split(x, shapes, dim=0)),
                lambda parts: torch.cat(parts, dim=0),
            )
        if (self.split_qkv or self.split_mla_per_head) and self.is_kv_up_proj_fn(p):
            assert self.kv_up_proj_split_shapes is not None
            shapes = self._local_dim0_split_shapes(
                p, x, self.kv_up_proj_split_shapes, allow_groups=True
            )
            if self.split_mla_per_head:
                return (
                    _split_grouped_dim0_per_head(x, shapes),
                    lambda parts: _merge_grouped_dim0_per_head(parts, x.shape, shapes),
                )
            return (
                _split_grouped_dim0(x, shapes),
                lambda parts: _merge_grouped_dim0(parts, x.shape, shapes),
            )
        if self.split_mla_per_head and self.is_q_up_proj_fn(p):
            assert self.q_up_proj_head_dim is not None
            return (
                _split_heads_dim0(x, self.q_up_proj_head_dim),
                lambda parts: _merge_heads_dim0(parts, x.shape),
            )
        return None

    def _split_partition_dim(self, p, partition_dim):
        """Return the TP partition dimension that still applies after splitting."""
        if self.split_mla_per_head and (
            self.is_q_up_proj_fn(p) or self.is_kv_up_proj_fn(p)
        ):
            return None
        return partition_dim

    def _local_dim0_split_shapes(self, p, x, shapes, allow_groups: bool):
        shapes = tuple(shapes)
        total = sum(shapes)
        dim0 = x.size(0)
        if dim0 == total or (allow_groups and dim0 % total == 0):
            return shapes
        if _tp_partition_dim(p) != 0:
            return shapes

        tp_size = 1
        if self.pg_collection is not None:
            tp_group = (
                self.pg_collection.expt_tp
                if getattr(p, "expert_tp", False)
                else self.pg_collection.tp
            )
            tp_size = get_pg_size(tp_group)
        if tp_size == 1 and total % dim0 == 0:
            tp_size = total // dim0
        if tp_size <= 1:
            raise ValueError(
                f"Cannot infer local split shapes for dim0-sharded projection parameter with "
                f"tensor dim0 {dim0} and global split shapes {shapes}"
            )
        if any(shape % tp_size != 0 for shape in shapes):
            raise ValueError(
                f"Cannot split dim0-sharded projection parameter with global split shapes {shapes} "
                f"over TP size {tp_size}"
            )

        local_shapes = tuple(shape // tp_size for shape in shapes)
        local_total = sum(local_shapes)
        if dim0 != local_total and not (allow_groups and dim0 % local_total == 0):
            raise ValueError(
                f"Local split shapes {local_shapes} do not match tensor dim0 {dim0}"
            )
        return local_shapes

    def _orthogonalize_param(
        self,
        p,
        grad,
        is_qkv: bool = False,
        use_radius_scale: bool = False,
        is_merged_offload_expert: bool = False,
        is_router: bool = False,
    ):
        """Newton-Schulz orthogonalization, with optional QKV/MLA/expert splitting.

        ``use_radius_scale`` enables the radius-mode rescale (see _orthogonalize_tensor); it is
        per-block so each Q/K/V, MLA, or expert block gets its own factor from its own shape.
        ``is_router`` selects router_scale_mode over scale_mode (see _resolve_scale_mode).
        """
        if self.pg_collection is not None:
            tp_group = (self.pg_collection.expt_tp
                        if getattr(p, "expert_tp", False)
                        else self.pg_collection.tp)
        else:
            tp_group = None
        norm_partition_dim = _tp_partition_dim(p)
        partition_dim = None if self.tp_mode == "blockwise" else norm_partition_dim

        split = self._split_param_tensor(p, grad, is_qkv)
        if split is not None:
            parts, merge = split
            split_partition_dim = self._split_partition_dim(p, partition_dim)
            parts = [
                self._orthogonalize_tensor(
                    g,
                    tp_group,
                    split_partition_dim,
                    use_radius_scale,
                    is_router=is_router,
                )
                for g in parts
            ]
            if self.normalize_update_to_weight_norm:
                parts = self._normalize_muon_update_blocks(
                    p,
                    parts,
                    self._split_partition_dim(p, norm_partition_dim),
                )
            return merge(parts)

        if is_merged_offload_expert:
            experts = _split_experts(grad)
            for i, expert in enumerate(experts):
                experts[i] = self._orthogonalize_tensor(
                    expert,
                    tp_group,
                    partition_dim,
                    use_radius_scale,
                    is_router=is_router,
                )
            if self.normalize_update_to_weight_norm:
                experts = self._normalize_muon_update_blocks(
                    p, experts, norm_partition_dim
                )
            return _merge_experts(experts)


        update = self._orthogonalize_tensor(
            grad,
            tp_group,
            partition_dim,
            use_radius_scale,
            is_router=is_router,
        )
        if self.normalize_update_to_weight_norm:
            update = self._normalize_muon_update_blocks(
                p, [update], norm_partition_dim
            )[0]
        return update

    def _resolve_scale_mode(self, is_router: bool) -> str:
        """Muon scale-factor mode for this param. Routers use ``router_scale_mode`` (default
        "none" → scale factor 1.0); everything else uses ``scale_mode``. The router maps
        hidden -> num_experts, so a shape-derived scale (e.g. shape_up) tracks hidden and would
        modulate the router update with width even when the matrix LR is held fixed."""
        return self.router_scale_mode if is_router else self.scale_mode

    def _orthogonalize_tensor(self, grad, tp_group, partition_dim, use_radius_scale: bool = False, is_router: bool = False):
        assert grad.ndim == 2
        size = [grad.size(-2), grad.size(-1)]
        if partition_dim is not None:
            # Use the global matrix shape for Muon scaling.
            size[partition_dim] *= get_pg_size(tp_group)
        orth = newton_schulz_tp(
            grad,
            steps=self.num_ns_steps,
            coefficient_type=self.coefficient_type,
            tp_group=tp_group,
            partition_dim=partition_dim,
            tp_mode=("duplicated" if self.tp_mode == "blockwise" else self.tp_mode),
        )
        if self.normalize_update_to_weight_norm:
            # The subsequent measured-norm rescale removes every scalar factor, including
            # shape_up, radius scaling, and extra_scale_factor.
            return orth
        scale = self._orth_scale(size[0], size[1], use_radius_scale, is_router)
        return orth * scale * self.extra_scale_factor

    def _orth_scale(
        self, rows: int, cols: int, use_radius_scale: bool, is_router: bool = False
    ) -> float:
        """Muon update scale of a (rows, cols) matrix (without extra_scale_factor)."""
        if use_radius_scale and self.hypersphere_radius_mode == "fan_in":
            # fan_in pins ||update||_F to the sphere radius outright, so the scale-mode factor
            # drops out (it is exactly shape_up * _init_radius_scale, and scale_mode is asserted
            # to be shape_up in _validate_radius_mode).
            return self._fan_in_update_scale(rows, cols)
        scale = _get_muon_scale_factor(rows, cols, mode=self._resolve_scale_mode(is_router))
        if use_radius_scale:
            scale *= self._init_radius_scale(rows, cols)
        return scale

    def _resolve_mode(self, is_embedding: bool, is_router: bool = False):
        if is_router and self.hypersphere_router_mode is not None:
            mode = self.hypersphere_router_mode
        elif is_embedding and self.hypersphere_embedding_mode is not None:
            mode = self.hypersphere_embedding_mode
        else:
            mode = self.hypersphere_mode
        return None if mode == "none" else mode

    def _resolve_radius_scale(self, is_out_proj: bool) -> float:
        """Effective hypersphere radius scale for this param. Returns 1.0 unless
        --hypersphere-scale-out-proj-init is on AND the param is is_out_proj. When gains +
        preserve_init are both active the gain absorbs the init magnitude
        (_maybe_init_gain_state), so we keep bare scale=1 to avoid double-counting."""
        if not is_out_proj or self.out_proj_radius_scale == 1.0:
            return 1.0
        if (getattr(self, "hypersphere_gains_mode", None) is not None
                and self.hypersphere_preserve_init):
            return 1.0
        return self.out_proj_radius_scale

    def _validate_radius_mode(self):
        """Check the hypersphere_radius_mode preconditions. Called from __init__ once scale_mode
        and tp_mode are set."""
        if self.hypersphere_radius_mode == "shape_native":
            return
        if self.hypersphere_radius_mode == "init":
            assert self.hidden_size is not None and self.hidden_size > 0, (
                "hypersphere_radius_mode='init' requires hidden_size"
            )
            return
        if self.hypersphere_radius_mode != "fan_in":
            raise ValueError(
                f"Unknown hypersphere_radius_mode {self.hypersphere_radius_mode!r} (expected "
                "'shape_native', 'init' or 'fan_in')"
            )
        if self.normalize_update_to_weight_norm:
            # Measured block norms supersede the shape-derived Muon update scale.
            return
        # fan_in derives every radius from the block's own d_out/d_in, so both sides of the
        # constraint must see the same GLOBAL shape. blockwise scales the update from the LOCAL
        # shard shape while _normalize keeps projecting with global sizes, so the two disagree
        # (by sqrt(tp) in total update norm for an axis-1-sharded matrix).
        assert self.tp_mode != "blockwise", (
            "hypersphere_radius_mode='fan_in' is inconsistent under tp_mode='blockwise' (the "
            "update is scaled from local shard shapes while the weight is projected with global "
            "shapes); use tp_mode='duplicated' or 'distributed'."
        )
        # The update scale is derived assuming Newton-Schulz output scaled by shape_up (see
        # _fan_in_update_scale); any other scale mode would put ||U||_F off the sphere radius.
        assert self.scale_mode == "shape_up", (
            "hypersphere_radius_mode='fan_in' targets ||update||_F = sqrt(d_out), which only "
            f"agrees with scale_mode='shape_up'; got '{self.scale_mode}'."
        )
        # row gives unit rows and flat gives sqrt(d_out) outright, both landing ||W||_F on
        # sqrt(d_out) = the update norm. col/embed normalize COLUMNS, which cannot reach
        # sqrt(d_out) without a per-column radius of sqrt(d_out/d_in), so they would contradict
        # the update scale (_target_slice_radius implements that radius, but the combination is
        # rejected here rather than silently enabled).
        unsupported = {
            name: mode
            for name, mode in (
                ("hypersphere_mode", self.hypersphere_mode),
                ("hypersphere_embedding_mode", self.hypersphere_embedding_mode),
                ("hypersphere_router_mode", self.hypersphere_router_mode),
            )
            if mode not in (None, "none", "row", "flat")
        }
        assert not unsupported, (
            "hypersphere_radius_mode='fan_in' only supports the 'row' and 'flat' sphere modes; "
            f"got {unsupported}."
        )

    def _use_radius_scale(self, mode: Optional[str], is_router: bool) -> bool:
        """Whether this param's Muon update gets the radius-mode rescale.

        'init' only moves the flat-mode sphere, so only flat-mode params are rescaled. 'fan_in'
        moves the sphere for row mode too (its update factor is mode-independent — see
        _fan_in_update_scale), so every on-sphere param is rescaled, EXCEPT routers: they keep
        router_scale_mode (default "none" → 1.0), which already lands their update on the
        sqrt(num_experts) fan-in radius whenever num_experts <= hidden."""
        if self.hypersphere_radius_mode == "fan_in":
            return mode is not None and not is_router
        return mode == "flat"

    def _init_radius_scale(self, size_out: int, size_in: int) -> float:
        """Radius multiplier that moves the flat-mode sphere off the shape-native
        sqrt(max(d_out,d_in)). Sizes must be GLOBAL (TP-unsharded), matching the flat target /
        Muon scale. Applied identically to the projection target and the Muon update so the two
        stay consistent; the out_proj depth factor cancels in the ratio and composes
        multiplicatively.

        Under init_std = 1/sqrt(D) the init Frobenius norm is sqrt(d_out*d_in/D), so the
        multiplier is sqrt(min(d_out,d_in)/D):
            'shape_native' -> 1.0
            'init'         -> D = hidden_size. Keeps narrow matrices (MLA lora, MoE fc2, GQA K/V)
                              on their init sphere; a no-op when the smaller dim == hidden.
            'fan_in'       -> D = d_in, i.e. the flat radius becomes sqrt(d_out) for any shape.
                              Independent of hidden_size, so it stays correct for blocks that
                              touch the residual stream on neither axis (e.g. latent-MoE experts).
        """
        if self.hypersphere_radius_mode == "shape_native":
            return 1.0
        # hidden_size is guaranteed for 'init' by _validate_radius_mode.
        denom = size_in if self.hypersphere_radius_mode == "fan_in" else self.hidden_size
        return (min(size_out, size_in) / denom) ** 0.5

    def _fan_in_update_scale(self, size_out: int, size_in: int) -> float:
        """Muon update scale under radius_mode='fan_in'. Sizes must be GLOBAL (TP-unsharded).

        Newton-Schulz returns a ~semi-orthogonal matrix (unit singular values, so
        ||orth||_F = sqrt(min(d_out,d_in))), hence sqrt(max(d_out,d_in)/d_in) puts
        ||U||_F = sqrt(d_out) = the fan-in sphere radius, for flat and row alike:
            sqrt(min) * sqrt(max/d_in) = sqrt(min*max/d_in) = sqrt(d_out*d_in/d_in).
        Equal to shape_up * _init_radius_scale, so it REPLACES the scale-mode factor instead of
        composing with it (routers are excluded from the rescale altogether — see _param_step)."""
        return (max(size_out, size_in) / size_in) ** 0.5

    def _target_slice_radius(self, dim: Optional[int], size_out: int, size_in: int) -> float:
        """Target L2 radius of one slice after normalization over `dim` (None = Frobenius/flat,
        0 = col, 1 = row). Sizes must be GLOBAL (TP-unsharded). Excludes the out_proj depth
        factor, which multiplies on top (see _resolve_radius_scale).

        'shape_native'/'init' keep the historical radii: sqrt(max)*_init_radius_scale for flat,
        unit slices for row/col. Under 'fan_in' (init_std = 1/sqrt(d_in)) a slice of |S| entries
        has expected norm sqrt(|S|/d_in), giving flat -> sqrt(d_out), row -> 1 and
        col -> sqrt(d_out/d_in); all three put ||W||_F at sqrt(d_out). Only the flat and row cases
        are reachable today (_validate_radius_mode rejects col/embed under fan_in)."""
        if self.hypersphere_radius_mode == "fan_in":
            numel = size_out * size_in if dim is None else (size_out if dim == 0 else size_in)
            return (numel / size_in) ** 0.5
        if dim is None:
            return max(size_out, size_in) ** 0.5 * self._init_radius_scale(size_out, size_in)
        return 1.0

    def _global_squared_norm(
        self,
        tensor: torch.Tensor,
        p: torch.Tensor,
        partition_dim: Optional[int],
    ) -> torch.Tensor:
        """Compiled local norm plus a TP reduction when this logical block is sharded."""
        squared_norm = _local_squared_norm(tensor)
        if partition_dim in (0, 1) and self.pg_collection is not None:
            tp_group = (
                self.pg_collection.expt_tp
                if getattr(p, "expert_tp", False)
                else self.pg_collection.tp
            )
            if get_pg_size(tp_group) > 1:
                torch.distributed.all_reduce(squared_norm, group=tp_group)
        return squared_norm

    def _logical_blocks(
        self,
        p: torch.Tensor,
        tensor: torch.Tensor,
        is_qkv: bool,
        is_merged_offload_expert: bool,
    ) -> tuple[list[torch.Tensor], Optional[int]]:
        """Return logical matrix blocks and their TP partition dimension."""
        partition_dim = _tp_partition_dim(p)
        split = self._split_param_tensor(p, tensor, is_qkv)
        if split is not None:
            return split[0], self._split_partition_dim(p, partition_dim)
        if is_merged_offload_expert:
            return _split_experts(tensor), partition_dim
        return [tensor], partition_dim

    def _cache_fixed_weight_norms(
        self,
        p: torch.Tensor,
        is_qkv: bool,
        is_embedding: bool,
        is_router: bool,
        is_merged_offload_expert: bool,
    ) -> None:
        """Measure each logical ``||W||_F`` once, before the first MuonMD decay/update."""
        if p in self._fixed_weight_norms:
            return
        if self._resolve_mode(is_embedding, is_router) is None:
            raise ValueError(
                "--md-normalize-update-to-weight-norm requires an active hypersphere mode "
                "for every MuonMD-managed weight"
            )
        blocks, partition_dim = self._logical_blocks(
            p, p, is_qkv, is_merged_offload_expert
        )
        self._fixed_weight_norms[p] = tuple(
            torch.sqrt(self._global_squared_norm(block, p, partition_dim))
            for block in blocks
        )

    def _normalize_muon_update_blocks(
        self,
        p: torch.Tensor,
        blocks: list[torch.Tensor],
        partition_dim: Optional[int],
    ) -> list[torch.Tensor]:
        """Match logical update blocks to cached first-step weight norms before merging."""
        fixed_norms = self._fixed_weight_norms[p]
        if len(blocks) != len(fixed_norms):
            raise RuntimeError(
                f"MuonMD logical block count changed from {len(fixed_norms)} to {len(blocks)}"
            )
        return [
            _scale_update_to_fixed_norm(
                block,
                self._global_squared_norm(block, p, partition_dim),
                fixed_norm,
            )
            for block, fixed_norm in zip(blocks, fixed_norms)
        ]

    def _global_sizes(self, x, partition_dim: Optional[int], is_expert_tp: bool = False):
        """TP-unsharded [d_out, d_in] for the trailing two axes of `x`, for radius/scale math."""
        local_shape = getattr(x, "dim0_shard_local_shape", None)
        if local_shape is not None:
            sizes = [local_shape[-2], local_shape[-1]]
        else:
            sizes = [x.size(-2), x.size(-1)]
        if partition_dim in {0, 1} and self.pg_collection is not None:
            tp_group = self.pg_collection.expt_tp if is_expert_tp else self.pg_collection.tp
            sizes[partition_dim] *= get_pg_size(tp_group)
        return sizes

    def _reduce_groups(
        self,
        dim: Optional[int],
        partition_dim: Optional[int] = None,
        is_expert_tp: bool = False,
        dim0_shard_group=None,
    ) -> list:
        """Process groups over which a sum along ``dim`` (``None`` = all axes) must all-reduce.

        TP reduces when ``partition_dim`` matches the reduced axis (or any axis for ``dim=None``).
        Dim-0 sharding of a 2-D matrix splits dim 0 across ``dim0_shard_group``, so reductions
        over dim 0 or all axes also reduce over ``dim0_shard_group``.
        """
        groups = []
        if (
            self.pg_collection is not None
            and partition_dim in (0, 1)
            and (dim is None or partition_dim == dim)
        ):
            tp_group = self.pg_collection.expt_tp if is_expert_tp else self.pg_collection.tp
            if tp_group is not None and get_pg_size(tp_group) > 1:
                groups.append(tp_group)
        if dim0_shard_group is not None and dim in (None, 0) and get_pg_size(dim0_shard_group) > 1:
            groups.append(dim0_shard_group)
        return groups

    def _project_tangent_inplace(self, p, grad, is_qkv: bool = False, is_out_proj: bool = False,
                                  is_embedding: bool = False, is_router: bool = False,
                                  is_merged_offload_expert: bool = False):
        """In-place: remove the radial component of `grad` w.r.t. the hypersphere mode at `p`.
        Mirrors _normalize's QKV-split layout so the constraint matches the post-step projection."""
        mode = self._resolve_mode(is_embedding, is_router)
        if mode is None:
            return
        partition_dim = _tp_partition_dim(p)
        is_expert_tp = getattr(p, "expert_tp", False)
        dim0_shard_group = _split_matrix_dp_group(p)
        split_p = self._split_param_tensor(p, p, is_qkv)
        if split_p is not None:
            if dim0_shard_group is not None:
                raise ValueError("dim0-sharded 2-D parameters cannot be split across dim 0.")
            ps, _ = split_p
            gs, merge = self._split_param_tensor(p, grad, is_qkv)
            split_partition_dim = self._split_partition_dim(p, partition_dim)
            for pi, gi in zip(ps, gs):
                self._project_tangent_single_(
                    pi, gi, is_out_proj, mode, split_partition_dim, is_expert_tp
                )
            grad.copy_(merge(gs))
            return
        if is_merged_offload_expert:
            ps = _split_experts(p)
            gs = _split_experts(grad)
            for pi, gi in zip(ps, gs):
                self._project_tangent_single_(
                    pi, gi, is_out_proj, mode, partition_dim, is_expert_tp
                )
            grad.copy_(_merge_experts(gs))
            return
        self._project_tangent_single_(
            p, grad, is_out_proj, mode, partition_dim, is_expert_tp, dim0_shard_group
        )

    def _project_tangent_single_(
        self,
        p,
        grad,
        is_out_proj: bool,
        mode: str,
        partition_dim: Optional[int] = None,
        is_expert_tp: bool = False,
        dim0_shard_group=None,
    ):
        if mode == "col":
            dim = 0
        elif mode == "row":
            dim = 1
        elif mode == "embed":
            dim = 0 if is_out_proj else 1
        elif mode == "flat":
            dim = None
        else:
            return
        groups = self._reduce_groups(
            dim=dim,
            partition_dim=partition_dim,
            is_expert_tp=is_expert_tp,
            dim0_shard_group=dim0_shard_group,
        )
        if dim is None:
            p_norm_sq = (p * p).sum()
            dot = (p * grad).sum()
        else:
            p_norm_sq = (p * p).sum(dim=dim, keepdim=True)
            dot = (p * grad).sum(dim=dim, keepdim=True)
        if groups:
            packed = torch.stack((p_norm_sq, dot), dim=0)
            for group in groups:
                torch.distributed.all_reduce(packed, group=group)
            p_norm_sq, dot = packed.unbind(dim=0)
        radial = dot / p_norm_sq.clamp_min(self.hypersphere_eps)
        grad.sub_(p * radial)

    def _normalize(self, p, x, is_qkv: bool = False, is_out_proj: bool = False,
                   is_embedding: bool = False, is_router: bool = False,
                   is_merged_offload_expert: bool = False):
        """In-place L2-sphere projection of a 2D tensor `x` (sized like `p`).

        For QKV-merged weights, normalize each of Q/K/V separately. Modes:
            row    → unit-norm each output row     (dim=1)
            col    → unit-norm each input column   (dim=0)
            flat   → unit Frobenius then scale by sqrt(max(d_out, d_in))
            embed  → row for non-out_proj, col for out_proj
        Each slice is then placed on its target radius (see _target_slice_radius), which is where
        --hypersphere-radius-mode moves the sphere.
        """
        mode = self._resolve_mode(is_embedding, is_router)
        if mode is None:
            return

        partition_dim = _tp_partition_dim(p)
        radius_scale = self._resolve_radius_scale(is_out_proj)

        is_expert_tp = getattr(p, "expert_tp", False)
        dim0_shard_group = _split_matrix_dp_group(p)
        split = self._split_param_tensor(p, x, is_qkv)
        if split is not None:
            if dim0_shard_group is not None:
                raise ValueError("dim0-sharded 2-D parameters cannot be split across dim 0.")
            parts, merge = split
            split_partition_dim = self._split_partition_dim(p, partition_dim)
            for part in parts:
                self._normalize_single(
                    part, is_out_proj, mode, radius_scale, split_partition_dim, is_expert_tp
                )
            x.copy_(merge(parts))
            return

        # TODO(fuguan): for now merged experts follow the same pipeline of normalization
        # as qkv. But it might introduce high memory cost.
        if is_merged_offload_expert:
            experts = _split_experts(x)
            for expert in experts:
                self._normalize_single(expert, is_out_proj, mode, radius_scale, partition_dim, is_expert_tp)
            x.copy_(_merge_experts(experts))
            return

        self._normalize_single(
            x, is_out_proj, mode, radius_scale, partition_dim, is_expert_tp, dim0_shard_group
        )

    def _normalize_single(
        self,
        x,
        is_out_proj: bool,
        mode: str,
        radius_scale: float = 1.0,
        partition_dim: Optional[int] = None,
        is_expert_tp: bool = False,
        dim0_shard_group=None,
    ):
        if mode == "col":
            dim = 0
        elif mode == "row":
            dim = 1
        elif mode == "flat":
            dim = None
        elif mode == "embed":
            dim = 0 if is_out_proj else 1
        else:
            raise ValueError(f"Unsupported hypersphere mode: {mode}")

        # Find norm of x, reducing over TP and/or dim0-shard DP groups when needed.
        groups = self._reduce_groups(
            dim=dim,
            partition_dim=partition_dim,
            is_expert_tp=is_expert_tp,
            dim0_shard_group=dim0_shard_group,
        )
        if groups:
            norm = torch.norm(x, dim=dim, keepdim=True)
            norm_squared = norm**2
            for group in groups:
                torch.distributed.all_reduce(norm_squared, group=group)
            norm = torch.sqrt(norm_squared).clamp_min(self.hypersphere_eps)
        else:
            norm = torch.norm(x, dim=dim, keepdim=True).clamp_min(self.hypersphere_eps)

        # Normalize x, then place each slice on its target radius. The radius is derived from
        # GLOBAL (TP-unsharded) sizes so a matrix lands on the same sphere at any TP degree, and
        # so it matches the globally-scaled Muon update.
        x.div_(norm)
        radius = self._target_slice_radius(
            dim, *self._global_sizes(x, partition_dim, is_expert_tp)
        )
        if radius != 1.0:
            x.mul_(radius)
        if radius_scale != 1.0:
            x.mul_(radius_scale)


class MDDecoupling(_MDDecouplingBase):
    """MDDecoupling with learnable per-axis gains as a fused reparameterization
    (p = normalized_w * phi(gains)).

    Setting `hypersphere_gains_mode=None` makes this class behave identically to plain
    `_MDDecouplingBase` — no gain tensors are created and the gain hooks in step() are no-ops.
    This lets a single class cover both cases.

    Gain optimizer state (1st/2nd moments) is tracked manually as plain tensors in
    `self.state[p]`. This avoids registering gain `nn.Parameter`s in an inner `AdamW` that lives
    outside `self.param_groups` — torch.optim's state_dict id-mapping doesn't survive that. Gain
    tensors have a different shape than `p`; torch_dist projects the model parameter's sharding
    metadata onto the row, column, flat, and expert axes represented by each gain.
    """

    extra_state_keys = frozenset(_MD_GAIN_STATE_KINDS)

    def __init__(
        self,
        params,
        hypersphere_gains_mode: Optional[Literal["row", "col", "rowcol", "flat", "embed", "none"]] = None,
        hypersphere_gains_mode_output: Optional[Literal["row", "col", "rowcol", "flat", "inherit", "none"]] = None,
        hypersphere_gains_mode_embedding: Optional[Literal["row", "col", "rowcol", "flat", "inherit", "none"]] = None,
        hypersphere_gains_mode_router: Optional[Literal["row", "col", "rowcol", "flat", "inherit", "none"]] = None,
        gains_lr: Optional[float] = None,
        gains_min_lr: Optional[float] = None,
        gains_betas: tuple[float, float] = (0.9, 0.999),
        gains_eps: float = 1e-8,
        gains_weight_decay: float = 0.0,
        # Reparametrize the per-axis gain: the stored state tensor is `g`, the effective
        # multiplier applied to `p` is `phi(g)`. "direct" is the identity (phi(g)=g);
        # "softplus" uses phi(g)=softplus(g). Applied uniformly to row/col/flat.
        gain_parametrization: Literal["direct", "softplus"] = "direct",
        gains_no_clamp_min: bool = False,
        # Threshold / mean of the one-shot load-time revive (see revive_collapsed_col_gains);
        # the iteration is only read by training.py.
        attention_in_gain_revive_threshold: Optional[float] = None,
        attention_in_gain_revive_mean: Literal["all", "live"] = "all",
        attention_in_gain_revive_iteration: Optional[int] = None,
        # Which attention-in projections the revive / pull touch: "softmax" = linear_qkv of the global
        # softmax layers only (default); "all" adds the KDA/GDN in_proj (see _is_revived_matrix).
        attention_in_gain_scope: Literal["softmax", "all"] = "softmax",
        # Also revive the column gain of the dense MLP linear_fc1, and pull it with
        # attention_in_gain_pull_col_gain (see _is_revived_matrix).
        dense_mlp_in_gain: bool = False,
        # Decoupled pull of the revived matrices' column gains toward a target, folded into the
        # gains weight decay (see _gains_step); only with attention_in_gain_pull_col_gain.
        attention_in_gain_pull_coeff: float = 0.0,
        attention_in_gain_pull_target: float = 1.0,
        # Off by default: the pull acts only on the pre-norm gammas (optimizer.py) and the column
        # gains keep the plain decay. True also pulls the revived matrices' column gains.
        attention_in_gain_pull_col_gain: bool = False,
        **kwargs,
    ):
        self.attention_in_gain_revive_threshold = attention_in_gain_revive_threshold
        self.attention_in_gain_revive_mean = attention_in_gain_revive_mean
        self.attention_in_gain_revive_iteration = attention_in_gain_revive_iteration
        self.attention_in_gain_scope = attention_in_gain_scope
        self.dense_mlp_in_gain = dense_mlp_in_gain
        self.attention_in_gain_pull_coeff = attention_in_gain_pull_coeff
        self.attention_in_gain_pull_target = attention_in_gain_pull_target
        self.attention_in_gain_pull_col_gain = attention_in_gain_pull_col_gain
        self.hypersphere_gains_mode = None if hypersphere_gains_mode == "none" else hypersphere_gains_mode
        self.hypersphere_gains_mode_output = (
            None if hypersphere_gains_mode_output == "inherit" else hypersphere_gains_mode_output
        )
        self.hypersphere_gains_mode_embedding = (
            None if hypersphere_gains_mode_embedding == "inherit" else hypersphere_gains_mode_embedding
        )
        self.hypersphere_gains_mode_router = (
            None if hypersphere_gains_mode_router == "inherit" else hypersphere_gains_mode_router
        )
        self.gains_no_clamp_min = gains_no_clamp_min
        self.gains_lr = gains_lr  # None → follow group["lr"] verbatim
        self.gains_min_lr = gains_min_lr  # gains LR floor (matches the group's min_lr policy)
        self.gains_betas = gains_betas
        self.gains_eps = gains_eps
        self.gains_weight_decay = gains_weight_decay
        self.gain_parametrization = gain_parametrization
        super().__init__(params, **kwargs)
        # Gain state is initialized lazily at first step (see step() → _maybe_init_gain_state).
        # Eager init here would write entries into self.state keyed by the bf16 model param, but
        # the Float16 wrapper later clones bf16 → fp32 main_params and migrates self.state only
        # for params still in param_groups on this rank. Deferring to step() keeps the keys
        # consistent with the post-wrap main_params.

    def build_sharded_optimizer_state(
        self,
        model_param: ShardedTensor | ShardedTensorFactory,
        optim_param: torch.Tensor,
        state_key: str,
        prefix: str,
        dim0_shard_offset: Optional[int] = None,
        distributed_optimizer_instance_id: int = 0,
    ) -> ShardedTensor | ShardedTensorFactory | None:
        """Build reshardable torch_dist metadata for MD gain optimizer state."""
        gain_kind = _MD_GAIN_STATE_KINDS.get(state_key)
        if gain_kind is None:
            return None

        key = f'{prefix}.{model_param.key}'
        if isinstance(model_param, ShardedTensorFactory):
            if dim0_shard_offset is not None and model_param.data.ndim != 3 and gain_kind == "row":
                raise ValueError(
                    f'dim0-sharded factory-backed MD row gain is not supported for {key}'
                )
            return _build_md_gain_factory(
                model_param,
                optim_param,
                gain_kind,
                key,
                dim0_shard_offset=dim0_shard_offset,
                distributed_optimizer_instance_id=distributed_optimizer_instance_id,
            )

        if model_param.data is None:
            raise ValueError(
                f'Model shard {model_param.key} has no local data for MD gain projection'
            )
        if dim0_shard_offset is not None and (model_param.data.ndim == 3 or gain_kind == "row"):
            retained_axes = _md_gain_retained_axes(gain_kind, model_param.data.ndim)
            if optim_param.ndim != len(retained_axes):
                raise ValueError(
                    f'Expected {len(retained_axes)}D {gain_kind} gain for {model_param.data.ndim}D '
                    f'dim0-sharded {key}, got {tuple(optim_param.shape)}'
                )
            prepend = model_param.prepend_axis_num
            global_axes = (*range(prepend), *(prepend + axis for axis in retained_axes))
            global_shape = tuple(model_param.global_shape[axis] for axis in global_axes)
            global_offset = tuple(
                model_param.global_offset[axis] + (dim0_shard_offset if axis == prepend else 0)
                for axis in global_axes
            )
            replica_id = _project_replica_id(model_param, retained_axes)
            if isinstance(replica_id, tuple) and len(replica_id) == 3:
                replica_id = (*replica_id[:2], distributed_optimizer_instance_id)
            else:
                replica_id = distributed_optimizer_instance_id
            return ShardedTensor(
                key=key,
                data=optim_param,
                dtype=optim_param.dtype,
                local_shape=tuple(optim_param.shape),
                global_shape=global_shape,
                global_offset=global_offset,
                axis_fragmentations=None,
                replica_id=replica_id,
                prepend_axis_num=prepend,
                allow_shape_mismatch=(model_param.allow_shape_mismatch and gain_kind == "row"),
                flattened_range=None,
            )

        retained_axes = _md_gain_retained_axes(gain_kind, model_param.data.ndim)
        return make_sharded_optimizer_tensor_for_axes(
            model_param,
            optim_param,
            key,
            retained_axes,
            allow_shape_mismatch=(model_param.allow_shape_mismatch and gain_kind == "row"),
        )

    def _phi(self, g: torch.Tensor) -> torch.Tensor:
        """Forward map from raw gain g to effective multiplier phi(g)."""
        mode = self.gain_parametrization
        if mode == "direct":
            return g
        if mode == "softplus":
            return torch.nn.functional.softplus(g)
        raise ValueError(f"Unknown gain_parametrization {mode}")

    def _phi_prime(self, g: torch.Tensor):
        """Derivative phi'(g). Returns scalar 1.0 for the linear mode so the caller can skip
        a multiply."""
        mode = self.gain_parametrization
        if mode == "direct":
            return 1.0
        if mode == "softplus":
            return torch.sigmoid(g)
        raise ValueError(f"Unknown gain_parametrization {mode}")

    def _phi_inv(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse map: given a target effective multiplier x>0, return g s.t. phi(g) = x. Used
        at init to seed the raw gain so the first step's effective multiplier matches the desired
        target (1.0 in the identity case, ||p[i]|| / cur_frob in the preserve_init absorb case)."""
        mode = self.gain_parametrization
        if mode == "direct":
            return x
        if mode == "softplus":
            # Stable softplus_inv for x > 0: g = x + log1p(-exp(-x)).
            # As x → ∞, g → x. As x → 0+, g → −∞.
            return x + torch.log1p(-torch.exp(-x))
        raise ValueError(f"Unknown gain_parametrization {mode}")

    @torch.no_grad()
    def _tp_reduced_norm(
        self, x, dim, partition_dim=None, is_expert_tp=False, dim0_shard_group=None
    ):
        """L2 norm of `x` over `dim` (full Frobenius if dim is None), all-reduced across the TP
        and/or dim0-shard DP groups when the reduced axis is sharded — so preserve_init gains
        absorb the SAME global magnitude across TP and DP dim-0 sharding.
        """
        norm = torch.norm(x) if dim is None else torch.norm(x, dim=dim)
        groups = self._reduce_groups(
            dim=dim,
            partition_dim=partition_dim,
            is_expert_tp=is_expert_tp,
            dim0_shard_group=dim0_shard_group,
        )
        if groups:
            norm_squared = norm**2
            for group in groups:
                torch.distributed.all_reduce(norm_squared, group=group)
            norm = torch.sqrt(norm_squared)
        return norm.to(torch.float32).clamp_min(self.hypersphere_eps)

    def _gain_layout(self, p):
        """Broadcast/sum/norm-axis layout for the per-axis gains of parameter p.

        A 2D weight (out, in) carries row_gain (out,), col_gain (in,) and a scalar
        flat_gain. Row reductions run over the in-axis (dim 1), col reductions over the out-axis (dim 0).

        A 3D merged offload-expert weight (num_local_experts, out, in) is a stack of
        independent (out, in) expert weights: row_gain (E, out), col_gain (E, in),
        flat_gain (E,). The reduced axes shift up by one (in-axis -> dim 2, out-axis -> dim 1)
        and the per-expert flat norm reduces over (1, 2) instead of the whole tensor.
        The *_bk entries are the slice tuples used to broadcast the effective gains back onto p:
        2D uses [:, None] / [None, :]; 3D adds a leading expert axis.
        """
        if getattr(p, "merged_offload_expert", False):
            E = p.size(0)
            return dict(
                row_shape=(E, p.size(-2)), col_shape=(E, p.size(-1)), flat_shape=(E,),
                row_norm=2, col_norm=1, row_sum=2, col_sum=1, spatial_dims=(1, 2),
                row_bk=(slice(None), slice(None), None),
                col_bk=(slice(None), None, slice(None)),
                flat_bk=(slice(None), None, None),
            )
        return dict(
            row_shape=(p.size(0),), col_shape=(p.size(1),), flat_shape=(),
            row_norm=1, col_norm=0, row_sum=1, col_sum=0, spatial_dims=None,
            row_bk=(slice(None), None), col_bk=(None, slice(None)), flat_bk=(),
        )

    def _maybe_init_gain_state(self, p):
        if self.hypersphere_gains_mode is None or p.ndim < 2:
            return
        mode = self._resolve_gains_mode(p)
        if mode is None or mode == "none":
            return
        state = self.state[p]
        if any(k in state for k in ("row_gain", "col_gain", "flat_gain")):
            return
        is_out_proj = getattr(p, "is_out_proj", False)
        preserve = self.hypersphere_preserve_init
        # TP and dim0-sharding info: the absorbed norm must be reduced across TP and/or
        # dim0_shard_group when it reduces over a sharded dimension, else TP=1/TP>1 or
        # dim0-sharded DP absorb different magnitudes.
        partition_dim = _tp_partition_dim(p)
        is_expert_tp = getattr(p, "expert_tp", False)
        dim0_shard_group = _split_matrix_dp_group(p)
        layout = self._gain_layout(p)

        wants_row = ("row" in mode) or (mode == "embed" and not is_out_proj)
        wants_col = ("col" in mode) or (mode == "embed" and is_out_proj)
        wants_flat = mode == "flat"

        # For preserve_init, absorb the original magnitude into exactly one axis (row wins when
        # both are configured — the rowcol canonical decomposition leaves col_gain at 1). Other
        # gain axes start at 1. We do NOT touch p.data: the decomposition is implicit at init — p
        # still holds the original weight, and the next step's _preprocess_gains will divide by
        # gain_init to recover bare_p before updating.
        absorb_axis = None
        if preserve:
            if wants_row:
                absorb_axis = "row"
            elif wants_col:
                absorb_axis = "col"
            elif wants_flat:
                absorb_axis = "flat"

        # The stored tensor is the raw gain `g`; the effective multiplier is phi(g). For the
        # identity branch we want phi(g)=1 → seed phi_inv(1). For the preserve_init absorb branch
        # we want phi(g)=||p[i]|| (or cur_frob/target_frob) → seed phi_inv of that.
        # For merged experts the leading axis makes each of these per-expert (shape (E, ...)).
        if wants_row:
            if absorb_axis == "row":
                # norm over the in-axis (dim 1 for 2D, dim 2 for 3D experts) → reduced iff
                # row-parallel (partition_dim == 1); per-expert → (E, out) for 3D.
                target = self._tp_reduced_norm(
                    p.detach(),
                    dim=layout["row_norm"],
                    partition_dim=partition_dim,
                    is_expert_tp=is_expert_tp,
                    dim0_shard_group=dim0_shard_group,
                )
            else:
                target = torch.ones(layout["row_shape"], dtype=torch.float32, device=p.device)
            state["row_gain"] = self._phi_inv(target)
            state["row_gain_m"] = torch.zeros_like(state["row_gain"])
            state["row_gain_v"] = torch.zeros_like(state["row_gain"])

        if wants_col:
            if absorb_axis == "col":
                # norm over the out-axis (dim 0 for 2D, dim 1 for 3D experts) → reduced iff
                # col-parallel (partition_dim == 0) or dim0-sharded; per-expert → (E, in) for 3D.
                target = self._tp_reduced_norm(
                    p.detach(),
                    dim=layout["col_norm"],
                    partition_dim=partition_dim,
                    is_expert_tp=is_expert_tp,
                    dim0_shard_group=dim0_shard_group,
                )
            else:
                target = torch.ones(layout["col_shape"], dtype=torch.float32, device=p.device)
            state["col_gain"] = self._phi_inv(target)
            state["col_gain_m"] = torch.zeros_like(state["col_gain"])
            state["col_gain_v"] = torch.zeros_like(state["col_gain"])

        if wants_flat:
            if absorb_axis == "flat":
                # full Frobenius norm → reduced iff the param is sharded at all. target_frob uses
                # GLOBAL sizes so TP=1 and TP>1 match, and it must be the SAME radius
                # _normalize_single projects onto (radius mode included) — otherwise bare_p starts
                # off-sphere and the post-step projection undoes the preserved init magnitude.
                # For 3D experts this is per-expert: norm over the spatial axes (1, 2) → (E,), target_frob is a shared scalar.
                gsizes = self._global_sizes(p, partition_dim, is_expert_tp)
                target_frob = self._target_slice_radius(None, *gsizes)
                cur_frob = self._tp_reduced_norm(
                    p.detach(),
                    dim=layout["spatial_dims"],
                    partition_dim=partition_dim,
                    is_expert_tp=is_expert_tp,
                    dim0_shard_group=dim0_shard_group,
                )
                target = cur_frob / target_frob
                if layout["spatial_dims"] is None:
                    target = target.reshape(())
            else:
                target = torch.ones(layout["flat_shape"], dtype=torch.float32, device=p.device)
            state["flat_gain"] = self._phi_inv(target)
            state["flat_gain_m"] = torch.zeros_like(state["flat_gain"])
            state["flat_gain_v"] = torch.zeros_like(state["flat_gain"])

    @torch.no_grad()
    def step(self, closure=None):
        if self.hypersphere_gains_mode is None:
            return super().step(closure)

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            group["step"] += 1
            if "momentum_beta" not in group:
                group["momentum_beta"] = group["beta1"]
            done = self._batched_steps(group) if self.batched_step_size > 1 else ()
            for p in group["params"]:
                if p.grad is not None and id(p) not in done:
                    self._maybe_init_gain_state(p)
                    gain_grads = self._preprocess_gains(p)
                    self._param_step(p, group)
                    self._gains_step(p, group, gain_grads)
                    self._apply_gains(p)

        return loss

    # Batched step (--muon-ns-batch-size > 1): same-shaped matrices with the same treatment (above
    # all the routed experts) are stacked, and each operation of the per-matrix step runs once per
    # stack. Same arithmetic as the per-matrix step up to GEMM rounding (batched Newton-Schulz);
    # matrices that _batch_key does not cover keep the per-matrix path.

    def _batched_steps(self, group: Dict[str, Any]) -> set:
        """Steps the batchable matrices of the group in stacks; returns their ids."""
        params = [p for p in group["params"] if p.grad is not None]
        for p in params:
            self._maybe_init_gain_state(p)
        batches = self._batch_plan(group, params)
        for ps in batches:
            self._batched_step(ps, group)
        return {id(p) for ps in batches for p in ps}

    def _batch_key(self, p: torch.Tensor, group: Dict[str, Any]) -> Optional[tuple]:
        """Signature under which p can share a batched step, or None (per-matrix path)."""
        if p.ndim != 2 or getattr(p, "merged_offload_expert", False):
            return None
        if (not group["use_orthogonal_updates"] or self.normalize_update_to_weight_norm
                or self.hypersphere_tangential_grad):
            return None
        if getattr(p, "is_embedding_or_output_parameter", False) or getattr(p, "is_router", False):
            return None
        if self._resolve_mode(False, False) != "row" or self._resolve_gains_mode(p) != "rowcol":
            return None
        if (self.is_qkv_fn(p) or self.is_kda_in_proj_fn(p) or self.is_qkv_down_proj_fn(p)
                or self.is_kv_up_proj_fn(p) or self.is_q_up_proj_fn(p)):
            return None
        glu = getattr(p, "glu_split_dim", None) if self.split_fc1 else None
        if glu not in (None, 0):
            return None
        if self._is_revived_matrix(p) or getattr(p, "md_rowcol_gain_pull_coeff", 0.0):
            return None
        is_expert_tp = getattr(p, "expert_tp", False)
        pdim = _tp_partition_dim(p)
        if pdim in (0, 1) and self.pg_collection is not None:
            tp_group = self.pg_collection.expt_tp if is_expert_tp else self.pg_collection.tp
            if get_pg_size(tp_group) != 1:
                return None
        state = self.state[p]
        if "flat_gain" in state or "row_gain" not in state or "col_gain" not in state:
            return None
        return (tuple(p.shape), p.dtype, p.grad.dtype, glu, pdim, is_expert_tp,
                bool(getattr(p, "is_out_proj", False)))

    def _batch_plan(
        self, group: Dict[str, Any], params: List[torch.Tensor]
    ) -> List[List[torch.Tensor]]:
        """Stacks of at least 2 and at most batched_step_size params with the same _batch_key."""
        buckets = {}
        for p in params:
            key = self._batch_key(p, group)
            if key is not None:
                buckets.setdefault(key, []).append(p)
        n = self.batched_step_size
        return [ps[i:i + n] for ps in buckets.values() if len(ps) > 1
                for i in range(0, len(ps), n)]

    def _gain_scalar_bufs(self, group: Dict[str, Any], dev: torch.device) -> tuple:
        """lr and bias corrections of the gain Adam in persistent 0-dim fp32 tensors (gain state is
        fp32), updated in place each step. Reusing the same tensors keeps the compiled kernel's
        guards stable across steps; fill_ avoids per-step H2D copies."""
        beta1, beta2 = self.gains_betas
        step = group["step"]
        if getattr(self, "_gain_lr_buf", None) is None or self._gain_lr_buf.device != dev:
            self._gain_lr_buf = torch.zeros((), dtype=torch.float32, device=dev)
            self._gain_bc1_buf = torch.zeros((), dtype=torch.float32, device=dev)
            self._gain_bc2_buf = torch.zeros((), dtype=torch.float32, device=dev)
        self._gain_lr_buf.fill_(self._gains_lr(group))
        self._gain_bc1_buf.fill_(1.0 - beta1 ** step)
        self._gain_bc2_buf.fill_(1.0 - beta2 ** step)
        return self._gain_lr_buf, self._gain_bc1_buf, self._gain_bc2_buf

    @torch.no_grad()
    def _batched_step(self, ps: List[torch.Tensor], group: Dict[str, Any]) -> None:
        p0 = ps[0]
        eps = 1e-8
        clamp = not self.gains_no_clamp_min
        is_out_proj = bool(getattr(p0, "is_out_proj", False))
        glu = getattr(p0, "glu_split_dim", None) if self.split_fc1 else None
        states = [self.state[p] for p in ps]
        for p, st in zip(ps, states):
            if "exp_avg" not in st:
                st["exp_avg"] = torch.zeros_like(p.grad)
        names = ("row_gain", "row_gain_m", "row_gain_v", "col_gain", "col_gain_m", "col_gain_v")
        P = torch.stack(ps)                                            # [B, out, in]
        G = torch.stack([p.grad for p in ps])
        M = torch.stack([st["exp_avg"] for st in states])
        S = {n: torch.stack([st[n] for st in states]) for n in names}  # [B, out] / [B, in]

        # _preprocess_gains: undo the gains, gain gradients, rescale the gradient.
        row_eff = self._phi(S["row_gain"])[:, :, None]
        col_eff = self._phi(S["col_gain"])[:, None, :]
        P.div_(row_eff.clamp_min(eps) if clamp else row_eff)
        P.div_(col_eff.clamp_min(eps) if clamp else col_eff)
        ppg = P * G
        gain_grads = {"row_gain": torch.sum(ppg * col_eff, dim=2),
                      "col_gain": torch.sum(ppg * row_eff, dim=1)}
        del ppg
        if self.gain_parametrization != "direct":
            for n in gain_grads:
                gain_grads[n] = gain_grads[n] * self._phi_prime(S[n])
        G.mul_(row_eff)
        G.mul_(col_eff)

        # _param_step, Muon branch (normalized matrices: no weight decay).
        mb = group["momentum_beta"]
        M.lerp_(G, 1 - mb)
        U = G.lerp(M, mb) if self.use_nesterov else M
        B = U.size(0)
        blocks = torch.cat(U.chunk(2, dim=1), dim=0) if glu is not None else U
        with emerging_optimizers.utils.fp32_matmul_precision(self.fp32_matmul_prec):
            orth = newton_schulz(blocks, self.num_ns_steps, self.coefficient_type)
        scale = self._orth_scale(*blocks.shape[-2:], self._use_radius_scale("row", False))
        orth.mul_(scale).mul_(self.extra_scale_factor)
        if glu is not None:
            orth = torch.cat(orth.split(B, dim=0), dim=1)
        radius_scale = self._resolve_radius_scale(is_out_proj)
        if radius_scale != 1.0:
            orth.mul_(radius_scale)
        P.add_(orth, alpha=-group["lr"])
        del orth, blocks, U

        # Post-step row normalization (_normalize_single, mode row; the GLU halves split rows only).
        norm = torch.norm(P, dim=2, keepdim=True)
        if _tp_partition_dim(p0) == 1:          # the all-reduced path (TP size 1): sqrt(norm ** 2)
            norm = torch.sqrt(norm ** 2)
        P.div_(norm.clamp_min(self.hypersphere_eps))
        rows = P.size(1) // 2 if glu is not None else P.size(1)
        radius = self._target_slice_radius(1, rows, P.size(2))
        if radius != 1.0:
            P.mul_(radius)
        if radius_scale != 1.0:
            P.mul_(radius_scale)

        # _gains_step (no pull: excluded in _batch_key) and _apply_gains.
        lr_buf, bc1_buf, bc2_buf = self._gain_scalar_bufs(group, p0.device)
        beta1, beta2 = self.gains_betas
        for n in ("row_gain", "col_gain"):
            _fused_gain_adam(S[n], S[n + "_m"], S[n + "_v"], gain_grads[n], lr_buf, bc1_buf,
                             bc2_buf, beta1, beta2, self.gains_eps, self.gains_weight_decay, 0.0,
                             False)
        P.mul_(self._phi(S["row_gain"])[:, :, None])
        P.mul_(self._phi(S["col_gain"])[:, None, :])

        # Write back.
        torch._foreach_copy_(ps, list(P.unbind(0)))
        torch._foreach_copy_([p.grad for p in ps], list(G.unbind(0)))
        torch._foreach_copy_([st["exp_avg"] for st in states], list(M.unbind(0)))
        for n in names:
            torch._foreach_copy_([st[n] for st in states], list(S[n].unbind(0)))

    @torch.no_grad()
    def revive_collapsed_col_gains(self, threshold: float, mean_mode: str = "all") -> Optional[torch.Tensor]:
        """Load-time half of :func:`revive_collapsed_gains` for the MDDecoupling column gains.

        For every matrix in :meth:`_is_revived_matrix` with a column gain, entries with
        phi(c) < threshold are set to phi_inv(mean phi(c)) and their gain Adam moments are zeroed.
        The stored param is the effective weight bare * phi(r) * phi(c), so the revived columns are
        rescaled by phi(c_new) / phi(c_old) (with _preprocess_gains' clamp on the divisor) to keep
        the bare weight unchanged; live columns are multiplied by exactly 1. With a dead pre-norm
        gamma AND a dead column gain the bare column receives no gradient and the row-sphere
        projection shrinks it every step, so the pair is an absorbing state; reviving the gain
        restores the gradient into that bare column. Returns the number of entries reset (a GPU
        scalar) or None when this optimizer holds no such matrix.
        """
        total = None
        for group in self.param_groups:
            for p in group["params"]:
                if not self._is_revived_matrix(p):
                    continue
                state = self.state.get(p)
                col = state.get("col_gain") if state else None
                if col is None:
                    continue
                old_eff = self._phi(col)
                dead = old_eff.abs() < threshold
                weight = torch.ones_like(old_eff) if mean_mode == "all" else (~dead).to(old_eff.dtype)
                sums = torch.stack([(old_eff * weight).sum(), weight.sum()])
                # The column gain is sharded only when the matrix is row-parallel (partition_dim
                # == 1); reduce so every TP rank revives to the same global mean.
                if self.pg_collection is not None and _tp_partition_dim(p) == 1:
                    tp_group = self.pg_collection.expt_tp if getattr(p, "expert_tp", False) else self.pg_collection.tp
                    torch.distributed.all_reduce(sums, group=tp_group)
                mean_eff = sums[0] / sums[1].clamp_min(1.0)
                col.copy_(torch.where(dead, self._phi_inv(mean_eff).to(col.dtype), col))
                divisor = old_eff if self.gains_no_clamp_min else old_eff.clamp_min(1e-8)
                scale = torch.where(dead, self._phi(col) / divisor, torch.ones_like(old_eff))
                p.mul_(scale[self._gain_layout(p)["col_bk"]].to(p.dtype))
                keep = (~dead).to(col.dtype)
                state["col_gain_m"].mul_(keep)
                state["col_gain_v"].mul_(keep)
                n = dead.sum()
                total = n if total is None else total + n
        return total

    def _is_revived_matrix(self, p) -> bool:
        """Matrices whose column gain the revive touches (and the pull, with
        attention_in_gain_pull_col_gain): the fused attention input projection
        in the configured scope (softmax linear_qkv always, KDA/GDN in_proj only under
        attention_in_gain_scope == "all") and, with dense_mlp_in_gain, the dense MLP linear_fc1.
        Its column gain is over the input channels like linear_qkv's and sits behind the same kind
        of fused pre-norm gamma, so the dead-gamma / dead-column absorbing state is the same."""
        return bool(
            self.is_qkv_fn(p)
            or (self.attention_in_gain_scope == "all" and self.is_kda_in_proj_fn(p))
            or (self.dense_mlp_in_gain and self.is_dense_fc1_fn(p))
        )

    @torch.no_grad()
    def _preprocess_gains(self, p):
        state = self.state[p]
        eps = 1e-8
        flat = state.get("flat_gain")
        row = state.get("row_gain")
        col = state.get("col_gain")
        if flat is None and row is None and col is None:
            return None

        layout = self._gain_layout(p)

        # Effective per-axis multipliers phi(g). For "direct" these are identical to the stored
        # raw gains (no-op overhead).
        flat_eff = self._phi(flat) if flat is not None else None
        row_eff = self._phi(row) if row is not None else None
        col_eff = self._phi(col) if col is not None else None

        # Undo gains to recover bare normalized weight. The clamp_min floors the divisor; under
        # --gains-no-clamp-min we skip it so the divide is the exact inverse of _apply_gains'
        # multiply for any nonzero gain (letting direct gains shrink through eps or flip sign).
        clamp = not self.gains_no_clamp_min
        if flat_eff is not None:
            p.div_(flat_eff[layout["flat_bk"]].clamp_min(eps) if clamp else flat_eff[layout["flat_bk"]])
        if row_eff is not None:
            p.div_(row_eff[layout["row_bk"]].clamp_min(eps) if clamp else row_eff[layout["row_bk"]])
        if col_eff is not None:
            p.div_(col_eff[layout["col_bk"]].clamp_min(eps) if clamp else col_eff[layout["col_bk"]])

        # Compute ∂L/∂phi(g) from bare p and the gain-baked grad still on p.grad.
        # Reduction dims shift up by one for 3D experts (in-axis dim 2, out-axis dim 1)
        # so the sums land on the per-expert gain axes (E, out) / (E, in).
        p_times_pgrad = p * p.grad
        gain_grads = {}
        if flat is not None:
            assert row is None and col is None
            gain_grads["flat_gain"] = torch.sum(p_times_pgrad, dim=layout["spatial_dims"])
        elif row is not None and col is not None:
            gain_grads["row_gain"] = torch.sum(p_times_pgrad * col_eff[layout["col_bk"]], dim=layout["row_sum"])
            gain_grads["col_gain"] = torch.sum(p_times_pgrad * row_eff[layout["row_bk"]], dim=layout["col_sum"])
        elif row is not None:
            gain_grads["row_gain"] = torch.sum(p_times_pgrad, dim=layout["row_sum"])
        else:
            gain_grads["col_gain"] = torch.sum(p_times_pgrad, dim=layout["col_sum"])

        # Sync gain grads across TP and (for 2-D dim0-sharded params) DP.
        # Skipped for merged experts (_split_matrix_dp_group returns None;
        # EP and expt_dp just partition which experts each rank owns).
        partition_dim = _tp_partition_dim(p)
        is_expert_tp = getattr(p, "expert_tp", False)
        dim0_shard_group = _split_matrix_dp_group(p)
        for gain, key, dim in (
            (flat, "flat_gain", None),
            (row, "row_gain", 1),
            (col, "col_gain", 0),
        ):
            if gain is not None:
                for group in self._reduce_groups(dim, partition_dim, is_expert_tp, dim0_shard_group):
                    torch.distributed.all_reduce(gain_grads[key], group=group)

        # Chain rule: ∂L/∂g = phi'(g) · ∂L/∂phi(g). For "direct" phi'≡1 and _phi_prime returns
        # the scalar 1.0; skip the multiply.
        if self.gain_parametrization != "direct":
            for name in gain_grads:
                gain_grads[name] = gain_grads[name] * self._phi_prime(state[name])

        # Rescale p.grad so the base step sees ∂L/∂(bare p).
        if flat_eff is not None:
            p.grad.mul_(flat_eff[layout["flat_bk"]])
        if row_eff is not None:
            p.grad.mul_(row_eff[layout["row_bk"]])
        if col_eff is not None:
            p.grad.mul_(col_eff[layout["col_bk"]])

        return gain_grads

    @torch.no_grad()
    def _gains_step(self, p, group, gain_grads):
        if not gain_grads:
            return
        state = self.state[p]
        beta1, beta2 = self.gains_betas
        eps = self.gains_eps
        wd = self.gains_weight_decay

        # Gains follow the param-group LR. If gains_lr is unset, use group["lr"] verbatim (so the
        # param scheduler drives gains too — already floored at the group's min_lr). Otherwise
        # schedule gains on their OWN [gains_min_lr, gains_lr] band using the scheduler's shared
        # decay coefficient, recovered from the group's lr:
        #     group["lr"] = min_lr + coeff * (max_lr - min_lr)   (OptimizerParamScheduler)
        #  => coeff = (group["lr"] - min_lr) / (max_lr - min_lr)
        # so gains decay gains_lr -> gains_min_lr exactly like a real param group (and honour
        # --min-lr-mode absolute, i.e. a fixed gains_min_lr floor — NOT the gains_lr * lr/max_lr
        # rescaling, which would floor at gains_lr * min_lr/max_lr and ignore min_lr).
        lr_buf, bc1_buf, bc2_buf = self._gain_scalar_bufs(group, p.device)

        # Pull of a revived matrix's column gain toward phi_inv(target), folded into the decoupled
        # weight decay: g <- g - lr * (wd * g + coeff * (g - t)) = g - lr * (wd + coeff) * (g - t'),
        # t' = coeff * t / (wd + coeff). The pull acts on the magnitude: under "direct" the stored
        # gain is the multiplier and may be negative, so it is pulled toward sign(g) * t'; under
        # "softplus" the multiplier is always positive and the raw gain is pulled toward t'.
        # Only with attention_in_gain_pull_col_gain; otherwise the plain decay toward 0.
        # Matrices tagged md_rowcol_gain_pull_coeff pull all their gains (row and column, or flat)
        # the same way with that coefficient (it takes precedence for the column gain).
        pull = {}
        if (self.attention_in_gain_pull_coeff and self.attention_in_gain_pull_col_gain
                and self._is_revived_matrix(p) and not getattr(p, "md_gain_pull_skipped", False)):
            pull["col_gain"] = self.attention_in_gain_pull_coeff
        rowcol_coeff = getattr(p, "md_rowcol_gain_pull_coeff", 0.0)
        if rowcol_coeff:
            pull.update(row_gain=rowcol_coeff, col_gain=rowcol_coeff, flat_gain=rowcol_coeff)
        col_coeff = getattr(p, "md_col_gain_pull_coeff", 0.0)
        if col_coeff:
            pull["col_gain"] = col_coeff
        if pull:
            t = float(self._phi_inv(torch.tensor(self.attention_in_gain_pull_target, dtype=torch.float64)))
        for name, grad in gain_grads.items():
            gain = state[name]
            m = state[f"{name}_m"]
            v = state[f"{name}_v"]
            name_wd, name_target = wd, 0.0
            coeff = pull.get(name)
            if coeff:
                name_wd, name_target = wd + coeff, coeff * t / (wd + coeff)
            _fused_gain_adam(
                gain, m, v, grad,
                lr_buf, bc1_buf, bc2_buf,
                beta1, beta2, eps, name_wd, name_target,
                name_target != 0.0 and self.gain_parametrization == "direct",
            )

    def _gains_lr(self, group) -> float:
        """Gains LR of this step (see the schedule note in _gains_step)."""
        if self.gains_lr is None:
            return group["lr"]
        gmax = group.get("max_lr", group["lr"])
        gmin = group.get("min_lr", 0.0)
        denom = gmax - gmin
        coeff = ((group["lr"] - gmin) / denom) if denom > 0 else 1.0
        coeff = min(1.0, max(0.0, coeff))
        gains_floor = self.gains_min_lr if self.gains_min_lr is not None else 0.0
        return gains_floor + coeff * (self.gains_lr - gains_floor)

    @torch.no_grad()
    def _apply_gains(self, p):
        state = self.state[p]
        flat = state.get("flat_gain")
        row = state.get("row_gain")
        col = state.get("col_gain")
        if flat is None and row is None and col is None:
            return
        lay = self._gain_layout(p)
        if flat is not None:
            p.mul_(self._phi(flat)[lay["flat_bk"]])
        if row is not None:
            p.mul_(self._phi(row)[lay["row_bk"]])
        if col is not None:
            p.mul_(self._phi(col)[lay["col_bk"]])

    def _resolve_gains_mode(self, p):
        if self.hypersphere_gains_mode is None:
            return None
        is_output = getattr(p, "is_md_output_parameter", False)
        is_embedding = getattr(p, "is_md_embedding_parameter", False)
        is_router = getattr(p, "is_router", False)
        if is_router and self.hypersphere_gains_mode_router is not None:
            return self.hypersphere_gains_mode_router
        if is_embedding and self.hypersphere_gains_mode_embedding is not None:
            return self.hypersphere_gains_mode_embedding
        if is_output and self.hypersphere_gains_mode_output is not None:
            return self.hypersphere_gains_mode_output
        return self.hypersphere_gains_mode


@torch.compile(dynamic=True)
def _fused_gain_adam(gain, m, v, grad, lr, bc1, bc2, beta1, beta2, eps, wd, wd_target=0.0,
                     wd_target_signed=False):
    """Fused in-place Adam update for one gain tensor (compiled leaf kernel).

    lr / bc1 / bc2 are 0-dim tensors (they change every step, so passing them as
    tensors instead of Python floats avoids per-step recompilation); beta1, beta2,
    eps, wd, wd_target and wd_target_signed are run constants. `dynamic=True` shares one graph
    across the differently shaped gain tensors. Equivalent to the eager update:
        if wd: gain -= lr*wd * (gain - target)   (gain *= 1 - lr*wd when wd_target == 0)
               target = sign(gain) * wd_target if wd_target_signed (sign(0) = +1) else wd_target
        m  = beta1*m + (1-beta1)*grad
        v  = beta2*v + (1-beta2)*grad^2
        gain -= (lr/bc1) * m / (v.sqrt()/bc2.sqrt() + eps)
    """
    if wd != 0.0:
        if wd_target == 0.0:
            gain.mul_(1.0 - lr * wd)
        elif wd_target_signed:
            gain.sub_((gain - torch.where(gain < 0, -wd_target, wd_target)) * (lr * wd))
        else:
            gain.sub_((gain - wd_target) * (lr * wd))
    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    denom = (v.sqrt() / bc2.sqrt()).add_(eps)
    gain.sub_((lr / bc1) * (m / denom))


def _split_qkv(x, shapes: Sequence[int]) -> list[torch.Tensor]:
    """Split grouped attention along the head-group dim.

    ``shapes`` is the per-query-group block layout: (Q, K, V) normally, or
    (Q, Gate, K, V) when --attention-output-gate fuses a gate block into
    linear_qkv. The split is layout-agnostic in the number of blocks."""
    shape = x.shape
    num_query_groups = shape[0] // sum(shapes)
    qkv = torch.split(
        x.view(num_query_groups, sum(shapes), -1),
        shapes,
        dim=1,
    )
    return [g.reshape(-1, shape[-1]) for g in qkv]


def _merge_qkv(qkv, xshape: tuple[int, int], shapes: Sequence[int]) -> torch.Tensor:
    num_query_groups = xshape[0] // sum(shapes)
    qkv = [g.view(num_query_groups, -1, xshape[-1]) for g in qkv]
    return torch.cat(qkv, dim=1).view(xshape)

def _split_experts(x: torch.Tensor) -> list[torch.Tensor]:
    assert len(x.shape) == 3, f"Expected 3D tensor, got {x.shape}"
    return list(torch.unbind(x, dim=0))

def _merge_experts(experts: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(experts, dim=0)


def _split_grouped_dim0(x, shapes: tuple[int, int]) -> list[torch.Tensor]:
    """Split a dim-0 grouped projection layout into its logical blocks."""
    xshape = x.shape
    num_groups = xshape[0] // sum(shapes)
    parts = torch.split(x.view(num_groups, sum(shapes), -1), shapes, dim=1)
    return [g.reshape(-1, xshape[-1]) for g in parts]


def _merge_grouped_dim0(parts, xshape: tuple[int, int], shapes: tuple[int, int]) -> torch.Tensor:
    num_groups = xshape[0] // sum(shapes)
    parts = [g.view(num_groups, -1, xshape[-1]) for g in parts]
    return torch.cat(parts, dim=1).view(xshape)


def _split_grouped_dim0_per_head(x, shapes: tuple[int, int]) -> list[torch.Tensor]:
    """Split each head in a grouped dim-0 layout into independent logical blocks."""
    num_heads = x.shape[0] // sum(shapes)
    heads = x.view(num_heads, sum(shapes), -1).unbind(0)
    return [part for head in heads for part in torch.split(head, shapes, dim=0)]


def _merge_grouped_dim0_per_head(
    parts, xshape: tuple[int, int], shapes: tuple[int, int]
) -> torch.Tensor:
    blocks_per_head = len(shapes)
    heads = [
        torch.cat(parts[i : i + blocks_per_head], dim=0)
        for i in range(0, len(parts), blocks_per_head)
    ]
    return torch.stack(heads, dim=0).view(xshape)


def _split_heads_dim0(x, head_dim: int) -> list[torch.Tensor]:
    xshape = x.shape
    num_heads = xshape[0] // head_dim
    return list(x.view(num_heads, head_dim, -1).unbind(0))


def _merge_heads_dim0(parts, xshape: tuple[int, int]) -> torch.Tensor:
    return torch.stack(parts, dim=0).view(xshape)


# ===========================================================================
# Optimizer builder
# ===========================================================================


def _group_min_lr(config: OptimizerConfig, max_lr: float) -> float:
    """Per-group min_lr policy for any param group with a custom max_lr.

    The LR scheduler decays every group from its own max_lr to its own min_lr along the same
    schedule shape. To keep the decay curve well-formed, a group's min_lr must be derived from its
    max_lr — not left at the global config.min_lr, which would invert the schedule when
    max_lr < config.min_lr. Controlled by config.min_lr_mode:

    'relative' (default): proportional decay — min_lr = max_lr * (config.min_lr / config.lr).
    'absolute': shared floor — min_lr = config.min_lr (clamped to <= max_lr).
    """
    floor = config.min_lr if config.min_lr is not None else 0.0
    if config.min_lr_mode == 'absolute':
        return min(floor, max_lr)
    ratio = (floor / config.lr) if (config.lr and config.lr > 0) else 0.0
    return max_lr * ratio


def _mddecoupling_config_overrides(
    config: OptimizerConfig, base_overrides: Dict[ParamKey, ParamGroupOverride]
) -> Dict[ParamKey, ParamGroupOverride]:
    """Build the config_overrides for MDDecoupling: matrix / embedding / output / router LR
    groups and per-group use_orthogonal_updates routing.

    Starts from ``base_overrides`` (the standard wd-skip + decoupled-LR overrides) and adds the
    MDDecoupling-specific entries on top. Returned dict is passed to BOTH the MDDecoupling param
    groups and the chained Adam ``get_megatron_optimizer`` call, so each override applies wherever
    its matching params materialize.
    """
    overrides: Dict[ParamKey, ParamGroupOverride] = dict(base_overrides) if base_overrides else {}
    matrix_lr = (config.matrix_lr if config.matrix_lr is not None
                 else config.muon_lr_factor * (config.lr or 0.0))

    # Embedding/output: when a hypersphere mode for embeddings is requested they stay in
    # MDDecoupling on the Adam branch (use_orthogonal_updates=False) + post-step normalization.
    # When it is None they are routed to the external chained Adam (see the param partition in
    # get_megatron_mddecoupling_optimizer), so no MDDecoupling override is needed here.
    hypersphere_embedding_mode = _normalize_embedding_mode(config.hypersphere_embedding_mode)
    if hypersphere_embedding_mode is not None:
        overrides[ParamKey(attr='is_embedding_or_output_parameter')] = {
            'use_orthogonal_updates': False
        }

    # MoE router branch override. Effective branch: explicit override > global flag.
    router_uses_adam = (
        config.md_router_use_orthogonal_updates is False
        or (config.md_router_use_orthogonal_updates is None
            and not config.use_orthogonal_updates)
    )
    router_override: ParamGroupOverride = {}
    if config.md_router_use_orthogonal_updates is not None:
        router_override['use_orthogonal_updates'] = config.md_router_use_orthogonal_updates
    # Router LR: explicit --router-lr wins on either branch; otherwise Adam routers use base lr
    # (matrix_lr is Muon-tuned; doesn't fit Adam) and Muon routers fall through to matrix_lr.
    router_lr = config.router_lr if config.router_lr is not None else (
        config.lr if router_uses_adam else None
    )
    router_has_own_lr = router_lr is not None
    if router_has_own_lr:
        router_override['max_lr'] = router_lr
        router_override['min_lr'] = _group_min_lr(config, router_lr)
    if config.router_weight_decay is not None:
        router_sphere = (
            config.hypersphere_router_mode
            if config.hypersphere_router_mode is not None
            else config.hypersphere_mode
        )
        if router_sphere not in (None, 'none'):
            raise ValueError(
                f"--router-weight-decay has no effect on a hypersphere-normalized router "
                f"(router mode {router_sphere!r}): the post-step projection undoes the decay. "
                f"Use --hypersphere-router-mode none."
            )
        # Constant per-group decay via the scheduler's start_wd/end_wd group override.
        router_override['start_wd'] = config.router_weight_decay
        router_override['end_wd'] = config.router_weight_decay
    if router_override:
        overrides[ParamKey(attr='is_router')] = router_override

    # Matrix LR for non-embedding/non-output matrix weights. Routers with their own LR are
    # excluded — they get it from the router_override above (two different max_lr overrides on
    # one param would be a conflict).
    # Offloaded inplace-FP8 expert weights are stored as a merged 3D tensor (E, out, in),
    # but mathematically they are still per-expert matrices and must stay on the matrix LR schedule.
    non_emb_2d = ParamPredicate(
        name="md_non_embedding_or_output_matrix",
        fn=lambda p: (not getattr(p, "is_embedding_or_output_parameter", False)
                      and (len(p.shape) == 2 or getattr(p, "merged_offload_expert", False))
                      and not getattr(p, "is_kda_decay_parameter", False)
                      and not (router_has_own_lr and getattr(p, "is_router", False))),
    )
    overrides[ParamKey(predicate=non_emb_2d)] = {
        'max_lr': matrix_lr,
        'min_lr': _group_min_lr(config, matrix_lr),
    }

    # Embedding LR (embedding + tied LM head).
    if config.embedding_lr_multiplier is not None:
        emb_lr = config.embedding_lr_multiplier * config.lr
        overrides[ParamKey(attr='is_md_embedding_parameter')] = {
            'max_lr': emb_lr,
            'min_lr': _group_min_lr(config, emb_lr),
        }

    # Output (untied LM head) LR: absolute, independent of embedding/scalar knobs.
    if config.output_lr is not None:
        output_only = ParamPredicate(
            name="md_output_not_embedding",
            fn=lambda p: (getattr(p, "is_md_output_parameter", False)
                          and not getattr(p, "is_md_embedding_parameter", False)),
        )
        overrides[ParamKey(predicate=output_only)] = {
            'max_lr': config.output_lr,
            'min_lr': _group_min_lr(config, config.output_lr),
        }

    return overrides


def _md_init_state_fn(opt, config=None):
    """Initialize MDDecoupling state for torch_dist checkpoint compatibility."""
    for group in opt.param_groups:
        for p in group['params']:
            if hasattr(opt, "_maybe_init_gain_state"):
                opt._maybe_init_gain_state(p)
            if "exp_avg" not in opt.state[p]:
                opt.state[p]["exp_avg"] = torch.zeros_like(p.data)
                if not group.get("use_orthogonal_updates", False) and group.get("beta2", 0) != 0:
                    opt.state[p]["exp_avg_sq"] = torch.zeros_like(p.data)


def _adam_init_state_fn(opt, config=None):
    for group in opt.param_groups:
        for p in group['params']:
            if len(opt.state[p]) == 0:
                if config is None or not config.use_precision_aware_optimizer:
                    opt.state[p]['exp_avg'] = torch.zeros_like(p.data)
                    opt.state[p]['exp_avg_sq'] = torch.zeros_like(p.data)
                else:
                    opt.initialize_state(p)


def get_megatron_mddecoupling_optimizer(
    config: OptimizerConfig,
    model_chunks: List[MegatronModule],
    config_overrides: Optional[Dict[ParamKey, ParamGroupOverride]] = None,
    use_gloo_process_groups: bool = True,
    layer_wise_distributed_optimizer: bool = False,
    pg_collection: Optional[ProcessGroupCollection] = None,
) -> MegatronOptimizer:
    """Build the MDDecoupling optimizer for the given model chunks.

    Mirrors :func:`megatron.core.optimizer.muon.get_megatron_muon_optimizer`: 2D matrix params
    (plus routers, and embedding/output params when a hypersphere embedding mode is set) are
    optimized by :class:`MDDecoupling`; everything else (1D biases/norms, and embedding/output
    params when no embedding hypersphere mode is set) is delegated to a chained external AdamW via
    :func:`get_megatron_optimizer`. When ``layer_wise_distributed_optimizer`` is True the whole
    chain is wrapped in :class:`LayerWiseDistributedOptimizer` to shard optimizer state over DP.
    """
    assert HAVE_EMERGING_OPTIMIZERS or not config.use_orthogonal_updates, (
        "emerging-optimizers is required for --use-orthogonal-updates under --optimizer md_decoupling."
    )
    # The standard distributed optimizer flattens each param shard to 1-D, which breaks the 2-D
    # hypersphere/Muon math. Shard optimizer state via the layer-wise optimizer instead.
    if config.use_distributed_optimizer:
        raise Exception(
            'md_decoupling with the standard distributed optimizer is not supported; '
            'use --use-layer-wise-distributed-optimizer to shard optimizer state.'
        )
    if config.fp16:
        raise Exception('md_decoupling with fp16 is not supported (use bf16 or fp32).')

    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()

    log_single_rank(logger, logging.INFO, f'Setting up MDDecoupling optimizer with config {config}')

    base_overrides = (
        config_overrides if config_overrides is not None else get_standard_config_overrides(config)
    )

    # Tag parameters with optimizer-specific attributes and compute qkv split shapes.
    qkv_split_shapes: Optional[List[int]] = None
    kv_up_proj_split_shapes: Optional[tuple[int, int]] = None
    qkv_down_proj_split_shapes: Optional[tuple[int, int]] = None
    q_up_proj_head_dim: Optional[int] = None
    for model_chunk in model_chunks:
        cfg = model_chunk.config
        num_attention_heads = cfg.num_attention_heads
        num_query_groups = cfg.num_query_groups
        kv_channels = cfg.kv_channels
        q_group_dim = num_attention_heads // num_query_groups * kv_channels
        if getattr(cfg, 'attention_output_gate', False):
            # With --attention-output-gate the fused linear_qkv.weight carries an
            # extra Q-sized gate block per query group, so its output layout is
            # [Q, Gate, K, V] (see GQA get_query_key_value_tensors, where the gate
            # slice matches the query slice). The optimizer must split on the same
            # 4 blocks, otherwise _split_qkv's view/reshape mismatches the tensor.
            # (attention_output_gate is mutually exclusive with MLA, so this only
            # applies to the standard GQA qkv path.)
            qkv_split_shapes = [q_group_dim, q_group_dim, kv_channels, kv_channels]
        else:
            qkv_split_shapes = [q_group_dim, kv_channels, kv_channels]
        is_mla = getattr(cfg, 'multi_latent_attention', False)
        if is_mla:
            # MLA views KV as [num_heads, qk_head_dim + v_head_dim], so these
            # shapes describe the K/V layout within each repeated head group.
            kv_up_proj_split_shapes = (cfg.qk_head_dim, cfg.v_head_dim)
            q_up_proj_head_dim = (
                cfg.qk_head_dim + cfg.qk_pos_emb_head_dim
                if config.muon_split_mla_per_head
                else None
            )
        else:
            kv_up_proj_split_shapes = None
            q_up_proj_head_dim = None

        qkv_down_proj_split_shapes = (
            cfg.q_lora_rank,
            cfg.kv_lora_rank + cfg.qk_pos_emb_head_dim,
        ) if is_mla and getattr(cfg, 'q_lora_rank', None) is not None else None

        named_modules = (
            dict(model_chunk.named_modules()) if hasattr(model_chunk, 'named_modules') else {}
        )
        for name, param in model_chunk.named_parameters():
            if not param.requires_grad:
                continue
            is_expert_param = 'experts' in name and 'shared' not in name
            is_merged_offload_expert = (
                is_expert_param
                and len(param.shape) == 3
                and getattr(model_chunk.config, "moe_use_offloading_experts", False)
                and getattr(model_chunk.config, "moe_use_inplace_fp8_param", False)
            )
            if is_expert_param:
                param.expert_tp = True
            if is_merged_offload_expert:
                param.merged_offload_expert = True
            if len(param.shape) == 2 and 'linear_qkv.weight' in name:
                param.is_qkv = True
            if len(param.shape) == 2 and name.endswith('.mlp.linear_fc1.weight'):
                # Dense MLP only: experts / shared experts are '.experts.' / '.shared_experts.'.
                param.is_dense_fc1 = True
            glu_split_dim = _glu_fc1_split_dim(
                name, param, getattr(cfg, 'gated_linear_unit', False)
            )
            if glu_split_dim is not None:
                param.glu_split_dim = glu_split_dim
            if len(param.shape) == 2 and 'linear_kv_up_proj.weight' in name:
                param.is_kv_up_proj = True
            if len(param.shape) == 2 and 'linear_q_up_proj.weight' in name:
                param.is_q_up_proj = True
            if len(param.shape) == 2 and 'linear_qkv_down_proj.weight' in name:
                param.is_qkv_down_proj = True
            if len(param.shape) == 2 and name.endswith('router.weight'):
                param.is_router = True
            if len(param.shape) == 2 and name.endswith('word_embeddings.weight'):
                param.is_md_embedding_parameter = True
            if len(param.shape) == 2 and name.endswith('output_layer.weight'):
                if getattr(param, "shared_embedding", False):
                    param.is_md_embedding_parameter = True
                elif not getattr(param, "is_md_embedding_parameter", False):
                    param.is_md_output_parameter = True
            is_out_proj = (
                ((len(param.shape) == 2) and ('linear_fc2' in name or 'linear_proj' in name or name.endswith('out_proj.weight') ))
                or (is_merged_offload_expert and 'experts.weight2' in name)
            )
            if is_out_proj:
                param.is_out_proj = True
            param.md_gain_log_family = _gain_log_family(name, param)
            if _is_revived_pre_norm_gain(name, param, config.md_attention_in_gain_scope,
                                         config.md_dense_mlp_in_gain_revive,
                                         config.md_moe_mlp_in_gain_revive):
                # The gamma fused in front of the attention-in projection (and, with
                # --md-dense-mlp-in-gain-revive, the dense MLP fc1): revived together with the
                # projection's column gain (both are per-input-channel gains on the same input).
                # With --md-moe-mlp-in-gain-revive also the MoE pre_mlp_layernorm gamma.
                param.md_revived_pre_norm_gain = True
            if param.md_gain_log_family == "layernorm":
                # This tagging is just to be able to log layernorm gain under muon_logging
                param.md_layernorm_gain_offset = float(
                    getattr(model_chunk.config, "layernorm_zero_centered_gamma", False)
                )
                param.md_norm_log_component = _norm_log_component(name)
            # Pull of the gamma's magnitude toward the target (the sign is kept), applied by the
            # chained Adam's wrapper right after its step (see _decay_to_target in optimizer.py)
            # on the effective gain p + offset. The pre-norm gammas use
            # md_attention_in_gain_pull_coeff, the sandwich-norm output gammas
            # (post_self_attn_layernorm, post_mlp_layernorm) md_post_norm_gain_pull_coeff;
            # both share md_attention_in_gain_pull_target. Scope "all" gives every other norm
            # gamma the pre-norm coefficient, except the --embedding-norm gain, which is left free
            # to set the size of the embedding in the residual stream.
            if getattr(param, "md_revived_pre_norm_gain", False):
                pull_coeff = config.md_attention_in_gain_pull_coeff
            elif _is_sandwich_post_norm_gain(name, param):
                pull_coeff = config.md_post_norm_gain_pull_coeff
            elif (config.md_gain_pull_scope == "all" and param.md_gain_log_family == "layernorm"
                  and not name.endswith("embedding_norm.weight")):
                pull_coeff = config.md_attention_in_gain_pull_coeff
            elif (config.md_gain_pull_scope == "layers" and param.md_gain_log_family == "layernorm"
                  and _is_layer_pull_gamma(name)):
                pull_coeff = config.md_attention_in_gain_pull_coeff
            else:
                pull_coeff = 0.0
            if config.md_gain_pull_scope == "layers" and not _is_layer_pull_gamma(name):
                pull_coeff = 0.0  # scope "layers": nothing outside the decoder layers (MTP post/pre norms)
            if name.endswith("decoder.final_layernorm.weight") and getattr(config, "md_final_norm_gain_pull_coeff", 0.0):
                pull_coeff = config.md_final_norm_gain_pull_coeff  # its own coefficient, on top of any scope
            if (param.ndim == 1 and name.endswith("_pre_affine.weight")
                    and getattr(config, "md_pre_affine_pull_coeff", 0.0)):
                pull_coeff = config.md_pre_affine_pull_coeff  # gated residual pre-affines: own coefficient, any scope
            if _gain_pull_skipped(name, getattr(config, "md_gain_pull_skip", "")):
                pull_coeff = 0.0  # md_gain_pull_skip: left out of every pull
                param.md_gain_pull_skipped = True  # also read by _gains_step (column pull of revived matrices)
            if pull_coeff:
                param.md_decay_to_target = (
                    float(pull_coeff),
                    float(config.md_attention_in_gain_pull_target),
                    float(getattr(param, "md_layernorm_gain_offset", 0.0)),
                )
            module_name = name.rpartition('.')[0]
            while module_name:
                module = named_modules.get(module_name)
                layer_number = getattr(module, 'layer_number', None)
                if layer_number is not None:
                    param.md_gain_log_layer = int(layer_number) - 1
                    break
                module_name = module_name.rpartition('.')[0]
        # Row/col gain pull: the matrices whose neighbouring gamma is pulled (tagged above), or
        # every matrix under scope "all" (a param without MDDecoupling gains ignores the tag).
        if config.md_rowcol_gain_pull_coeff:
            chunk_params = dict(model_chunk.named_parameters())
            moe_latent = config.md_gain_pull_scope == "moe-latent"
            for name, param in chunk_params.items():
                if config.md_gain_pull_scope == "all":
                    pulled = param.ndim >= 2
                elif config.md_gain_pull_scope == "layers":
                    pulled = param.ndim >= 2 and _in_decoder_layer(name)
                else:
                    norm = chunk_params.get(_rowcol_gain_pull_norm_name(name, param, moe_latent))
                    pulled = hasattr(norm, "md_decay_to_target")
                if (param.requires_grad and pulled
                        and not _gain_pull_skipped(name, getattr(config, "md_gain_pull_skip", ""))):
                    param.md_rowcol_gain_pull_coeff = float(config.md_rowcol_gain_pull_coeff)
        # LM head column gains (one per residual channel): their own coefficient, on top of any scope;
        # the head row gains are left alone.
        if getattr(config, "md_head_col_gain_pull_coeff", 0.0):
            for name, param in model_chunk.named_parameters():
                if (param.requires_grad and param.ndim >= 2 and name.endswith("output_layer.weight")
                        and not _gain_pull_skipped(name, getattr(config, "md_gain_pull_skip", ""))):
                    param.md_col_gain_pull_coeff = float(config.md_head_col_gain_pull_coeff)
    if _global_rank() == 0 and (config.md_rowcol_gain_pull_coeff or config.md_attention_in_gain_pull_coeff
                                or config.md_post_norm_gain_pull_coeff or config.md_final_norm_gain_pull_coeff
                                or config.md_head_col_gain_pull_coeff or config.md_pre_affine_pull_coeff):
        # One line in the log with what the gain pull reaches on this rank (its pipeline stage only).
        gammas, matrices = {}, {}
        for model_chunk in model_chunks:
            for name, param in model_chunk.named_parameters():
                leaf = ".".join(name.split(".")[-2:]) if "layer_norm_weight" in name or name.endswith("layernorm.weight") else name.rpartition(".weight")[0].split(".")[-1]
                if hasattr(param, "md_decay_to_target") and param.requires_grad:
                    key = f"{leaf}@{param.md_decay_to_target[0]:g}"; gammas[key] = gammas.get(key, 0) + 1
                # The row / column tag only acts on matrices the MDDecoupling optimizer manages (2D, or the
                # merged 3D expert weights): e.g. the KDA conv1d weight carries the tag and ignores it.
                md_managed = param.ndim == 2 or (param.ndim == 3 and getattr(param, "merged_offload_expert", False))
                if getattr(param, "md_rowcol_gain_pull_coeff", 0.0) and md_managed:
                    key = f"{'shared_experts.' if '.shared_experts.' in name else ''}{name.split('.')[-2]}@{param.md_rowcol_gain_pull_coeff:g}"
                    matrices[key] = matrices.get(key, 0) + 1
                if getattr(param, "md_col_gain_pull_coeff", 0.0):
                    key = f"{name.split('.')[-2]} column gains@{param.md_col_gain_pull_coeff:g}"
                    matrices[key] = matrices.get(key, 0) + 1
        print(f"[rank 0] gain pull (scope {config.md_gain_pull_scope}, skip '{getattr(config, 'md_gain_pull_skip', '')}'): "
              f"norm gains {dict(sorted(gammas.items()))}; matrices {dict(sorted(matrices.items()))}", flush=True)

    # Partition params: MDDecoupling-managed ("linear") vs external chained Adam ("nonlinear").
    # On the LayerWise param layout, hypersphere embedding/output params and 3-D expert tensors
    # split out of LayerWise into dim0-sharded DistributedOptimizer(MDDecoupling).
    hypersphere_embedding_mode = _normalize_embedding_mode(config.hypersphere_embedding_mode)
    emb_in_md = hypersphere_embedding_mode is not None
    use_param_layout = layer_wise_distributed_optimizer and ddp_uses_layer_wise_param_layout(
        model_chunks
    )
    dim0_sharded_pred = md_dim0_sharded_param_predicate(hypersphere_embedding_mode)
    linear_params = []
    dim0_sharded_params = []
    nonlinear_params = []
    for model_chunk in model_chunks:
        for name, param in model_chunk.named_parameters():
            if not param.requires_grad:
                continue
            # 3-D params are merged offloaded expert weights (num_local_experts, out, in);
            # tag_params_for_buffer_routing decides whether they fit dim-0 sharding or fall back
            # to LayerWise.
            can_layer_wise = md_manages_param(param, emb_in_md=False)
            if (
                use_param_layout
                and dim0_sharded_pred(param)
                and (not can_layer_wise or getattr(param, 'dim0_sharded', False))
            ):
                dim0_sharded_params.append(param)
            elif md_manages_param(param, emb_in_md):
                linear_params.append(param)
            else:
                nonlinear_params.append(param)

    # On the LayerWise param-layout path DDP already split the params into LayerWise buffers
    # (MDDecoupling matrices), dim0-sharded buffers (MDDecoupling emb/output and 3-D expert
    # tensors), and byte-level buffers (DistributedOptimizer Adam) by the same rules.
    if use_param_layout:
        check_layer_wise_buffer_routing(
            linear_params,
            nonlinear_params,
            'md_layer_wise_param_predicate / md_dim0_sharded_param_predicate',
            dim0_sharded_params=dim0_sharded_params,
        )

    # The LM head column pull acts through the head's MDDecoupling column gains: fail instead of
    # silently doing nothing when the head is not MDDecoupling-managed or has no column gains.
    if getattr(config, "md_head_col_gain_pull_coeff", 0.0):
        linear_ids = {id(p) for p in (*linear_params, *dim0_sharded_params)}
        base_mode = None if config.hypersphere_gains_mode in (None, "none") else config.hypersphere_gains_mode
        out_mode = config.hypersphere_gains_mode_output
        head_mode = None if base_mode is None else (base_mode if out_mode in (None, "inherit") else out_mode)
        for model_chunk in model_chunks:
            for name, param in model_chunk.named_parameters():
                if getattr(param, "md_col_gain_pull_coeff", 0.0) and (
                        id(param) not in linear_ids or head_mode not in ("col", "rowcol")):
                    raise ValueError(
                        f"--md-head-col-gain-pull-coeff: {name} has no MDDecoupling column gains "
                        f"(MDDecoupling-managed: {id(param) in linear_ids}, gains mode: {head_mode}); "
                        "the pull would do nothing.")

    md_overrides = _mddecoupling_config_overrides(config, base_overrides)

    md_kwargs = dict(
        lr=(config.matrix_lr if config.matrix_lr is not None
            else config.muon_lr_factor * (config.lr or 0.0)),
        weight_decay=config.weight_decay,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_eps,
        hypersphere_mode=config.hypersphere_mode,
        hypersphere_embedding_mode=hypersphere_embedding_mode,
        hypersphere_router_mode=config.hypersphere_router_mode,
        hypersphere_tangential_grad=config.hypersphere_tangential_grad,
        hypersphere_preserve_init=config.hypersphere_preserve_init,
        hypersphere_scale_out_proj_init=config.hypersphere_scale_out_proj_init,
        num_layers=model_chunks[0].config.num_layers,
        hypersphere_radius_mode=config.hypersphere_radius_mode,
        hidden_size=model_chunks[0].config.hidden_size,
        use_orthogonal_updates=config.use_orthogonal_updates,
        momentum_beta=config.muon_momentum,
        use_nesterov=config.muon_use_nesterov,
        split_qkv=config.muon_split_qkv,
        split_fc1=config.muon_split_fc1,
        is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
        qkv_split_shapes=qkv_split_shapes,
        qkv_dim=model_chunks[0].config.kv_channels,
        is_kda_in_proj_fn=lambda p: getattr(p, "is_kda_in_proj", False),
        is_dense_fc1_fn=lambda p: getattr(p, "is_dense_fc1", False),
        is_kv_up_proj_fn=lambda p: getattr(p, "is_kv_up_proj", False),
        kv_up_proj_split_shapes=kv_up_proj_split_shapes,
        is_qkv_down_proj_fn=lambda p: getattr(p, "is_qkv_down_proj", False),
        qkv_down_proj_split_shapes=qkv_down_proj_split_shapes,
        split_mla_per_head=config.muon_split_mla_per_head,
        is_q_up_proj_fn=lambda p: getattr(p, "is_q_up_proj", False),
        q_up_proj_head_dim=q_up_proj_head_dim,
        fp32_matmul_prec=config.muon_fp32_matmul_prec,
        coefficient_type=config.muon_coefficient_type,
        num_ns_steps=config.muon_num_ns_steps,
        scale_mode=config.muon_scale_mode,
        router_scale_mode=config.muon_router_scale_mode,
        normalize_update_to_weight_norm=config.md_normalize_update_to_weight_norm,
        batched_step_size=config.muon_ns_batch_size,
        extra_scale_factor=config.muon_extra_scale_factor,
        pg_collection=pg_collection,
        tp_mode=config.muon_tp_mode,
        hypersphere_gains_mode=config.hypersphere_gains_mode,
        hypersphere_gains_mode_output=config.hypersphere_gains_mode_output,
        hypersphere_gains_mode_embedding=config.hypersphere_gains_mode_embedding,
        hypersphere_gains_mode_router=config.hypersphere_gains_mode_router,
        gains_lr=config.gains_lr if config.gains_lr is not None else config.lr,
        # Gains decay on their own band down to this floor, honouring --min-lr-mode
        # (absolute → gains_min_lr = min(config.min_lr, gains_base) = config.min_lr).
        gains_min_lr=_group_min_lr(
            config, config.gains_lr if config.gains_lr is not None else config.lr
        ),
        gains_betas=(config.adam_beta1, config.adam_beta2),
        gains_eps=config.adam_eps,
        gains_weight_decay=config.weight_decay,
        gain_parametrization=config.gain_parametrization,
        gains_no_clamp_min=config.gains_no_clamp_min,
        attention_in_gain_revive_threshold=config.md_attention_in_gain_revive_threshold,
        attention_in_gain_revive_mean=config.md_attention_in_gain_revive_mean,
        attention_in_gain_revive_iteration=config.md_attention_in_gain_revive_iteration,
        attention_in_gain_scope=config.md_attention_in_gain_scope,
        dense_mlp_in_gain=config.md_dense_mlp_in_gain_revive,
        attention_in_gain_pull_coeff=config.md_attention_in_gain_pull_coeff,
        attention_in_gain_pull_target=config.md_attention_in_gain_pull_target,
        attention_in_gain_pull_col_gain=config.md_attention_in_gain_pull_col_gain,
    )

    optimizers = []

    # Freeze non-LayerWise params so only LayerWise MDDecoupling params materialize in these groups.
    for param in (*dim0_sharded_params, *nonlinear_params):
        param.requires_grad = False

    md_param_groups = _get_param_groups(model_chunks, config, md_overrides)
    # When NOT layer-wise, expert-parallel params need a separate optimizer instance (their grad
    # stats reduce over the expert TP-PP group). The layer-wise optimizer handles experts itself.
    expert_param_groups = []
    if not layer_wise_distributed_optimizer:
        expert_param_groups = [g for g in md_param_groups if g['is_expert_parallel']]
        md_param_groups = [g for g in md_param_groups if not g['is_expert_parallel']]

    reset_config_bf16 = False
    if config.bf16 and layer_wise_distributed_optimizer:
        # Creating master weights before layer-wise sharding wastes memory, so defer master
        # weight creation into the layer-wise wrapper. Unsetting config.bf16 also keeps the
        # adam optimizers below unwrapped so the wrapper can manage them uniformly.
        config.bf16 = False
        reset_config_bf16 = True

    if md_param_groups or not use_param_layout:
        optimizer = MDDecoupling(md_param_groups, **md_kwargs)
        if not layer_wise_distributed_optimizer:
            if config.bf16:
                optimizer = Float16OptimizerWithFloat16Params(
                    optimizer, config, None, _md_init_state_fn
                )
            else:
                optimizer = FP32Optimizer(optimizer, config, _md_init_state_fn)
        elif not reset_config_bf16:
            optimizer = FP32Optimizer(optimizer, config, _md_init_state_fn)
        optimizers.append(optimizer)

    if len(expert_param_groups) > 0:
        expert_optimizer = MDDecoupling(expert_param_groups, **md_kwargs)
        if config.bf16:
            expert_optimizer = Float16OptimizerWithFloat16Params(
                expert_optimizer, config, None, _md_init_state_fn
            )
        else:
            expert_optimizer = FP32Optimizer(expert_optimizer, config, _md_init_state_fn)
        setattr(expert_optimizer, 'grad_stats_parallel_group', pg_collection.tp_ep_pp)
        optimizers.append(expert_optimizer)

    # Freeze linear params while building the remaining optimizers.
    for param in linear_params:
        param.requires_grad = False

    if use_param_layout:
        # Non-LayerWise params go to DistributedOptimizer(s): dim0-sharded MDDecoupling
        # (dense emb/output over dp_cp and/or 3-D expert tensors over expt_dp) and
        # byte-level Adam for the rest. All create their own fp32 shards, so restore bf16.
        if reset_config_bf16:
            config.bf16 = True
        dim0_sharded_dense_params = [
            p for p in dim0_sharded_params if getattr(p, 'allreduce', True)
        ]
        dim0_sharded_expert_params = [
            p for p in dim0_sharded_params if not getattr(p, 'allreduce', True)
        ]
        dim0_sharded_buffer_filter = lambda b: bool(b.params) and getattr(
            b.params[0], 'dim0_sharded', False
        )
        dim0_sharded_inner_fn = lambda groups: (
            MDDecoupling(groups, **md_kwargs),
            _md_init_state_fn,
        )
        dim0_sharded_opts = []
        for subset, is_ep in (
            (dim0_sharded_dense_params, False),
            (dim0_sharded_expert_params, True),
        ):
            # Call on every rank even when ``subset`` is locally empty: ``_get_param_groups``
            # runs an all_gather_object across all ranks, and building an empty
            # DistributedOptimizer on stages without local params keeps the ChainedOptimizer
            # length and collective order identical across PP stages.
            for param in subset:
                param.requires_grad = True
            opt = get_distributed_optimizer_for_non_layer_wise_params(
                config,
                model_chunks,
                md_overrides,
                pg_collection,
                buffer_filter=dim0_sharded_buffer_filter,
                inner_optimizer_fn=dim0_sharded_inner_fn,
                is_expert_parallel=is_ep,
            )
            if opt is not None:
                dim0_sharded_opts.append(opt)
            for param in subset:
                param.requires_grad = False
        for param in nonlinear_params:
            param.requires_grad = True
        adam_optimizer = get_distributed_optimizer_for_non_layer_wise_params(
            config, model_chunks, md_overrides, pg_collection
        )
        for param in (*linear_params, *dim0_sharded_params):
            param.requires_grad = True
        log_single_rank(
            logger,
            logging.INFO,
            'Using LayerWiseDistributedOptimizer for MDDecoupling and DistributedOptimizer '
            'for the remaining params',
        )
        layer_wise_optimizer = (
            LayerWiseDistributedOptimizer(
                optimizers,
                config,
                pg_collection,
                init_state_fn_list=[_md_init_state_fn] * len(optimizers),
                model_chunks=model_chunks,
            )
            if optimizers
            else None
        )
        chained = [
            opt
            for opt in (layer_wise_optimizer, *dim0_sharded_opts, adam_optimizer)
            if opt is not None
        ]
        if len(chained) == 1:
            return chained[0]
        return ChainedOptimizer(chained)

    for param in nonlinear_params:
        param.requires_grad = True

    prev_optimizer = config.optimizer
    config.optimizer = 'adam'
    # TODO: should adam also get the md_decoupling pg_collection passed to it?
    chained_adam = get_megatron_optimizer(
        config,
        model_chunks,
        config_overrides=md_overrides,
        use_gloo_process_groups=use_gloo_process_groups,
    )
    config.optimizer = prev_optimizer

    # Unfreeze everything.
    for param in linear_params:
        param.requires_grad = True

    init_fns = [_md_init_state_fn] + len(chained_adam.chained_optimizers) * [_adam_init_state_fn]
    optimizers += chained_adam.chained_optimizers

    if layer_wise_distributed_optimizer:
        log_single_rank(logger, logging.INFO, 'Using LayerWiseDistributedOptimizer for MDDecoupling')
        if reset_config_bf16:
            config.bf16 = True
        return LayerWiseDistributedOptimizer(
            optimizers,
            config,
            pg_collection,
            init_state_fn_list=init_fns,
            model_chunks=model_chunks,
        )
    return ChainedOptimizer(optimizers)
