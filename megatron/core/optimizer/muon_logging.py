# Copyright (c) 2026, EPFL / Swiss AI Initiative.

"""Distributed TensorBoard/W&B statistics for Muon and Muon-MD parameters.

The module has two logging paths that share batched GPU reductions and
coalesced distributed collectives:

1. Transient tensor logging (:func:`set_muon_norm_logging`,
   :func:`capture_finalized_gradient_norms`,
   :func:`capture_muon_orthogonal_and_scaled_update`,
   :func:`capture_muon_orthogonal_and_scaled_update_blocks`,
   :func:`capture_muon_orthogonal_and_scaled_update_batch`,
   :func:`capture_muon_update_norms`, :func:`capture_muon_update_block_norms`,
   :func:`collect_captured_muon_norms`): captures finalized gradients
   (``rms``, ``frobenius-norm``, ``row-rms/{min,max}``, ``col-rms/{min,max}``),
   raw orthogonalized updates (``rms``, ``frobenius-norm``), and LR-scaled
   final updates (``rms``, ``frobenius-norm``, ``row-rms/{min,max}``,
   ``col-rms/{min,max}``) by parameter family and optionally by global layer.
2. Persistent state logging (:func:`collect_md_gain_stats`,
   :func:`collect_muon_stats`): collects gain distributions, effective-weight
   sparsity, and effective-weight RMS / Frobenius norms.

When both paths run on the same step, :func:`collect_muon_step_stats` fuses
their world-wide all-reduces and host transfers into one batched round.
"""

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from megatron.core.utils import (
    get_pg_rank,
    get_pg_size,
    nvtx_range_pop,
    nvtx_range_push,
)

from .layer_wise_optimizer import LayerWiseDistributedOptimizer

_DYNAMO_LIMITS_RAISED = False
_UNSET = object()

# Memory cap when stacking same-shape 2D tensors for batched GPU reductions.
_STACK_CHUNK_BYTES = 32 * 1024 * 1024


def _raise_dynamo_recompile_limits() -> None:
    """Raise Dynamo recompile limits once before compiled CUDA stats run."""
    global _DYNAMO_LIMITS_RAISED
    if _DYNAMO_LIMITS_RAISED:
        return
    for name, floor in (("recompile_limit", 256), ("accumulated_recompile_limit", 4096)):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, max(getattr(torch._dynamo.config, name), floor))
    _DYNAMO_LIMITS_RAISED = True


_GAIN_AXES = ("row", "col", "flat")
_TENSOR_KINDS = ("gradients", "orthogonal-updates", "updates")
_KIND_GRAD, _KIND_ORTH, _KIND_UPDATE = range(3)

_MATRIX_SQUARE_SUM, _MATRIX_ELEMENT_COUNT, _MATRIX_LOG_SUM, _WEIGHT_SQUARE_SUM, _WEIGHT_ELEMENT_COUNT, _MATRIX_NEAR_ZERO_START = range(6)  # fmt: skip

# Columns of ``totals``: element-weighted effective-gain distribution statistics.
_GAIN_SUM, _GAIN_SQUARE_SUM, _GAIN_ELEMENT_COUNT, _GAIN_SOFTPLUS_COUNT, _GAIN_SATURATED_COUNT, _GAIN_STAT_COUNT = range(6)  # fmt: skip

# Columns of ``matrix_axis_totals``: equal-weighted per-matrix effective RMS.
_MATRIX_RMS_SUM, _MATRIX_COUNT, _MATRIX_AXIS_STAT_COUNT = range(3)

# Fixed columns of ``matrix_totals``; one sparsity-sum column per threshold follows these.
_SCALE_SUM, _PAIR_COUNT, _COMBINED_LOG_SCALE_SUM, _ROW_COL_IMBALANCE_SUM, _SOFTPLUS_PAIR_COUNT, _SPARSITY_MATRIX_COUNT, _PARAM_RMS_SUM, _PARAM_FROBENIUS_SUM, _PARAM_RMS_COUNT, _SPARSITY_SUM_START = range(10)  # fmt: skip

_GAIN_FAMILIES = (
    "router",
    "embedding",
    "output",
    "attention-in",
    "attention-out",
    "expert-in",
    "expert-out",
    "moe-latent-in",
    "moe-latent-out",
    "dense-mlp-in",
    "dense-mlp-out",
    "layernorm",
    "unclassified",
)
_GAIN_FAMILY_INDEX = {name: idx for idx, name in enumerate(_GAIN_FAMILIES)}

# With log_norm_components, every ``layernorm`` gain is also logged under its place in the block.
_NORM_COMPONENTS = (
    "pre-attention",  # token-mixer input norm (attention, KDA, GDN, Mamba), fused or not
    "pre-mlp",  # dense MLP or MoE input norm, fused or not
    "post-attention",  # sandwich norm on the token-mixer output
    "post-mlp",  # sandwich norm on the MLP or MoE output
    "qk",  # q/k norms, MLA q/kv latent norms, indexer k norm
    "mixer-output",  # gated output norm inside KDA, GDN or Mamba, before out_proj
    "final",  # decoder (and MTP block) final norm
    "other",
)
_NORM_COMPONENT_FAMILIES = tuple(f"layernorm-{component}" for component in _NORM_COMPONENTS)
_FUSED_NORM_COMPONENTS = {
    "linear_qkv": "pre-attention",
    "in_proj": "pre-attention",
    "linear_qkv_down_proj": "pre-attention",
    "linear_fc1": "pre-mlp",
    "linear_q_up_proj": "qk",
    "linear_kv_up_proj": "qk",
}
_NORM_MODULE_COMPONENTS = {
    "input_layernorm": "pre-attention",
    "pre_mlp_layernorm": "pre-mlp",
    "post_self_attn_layernorm": "post-attention",
    "post_mlp_layernorm": "post-mlp",
    "q_layernorm": "qk",
    "k_layernorm": "qk",
    "kv_layernorm": "qk",
    "k_norm": "qk",
    "out_norm": "mixer-output",
    "final_layernorm": "final",
    "final_norm": "final",
}


# -----------------------------------------------------------------------------
# Compiled / batched local tensor kernels
# -----------------------------------------------------------------------------


def _matrix_weight_stats(
    matrix_weights: torch.Tensor, threshold_scalars: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count near-zero values and accumulate squared weights for a (B, N) batch."""
    absolute = matrix_weights.abs()
    near_zero_counts = torch.stack(
        [(absolute < threshold).sum(dim=1) for threshold in threshold_scalars], dim=1
    )
    return near_zero_counts, matrix_weights.float().square().sum(dim=1)


@torch.compile(dynamic=True, fullgraph=True)
def _compiled_matrix_weight_stats(
    matrix_weights: torch.Tensor, threshold_scalars: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    return _matrix_weight_stats(matrix_weights, threshold_scalars)


def _softplus_matrix_gain_stats(raw_gains: torch.Tensor) -> torch.Tensor:
    """Compute the two softplus matrix reductions in one pass."""
    effective_gains = torch.nn.functional.softplus(raw_gains.to(torch.float64))
    return torch.stack(
        (effective_gains.square().sum(dim=1), effective_gains.log().sum(dim=1)), dim=1
    )


@torch.compile(dynamic=True, fullgraph=True)
def _compiled_softplus_matrix_gain_stats(raw_gains: torch.Tensor) -> torch.Tensor:
    return _softplus_matrix_gain_stats(raw_gains)


def _local_tensor_norms(matrices: torch.Tensor, need_row_col: bool) -> torch.Tensor:
    """Reduce unsharded (B, R, C) matrices to [frob_sq] or [frob_sq, r_min, r_max, c_min, c_max]."""
    squares = matrices.float().square()
    if not need_row_col:
        return squares.sum(dim=(1, 2), keepdim=False).unsqueeze(1)
    rows, cols = matrices.shape[1], matrices.shape[2]
    row_ss = squares.sum(dim=2)
    col_ss = squares.sum(dim=1)
    frob_sq = row_ss.sum(dim=1)
    row_rms = (row_ss / cols).sqrt()
    col_rms = (col_ss / rows).sqrt()
    return torch.stack(
        (frob_sq, row_rms.amin(dim=1), row_rms.amax(dim=1), col_rms.amin(dim=1), col_rms.amax(dim=1)),
        dim=1,
    )


@torch.compile(dynamic=True, fullgraph=True)
def _compiled_local_tensor_norms(matrices: torch.Tensor, need_row_col: bool) -> torch.Tensor:
    return _local_tensor_norms(matrices, need_row_col)


def _sharded_tensor_ss(
    matrices: torch.Tensor, need_row_col: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (frob_sq, row_ss, col_ss) for TP-sharded (B, R, C) matrices."""
    squares = matrices.float().square()
    empty = squares.new_empty((0,))
    if not need_row_col:
        return squares.sum(dim=(1, 2)), empty, empty
    row_ss = squares.sum(dim=2)
    col_ss = squares.sum(dim=1)
    return row_ss.sum(dim=1), row_ss, col_ss


@torch.compile(dynamic=True, fullgraph=True)
def _compiled_sharded_tensor_ss(
    matrices: torch.Tensor, need_row_col: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _sharded_tensor_ss(matrices, need_row_col)


def _stack_chunk_size(tensor: torch.Tensor) -> int:
    tensor_bytes = max(1, tensor.numel() * tensor.element_size())
    return max(1, min(64, _STACK_CHUNK_BYTES // tensor_bytes))


# -----------------------------------------------------------------------------
# Parameter classification and distributed ownership
# -----------------------------------------------------------------------------


def _gain_log_family(name: str, param: torch.Tensor) -> str:
    """Assign a stable, low-cardinality logging family while the parameter name is available."""
    if param.ndim == 1 and (
        name.endswith("layer_norm_weight")
        or (name.endswith(".weight") and "norm" in name.rpartition(".")[0].lower())
    ):
        return "layernorm"
    if getattr(param, "is_router", False):
        return "router"
    if getattr(param, "is_md_embedding_parameter", False):
        return "embedding"
    if getattr(param, "is_md_output_parameter", False):
        return "output"

    is_out = getattr(param, "is_out_proj", False)
    if "fc1_latent_proj" in name:
        return "moe-latent-in"
    if "fc2_latent_proj" in name:
        return "moe-latent-out"
    if "experts" in name:
        return "expert-out" if is_out or "linear_fc2" in name else "expert-in"
    if "attention" in name:
        return "attention-out" if is_out else "attention-in"
    if ".mlp." in name:
        return "dense-mlp-out" if is_out else "dense-mlp-in"
    return "unclassified"


def _norm_log_component(name: str) -> str:
    """Place a ``layernorm`` gain in the block from its parameter name."""
    module, _, leaf = name.rpartition(".")
    parent, _, owner = module.rpartition(".")
    if leaf == "layer_norm_weight":
        return _FUSED_NORM_COMPONENTS.get(owner, "other")
    if owner == "norm":
        return "mixer-output" if parent.endswith("mixer") else "pre-attention"
    return _NORM_MODULE_COMPONENTS.get(owner, "other")


def _normalize_partition_dim(partition_dim: Optional[int]) -> Optional[int]:
    return partition_dim if partition_dim in (0, 1) else None


def _tp_group_for_param(pg_collection, param: torch.Tensor):
    if pg_collection is None:
        return None
    return (
        getattr(pg_collection, "expt_tp", None)
        if getattr(param, "expert_tp", False)
        else getattr(pg_collection, "tp", None)
    )


def _dp_group_for_param(pg_collection, param: torch.Tensor):
    if pg_collection is None:
        return None
    return (
        getattr(pg_collection, "expt_dp", None)
        if getattr(param, "expert_tp", False)
        else getattr(pg_collection, "dp_cp", None)
    )


def _include_gain_in_global_stats(
    md_optimizer: torch.optim.Optimizer,
    param: torch.Tensor,
    axis: str,
    dp_state_is_sharded: bool,
) -> bool:
    """Return whether this rank owns a unique logical copy of a gain tensor."""
    pg_collection = md_optimizer.pg_collection
    if pg_collection is None:
        return True
    if not dp_state_is_sharded:
        dp_group = _dp_group_for_param(pg_collection, param)
        if dp_group is not None and get_pg_rank(dp_group) != 0:
            return False
    retained_dim = {"row": 0, "col": 1, "flat": None}[axis]
    gain_is_tp_sharded = (
        retained_dim is not None and getattr(param, "partition_dim", None) == retained_dim
    )
    if not gain_is_tp_sharded:
        tp_group = _tp_group_for_param(pg_collection, param)
        if tp_group is not None and get_pg_rank(tp_group) != 0:
            return False
    return True


def _include_param_in_matrix_stats(
    md_optimizer: torch.optim.Optimizer, param: torch.Tensor, dp_state_is_sharded: bool
) -> bool:
    """Select one DP/CP owner while retaining every unique TP/EP matrix shard."""
    if md_optimizer.pg_collection is None or dp_state_is_sharded:
        return True
    dp_group = _dp_group_for_param(md_optimizer.pg_collection, param)
    return dp_group is None or get_pg_rank(dp_group) == 0


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


# -----------------------------------------------------------------------------
# Shared batched world-wide distributed reduction and CPU transfer
# -----------------------------------------------------------------------------


def _reduce_and_transfer(
    sum_tensors: List[torch.Tensor],
    min_tensors: List[torch.Tensor],
    max_tensors: List[torch.Tensor],
    distributed: bool,
) -> tuple[List[List], List[List], List[List]]:
    """Batch global reductions by op, launch asynchronously, and copy once to CPU."""
    groups = (
        (sum_tensors, None),
        (min_tensors, torch.distributed.ReduceOp.MIN),
        (max_tensors, torch.distributed.ReduceOp.MAX),
    )
    packed: List[Optional[torch.Tensor]] = []
    shapes: List[List[tuple[int, ...]]] = []
    sizes: List[List[int]] = []
    works = []

    for tensors, op in groups:
        if not tensors:
            packed.append(None)
            shapes.append([])
            sizes.append([])
            continue
        group_shapes = [tuple(t.shape) for t in tensors]
        group_sizes = [t.numel() for t in tensors]
        flat = (
            tensors[0].reshape(-1)
            if len(tensors) == 1
            else torch.cat([t.reshape(-1) for t in tensors])
        )
        if distributed:
            kwargs: Dict[str, Any] = {"async_op": True}
            if op is not None:
                kwargs["op"] = op
            works.append(torch.distributed.all_reduce(flat, **kwargs))
        packed.append(flat)
        shapes.append(group_shapes)
        sizes.append(group_sizes)

    for work in works:
        work.wait()

    non_empty = [flat for flat in packed if flat is not None]
    if not non_empty:
        return [], [], []

    combined_cpu = non_empty[0].cpu() if len(non_empty) == 1 else torch.cat(non_empty).cpu()
    offset = 0
    results: List[List[List]] = []
    for flat, group_shapes, group_sizes in zip(packed, shapes, sizes):
        if flat is None:
            results.append([])
            continue
        group_out = []
        for shape, numel in zip(group_shapes, group_sizes):
            group_out.append(combined_cpu[offset : offset + numel].view(shape).tolist())
            offset += numel
        results.append(group_out)
    return results[0], results[1], results[2]


# -----------------------------------------------------------------------------
# Transient tensor logging: finalized gradients, orthogonal updates, final updates
# -----------------------------------------------------------------------------


@dataclass
class _TPPendingEntry:
    """Compact per-TP-shard stats awaiting one batched TP all-reduce."""

    kind_scales: tuple[tuple[int, float], ...]
    family_indices: tuple[int, ...]
    layers: tuple[Optional[int], ...]
    partition_dim: int
    local_rows: int
    local_cols: int
    tp_size: int
    frob_sq: torch.Tensor  # (B,) float64
    sharded_ss: Optional[torch.Tensor]  # (B, C) if pdim==0, (B, R) if pdim==1
    unsharded_min: Optional[torch.Tensor]  # (B,) float64
    unsharded_max: Optional[torch.Tensor]  # (B,) float64


@dataclass
class _CompletedBatch:
    """Per-matrix stats ready for bucket accumulation."""

    kind_index: int
    family_indices: tuple[int, ...]
    layers: tuple[Optional[int], ...]
    norms: torch.Tensor  # (B, 2) float64: [rms, frobenius-norm]
    row_col_min: Optional[torch.Tensor] = None  # (B, 2) float64: [row_min, col_min]
    row_col_max: Optional[torch.Tensor] = None  # (B, 2) float64: [row_max, col_max]


class _TensorStatsSession:
    """Per-step capture state for finalized gradients, orthogonal updates, and final updates."""

    def __init__(
        self,
        namespace: str,
        per_layer: bool,
        layer_count: Optional[int],
        pg_collection: Any,
        dp_state_is_sharded: bool,
        sharded_model_param_ids: frozenset[int],
        owned_model_param_ids: frozenset[int],
    ) -> None:
        self.namespace = namespace
        self.per_layer = per_layer
        self.layer_count = layer_count
        self.pg_collection = pg_collection
        self.dp_state_is_sharded = dp_state_is_sharded
        self.sharded_model_param_ids = sharded_model_param_ids
        self.owned_model_param_ids = owned_model_param_ids
        self.completed: List[_CompletedBatch] = []
        self.tp_pending: Dict[Any, List[_TPPendingEntry]] = {}

    def clear_all(self) -> None:
        self.completed.clear()
        self.tp_pending.clear()

    def clear_gradients(self) -> None:
        self.completed = [b for b in self.completed if b.kind_index != _KIND_GRAD]
        for group in list(self.tp_pending):
            kept = [
                e for e in self.tp_pending[group] if all(k != _KIND_GRAD for k, _ in e.kind_scales)
            ]
            if kept:
                self.tp_pending[group] = kept
            else:
                del self.tp_pending[group]

    def param_layer(self, param: torch.Tensor) -> Optional[int]:
        if not self.per_layer:
            return None
        layer = getattr(param, "md_gain_log_layer", None)
        if layer is None:
            return None
        layer = int(layer)
        if layer < 0:
            raise ValueError(f"Muon tensor layer must be non-negative, got {layer}")
        if self.layer_count is not None and layer >= self.layer_count:
            raise ValueError(
                f"Muon tensor layer {layer} is outside configured layer count {self.layer_count}"
            )
        return layer

    def param_family_index(self, param: torch.Tensor) -> int:
        family = getattr(param, "md_gain_log_family", "unclassified")
        return _GAIN_FAMILY_INDEX.get(family, _GAIN_FAMILY_INDEX["unclassified"])

    def should_capture(
        self, param: torch.Tensor, *, is_update: bool, block_partition_dim: Optional[int]
    ) -> bool:
        """Return whether this rank owns a non-duplicate share of this tensor."""
        if not is_update and self.dp_state_is_sharded:
            param_id = id(param)
            if param_id in self.sharded_model_param_ids:
                if param_id not in self.owned_model_param_ids:
                    return False
            else:
                dp_group = _dp_group_for_param(self.pg_collection, param)
                if dp_group is not None and get_pg_rank(dp_group) != 0:
                    return False
        elif not self.dp_state_is_sharded:
            dp_group = _dp_group_for_param(self.pg_collection, param)
            if dp_group is not None and get_pg_rank(dp_group) != 0:
                return False

        # Replicated across TP (param and block both unsharded): capture on TP rank 0 only.
        # Per-head splits (e.g. MLA) have param.partition_dim in (0, 1) with block_partition_dim=None,
        # so each TP rank owns distinct heads and every TP rank captures its local heads.
        param_pdim = _normalize_partition_dim(getattr(param, "partition_dim", None))
        if block_partition_dim is None and param_pdim is None:
            tp_group = _tp_group_for_param(self.pg_collection, param)
            if tp_group is not None and get_pg_size(tp_group) > 1 and get_pg_rank(tp_group) != 0:
                return False
        return True


_ACTIVE_SESSION: Optional[_TensorStatsSession] = None


def _extract_optimizer_ownership(optimizer) -> tuple[Any, bool, frozenset[int], frozenset[int]]:
    if optimizer is None:
        return None, False, frozenset(), frozenset()
    dp_state_is_sharded = isinstance(optimizer, LayerWiseDistributedOptimizer)
    pg_collection = getattr(optimizer, "pg_collection", None)
    if pg_collection is None:
        for wrapped in getattr(optimizer, "chained_optimizers", (optimizer,)):
            pg_collection = getattr(getattr(wrapped, "optimizer", wrapped), "pg_collection", None)
            if pg_collection is not None:
                break
    if not dp_state_is_sharded or pg_collection is None:
        return pg_collection, dp_state_is_sharded, frozenset(), frozenset()

    sharded_ids: set[int] = set()
    owned_ids: set[int] = set()
    for attr, pg_attr in (("dp_cp_params_list", "dp_cp"), ("expt_dp_params_list", "expt_dp")):
        lists = getattr(optimizer, attr, None)
        group = getattr(pg_collection, pg_attr, None)
        if lists is not None and group is not None:
            for sublist in lists:
                sharded_ids.update(id(p) for p in sublist)
            owned_ids.update(id(p) for p in lists[get_pg_rank(group)])
    return pg_collection, dp_state_is_sharded, frozenset(sharded_ids), frozenset(owned_ids)


def is_muon_norm_logging_active(kind: Optional[str] = None) -> bool:
    """Return whether transient Muon tensor logging is armed for the current step."""
    del kind
    return _ACTIVE_SESSION is not None


def reset_muon_norm_logging_attempt() -> None:
    """Clear pending captures on a rerun attempt while keeping logging armed."""
    if _ACTIVE_SESSION is not None:
        _ACTIVE_SESSION.clear_all()


def set_muon_norm_logging(
    enabled: bool,
    per_layer: bool = False,
    layer_count: Optional[int] = None,
    namespace: str = "muon-md",
    optimizer=None,
) -> None:
    """Configure transient Muon tensor logging for the current step and discard stale state."""
    global _ACTIVE_SESSION
    if layer_count is not None and layer_count < 0:
        raise ValueError("Muon gradient logging layer count must be non-negative")
    if not enabled:
        _ACTIVE_SESSION = None
        return

    effective_per_layer = per_layer or (layer_count is not None and layer_count > 0)
    effective_layer_count = layer_count if effective_per_layer else 0
    pg_collection, dp_state_is_sharded, sharded_ids, owned_ids = _extract_optimizer_ownership(
        optimizer
    )
    _ACTIVE_SESSION = _TensorStatsSession(
        namespace=namespace,
        per_layer=effective_per_layer,
        layer_count=effective_layer_count,
        pg_collection=pg_collection,
        dp_state_is_sharded=dp_state_is_sharded,
        sharded_model_param_ids=sharded_ids,
        owned_model_param_ids=owned_ids,
    )


def _emit_completed(
    session: _TensorStatsSession,
    kind_scales: Sequence[tuple[int, float]],
    family_indices: tuple[int, ...],
    layers: tuple[Optional[int], ...],
    frob_sq: torch.Tensor,
    row_col_min: Optional[torch.Tensor],
    row_col_max: Optional[torch.Tensor],
    total_elems: int,
) -> None:
    frob = frob_sq.to(torch.float64).sqrt()
    rms = (frob_sq.to(torch.float64) / total_elems).sqrt()
    base_norms = torch.stack((rms, frob), dim=1)
    for kind_idx, scale in kind_scales:
        want_rc = kind_idx != _KIND_ORTH and row_col_min is not None and row_col_max is not None
        norms = base_norms if scale == 1.0 else base_norms * scale
        rc_min = (row_col_min if scale == 1.0 else row_col_min * scale) if want_rc else None
        rc_max = (row_col_max if scale == 1.0 else row_col_max * scale) if want_rc else None
        session.completed.append(
            _CompletedBatch(
                kind_index=kind_idx,
                family_indices=family_indices,
                layers=layers,
                norms=norms,
                row_col_min=rc_min,
                row_col_max=rc_max,
            )
        )


def _capture_batch_core(
    session: _TensorStatsSession,
    kind_scales: Sequence[tuple[int, float]],
    batch: torch.Tensor,
    family_indices: tuple[int, ...],
    layers: tuple[Optional[int], ...],
    tp_group,
    block_partition_dim: Optional[int],
) -> None:
    """Compute local reductions for a (B, R, C) batch and either complete or enqueue TP sync."""
    assert batch.ndim == 3
    device = batch.device
    batch_size, rows, cols = batch.shape
    tp_size = get_pg_size(tp_group) if tp_group is not None else 1
    tp_sharded = block_partition_dim in (0, 1) and tp_size > 1
    tp_rank = get_pg_rank(tp_group) if tp_sharded else 0

    active: List[tuple[int, float]] = []
    for kind_idx, raw_scale in kind_scales:
        scale = abs(float(raw_scale))
        if scale == 0.0:
            if not tp_sharded or tp_rank == 0:
                zeros = torch.zeros((batch_size, 2), dtype=torch.float64, device=device)
                want_rc = kind_idx != _KIND_ORTH
                session.completed.append(
                    _CompletedBatch(
                        kind_index=kind_idx,
                        family_indices=family_indices,
                        layers=layers,
                        norms=zeros,
                        row_col_min=zeros if want_rc else None,
                        row_col_max=zeros if want_rc else None,
                    )
                )
            continue
        active.append((kind_idx, scale))
    if not active:
        return

    need_row_col = any(kind_idx != _KIND_ORTH for kind_idx, _ in active)
    if not tp_sharded:
        if batch.is_cuda:
            _raise_dynamo_recompile_limits()
            out = _compiled_local_tensor_norms(batch, need_row_col)
        else:
            out = _local_tensor_norms(batch, need_row_col)
        frob_sq = out[:, 0]
        rc_min = torch.stack((out[:, 1], out[:, 3]), dim=1).to(torch.float64) if need_row_col else None
        rc_max = torch.stack((out[:, 2], out[:, 4]), dim=1).to(torch.float64) if need_row_col else None
        _emit_completed(
            session, active, family_indices, layers, frob_sq, rc_min, rc_max, rows * cols
        )
        return

    # TP-sharded matrix: compute compact 1D / scalar sufficient stats for batched TP reduction.
    if batch.is_cuda:
        _raise_dynamo_recompile_limits()
        frob_sq, row_ss, col_ss = _compiled_sharded_tensor_ss(batch, need_row_col)
    else:
        frob_sq, row_ss, col_ss = _sharded_tensor_ss(batch, need_row_col)

    sharded_ss = None
    unsharded_min = None
    unsharded_max = None
    if need_row_col:
        if block_partition_dim == 0:
            # Rows are sharded: each local row is complete across all columns.
            local_row_rms = (row_ss / cols).sqrt().to(torch.float64)
            unsharded_min = local_row_rms.amin(dim=1)
            unsharded_max = local_row_rms.amax(dim=1)
            sharded_ss = col_ss.to(torch.float64)
        else:
            # Columns are sharded: each local column is complete across all rows.
            local_col_rms = (col_ss / rows).sqrt().to(torch.float64)
            unsharded_min = local_col_rms.amin(dim=1)
            unsharded_max = local_col_rms.amax(dim=1)
            sharded_ss = row_ss.to(torch.float64)

    session.tp_pending.setdefault(tp_group, []).append(
        _TPPendingEntry(
            kind_scales=tuple(active),
            family_indices=family_indices,
            layers=layers,
            partition_dim=block_partition_dim,
            local_rows=rows,
            local_cols=cols,
            tp_size=tp_size,
            frob_sq=frob_sq.to(torch.float64),
            sharded_ss=sharded_ss,
            unsharded_min=unsharded_min,
            unsharded_max=unsharded_max,
        )
    )


def _flush_tp_pending(session: _TensorStatsSession) -> None:
    """Execute batched async TP all-reduces (SUM, and MIN/MAX when needed) per TP group."""
    if not session.tp_pending:
        return

    pending_ops = []
    for tp_group, entries in session.tp_pending.items():
        sum_parts = []
        min_parts = []
        max_parts = []
        for e in entries:
            sum_parts.append(e.frob_sq.reshape(-1))
            if e.sharded_ss is not None:
                sum_parts.append(e.sharded_ss.reshape(-1))
            if e.unsharded_min is not None:
                min_parts.append(e.unsharded_min.reshape(-1))
                max_parts.append(e.unsharded_max.reshape(-1))

        sum_buf = sum_parts[0] if len(sum_parts) == 1 else torch.cat(sum_parts)
        works = [torch.distributed.all_reduce(sum_buf, group=tp_group, async_op=True)]
        min_buf = None
        max_buf = None
        if min_parts:
            min_buf = min_parts[0] if len(min_parts) == 1 else torch.cat(min_parts)
            max_buf = max_parts[0] if len(max_parts) == 1 else torch.cat(max_parts)
            works.append(
                torch.distributed.all_reduce(
                    min_buf, op=torch.distributed.ReduceOp.MIN, group=tp_group, async_op=True
                )
            )
            works.append(
                torch.distributed.all_reduce(
                    max_buf, op=torch.distributed.ReduceOp.MAX, group=tp_group, async_op=True
                )
            )
        pending_ops.append((tp_group, entries, sum_buf, min_buf, max_buf, works))

    for tp_group, entries, sum_buf, min_buf, max_buf, works in pending_ops:
        for work in works:
            work.wait()
        if get_pg_rank(tp_group) != 0:
            continue

        sum_off = 0
        mm_off = 0
        for e in entries:
            b = len(e.family_indices)
            frob_sq = sum_buf[sum_off : sum_off + b]
            sum_off += b

            global_rows = e.local_rows * e.tp_size if e.partition_dim == 0 else e.local_rows
            global_cols = e.local_cols * e.tp_size if e.partition_dim == 1 else e.local_cols

            rc_min = None
            rc_max = None
            if e.sharded_ss is not None:
                ss_numel = e.sharded_ss.numel()
                sharded_ss = sum_buf[sum_off : sum_off + ss_numel].view_as(e.sharded_ss)
                sum_off += ss_numel
                u_min = min_buf[mm_off : mm_off + b]
                u_max = max_buf[mm_off : mm_off + b]
                mm_off += b
                if e.partition_dim == 0:
                    col_rms = (sharded_ss / global_rows).sqrt()
                    rc_min = torch.stack((u_min, col_rms.amin(dim=1)), dim=1)
                    rc_max = torch.stack((u_max, col_rms.amax(dim=1)), dim=1)
                else:
                    row_rms = (sharded_ss / global_cols).sqrt()
                    rc_min = torch.stack((row_rms.amin(dim=1), u_min), dim=1)
                    rc_max = torch.stack((row_rms.amax(dim=1), u_max), dim=1)

            _emit_completed(
                session,
                e.kind_scales,
                e.family_indices,
                e.layers,
                frob_sq,
                rc_min,
                rc_max,
                global_rows * global_cols,
            )

    session.tp_pending.clear()


def _resolve_update_target(
    session: _TensorStatsSession, param: torch.Tensor, block_partition_dim
) -> Optional[tuple[int, Optional[int], Any, Optional[int]]]:
    pdim = (
        _normalize_partition_dim(getattr(param, "partition_dim", None))
        if block_partition_dim is _UNSET
        else _normalize_partition_dim(block_partition_dim)
    )
    if not session.should_capture(param, is_update=True, block_partition_dim=pdim):
        return None
    return (
        session.param_family_index(param),
        session.param_layer(param),
        _tp_group_for_param(session.pg_collection, param),
        pdim,
    )


def _capture_2d_chunks(
    session: _TensorStatsSession,
    kind_scales: Sequence[tuple[int, float]],
    tensors: Sequence[torch.Tensor],
    family_idx: int,
    layer: Optional[int],
    tp_group,
    pdim: Optional[int],
) -> None:
    chunk_size = _stack_chunk_size(tensors[0])
    for start in range(0, len(tensors), chunk_size):
        chunk = tensors[start : start + chunk_size]
        batch = chunk[0].unsqueeze(0) if len(chunk) == 1 else torch.stack(chunk, dim=0)
        count = batch.size(0)
        _capture_batch_core(
            session, kind_scales, batch, (family_idx,) * count, (layer,) * count, tp_group, pdim
        )


def _kind_to_index(kind: str) -> int:
    if kind == "gradients":
        return _KIND_GRAD
    if kind == "orthogonal-updates":
        return _KIND_ORTH
    if kind == "updates":
        return _KIND_UPDATE
    raise ValueError(f"Unknown Muon tensor logging kind: {kind!r}")


@torch.no_grad()
def capture_finalized_gradient_norms(model: List[torch.nn.Module]) -> None:
    """Capture finalized model gradients before optimizer processing."""
    session = _ACTIVE_SESSION
    if session is None:
        return
    session.clear_gradients()

    grouped_2d: Dict[tuple, List[tuple[torch.Tensor, int, Optional[int]]]] = {}
    for model_chunk in model:
        for param in model_chunk.parameters():
            if getattr(param, "md_gain_log_family", None) is None:
                continue
            grad = getattr(param, "main_grad", None)
            if grad is None:
                grad = param.grad
            if grad is None or grad.ndim not in (2, 3):
                continue
            pdim = _normalize_partition_dim(getattr(param, "partition_dim", None))
            if not session.should_capture(param, is_update=False, block_partition_dim=pdim):
                continue
            family_idx = session.param_family_index(param)
            layer = session.param_layer(param)
            tp_group = _tp_group_for_param(session.pg_collection, param)
            detached = grad.detach()
            if detached.ndim == 3:
                count = detached.size(0)
                _capture_batch_core(
                    session,
                    ((_KIND_GRAD, 1.0),),
                    detached,
                    (family_idx,) * count,
                    (layer,) * count,
                    tp_group,
                    pdim,
                )
            else:
                key = (detached.device, detached.dtype, tuple(detached.shape), tp_group, pdim)
                grouped_2d.setdefault(key, []).append((detached, family_idx, layer))

    for (_, _, _, tp_group, pdim), items in grouped_2d.items():
        chunk_size = _stack_chunk_size(items[0][0])
        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            batch = (
                chunk[0][0].unsqueeze(0)
                if len(chunk) == 1
                else torch.stack([t for t, _, _ in chunk], dim=0)
            )
            _capture_batch_core(
                session,
                ((_KIND_GRAD, 1.0),),
                batch,
                tuple(fam for _, fam, _ in chunk),
                tuple(layer for _, _, layer in chunk),
                tp_group,
                pdim,
            )


@torch.no_grad()
def capture_muon_update_norms(
    param: torch.Tensor,
    update: torch.Tensor,
    lr: float,
    kind: str = "updates",
    block_partition_dim=_UNSET,
) -> None:
    """Capture one 2D or 3D optimizer update tensor."""
    session = _ACTIVE_SESSION
    if session is None or update.ndim not in (2, 3):
        return
    target = _resolve_update_target(session, param, block_partition_dim)
    if target is None:
        return
    family_idx, layer, tp_group, pdim = target
    detached = update.detach()
    batch = detached.unsqueeze(0) if detached.ndim == 2 else detached
    count = batch.size(0)
    _capture_batch_core(
        session,
        ((_kind_to_index(kind), lr),),
        batch,
        (family_idx,) * count,
        (layer,) * count,
        tp_group,
        pdim,
    )


@torch.no_grad()
def capture_muon_update_block_norms(
    param: torch.Tensor,
    updates: Sequence[torch.Tensor],
    lr: float,
    kind: str = "updates",
    block_partition_dim=_UNSET,
) -> None:
    """Capture logical update blocks without merging them, batching equal-shaped blocks."""
    session = _ACTIVE_SESSION
    if session is None or not updates:
        return
    target = _resolve_update_target(session, param, block_partition_dim)
    if target is None:
        return
    family_idx, layer, tp_group, pdim = target
    kind_scales = ((_kind_to_index(kind), lr),)

    grouped_2d: Dict[tuple, List[torch.Tensor]] = {}
    for update in updates:
        if update.ndim not in (2, 3):
            continue
        detached = update.detach()
        if detached.ndim == 3:
            count = detached.size(0)
            _capture_batch_core(
                session, kind_scales, detached, (family_idx,) * count, (layer,) * count, tp_group, pdim
            )
        else:
            key = (detached.device, detached.dtype, tuple(detached.shape))
            grouped_2d.setdefault(key, []).append(detached)

    for tensors in grouped_2d.values():
        _capture_2d_chunks(session, kind_scales, tensors, family_idx, layer, tp_group, pdim)


@torch.no_grad()
def capture_muon_orthogonal_and_scaled_update(
    param: torch.Tensor,
    orth: torch.Tensor,
    update_scale: float,
    block_partition_dim=_UNSET,
) -> None:
    """Capture raw orthogonal update and scalar-scaled final update in one pass."""
    session = _ACTIVE_SESSION
    if session is None or orth.ndim not in (2, 3):
        return
    target = _resolve_update_target(session, param, block_partition_dim)
    if target is None:
        return
    family_idx, layer, tp_group, pdim = target
    detached = orth.detach()
    batch = detached.unsqueeze(0) if detached.ndim == 2 else detached
    count = batch.size(0)
    _capture_batch_core(
        session,
        ((_KIND_ORTH, 1.0), (_KIND_UPDATE, update_scale)),
        batch,
        (family_idx,) * count,
        (layer,) * count,
        tp_group,
        pdim,
    )


@torch.no_grad()
def capture_muon_orthogonal_and_scaled_update_blocks(
    param: torch.Tensor,
    orth_blocks: Sequence[torch.Tensor],
    update_scales: Sequence[float],
    block_partition_dim=_UNSET,
) -> None:
    """Capture multiple logical orthogonal/final update pairs, batched by (shape, scale)."""
    session = _ACTIVE_SESSION
    if session is None or not orth_blocks:
        return
    target = _resolve_update_target(session, param, block_partition_dim)
    if target is None:
        return
    family_idx, layer, tp_group, pdim = target

    grouped: Dict[tuple, List[torch.Tensor]] = {}
    for orth, update_scale in zip(orth_blocks, update_scales):
        if orth.ndim != 2:
            capture_muon_orthogonal_and_scaled_update(
                param, orth, update_scale, block_partition_dim=pdim
            )
            continue
        detached = orth.detach()
        key = (detached.device, detached.dtype, tuple(detached.shape), abs(float(update_scale)))
        grouped.setdefault(key, []).append(detached)

    for (_, _, _, scale_key), tensors in grouped.items():
        _capture_2d_chunks(
            session,
            ((_KIND_ORTH, 1.0), (_KIND_UPDATE, scale_key)),
            tensors,
            family_idx,
            layer,
            tp_group,
            pdim,
        )


@torch.no_grad()
def capture_muon_orthogonal_and_scaled_update_batch(
    params: Sequence[torch.Tensor],
    orth_batch: torch.Tensor,
    update_scale: float,
) -> None:
    """Capture a pre-stacked (B, R, C) unsharded batch of orthogonal and final updates in one pass."""
    session = _ACTIVE_SESSION
    if session is None or orth_batch.ndim != 3 or not params:
        return

    keep = [
        idx
        for idx, param in enumerate(params)
        if session.should_capture(param, is_update=True, block_partition_dim=None)
    ]
    if not keep:
        return

    detached = orth_batch.detach()
    if len(keep) == len(params):
        selected_params = params
        selected_batch = detached
    else:
        selected_params = [params[idx] for idx in keep]
        selected_batch = detached.index_select(
            0, torch.tensor(keep, dtype=torch.long, device=detached.device)
        )

    _capture_batch_core(
        session,
        ((_KIND_ORTH, 1.0), (_KIND_UPDATE, update_scale)),
        selected_batch,
        tuple(session.param_family_index(param) for param in selected_params),
        tuple(session.param_layer(param) for param in selected_params),
        tp_group=None,
        block_partition_dim=None,
    )


def _prepare_captured_tensor_reductions(
    distributed: bool,
) -> tuple[
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    Callable[[List[List], List[List], List[List]], Dict[str, float]],
]:
    """Finalize TP reductions and build global accumulation buffers for captured tensor stats."""
    global _ACTIVE_SESSION
    session = _ACTIVE_SESSION
    _ACTIVE_SESSION = None
    if session is None:
        return [], [], [], lambda _s, _mn, _mx: {}

    _flush_tp_pending(session)
    if not session.completed and not distributed:
        return [], [], [], lambda _s, _mn, _mx: {}

    device = session.completed[0].norms.device if session.completed else _default_device()
    layer_count = 0
    if session.per_layer:
        if session.layer_count is not None:
            layer_count = session.layer_count
        else:
            layer_count = max(
                (layer + 1 for b in session.completed for layer in b.layers if layer is not None),
                default=0,
            )
            if distributed:
                layer_count_tensor = torch.tensor(layer_count, dtype=torch.int64, device=device)
                torch.distributed.all_reduce(
                    layer_count_tensor, op=torch.distributed.ReduceOp.MAX
                )
                layer_count = int(layer_count_tensor.item())

    num_kinds = len(_TENSOR_KINDS)
    num_families = len(_GAIN_FAMILIES)
    scope_count = layer_count + 1
    stride_scope = num_kinds * num_families
    bucket_count = scope_count * stride_scope

    # totals: [rms_sum, frob_sum, count]; minima/maxima: [row_rms, col_rms]
    totals = torch.zeros((bucket_count, 3), dtype=torch.float64, device=device)
    minima = torch.full((bucket_count, 2), float("inf"), dtype=torch.float64, device=device)
    maxima = torch.full((bucket_count, 2), float("-inf"), dtype=torch.float64, device=device)

    if session.completed:
        norms_all = torch.cat([b.norms for b in session.completed], dim=0)
        norm_rows = torch.cat(
            (norms_all, torch.ones((norms_all.size(0), 1), dtype=torch.float64, device=device)),
            dim=1,
        )
        global_idx: List[int] = []
        layered_rows: List[int] = []
        layered_idx: List[int] = []
        rc_indices: List[int] = []
        rc_min_parts: List[torch.Tensor] = []
        rc_max_parts: List[torch.Tensor] = []

        cursor = 0
        for batch in session.completed:
            kind_off = batch.kind_index * num_families
            has_rc = batch.row_col_min is not None and batch.row_col_max is not None
            batch_global_idx = [kind_off + fam for fam in batch.family_indices]
            global_idx.extend(batch_global_idx)
            if has_rc:
                rc_indices.extend(batch_global_idx)
                rc_min_parts.append(batch.row_col_min)
                rc_max_parts.append(batch.row_col_max)

            batch_layer_rows: List[int] = []
            batch_layer_idx: List[int] = []
            for local_i, (gb, layer) in enumerate(zip(batch_global_idx, batch.layers)):
                if layer is not None and 0 <= layer < layer_count:
                    lb = (layer + 1) * stride_scope + gb
                    layered_rows.append(cursor + local_i)
                    layered_idx.append(lb)
                    if has_rc:
                        batch_layer_rows.append(local_i)
                        batch_layer_idx.append(lb)
            if batch_layer_rows:
                row_t = torch.tensor(batch_layer_rows, dtype=torch.long, device=device)
                rc_indices.extend(batch_layer_idx)
                rc_min_parts.append(batch.row_col_min[row_t])
                rc_max_parts.append(batch.row_col_max[row_t])
            cursor += len(batch.family_indices)

        entry_idx = torch.tensor(global_idx, dtype=torch.long, device=device)
        if layered_rows:
            row_t = torch.tensor(layered_rows, dtype=torch.long, device=device)
            entry_idx = torch.cat((entry_idx, torch.tensor(layered_idx, dtype=torch.long, device=device)))
            norm_rows = torch.cat((norm_rows, norm_rows[row_t]), dim=0)
        totals.index_add_(0, entry_idx, norm_rows)

        if rc_min_parts:
            rc_idx_t = torch.tensor(rc_indices, dtype=torch.long, device=device)[:, None].expand(-1, 2)
            minima.scatter_reduce_(0, rc_idx_t, torch.cat(rc_min_parts, dim=0), reduce="amin")
            maxima.scatter_reduce_(0, rc_idx_t, torch.cat(rc_max_parts, dim=0), reduce="amax")

    def format_stats(
        sum_lists: List[List], min_lists: List[List], max_lists: List[List]
    ) -> Dict[str, float]:
        totals_cpu, minima_cpu, maxima_cpu = sum_lists[0], min_lists[0], max_lists[0]
        stats: Dict[str, float] = {}
        for scope in range(scope_count):
            scope_prefix = (
                session.namespace if scope == 0 else f"{session.namespace}/layers/{scope - 1}"
            )
            scope_base = scope * stride_scope
            for kind_idx, kind_name in enumerate(_TENSOR_KINDS):
                kind_base = scope_base + kind_idx * num_families
                for fam_idx, family in enumerate(_GAIN_FAMILIES):
                    bucket = kind_base + fam_idx
                    rms_sum, frob_sum, count = totals_cpu[bucket]
                    if not count:
                        continue
                    prefix = f"{scope_prefix}/{kind_name}/{family}"
                    stats[f"{prefix}/rms"] = rms_sum / count
                    stats[f"{prefix}/frobenius-norm"] = frob_sum / count
                    if kind_idx != _KIND_ORTH and minima_cpu[bucket][0] != float("inf"):
                        stats[f"{prefix}/row-rms/min"] = minima_cpu[bucket][0]
                        stats[f"{prefix}/col-rms/min"] = minima_cpu[bucket][1]
                        stats[f"{prefix}/row-rms/max"] = maxima_cpu[bucket][0]
                        stats[f"{prefix}/col-rms/max"] = maxima_cpu[bucket][1]
        return stats

    return [totals], [minima], [maxima], format_stats


@torch.no_grad()
def collect_captured_muon_norms() -> Dict[str, float]:
    """Aggregate captured gradient and update statistics globally and optionally by layer."""
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    nvtx_range_push("muon/logging/captured-tensors")
    sum_bufs, min_bufs, max_bufs, formatter = _prepare_captured_tensor_reductions(distributed)
    if not sum_bufs:
        nvtx_range_pop("muon/logging/captured-tensors")
        return {}
    sum_lists, min_lists, max_lists = _reduce_and_transfer(
        sum_bufs, min_bufs, max_bufs, distributed
    )
    stats = formatter(sum_lists, min_lists, max_lists)
    nvtx_range_pop("muon/logging/captured-tensors")
    return stats


# -----------------------------------------------------------------------------
# Persistent gain, effective-weight sparsity, and parameter-norm logging
# -----------------------------------------------------------------------------


def _accumulate_reduced_matrix_batch(
    reduced: torch.Tensor,
    metadata,
    matrix_axis_totals: torch.Tensor,
    matrix_totals: torch.Tensor,
    sparsity_thresholds: tuple[float, ...],
    log_gains: bool,
    log_param_rms: bool,
) -> None:
    """Compute per-matrix metrics after TP has reconstructed each gain axis."""
    family_indices = torch.tensor(
        [family for family, _, count, _ in metadata for _ in range(count)],
        dtype=torch.long,
        device=reduced.device,
    )
    expanded_layers = [
        (-1 if layer is None else layer) for _, layer, count, _ in metadata for _ in range(count)
    ]
    layers = torch.tensor(expanded_layers, dtype=torch.long, device=reduced.device)
    softplus = torch.tensor(
        [enabled for _, _, count, enabled in metadata for _ in range(count)],
        dtype=torch.bool,
        device=reduced.device,
    )
    layer_positions = torch.tensor(
        [
            position
            for position, layer in enumerate(expanded_layers)
            if 0 <= layer and layer + 1 < matrix_axis_totals.size(0)
        ],
        dtype=torch.long,
        device=reduced.device,
    )

    gain_counts = reduced[:, :, _MATRIX_ELEMENT_COUNT]
    axis_valid = gain_counts > 0
    matrix_rms = torch.sqrt(reduced[:, :, _MATRIX_SQUARE_SUM] / gain_counts.clamp_min(1))
    if log_gains:
        buckets = family_indices[:, None] * len(_GAIN_AXES) + torch.arange(
            len(_GAIN_AXES), device=reduced.device
        )
        axis_indices = buckets.flatten()
        axis_values = torch.stack((matrix_rms, axis_valid.to(matrix_rms.dtype)), dim=2).view(-1, 2)
        if layer_positions.numel():
            layer_buckets = buckets.index_select(0, layer_positions)
            layer_scopes = layers.index_select(0, layer_positions) + 1
            axis_indices = torch.cat(
                (
                    axis_indices,
                    (layer_scopes[:, None] * matrix_axis_totals.size(1) + layer_buckets).flatten(),
                )
            )
            layer_matrix_rms = matrix_rms.index_select(0, layer_positions)
            layer_axis_valid = axis_valid.index_select(0, layer_positions)
            axis_values = torch.cat(
                (
                    axis_values,
                    torch.stack(
                        (layer_matrix_rms, layer_axis_valid.to(matrix_rms.dtype)), dim=2
                    ).view(-1, 2),
                )
            )
        matrix_axis_totals.view(-1, _MATRIX_AXIS_STAT_COUNT).index_add_(
            0, axis_indices, axis_values
        )

    matrix_values = torch.zeros(
        (reduced.size(0), matrix_totals.size(2)),
        dtype=matrix_totals.dtype,
        device=matrix_totals.device,
    )
    weight_element_count = reduced[:, 0, _WEIGHT_ELEMENT_COUNT]
    weight_valid = weight_element_count > 0
    if sparsity_thresholds:
        matrix_values[:, _SPARSITY_MATRIX_COUNT] = weight_valid
        matrix_values[:, _SPARSITY_SUM_START:] = reduced[
            :, 0, _MATRIX_NEAR_ZERO_START:
        ] / weight_element_count[:, None].clamp_min(1)

    if log_param_rms:
        weight_square_sum = reduced[:, 0, _WEIGHT_SQUARE_SUM]
        matrix_values[:, _PARAM_RMS_SUM] = torch.sqrt(
            weight_square_sum / weight_element_count.clamp_min(1)
        )
        matrix_values[:, _PARAM_FROBENIUS_SUM] = torch.sqrt(weight_square_sum)
        matrix_values[:, _PARAM_RMS_COUNT] = weight_valid

    if log_gains:
        row, col = reduced[:, :2].unbind(dim=1)
        row_rms, col_rms = matrix_rms[:, :2].unbind(dim=1)
        row_col_valid = row[:, _MATRIX_ELEMENT_COUNT].gt(0) & col[:, _MATRIX_ELEMENT_COUNT].gt(0)
        matrix_values[:, _SCALE_SUM] = torch.where(row_col_valid, row_rms * col_rms, 0)
        matrix_values[:, _PAIR_COUNT] = row_col_valid

        softplus_pair = row_col_valid & softplus
        row_mean_log = row[:, _MATRIX_LOG_SUM] / row[:, _MATRIX_ELEMENT_COUNT].clamp_min(1)
        col_mean_log = col[:, _MATRIX_LOG_SUM] / col[:, _MATRIX_ELEMENT_COUNT].clamp_min(1)
        matrix_values[:, _COMBINED_LOG_SCALE_SUM] = torch.where(
            softplus_pair, row_mean_log + col_mean_log, 0
        )
        matrix_values[:, _ROW_COL_IMBALANCE_SUM] = torch.where(
            softplus_pair, row_mean_log - col_mean_log, 0
        )
        matrix_values[:, _SOFTPLUS_PAIR_COUNT] = softplus_pair

    matrix_indices = family_indices
    if layer_positions.numel():
        matrix_indices = torch.cat(
            (
                matrix_indices,
                (layers.index_select(0, layer_positions) + 1) * matrix_totals.size(1)
                + family_indices.index_select(0, layer_positions),
            )
        )
        matrix_values = torch.cat((matrix_values, matrix_values.index_select(0, layer_positions)))
    matrix_totals.view(-1, matrix_totals.size(2)).index_add_(0, matrix_indices, matrix_values)


def _accumulate_md_matrix_stats(
    md_optimizers: List[torch.optim.Optimizer],
    dp_state_is_sharded: bool,
    family_indices: Dict[str, int],
    matrix_axis_totals: torch.Tensor,
    matrix_totals: torch.Tensor,
    sparsity_thresholds: tuple[float, ...],
    log_gains: bool,
    log_param_rms: bool,
) -> None:
    """Build matrix-level sufficient statistics with batched weight/gain kernels and TP sync."""
    need_weights = bool(sparsity_thresholds) or log_param_rms
    matrix_stat_count = _MATRIX_NEAR_ZERO_START + len(sparsity_thresholds)
    group_counts: Dict[Any, int] = {}
    group_device: Dict[Any, torch.device] = {}
    group_meta: Dict[Any, List[tuple[int, Optional[int], int, bool]]] = {}
    weight_buckets: Dict[tuple, List[tuple[Any, int, int, torch.Tensor]]] = {}
    gain_buckets: Dict[tuple, List[tuple[Any, int, int, int, torch.Tensor]]] = {}

    for md_optimizer in md_optimizers:
        is_softplus = getattr(md_optimizer, "gain_parametrization", "direct") == "softplus"
        for param, state in md_optimizer.state.items():
            if not _include_param_in_matrix_stats(md_optimizer, param, dp_state_is_sharded):
                continue
            present_axes = [axis for axis in _GAIN_AXES if f"{axis}_gain" in state]
            if not (log_gains and present_axes) and not need_weights:
                continue

            tp_group = _tp_group_for_param(md_optimizer.pg_collection, param)
            tp_rank = get_pg_rank(tp_group) if tp_group is not None else 0
            matrix_count = param.size(0) if param.ndim == 3 else 1
            row_start = group_counts.get(tp_group, 0)
            group_counts[tp_group] = row_start + matrix_count
            group_device.setdefault(tp_group, param.device)

            family = getattr(param, "md_gain_log_family", "unclassified")
            group_meta.setdefault(tp_group, []).append(
                (
                    family_indices.get(family, family_indices["unclassified"]),
                    getattr(param, "md_gain_log_layer", None),
                    matrix_count,
                    is_softplus,
                )
            )

            partition_dim = _normalize_partition_dim(getattr(param, "partition_dim", None))
            if need_weights and (partition_dim in (0, 1) or tp_rank == 0):
                matrix_weights = param.detach().reshape(matrix_count, -1)
                w_key = (matrix_weights.device, matrix_weights.dtype, matrix_weights.size(1))
                weight_buckets.setdefault(w_key, []).append(
                    (tp_group, row_start, matrix_count, matrix_weights)
                )

            if log_gains:
                for axis_index, axis in enumerate(_GAIN_AXES):
                    raw_gain = state.get(f"{axis}_gain")
                    if raw_gain is None:
                        continue
                    retained_dim = {"row": 0, "col": 1, "flat": None}[axis]
                    gain_is_tp_sharded = (
                        retained_dim is not None and partition_dim == retained_dim
                    )
                    if not gain_is_tp_sharded and tp_rank != 0:
                        continue
                    raw_matrix_gains = (
                        raw_gain.detach().reshape(matrix_count, -1)
                        if param.ndim == 3
                        else raw_gain.detach().reshape(1, -1)
                    )
                    g_key = (
                        raw_matrix_gains.device,
                        raw_matrix_gains.dtype,
                        raw_matrix_gains.size(1),
                        is_softplus,
                    )
                    gain_buckets.setdefault(g_key, []).append(
                        (tp_group, row_start, matrix_count, axis_index, raw_matrix_gains)
                    )

    if not group_counts:
        return

    group_buffers = {
        tp_group: torch.zeros(
            (total_rows, len(_GAIN_AXES), matrix_stat_count),
            dtype=torch.float64,
            device=group_device[tp_group],
        )
        for tp_group, total_rows in group_counts.items()
    }
    threshold_cache: Dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    for (device, dtype, cols), items in weight_buckets.items():
        if sparsity_thresholds:
            t_key = (device, dtype)
            threshold_scalars = threshold_cache.get(t_key)
            if threshold_scalars is None:
                dtype_info = torch.finfo(dtype)
                smallest_positive = dtype_info.tiny * dtype_info.eps
                threshold_scalars = tuple(
                    torch.tensor(max(t, smallest_positive), dtype=dtype, device=device)
                    for t in sparsity_thresholds
                )
                threshold_cache[t_key] = threshold_scalars
            if device.type == "cuda":
                _raise_dynamo_recompile_limits()
            weight_stats_fn = (
                _compiled_matrix_weight_stats if device.type == "cuda" else _matrix_weight_stats
            )
        else:
            threshold_scalars = ()
            weight_stats_fn = None

        row_bytes = max(1, cols * torch.empty((), dtype=dtype).element_size())
        max_rows = max(1, _STACK_CHUNK_BYTES // row_bytes)
        idx = 0
        while idx < len(items):
            chunk_items = []
            chunk_rows = 0
            while idx < len(items):
                next_rows = items[idx][2]
                if chunk_items and chunk_rows + next_rows > max_rows:
                    break
                chunk_items.append(items[idx])
                chunk_rows += next_rows
                idx += 1

            stacked = (
                chunk_items[0][3]
                if len(chunk_items) == 1
                else torch.cat([entry[3] for entry in chunk_items], dim=0)
            )
            if sparsity_thresholds:
                near_zero_counts, weight_square_sum = weight_stats_fn(stacked, threshold_scalars)
            else:
                near_zero_counts = None
                weight_square_sum = torch.linalg.vector_norm(
                    stacked, dim=1, dtype=torch.float32
                ).square()

            offset = 0
            for tp_group, row_start, count, _ in chunk_items:
                buf = group_buffers[tp_group]
                end = row_start + count
                if near_zero_counts is not None:
                    buf[row_start:end, 0, _MATRIX_NEAR_ZERO_START:] = near_zero_counts[
                        offset : offset + count
                    ]
                buf[row_start:end, 0, _WEIGHT_SQUARE_SUM] = weight_square_sum[
                    offset : offset + count
                ]
                buf[row_start:end, 0, _WEIGHT_ELEMENT_COUNT] = cols
                offset += count

    for (device, dtype, cols, is_softplus), items in gain_buckets.items():
        if is_softplus and device.type == "cuda":
            _raise_dynamo_recompile_limits()
        stacked = (
            items[0][4] if len(items) == 1 else torch.cat([entry[4] for entry in items], dim=0)
        )
        if is_softplus:
            gain_fn = (
                _compiled_softplus_matrix_gain_stats
                if device.type == "cuda"
                else _softplus_matrix_gain_stats
            )
            gain_out = gain_fn(stacked)
            sq_sums, log_sums = gain_out[:, 0], gain_out[:, 1]
        else:
            sq_sums, log_sums = stacked.to(torch.float64).square().sum(dim=1), None

        offset = 0
        for tp_group, row_start, count, axis_index, _ in items:
            buf = group_buffers[tp_group]
            end = row_start + count
            buf[row_start:end, axis_index, _MATRIX_SQUARE_SUM] = sq_sums[offset : offset + count]
            if log_sums is not None:
                buf[row_start:end, axis_index, _MATRIX_LOG_SUM] = log_sums[offset : offset + count]
            buf[row_start:end, axis_index, _MATRIX_ELEMENT_COUNT] = cols
            offset += count

    pending = []
    for tp_group, reduced in group_buffers.items():
        work = None
        if tp_group is not None and get_pg_size(tp_group) > 1:
            work = torch.distributed.all_reduce(reduced, group=tp_group, async_op=True)
        pending.append((tp_group, reduced, group_meta[tp_group], work))

    for tp_group, reduced, metadata, work in pending:
        if work is not None:
            work.wait()
        if tp_group is not None and get_pg_rank(tp_group) != 0:
            continue
        _accumulate_reduced_matrix_batch(
            reduced,
            metadata,
            matrix_axis_totals,
            matrix_totals,
            sparsity_thresholds,
            log_gains,
            log_param_rms,
        )


def _append_md_gain_stats(
    stats: Dict[str, float],
    totals: Optional[List],
    minima: Optional[List],
    maxima: Optional[List],
    matrix_axis_totals: Optional[List],
    matrix_totals: List,
    sparsity_thresholds: tuple[float, ...],
    prefix: str = "muon-md",
    abs_minima: Optional[List] = None,
    near_zero_thresholds: tuple[float, ...] = (),
    families: tuple[str, ...] = _GAIN_FAMILIES,
) -> None:
    """Turn reduced sufficient statistics into final scalar metric values."""
    for family_index, family in enumerate(families):
        if totals is not None:
            for axis_index, axis in enumerate(_GAIN_AXES):
                bucket = family_index * len(_GAIN_AXES) + axis_index
                total, sum_square, count, softplus_count, saturated_count = totals[bucket][
                    :_GAIN_STAT_COUNT
                ]
                if count == 0:
                    continue
                gain_prefix = f"{prefix}/gains/{family}/{axis}"
                stats[f"{gain_prefix}/mean"] = total / count
                stats[f"{gain_prefix}/rms"] = math.sqrt(sum_square / count)
                matrix_rms_sum, matrix_count = matrix_axis_totals[bucket]
                stats[f"{gain_prefix}/effective-rms"] = matrix_rms_sum / matrix_count
                stats[f"{gain_prefix}/min"] = minima[bucket]
                stats[f"{gain_prefix}/max"] = maxima[bucket]
                if softplus_count:
                    stats[f"{gain_prefix}/saturated-fraction"] = saturated_count / softplus_count
                if abs_minima is not None:
                    stats[f"{gain_prefix}/abs-min"] = abs_minima[bucket]
                if near_zero_thresholds:
                    for threshold_index, threshold in enumerate(near_zero_thresholds):
                        below = totals[bucket][_GAIN_STAT_COUNT + threshold_index]
                        stats[f"{gain_prefix}/count-abs-below-{threshold}"] = below
                        stats[f"{gain_prefix}/fraction-abs-below-{threshold}"] = below / count

        row = matrix_totals[family_index]
        scale_sum, pair_count, combined_sum, imbalance_sum, softplus_pair_count = row[
            :_SPARSITY_MATRIX_COUNT
        ]
        if pair_count:
            stats[f"{prefix}/gain-field/{family}/rms"] = scale_sum / pair_count
        if softplus_pair_count:
            stats[f"{prefix}/gauge/{family}/combined-log-scale"] = (
                combined_sum / softplus_pair_count
            )
            stats[f"{prefix}/gauge/{family}/row-col-imbalance"] = (
                imbalance_sum / softplus_pair_count
            )
        sparsity_matrix_count = row[_SPARSITY_MATRIX_COUNT]
        if sparsity_matrix_count:
            for threshold_index, threshold in enumerate(sparsity_thresholds):
                sparsity_sum = row[_SPARSITY_SUM_START + threshold_index]
                stats[f"{prefix}/sparsity/{family}/fraction-below-{threshold}"] = (
                    sparsity_sum / sparsity_matrix_count
                )
        param_rms_count = row[_PARAM_RMS_COUNT]
        if param_rms_count:
            stats[f"{prefix}/params/{family}/rms"] = row[_PARAM_RMS_SUM] / param_rms_count
            stats[f"{prefix}/params/{family}/frobenius-norm"] = (
                row[_PARAM_FROBENIUS_SUM] / param_rms_count
            )


def _prepare_persistent_state_reductions(
    optimizer,
    optimizer_class,
    namespace: str,
    per_layer: bool,
    sparsity_thresholds,
    log_gains: bool,
    log_sparsity: bool,
    log_param_rms: bool,
    gain_near_zero_thresholds=(),
    log_norm_components: bool = False,
    log_gain_abs_min: bool = False,
    distributed: bool = False,
) -> tuple[
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    Callable[[List[List], List[List], List[List]], Dict[str, float]],
]:
    if not log_gains and not log_sparsity and not log_param_rms:
        return [], [], [], lambda _s, _mn, _mx: {}
    sparsity_thresholds = (
        tuple(dict.fromkeys(float(value) for value in sparsity_thresholds)) if log_sparsity else ()
    )
    if log_sparsity and (
        not sparsity_thresholds
        or any(not math.isfinite(value) or value <= 0 for value in sparsity_thresholds)
    ):
        raise ValueError(f"{namespace} sparsity thresholds must be finite positive values")
    near_zero_thresholds = (
        tuple(dict.fromkeys(float(value) for value in gain_near_zero_thresholds or ()))
        if log_gains
        else ()
    )
    if any(not math.isfinite(value) or value <= 0 for value in near_zero_thresholds):
        raise ValueError(f"{namespace} gain near-zero thresholds must be finite positive values")
    log_abs_min = log_gains and (log_gain_abs_min or bool(near_zero_thresholds))

    wrapped_optimizers = getattr(optimizer, "chained_optimizers", (optimizer,))
    inner_optimizers = [getattr(wrapped, "optimizer", wrapped) for wrapped in wrapped_optimizers]
    md_optimizers = [
        wrapped for wrapped in inner_optimizers if isinstance(wrapped, optimizer_class)
    ]
    layernorm_params = [
        param
        for inner_optimizer in inner_optimizers
        for group in inner_optimizer.param_groups
        for param in group["params"]
        if log_gains and getattr(param, "md_gain_log_family", None) == "layernorm"
    ]
    logged_params = [
        param for md_optimizer in md_optimizers for param in md_optimizer.state
    ] + layernorm_params

    dp_state_is_sharded = isinstance(optimizer, LayerWiseDistributedOptimizer)
    if not md_optimizers and not distributed:
        return [], [], [], lambda _s, _mn, _mx: {}

    families = _GAIN_FAMILIES + (
        _NORM_COMPONENT_FAMILIES if log_gains and log_norm_components else ()
    )
    bucket_count = len(families) * len(_GAIN_AXES)
    device = logged_params[0].device if logged_params else _default_device()

    layer_count = 0
    if per_layer:
        layer_count = max(
            (getattr(param, "md_gain_log_layer", -1) + 1 for param in logged_params), default=0
        )
        if distributed:
            layer_count_tensor = torch.tensor(layer_count, dtype=torch.int64, device=device)
            torch.distributed.all_reduce(layer_count_tensor, op=torch.distributed.ReduceOp.MAX)
            layer_count = int(layer_count_tensor.item())
    scope_count = layer_count + 1

    totals = (
        torch.zeros(
            (scope_count, bucket_count, _GAIN_STAT_COUNT + len(near_zero_thresholds)),
            dtype=torch.float64,
            device=device,
        )
        if log_gains
        else None
    )
    minima = (
        torch.full((scope_count, bucket_count), float("inf"), dtype=torch.float64, device=device)
        if log_gains
        else None
    )
    maxima = torch.full_like(minima, float("-inf")) if log_gains else None
    abs_minima = torch.full_like(minima, float("inf")) if log_abs_min else None
    matrix_axis_totals = torch.zeros(
        (scope_count, bucket_count, _MATRIX_AXIS_STAT_COUNT), dtype=torch.float64, device=device
    )
    matrix_totals = torch.zeros(
        (scope_count, len(families), _SPARSITY_SUM_START + len(sparsity_thresholds)),
        dtype=torch.float64,
        device=device,
    )

    family_indices = {name: index for index, name in enumerate(families)}
    nvtx_range_push(f"{namespace}/logging/matrix-statistics")
    _accumulate_md_matrix_stats(
        md_optimizers,
        dp_state_is_sharded,
        family_indices,
        matrix_axis_totals,
        matrix_totals,
        sparsity_thresholds,
        log_gains,
        log_param_rms,
    )
    nvtx_range_pop(f"{namespace}/logging/matrix-statistics")

    nvtx_range_push(f"{namespace}/logging/gain-statistics")
    gain_entries = []
    if log_gains:
        for md_optimizer in md_optimizers:
            is_softplus = getattr(md_optimizer, "gain_parametrization", "direct") == "softplus"
            for param, state in md_optimizer.state.items():
                family = getattr(param, "md_gain_log_family", "unclassified")
                family_index = family_indices.get(family, family_indices["unclassified"])
                for axis_index, axis in enumerate(_GAIN_AXES):
                    raw_gain = state.get(f"{axis}_gain")
                    if raw_gain is None or not _include_gain_in_global_stats(
                        md_optimizer, param, axis, dp_state_is_sharded
                    ):
                        continue
                    bucket = family_index * len(_GAIN_AXES) + axis_index
                    layer = getattr(param, "md_gain_log_layer", None)
                    layer_scope = layer + 1 if per_layer and layer is not None else None
                    gain_entries.append((raw_gain, bucket, layer_scope, is_softplus))

        if md_optimizers:
            flat_axis = _GAIN_AXES.index("flat")
            layernorm_bucket = family_indices["layernorm"] * len(_GAIN_AXES) + flat_axis
            for param in layernorm_params:
                if not _include_gain_in_global_stats(
                    md_optimizers[0], param, "flat", dp_state_is_sharded
                ):
                    continue
                effective_gain = param.detach() + getattr(param, "md_layernorm_gain_offset", 0.0)
                layer = getattr(param, "md_gain_log_layer", None)
                layer_scope = layer + 1 if per_layer and layer is not None else None
                rms = effective_gain.to(torch.float64).square().mean().sqrt()
                buckets = [layernorm_bucket]
                if log_norm_components:
                    component_family = family_indices.get(
                        f"layernorm-{getattr(param, 'md_norm_log_component', 'other')}",
                        family_indices["layernorm-other"],
                    )
                    buckets.append(component_family * len(_GAIN_AXES) + flat_axis)
                for bucket in buckets:
                    gain_entries.append((effective_gain, bucket, layer_scope, False))
                    matrix_axis_totals[0, bucket, _MATRIX_RMS_SUM] += rms
                    matrix_axis_totals[0, bucket, _MATRIX_COUNT] += 1
                    if layer_scope is not None:
                        matrix_axis_totals[layer_scope, bucket, _MATRIX_RMS_SUM] += rms
                        matrix_axis_totals[layer_scope, bucket, _MATRIX_COUNT] += 1

    if gain_entries:
        entry_counts = torch.tensor(
            [entry[0].numel() for entry in gain_entries], dtype=torch.long, device=device
        )
        raw_values = torch.cat([entry[0].detach().flatten() for entry in gain_entries]).to(
            torch.float64
        )
        entry_ids = torch.repeat_interleave(
            torch.arange(len(gain_entries), device=device), entry_counts
        )
        softplus_values = torch.tensor(
            [entry[3] for entry in gain_entries], dtype=torch.bool, device=device
        )[entry_ids]
        effective_gain = torch.where(
            softplus_values, torch.nn.functional.softplus(raw_values), raw_values
        )
        saturated = softplus_values & raw_values.lt(math.log(1e-2 / (1 - 1e-2)))
        gain_values = torch.stack(
            (
                torch.segment_reduce(effective_gain, "sum", lengths=entry_counts),
                torch.segment_reduce(effective_gain.square(), "sum", lengths=entry_counts),
                entry_counts.to(torch.float64),
                torch.segment_reduce(
                    softplus_values.to(torch.float64), "sum", lengths=entry_counts
                ),
                torch.segment_reduce(saturated.to(torch.float64), "sum", lengths=entry_counts),
                *(
                    torch.segment_reduce(
                        effective_gain.abs().lt(threshold).to(torch.float64),
                        "sum",
                        lengths=entry_counts,
                    )
                    for threshold in near_zero_thresholds
                ),
            ),
            dim=1,
        )
        gain_minima = torch.segment_reduce(effective_gain, "min", lengths=entry_counts)
        gain_maxima = torch.segment_reduce(effective_gain, "max", lengths=entry_counts)
        gain_abs_minima = (
            torch.segment_reduce(effective_gain.abs(), "min", lengths=entry_counts)
            if log_abs_min
            else None
        )
        entry_buckets = torch.tensor(
            [entry[1] for entry in gain_entries], dtype=torch.long, device=device
        )
        flat_totals = totals.view(-1, totals.shape[-1])
        flat_minima = minima.view(-1)
        flat_maxima = maxima.view(-1)
        flat_totals.index_add_(0, entry_buckets, gain_values)
        flat_minima.scatter_reduce_(0, entry_buckets, gain_minima, reduce="amin")
        flat_maxima.scatter_reduce_(0, entry_buckets, gain_maxima, reduce="amax")
        if log_abs_min:
            abs_minima.view(-1).scatter_reduce_(0, entry_buckets, gain_abs_minima, reduce="amin")

        layer_entries_list = [i for i, entry in enumerate(gain_entries) if entry[2] is not None]
        if layer_entries_list:
            layer_entries = torch.tensor(layer_entries_list, dtype=torch.long, device=device)
            layer_indices = torch.tensor(
                [gain_entries[i][2] * bucket_count + gain_entries[i][1] for i in layer_entries_list],
                dtype=torch.long,
                device=device,
            )
            flat_totals.index_add_(0, layer_indices, gain_values[layer_entries])
            flat_minima.scatter_reduce_(0, layer_indices, gain_minima[layer_entries], reduce="amin")
            flat_maxima.scatter_reduce_(0, layer_indices, gain_maxima[layer_entries], reduce="amax")
            if log_abs_min:
                abs_minima.view(-1).scatter_reduce_(
                    0, layer_indices, gain_abs_minima[layer_entries], reduce="amin"
                )
    nvtx_range_pop(f"{namespace}/logging/gain-statistics")

    sum_bufs = [matrix_totals]
    min_bufs: List[torch.Tensor] = []
    max_bufs: List[torch.Tensor] = []
    if log_gains:
        sum_bufs.extend((totals, matrix_axis_totals))
        min_bufs.append(minima)
        if log_abs_min:
            min_bufs.append(abs_minima)
        max_bufs.append(maxima)

    def format_stats(
        sum_lists: List[List], min_lists: List[List], max_lists: List[List]
    ) -> Dict[str, float]:
        matrix_totals_cpu = sum_lists[0]
        totals_cpu = sum_lists[1] if log_gains else None
        matrix_axis_cpu = sum_lists[2] if log_gains else None
        minima_cpu = min_lists[0] if log_gains else None
        abs_minima_cpu = min_lists[1] if log_abs_min else None
        maxima_cpu = max_lists[0] if log_gains else None

        stats: Dict[str, float] = {}
        for scope in range(scope_count):
            prefix = namespace if scope == 0 else f"{namespace}/layers/{scope - 1}"
            _append_md_gain_stats(
                stats,
                totals_cpu[scope] if totals_cpu is not None else None,
                minima_cpu[scope] if minima_cpu is not None else None,
                maxima_cpu[scope] if maxima_cpu is not None else None,
                matrix_axis_cpu[scope] if matrix_axis_cpu is not None else None,
                matrix_totals_cpu[scope],
                sparsity_thresholds,
                prefix=prefix,
                abs_minima=abs_minima_cpu[scope] if abs_minima_cpu is not None else None,
                near_zero_thresholds=near_zero_thresholds,
                families=families,
            )
        return stats

    return sum_bufs, min_bufs, max_bufs, format_stats


# -----------------------------------------------------------------------------
# Public collectors
# -----------------------------------------------------------------------------


def collect_md_gain_stats(
    optimizer,
    per_layer: bool = False,
    sparsity_thresholds=(1e-20, 1e-10, 1e-30),
    log_gains: bool = True,
    log_sparsity: bool = True,
    log_param_rms: bool = True,
    gain_near_zero_thresholds=(),
    log_norm_components: bool = False,
    log_gain_abs_min: bool = False,
) -> Dict[str, float]:
    """Collect global and optionally per-layer Muon-MD statistics."""
    from .md_decoupling import MDDecoupling

    return _collect_muon_stats(
        optimizer,
        MDDecoupling,
        "muon-md",
        per_layer,
        sparsity_thresholds,
        log_gains,
        log_sparsity,
        log_param_rms,
        gain_near_zero_thresholds,
        log_norm_components,
        log_gain_abs_min,
    )


def collect_muon_stats(
    optimizer,
    per_layer: bool = False,
    sparsity_thresholds=(1e-20, 1e-10, 1e-30),
    log_gains: bool = True,
    log_sparsity: bool = True,
    log_param_rms: bool = True,
    gain_near_zero_thresholds=(),
    log_norm_components: bool = False,
    log_gain_abs_min: bool = False,
) -> Dict[str, float]:
    """Collect standard Muon LayerNorm gain and weight statistics."""
    from .muon import TensorParallelMuon

    return _collect_muon_stats(
        optimizer,
        TensorParallelMuon,
        "muon",
        per_layer,
        sparsity_thresholds,
        log_gains,
        log_sparsity,
        log_param_rms,
        gain_near_zero_thresholds,
        log_norm_components,
        log_gain_abs_min,
    )


@torch.no_grad()
def _collect_muon_stats(
    optimizer,
    optimizer_class,
    namespace: str,
    per_layer: bool,
    sparsity_thresholds,
    log_gains: bool,
    log_sparsity: bool,
    log_param_rms: bool,
    gain_near_zero_thresholds=(),
    log_norm_components: bool = False,
    log_gain_abs_min: bool = False,
) -> Dict[str, float]:
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    nvtx_range_push(f"{namespace}/logging")
    sum_bufs, min_bufs, max_bufs, formatter = _prepare_persistent_state_reductions(
        optimizer,
        optimizer_class,
        namespace,
        per_layer,
        sparsity_thresholds,
        log_gains,
        log_sparsity,
        log_param_rms,
        gain_near_zero_thresholds=gain_near_zero_thresholds,
        log_norm_components=log_norm_components,
        log_gain_abs_min=log_gain_abs_min,
        distributed=distributed,
    )
    if not sum_bufs and not min_bufs and not max_bufs:
        nvtx_range_pop(f"{namespace}/logging")
        return {}
    nvtx_range_push(f"{namespace}/logging/global-reductions")
    sum_lists, min_lists, max_lists = _reduce_and_transfer(
        sum_bufs, min_bufs, max_bufs, distributed
    )
    nvtx_range_pop(f"{namespace}/logging/global-reductions")
    nvtx_range_push(f"{namespace}/logging/format-statistics")
    stats = formatter(sum_lists, min_lists, max_lists)
    nvtx_range_pop(f"{namespace}/logging/format-statistics")
    nvtx_range_pop(f"{namespace}/logging")
    return stats


@torch.no_grad()
def collect_muon_step_stats(
    optimizer,
    namespace: str = "muon-md",
    per_layer: bool = False,
    sparsity_thresholds=(1e-20, 1e-10, 1e-30),
    log_gains: bool = False,
    log_sparsity: bool = False,
    log_param_rms: bool = False,
    log_grad_norms: bool = False,
    gain_near_zero_thresholds=(),
    log_norm_components: bool = False,
    log_gain_abs_min: bool = False,
) -> Dict[str, float]:
    """Collect captured tensor stats and persistent state stats in one batched reduction round."""
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    nvtx_range_push(f"{namespace}/logging")

    cap_sums: List[torch.Tensor] = []
    cap_mins: List[torch.Tensor] = []
    cap_maxs: List[torch.Tensor] = []
    cap_formatter = None
    if log_grad_norms:
        cap_sums, cap_mins, cap_maxs, cap_formatter = _prepare_captured_tensor_reductions(
            distributed
        )
    elif _ACTIVE_SESSION is not None:
        set_muon_norm_logging(False)

    pers_sums: List[torch.Tensor] = []
    pers_mins: List[torch.Tensor] = []
    pers_maxs: List[torch.Tensor] = []
    pers_formatter = None
    if log_gains or log_sparsity or log_param_rms:
        if namespace == "muon-md":
            from .md_decoupling import MDDecoupling as optimizer_class
        else:
            from .muon import TensorParallelMuon as optimizer_class
        pers_sums, pers_mins, pers_maxs, pers_formatter = _prepare_persistent_state_reductions(
            optimizer,
            optimizer_class,
            namespace,
            per_layer,
            sparsity_thresholds,
            log_gains,
            log_sparsity,
            log_param_rms,
            gain_near_zero_thresholds=gain_near_zero_thresholds,
            log_norm_components=log_norm_components,
            log_gain_abs_min=log_gain_abs_min,
            distributed=distributed,
        )

    all_sums = cap_sums + pers_sums
    all_mins = cap_mins + pers_mins
    all_maxs = cap_maxs + pers_maxs
    if not all_sums and not all_mins and not all_maxs:
        nvtx_range_pop(f"{namespace}/logging")
        return {}

    nvtx_range_push(f"{namespace}/logging/global-reductions")
    sum_lists, min_lists, max_lists = _reduce_and_transfer(
        all_sums, all_mins, all_maxs, distributed
    )
    nvtx_range_pop(f"{namespace}/logging/global-reductions")

    nvtx_range_push(f"{namespace}/logging/format-statistics")
    stats: Dict[str, float] = {}
    if cap_formatter is not None and cap_sums:
        stats.update(
            cap_formatter(
                sum_lists[: len(cap_sums)],
                min_lists[: len(cap_mins)],
                max_lists[: len(cap_maxs)],
            )
        )
    if pers_formatter is not None and pers_sums:
        stats.update(
            pers_formatter(
                sum_lists[len(cap_sums) :],
                min_lists[len(cap_mins) :],
                max_lists[len(cap_maxs) :],
            )
        )
    nvtx_range_pop(f"{namespace}/logging/format-statistics")
    nvtx_range_pop(f"{namespace}/logging")
    return stats
