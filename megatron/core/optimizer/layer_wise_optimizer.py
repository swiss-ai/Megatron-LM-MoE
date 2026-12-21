# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject, ShardedStateDict
from megatron.core.distributed.param_and_grad_buffer import (
    _compute_default_per_buffer_param_layout,
    group_params_for_buffers,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import deprecated, get_pg_rank, get_pg_size, log_single_rank

from .clip_grads import count_zeros_fp32, get_grad_norm_fp32
from .optimizer import (
    ChainedOptimizer,
    Float16OptimizerWithFloat16Params,
    FP32Optimizer,
    MegatronOptimizer,
)
from .optimizer_config import OptimizerConfig
from .param_layout import (
    FullParamLayout,
    PerBufferParamLayout,
    bucket_end_divisor,
    pad_param_start,
    pad_to_divisor,
)

logger = logging.getLogger(__name__)

LAYER_WISE_PARAM_LAYOUTS = ("padded", "compact")


def is_managed_by_layer_wise_optimizer(param: torch.nn.Parameter) -> bool:
    """Whether a parameter is managed by :class:`LayerWiseDistributedOptimizer`.

    Returns True for the 2D matrix-like weight parameters that Muon orthogonalizes
    via Newton-Schulz, and False for parameters routed to Muon's scalar fallback:
    explicit ``use_muon=False`` exclusions, embeddings, and non-matrix parameters.

    This DDP-buffer ownership rule must match Muon's parameter-group routing.
    """
    if not getattr(param, 'use_muon', True):
        return False
    if not param.dim() == 2:
        return False
    if getattr(param, 'is_embedding_or_output_parameter', False):
        return False
    return True


def _bucket_is_managed_by_layer_wise_optimizer(bucket, default_for_untagged: bool = True) -> bool:
    """Whether a DDP bucket belongs to a LayerWise-managed buffer.

    Buckets are built from params that share a :class:`BufferKey`, so checking
    the first param's tag is sufficient. ``default_for_untagged`` controls the
    legacy (no-tagging) case: callers asking "is this mine?" from the LayerWise
    side pass ``True`` (legacy LayerWise owns everything); callers asking from
    the DistOpt side pass ``False`` (legacy DistOpt also owns everything, so
    untagged buckets are *not* LayerWise-managed).
    """
    if not bucket.params_list:
        return False
    param = bucket.params_list[0]
    if not hasattr(param, 'is_managed_by_layer_wise_optimizer'):
        return default_for_untagged
    return param.is_managed_by_layer_wise_optimizer


def tag_params_for_buffer_routing(
    model_chunks,
    is_managed: Optional[Callable[[torch.nn.Parameter], bool]] = None,
    is_dim0_sharded: Optional[Callable[[torch.nn.Parameter], bool]] = None,
    *,
    data_parallel_world_size: Optional[int] = None,
    expert_data_parallel_world_size: Optional[int] = None,
    ddp_config=None,
) -> None:
    """Tag every requires-grad param with ``is_managed_by_layer_wise_optimizer`` and
    ``dim0_sharded``.

    Run this once on the un-DDP-wrapped model chunks before
    :class:`DistributedDataParallel` constructs its grad/param buffers — the
    grouping function ``group_params_for_buffers`` reads these attributes to
    decide which buffer each param lands in (LayerWise shard-aligned buffer,
    dim0-sharded DistOpt buffer, or standard byte-level DistOpt buffer).

    Args:
        model_chunks: un-DDP-wrapped model chunks.
        is_managed: LayerWise ownership rule. Defaults to
            :func:`is_managed_by_layer_wise_optimizer` (Muon's routing).
        is_dim0_sharded: Optional predicate for 2-D/3-D params routed to a dim0-sharded
            :class:`DistributedOptimizer` instead of LayerWise (takes precedence
            over ``is_managed``; params matching both fall back to LayerWise when they
            have too few dim-0 slices for their DP group).
        data_parallel_world_size: Optional DP world size used to check whether params
            matching both predicates fit dim-0 sharding.
        expert_data_parallel_world_size: Optional expert DP world size (defaults to
            ``data_parallel_world_size``).
        ddp_config: Optional :class:`DistributedDataParallelConfig` forwarded to
            :meth:`DistributedOptimizer.can_dim0_shard_param`.
    """
    if is_managed is None:
        is_managed = is_managed_by_layer_wise_optimizer
    from .distrib_optimizer import DistributedOptimizer

    fallbacks: Dict[Tuple[Tuple[int, ...], int], List[str]] = {}
    for model_chunk in model_chunks:
        expert_3d_groups: Dict[Tuple, Tuple[int, List[Tuple[str, torch.nn.Parameter]]]] = {}
        for name, param in model_chunk.named_parameters():
            if not param.requires_grad:
                continue
            wants_dim0 = bool(is_dim0_sharded(param)) if is_dim0_sharded is not None else False
            wants_managed = bool(is_managed(param))
            dp_size = (
                expert_data_parallel_world_size
                if not getattr(param, 'allreduce', True)
                and expert_data_parallel_world_size is not None
                else data_parallel_world_size
            )
            if (
                wants_dim0
                and wants_managed
                and dp_size is not None
                and param.ndim == 3
                and getattr(param, 'merged_offload_expert', False)
            ):
                buf_key = (
                    param.dtype,
                    getattr(param, 'allreduce', True),
                    getattr(param, 'is_cpu_offloaded', False),
                    getattr(param, 'use_cpu_offloaded_mgrad', False),
                )
                expert_3d_groups.setdefault(buf_key, (dp_size, []))[1].append((name, param))
                continue

            if wants_dim0 and wants_managed and dp_size is not None:
                dim0_sharded = DistributedOptimizer.can_dim0_shard_param(param, dp_size, ddp_config)
                if not dim0_sharded:
                    fallbacks.setdefault((tuple(param.shape), dp_size), []).append(name)
            else:
                dim0_sharded = wants_dim0
            param.is_managed_by_layer_wise_optimizer = False if dim0_sharded else wants_managed
            param.dim0_sharded = dim0_sharded

        for dp_size, named_params in expert_3d_groups.values():
            group_fits = DistributedOptimizer.can_dim0_shard_params(
                [p for _, p in named_params], dp_size, ddp_config
            )
            for name, param in named_params:
                dim0_sharded = (
                    True
                    if group_fits
                    else DistributedOptimizer.can_dim0_shard_param(param, dp_size, ddp_config)
                )
                param.dim0_sharded = dim0_sharded
                param.is_managed_by_layer_wise_optimizer = not dim0_sharded
                if not dim0_sharded:
                    fallbacks.setdefault((tuple(param.shape), dp_size), []).append(name)

    for (shape, dp_size), names in fallbacks.items():
        log_single_rank(
            logger,
            logging.WARNING,
            f"dim0_sharded fallback to whole-tensor LayerWiseDistributedOptimizer for "
            f"{len(names)} param(s) (e.g. {names[0]!r}, shape={shape}, dp_size={dp_size}): "
            f"can't form equal-sized whole-slice shards with >= 1 slice per DP rank "
            f"(required to avoid NCCL deadlocks on cross-DP collectives for split 2-D matrices).",
        )


class LayerWiseDistributedOptimizer(ChainedOptimizer):
    """Layer-wise distributed optimizer for Megatron-core models.

    Experimental distributed optimizer wrapper that distributes weight to DP ranks by layer.
    Implemented as ChainedOptimizer to support multiple optimizers (e.g. muon + adamW)
    When using, keep all megatron distributed-optimizer related options OFF.

    How LayerWiseDistributedOptimizer work:
    1. weights are splited into lists and each rank only keep its shard in its optimizer
    2. Megatron DDP handle allreduce grad, note that each rank have full model and grad
    3. optimizer is already modified so only param belong to this DP rank is updated
    4. grad_norm and zero counting will reduce metrics globally in step function
    5. Do regular update with chained optimizers, modified optimizer only update shard
    6. allgather updated params to every rank
    """

    @staticmethod
    def _shard_divisor(data_parallel_world_size: int, ddp_config) -> int:
        """Per-shard alignment divisor.

        Guarantees that ``dp_size * shard_size`` satisfies bucket-end alignment
        and that every shard start is 64-element aligned (required by
        :func:`pad_param_start`).
        """
        dp_size = data_parallel_world_size
        bucket_divisor = bucket_end_divisor(dp_size, ddp_config.pad_buckets_for_high_nccl_busbw)
        return math.lcm(64, bucket_divisor // dp_size)

    @staticmethod
    def _compute_per_buffer_param_layout(
        params: List[torch.nn.Parameter],
        bucket_size: Optional[int],
        data_parallel_world_size: int,
        ddp_config,
        param_indices: Optional[List[int]] = None,
    ) -> 'PerBufferParamLayout':
        """Compute parameter layout with shard-aligned buckets via LPT bin-packing.

        Assigns parameters to ``dp_size`` shards within each bucket so that no
        parameter is split across a shard boundary, while keeping each bucket
        confined to a contiguous range in backprop order.

        **Algorithm** (operates in reverse model / backprop order):

        1. Walk parameters in backprop order, accumulating them into a chunk.
           A shared (tied) embedding triggers an immediate finalisation
           followed by an isolated bucket for that embedding alone.
        2. When the chunk's total numel reaches ``bucket_size`` (or all
           params have been consumed), bin-pack the chunk into ``dp_size``
           shards: sort by estimated Newton-Schulz compute cost descending and
           assign each param to the shard with the smallest accumulated compute
           load, subject to a per-bucket numel cap that bounds shard-imbalance
           padding. Compute loads persist across buckets so expensive
           (GTP-sharded) matrices spread over the whole buffer instead of
           clustering inside each bucket.
        3. Pad each shard to ``max(shard_cursors)`` aligned to
           :meth:`_shard_divisor`, then emit the bucket.

        Each bucket therefore spans a contiguous backprop range so that
        ``overlap_grad_reduce`` can dispatch the bucket's reduce-scatter as
        soon as the bucket's backward segment finishes — preserving the
        original DDP overlap semantics.  Greedy bin-packing keeps shards close
        to balanced; for uniform transformer blocks where ``params_per_layer
        * num_layers`` is a multiple of ``dp_size`` the packing is perfect.

        Args:
            params: Parameters in model-definition (forward) order.
            bucket_size: Approximate elements per bucket (``None`` → single bucket).
            data_parallel_world_size: Size of the data-parallel group.
            ddp_config: :class:`DistributedDataParallelConfig`.
            param_indices: Optional per-param dtype indices (passed through).

        Returns:
            :class:`PerBufferParamLayout` with shard-aligned buckets.
        """
        dp_size = data_parallel_world_size
        shard_divisor = LayerWiseDistributedOptimizer._shard_divisor(dp_size, ddp_config)

        total_param_numel = sum(p.data.nelement() for p in params)

        param_index_map: Dict[torch.nn.Parameter, Tuple[int, int, int]] = {}
        bucket_indices: List[Tuple[int, int]] = []
        per_bucket_numel_unpadded: List[int] = []
        buffer_cursor = 0
        bucket_id = 0
        shard_imbalance_padding_numel = 0

        # Persistent compute loads across buckets so LPT spreads expensive
        # (GTP-sharded) params evenly instead of clustering them per bucket.
        shard_compute_loads = [0] * dp_size

        def _ns_compute_cost(param):
            """Estimate Newton-Schulz compute cost for a parameter.

            Newton-Schulz only runs on matrices, so anything that is not 2D falls
            back to its element count. For a 2D param the cost is
            ~ max(M,N) * min(M,N)^2, the dominant term in the orthogonalization;
            GTP-sharded params reconstruct the full post-AllGather shape first
            (GTP always shards along dim 0).
            """
            if param.dim() != 2:
                return param.data.nelement()
            m, n = param.data.shape
            if getattr(param, 'is_gtp_weight_remat', False):
                m = m * getattr(param, 'gtp_remat_size', 1)
            big, small = max(m, n), min(m, n)
            return big * small * small

        def _emit_bucket(
            chunk_params: List[torch.nn.Parameter], shared_embedding: bool = False
        ) -> None:
            """Bin-pack *chunk_params* into ``dp_size`` shards and emit a bucket.

            With ``shared_embedding=True``, the chunk must contain a single
            parameter; it goes into shard 0 with same-size padding in
            shards 1..dp_size-1 so the embedding fits entirely within one
            shard (needed for the cross-stage tied-embedding all-reduce).
            """
            nonlocal buffer_cursor, bucket_id, shard_imbalance_padding_numel
            if not chunk_params:
                return

            shard_assignments: List[List[Tuple[Optional[torch.nn.Parameter], int]]] = [
                [] for _ in range(dp_size)
            ]
            shard_cursors = [0] * dp_size

            if shared_embedding:
                assert len(chunk_params) == 1
                param = chunk_params[0]
                numel = param.data.nelement()
                shard_assignments[0].append((param, numel))
                shard_cursors[0] = numel
                for shard_id in range(1, dp_size):
                    shard_assignments[shard_id].append((None, numel))
                    shard_cursors[shard_id] = numel
            else:
                # Compute-balanced LPT: sort by Newton-Schulz compute cost
                # (accounts for full post-AllGather shape under GTP), assign to
                # the shard with least accumulated compute load. Compute loads
                # persist across buckets; numel cursors reset per bucket.
                # A per-bucket numel cap prevents excessive padding.
                # The within-shard order is sorted-by-compute-cost, not backprop;
                # that is fine because all params in the chunk share the same
                # bucket_id, so DDP's backprop-order iteration still sees
                # monotonic bucket_ids across the chunk boundary.
                _NUMEL_EPSILON = 0.3
                total_chunk_numel = sum(p.data.nelement() for p in chunk_params)
                max_shard_numel = total_chunk_numel / dp_size * (1 + _NUMEL_EPSILON)
                for param in sorted(chunk_params, key=lambda p: -_ns_compute_cost(p)):
                    numel = param.data.nelement()
                    candidates = [
                        s
                        for s in range(dp_size)
                        if pad_param_start(shard_cursors[s]) + numel <= max_shard_numel
                    ]
                    if candidates:
                        min_shard = min(candidates, key=lambda s: shard_compute_loads[s])
                    else:
                        min_shard = min(range(dp_size), key=lambda s: shard_cursors[s])
                    placement = pad_param_start(shard_cursors[min_shard])
                    shard_assignments[min_shard].append((param, numel))
                    shard_cursors[min_shard] = placement + numel
                    shard_compute_loads[min_shard] += _ns_compute_cost(param)

            padded_shard_size = pad_to_divisor(max(shard_cursors), shard_divisor)
            # The shard is the fullest bin, so one outsized param forces every shard to
            # its size however well the rest pack. Log the largest to tell those apart.
            sizes = sorted((p.data.nelement() for p in chunk_params if p is not None), reverse=True)
            log_single_rank(
                logger,
                logging.INFO,
                f"Layerwise bucket {bucket_id}: shard={padded_shard_size} x dp={dp_size}, "
                f"real={sum(sizes)}, largest={sizes[:3]}",
            )
            bucket_start_index = buffer_cursor
            for shard_id in range(dp_size):
                shard_start_index = bucket_start_index + shard_id * padded_shard_size
                cursor = shard_start_index
                for p, numel in shard_assignments[shard_id]:
                    cursor = pad_param_start(cursor)
                    if p is not None:
                        param_index_map[p] = (cursor, cursor + numel, bucket_id)
                    cursor += numel
                shard_imbalance_padding_numel += padded_shard_size - shard_cursors[shard_id]
            bucket_end_index = bucket_start_index + dp_size * padded_shard_size
            bucket_indices.append((bucket_start_index, bucket_end_index))
            per_bucket_numel_unpadded.append(sum(p.data.nelement() for p in chunk_params))
            buffer_cursor = bucket_end_index
            bucket_id += 1

        # Each chunk spans a contiguous backprop range. Bucket ids therefore
        # increase monotonically when ``_ParamAndGradBuffer.__init__`` iterates
        # params in backprop order, satisfying its ``bucket_id == cur + 1``
        # invariant.
        #
        # Padding floor: the on-buffer bucket size is ``dp_size *
        # max_shard_cursor``, which is at least ``dp_size * chunk_max_param``
        # because some shard must hold that param whole. ``bucket_size`` is a
        # soft *minimum*: once it is reached we keep absorbing params as long
        # as each one fits into the existing shard padding (i.e., without
        # growing ``dp_size * max_shard_cursor``), and only close the bucket
        # when the next param would otherwise enlarge it. This fills shard
        # padding with real params instead of emitting padded-out buckets.
        # When the params pack evenly across ``dp_size`` shards the overhead
        # is zero. ``int(dp_size * chunk_max_param * PADDING_FLOOR)`` keeps the
        # soft minimum sensible when a single param dominates a shard.
        PADDING_FLOOR = 0.9
        chunk_params: List[torch.nn.Parameter] = []
        chunk_numel = 0
        chunk_max_param = 0
        # Approximate _emit_bucket's placement so we can decide, per param,
        # whether it still fits in the current bucket. This estimates rather
        # than mirrors, for two reasons: _emit_bucket sorts the chunk before
        # packing it, while this places params in backprop order, and
        # _emit_bucket assigns by Newton-Schulz compute cost, while this tracks
        # numel. Equal-sized params make both differences vanish, because
        # sorting is then a no-op and cost is proportional to numel. Mixed
        # sizes send params to different shards under the two orders, so the
        # real maximum shard load can exceed the estimated one. _absorbs then
        # admits a param that does grow the bucket, leaving a buffer larger
        # than closing the bucket early would have produced. The layout stays
        # valid either way; see test_mixed_sizes_can_absorb_into_larger_bucket.
        shard_loads = [0] * dp_size

        def _absorbs(numel: int) -> bool:
            """True if ``numel`` fits in the least-loaded shard without growing
            the bucket's padded size (``dp_size * padded_shard_size``), i.e.,
            it fills existing shard padding instead of adding a new row."""
            target = pad_to_divisor(max(shard_loads), shard_divisor)
            return pad_param_start(min(shard_loads)) + numel <= target

        def _place(numel: int) -> None:
            shard_id = min(range(dp_size), key=lambda s: shard_loads[s])
            shard_loads[shard_id] = pad_param_start(shard_loads[shard_id]) + numel

        for param in reversed(params):
            param_numel = param.data.nelement()
            if getattr(param, 'shared_embedding', False):
                # Finalize any in-progress chunk so the shared-embedding
                # bucket comes after it in backprop order.
                _emit_bucket(chunk_params)
                chunk_params = []
                chunk_numel = 0
                chunk_max_param = 0
                shard_loads[:] = [0] * dp_size
                _emit_bucket([param], shared_embedding=True)
                continue
            # Close the bucket once it has met its soft-minimum size *and* this
            # param can no longer be absorbed into the existing shard padding
            # (adding it would grow the bucket).
            if bucket_size is not None and chunk_params:
                threshold = max(bucket_size, int(dp_size * chunk_max_param * PADDING_FLOOR))
                if chunk_numel >= threshold and not _absorbs(param_numel):
                    _emit_bucket(chunk_params)
                    chunk_params = []
                    chunk_numel = 0
                    chunk_max_param = 0
                    shard_loads[:] = [0] * dp_size
            _place(param_numel)
            chunk_params.append(param)
            chunk_numel += param_numel
            chunk_max_param = max(chunk_max_param, param_numel)
        _emit_bucket(chunk_params)

        total_buffer_numel = bucket_indices[-1][1] if bucket_indices else 0
        total_padding = total_buffer_numel - total_param_numel
        log_single_rank(
            logger,
            logging.INFO,
            f"Layerwise param layout: {len(params)} params, "
            f"{len(bucket_indices)} buckets, "
            f"dp_size={dp_size}, "
            f"total_param_numel={total_param_numel}, "
            f"total_buffer_numel={total_buffer_numel}, "
            f"total_padding={total_padding} "
            f"(shard_imbalance={shard_imbalance_padding_numel}), "
            f"overhead={total_padding / max(total_param_numel, 1) * 100:.1f}%",
        )

        return PerBufferParamLayout(
            param_index_map=param_index_map,
            bucket_indices=bucket_indices,
            per_bucket_numel_unpadded=per_bucket_numel_unpadded,
            param_indices=param_indices if param_indices is not None else [],
        )

    @staticmethod
    def compute_full_param_layout(
        params: List[torch.nn.Parameter],
        bucket_size: Optional[int],
        data_parallel_world_size: int,
        ddp_config,
        expert_data_parallel_world_size: Optional[int] = None,
        *,
        param_layout: str = "padded",
    ) -> 'FullParamLayout':
        """Compute parameter layouts for all buffer groups.

        Groups parameters by :class:`BufferKey` via :func:`group_params_for_buffers`.
        Non-LayerWise buffers (dim0-sharded MD params, biases, norms, external embeddings)
        always get DistributedOptimizer's layout. LayerWise buffers follow ``param_layout``:

        - ``"padded"`` (default): shard-aligned equal-size buckets so reduce-scatter and
          fixed-size all-gather operate directly on DDP buffers.
        - ``"compact"``: unpadded default DDP layout (``use_distributed_optimizer=False`` on
          those buffers only); DDP all-reduces grads and LayerWise gathers whole matrices
          with uneven ``all_gather_v`` (port of NVIDIA/Megatron-LM#8919).
        """
        # Avoid a circular import: DistributedOptimizer imports LayerWise indirectly.
        from .distrib_optimizer import DistributedOptimizer

        if param_layout not in LAYER_WISE_PARAM_LAYOUTS:
            raise ValueError(
                f"layer_wise_param_layout must be one of {LAYER_WISE_PARAM_LAYOUTS}, "
                f"got {param_layout!r}."
            )

        buffer_groups = group_params_for_buffers(params, ddp_config.grad_reduce_in_fp32)
        layouts = {}
        for buffer_key, (group_params, param_indices) in buffer_groups.items():
            if buffer_key.is_expert_parallel:
                dp_world_size = (
                    expert_data_parallel_world_size
                    if expert_data_parallel_world_size is not None
                    else data_parallel_world_size
                )
            else:
                dp_world_size = data_parallel_world_size

            if buffer_key.is_managed_by_layer_wise_optimizer and param_layout == "compact":
                layout = _compute_default_per_buffer_param_layout(group_params, bucket_size)
                layout.param_indices = param_indices
                layout.use_distributed_optimizer = False
                layouts[buffer_key] = layout
                continue

            # Dispatch per buffer: LayerWise (Muon / MD matrix) params get the shard-aligned
            # layout; non-LayerWise params (dim0-sharded MD params, biases, norms, external
            # embeddings) get DistOpt's layout (whole dim-0 slices for dim0_sharded, byte-level
            # otherwise).
            if buffer_key.is_managed_by_layer_wise_optimizer:
                compute_per_buffer_layout = (
                    LayerWiseDistributedOptimizer._compute_per_buffer_param_layout
                )
            else:
                compute_per_buffer_layout = DistributedOptimizer._compute_per_buffer_param_layout
            layouts[buffer_key] = compute_per_buffer_layout(
                group_params, bucket_size, dp_world_size, ddp_config, param_indices
            )
        return FullParamLayout(layouts=layouts)

    def __init__(
        self,
        optimizers: List[MegatronOptimizer],
        config: OptimizerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        init_state_fn_list: Optional[List[Callable]] = None,
        model_chunks: Optional[List] = None,
    ) -> None:
        """
        Initialize LayerWiseDistributedOptimizer.

        Args:
            optimizers: List of MegatronOptimizers.
            config: OptimizerConfig.
            pg_collection: ProcessGroupCollection.
            init_state_fn_list: List of init state functions.
            model_chunks: DDP-wrapped model chunks.
        """

        self.pg_collection = pg_collection

        full_param_layouts = None
        if model_chunks is not None:
            full_param_layouts = [
                chunk.full_param_layout
                for chunk in model_chunks
                if hasattr(chunk, 'full_param_layout') and chunk.full_param_layout is not None
            ] or None
        # Mark all main weights as DP-sharded so parameter norms count only owners.
        if config.bf16:
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    for param in group['params']:
                        if param.requires_grad and param.type() in [
                            'torch.cuda.HalfTensor',
                            'torch.cuda.BFloat16Tensor',
                            'torch.BFloat16Tensor',
                        ]:
                            param.main_param_sharded = True

        has_compact_layout = full_param_layouts is not None and any(
            bk.is_managed_by_layer_wise_optimizer and layout.use_distributed_optimizer is False
            for fl in full_param_layouts
            for bk, layout in fl.layouts.items()
        )
        self.shard_params(
            optimizers,
            None if has_compact_layout else full_param_layouts,
            warn_legacy=full_param_layouts is None,
        )

        # Padded layouts map LayerWise params into DDP's equal-shard param buffer, so DDP's
        # fixed-size buffer all-gather syncs them directly. Compact layouts (and the legacy
        # path) keep unpadded buffers and sync LayerWise params with uneven all_gather_v.
        self.use_buffer_param_sync = full_param_layouts is not None and not has_compact_layout

        # Set up overlap param gather using DDP bucket infrastructure.
        self.overlap_param_gather = config.overlap_param_gather
        if self.overlap_param_gather and not self.use_buffer_param_sync:
            # Compact / legacy path: set up per-bucket param lists for variable-size all-gather
            # staged in idle bucket.grad_data during forward pre-hooks.
            assert (
                model_chunks is not None
            ), "model_chunks must be provided if overlap_param_gather is True"
            self.set_bucket_layerwise_params_list(model_chunks)

        if init_state_fn_list:
            assert len(init_state_fn_list) == len(
                optimizers
            ), "init_state_fn_list must be the same length as optimizers if provided"

        # wrap optimizer after sharding to avoid unnecessary master weight creation
        # for higher precision, optimizers are wrapped with megatron already
        if config.bf16:
            wrapper_cls = Float16OptimizerWithFloat16Params
            if config.muon_cpu_offload:
                has_layer_wise_buf = full_param_layouts is not None and any(
                    bk.is_managed_by_layer_wise_optimizer
                    for fl in full_param_layouts
                    for bk in fl.layouts
                )
                if full_param_layouts is None or (has_layer_wise_buf and not has_compact_layout):
                    raise ValueError(
                        '--muon-cpu-offload requires compact LayerWise param layout '
                        '(--layer-wise-param-layout compact).'
                    )
                from .cpu_offloading.muon_offload import CPUOffloadFloat16Optimizer

                wrapper_cls = CPUOffloadFloat16Optimizer
            # unwrap FP32 optimizer, possibly from reusing get_megatron_optimizer for adam
            for i in range(len(optimizers)):
                opt = optimizers[i]
                if isinstance(opt, Float16OptimizerWithFloat16Params):
                    raise TypeError(
                        'LayerWiseDistributedOptimizer received Float16 optimizer already.'
                    )
                # unwrap FP32 optimizer from reusing get_megatron_optimizer for adam
                if isinstance(opt, FP32Optimizer):
                    opt = opt.optimizer
                optimizers[i] = wrapper_cls(
                    opt, config, None, init_state_fn_list[i] if init_state_fn_list else None
                )

        # Each child may mix dense and expert parameters. Duplicate filtering
        # must use the parameter's TP domain, independently of DP ownership.
        for optimizer in optimizers:
            optimizer.tp_group = self.pg_collection.tp
            optimizer.expt_tp_group = self.pg_collection.expt_tp

        super().__init__(optimizers)

        # Assign self.model_chunks AFTER super().__init__: ChainedOptimizer.__init__
        # resets self.model_chunks to [] and then repopulates only from chained
        # children that have a model_chunks attribute (DistOpt does, Float16-wrapped
        # raw torch optimizers do not). Set it here so LayerWise.step's
        # ``for model_chunk in self.model_chunks`` actually iterates.
        self.model_chunks = model_chunks if model_chunks is not None else []

        # TODO(kunlun, deyuf): potential future perf optimization
        # since allreduce is unchanged and handled by megatron DDP, they're already in
        # contiguous gbuf. So instead of shard param by layer randomly, we can shard by
        # buf range but keep some "extras" to keep boundary weight not sharded.
        # This way each rank do some duplicated work but allgather_v is no longer needed
        # All current distopt optimization can also be potentially applied

    def shard_params(self, optimizers, full_param_layouts=None, *, warn_legacy: bool = True):
        """Shard params across ranks according to the computed param layout.

        Each param's shard assignment is derived from the :class:`FullParamLayout`
        stored on the DDP model chunks.  Within each bucket the buffer is divided
        into ``dp_size`` equal shards; a param's shard index is determined by its
        position in the buffer.

        Uses ping-pong-by-numel assignment when no padded layout is available
        (compact layout or legacy fallback).
        """
        # Simplify when dp_cp group size is 1.
        dp_cp_size = get_pg_size(self.pg_collection.dp_cp)
        if dp_cp_size == 1:
            self.dp_cp_params_list = None
            self.expt_dp_params_list = None
            return

        expt_dp_size = get_pg_size(self.pg_collection.expt_dp)

        if full_param_layouts is not None:
            self._shard_params_from_layout(optimizers, full_param_layouts, dp_cp_size, expt_dp_size)
        elif warn_legacy:
            self._shard_params_ping_pong(optimizers, dp_cp_size, expt_dp_size)
        else:
            self._assign_params_ping_pong(optimizers, dp_cp_size, expt_dp_size)

    def _shard_params_from_layout(self, optimizers, full_param_layouts, dp_cp_size, expt_dp_size):
        """Derive shard assignments from the param layout."""
        dp_cp_rank = get_pg_rank(self.pg_collection.dp_cp)
        expt_dp_rank = get_pg_rank(self.pg_collection.expt_dp)

        self.dp_cp_params_list = [[] for _ in range(dp_cp_size)]
        self.expt_dp_params_list = [[] for _ in range(expt_dp_size)]

        # Map each param to its shard index.
        param_to_shard: Dict[torch.nn.Parameter, int] = {}
        for full_layout in full_param_layouts:
            for buffer_key, layout in full_layout.layouts.items():
                # Non-LayerWise buffers (dim0-sharded MD params and Adam-managed embeddings,
                # biases, layernorms) are managed by separate DistributedOptimizers; LayerWise
                # doesn't own them.
                if not buffer_key.is_managed_by_layer_wise_optimizer:
                    continue
                dp_size = expt_dp_size if buffer_key.is_expert_parallel else dp_cp_size
                for param, (
                    param_start_index,
                    param_end_index,
                    bucket_id,
                ) in layout.param_index_map.items():
                    bucket_start_index, bucket_end_index = layout.bucket_indices[bucket_id]
                    shard_size = (bucket_end_index - bucket_start_index) // dp_size
                    shard_id = (param_start_index - bucket_start_index) // shard_size
                    shard_end_index = bucket_start_index + (shard_id + 1) * shard_size
                    assert param_end_index <= shard_end_index, (
                        f"Param (shape={tuple(param.shape)}, numel={param.numel()}) at "
                        f"({param_start_index}, {param_end_index}) crosses shard boundary "
                        f"in bucket ({bucket_start_index}, {bucket_end_index}) with "
                        f"shard_size={shard_size}, shard_id={shard_id}, "
                        f"shard_end_index={shard_end_index}. The layout must keep every "
                        f"param fully within one shard."
                    )
                    param_to_shard[param] = shard_id

        # Collect all param groups and assign params to per-rank lists.
        param_groups = []
        for optimizer in optimizers:
            param_groups += optimizer.param_groups
        param_groups_this_rank = [[] for _ in param_groups]

        for group_index, group in enumerate(param_groups):
            is_expert = group.get("is_expert_parallel", False)
            local_rank = expt_dp_rank if is_expert else dp_cp_rank
            params_list = self.expt_dp_params_list if is_expert else self.dp_cp_params_list

            for param in group["params"]:
                assert param in param_to_shard, (
                    f"Optimizer param (shape={tuple(param.shape)}, numel={param.numel()}) "
                    f"not found in any param layout. Ensure all optimizer params are "
                    f"included in the full_param_layout passed to DDP."
                )
                shard_id = param_to_shard[param]
                params_list[shard_id].append(param)
                if shard_id == local_rank:
                    param_groups_this_rank[group_index].append(param)

        # Now we modify the group to only handle local params.
        for group, local_params in zip(param_groups, param_groups_this_rank):
            group["params"] = local_params

        # Simplify when expt_dp group size is 1 or expert parallel is off.
        if expt_dp_size == 1 or len(self.expt_dp_params_list[0]) == 0:
            self.expt_dp_params_list = None

    @deprecated(
        version="0.17.0",
        removal_version="0.18.0",
        alternative="--use-layer-wise-param-layout / --layer-wise-param-layout compact",
        reason=(
            "The legacy LayerWise ping-pong path is currently the default while the new "
            "LayerWise param layout rolls out; --use-layer-wise-param-layout will become "
            "the default main path in a future release."
        ),
    )
    def _shard_params_ping_pong(self, optimizers, dp_cp_size, expt_dp_size):
        """Legacy ping-pong-by-numel shard assignment (no layout available)."""
        self._assign_params_ping_pong(optimizers, dp_cp_size, expt_dp_size)

    def _assign_params_ping_pong(self, optimizers, dp_cp_size, expt_dp_size):
        """Assign whole parameters across DP ranks in ping-pong order by numel.

        Used by both the unpadded ``compact`` layout and the deprecated legacy path.
        """
        dp_cp_idx, expt_dp_idx = 0, 0
        # Create ping-pong style loop so memory is more balanced.
        dp_cp_loop = list(range(dp_cp_size)) + list(range(dp_cp_size))[::-1]
        expt_dp_loop = list(range(expt_dp_size)) + list(range(expt_dp_size))[::-1]
        self.dp_cp_params_list = [[] for _ in range(dp_cp_size)]
        self.expt_dp_params_list = [[] for _ in range(expt_dp_size)]
        # Get all param groups.
        param_groups = []
        for optimizer in optimizers:
            param_groups += optimizer.param_groups

        # Sort param in all groups by param numel and assign to each rank evenly.
        param_list = []
        for group_index, group in enumerate(param_groups):
            for p in group["params"]:
                param_list.append((p, group_index))
        param_list.sort(key=lambda x: x[0].numel())
        param_groups_this_rank = [[] for g in param_groups]

        # Assign params to rank in ping-pong style loop.
        for p, group_index in param_list:
            if param_groups[group_index].get("is_expert_parallel", False):
                if expt_dp_loop[expt_dp_idx] == get_pg_rank(self.pg_collection.expt_dp):
                    param_groups_this_rank[group_index].append(p)
                self.expt_dp_params_list[expt_dp_loop[expt_dp_idx]].append(p)
                expt_dp_idx = (expt_dp_idx + 1) % len(expt_dp_loop)
            else:
                if dp_cp_loop[dp_cp_idx] == get_pg_rank(self.pg_collection.dp_cp):
                    param_groups_this_rank[group_index].append(p)
                self.dp_cp_params_list[dp_cp_loop[dp_cp_idx]].append(p)
                dp_cp_idx = (dp_cp_idx + 1) % len(dp_cp_loop)

        # Now we modify the group to only handle local params.
        for groups, params in zip(param_groups, param_groups_this_rank):
            groups["params"] = params

        # Simplify when expt_dp group size is 1 or expert parallel is off.
        if expt_dp_size == 1 or len(self.expt_dp_params_list[0]) == 0:
            self.expt_dp_params_list = None

    def set_bucket_layerwise_params_list(self, model_chunks):
        """Map sharded params to DDP buckets for async all-gather on the legacy path.

        For each bucket in each model chunk's bucket groups, build per-rank param lists
        by cross-referencing the layer-wise sharded param lists with the bucket's params.

        Args:
            model_chunks: DDP-wrapped model chunks with bucket_groups.
        """
        for model_chunk in model_chunks:
            for group in model_chunk.bucket_groups:
                for bucket in group.buckets:
                    if not _bucket_is_managed_by_layer_wise_optimizer(bucket):
                        continue
                    if self.dp_cp_params_list is not None:
                        bucket_params_list = [
                            [] for _ in range(get_pg_size(self.pg_collection.dp_cp))
                        ]
                        for bucket_list, full_params_list in zip(
                            bucket_params_list, self.dp_cp_params_list
                        ):
                            for param in full_params_list:
                                if param in bucket.params:
                                    bucket_list.append(param)
                    else:
                        # dp_cp_size == 1: single rank owns all params, no
                        # all-gather needed but data structures must be initialized.
                        bucket_params_list = [list(bucket.params_list)]
                    bucket.set_layerwise_params_list(bucket_params_list)
            # Do the same for expert parallel bucket groups.
            for group in model_chunk.expert_parallel_bucket_groups:
                for bucket in group.buckets:
                    if not _bucket_is_managed_by_layer_wise_optimizer(bucket):
                        continue
                    if self.expt_dp_params_list is not None:
                        bucket_params_list = [
                            [] for _ in range(get_pg_size(self.pg_collection.expt_dp))
                        ]
                        for bucket_list, full_params_list in zip(
                            bucket_params_list, self.expt_dp_params_list
                        ):
                            for param in full_params_list:
                                if param in bucket.params:
                                    bucket_list.append(param)
                    else:
                        # expt_dp_size == 1: single rank owns all params, no
                        # all-gather needed but data structures must be initialized.
                        bucket_params_list = [list(bucket.params_list)]
                    bucket.set_layerwise_params_list(bucket_params_list)

    @torch.no_grad()
    def allgather_params(self) -> None:
        """All-gather updated params from all ranks.

        Legacy: only used when ``use_buffer_param_sync=False``.  Once all
        call sites supply a ``full_param_layout``, this can be removed — the
        standard distributed optimizer buffer all-gather (via
        ``start_param_sync``) replaces this flatten/unflatten path.
        """

        # helper function to flatten local params, all-gather,
        # unflatten and copy to model params. One flat buffer (and one collective) needs a
        # single dtype, so the params of one dtype are gathered at a time.
        def _allgather_single_dtype(params_list, group, dtype):
            device = next(p.device for params in params_list for p in params)
            rank = get_pg_rank(group)
            dp_size = get_pg_size(group)
            # Flatten this rank's params.
            src = (
                _flatten_dense_tensors(params_list[rank])
                if len(params_list[rank]) > 0
                else torch.empty(0, device=device, dtype=dtype)
            )
            flat_sizes = [sum(p.numel() for p in params) for params in params_list]
            if max(flat_sizes) == 0:
                return

            # Allocate per-rank receive buffers with actual sizes (no padding).
            # PyTorch's NCCL backend handles uneven sizes in all_gather via
            # grouped send/recv internally. Reuse src for local rank's slot.
            gather_list = []
            for i in range(dp_size):
                if i == rank:
                    gather_list.append(src)
                else:
                    gather_list.append(torch.empty(flat_sizes[i], device=device, dtype=dtype))

            torch.distributed.all_gather(gather_list, src, group=group)

            # Unflatten and copy gathered params for each rank.
            for idx, params in enumerate(params_list):
                if len(params) == 0 or idx == rank:
                    continue
                updated_params = _unflatten_dense_tensors(gather_list[idx], params)
                for updated_p, model_p in zip(updated_params, params):
                    model_p.data.copy_(updated_p)

        def _allgather_helper(params_list, group):
            # A shard can mix dtypes (fp32 KDA decay params next to bf16 weights). params_list
            # holds every rank's shard, so all ranks derive the same dtype order and issue
            # the same collectives; a rank with no params of a dtype sends an empty tensor.
            dtypes = sorted({p.dtype for params in params_list for p in params}, key=str)
            for dtype in dtypes:
                _allgather_single_dtype(
                    [[p for p in params if p.dtype == dtype] for params in params_list],
                    group,
                    dtype,
                )

        def _allgather_helper_experts_param(params_list, group):
            rank = get_pg_rank(group)
            world_size = get_pg_size(group)

            # Parameter assignment may leave some ranks with an empty shard. Determine the
            # communication path from all shards rather than indexing the local shard.
            first_param = next((p for shard in params_list for p in shard), None)
            if first_param is None:
                return

            # The generic path requires every tensor to be accepted by the process-group
            # backend. Stage through CUDA whenever any expert parameter is CPU-offloaded.
            if not any(p.device.type == 'cpu' for shard in params_list for p in shard):
                _allgather_helper(params_list, group)
                return

            dest_device = torch.cuda.current_device()
            dtype = first_param.dtype

            # Rank-by-rank broadcast through a single flat GPU scratch buffer
            # to reduce peak GPU memory usage
            for src_rank in range(world_size):
                # the parameter shard holds by src_rank
                shard = params_list[src_rank]
                if len(shard) == 0:
                    continue
                flat_size = sum(p.numel() for p in shard)
                buf = torch.empty(flat_size, device=dest_device, dtype=dtype)

                if src_rank == rank:
                    offset = 0
                    for p in shard:
                        n = p.numel()
                        buf[offset:offset + n].copy_(p.data.view(-1))
                        offset += n

                src_global = torch.distributed.get_global_rank(group, src_rank)
                torch.distributed.broadcast(buf, src=src_global, group=group)

                if src_rank != rank:
                    offset = 0
                    for p in shard:
                        n = p.numel()
                        p.data.view(-1).copy_(buf[offset:offset + n])
                        offset += n

                del buf

        if self.pg_collection is None:
            return
        if self.dp_cp_params_list:
            _allgather_helper(self.dp_cp_params_list, self.pg_collection.dp_cp)
        if self.expt_dp_params_list:
            _allgather_helper_experts_param(self.expt_dp_params_list, self.pg_collection.expt_dp)

    @torch.no_grad()
    def broadcast_params(self):
        """All rank broadcast updated local params."""
        # Broadcast linear layer weights to all other ranks. Kept as reference test.
        if self.dp_cp_params_list is None:
            return
        for i, params in enumerate(self.dp_cp_params_list):
            src_global_rank = torch.distributed.get_global_rank(self.pg_collection.dp_cp, i)
            for p in params:
                torch.distributed.broadcast(p, src_global_rank, self.pg_collection.dp_cp)
        if self.expt_dp_params_list is None:
            return
        for i, params in enumerate(self.expt_dp_params_list):
            src_global_rank = torch.distributed.get_global_rank(self.pg_collection.expt_dp, i)
            for p in params:
                torch.distributed.broadcast(p, src_global_rank, self.pg_collection.expt_dp)

    @torch.no_grad()
    def get_grad_norm(self):
        # similar to dist opt, always aggregate globally
        grads_for_norm = []
        for optimizer in self.chained_optimizers:
            grads_for_norm += optimizer.get_main_grads_for_grad_norm()
        grad_norm = get_grad_norm_fp32(grads_for_norm, grad_stats_parallel_group=None)
        return grad_norm

    @torch.no_grad()
    def count_zeros(self):
        params = []
        for optimizer in self.chained_optimizers:
            params += optimizer.get_parameters()
        return count_zeros_fp32(
            params,
            grad_stats_parallel_group=None,
            use_decoupled_grad=self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8,
            tp_group=self.pg_collection.tp,
            expt_tp_group=self.pg_collection.expt_tp,
        )

    def start_param_sync_for_bucket_group_subset(self) -> None:
        """Trigger ``start_param_sync`` on LayerWise-managed bucket groups only.

        Walks each model chunk's dense + expert-parallel bucket groups and
        skips any group not managed by LayerWise, so a sibling
        :class:`DistributedOptimizer`'s own ``start_param_sync`` call does not
        double-sync the same buckets. Uses
        :meth:`DistributedDataParallel._start_bucket_group_param_sync` so FP8
        post-all-gather processing (and MXFP8 copy) still runs.
        """
        for model_chunk in self.model_chunks:
            for bucket_group in (
                model_chunk.bucket_groups + model_chunk.expert_parallel_bucket_groups
            ):
                if bucket_group.buckets and _bucket_is_managed_by_layer_wise_optimizer(
                    bucket_group.buckets[0]
                ):
                    model_chunk._start_bucket_group_param_sync(bucket_group, force_sync=False)

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step then all-gather LayerWise-managed param buffers.

        Placed on ``step_with_ready_grads`` (not ``step``) so the param sync also
        runs when this optimizer is a child of an outer ``ChainedOptimizer``,
        which calls ``step_with_ready_grads`` directly on each child and bypasses
        ``step``.
        """
        success = super().step_with_ready_grads()

        # All-gather updated params. If overlap_param_gather is True, the all-gather
        # is deferred to the forward pre-hooks via DDP bucket infrastructure.
        if not self.overlap_param_gather:
            if self.use_buffer_param_sync:
                # Model params are views into the DDP param buffer
                # (ddp_config.use_distributed_optimizer=True). The optimizer step
                # already copied updated fp32 main params → bf16 model params (=
                # buffer views), so the buffer is up-to-date. Trigger the standard
                # buffer all-gather, but only for LayerWise-managed bucket groups
                # so a sibling DistributedOptimizer's own ``start_param_sync`` call
                # is not duplicated for the same buckets.
                self.start_param_sync_for_bucket_group_subset()
            else:
                self.allgather_params()

        return success

    # TODO(deyuf): need to improve dist checkpointing design to properly handle this
    # fp32_from_fp16_params is list, each sub list could be empty if group is empty
    # this breaks dist checkpointing assumption since extract_sharded_base drop list structure
    # for now, we convert it to dict with index as key and convert back in load_state_dict
    def load_state_dict(self, state_dict):
        # ChainedOptimizer.state_dict() is a plain dict when there's a single
        # sub-optimizer but a LIST (one entry per sub-optimizer) when there are
        # several — so normalize to a list of sub-dicts before iterating (the old
        # `.values()` crashed on the multi-optimizer list, which md_decoupling hits).
        if len(self.chained_optimizers) == 1:
            sub_state_dicts = [state_dict]
        elif isinstance(state_dict, dict):
            sub_state_dicts = state_dict.values()
        else:
            sub_state_dicts = state_dict
        for sd in sub_state_dicts:
            if 'fp32_from_fp16_params' in sd and isinstance(sd['fp32_from_fp16_params'], dict):
                logger.info('[layerwise] converting fp32_from_fp16_params from dict to list')
                sd['fp32_from_fp16_params'] = [
                    v for k, v in sorted(sd['fp32_from_fp16_params'].items())
                ]
        super().load_state_dict(state_dict)

    def sharded_state_dict(
        self, model_sharded_state_dict: ShardedStateDict, is_loading: bool = False, **kwargs
    ):
        """
        Sharded state dict for torch_dist format checkpointing.
        For fixed DP usage only, set replica_id to 0 for all ShardedTensor.
        """
        sharded_state_dict = super().sharded_state_dict(
            model_sharded_state_dict, is_loading, **kwargs
        )

        # for fixed DP usage only
        for sh_base in nested_values(sharded_state_dict):
            if hasattr(sh_base, 'replica_id'):
                assert (
                    isinstance(sh_base.replica_id, int) or len(sh_base.replica_id) == 3
                ), f'Expected replica_id as int or (PP, TP, DP), got: {sh_base}'
                sh_base.replica_id = (
                    0 if isinstance(sh_base.replica_id, int) else (*sh_base.replica_id[:2], 0)
                )

        # later code assume list but chained optimizer fallback to non-list if there's only one
        if len(self.chained_optimizers) == 1:
            wrapped_sharded_state_dict = {1: sharded_state_dict}
        else:
            wrapped_sharded_state_dict = sharded_state_dict

        # Adjust dict rank 0 output correct global metadata into common_dict
        for sd in wrapped_sharded_state_dict.values():
            # wrap empty containers into LocalNonpersistentObject so it won't be saved/loaded
            # params is already wrapped, we only need to handle fp32_from_fp16_params and state
            # more details in load_state_dict comment
            if 'fp32_from_fp16_params' in sd:
                sd['fp32_from_fp16_params'][:] = [
                    group if group else LocalNonpersistentObject(group)
                    for group in sd['fp32_from_fp16_params']
                ]
                sd['fp32_from_fp16_params'] = {
                    i: v for i, v in enumerate(sd['fp32_from_fp16_params'])
                }
            # state is a single dict and will be empty if optimizer is fully empty
            if not sd['optimizer']['state']:
                sd['optimizer']['state'] = LocalNonpersistentObject(sd['optimizer']['state'])
            # group keys(e.g. 'step') might be missing or not updated
            for i, group in enumerate(sd['optimizer']['param_groups']):
                # keep local param tensor so we only gather metadata
                local_params = group.pop('params')
                # save whether this group is empty, so we can use non-empty rank for metadata
                group['params'] = bool(local_params.unwrap())
                all_rank_groups = [None for _ in range(torch.distributed.get_world_size())]
                torch.distributed.all_gather_object(all_rank_groups, group)
                # find first non-empty group if it exists
                nonempty_rank_group = next((g for g in all_rank_groups if g['params']), group)
                nonempty_rank_group['params'] = local_params
                sd['optimizer']['param_groups'][i] = nonempty_rank_group
        return sharded_state_dict

    def save_state_dict_to_file(self, filename: str) -> None:
        """Save the parameter state of the optimizer. For torch format only.
        Args:
            filename: The filename to save the parameter state.
        """
        torch.save(super().state_dict(), filename)

    def load_state_dict_from_file(self, filename: str) -> None:
        """Load the parameter state of the optimizer. For torch format only."""
        super().load_state_dict(torch.load(filename))


def _has_param_state_sharding_type(obj) -> bool:
    """Return True if a checkpoint optimizer common dict came from DistributedOptimizer."""
    if isinstance(obj, dict):
        if 'param_state_sharding_type' in obj:
            return True
        return any(_has_param_state_sharding_type(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_param_state_sharding_type(v) for v in obj)
    return False


def is_legacy_layer_wise_checkpoint(
    optimizer,
    sharded_sd_metadata: Optional[dict],
    common_state_dict: Optional[dict],
) -> bool:
    """Detect a legacy LayerWise torch_dist checkpoint loaded under the new LayerWise param layout.

    Legacy checkpoints (pre-param-layout or saved with ``--no-use-layer-wise-param-layout``)
    have no ``distrib_optim_sharding_type`` metadata and store all optimizer states as unprefixed
    per-parameter ``ShardedTensor``s under a standalone ``LayerWiseDistributedOptimizer``.
    """
    from .distrib_optimizer import DistributedOptimizer

    if optimizer is None or isinstance(optimizer, LayerWiseDistributedOptimizer):
        return False
    if not isinstance(optimizer, ChainedOptimizer):
        return False
    sub_opts = optimizer.chained_optimizers
    has_lw = any(isinstance(sub, LayerWiseDistributedOptimizer) for sub in sub_opts)
    has_dist = any(isinstance(sub, DistributedOptimizer) for sub in sub_opts)
    if not (has_lw and has_dist):
        return False
    if (sharded_sd_metadata or {}).get('distrib_optim_sharding_type') is not None:
        return False
    if not common_state_dict or 'optimizer' not in common_state_dict:
        return False
    return not _has_param_state_sharding_type(common_state_dict['optimizer'])


@deprecated(
    version="0.17.0",
    removal_version="0.18.0",
    reason=(
        "Temporary compatibility shim for resuming legacy standalone "
        "LayerWiseDistributedOptimizer checkpoints under the LayerWise param layout; "
        "re-save checkpoints in the new layout."
    ),
)
def legacy_layer_wise_load_metadata(sharded_sd_metadata: Optional[dict]) -> dict:
    """Build load-only metadata that reads legacy per-param optimizer keys into the new layout."""
    compat_metadata = dict(sharded_sd_metadata or {})
    compat_metadata['distrib_optim_sharding_type'] = 'fully_reshardable'
    compat_metadata['chained_optim_avoid_prefix'] = True
    compat_metadata['legacy_layer_wise_ckpt'] = True
    return compat_metadata


def _extract_legacy_layer_wise_metadata(legacy_common_opt):
    """Extract step, common_step, and grad_scaler from a legacy LayerWise common.pt dict."""
    steps = []
    common_step = None
    grad_scaler = None

    def _walk(obj):
        nonlocal common_step, grad_scaler
        if isinstance(obj, dict):
            if 'grad_scaler' in obj and grad_scaler is None:
                grad_scaler = obj['grad_scaler']
            if 'param_groups' in obj and isinstance(obj['param_groups'], list):
                for group in obj['param_groups']:
                    if isinstance(group, dict) and group.get('step') is not None:
                        step_val = group['step']
                        if isinstance(step_val, torch.Tensor):
                            step_val = step_val.item()
                        steps.append(int(step_val))
            if 'state' in obj and isinstance(obj['state'], dict):
                if 'common_step' in obj['state'] and common_step is None:
                    common_step = obj['state']['common_step']
            for k, v in obj.items():
                if k not in ('param_groups', 'state', 'grad_scaler'):
                    _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(legacy_common_opt)
    nonzero_steps = [s for s in steps if s > 0]
    step = max(nonzero_steps) if nonzero_steps else (steps[0] if steps else None)
    return step, common_step, grad_scaler


@deprecated(
    version="0.17.0",
    removal_version="0.18.0",
    reason=(
        "Temporary compatibility shim for resuming legacy standalone "
        "LayerWiseDistributedOptimizer checkpoints under the LayerWise param layout; "
        "re-save checkpoints in the new layout."
    ),
)
def adapt_legacy_layer_wise_optimizer_state(
    optimizer: ChainedOptimizer,
    legacy_common_opt,
    loaded_opt: dict,
) -> dict:
    """Assemble a ChainedOptimizer state dict from legacy common metadata and loaded sharded tensors."""
    import copy
    from .distrib_optimizer import DistributedOptimizer

    legacy_step, legacy_common_step, legacy_grad_scaler = _extract_legacy_layer_wise_metadata(
        legacy_common_opt
    )
    adapted = {}
    for idx, sub_opt in enumerate(optimizer.chained_optimizers):
        loaded_sub = loaded_opt.get(idx, {})
        if isinstance(sub_opt, DistributedOptimizer):
            tmpl = sub_opt.state_dict()
            for group in tmpl['optimizer']['param_groups']:
                if legacy_step is not None:
                    group['step'] = int(legacy_step)
            if 'param_state' in loaded_sub:
                tmpl['param_state'] = loaded_sub['param_state']
                tmpl['param_state_sharding_type'] = 'fully_reshardable'
            if 'param_state_extra' in loaded_sub:
                tmpl['param_state_extra'] = loaded_sub['param_state_extra']
            if 'grad_scaler' in tmpl and legacy_grad_scaler is not None:
                tmpl['grad_scaler'] = copy.deepcopy(legacy_grad_scaler)
            adapted[idx] = tmpl
        elif isinstance(sub_opt, LayerWiseDistributedOptimizer):
            tmpl_raw = sub_opt.state_dict()
            if len(sub_opt.chained_optimizers) == 1:
                pairs = [(tmpl_raw, loaded_sub)]
            else:
                pairs = [(tmpl_raw[j], loaded_sub.get(j, {})) for j in range(len(tmpl_raw))]
            for tmpl_sd, lsd in pairs:
                opt_sd = lsd.setdefault('optimizer', {})
                opt_sd.setdefault('state', {})
                restored_groups = []
                for tmpl_group in tmpl_sd['optimizer']['param_groups']:
                    group = copy.deepcopy(tmpl_group)
                    if legacy_step is not None and ('step' in group or 'betas' in group):
                        group['step'] = int(legacy_step)
                    restored_groups.append(group)
                opt_sd['param_groups'] = restored_groups
                if legacy_common_step is not None:
                    opt_sd['state']['common_step'] = copy.deepcopy(legacy_common_step)
                if 'fp32_from_fp16_params' not in lsd and 'fp32_from_fp16_params' in tmpl_sd:
                    lsd['fp32_from_fp16_params'] = {
                        i: [] for i in range(len(tmpl_sd['fp32_from_fp16_params']))
                    }
                if 'grad_scaler' in tmpl_sd and legacy_grad_scaler is not None:
                    lsd['grad_scaler'] = copy.deepcopy(legacy_grad_scaler)
            adapted[idx] = loaded_sub
        else:
            adapted[idx] = loaded_sub
    return adapted
