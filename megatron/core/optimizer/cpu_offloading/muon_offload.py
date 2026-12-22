# Copyright (c) 2026, Swiss AI Initiative. All rights reserved.

"""Host-memory CPU offload with a 2-slot GPU ring buffer for compact LayerWise mode.

Keeps fp32 main parameters and optimizer states in NUMA-local pinned host memory
(:class:`_MappedHostArena`) for both :class:`LayerWiseDistributedOptimizer` and sibling
:class:`DistributedOptimizer` instances. Outside the optimizer step, tensors act as CUDA tensors
with zero GPU HBM use. During the step, a 2-slot GPU ring buffer stages units with async H2D/D2H
overlap and frees the slots when the step ends.
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import torch

from ..distrib_optimizer import DistributedOptimizer
from ..layer_wise_optimizer import LayerWiseDistributedOptimizer
from ..md_decoupling import MDDecoupling, _MDDecouplingBase
from ..optimizer import Float16OptimizerWithFloat16Params, _decay_to_target
from ..optimizer_config import OptimizerConfig
from .utils import _MappedHostArena

logger = logging.getLogger(__name__)

_DEFAULT_RING_SLOTS = 2
# Ephemeral per-slot element cap when packing batched Newton-Schulz units into a ring slot
# (128M fp32 elems = 512 MiB per buffer -> <= 2.0 GiB across 2 slots of main + momentum while
# activations are freed). Single parameters larger than this still allocate their own exact size.
_MAX_BATCH_SLOT_NUMEL = 128 * 1024 * 1024


class _StepUnit:
    """One or more params from the same param group staged together into one ring-buffer slot."""

    __slots__ = ("group_index", "params", "offloaded", "total_numel")

    def __init__(self, group_index: int, params: List[torch.Tensor], offloaded: bool):
        self.group_index = group_index
        self.params = params
        self.offloaded = offloaded
        self.total_numel = sum(p.numel() for p in params)


class _RingSlot:
    """One pre-allocated GPU staging slot in the ring buffer."""

    __slots__ = (
        "main_buf",
        "state_bufs",
        "model_bf16_buf",
        "h2d_done",
        "d2h_done",
        "main_views",
        "state_views",
        "state_offs",
        "overflow_d2h",
        "cpu_model_d2h",
    )

    def __init__(
        self,
        main_buf: torch.Tensor,
        state_bufs: List[torch.Tensor],
        model_bf16_buf: Optional[torch.Tensor],
    ):
        self.main_buf = main_buf
        self.state_bufs = state_bufs
        self.model_bf16_buf = model_bf16_buf
        self.h2d_done: Optional[torch.cuda.Event] = None
        self.d2h_done: Optional[torch.cuda.Event] = None
        # Populated during _stage / _compute for the unit currently occupying this slot.
        self.main_views: Dict[torch.Tensor, torch.Tensor] = {}
        self.state_views: Dict[torch.Tensor, Dict[str, torch.Tensor]] = {}
        self.state_offs: List[int] = [0] * len(state_bufs)
        self.overflow_d2h: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.cpu_model_d2h: List[Tuple[torch.Tensor, torch.Tensor]] = []


def _expected_state_count(inner: torch.optim.Optimizer, group: dict, homes: dict) -> int:
    """How many same-shape fp32 state tensors a param in ``group`` will hold."""
    if homes:
        return len(homes)
    if isinstance(inner, _MDDecouplingBase):
        if group.get("use_orthogonal_updates", True) or group.get("beta2", 0) == 0:
            return 1
        return 2
    if hasattr(inner, "_ns_batch_key"):  # TensorParallelMuon / OrthogonalizedOptimizer
        return 1
    return 2


def _supports_greedy_adam_packing(inner: torch.optim.Optimizer) -> bool:
    """True when ``inner`` has no cross-param collectives and benefits from packing small params."""
    if isinstance(inner, _MDDecouplingBase) or hasattr(inner, "_ns_batch_key"):
        return False
    return True


class _RingBufferOffloadMixin:
    """Shared mapped-host storage and 2-slot GPU ring-buffer step engine.

    Subclasses provide ``_iter_offload_pairs()`` returning ``(main_param, model_target)`` pairs
    where ``main_param`` was allocated in ``self._arena`` and ``model_target`` is the bf16 tensor
    (model param or DDP param-buffer shard) updated after each step.
    """

    def _init_offload_state(
        self,
        init_state_fn: Optional[Callable],
        num_slots: int = _DEFAULT_RING_SLOTS,
    ) -> None:
        self._num_slots = num_slots
        self._main_home: Dict[torch.Tensor, torch.Tensor] = {}
        self._main_cpu: Dict[torch.Tensor, torch.Tensor] = {}
        self._state_homes: Dict[torch.Tensor, Dict[str, torch.Tensor]] = {}
        self._state_cpus: Dict[torch.Tensor, Dict[str, torch.Tensor]] = {}
        self._model_target: Dict[torch.Tensor, torch.Tensor] = {}
        self._warned_batch_cap: set = set()
        if self.is_stub_optimizer:
            return
        for main_param, model_target in self._iter_offload_pairs():
            self._model_target[main_param] = model_target
            if main_param is None or not self._arena.contains(main_param.data):
                continue
            self._main_home[main_param] = main_param.data
            self._main_cpu[main_param] = self._arena.cpu_view(main_param.data)
            self._state_homes[main_param] = {}
            self._state_cpus[main_param] = {}
        if init_state_fn is not None:
            self.init_state_fn = self._wrap_init_state_fn(init_state_fn)
        self._h2d_stream = torch.cuda.Stream()
        self._d2h_stream = torch.cuda.Stream()
        if self._main_home:
            logger.info(
                f"{type(self).__name__}: offloaded {len(self._main_home)} main param(s) "
                f"({self._arena.total_bytes / 2**30:.2f} GiB mapped host arena, "
                f"{self._num_slots}-slot ring buffer)"
            )

    # ------------------------------------------------------------------ state management

    @staticmethod
    def _is_offloadable_state(param: torch.Tensor, value) -> bool:
        return (
            isinstance(value, torch.Tensor)
            and value.shape == param.shape
            and value.dtype == torch.float32
        )

    def _register_state_home(self, param: torch.Tensor, key: str, home: torch.Tensor) -> None:
        self._state_homes[param][key] = home
        self._state_cpus[param][key] = self._arena.cpu_view(home)

    def _new_state_keys(self, param: torch.Tensor) -> List[str]:
        homes = self._state_homes[param]
        state = self.optimizer.state.get(param, {})
        return [
            key
            for key, value in state.items()
            if key not in homes and self._is_offloadable_state(param, value)
        ]

    def _adopt_new_state(self, param: torch.Tensor) -> None:
        """Move any same-shape fp32 state created on GPU (e.g. during init/load) into host homes."""
        state = self.optimizer.state.get(param)
        if not state:
            return
        for key in self._new_state_keys(param):
            value = state[key]
            try:
                cpu_v = self._arena.cpu_view(value)
                # Already allocated inside self._arena (e.g. via _alloc_empty_state_shard).
                self._state_homes[param][key] = value
                self._state_cpus[param][key] = cpu_v
                continue
            except ValueError:
                pass
            home = self._arena.empty(param.shape, torch.float32)
            home.copy_(value)
            self._register_state_home(param, key, home)
            state[key] = home

    def _wrap_init_state_fn(self, init_state_fn: Callable) -> Callable:
        """Run ``init_state_fn`` one param at a time so GPU state never accumulates."""

        def offloaded_init_state_fn(opt, config=None):
            groups = opt.param_groups
            try:
                for group in groups:
                    for param in group["params"]:
                        sub_group = dict(group)
                        sub_group["params"] = [param]
                        opt.param_groups = [sub_group]
                        init_state_fn(opt, config)
                        if param in self._main_home:
                            self._adopt_new_state(param)
            finally:
                opt.param_groups = groups

        return offloaded_init_state_fn

    def _rebind_offloaded_state(self) -> None:
        """After a checkpoint load, copy any GPU-resident state into host homes and rebind."""
        for param, homes in self._state_homes.items():
            state = self.optimizer.state.get(param)
            if not state:
                continue
            for key, home in homes.items():
                value = state.get(key)
                if value is None:
                    home.zero_()
                elif value.data_ptr() != home.data_ptr():
                    home.copy_(value)
                state[key] = home
            self._adopt_new_state(param)

    # ------------------------------------------------------------------ unit planning

    def _build_step_units(
        self, groups: List[dict]
    ) -> Tuple[List[_StepUnit], List[_StepUnit], int, int, int]:
        """Group active params into ring-buffer units while preserving batched NS & collective order.

        Returns ``(offloaded_units, resident_units, slot_numel, state1_numel, cpu_model_numel)``.
        """
        inner = self.optimizer
        offloaded_active: List[Tuple[int, torch.Tensor]] = []
        for g_idx, group in enumerate(groups):
            for p in group["params"]:
                if p.grad is not None and p in self._main_home:
                    offloaded_active.append((g_idx, p))

        max_single_numel = max((p.numel() for _, p in offloaded_active), default=0)
        batch_slot_budget = max(max_single_numel, _MAX_BATCH_SLOT_NUMEL)
        state1_numel = max(
            (
                p.numel()
                for g_idx, p in offloaded_active
                if _expected_state_count(inner, groups[g_idx], self._state_homes[p]) >= 2
            ),
            default=0,
        )
        cpu_model_numel = max(
            (
                p.numel()
                for _, p in offloaded_active
                if p in self._model_target and not self._model_target[p].is_cuda
            ),
            default=0,
        )

        offloaded_units: List[_StepUnit] = []
        resident_units: List[_StepUnit] = []

        is_md_batched = (
            isinstance(inner, MDDecoupling)
            and inner.hypersphere_gains_mode is not None
            and inner.batched_step_size > 1
        )
        is_muon_batched = hasattr(inner, "_ns_batch_key") and getattr(inner, "ns_batch_size", 1) > 1
        greedy_pack = _supports_greedy_adam_packing(inner)

        for g_idx, group in enumerate(groups):
            active = [p for p in group["params"] if p.grad is not None]
            if not active:
                continue
            off_params = [p for p in active if p in self._main_home]
            res_params = [p for p in active if p not in self._main_home]
            if res_params:
                resident_units.append(_StepUnit(g_idx, res_params, offloaded=False))
            if not off_params:
                continue

            if is_md_batched:
                # Ensure tiny 1-D gain state exists so _batch_key matches on step 1 too.
                for p in off_params:
                    inner._maybe_init_gain_state(p)
                offloaded_units.extend(
                    self._pack_keyed_batches(
                        g_idx,
                        off_params,
                        key_fn=lambda p: inner._batch_key(p, group),
                        max_batch=inner.batched_step_size,
                        slot_numel=batch_slot_budget,
                    )
                )
            elif is_muon_batched:
                offloaded_units.extend(
                    self._pack_keyed_batches(
                        g_idx,
                        off_params,
                        key_fn=inner._ns_batch_key,
                        max_batch=inner.ns_batch_size,
                        slot_numel=batch_slot_budget,
                    )
                )
            elif greedy_pack:
                offloaded_units.extend(
                    self._pack_greedy(
                        g_idx,
                        group,
                        off_params,
                        slot_numel=max_single_numel,
                        state1_numel=state1_numel,
                    )
                )
            else:
                for p in off_params:
                    offloaded_units.append(_StepUnit(g_idx, [p], offloaded=True))

        # Size each ring slot to the exact largest formed unit (never over-allocating up to
        # _MAX_BATCH_SLOT_NUMEL when the actual units are smaller).
        slot_numel = max((u.total_numel for u in offloaded_units), default=0)

        # Recompute exact caps needed across formed units (packed units stay <= slot_numel,
        # and cpu_model_numel may sum multiple CPU model params if a batch packs them).
        if cpu_model_numel > 0:
            cpu_model_numel = max(
                (
                    sum(
                        p.numel()
                        for p in u.params
                        if p in self._model_target and not self._model_target[p].is_cuda
                    )
                    for u in offloaded_units
                ),
                default=0,
            )
        if state1_numel > 0:
            state1_numel = max(
                (
                    sum(
                        p.numel()
                        for p in u.params
                        if _expected_state_count(inner, groups[u.group_index], self._state_homes[p])
                        >= 2
                    )
                    for u in offloaded_units
                ),
                default=0,
            )

        return offloaded_units, resident_units, slot_numel, state1_numel, cpu_model_numel

    def _pack_keyed_batches(
        self,
        group_index: int,
        params: List[torch.Tensor],
        key_fn: Callable[[torch.Tensor], Optional[tuple]],
        max_batch: int,
        slot_numel: int,
    ) -> List[_StepUnit]:
        """Pack same-key batchable matrices into chunks that fit within ``slot_numel``.

        Preserves deterministic first-appearance order so TP/DP ranks execute identical collectives.
        """
        buckets: Dict[tuple, List[torch.Tensor]] = {}
        order: List[Tuple[str, object]] = []
        for p in params:
            key = key_fn(p)
            if key is None:
                order.append(("single", p))
            else:
                if key not in buckets:
                    buckets[key] = []
                    order.append(("bucket", key))
                buckets[key].append(p)

        units: List[_StepUnit] = []
        for kind, item in order:
            if kind == "single":
                units.append(_StepUnit(group_index, [item], offloaded=True))
            else:
                ps = buckets[item]
                elem_numel = ps[0].numel()
                cap = max(1, slot_numel // max(1, elem_numel))
                chunk_size = min(max_batch, cap)
                effective_target = min(max_batch, len(ps))
                if chunk_size < effective_target:
                    shape = tuple(ps[0].shape)
                    if shape not in self._warned_batch_cap:
                        self._warned_batch_cap.add(shape)
                        logger.warning(
                            "%s: capping batched Newton-Schulz chunk size from %d to %d "
                            "for shape %s (%d params) to stay within the %d-element ring-buffer "
                            "slot budget.",
                            type(self).__name__,
                            effective_target,
                            chunk_size,
                            shape,
                            len(ps),
                            slot_numel,
                        )
                for start in range(0, len(ps), chunk_size):
                    units.append(_StepUnit(group_index, ps[start : start + chunk_size], offloaded=True))
        return units

    def _pack_greedy(
        self,
        group_index: int,
        group: dict,
        params: List[torch.Tensor],
        slot_numel: int,
        state1_numel: int,
    ) -> List[_StepUnit]:
        """Greedily pack consecutive Adam params into slots up to ``slot_numel``."""
        inner = self.optimizer
        units: List[_StepUnit] = []
        cur: List[torch.Tensor] = []
        cur_numel = 0
        cur_s1_numel = 0
        for p in params:
            n = p.numel()
            needs_s1 = _expected_state_count(inner, group, self._state_homes[p]) >= 2
            add_s1 = n if needs_s1 else 0
            if cur and (
                cur_numel + n > slot_numel
                or (needs_s1 and state1_numel > 0 and cur_s1_numel + add_s1 > state1_numel)
            ):
                units.append(_StepUnit(group_index, cur, offloaded=True))
                cur = []
                cur_numel = 0
                cur_s1_numel = 0
            cur.append(p)
            cur_numel += n
            cur_s1_numel += add_s1
        if cur:
            units.append(_StepUnit(group_index, cur, offloaded=True))
        return units

    # ------------------------------------------------------------------ ring-buffer step

    def _alloc_ring_slots(
        self,
        num_slots: int,
        slot_numel: int,
        state1_numel: int,
        cpu_model_numel: int,
        device: torch.device,
    ) -> Tuple[List[_RingSlot], List[torch.Tensor]]:
        """Allocate ``num_slots`` contiguous GPU staging slots once for this optimizer step."""
        main_pool = torch.empty((num_slots, slot_numel), dtype=torch.float32, device=device)
        state0_pool = torch.empty((num_slots, slot_numel), dtype=torch.float32, device=device)
        pools = [main_pool, state0_pool]

        state1_pool = None
        if state1_numel > 0:
            state1_pool = torch.empty((num_slots, state1_numel), dtype=torch.float32, device=device)
            pools.append(state1_pool)

        model_pool = None
        if cpu_model_numel > 0:
            model_pool = torch.empty((num_slots, cpu_model_numel), dtype=torch.bfloat16, device=device)
            pools.append(model_pool)

        slots: List[_RingSlot] = []
        for s in range(num_slots):
            sbufs = [state0_pool[s]]
            if state1_pool is not None:
                sbufs.append(state1_pool[s])
            slots.append(
                _RingSlot(
                    main_buf=main_pool[s],
                    state_bufs=sbufs,
                    model_bf16_buf=model_pool[s] if model_pool is not None else None,
                )
            )
        return slots, pools

    def _run_inner(self, groups: List[dict], group_index: int, params: List[torch.Tensor]) -> dict:
        """Run ``self.optimizer.step()`` and ``_decay_to_target`` on ``params`` of one group."""
        sub_group = dict(groups[group_index])
        sub_group["params"] = params
        self.optimizer.param_groups = [sub_group]
        self.optimizer.step()
        _decay_to_target(self.optimizer)
        return {key: value for key, value in sub_group.items() if key != "params"}

    def _stage_into_slot(
        self,
        unit: _StepUnit,
        slot: _RingSlot,
        h2d_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Enqueue async H2D of ``unit`` into ``slot`` on ``h2d_stream`` (default ``self._h2d_stream``)."""
        stream = self._h2d_stream if h2d_stream is None else h2d_stream
        slot.main_views = {}
        slot.state_views = {}
        slot.overflow_d2h = []
        slot.cpu_model_d2h = []

        with torch.cuda.stream(stream):
            if slot.d2h_done is not None:
                stream.wait_event(slot.d2h_done)
            main_off = 0
            s_offs = [0] * len(slot.state_bufs)
            for p in unit.params:
                n = p.numel()
                main_view = slot.main_buf[main_off : main_off + n].view(p.shape)
                main_off += n
                main_view.copy_(self._main_cpu[p], non_blocking=True)
                slot.main_views[p] = main_view

                p_state_views: Dict[str, torch.Tensor] = {}
                state_cpus = self._state_cpus[p]
                for idx, (key, cpu_home) in enumerate(state_cpus.items()):
                    if idx < len(slot.state_bufs) and s_offs[idx] + n <= slot.state_bufs[idx].numel():
                        s_view = slot.state_bufs[idx][s_offs[idx] : s_offs[idx] + n].view(p.shape)
                        s_offs[idx] += n
                    else:
                        s_view = torch.empty(p.shape, dtype=torch.float32, device=slot.main_buf.device)
                    s_view.copy_(cpu_home, non_blocking=True)
                    p_state_views[key] = s_view
                slot.state_views[p] = p_state_views

            slot.state_offs = s_offs
            slot.h2d_done = torch.cuda.Event()
            slot.h2d_done.record(stream)

    def _compute_slot(
        self,
        unit: _StepUnit,
        slot: _RingSlot,
        groups: List[dict],
        group_updates: Dict[int, dict],
        compute: torch.cuda.Stream,
    ) -> None:
        """Bind ``slot``'s GPU buffers, run the inner step, copy to model params, and restore homes."""
        inner = self.optimizer
        compute.wait_event(slot.h2d_done)

        for p in unit.params:
            p.data = slot.main_views[p]
            state = inner.state[p]
            for key, s_view in slot.state_views[p].items():
                state[key] = s_view

        try:
            update = self._run_inner(groups, unit.group_index, unit.params)
            group_updates.setdefault(unit.group_index, update)

            # Copy updated fp32 params into bf16 model / DDP param buffer while still hot in HBM.
            cpu_model_off = 0
            for p in unit.params:
                target = self._model_target.get(p)
                if target is None:
                    continue
                if target.is_cuda:
                    target.data.copy_(p.data.view(target.shape))
                else:
                    n = p.numel()
                    bf16_view = slot.model_bf16_buf[cpu_model_off : cpu_model_off + n].view(
                        target.shape
                    )
                    cpu_model_off += n
                    bf16_view.copy_(p.data.view(target.shape))
                    slot.cpu_model_d2h.append((bf16_view, target.data))

            # Collect results into slot views (in case inner replaced a tensor or lazily created
            # same-shape state on step 1), then immediately restore host homes on p and state[p].
            s_offs = slot.state_offs

            for p in unit.params:
                n = p.numel()
                main_view = slot.main_views[p]
                if p.data.data_ptr() != main_view.data_ptr():
                    main_view.copy_(p.data)
                p.data = self._main_home[p]

                state = inner.state[p]
                p_state_views = slot.state_views[p]
                for key, home in self._state_homes[p].items():
                    s_view = p_state_views[key]
                    cur = state[key]
                    if cur.data_ptr() != s_view.data_ptr():
                        s_view.copy_(cur)
                    state[key] = home

                for key in self._new_state_keys(p):
                    cur = state[key]
                    home = self._arena.empty(p.shape, torch.float32)
                    self._register_state_home(p, key, home)
                    idx = len(p_state_views)
                    if idx < len(slot.state_bufs) and s_offs[idx] + n <= slot.state_bufs[idx].numel():
                        s_view = slot.state_bufs[idx][s_offs[idx] : s_offs[idx] + n].view(p.shape)
                        s_offs[idx] += n
                        s_view.copy_(cur)
                        p_state_views[key] = s_view
                    else:
                        # Overflow fallback if an optimizer ever creates more states than expected.
                        slot.overflow_d2h.append((cur, self._state_cpus[p][key]))
                    state[key] = home
        except Exception:
            # Always leave param.data and state[p] pointing at host homes on failure.
            for p in unit.params:
                p.data = self._main_home[p]
                state = inner.state.get(p)
                if state:
                    for key, home in self._state_homes[p].items():
                        state[key] = home
            raise

    def _write_back_slot(self, unit: _StepUnit, slot: _RingSlot, compute: torch.cuda.Stream) -> None:
        """Enqueue async D2H of ``slot`` back to host homes on ``self._d2h_stream``."""
        compute_done = torch.cuda.Event()
        compute_done.record(compute)
        with torch.cuda.stream(self._d2h_stream):
            self._d2h_stream.wait_event(compute_done)
            for p in unit.params:
                self._main_cpu[p].copy_(slot.main_views[p], non_blocking=True)
                state_cpus = self._state_cpus[p]
                for key, s_view in slot.state_views[p].items():
                    state_cpus[key].copy_(s_view, non_blocking=True)
            for gpu_tensor, cpu_home in slot.overflow_d2h:
                cpu_home.copy_(gpu_tensor, non_blocking=True)
            for bf16_view, cpu_model in slot.cpu_model_d2h:
                cpu_model.copy_(bf16_view, non_blocking=True)
            slot.d2h_done = torch.cuda.Event()
            slot.d2h_done.record(self._d2h_stream)

    def _offloaded_step(self) -> None:
        inner = self.optimizer
        groups = inner.param_groups
        offloaded_units, resident_units, slot_numel, state1_numel, cpu_model_numel = (
            self._build_step_units(groups)
        )

        compute = torch.cuda.current_stream()
        group_updates: Dict[int, dict] = {}
        slots: List[_RingSlot] = []
        pools: List[torch.Tensor] = []

        try:
            # 1. Step any GPU-resident (non-offloaded, e.g. native fp32) params directly.
            for unit in resident_units:
                update = self._run_inner(groups, unit.group_index, unit.params)
                group_updates.setdefault(unit.group_index, update)
                for p in unit.params:
                    target = self._model_target.get(p)
                    if target is not None and target.data_ptr() != p.data_ptr():
                        target.data.copy_(p.data.view(target.shape))

            # 2. Run offloaded units through the pre-allocated 2-slot GPU ring buffer.
            if offloaded_units:
                num_slots = min(self._num_slots, len(offloaded_units))
                device = torch.device("cuda", torch.cuda.current_device())
                slots, pools = self._alloc_ring_slots(
                    num_slots, slot_numel, state1_numel, cpu_model_numel, device
                )
                # Ensure H2D does not touch newly allocated pool memory before queued compute work
                # that previously released those caching-allocator blocks finishes.
                init_done = torch.cuda.Event()
                init_done.record(compute)
                with torch.cuda.stream(self._h2d_stream):
                    self._h2d_stream.wait_event(init_done)

                # Prime slot 0 with unit 0.
                self._stage_into_slot(offloaded_units[0], slots[0])

                for i, unit in enumerate(offloaded_units):
                    cur_slot = slots[i % num_slots]
                    if i + 1 < len(offloaded_units):
                        next_slot = slots[(i + 1) % num_slots]
                        self._stage_into_slot(offloaded_units[i + 1], next_slot)
                    self._compute_slot(unit, cur_slot, groups, group_updates, compute)
                    self._write_back_slot(unit, cur_slot, compute)

            # 3. Groups with no active params still get group-level updates (e.g. group["step"]).
            for g_idx in range(len(groups)):
                if g_idx not in group_updates:
                    group_updates[g_idx] = self._run_inner(groups, g_idx, [])
        finally:
            inner.param_groups = groups
            # Wait on all in-flight copies BEFORE dropping the ring-buffer pools so the caching
            # allocator cannot reuse their memory while H2D/D2H is still reading/writing them.
            for slot in slots:
                if slot.d2h_done is not None:
                    compute.wait_event(slot.d2h_done)
                elif slot.h2d_done is not None:
                    compute.wait_event(slot.h2d_done)
                slot.main_views.clear()
                slot.state_views.clear()
                slot.overflow_d2h.clear()
                slot.cpu_model_d2h.clear()
            del slots, pools

        for g_idx, update in group_updates.items():
            groups[g_idx].update(update)

    # ------------------------------------------------------------------ RL offload helpers

    def _is_home(self, param: torch.Tensor, key: str) -> bool:
        return key in self._state_homes.get(param, {})

    def offload_to_cpu(self):
        """Offloaded tensors already reside in host memory; move only non-offloaded GPU tensors."""
        if self.is_stub_optimizer:
            return
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                if param not in self._main_home and param.is_cuda:
                    param.data = param.data.cpu()
        for param, state in self.optimizer.state.items():
            for key, value in state.items():
                if (
                    isinstance(value, torch.Tensor)
                    and value.is_cuda
                    and not self._is_home(param, key)
                ):
                    state[key] = value.cpu()
        torch.cuda.empty_cache()

    def restore_from_cpu(self):
        """Reverse of :meth:`offload_to_cpu`."""
        if self.is_stub_optimizer:
            return
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                if param not in self._main_home and not param.is_cuda:
                    param.data = param.data.cuda()
        for param, state in self.optimizer.state.items():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and not value.is_cuda:
                    state[key] = value.cuda()


class CPUOffloadFloat16Optimizer(_RingBufferOffloadMixin, Float16OptimizerWithFloat16Params):
    """``Float16OptimizerWithFloat16Params`` backed by mapped host memory + 2-slot GPU ring buffer.

    Used inside :class:`LayerWiseDistributedOptimizer` in compact mode when
    ``--muon-cpu-offload`` is enabled.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: OptimizerConfig,
        grad_scaler,
        init_state_fn: Optional[Callable],
        num_slots: int = _DEFAULT_RING_SLOTS,
    ):
        assert config.bf16, "--muon-cpu-offload requires --bf16."
        assert (
            not config.reuse_grad_buf_for_mxfp8_param_ag
        ), "--muon-cpu-offload does not support --reuse-grad-buf-for-mxfp8-param-ag."
        self._arena = _MappedHostArena()
        super().__init__(optimizer, config, grad_scaler, init_state_fn)
        self._init_offload_state(init_state_fn, num_slots=num_slots)

    def _make_main_param(self, param: torch.Tensor) -> torch.Tensor:
        main_param = self._arena.empty(param.shape, torch.float32)
        main_param.copy_(param.detach())
        return main_param

    def _iter_offload_pairs(self):
        for model_group, main_group in zip(self.float16_groups, self.fp32_from_float16_groups):
            for model_param, main_param in zip(model_group, main_group):
                yield main_param, model_param

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        timers = self.config.timers
        if timers is not None:
            timers('optimizer-inner-step', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._offloaded_step()
        if timers is not None:
            timers('optimizer-inner-step').stop()
        return True

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._rebind_offloaded_state()


class CPUOffloadDistributedOptimizer(_RingBufferOffloadMixin, DistributedOptimizer):
    """``DistributedOptimizer`` backed by mapped host memory + 2-slot GPU ring buffer.

    Used for the sibling distributed optimizers in compact LayerWise mode (dim0-sharded
    ``MDDecoupling`` embeddings / LM head / 3-D experts and byte-level Adam params) so PP rank 0
    and the last PP rank do not hold embedding / LM-head optimizer states in GPU HBM.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: OptimizerConfig,
        grad_scaler,
        init_state_fn: Optional[Callable],
        model_chunks,
        per_model_buffers,
        data_parallel_group,
        data_parallel_group_gloo,
        data_parallel_group_idx,
        distributed_optimizer_instance_id,
        num_slots: int = _DEFAULT_RING_SLOTS,
    ):
        assert config.bf16, "--muon-cpu-offload requires --bf16."
        assert (
            not config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
        ), "--muon-cpu-offload does not support precision-aware optimizer."
        assert (
            not config.reuse_grad_buf_for_mxfp8_param_ag
        ), "--muon-cpu-offload does not support --reuse-grad-buf-for-mxfp8-param-ag."
        self._arena = _MappedHostArena()
        super().__init__(
            optimizer=optimizer,
            config=config,
            grad_scaler=grad_scaler,
            init_state_fn=init_state_fn,
            model_chunks=model_chunks,
            per_model_buffers=per_model_buffers,
            data_parallel_group=data_parallel_group,
            data_parallel_group_gloo=data_parallel_group_gloo,
            data_parallel_group_idx=data_parallel_group_idx,
            distributed_optimizer_instance_id=distributed_optimizer_instance_id,
        )
        assert not (
            self.ddp_config.fp8_param_gather or self.ddp_config.fp4_param_gather
        ), "--muon-cpu-offload does not support --fp8-param-gather or --fp4-param-gather."
        self._init_offload_state(init_state_fn, num_slots=num_slots)

    @staticmethod
    def _should_offload_model_param(model_param: Optional[torch.Tensor]) -> bool:
        """Keep tiny 1-D params (LayerNorms, biases) on GPU; offload 2-D+ params."""
        return model_param is None or model_param.ndim >= 2

    def _make_shard_main_param(
        self, shard_model_param: torch.Tensor, model_param: torch.Tensor
    ) -> torch.Tensor:
        if not self._should_offload_model_param(model_param):
            return super()._make_shard_main_param(shard_model_param, model_param)
        shard_main_param = self._arena.empty(shard_model_param.shape, torch.float32)
        shard_main_param.copy_(shard_model_param.detach())
        return shard_main_param

    def _alloc_empty_state_shard(
        self, numel: int, dtype: torch.dtype, model_param: Optional[torch.nn.Parameter] = None
    ) -> torch.Tensor:
        if (
            dtype == torch.float32
            and self._should_offload_model_param(model_param)
            and (model_param is None or model_param.type() != 'torch.cuda.FloatTensor')
        ):
            return self._arena.empty((numel,), dtype)
        return super()._alloc_empty_state_shard(numel, dtype, model_param=model_param)

    def _iter_offload_pairs(self):
        for model_group, shard_main_group in zip(
            self.model_float16_groups, self.shard_fp32_from_float16_groups
        ):
            for model_param, shard_main_param in zip(model_group, shard_main_group):
                param_range_map = self._get_model_param_range_map(model_param)
                world_range = param_range_map["gbuf_world_in_bucket"]
                gbuf_index, _, bucket_id = self.model_param_gbuf_map[model_param]
                model_param_buffer = self.buffers[gbuf_index].buckets[bucket_id].param_data
                shard_model_param = model_param_buffer.view(-1)[world_range.start : world_range.end]
                yield shard_main_param, shard_model_param

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        timers = self.config.timers
        if timers is not None:
            timers('optimizer-inner-step', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._offloaded_step()
        if timers is not None:
            timers('optimizer-inner-step').stop()

        if timers is not None:
            timers('params-all-gather', log_level=1).start(barrier=self.config.barrier_with_L1_time)
        if not self.ddp_config.overlap_param_gather:
            self.start_param_sync_for_bucket_group_subset()
        if timers is not None:
            timers('params-all-gather').stop()
        return True

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._rebind_offloaded_state()


@torch.no_grad()
def step_chained_cpu_offload_optimizers(
    chained_optimizers: List, config: OptimizerConfig
) -> Optional[bool]:
    """Run all ring-buffer CPU-offloaded children of a ``ChainedOptimizer`` in one unified pipeline.

    Interleaves ``[LW u0] + [all DistributedOptimizer units] + [LW u1..N-1]`` over a shared H2D
    stream with independent per-offloader ring slots and D2H streams. While ``LW u0`` computes
    Newton-Schulz, H2D prefetches the ``DistributedOptimizer`` embedding/LM-head shards and ``LW u1``
    back-to-back with zero gaps; while ``LW u1..N-1`` compute, ``DistributedOptimizer`` D2H drains
    completely in the background. Leaves ``chained_optimizers`` order unchanged for checkpoints.

    Returns ``None`` if fewer than two offloaded leaves exist (caller falls back to serial stepping).
    """
    lw_parents: List[LayerWiseDistributedOptimizer] = []
    lw_offloaders: List[CPUOffloadFloat16Optimizer] = []
    dist_offloaders: List[CPUOffloadDistributedOptimizer] = []
    other_optimizers: List = []

    for opt in chained_optimizers:
        if isinstance(opt, LayerWiseDistributedOptimizer) and all(
            isinstance(c, CPUOffloadFloat16Optimizer) for c in opt.chained_optimizers
        ):
            lw_parents.append(opt)
            lw_offloaders.extend(opt.chained_optimizers)
        elif isinstance(opt, CPUOffloadDistributedOptimizer):
            dist_offloaders.append(opt)
        else:
            other_optimizers.append(opt)

    all_offloaders: List[_RingBufferOffloadMixin] = [*lw_offloaders, *dist_offloaders]
    if len(all_offloaders) < 2:
        return None

    timers = config.timers
    if timers is not None:
        timers('optimizer-inner-step', log_level=1).start(barrier=config.barrier_with_L1_time)

    compute = torch.cuda.current_stream()
    device = torch.device("cuda", torch.cuda.current_device())
    shared_h2d = all_offloaders[0]._h2d_stream

    opt_groups: Dict[_RingBufferOffloadMixin, List[dict]] = {}
    opt_updates: Dict[_RingBufferOffloadMixin, Dict[int, dict]] = {}
    opt_slots: Dict[_RingBufferOffloadMixin, List[_RingSlot]] = {}
    opt_pools: List[torch.Tensor] = []
    lw_entries: List[Tuple[_RingBufferOffloadMixin, _StepUnit, _RingSlot]] = []
    head_dist_entries: List[Tuple[_RingBufferOffloadMixin, _StepUnit, _RingSlot]] = []
    tail_dist_entries: List[Tuple[_RingBufferOffloadMixin, _StepUnit, _RingSlot]] = []

    try:
        # 1. Plan units, step GPU-resident (non-offloaded) params, and allocate per-offloader rings.
        for opt in all_offloaders:
            if opt.is_stub_optimizer:
                continue
            groups = opt.optimizer.param_groups
            opt_groups[opt] = groups
            opt_updates[opt] = {}
            off_units, res_units, slot_numel, state1_numel, cpu_model_numel = (
                opt._build_step_units(groups)
            )
            for unit in res_units:
                update = opt._run_inner(groups, unit.group_index, unit.params)
                opt_updates[opt].setdefault(unit.group_index, update)
                for p in unit.params:
                    target = opt._model_target.get(p)
                    if target is not None and target.data_ptr() != p.data_ptr():
                        target.data.copy_(p.data.view(target.shape))
            if not off_units:
                continue
            num_slots = min(opt._num_slots, len(off_units))
            slots, pools = opt._alloc_ring_slots(
                num_slots, slot_numel, state1_numel, cpu_model_numel, device
            )
            opt_slots[opt] = slots
            opt_pools.extend(pools)
            if isinstance(opt, CPUOffloadFloat16Optimizer):
                target_list = lw_entries
            elif len(off_units) <= num_slots:
                # Non-wrapping DO (e.g. 1-2 emb/LM-head shards): never stalls shared_h2d waiting
                # for its own slot reuse before LW u1 can be prefetched.
                target_list = head_dist_entries
            else:
                target_list = tail_dist_entries
            for idx, unit in enumerate(off_units):
                target_list.append((opt, unit, slots[idx % num_slots]))

        # 2. Build unified interleaved schedule:
        #    Keep LW[0] first (small cold-start H2D whose Newton-Schulz hides DO + LW[1] H2D) and
        #    LW[-1] last (hides any final DO D2H). Interleave DO units one per gap between LW units
        #    so back-to-back large DO D2Hs (e.g. emb + LM head) do not pile up on the D2H DMA
        #    engine and stall LW slot reuse, and wrapping DOs (e.g. tiny 1-D Adam) never wrap a
        #    2-slot ring back-to-back before an LW unit.
        dist_entries = [*head_dist_entries, *tail_dist_entries]
        if len(lw_entries) >= 2 and dist_entries:
            num_gaps = len(lw_entries) - 1
            gaps: List[List[Tuple[_RingBufferOffloadMixin, _StepUnit, _RingSlot]]] = [
                [] for _ in range(num_gaps)
            ]
            # Place non-wrapping DO units (emb/head) in the earliest gaps, then spread any
            # wrapping DO units across the remaining gaps (cycling from the last gap if needed).
            for i, entry in enumerate(dist_entries):
                gap_idx = i if i < num_gaps else (num_gaps - 1)
                gaps[gap_idx].append(entry)
            schedule = []
            for gap_idx in range(num_gaps):
                schedule.append(lw_entries[gap_idx])
                schedule.extend(gaps[gap_idx])
            schedule.append(lw_entries[-1])
        elif lw_entries:
            schedule = [lw_entries[0], *dist_entries]
        else:
            schedule = dist_entries

        # 3. Single unified ping-pong pipeline with automatic multi-slot H2D lookahead:
        #    stage every upcoming unit whose target slot is not currently held by an uncomputed unit.
        if schedule:
            init_done = torch.cuda.Event()
            init_done.record(compute)
            with torch.cuda.stream(shared_h2d):
                shared_h2d.wait_event(init_done)

            next_to_stage = 0
            in_flight_slots: set = set()

            def _prefetch_ready() -> None:
                nonlocal next_to_stage
                while next_to_stage < len(schedule):
                    n_opt, n_unit, n_slot = schedule[next_to_stage]
                    if n_slot in in_flight_slots:
                        break
                    n_opt._stage_into_slot(n_unit, n_slot, h2d_stream=shared_h2d)
                    in_flight_slots.add(n_slot)
                    next_to_stage += 1

            _prefetch_ready()
            for opt, unit, slot in schedule:
                opt._compute_slot(unit, slot, opt_groups[opt], opt_updates[opt], compute)
                opt._write_back_slot(unit, slot, compute)
                in_flight_slots.remove(slot)
                _prefetch_ready()

        # 4. Groups with no active params still receive group-level updates (e.g. group["step"]).
        for opt, groups in opt_groups.items():
            updates = opt_updates[opt]
            for g_idx in range(len(groups)):
                if g_idx not in updates:
                    updates[g_idx] = opt._run_inner(groups, g_idx, [])

        # 5. Step any non-offloaded sibling optimizers (if present).
        success = True
        for opt in other_optimizers:
            success &= opt.step_with_ready_grads()

        if timers is not None:
            timers('optimizer-inner-step').stop()

        # 6. Trigger post-step param sync while the final D2H tail drains in the background.
        if timers is not None:
            timers('params-all-gather', log_level=1).start(barrier=config.barrier_with_L1_time)
        for lw in lw_parents:
            if not lw.overlap_param_gather:
                if lw.use_buffer_param_sync:
                    lw.start_param_sync_for_bucket_group_subset()
                else:
                    lw.allgather_params()
        for dist_opt in dist_offloaders:
            if not dist_opt.ddp_config.overlap_param_gather:
                dist_opt.start_param_sync_for_bucket_group_subset()
        if timers is not None:
            timers('params-all-gather').stop()
    finally:
        for opt, groups in opt_groups.items():
            opt.optimizer.param_groups = groups
        for slots in opt_slots.values():
            for slot in slots:
                if slot.d2h_done is not None:
                    compute.wait_event(slot.d2h_done)
                elif slot.h2d_done is not None:
                    compute.wait_event(slot.h2d_done)
                slot.main_views.clear()
                slot.state_views.clear()
                slot.overflow_d2h.clear()
                slot.cpu_model_d2h.clear()
        opt_slots.clear()
        opt_pools.clear()

    for opt, updates in opt_updates.items():
        groups = opt_groups[opt]
        for g_idx, update in updates.items():
            groups[g_idx].update(update)

    return success
