# Copyright (c) 2026, Swiss AI Initiative. All rights reserved.

"""Tests for --muon-cpu-offload (2-slot GPU ring buffer in compact LayerWise mode)."""

import argparse
import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import HAVE_EMERGING_OPTIMIZERS
from megatron.core.optimizer.cpu_offloading.muon_offload import (
    CPUOffloadDistributedOptimizer,
    CPUOffloadFloat16Optimizer,
    _MappedHostArena,
)
from megatron.core.optimizer.layer_wise_optimizer import (
    LayerWiseDistributedOptimizer,
    tag_params_for_buffer_routing,
)
from megatron.core.optimizer.md_decoupling import (
    MDDecoupling,
    _md_init_state_fn,
    get_megatron_mddecoupling_optimizer,
    md_dim0_sharded_param_predicate,
    md_layer_wise_param_predicate,
)
from megatron.core.optimizer.muon import get_megatron_muon_optimizer, muon_manages_param
from megatron.core.optimizer.optimizer import ChainedOptimizer, Float16OptimizerWithFloat16Params
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
requires_eo = pytest.mark.skipif(not HAVE_EMERGING_OPTIMIZERS, reason="needs emerging_optimizers")


class _NoProcessGroups:
    tp = None
    expt_tp = None


def _make_params(shapes=None, cpu_model_param=False, seed=1234):
    torch.manual_seed(seed)
    if shapes is None:
        shapes = [(64, 32), (48, 64), (16, 48), (96, 16)]
    params = []
    for i, shape in enumerate(shapes):
        data = torch.randn(shape, device="cuda") * 0.05
        p = nn.Parameter(data.bfloat16())
        if cpu_model_param and i == 1:
            p = nn.Parameter(p.data.cpu().pin_memory())
        params.append(p)
    return params


def _set_grads(params, step):
    gen = torch.Generator(device="cuda").manual_seed(100 + step)
    for p in params:
        grad = torch.randn(p.shape, device="cuda", generator=gen)
        p.main_grad = grad if p.is_cuda else grad.cpu().pin_memory()


def _config(ns_batch_size=1):
    return OptimizerConfig(
        optimizer="md_decoupling",
        lr=0.02,
        bf16=True,
        muon_cpu_offload=True,
        muon_ns_batch_size=ns_batch_size,
    )


def _groups(params):
    keys = {"lr_mult": 1.0, "is_expert_parallel": False, "is_decoupled_lr": False}
    mid = max(1, len(params) // 2)
    return [
        {"params": params[:mid], "lr": 0.02, "weight_decay": 0.1, "wd_mult": 1.0, **keys},
        {"params": params[mid:], "lr": 0.01, "weight_decay": 0.0, "wd_mult": 0.0, **keys},
    ]


def _build_md(params, use_orthogonal_updates, gains_mode, hypersphere_mode=None, batched_step_size=1):
    groups = _groups(params)
    return MDDecoupling(
        groups,
        lr=0.02,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        use_orthogonal_updates=use_orthogonal_updates,
        hypersphere_mode=hypersphere_mode,
        hypersphere_gains_mode=gains_mode,
        batched_step_size=batched_step_size,
        pg_collection=_NoProcessGroups(),
    )


def _build_muon(params, ns_batch_size=1):
    from megatron.core.optimizer.muon import TensorParallelMuon

    groups = _groups(params)
    return TensorParallelMuon(
        groups, lr=0.02, weight_decay=0.1, pg_collection=None, ns_batch_size=ns_batch_size
    )


def _muon_init_state_fn(opt, config=None):
    for group in opt.param_groups:
        for p in group["params"]:
            if len(opt.state[p]) == 0:
                opt.state[p]["momentum_buffer"] = torch.zeros_like(p.data)


def _run_float16(build, init_state_fn, offload, steps=3, shapes=None, cpu_model_param=False, ns_batch_size=1):
    params = _make_params(shapes=shapes, cpu_model_param=cpu_model_param)
    inner = build(params)
    config = _config(ns_batch_size=ns_batch_size)
    wrapper_cls = CPUOffloadFloat16Optimizer if offload else Float16OptimizerWithFloat16Params
    optimizer = wrapper_cls(inner, config, None, init_state_fn)
    for step in range(steps):
        _set_grads(params, step)
        optimizer.prepare_grads()
        optimizer.step_with_ready_grads()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    return params, optimizer


def _snapshot(params, optimizer):
    inner = optimizer.optimizer
    out = {"model": [p.detach().float().cpu() for p in params]}
    main_params = [p for g in inner.param_groups for p in g["params"]]
    out["main"] = [p.detach().cpu() for p in main_params]
    out["groups"] = [
        {k: v for k, v in g.items() if k != "params"} for g in inner.param_groups
    ]
    out["state"] = []
    for p in main_params:
        st = inner.state.get(p, {})
        out["state"].append(
            {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in st.items()}
        )
    return out


def _assert_snapshots_equal(got, ref, atol=0.0, rtol=0.0):
    assert got["groups"] == ref["groups"]
    for label in ("model", "main"):
        assert len(got[label]) == len(ref[label])
        for i, (a, b) in enumerate(zip(got[label], ref[label])):
            if atol == 0.0 and rtol == 0.0:
                assert torch.equal(a, b), f"{label}[{i}] max diff {(a - b).abs().max().item()}"
            else:
                torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    assert len(got["state"]) == len(ref["state"])
    for i, (gs, rs) in enumerate(zip(got["state"], ref["state"])):
        assert set(gs.keys()) == set(rs.keys()), f"state[{i}] keys {gs.keys()} != {rs.keys()}"
        for key in rs:
            a, b = gs[key], rs[key]
            if isinstance(a, torch.Tensor):
                if atol == 0.0 and rtol == 0.0:
                    assert torch.equal(a, b), (
                        f"state[{i}][{key}] max diff {(a - b).abs().max().item()}"
                    )
                else:
                    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
            else:
                assert a == b


# ------------------------------------------------------------------ Arena & unit tests


@requires_cuda
def test_mapped_host_arena_is_pinned_and_zero_hbm():
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    arena = _MappedHostArena(min_chunk_bytes=4 * 1024 * 1024)
    t = arena.empty((512, 512), torch.float32)
    after = torch.cuda.memory_allocated()
    assert t.is_cuda
    assert after == before, f"arena should use 0 B of PyTorch CUDA HBM, used {after - before}"

    cpu_v = arena.cpu_view(t)
    assert not cpu_v.is_cuda
    assert cpu_v.is_pinned(), "mapped host cpu_view must be recognized as pinned for async DMA"
    assert cpu_v.data_ptr() == t.data_ptr()

    # Round-trip async H2D / D2H via cpu_view.
    gpu_buf = torch.randn((512, 512), dtype=torch.float32, device="cuda")
    cpu_v.copy_(gpu_buf, non_blocking=True)
    torch.cuda.synchronize()
    assert torch.equal(t.cpu(), gpu_buf.cpu())


@requires_cuda
@requires_eo
@pytest.mark.parametrize(
    "use_orth,gains_mode,hypersphere_mode",
    [
        (True, "rowcol", "row"),
        (True, None, "flat"),
        (False, "rowcol", "row"),
        (False, None, None),
    ],
)
def test_cpu_offload_float16_md_decoupling_bit_identical(use_orth, gains_mode, hypersphere_mode):
    build = lambda ps: _build_md(ps, use_orth, gains_mode, hypersphere_mode)
    ref_p, ref_opt = _run_float16(build, _md_init_state_fn, offload=False)
    got_p, got_opt = _run_float16(build, _md_init_state_fn, offload=True)
    _assert_snapshots_equal(_snapshot(got_p, got_opt), _snapshot(ref_p, ref_opt))


@requires_cuda
@requires_eo
def test_cpu_offload_float16_md_batched_packing_in_max_param_slot():
    # One big dense param (128x64 = 8192) + six small same-shape experts (32x32 = 1024).
    # Each slot fits up to 8192 // 1024 = 8 experts -> batched_step_size=4 fits completely in one slot!
    shapes = [(128, 64)] + [(32, 32)] * 6
    build = lambda ps: MDDecoupling(
        [{"params": ps, "lr": 0.02, "weight_decay": 0.1, "lr_mult": 1.0, "wd_mult": 1.0,
          "is_expert_parallel": False, "is_decoupled_lr": False}],
        lr=0.02,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        use_orthogonal_updates=True,
        hypersphere_mode="row",
        hypersphere_gains_mode="rowcol",
        batched_step_size=4,
        pg_collection=_NoProcessGroups(),
    )
    ref_p, ref_opt = _run_float16(build, _md_init_state_fn, offload=False, shapes=shapes, ns_batch_size=4)
    got_p, got_opt = _run_float16(build, _md_init_state_fn, offload=True, shapes=shapes, ns_batch_size=4)

    # Verify unit planner actually packed the 6 experts into batches of [4, 2] within slot_numel=8192.
    _set_grads(got_p, 99)
    got_opt.prepare_grads()
    units, res_units, slot_numel, _, _ = got_opt._build_step_units(got_opt.optimizer.param_groups)
    assert not res_units
    assert slot_numel == 128 * 64
    assert [len(u.params) for u in units] == [1, 4, 2]
    assert all(u.total_numel <= slot_numel for u in units)
    got_opt.zero_grad()

    _assert_snapshots_equal(_snapshot(got_p, got_opt), _snapshot(ref_p, ref_opt))


@requires_cuda
@requires_eo
def test_cpu_offload_float16_md_batched_expert_only_full_batch():
    # Expert-only optimizer (all params 32x32 = 1024): slot_numel must grow to fit batched_step_size=4
    # (4096 elems) instead of clamping chunk_size down to 1.
    shapes = [(32, 32)] * 6
    build = lambda ps: MDDecoupling(
        [{"params": ps, "lr": 0.02, "weight_decay": 0.1, "lr_mult": 1.0, "wd_mult": 1.0,
          "is_expert_parallel": False, "is_decoupled_lr": False}],
        lr=0.02,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        use_orthogonal_updates=True,
        hypersphere_mode="row",
        hypersphere_gains_mode="rowcol",
        batched_step_size=4,
        pg_collection=_NoProcessGroups(),
    )
    ref_p, ref_opt = _run_float16(build, _md_init_state_fn, offload=False, shapes=shapes, ns_batch_size=4)
    got_p, got_opt = _run_float16(build, _md_init_state_fn, offload=True, shapes=shapes, ns_batch_size=4)

    _set_grads(got_p, 99)
    got_opt.prepare_grads()
    units, _, slot_numel, _, _ = got_opt._build_step_units(got_opt.optimizer.param_groups)
    assert slot_numel == 4 * 32 * 32
    assert [len(u.params) for u in units] == [4, 2]
    assert all(u.total_numel <= slot_numel for u in units)
    got_opt.zero_grad()

    _assert_snapshots_equal(_snapshot(got_p, got_opt), _snapshot(ref_p, ref_opt))


@requires_cuda
@requires_eo
def test_cpu_offload_float16_md_batched_capped_by_slot_numel(monkeypatch, caplog):
    # With _MAX_BATCH_SLOT_NUMEL=2048 and experts 32x32=1024, cap = 2048 // 1024 = 2 < batched_step_size=4.
    # Verify chunking splits to [1, 2, 2, 1] and logs a one-time warning across multiple steps.
    import logging
    from megatron.core.optimizer.cpu_offloading import muon_offload as muon_offload_mod

    monkeypatch.setattr(muon_offload_mod, "_MAX_BATCH_SLOT_NUMEL", 64 * 32)
    shapes = [(64, 32)] + [(32, 32)] * 5
    build = lambda ps: MDDecoupling(
        [{"params": ps, "lr": 0.02, "weight_decay": 0.1, "lr_mult": 1.0, "wd_mult": 1.0,
          "is_expert_parallel": False, "is_decoupled_lr": False}],
        lr=0.02,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        use_orthogonal_updates=True,
        hypersphere_mode="row",
        hypersphere_gains_mode="rowcol",
        batched_step_size=4,
        pg_collection=_NoProcessGroups(),
    )
    ref_p, ref_opt = _run_float16(build, _md_init_state_fn, offload=False, shapes=shapes, ns_batch_size=4)
    with caplog.at_level(logging.WARNING, logger=muon_offload_mod.logger.name):
        got_p, got_opt = _run_float16(build, _md_init_state_fn, offload=True, shapes=shapes, ns_batch_size=4)

    cap_warnings = [r for r in caplog.records if "capping batched Newton-Schulz chunk size" in r.message]
    assert len(cap_warnings) == 1

    _set_grads(got_p, 99)
    got_opt.prepare_grads()
    units, _, slot_numel, _, _ = got_opt._build_step_units(got_opt.optimizer.param_groups)
    assert slot_numel == 64 * 32
    assert [len(u.params) for u in units] == [1, 2, 2, 1]
    assert all(u.total_numel <= slot_numel for u in units)
    got_opt.zero_grad()

    # Different NS batch chunking (2 vs 4) can differ by BF16 GEMM rounding.
    _assert_snapshots_equal(
        _snapshot(got_p, got_opt), _snapshot(ref_p, ref_opt), atol=1e-2, rtol=1e-2
    )


@requires_cuda
@requires_eo
@pytest.mark.parametrize("ns_batch_size", [1, 4])
def test_cpu_offload_float16_tensor_parallel_muon(ns_batch_size):
    shapes = [(128, 64)] + [(32, 32)] * 6
    build = lambda ps: _build_muon(ps, ns_batch_size=ns_batch_size)
    ref_p, ref_opt = _run_float16(
        build, _muon_init_state_fn, offload=False, shapes=shapes, ns_batch_size=ns_batch_size
    )
    got_p, got_opt = _run_float16(
        build, _muon_init_state_fn, offload=True, shapes=shapes, ns_batch_size=ns_batch_size
    )
    _assert_snapshots_equal(_snapshot(got_p, got_opt), _snapshot(ref_p, ref_opt))


@requires_cuda
@requires_eo
def test_cpu_offload_float16_cpu_model_param():
    build = lambda ps: _build_md(ps, True, "rowcol", "row")
    ref_p, ref_opt = _run_float16(build, _md_init_state_fn, offload=False, cpu_model_param=True)
    got_p, got_opt = _run_float16(build, _md_init_state_fn, offload=True, cpu_model_param=True)
    _assert_snapshots_equal(_snapshot(got_p, got_opt), _snapshot(ref_p, ref_opt))


@requires_cuda
@requires_eo
def test_cpu_offload_float16_state_dict_and_rl_helpers():
    build = lambda ps: _build_md(ps, True, "rowcol", "row")
    params_a, opt_a = _run_float16(build, _md_init_state_fn, offload=True, steps=2)
    saved = copy.deepcopy(opt_a.state_dict())

    params_b = _make_params()
    opt_b = CPUOffloadFloat16Optimizer(build(params_b), _config(), None, _md_init_state_fn)
    opt_b.init_state_fn(opt_b.optimizer, opt_b.config)
    opt_b.load_state_dict(saved)

    # Every offloaded main param and exp_avg must remain bound inside opt_b._arena.
    for main_p, home in opt_b._main_home.items():
        assert main_p.data.data_ptr() == home.data_ptr()
        assert opt_b._arena.cpu_view(main_p.data).is_pinned()
        exp_avg = opt_b.optimizer.state[main_p]["exp_avg"]
        assert exp_avg.data_ptr() == opt_b._state_homes[main_p]["exp_avg"].data_ptr()

    # Exercise RL offload_to_cpu / restore_from_cpu helpers.
    opt_b.offload_to_cpu()
    opt_b.restore_from_cpu()

    # Run one more step on both and verify bit-identical continuation.
    for p_a, p_b in zip(params_a, params_b):
        p_b.data.copy_(p_a.data)
    _set_grads(params_a, 2)
    _set_grads(params_b, 2)
    opt_a.prepare_grads()
    opt_b.prepare_grads()
    opt_a.step_with_ready_grads()
    opt_b.step_with_ready_grads()
    torch.cuda.synchronize()
    _assert_snapshots_equal(_snapshot(params_b, opt_b), _snapshot(params_a, opt_a))


@requires_cuda
@requires_eo
def test_ring_buffer_peak_hbm_bounded_by_two_slots():
    # 16 matrices of 1024x1024 -> 64 MiB main_param + 64 MiB exp_avg = 128 MiB fp32 state total.
    # 2-slot ring buffer uses 2 * (4 MiB main + 4 MiB exp_avg) = 16 MiB during step, 0 B outside.
    shapes = [(1024, 1024)] * 16
    params = _make_params(shapes=shapes)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_mem = torch.cuda.memory_allocated()

    inner = MDDecoupling(
        [{"params": params, "lr": 0.02, "weight_decay": 0.0, "lr_mult": 1.0, "wd_mult": 1.0,
          "is_expert_parallel": False, "is_decoupled_lr": False}],
        lr=0.02,
        weight_decay=0.0,
        betas=(0.9, 0.95),
        use_orthogonal_updates=True,
        hypersphere_mode="row",
        hypersphere_gains_mode=None,
        pg_collection=_NoProcessGroups(),
    )
    opt = CPUOffloadFloat16Optimizer(inner, _config(), None, _md_init_state_fn)
    torch.cuda.synchronize()
    post_init_delta = torch.cuda.memory_allocated() - base_mem
    assert post_init_delta < 1 * 1024 * 1024, (
        f"Expected ~0 B HBM for offloaded main params, got {post_init_delta / 2**20:.2f} MiB"
    )

    _set_grads(params, 0)
    opt.prepare_grads()
    torch.cuda.synchronize()
    pre_step_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    opt.step_with_ready_grads()
    torch.cuda.synchronize()
    peak_step_delta = torch.cuda.max_memory_allocated() - pre_step_mem
    post_step_delta = torch.cuda.memory_allocated() - pre_step_mem

    # Ring buffer freed at end of step -> post_step_delta ~ 0 B.
    assert post_step_delta < 1 * 1024 * 1024, (
        f"Ring buffer leaked HBM after step: {post_step_delta / 2**20:.2f} MiB"
    )
    # Peak delta during step must stay far below the 128 MiB full fp32 state size.
    assert peak_step_delta < 48 * 1024 * 1024, (
        f"Peak step HBM {peak_step_delta / 2**20:.2f} MiB exceeded 2-slot budget"
    )


# ------------------------------------------------------------------ Compact-mode distributed tests


class _CompactTestModel(nn.Module):
    """Toy model with embedding, LM head, 1-D LayerNorms/biases, dense 2-D matrices, and
    same-shape routed expert matrices to exercise LayerWise + dim0-sharded DistOpt + Adam DistOpt."""

    def __init__(self, num_experts: int = 6):
        super().__init__()
        self.embedding = nn.Embedding(32, 64)
        self.embedding.weight.is_embedding_or_output_parameter = True
        self.embedding.weight.is_md_embedding_parameter = True

        self.input_layernorm = nn.LayerNorm(64)
        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, 64)
        self.experts = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(num_experts)])
        self.final_layernorm = nn.LayerNorm(64)

        self.head = nn.Linear(64, 32, bias=False)
        self.head.weight.is_embedding_or_output_parameter = True
        self.head.weight.is_md_output_parameter = True


def _wrap_compact_ddp(
    model,
    pg_collection,
    layer_wise_predicate,
    dim0_sharded_predicate=None,
    param_layout="compact",
    overlap_param_gather=False,
):
    model.bfloat16().cuda()
    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True,
        overlap_grad_reduce=False,
        overlap_param_gather=overlap_param_gather,
        use_distributed_optimizer=True,
        bucket_size=4096,
    )
    transformer_config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        use_cpu_initialization=False,
        bf16=True,
    )
    tag_params_for_buffer_routing(
        [model],
        layer_wise_predicate,
        is_dim0_sharded=dim0_sharded_predicate,
        data_parallel_world_size=torch.distributed.get_world_size(pg_collection.dp_cp),
        ddp_config=ddp_config,
    )
    full_layout = LayerWiseDistributedOptimizer.compute_full_param_layout(
        list(model.parameters()),
        ddp_config.bucket_size,
        torch.distributed.get_world_size(pg_collection.dp_cp),
        ddp_config,
        expert_data_parallel_world_size=torch.distributed.get_world_size(pg_collection.expt_dp),
        param_layout=param_layout,
    )
    return DistributedDataParallel(
        transformer_config,
        ddp_config,
        model,
        pg_collection=pg_collection,
        full_param_layout=full_layout,
    )


def _init_dist_for_test():
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    return ProcessGroupCollection.use_mpu_process_groups()


@requires_cuda
@requires_eo
@pytest.mark.parametrize("hypersphere_embedding_mode", ["row", None])
@pytest.mark.parametrize("overlap_param_gather", [False, True])
def test_compact_mode_md_decoupling_offloads_layerwise_and_distopt(
    hypersphere_embedding_mode, overlap_param_gather
):
    pg_collection = _init_dist_for_test()
    try:
        torch.manual_seed(42)
        base_ref = _CompactTestModel()
        base_off = _CompactTestModel()
        base_off.load_state_dict(base_ref.state_dict())

        lw_pred = md_layer_wise_param_predicate()
        d0_pred = md_dim0_sharded_param_predicate(hypersphere_embedding_mode)

        ddp_ref = _wrap_compact_ddp(
            base_ref, pg_collection, lw_pred, d0_pred,
            param_layout="compact", overlap_param_gather=overlap_param_gather,
        )
        ddp_off = _wrap_compact_ddp(
            base_off, pg_collection, lw_pred, d0_pred,
            param_layout="compact", overlap_param_gather=overlap_param_gather,
        )

        def _make_cfg(offload):
            return OptimizerConfig(
                optimizer="md_decoupling",
                lr=0.02,
                min_lr=0.0,
                weight_decay=0.01,
                adam_beta1=0.9,
                adam_beta2=0.95,
                adam_eps=1e-8,
                bf16=True,
                use_distributed_optimizer=False,
                overlap_param_gather=overlap_param_gather,
                use_orthogonal_updates=True,
                hypersphere_mode="row",
                hypersphere_embedding_mode=hypersphere_embedding_mode,
                hypersphere_gains_mode="rowcol",
                muon_ns_batch_size=4,
                muon_cpu_offload=offload,
            )

        opt_ref = get_megatron_mddecoupling_optimizer(
            _make_cfg(False),
            [ddp_ref],
            layer_wise_distributed_optimizer=True,
            pg_collection=pg_collection,
        )
        opt_off = get_megatron_mddecoupling_optimizer(
            _make_cfg(True),
            [ddp_off],
            layer_wise_distributed_optimizer=True,
            pg_collection=pg_collection,
        )

        # Verify BOTH LayerWise and ALL sibling DistributedOptimizers use CPU offload wrappers.
        assert isinstance(opt_off, ChainedOptimizer)
        lw_subs = [o for o in opt_off.chained_optimizers if isinstance(o, LayerWiseDistributedOptimizer)]
        dist_subs = [o for o in opt_off.chained_optimizers if isinstance(o, CPUOffloadDistributedOptimizer)]
        assert len(lw_subs) == 1
        assert all(isinstance(c, CPUOffloadFloat16Optimizer) for c in lw_subs[0].chained_optimizers)
        expected_dist_count = 2 if hypersphere_embedding_mode is not None else 1
        assert len(dist_subs) == expected_dist_count, (
            f"Expected {expected_dist_count} CPUOffloadDistributedOptimizer(s), got {len(dist_subs)}"
        )
        # Verify 2-D+ params (emb + LM head) live in mapped host arenas while 1-D params stay on GPU.
        offloaded_dist_params = 0
        for d_opt in dist_subs:
            for model_group, shard_main_group in zip(
                d_opt.model_float16_groups, d_opt.shard_fp32_from_float16_groups
            ):
                for m_p, sm_p in zip(model_group, shard_main_group):
                    if m_p.ndim >= 2:
                        assert sm_p in d_opt._main_home
                        assert sm_p.data.data_ptr() == d_opt._main_home[sm_p].data_ptr()
                        assert d_opt._arena.cpu_view(sm_p.data).is_pinned()
                        offloaded_dist_params += 1
                    else:
                        assert sm_p not in d_opt._main_home
                        assert not d_opt._arena.contains(sm_p.data)
        assert offloaded_dist_params > 0

        rank = torch.distributed.get_rank()
        for step in range(3):
            if overlap_param_gather and step > 0:
                ddp_ref.start_param_sync(force_sync=True)
                ddp_off.start_param_sync(force_sync=True)
            ddp_ref.zero_grad_buffer()
            ddp_off.zero_grad_buffer()
            for idx, (pr, po) in enumerate(zip(ddp_ref.parameters(), ddp_off.parameters())):
                torch.manual_seed(1000 + step * 100 + idx + rank * 7)
                g = torch.randn(pr.shape, dtype=torch.float32, device="cuda") * 0.1
                pr.main_grad.copy_(g)
                po.main_grad.copy_(g)
            ddp_ref.finish_grad_sync()
            ddp_off.finish_grad_sync()

            opt_ref.step()
            opt_off.step()

        if overlap_param_gather:
            ddp_ref.start_param_sync(force_sync=True)
            ddp_off.start_param_sync(force_sync=True)
        torch.cuda.synchronize()

        for (name, pr), (_, po) in zip(ddp_ref.named_parameters(), ddp_off.named_parameters()):
            assert torch.equal(po.data, pr.data), (
                f"{name} mismatch: max diff {(po.data.float() - pr.data.float()).abs().max().item()}"
            )

        # Verify DistributedOptimizer state_dict / load_state_dict keeps states in host arena.
        for d_opt in dist_subs:
            sd = copy.deepcopy(d_opt.state_dict())
            d_opt.load_state_dict(sd)
            for p, homes in d_opt._state_homes.items():
                for key, home in homes.items():
                    assert d_opt.optimizer.state[p][key].data_ptr() == home.data_ptr()
    finally:
        Utils.destroy_model_parallel()


@requires_cuda
@requires_eo
def test_compact_mode_dist_muon_offloads_layerwise_and_distopt():
    pg_collection = _init_dist_for_test()
    try:
        torch.manual_seed(99)
        base_ref = _CompactTestModel()
        base_off = _CompactTestModel()
        base_off.load_state_dict(base_ref.state_dict())

        ddp_ref = _wrap_compact_ddp(
            base_ref, pg_collection, muon_manages_param, param_layout="compact"
        )
        ddp_off = _wrap_compact_ddp(
            base_off, pg_collection, muon_manages_param, param_layout="compact"
        )

        def _make_cfg(offload):
            return OptimizerConfig(
                optimizer="dist_muon",
                lr=0.02,
                min_lr=0.0,
                weight_decay=0.01,
                adam_beta1=0.9,
                adam_beta2=0.95,
                adam_eps=1e-8,
                bf16=True,
                use_distributed_optimizer=False,
                muon_ns_batch_size=4,
                muon_cpu_offload=offload,
            )

        opt_ref = get_megatron_muon_optimizer(
            _make_cfg(False),
            [ddp_ref],
            layer_wise_distributed_optimizer=True,
            pg_collection=pg_collection,
        )
        opt_off = get_megatron_muon_optimizer(
            _make_cfg(True),
            [ddp_off],
            layer_wise_distributed_optimizer=True,
            pg_collection=pg_collection,
        )

        assert isinstance(opt_off, ChainedOptimizer)
        assert isinstance(opt_off.chained_optimizers[0], LayerWiseDistributedOptimizer)
        assert isinstance(opt_off.chained_optimizers[0].chained_optimizers[0], CPUOffloadFloat16Optimizer)
        assert isinstance(opt_off.chained_optimizers[1], CPUOffloadDistributedOptimizer)

        rank = torch.distributed.get_rank()
        for step in range(3):
            ddp_ref.zero_grad_buffer()
            ddp_off.zero_grad_buffer()
            for idx, (pr, po) in enumerate(zip(ddp_ref.parameters(), ddp_off.parameters())):
                torch.manual_seed(2000 + step * 100 + idx + rank * 7)
                g = torch.randn(pr.shape, dtype=torch.float32, device="cuda") * 0.1
                pr.main_grad.copy_(g)
                po.main_grad.copy_(g)
            ddp_ref.finish_grad_sync()
            ddp_off.finish_grad_sync()
            opt_ref.step()
            opt_off.step()

        torch.cuda.synchronize()
        for (name, pr), (_, po) in zip(ddp_ref.named_parameters(), ddp_off.named_parameters()):
            assert torch.equal(po.data, pr.data), (
                f"{name} mismatch: max diff {(po.data.float() - pr.data.float()).abs().max().item()}"
            )
    finally:
        Utils.destroy_model_parallel()


@requires_cuda
@requires_eo
@pytest.mark.parametrize("param_layout", ["padded", None])
def test_muon_cpu_offload_rejects_non_compact_layouts(param_layout):
    pg_collection = _init_dist_for_test()
    try:
        model = _CompactTestModel(num_experts=2)
        if param_layout == "padded":
            ddp_model = _wrap_compact_ddp(
                model, pg_collection, muon_manages_param, param_layout="padded"
            )
        else:
            model.bfloat16().cuda()
            ddp_config = DistributedDataParallelConfig(
                grad_reduce_in_fp32=True, use_distributed_optimizer=False, bucket_size=4096
            )
            transformer_config = TransformerConfig(
                num_layers=1, hidden_size=64, num_attention_heads=4, bf16=True
            )
            ddp_model = DistributedDataParallel(
                transformer_config, ddp_config, model, pg_collection=pg_collection
            )

        cfg = OptimizerConfig(
            optimizer="dist_muon",
            lr=0.02,
            min_lr=0.0,
            bf16=True,
            use_distributed_optimizer=False,
            muon_cpu_offload=True,
        )
        with pytest.raises(ValueError, match="compact"):
            get_megatron_muon_optimizer(
                cfg,
                [ddp_model],
                layer_wise_distributed_optimizer=True,
                pg_collection=pg_collection,
            )
    finally:
        Utils.destroy_model_parallel()


def test_validate_args_requires_compact_mode():
    from megatron.training.arguments import parse_args, validate_args

    base_argv = [
        "--num-layers", "2",
        "--hidden-size", "64",
        "--num-attention-heads", "4",
        "--seq-length", "64",
        "--max-position-embeddings", "64",
        "--micro-batch-size", "1",
        "--global-batch-size", "1",
        "--lr", "0.001",
        "--bf16",
        "--optimizer", "dist_muon",
        "--muon-cpu-offload",
        "--tokenizer-type", "NullTokenizer",
        "--vocab-size", "128",
        "--train-iters", "10",
    ]
    # Compact mode succeeds.
    args_ok = parse_args(ignore_unknown_args=False) if False else None
    import sys

    old_argv = sys.argv
    try:
        sys.argv = ["test"] + base_argv + ["--layer-wise-param-layout", "compact"]
        args_ok = parse_args()
        validate_args(args_ok)

        # Padded mode fails.
        sys.argv = ["test"] + base_argv + ["--layer-wise-param-layout", "padded"]
        args_padded = parse_args()
        with pytest.raises(AssertionError, match="compact"):
            validate_args(args_padded)

        # Legacy mode (no --layer-wise-param-layout) fails.
        sys.argv = ["test"] + base_argv
        args_legacy = parse_args()
        with pytest.raises(AssertionError, match="compact"):
            validate_args(args_legacy)
    finally:
        sys.argv = old_argv


@requires_cuda
@requires_eo
def test_compact_mode_torch_dist_checkpoint_roundtrip(tmp_path_dist_ckpt):
    from megatron.core.dist_checkpointing import load, save
    from megatron.core.dist_checkpointing.mapping import ShardedTensor
    from megatron.core.transformer.module import MegatronModule
    from tests.unit_tests.dist_checkpointing import TempNamedDir

    class _CkptCompactModel(MegatronModule):
        def __init__(self, config: TransformerConfig):
            super().__init__(config=config)
            self.embedding = nn.Embedding(32, 64)
            self.embedding.weight.is_embedding_or_output_parameter = True
            self.embedding.weight.is_md_embedding_parameter = True
            self.input_layernorm = nn.LayerNorm(64)
            self.fc1 = nn.Linear(64, 128)
            self.fc2 = nn.Linear(128, 64)
            self.experts = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(4)])
            self.final_layernorm = nn.LayerNorm(64)
            self.head = nn.Linear(64, 32, bias=False)
            self.head.weight.is_embedding_or_output_parameter = True
            self.head.weight.is_md_output_parameter = True

        def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
            replica_id = (
                parallel_state.get_pipeline_model_parallel_rank(),
                parallel_state.get_tensor_model_parallel_rank(),
                parallel_state.get_data_parallel_rank(with_context_parallel=True),
            )
            return {
                name: ShardedTensor.from_rank_offsets(f"{prefix}{name}", param, replica_id=replica_id)
                for name, param in self.named_parameters()
            }

    pg_collection = _init_dist_for_test()
    try:
        def _build(seed):
            torch.manual_seed(seed)
            t_cfg = TransformerConfig(
                num_layers=1, hidden_size=64, num_attention_heads=4, bf16=True
            )
            mod = _CkptCompactModel(t_cfg)
            ddp = _wrap_compact_ddp(
                mod,
                pg_collection,
                md_layer_wise_param_predicate(),
                md_dim0_sharded_param_predicate("row"),
                param_layout="compact",
            )
            opt_cfg = OptimizerConfig(
                optimizer="md_decoupling",
                lr=0.02,
                min_lr=0.0,
                weight_decay=0.01,
                adam_beta1=0.9,
                adam_beta2=0.95,
                adam_eps=1e-8,
                bf16=True,
                use_distributed_optimizer=False,
                use_orthogonal_updates=True,
                hypersphere_mode="row",
                hypersphere_embedding_mode="row",
                hypersphere_gains_mode="rowcol",
                muon_ns_batch_size=4,
                muon_cpu_offload=True,
            )
            opt = get_megatron_mddecoupling_optimizer(
                opt_cfg,
                [ddp],
                use_gloo_process_groups=False,
                layer_wise_distributed_optimizer=True,
                pg_collection=pg_collection,
            )
            return ddp, opt

        def _step(ddp, opt, step_seed):
            rank = torch.distributed.get_rank()
            ddp.zero_grad_buffer()
            for idx, p in enumerate(ddp.parameters()):
                torch.manual_seed(step_seed + idx + rank * 7)
                p.main_grad.copy_(torch.randn(p.shape, dtype=torch.float32, device="cuda") * 0.1)
            ddp.finish_grad_sync()
            opt.step()

        metadata = {
            "distrib_optim_sharding_type": "dp_reshardable",
            "chained_optim_avoid_prefix": False,
        }

        with TempNamedDir(tmp_path_dist_ckpt / "muon_cpu_offload_compact_rt", sync=True) as ckpt_dir:
            ddp_a, opt_a = _build(seed=10)
            _step(ddp_a, opt_a, 100)
            _step(ddp_a, opt_a, 200)

            model_sd_a = ddp_a.sharded_state_dict()
            save(
                {
                    "model": model_sd_a,
                    "optimizer": opt_a.sharded_state_dict(model_sd_a, metadata=metadata),
                },
                ckpt_dir,
            )

            ddp_b, opt_b = _build(seed=99)
            model_sd_b = ddp_b.sharded_state_dict()
            load_optim_sd = opt_b.sharded_state_dict(model_sd_b, is_loading=True, metadata=metadata)
            loaded = load({"model": model_sd_b, "optimizer": load_optim_sd}, ckpt_dir)
            ddp_b.load_state_dict(loaded["model"], strict=False)
            opt_b.load_state_dict(loaded["optimizer"])

            # Verify every offloaded main param and state tensor still resides in its mapped host arena.
            for sub in opt_b.chained_optimizers:
                targets = (
                    sub.chained_optimizers
                    if isinstance(sub, LayerWiseDistributedOptimizer)
                    else [sub]
                )
                for off_opt in targets:
                    assert isinstance(
                        off_opt, (CPUOffloadFloat16Optimizer, CPUOffloadDistributedOptimizer)
                    )
                    for p, home in off_opt._main_home.items():
                        assert p.data.data_ptr() == home.data_ptr()
                        assert off_opt._arena.cpu_view(p.data).is_pinned()
                    for p, homes in off_opt._state_homes.items():
                        assert len(homes) > 0
                        for k, home in homes.items():
                            assert off_opt.optimizer.state[p][k].data_ptr() == home.data_ptr()

            # Continuing training after reload matches un-reloaded run.
            _step(ddp_a, opt_a, 300)
            _step(ddp_b, opt_b, 300)
            torch.cuda.synchronize()
            for (name, pa), (_, pb) in zip(ddp_a.named_parameters(), ddp_b.named_parameters()):
                torch.testing.assert_close(pa.data, pb.data, rtol=1e-3, atol=1e-4, msg=name)
    finally:
        Utils.destroy_model_parallel()


@requires_cuda
@requires_eo
def test_compact_mode_pp2_embedding_and_lm_head_offloaded():
    """On PP=2 (stage 0 has large embedding, stage 1 has large LM head), both stages offload
    their dim0-sharded DistributedOptimizer states to CPU with ~0 B steady-state HBM."""
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() < 2:
        pytest.skip("needs >= 2 ranks for PP=2")
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=2)
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    try:
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()

        class _StageModel(nn.Module):
            def __init__(self, is_first: bool):
                super().__init__()
                if is_first:
                    self.embedding = nn.Embedding(4096, 512)
                    self.embedding.weight.is_embedding_or_output_parameter = True
                    self.embedding.weight.is_md_embedding_parameter = True
                self.ln = nn.LayerNorm(512)
                self.fc = nn.Linear(512, 512, bias=False)
                if not is_first:
                    self.head = nn.Linear(512, 4096, bias=False)
                    self.head.weight.is_embedding_or_output_parameter = True
                    self.head.weight.is_md_output_parameter = True

        torch.manual_seed(77 + pp_rank)
        ddp = _wrap_compact_ddp(
            _StageModel(is_first=(pp_rank == 0)),
            pg_collection,
            md_layer_wise_param_predicate(),
            md_dim0_sharded_param_predicate("row"),
            param_layout="compact",
        )
        torch.cuda.synchronize()
        mem_before_opt = torch.cuda.memory_allocated()

        cfg = OptimizerConfig(
            optimizer="md_decoupling",
            lr=0.01,
            min_lr=0.0,
            weight_decay=0.01,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_eps=1e-8,
            bf16=True,
            use_distributed_optimizer=False,
            use_orthogonal_updates=True,
            hypersphere_mode="row",
            hypersphere_embedding_mode="row",
            hypersphere_gains_mode="rowcol",
            muon_cpu_offload=True,
        )
        opt = get_megatron_mddecoupling_optimizer(
            cfg, [ddp], layer_wise_distributed_optimizer=True, pg_collection=pg_collection
        )
        for p in ddp.parameters():
            p.main_grad.uniform_(-0.01, 0.01)
        opt.step()
        torch.cuda.synchronize()
        steady_opt_hbm = torch.cuda.memory_allocated() - mem_before_opt

        # Embedding/LM head alone is 4096*512 = 2M params -> 24 MiB of fp32 main+m+v per stage.
        # Offloaded steady-state HBM must stay well below 2 MiB (only tiny 1-D gains + scalars).
        assert steady_opt_hbm < 2 * 1024 * 1024, (
            f"PP rank {pp_rank} kept {steady_opt_hbm / 2**20:.2f} MiB of optimizer state on GPU"
        )
    finally:
        Utils.destroy_model_parallel()
