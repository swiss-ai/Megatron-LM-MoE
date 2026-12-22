# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""md_decoupling on the LayerWise param layout.

With the layout, DDP puts 2-D MDDecoupling matrices into shard-aligned LayerWise buffers,
hypersphere embedding/output matrices and 3-D expert tensors into dim0-sharded buffers
owned by a ``DistributedOptimizer(MDDecoupling)``, and the remaining params (biases, norms, or
external embeddings) into byte-level buffers owned by a ``DistributedOptimizer(Adam)``. These
tests check routing, dim0-sharded layout math, and step + logging equivalence with the legacy
LayerWise path across hypersphere modes, gains, tangential grad, preserve-init, TP>1, and EP>1.
"""

import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.param_and_grad_buffer import group_params_for_buffers
from megatron.core.optimizer import HAVE_EMERGING_OPTIMIZERS
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.layer_wise_optimizer import (
    LayerWiseDistributedOptimizer,
    is_managed_by_layer_wise_optimizer,
    tag_params_for_buffer_routing,
)
from megatron.core.optimizer.md_decoupling import (
    MDDecoupling,
    get_megatron_mddecoupling_optimizer,
    md_dim0_sharded_param_predicate,
    md_layer_wise_param_predicate,
    md_manages_param,
)
from megatron.core.optimizer.muon_logging import collect_md_gain_stats
from megatron.core.optimizer.optimizer import ChainedOptimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils


class _Model(nn.Module):
    """2-D weights (MDDecoupling), 1-D biases and LayerNorms (chained Adam / DistributedOptimizer),
    plus untied embedding & output layers (dim0-sharded MDDecoupling with a hypersphere embedding
    mode, else chained Adam)."""

    def __init__(
        self,
        tp_sharded_emb: bool = False,
        num_local_experts: int = 0,
        ep_size: int = 1,
        cpu_offload_experts: bool = False,
        offload_main_grad: bool = False,
        include_emb: bool = True,
        include_head: bool = True,
        force_ep_experts: bool = False,
    ):
        super().__init__()
        # 29 rows is non-divisible by dp=2, dp=4, and dp=8 while giving every rank >= 1 row.
        if include_emb:
            self.embedding = nn.Embedding(29, 64)
            self.embedding.weight.is_embedding_or_output_parameter = True
            self.embedding.weight.is_md_embedding_parameter = True
        self.input_layernorm = nn.LayerNorm(64)
        self.fc1 = nn.Linear(64, 48)
        self.pre_mlp_layernorm = nn.LayerNorm(48)
        self.fc2 = nn.Linear(48, 32)
        self.fc3 = nn.Linear(32, 16)
        self.final_layernorm = nn.LayerNorm(16)
        if include_head:
            self.head = nn.Linear(16, 29, bias=False)
            self.head.weight.is_embedding_or_output_parameter = True
            self.head.weight.is_md_output_parameter = True
        if tp_sharded_emb:
            for mod in (getattr(self, 'embedding', None), getattr(self, 'head', None)):
                if mod is not None:
                    mod.weight.tensor_model_parallel = True
                    mod.weight.partition_dim = 0
                    mod.weight.partition_stride = 1
        if num_local_experts > 0:
            self.experts = nn.Module()
            self.experts.weight1 = nn.Parameter(torch.randn(num_local_experts, 32, 16))
            self.experts.weight2 = nn.Parameter(torch.randn(num_local_experts, 16, 32))
            for w in (self.experts.weight1, self.experts.weight2):
                w.merged_offload_expert = True
                w.allreduce = False if force_ep_experts else (ep_size == 1)
                if cpu_offload_experts:
                    w.is_cpu_offloaded = True
                    w.use_cpu_offloaded_mgrad = offload_main_grad

    def forward(self, x):
        x = self.fc1(self.input_layernorm(x))
        x = self.fc2(F.relu(self.pre_mlp_layernorm(x)))
        x = self.final_layernorm(self.fc3(F.relu(x)))
        return self.head(x)


def _step_and_assert_match(
    model,
    optimizer,
    reference,
    reference_optimizer,
    pg_collection,
    *,
    seed: int = 5678,
    rtol=None,
    atol=None,
    run_grad_sync: bool = False,
):
    for param, ref_param in zip(model.parameters(), reference.parameters()):
        assert torch.equal(param.data, ref_param.data)

    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    ep_rank = parallel_state.get_expert_model_parallel_rank()
    dp_src = torch.distributed.get_process_group_ranks(pg_collection.dp_cp)[0]
    expt_dp_src = torch.distributed.get_process_group_ranks(pg_collection.expt_dp)[0]
    rank = torch.distributed.get_rank()
    for step in range(2):
        if run_grad_sync:
            model.zero_grad_buffer()
            reference.zero_grad_buffer()
        for idx, (param, ref_param) in enumerate(zip(model.parameters(), reference.parameters())):
            is_expert = not getattr(param, 'allreduce', True)
            grad_seed = seed + step * 100 + idx + tp_rank + (ep_rank * 17 if is_expert else 0)
            if run_grad_sync:
                # Per-rank grads so DDP reduce-scatter / all-reduce (including CPU buckets) is tested.
                torch.manual_seed(grad_seed + rank * 7)
                grad = torch.randn(param.main_grad.shape, dtype=param.main_grad.dtype, device='cuda')
            else:
                torch.manual_seed(grad_seed)
                grad = torch.randn(param.main_grad.shape, dtype=param.main_grad.dtype, device='cuda')
                group = pg_collection.expt_dp if is_expert else pg_collection.dp_cp
                src = expt_dp_src if is_expert else dp_src
                torch.distributed.broadcast(grad, src=src, group=group)
            param.main_grad.copy_(grad)
            ref_param.main_grad.copy_(grad)
        if run_grad_sync:
            for ddp_m in (model, reference):
                if ddp_m.ddp_config.overlap_grad_reduce:
                    ddp_m.start_grad_sync()
                ddp_m.finish_grad_sync()
        optimizer.step()
        reference_optimizer.step()
        for ddp_m in (model, reference):
            if ddp_m.ddp_config.overlap_param_gather:
                for bg in reversed(ddp_m.bucket_groups):
                    bg.finish_param_sync()
                for bg in reversed(ddp_m.expert_parallel_bucket_groups):
                    bg.finish_param_sync()

    close_kwargs = {} if rtol is None else dict(rtol=rtol, atol=atol)
    for (name, param), ref_param in zip(model.module.named_parameters(), reference.parameters()):
        torch.testing.assert_close(
            param.data, ref_param.data, msg=lambda s, n=name: f'{n}: {s}', **close_kwargs
        )
        group = (
            pg_collection.expt_dp if not getattr(param, 'allreduce', True) else pg_collection.dp_cp
        )
        local_cuda = param.data.cuda() if param.data.device.type == 'cpu' else param.data
        gathered = [torch.empty_like(local_cuda) for _ in range(group.size())]
        torch.distributed.all_gather(gathered, local_cuda, group=group)
        for other in gathered:
            assert torch.equal(other, gathered[0]), name


def _assert_logging_matches(
    optimizer, reference_optimizer, *, gains_mode: str, embedding_mode: str, rel: float = 1e-4
):
    kwargs = dict(
        per_layer=True,
        log_gains=True,
        log_sparsity=True,
        log_param_rms=True,
        log_norm_components=True,
        log_gain_abs_min=True,
        gain_near_zero_thresholds=[1e-3, 1.0],
    )
    stats = collect_md_gain_stats(optimizer, **kwargs)
    ref_stats = collect_md_gain_stats(reference_optimizer, **kwargs)
    assert set(stats.keys()) == set(ref_stats.keys())
    assert any('/gains/layernorm/flat/' in k for k in stats)
    emb_axis = 'flat' if gains_mode == 'flat' else 'row'
    emb_in_md = embedding_mode != 'external'
    assert any(f'/gains/embedding/{emb_axis}/' in k for k in stats) == emb_in_md
    assert any(f'/gains/output/{emb_axis}/' in k for k in stats) == emb_in_md
    for key in ref_stats:
        assert stats[key] == pytest.approx(ref_stats[key], rel=rel, abs=1e-5), key


def test_md_manages_param_rule():
    weight = nn.Parameter(torch.zeros(4, 3))
    bias = nn.Parameter(torch.zeros(4))
    embedding = nn.Parameter(torch.zeros(10, 3))
    embedding.is_embedding_or_output_parameter = True
    kda_decay = nn.Parameter(torch.zeros(2, 3))
    kda_decay.is_kda_decay_parameter = True
    merged_experts = nn.Parameter(torch.zeros(2, 4, 3))
    merged_experts.merged_offload_expert = True

    assert md_manages_param(weight, emb_in_md=False)
    assert not md_manages_param(bias, emb_in_md=False)
    assert not md_manages_param(embedding, emb_in_md=False)
    assert md_manages_param(embedding, emb_in_md=True)
    assert not md_manages_param(kda_decay, emb_in_md=True)
    assert md_manages_param(merged_experts, emb_in_md=False)

    # 'external' means the chained Adam owns the embedding, as with no mode set.
    assert not md_layer_wise_param_predicate()(embedding)
    assert not md_dim0_sharded_param_predicate('external')(embedding)
    assert md_dim0_sharded_param_predicate('row')(embedding)
    assert md_layer_wise_param_predicate()(weight)
    assert not md_dim0_sharded_param_predicate('row')(weight)
    # Muon's rule excludes embeddings as well.
    assert not is_managed_by_layer_wise_optimizer(embedding)


def test_tag_params_for_buffer_routing_uses_given_rule():
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    model[0].weight.is_embedding_or_output_parameter = True
    tag_params_for_buffer_routing(
        [model], md_layer_wise_param_predicate(), md_dim0_sharded_param_predicate('row')
    )
    assert not model[0].weight.is_managed_by_layer_wise_optimizer
    assert model[0].weight.dim0_sharded
    assert model[1].weight.is_managed_by_layer_wise_optimizer
    assert not model[1].weight.dim0_sharded
    assert not model[0].bias.is_managed_by_layer_wise_optimizer
    assert not model[0].bias.dim0_sharded

    tag_params_for_buffer_routing([model])  # default: Muon's rule
    assert not model[0].weight.is_managed_by_layer_wise_optimizer
    assert not model[0].weight.dim0_sharded
    assert model[1].weight.is_managed_by_layer_wise_optimizer


def test_dim0_sharded_layout_cuts_on_whole_slices():
    # Non-divisible 2-D V=25 at dp=4, H=3072 with busbw padding at dp=64, and 3-D expert tensors.
    for shape, dp_size, pad_busbw in [
        ((25, 16), 4, False),
        ((29, 16), 8, False),
        ((256, 3072), 64, True),
        ((5, 32, 16), 2, False),
        ((10, 256, 128), 4, True),
    ]:
        p = nn.Parameter(torch.empty(*shape, dtype=torch.bfloat16))
        p.dim0_sharded = True
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=True, pad_buckets_for_high_nccl_busbw=pad_busbw
        )
        assert DistributedOptimizer.can_dim0_shard_param(p, dp_size, ddp_config)
        layout = DistributedOptimizer._compute_per_buffer_param_layout(
            [p], bucket_size=None, data_parallel_world_size=dp_size, ddp_config=ddp_config
        )
        num_slices = shape[0]
        slice_width = 1
        for d in shape[1:]:
            slice_width *= d
        start, end, bucket_id = layout.param_index_map[p]
        assert (start, end, bucket_id) == (0, num_slices * slice_width, 0)
        b_start, b_end = layout.bucket_indices[0]
        assert b_start == 0
        assert b_end % dp_size == 0
        shard_numel = b_end // dp_size
        assert shard_numel % slice_width == 0
        slices_per_rank = shard_numel // slice_width
        assert (dp_size - 1) * slices_per_rank < num_slices
        assert dp_size * slices_per_rank >= num_slices


def test_dim0_sharded_layout_rejects_too_few_slices():
    p = nn.Parameter(torch.empty(5, 16, dtype=torch.bfloat16))
    p.dim0_sharded = True
    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
    assert not DistributedOptimizer.can_dim0_shard_param(p, 8, ddp_config)
    with pytest.raises(ValueError, match="too few dim-0 slices"):
        DistributedOptimizer._compute_per_buffer_param_layout(
            [p], bucket_size=None, data_parallel_world_size=8, ddp_config=ddp_config
        )


def test_dim0_sharded_3d_shared_bucket_packing():
    """SwiGLU 3-D expert (weight1, weight2) pairs pack into shared buckets with 0% padding at dp=12."""
    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)

    def _make_layers(num_local_experts: int, num_layers: int):
        params = []
        for _ in range(num_layers):
            w1 = nn.Parameter(torch.empty(num_local_experts, 64, 16, dtype=torch.bfloat16))
            w2 = nn.Parameter(torch.empty(num_local_experts, 16, 32, dtype=torch.bfloat16))
            for w in (w1, w2):
                w.merged_offload_expert = True
                w.dim0_sharded = True
            params.extend([w1, w2])
        return params

    # Production shape: E_local=16, 2 layers, expt_dp=12 -> 1 bucket/layer, 0% padding, 12/12 ranks.
    params_16 = _make_layers(16, 2)
    assert DistributedOptimizer.can_dim0_shard_params(params_16, 12, ddp_config)
    layout_12 = DistributedOptimizer._compute_per_buffer_param_layout(
        params_16, bucket_size=None, data_parallel_world_size=12, ddp_config=ddp_config
    )
    assert len(layout_12.bucket_indices) == 2
    for b_idx, (b_start, b_end) in enumerate(layout_12.bucket_indices):
        assert (b_end - b_start) == layout_12.per_bucket_numel_unpadded[b_idx]  # 0% padding
        shard_numel = (b_end - b_start) // 12
        assert shard_numel == 4 * 16 * 32  # 4*F*H: 2 weight1 experts or 4 weight2 experts

    # Power-of-2 expt_dp=16: each tensor divides dp cleanly -> stays 4 isolated 0%-pad buckets.
    assert DistributedOptimizer.can_dim0_shard_params(params_16, 16, ddp_config)
    layout_16 = DistributedOptimizer._compute_per_buffer_param_layout(
        params_16, bucket_size=None, data_parallel_world_size=16, ddp_config=ddp_config
    )
    assert len(layout_16.bucket_indices) == 4
    for b_idx, (b_start, b_end) in enumerate(layout_16.bucket_indices):
        assert (b_end - b_start) == layout_16.per_bucket_numel_unpadded[b_idx]

    # Odd E_local=5, expt_dp=4: individual weight1 fails, but (weight1, weight2) packs into 1 bucket.
    params_5 = _make_layers(5, 1)
    assert not DistributedOptimizer.can_dim0_shard_param(params_5[0], 4, ddp_config)
    assert DistributedOptimizer.can_dim0_shard_params(params_5, 4, ddp_config)
    layout_5 = DistributedOptimizer._compute_per_buffer_param_layout(
        params_5, bucket_size=None, data_parallel_world_size=4, ddp_config=ddp_config
    )
    assert len(layout_5.bucket_indices) == 1

    # Unpackable prime expt_dp=11 with 1 layer of 16 experts -> cleanly returns False.
    assert not DistributedOptimizer.can_dim0_shard_params(_make_layers(16, 1), 11, ddp_config)

    # 3-D expert tensor with too few experts for expt_dp falls back to LayerWise during tagging.
    mod = nn.Module()
    mod.small_expert = nn.Parameter(torch.empty(2, 32, 16, dtype=torch.bfloat16))
    mod.big_expert = nn.Parameter(torch.empty(7, 32, 16, dtype=torch.bfloat16))
    for w in (mod.small_expert, mod.big_expert):
        w.merged_offload_expert = True
        w.allreduce = False
    tag_params_for_buffer_routing(
        [mod],
        md_layer_wise_param_predicate(),
        md_dim0_sharded_param_predicate('row'),
        data_parallel_world_size=8,
        expert_data_parallel_world_size=4,
        ddp_config=ddp_config,
    )
    assert not mod.small_expert.dim0_sharded and mod.small_expert.is_managed_by_layer_wise_optimizer
    assert mod.big_expert.dim0_sharded and not mod.big_expert.is_managed_by_layer_wise_optimizer
    busbw_cfg = DistributedDataParallelConfig(
        use_distributed_optimizer=True, pad_buckets_for_high_nccl_busbw=True
    )
    assert not DistributedOptimizer.can_dim0_shard_param(
        nn.Parameter(torch.empty(9, 64, 32, dtype=torch.bfloat16)), 4, busbw_cfg
    )


def test_buffer_key_isolates_cpu_offloaded_params():
    gpu_like = nn.Parameter(torch.empty(4, 16, 8, dtype=torch.bfloat16))
    cpu_p = nn.Parameter(torch.empty(4, 16, 8, dtype=torch.bfloat16))
    cpu_p.is_cpu_offloaded = True
    cpu_p_mgrad = nn.Parameter(torch.empty(4, 16, 8, dtype=torch.bfloat16))
    cpu_p_mgrad.is_cpu_offloaded = True
    cpu_p_mgrad.use_cpu_offloaded_mgrad = True
    for p in (gpu_like, cpu_p, cpu_p_mgrad):
        p.allreduce = False
        p.dim0_sharded = True
    groups = group_params_for_buffers([gpu_like, cpu_p, cpu_p_mgrad], grad_reduce_in_fp32=True)
    assert len(groups) == 3
    flags = {(k.is_cpu_offloaded, k.use_cpu_offloaded_mgrad) for k in groups}
    assert flags == {(False, False), (True, False), (True, True)}


@pytest.mark.skipif(
    int(os.getenv('WORLD_SIZE', '1')) == 1, reason="Multi-rank test requires WORLD_SIZE > 1"
)
class TestMDDecouplingLayerWiseLayout:

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel()
        yield
        Utils.destroy_model_parallel()

    @staticmethod
    def _build(
        use_param_layout,
        use_orthogonal_updates,
        embedding_mode,
        hypersphere_gains_mode=None,
        gain_parametrization='direct',
        hypersphere_tangential_grad=False,
        hypersphere_preserve_init=False,
        tp_sharded_emb=False,
        num_local_experts=0,
        cpu_offload_experts=False,
        offload_main_grad=False,
        overlap_param_gather=False,
        layer_wise_param_layout='padded',
    ):
        # Same seed per TP/EP rank on every call, so the layout model and the legacy reference start
        # from the same raw weights; md normalizes them at optimizer init (copying normalized
        # weights into the reference would normalize them twice and round differently in bf16).
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        ep_rank = parallel_state.get_expert_model_parallel_rank()
        ep_size = parallel_state.get_expert_model_parallel_world_size()
        torch.manual_seed(
            1234 + (tp_rank if tp_sharded_emb else 0) + (ep_rank * 31 if num_local_experts else 0)
        )
        model = _Model(
            tp_sharded_emb=tp_sharded_emb,
            num_local_experts=num_local_experts,
            ep_size=ep_size,
            cpu_offload_experts=cpu_offload_experts,
            offload_main_grad=offload_main_grad,
        ).bfloat16()
        for p in model.parameters():
            if getattr(p, 'is_cpu_offloaded', False):
                p.data = p.data.pin_memory()
            else:
                p.data = p.data.cuda()
        if num_local_experts > 0:
            for p in model.parameters():
                if getattr(p, 'allreduce', True):
                    torch.distributed.broadcast(p.data, src=0)
        transformer_config = TransformerConfig(num_attention_heads=1, num_layers=1)
        if use_param_layout:
            from megatron.training.training import wrap_model_chunks_with_ddp

            ddp_config = DistributedDataParallelConfig(
                grad_reduce_in_fp32=True,
                overlap_grad_reduce=overlap_param_gather,
                overlap_param_gather=overlap_param_gather,
            )
            ddp_model = wrap_model_chunks_with_ddp(
                [model],
                transformer_config,
                ddp_config,
                use_layer_wise_distributed_optimizer=True,
                layer_wise_param_layout=layer_wise_param_layout,
                layer_wise_param_predicate=md_layer_wise_param_predicate(),
                dim0_sharded_param_predicate=md_dim0_sharded_param_predicate(embedding_mode),
            )[0]
        else:
            ddp_model = DistributedDataParallel(
                transformer_config,
                DistributedDataParallelConfig(
                    grad_reduce_in_fp32=True, use_distributed_optimizer=False
                ),
                model,
            )
        ddp_model.broadcast_params()

        config = OptimizerConfig(
            optimizer='md_decoupling',
            lr=0.01,
            # As the CLI default (--min-lr 0.0); md's gains LR schedule reads the group's min_lr.
            min_lr=0.0,
            weight_decay=0.01,
            bf16=True,
            use_distributed_optimizer=False,
            overlap_param_gather=overlap_param_gather if use_param_layout else False,
            clip_grad=0.0,
            use_orthogonal_updates=use_orthogonal_updates,
            muon_tp_mode='duplicated',
            hypersphere_embedding_mode=embedding_mode,
            hypersphere_gains_mode=hypersphere_gains_mode,
            hypersphere_gains_mode_embedding='inherit',
            gain_parametrization=gain_parametrization,
            hypersphere_tangential_grad=hypersphere_tangential_grad,
            hypersphere_preserve_init=hypersphere_preserve_init,
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(with_context_parallel=True)
        pg_collection.expt_dp = parallel_state.get_expert_data_parallel_group()
        optimizer = get_megatron_mddecoupling_optimizer(
            config,
            [ddp_model],
            use_gloo_process_groups=False,
            layer_wise_distributed_optimizer=True,
            pg_collection=pg_collection,
        )
        return ddp_model, optimizer, pg_collection

    @pytest.mark.parametrize('embedding_mode', ['external', 'row'])
    def test_routing(self, embedding_mode):
        ddp_model, optimizer, pg_collection = self._build(
            use_param_layout=True, use_orthogonal_updates=False, embedding_mode=embedding_mode
        )

        emb_in_md = embedding_mode != 'external'
        assert isinstance(optimizer, ChainedOptimizer)
        if emb_in_md:
            assert len(optimizer.chained_optimizers) == 3
            layer_wise, dim0_sharded_md, adam_distopt = optimizer.chained_optimizers
            assert isinstance(layer_wise, LayerWiseDistributedOptimizer)
            assert isinstance(dim0_sharded_md, DistributedOptimizer)
            assert isinstance(dim0_sharded_md.optimizer, MDDecoupling)
            assert isinstance(adam_distopt, DistributedOptimizer)
            dim0_sharded_params = {
                id(p) for buffer in dim0_sharded_md.buffers for p in buffer.params
            }
        else:
            assert len(optimizer.chained_optimizers) == 2
            layer_wise, adam_distopt = optimizer.chained_optimizers
            assert isinstance(layer_wise, LayerWiseDistributedOptimizer)
            assert isinstance(adam_distopt, DistributedOptimizer)
            dim0_sharded_md = None
            dim0_sharded_params = set()

        layer_wise_params = {id(p) for shard in layer_wise.dp_cp_params_list for p in shard}
        adam_distopt_params = {id(p) for buffer in adam_distopt.buffers for p in buffer.params}
        for name, param in ddp_model.module.named_parameters():
            is_emb_or_out = name in ('embedding.weight', 'head.weight')
            in_layer_wise = param.ndim == 2 and not is_emb_or_out
            in_dim0_sharded = is_emb_or_out and emb_in_md
            in_adam = not in_layer_wise and not in_dim0_sharded
            assert param.is_managed_by_layer_wise_optimizer == in_layer_wise, name
            assert param.dim0_sharded == in_dim0_sharded, name
            assert (id(param) in layer_wise_params) == in_layer_wise, name
            assert (id(param) in dim0_sharded_params) == in_dim0_sharded, name
            assert (id(param) in adam_distopt_params) == in_adam, name

        if emb_in_md:
            for p_name, p in (
                ('embedding.weight', ddp_model.module.embedding.weight),
                ('head.weight', ddp_model.module.head.weight),
            ):
                (buffer,) = [b for b in ddp_model.buffers if any(bp is p for bp in b.params)]
                assert buffer.ddp_config.use_distributed_optimizer, p_name
                assert buffer.param_data is not None, p_name
                gi, go = dim0_sharded_md.model_param_group_index_map[p]
                shard_main = dim0_sharded_md.optimizer.param_groups[gi]['params'][go]
                assert shard_main.ndim == 2, p_name
                assert shard_main.shape[1] == p.shape[1], p_name
                assert shard_main.shape[0] >= 1, p_name
                assert shard_main.dim0_shard_local_shape == tuple(p.shape), p_name
                assert shard_main.dim0_shard_group is pg_collection.dp_cp, p_name
                local_rows = torch.tensor([shard_main.shape[0]], device='cuda')
                torch.distributed.all_reduce(local_rows, group=pg_collection.dp_cp)
                assert local_rows.item() == p.shape[0], p_name

    @pytest.mark.parametrize(
        'embedding_mode,use_orthogonal_updates',
        [('external', False), ('row', False), ('col', False), ('flat', False), ('row', True)],
    )
    def test_steps_match_legacy_layer_wise(self, use_orthogonal_updates, embedding_mode):
        if use_orthogonal_updates and not HAVE_EMERGING_OPTIMIZERS:
            pytest.skip('emerging-optimizers is required for orthogonal updates')
        model, optimizer, pg_collection = self._build(True, use_orthogonal_updates, embedding_mode)
        reference, reference_optimizer, _ = self._build(
            False, use_orthogonal_updates, embedding_mode
        )
        _step_and_assert_match(model, optimizer, reference, reference_optimizer, pg_collection)

    @pytest.mark.parametrize(
        'embedding_mode,gains_mode,preserve_init',
        [
            ('row', 'rowcol', True),
            ('col', 'rowcol', False),
            ('flat', 'flat', True),
            ('external', 'rowcol', True),
        ],
    )
    def test_gains_tangential_and_logging_match_legacy(
        self, embedding_mode, gains_mode, preserve_init
    ):
        param_mode = 'softplus' if preserve_init else 'direct'
        common = dict(
            use_orthogonal_updates=False,
            embedding_mode=embedding_mode,
            hypersphere_gains_mode=gains_mode,
            gain_parametrization=param_mode,
            hypersphere_tangential_grad=True,
            hypersphere_preserve_init=preserve_init,
        )
        model, optimizer, pg_collection = self._build(True, **common)
        reference, reference_optimizer, _ = self._build(False, **common)
        _step_and_assert_match(
            model, optimizer, reference, reference_optimizer, pg_collection, rtol=1e-2, atol=1e-2
        )
        _assert_logging_matches(
            optimizer, reference_optimizer, gains_mode=gains_mode, embedding_mode=embedding_mode
        )


@pytest.mark.skipif(
    int(os.getenv('WORLD_SIZE', '1')) < 4, reason="TP=2 x DP>=2 test requires WORLD_SIZE >= 4"
)
class TestMDDecouplingDim0ShardedTP:

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(tensor_model_parallel_size=2)
        yield
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize('embedding_mode,gains_mode', [('col', 'rowcol'), ('flat', 'flat')])
    def test_tp2_dp2_matches_legacy_layer_wise(self, embedding_mode, gains_mode):
        common = dict(
            use_orthogonal_updates=False,
            embedding_mode=embedding_mode,
            hypersphere_gains_mode=gains_mode,
            gain_parametrization='softplus',
            hypersphere_tangential_grad=True,
            hypersphere_preserve_init=True,
            tp_sharded_emb=True,
        )
        model, optimizer, pg_collection = TestMDDecouplingLayerWiseLayout._build(True, **common)
        reference, reference_optimizer, _ = TestMDDecouplingLayerWiseLayout._build(False, **common)
        _step_and_assert_match(
            model,
            optimizer,
            reference,
            reference_optimizer,
            pg_collection,
            seed=9000,
            rtol=1e-2,
            atol=1e-2,
        )
        _assert_logging_matches(
            optimizer, reference_optimizer, gains_mode=gains_mode, embedding_mode=embedding_mode
        )


@pytest.mark.skipif(
    int(os.getenv('WORLD_SIZE', '1')) < 4, reason="EP=2 x expt_dp>=2 test requires WORLD_SIZE >= 4"
)
class TestMDDecouplingMergedExpertSliceSharded:

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel(expert_model_parallel_size=2)
        yield
        Utils.destroy_model_parallel()

    def test_routing_and_3d_views(self):
        ddp_model, optimizer, pg_collection = TestMDDecouplingLayerWiseLayout._build(
            True,
            use_orthogonal_updates=False,
            embedding_mode='row',
            hypersphere_gains_mode='rowcol',
            gain_parametrization='softplus',
            hypersphere_preserve_init=True,
            num_local_experts=5,
        )
        assert isinstance(optimizer, ChainedOptimizer)
        # 4-way chain: LayerWise, dense DistOpt(MD), expert DistOpt(MD), DistOpt(Adam).
        assert len(optimizer.chained_optimizers) == 4
        layer_wise, dense_md, expert_md, adam_opt = optimizer.chained_optimizers
        assert isinstance(layer_wise, LayerWiseDistributedOptimizer)
        assert isinstance(dense_md, DistributedOptimizer) and isinstance(
            dense_md.optimizer, MDDecoupling
        )
        assert isinstance(expert_md, DistributedOptimizer) and isinstance(
            expert_md.optimizer, MDDecoupling
        )
        assert isinstance(adam_opt, DistributedOptimizer)

        owned_any = False
        for w in (ddp_model.module.experts.weight1, ddp_model.module.experts.weight2):
            assert w.dim0_sharded and not w.is_managed_by_layer_wise_optimizer
            if w in expert_md.model_param_group_index_map:
                owned_any = True
                gi, go = expert_md.model_param_group_index_map[w]
                shard_main = expert_md.optimizer.param_groups[gi]['params'][go]
                assert shard_main.ndim == 3 and shard_main.shape[1:] == w.shape[1:]
                assert shard_main.dim0_shard_group is pg_collection.expt_dp
                assert shard_main.merged_offload_expert
                n_local = shard_main.shape[0]
            else:
                n_local = 0
            local_e = torch.tensor([n_local], device='cuda')
            torch.distributed.all_reduce(local_e, group=pg_collection.expt_dp)
            assert local_e.item() == 5
        assert owned_any

    @pytest.mark.parametrize(
        'use_orthogonal_updates,gains_mode', [(False, 'rowcol'), (True, 'flat')]
    )
    def test_steps_and_logging_match_legacy_layer_wise(self, use_orthogonal_updates, gains_mode):
        if use_orthogonal_updates and not HAVE_EMERGING_OPTIMIZERS:
            pytest.skip('emerging-optimizers is required for orthogonal updates')
        common = dict(
            use_orthogonal_updates=use_orthogonal_updates,
            embedding_mode='row',
            hypersphere_gains_mode=gains_mode,
            gain_parametrization='softplus',
            hypersphere_tangential_grad=True,
            hypersphere_preserve_init=True,
            num_local_experts=5,
        )
        model, optimizer, pg_collection = TestMDDecouplingLayerWiseLayout._build(True, **common)
        reference, reference_optimizer, _ = TestMDDecouplingLayerWiseLayout._build(False, **common)
        _step_and_assert_match(
            model,
            optimizer,
            reference,
            reference_optimizer,
            pg_collection,
            seed=7000,
            rtol=1e-2,
            atol=1e-2,
        )
        _assert_logging_matches(
            optimizer, reference_optimizer, gains_mode=gains_mode, embedding_mode='row'
        )

    @pytest.mark.parametrize(
        'num_local_experts,offload_main_grad,overlap_param_gather,use_orthogonal_updates,gains_mode',
        [
            (5, True, False, True, 'flat'),
            (5, True, True, False, 'rowcol'),
            (1, False, False, False, 'rowcol'),
        ],
    )
    def test_cpu_offloaded_experts_match_legacy(
        self,
        num_local_experts,
        offload_main_grad,
        overlap_param_gather,
        use_orthogonal_updates,
        gains_mode,
    ):
        if use_orthogonal_updates and not HAVE_EMERGING_OPTIMIZERS:
            pytest.skip('emerging-optimizers is required for orthogonal updates')
        common = dict(
            use_orthogonal_updates=use_orthogonal_updates,
            embedding_mode='row',
            hypersphere_gains_mode=gains_mode,
            gain_parametrization='softplus',
            hypersphere_tangential_grad=True,
            hypersphere_preserve_init=True,
            num_local_experts=num_local_experts,
            cpu_offload_experts=True,
            offload_main_grad=offload_main_grad,
            overlap_param_gather=overlap_param_gather,
        )
        model, optimizer, pg_collection = TestMDDecouplingLayerWiseLayout._build(True, **common)
        reference, reference_optimizer, _ = TestMDDecouplingLayerWiseLayout._build(False, **common)

        expert_weights = [model.module.experts.weight1, model.module.experts.weight2]
        expect_dim0 = DistributedOptimizer.can_dim0_shard_params(
            expert_weights, pg_collection.expt_dp.size()
        )
        for w in expert_weights:
            assert w.data.device.type == 'cpu' and w.data.is_pinned()
            assert w.main_grad.device.type == ('cpu' if offload_main_grad else 'cuda')
            assert w.dim0_sharded == expect_dim0
            assert w.is_managed_by_layer_wise_optimizer == (not expect_dim0)
            assert w.main_param_sharded

        _step_and_assert_match(
            model,
            optimizer,
            reference,
            reference_optimizer,
            pg_collection,
            seed=8000,
            rtol=2e-2,
            atol=2e-2,
            run_grad_sync=True,
        )
        _assert_logging_matches(
            optimizer, reference_optimizer, gains_mode=gains_mode, embedding_mode='row'
        )
        if num_local_experts == 5 and not overlap_param_gather:
            # Also exercise the multi-chunk path (small test buckets use 1 chunk at 512 MiB cap).
            for bg in model.expert_parallel_bucket_groups:
                for idx, bucket in enumerate(bg.buckets):
                    expected = bucket.param_data.clone()
                    local_view = bg.cached_param_buffer_shard_list[idx][
                        bg.intra_distributed_optimizer_instance_rank
                    ]
                    local_copy = local_view.clone()
                    bucket.param_data.zero_()
                    local_view.copy_(local_copy)
                    bg._all_gather_cpu_bucket(bucket, local_view, max_scratch_bytes=1024)
                    assert torch.equal(bucket.param_data, expected)

    @pytest.mark.parametrize('overlap_param_gather', [False, True])
    def test_compact_layout_zero_padding_and_matches_padded(self, overlap_param_gather):
        """Compact layout eliminates LayerWise shard padding (all-reduce + uneven all_gather_v)
        while keeping dim0-sharded embeddings, 3-D CPU-offloaded experts, and Adam on
        DistributedOptimizer buffers, matching padded layout steps and logging."""
        if not HAVE_EMERGING_OPTIMIZERS:
            pytest.skip('emerging-optimizers is required for orthogonal updates')
        common = dict(
            use_orthogonal_updates=True,
            embedding_mode='row',
            hypersphere_gains_mode='rowcol',
            gain_parametrization='softplus',
            hypersphere_tangential_grad=True,
            hypersphere_preserve_init=True,
            num_local_experts=5,
            cpu_offload_experts=True,
            offload_main_grad=True,
            overlap_param_gather=overlap_param_gather,
        )
        model, optimizer, pg_collection = TestMDDecouplingLayerWiseLayout._build(
            True, layer_wise_param_layout='compact', **common
        )
        reference, reference_optimizer, _ = TestMDDecouplingLayerWiseLayout._build(
            True, layer_wise_param_layout='padded', **common
        )

        # Compact LayerWise buffers have 0% shard padding and no param_data (strictly smaller
        # than padded); sibling DistOpt buffers (dim0_sharded dense, 3-D experts, Adam) stay on DistOpt.
        lw_buffers = [
            b
            for b in model.buffers
            if b.params and getattr(b.params[0], 'is_managed_by_layer_wise_optimizer', False)
        ]
        ref_lw_buffers = [
            b
            for b in reference.buffers
            if b.params and getattr(b.params[0], 'is_managed_by_layer_wise_optimizer', False)
        ]
        dist_buffers = [
            b
            for b in model.buffers + model.expert_parallel_buffers
            if b.params and not getattr(b.params[0], 'is_managed_by_layer_wise_optimizer', False)
        ]
        assert lw_buffers and ref_lw_buffers and dist_buffers
        for b in lw_buffers:
            assert not b.use_distributed_optimizer
            assert b.param_data is None
            assert b.numel == b.numel_unpadded
        assert sum(b.numel for b in lw_buffers) < sum(b.numel for b in ref_lw_buffers)
        for b in dist_buffers:
            assert b.use_distributed_optimizer
            assert b.param_data is not None

        _step_and_assert_match(
            model,
            optimizer,
            reference,
            reference_optimizer,
            pg_collection,
            seed=8500,
            rtol=2e-2,
            atol=2e-2,
            run_grad_sync=True,
        )
        _assert_logging_matches(
            optimizer, reference_optimizer, gains_mode='rowcol', embedding_mode='row', rel=5e-4
        )
        if overlap_param_gather:
            # Verify force_sync path (used by disable_forward_pre_hook before eval/checkpoint).
            model.start_param_sync(force_sync=True)
            for b in lw_buffers:
                assert torch.count_nonzero(b.grad_data).item() == 0


class TestMDDecouplingAsymmetricPP:
    """Asymmetric PP stages (e.g. stage 0 has no experts; middle stages have no emb/LM head)
    must build the exact same ChainedOptimizer entries on every rank so setup, grad-norm,
    zero-counting, and checkpoint collectives never deadlock."""

    @pytest.mark.parametrize('pp_size,ep_size', [(2, 1), (2, 2), (4, 1)])
    def test_asymmetric_pp_stages_build_step_and_state_dict(self, pp_size, ep_size):
        if int(os.environ.get('WORLD_SIZE', '1')) != 4:
            pytest.skip('Requires 4 ranks (torchrun --nproc_per_node=4)')
        from megatron.training.training import wrap_model_chunks_with_ddp

        Utils.initialize_model_parallel(
            pipeline_model_parallel_size=pp_size,
            expert_model_parallel_size=ep_size,
        )
        try:
            pp_rank = parallel_state.get_pipeline_model_parallel_rank()
            include_emb = pp_rank == 0
            include_head = pp_rank == pp_size - 1
            num_local_experts = 0 if pp_rank == 0 else 4

            torch.manual_seed(4321 + torch.distributed.get_rank())
            model = _Model(
                num_local_experts=num_local_experts,
                ep_size=ep_size,
                include_emb=include_emb,
                include_head=include_head,
                force_ep_experts=True,
            ).bfloat16().cuda()

            transformer_config = TransformerConfig(
                num_attention_heads=1,
                num_layers=pp_size,
                pipeline_model_parallel_size=pp_size,
                pipeline_dtype=torch.bfloat16,
            )
            ddp_model = wrap_model_chunks_with_ddp(
                [model],
                transformer_config,
                DistributedDataParallelConfig(),
                use_layer_wise_distributed_optimizer=True,
                layer_wise_param_predicate=md_layer_wise_param_predicate(),
                dim0_sharded_param_predicate=md_dim0_sharded_param_predicate('row'),
            )[0]
            ddp_model.broadcast_params()

            config = OptimizerConfig(
                optimizer='md_decoupling',
                lr=0.01,
                min_lr=0.0,
                weight_decay=0.01,
                bf16=True,
                use_distributed_optimizer=False,
                clip_grad=1.0,
                log_num_zeros_in_grad=True,
                use_orthogonal_updates=False,
                hypersphere_embedding_mode='row',
                hypersphere_gains_mode='rowcol',
            )
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
            pg_collection.dp_cp = parallel_state.get_data_parallel_group(with_context_parallel=True)
            pg_collection.expt_dp = parallel_state.get_expert_data_parallel_group()

            optimizer = get_megatron_mddecoupling_optimizer(
                config,
                [ddp_model],
                use_gloo_process_groups=False,
                layer_wise_distributed_optimizer=True,
                pg_collection=pg_collection,
            )

            # Every PP stage must have the same 4-entry chain:
            # [LayerWise, dim0_dense, dim0_expert, adam].
            assert isinstance(optimizer, ChainedOptimizer)
            assert len(optimizer.chained_optimizers) == 4
            assert isinstance(optimizer.chained_optimizers[0], LayerWiseDistributedOptimizer)
            assert all(
                isinstance(opt, DistributedOptimizer) for opt in optimizer.chained_optimizers[1:]
            )

            for step in range(2):
                for idx, param in enumerate(ddp_model.parameters()):
                    torch.manual_seed(9000 + step * 100 + idx + pp_rank * 17)
                    param.main_grad.copy_(
                        torch.randn(param.main_grad.shape, dtype=param.main_grad.dtype, device='cuda')
                    )
                update_successful, grad_norm, num_zeros = optimizer.step()
                assert update_successful
                assert grad_norm > 0.0
                assert num_zeros is not None
                norms = [torch.zeros(1, device='cuda') for _ in range(4)]
                torch.distributed.all_gather(norms, torch.tensor([float(grad_norm)], device='cuda'))
                for n in norms:
                    torch.testing.assert_close(n, norms[0])

            # State dict round-trip and gain logging across asymmetric stages.
            optimizer.load_state_dict(optimizer.state_dict())
            stats = collect_md_gain_stats(optimizer, log_gains=True, log_param_rms=True)
            assert stats
        finally:
            Utils.destroy_model_parallel()
