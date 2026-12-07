# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""md_decoupling on the LayerWise param layout.

With the layout, DDP puts the params MDDecoupling owns (2-D matrices) into shard-aligned
LayerWise buffers and the rest (biases, norms) into byte-level buffers owned by a separate
DistributedOptimizer. With a hypersphere embedding mode, MDDecoupling also owns the embedding
and output layer; those go to LayerWise's unpadded all-reduce buffer instead, since a
shard-aligned bucket is ``dp_size x`` its largest param. These tests check the routing and that
a step gives the same params as the legacy LayerWise path, where every param is dealt whole
inside LayerWise.
"""

import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import HAVE_EMERGING_OPTIMIZERS
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.layer_wise_optimizer import (
    LayerWiseDistributedOptimizer,
    is_managed_by_layer_wise_optimizer,
    tag_params_for_buffer_routing,
)
from megatron.core.optimizer.md_decoupling import (
    get_megatron_mddecoupling_optimizer,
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
    and an output layer (MDDecoupling with a hypersphere embedding mode, else chained Adam)."""

    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(64)
        self.fc1 = nn.Linear(64, 48)
        self.pre_mlp_layernorm = nn.LayerNorm(48)
        self.fc2 = nn.Linear(48, 32)
        self.fc3 = nn.Linear(32, 16)
        self.final_layernorm = nn.LayerNorm(16)
        self.head = nn.Linear(16, 24, bias=False)
        self.head.weight.is_embedding_or_output_parameter = True

    def forward(self, x):
        x = self.fc1(self.input_layernorm(x))
        x = self.fc2(F.relu(self.pre_mlp_layernorm(x)))
        x = self.final_layernorm(self.fc3(F.relu(x)))
        return self.head(x)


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
    assert not md_layer_wise_param_predicate('external')(embedding)
    assert md_layer_wise_param_predicate('row')(embedding)
    # Muon's rule differs for the hypersphere embedding, so md must pass its own rule.
    assert not is_managed_by_layer_wise_optimizer(embedding)


def test_tag_params_for_buffer_routing_uses_given_rule():
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    model[0].weight.is_embedding_or_output_parameter = True
    tag_params_for_buffer_routing([model], md_layer_wise_param_predicate('row'))
    assert model[0].weight.is_managed_by_layer_wise_optimizer
    assert model[1].weight.is_managed_by_layer_wise_optimizer
    assert not model[0].bias.is_managed_by_layer_wise_optimizer
    # A LayerWise-managed embedding / output layer goes to the all-reduce buffer.
    assert model[0].weight.layer_wise_all_reduce
    assert not model[1].weight.layer_wise_all_reduce

    tag_params_for_buffer_routing([model])  # default: Muon's rule
    assert not model[0].weight.is_managed_by_layer_wise_optimizer
    assert not model[0].weight.layer_wise_all_reduce
    assert model[1].weight.is_managed_by_layer_wise_optimizer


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
    ):
        # Same seed on every call, so the layout model and the legacy reference start from the
        # same raw weights; md normalizes them at optimizer init (copying normalized weights
        # into the reference would normalize them twice and round differently in bf16).
        torch.manual_seed(1234)
        model = _Model().bfloat16().cuda()
        transformer_config = TransformerConfig(num_attention_heads=1, num_layers=1)
        if use_param_layout:
            from megatron.training.training import wrap_model_chunks_with_ddp

            ddp_model = wrap_model_chunks_with_ddp(
                [model],
                transformer_config,
                DistributedDataParallelConfig(),
                use_layer_wise_distributed_optimizer=True,
                layer_wise_param_predicate=md_layer_wise_param_predicate(embedding_mode),
            )[0]
        else:
            ddp_model = DistributedDataParallel(
                transformer_config,
                DistributedDataParallelConfig(use_distributed_optimizer=False),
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
            clip_grad=0.0,
            use_orthogonal_updates=use_orthogonal_updates,
            muon_tp_mode='duplicated',
            hypersphere_embedding_mode=embedding_mode,
            hypersphere_gains_mode=hypersphere_gains_mode,
            gain_parametrization=gain_parametrization,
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
        ddp_model, optimizer, _ = self._build(
            use_param_layout=True, use_orthogonal_updates=False, embedding_mode=embedding_mode
        )

        assert isinstance(optimizer, ChainedOptimizer)
        assert len(optimizer.chained_optimizers) == 2
        layer_wise, distopt = optimizer.chained_optimizers
        assert isinstance(layer_wise, LayerWiseDistributedOptimizer)
        assert isinstance(distopt, DistributedOptimizer)

        emb_in_md = embedding_mode != 'external'
        layer_wise_params = {id(p) for shard in layer_wise.dp_cp_params_list for p in shard}
        distopt_params = {id(p) for buffer in distopt.buffers for p in buffer.params}
        all_reduce_params = {
            id(p)
            for buffer in ddp_model.buffers
            if not buffer.ddp_config.use_distributed_optimizer
            for p in buffer.params
        }
        for name, param in ddp_model.module.named_parameters():
            is_output = name == 'head.weight'
            owned_by_md = param.ndim == 2 and (emb_in_md or not is_output)
            assert param.is_managed_by_layer_wise_optimizer == owned_by_md, name
            assert (id(param) in layer_wise_params) == owned_by_md, name
            assert (id(param) in distopt_params) == (not owned_by_md), name
            assert (id(param) in all_reduce_params) == (owned_by_md and is_output), name

        if emb_in_md:
            # The output layer has one owner and its own bucket groups, with no padding.
            head = ddp_model.module.head.weight
            owners = [
                r
                for r, shard in enumerate(layer_wise.dp_cp_params_list)
                if any(p is head for p in shard)
            ]
            assert len(owners) == 1
            (buffer,) = [b for b in ddp_model.buffers if any(p is head for p in b.params)]
            assert buffer.numel == head.numel()
            assert buffer.param_data is None

    @pytest.mark.parametrize('embedding_mode', ['external', 'row'])
    @pytest.mark.parametrize('use_orthogonal_updates', [False, True])
    def test_steps_match_legacy_layer_wise(self, use_orthogonal_updates, embedding_mode):
        if use_orthogonal_updates and not HAVE_EMERGING_OPTIMIZERS:
            pytest.skip('emerging-optimizers is required for orthogonal updates')
        model, optimizer, pg_collection = self._build(True, use_orthogonal_updates, embedding_mode)
        reference, reference_optimizer, _ = self._build(
            False, use_orthogonal_updates, embedding_mode
        )
        for param, ref_param in zip(model.parameters(), reference.parameters()):
            assert torch.equal(param.data, ref_param.data)

        for _ in range(2):
            for param, ref_param in zip(model.parameters(), reference.parameters()):
                grad = torch.randn_like(param.main_grad)
                torch.distributed.broadcast(grad, src=0, group=pg_collection.dp_cp)
                # Copy into the DDP grad buffers; the optimizers read the grads from there.
                param.main_grad.copy_(grad)
                ref_param.main_grad.copy_(grad)
            optimizer.step()
            reference_optimizer.step()

        dp_group = pg_collection.dp_cp
        for (name, param), ref_param in zip(model.module.named_parameters(), reference.parameters()):
            torch.testing.assert_close(param.data, ref_param.data, msg=name)
            # The param sync gave every DP rank the owner's result.
            gathered = [torch.empty_like(param.data) for _ in range(dp_group.size())]
            torch.distributed.all_gather(gathered, param.data, group=dp_group)
            for other in gathered:
                assert torch.equal(other, gathered[0]), name

    @pytest.mark.parametrize('embedding_mode', ['external', 'row'])
    def test_logging_matches_legacy_layer_wise(self, embedding_mode):
        model, optimizer, pg_collection = self._build(
            True,
            use_orthogonal_updates=False,
            embedding_mode=embedding_mode,
            hypersphere_gains_mode='rowcol',
            gain_parametrization='softplus',
        )
        reference, reference_optimizer, _ = self._build(
            False,
            use_orthogonal_updates=False,
            embedding_mode=embedding_mode,
            hypersphere_gains_mode='rowcol',
            gain_parametrization='softplus',
        )

        # Give each norm non-uniform values so partial-shard RMS would differ from full-vector RMS.
        torch.manual_seed(5678)
        for (_, param), (_, ref_param) in zip(
            model.module.named_parameters(), reference.module.named_parameters()
        ):
            grad = torch.randn_like(param.main_grad)
            torch.distributed.broadcast(grad, src=0, group=pg_collection.dp_cp)
            param.main_grad.copy_(grad)
            ref_param.main_grad.copy_(grad)
        optimizer.step()
        reference_optimizer.step()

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
        assert any('/gains/unclassified/row/' in k for k in stats)
        for key in ref_stats:
            assert stats[key] == pytest.approx(ref_stats[key], rel=1e-4, abs=1e-5), key
