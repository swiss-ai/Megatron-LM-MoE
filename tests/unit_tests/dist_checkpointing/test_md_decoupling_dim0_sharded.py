# Copyright (c) 2026, Swiss AI Initiative. All rights reserved.

"""Distributed checkpointing tests for dim0-sharded DistributedOptimizer(MDDecoupling).

Covers:
1. Save/load roundtrip with ``dp_reshardable`` and ``fully_reshardable`` across ``rowcol`` and
   ``flat`` MD gains (bit-for-bit verification of main params, Adam moments, gain tensors +
   gain moments, and a subsequent optimizer step).
2. DP + TP resharding (``TP=1, DP=W`` <-> ``TP=2, DP=W/2``) on ``fully_reshardable``.
3. Pure DP resharding (``DP=W/2`` -> ``DP=W``) on ``dp_reshardable``.
4. Rejection of non-``torch_dist`` / ``dp_zero_gather_scatter`` checkpointing when extra MD gain
   state is present.
"""

import os

import pytest
import torch
import torch.nn as nn

from megatron.core import parallel_state
from megatron.core.dist_checkpointing import load, load_plain_tensors, save
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.layer_wise_optimizer import (
    adapt_legacy_layer_wise_optimizer_state,
    is_legacy_layer_wise_checkpoint,
    legacy_layer_wise_load_metadata,
)
from megatron.core.optimizer.md_decoupling import (
    MDDecoupling,
    get_megatron_mddecoupling_optimizer,
    md_dim0_sharded_param_predicate,
    md_layer_wise_param_predicate,
)
from megatron.core.optimizer.optimizer import ChainedOptimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.fp8_utils import make_fused_experts_sharded_factory
from megatron.training.training import wrap_model_chunks_with_ddp
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _wrap_and_build_optimizer(
    model, transformer_config: TransformerConfig, gains_mode: str, *, embedding_mode: str = 'row'
):
    ddp_model = wrap_model_chunks_with_ddp(
        [model],
        transformer_config,
        DistributedDataParallelConfig(),
        use_layer_wise_distributed_optimizer=True,
        layer_wise_param_predicate=md_layer_wise_param_predicate(),
        dim0_sharded_param_predicate=md_dim0_sharded_param_predicate(embedding_mode),
    )[0]
    ddp_model.broadcast_params()

    opt_config = OptimizerConfig(
        optimizer='md_decoupling',
        lr=0.01,
        min_lr=0.0,
        weight_decay=0.01,
        bf16=True,
        use_distributed_optimizer=False,
        clip_grad=0.0,
        use_orthogonal_updates=False,
        muon_tp_mode='duplicated',
        hypersphere_embedding_mode=embedding_mode,
        hypersphere_gains_mode=gains_mode,
        hypersphere_gains_mode_embedding='inherit',
        gain_parametrization='softplus',
        hypersphere_preserve_init=True,
    )
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    pg_collection.dp_cp = parallel_state.get_data_parallel_group(with_context_parallel=True)
    pg_collection.expt_dp = parallel_state.get_expert_data_parallel_group()
    optimizer = get_megatron_mddecoupling_optimizer(
        opt_config,
        [ddp_model],
        use_gloo_process_groups=False,
        layer_wise_distributed_optimizer=True,
        pg_collection=pg_collection,
    )
    return ddp_model, optimizer, pg_collection


def _build_gpt_md_dim0_sharded(seed: int, gains_mode: str = 'rowcol'):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    transformer_config = TransformerConfig(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        use_cpu_initialization=True,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
    )
    # 58 is divisible by TP=2 (V_local=29) and non-divisible by DP=2, DP=4, and DP=8.
    model = (
        GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_local_spec(),
            vocab_size=58,
            max_sequence_length=8,
            pre_process=True,
            post_process=True,
            share_embeddings_and_output_weights=False,
        )
        .bfloat16()
        .cuda()
    )
    return _wrap_and_build_optimizer(model, transformer_config, gains_mode)


class _PPAgnosticDim0ShardedModel(MegatronModule):
    """Minimal PP-agnostic model for testing dp_reshardable DP resharding (PP=2 -> PP=1)."""

    def __init__(self, config: TransformerConfig):
        super().__init__(config=config)
        self.word_embeddings = nn.Embedding(58, 32)
        self.word_embeddings.weight.is_embedding_or_output_parameter = True
        self.word_embeddings.weight.is_md_embedding_parameter = True
        self.norm = nn.LayerNorm(32)
        # Ensure DistOpt(Adam) has enough 1-D elements so no DP rank has an empty bucket up to DP=8.
        self.extra_norm = nn.LayerNorm(512)
        self.proj = nn.Linear(32, 32, bias=True)
        self.output_layer = nn.Linear(32, 58, bias=False)
        self.output_layer.weight.is_embedding_or_output_parameter = True
        self.output_layer.weight.is_md_output_parameter = True

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None):
        replica_id = (
            parallel_state.get_pipeline_model_parallel_rank(),
            parallel_state.get_tensor_model_parallel_rank(),
            parallel_state.get_data_parallel_rank(with_context_parallel=True),
        )
        return {
            name: ShardedTensor.from_rank_offsets(f'{prefix}{name}', param, replica_id=replica_id)
            for name, param in self.named_parameters()
        }


def _build_pp_agnostic_md_dim0_sharded(seed: int, gains_mode: str = 'rowcol'):
    torch.manual_seed(seed)
    transformer_config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        bf16=True,
        pipeline_dtype=torch.bfloat16,
    )
    model = _PPAgnosticDim0ShardedModel(transformer_config).bfloat16().cuda()
    return _wrap_and_build_optimizer(model, transformer_config, gains_mode)


def _step_with_synthetic_grads(ddp_model, optimizer, pg_collection, seed: int):
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    ep_rank = parallel_state.get_expert_model_parallel_rank()
    dp_src = torch.distributed.get_process_group_ranks(pg_collection.dp_cp)[0]
    expt_dp_src = torch.distributed.get_process_group_ranks(pg_collection.expt_dp)[0]
    for idx, param in enumerate(ddp_model.parameters()):
        is_expert = not getattr(param, 'allreduce', True)
        torch.manual_seed(seed + idx + tp_rank + (ep_rank * 13 if is_expert else 0))
        grad = torch.randn_like(param.main_grad)
        group = pg_collection.expt_dp if is_expert else pg_collection.dp_cp
        src = expt_dp_src if is_expert else dp_src
        torch.distributed.broadcast(grad, src=src, group=group)
        param.main_grad.copy_(grad)
    optimizer.step()


def _get_dim0_sharded_md_opt(optimizer: ChainedOptimizer) -> DistributedOptimizer:
    (dim0_md,) = [
        opt
        for opt in optimizer.chained_optimizers
        if isinstance(opt, DistributedOptimizer) and isinstance(opt.optimizer, MDDecoupling)
    ]
    return dim0_md


def _assert_plain_checkpoints_equal(dir_a, dir_b, keys_filter=None):
    plain_a = load_plain_tensors(dir_a)
    plain_b = load_plain_tensors(dir_b)
    if keys_filter is not None:
        plain_a = {k: v for k, v in plain_a.items() if keys_filter(k)}
        plain_b = {k: v for k, v in plain_b.items() if keys_filter(k)}
    assert set(plain_a.keys()) == set(plain_b.keys())

    tensor_keys = []

    def _check(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            assert set(a.keys()) == set(b.keys()), f'Dict keys mismatch at {path}'
            for k in a:
                _check(a[k], b[k], f'{path}.{k}')
        elif isinstance(a, list) and isinstance(b, list):
            assert len(a) == len(b), f'List len mismatch at {path}'
            for idx, (xa, xb) in enumerate(zip(a, b)):
                _check(xa, xb, f'{path}[{idx}]')
        elif isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            tensor_keys.append(path)
            assert torch.equal(a, b), f'Tensor mismatch at {path}'
        else:
            assert a == b, f'Value mismatch at {path}: {a} != {b}'

    for k in plain_a:
        _check(plain_a[k], plain_b[k], str(k))
    assert any('_gain' in k for k in tensor_keys), f'No MD gain tensors found in {tensor_keys}'


@pytest.mark.skipif(int(os.getenv('WORLD_SIZE', '1')) < 4, reason='Requires WORLD_SIZE >= 4')
class TestMDDecouplingDim0ShardedCheckpointing:

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        'sharding_type,gains_mode', [('dp_reshardable', 'rowcol'), ('fully_reshardable', 'flat')]
    )
    def test_save_load_roundtrip(self, tmp_path_dist_ckpt, sharding_type, gains_mode):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        metadata = {
            'distrib_optim_sharding_type': sharding_type,
            'chained_optim_avoid_prefix': sharding_type == 'fully_reshardable',
        }

        with TempNamedDir(
            tmp_path_dist_ckpt / f'md_dim0shard_rt_{sharding_type}_{gains_mode}', sync=True
        ) as ckpt_dir:
            model_a, opt_a, pg_a = _build_gpt_md_dim0_sharded(seed=10, gains_mode=gains_mode)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=100)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=200)

            dim0_md_a = _get_dim0_sharded_md_opt(opt_a)
            assert dim0_md_a._has_extra_state()

            model_sd_a = model_a.sharded_state_dict()
            save(
                {
                    'model': model_sd_a,
                    'optimizer': opt_a.sharded_state_dict(model_sd_a, metadata=metadata),
                },
                ckpt_dir,
            )

            # Build fresh model & optimizer with different seed and empty optimizer state.
            model_b, opt_b, pg_b = _build_gpt_md_dim0_sharded(seed=99, gains_mode=gains_mode)
            dim0_md_b = _get_dim0_sharded_md_opt(opt_b)
            assert len(dim0_md_b.optimizer.state) == 0

            model_sd_b = model_b.sharded_state_dict()
            load_optim_sd = opt_b.sharded_state_dict(model_sd_b, is_loading=True, metadata=metadata)
            loaded = load({'model': model_sd_b, 'optimizer': load_optim_sd}, ckpt_dir)
            model_b.load_state_dict(loaded['model'], strict=False)
            opt_b.load_state_dict(loaded['optimizer'])

            # Sharded state (2-D moments, row gains) must match this rank's pre-save tensor
            # bit-for-bit; replicated state (col/flat gains) is saved by DP rank 0, so every rank
            # must load DP rank 0's exact tensor (non-deterministic NCCL all_reduce can differ by
            # 1 ULP across DP ranks before save).
            dp_group = pg_a.dp_cp
            dp_src = torch.distributed.get_process_group_ranks(dp_group)[0]
            replicated_prefixes = ('col_gain', 'flat_gain')
            for g_a, g_b in zip(dim0_md_a.optimizer.param_groups, dim0_md_b.optimizer.param_groups):
                assert g_a['step'] == g_b['step'] == 2
                for p_a, p_b in zip(g_a['params'], g_b['params']):
                    assert torch.equal(p_a, p_b)
                    s_a, s_b = dim0_md_a.optimizer.state[p_a], dim0_md_b.optimizer.state[p_b]
                    assert set(s_a.keys()) == set(s_b.keys())
                    for k in s_a:
                        expected = s_a[k].clone()
                        if k.startswith(replicated_prefixes):
                            torch.distributed.broadcast(expected, src=dp_src, group=dp_group)
                            torch.testing.assert_close(s_a[k], expected, rtol=1e-5, atol=1e-6)
                        assert torch.equal(expected, s_b[k]), f'State mismatch on key {k}'

            # Stepping both with the same gradients must match closely (exact up to 1-ULP NCCL
            # reduction order on replicated gains).
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=300)
            _step_with_synthetic_grads(model_b, opt_b, pg_b, seed=300)
            for (name, pa), (_, pb) in zip(
                model_a.module.named_parameters(), model_b.module.named_parameters()
            ):
                torch.testing.assert_close(pa.data, pb.data, rtol=1e-3, atol=1e-4, msg=name)

    @pytest.mark.parametrize('src_tp,dest_tp,gains_mode', [(1, 2, 'rowcol'), (2, 1, 'flat')])
    def test_fully_reshardable_tp_and_dp_reshard(
        self, tmp_path_dist_ckpt, src_tp, dest_tp, gains_mode
    ):
        """Simultaneously reshard TP (1<->2) and DP (W<->W/2) including MD gain extra state."""
        metadata = {
            'distrib_optim_sharding_type': 'fully_reshardable',
            'chained_optim_avoid_prefix': True,
        }

        with (
            TempNamedDir(
                tmp_path_dist_ckpt / f'md_ds_full_{src_tp}_to_{dest_tp}_{gains_mode}_a', sync=True
            ) as ckpt_a,
            TempNamedDir(
                tmp_path_dist_ckpt / f'md_ds_full_{src_tp}_to_{dest_tp}_{gains_mode}_b', sync=True
            ) as ckpt_b,
        ):
            Utils.initialize_model_parallel(
                tensor_model_parallel_size=src_tp, pipeline_model_parallel_size=1
            )
            model_a, opt_a, pg_a = _build_gpt_md_dim0_sharded(seed=11, gains_mode=gains_mode)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=111)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=222)
            save(opt_a.sharded_state_dict(model_a.sharded_state_dict(), metadata=metadata), ckpt_a)
            Utils.destroy_model_parallel()

            Utils.initialize_model_parallel(
                tensor_model_parallel_size=dest_tp, pipeline_model_parallel_size=1
            )
            model_b, opt_b, _ = _build_gpt_md_dim0_sharded(seed=77, gains_mode=gains_mode)
            model_sd_b = model_b.sharded_state_dict()
            loaded = load(
                opt_b.sharded_state_dict(model_sd_b, is_loading=True, metadata=metadata), ckpt_a
            )
            opt_b.load_state_dict(loaded)
            save(opt_b.sharded_state_dict(model_sd_b, metadata=metadata), ckpt_b)
            Utils.destroy_model_parallel()

            Utils.initialize_model_parallel(
                tensor_model_parallel_size=1, pipeline_model_parallel_size=1
            )
            _assert_plain_checkpoints_equal(ckpt_a, ckpt_b)

    def test_dp_reshardable_dp_reshard(self, tmp_path_dist_ckpt):
        """Reshard DP (W/2 -> W) using PP-agnostic model (PP=2 -> PP=1) under dp_reshardable."""
        metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}

        with (
            TempNamedDir(tmp_path_dist_ckpt / 'md_ds_dp_rowcol_a', sync=True) as ckpt_a,
            TempNamedDir(tmp_path_dist_ckpt / 'md_ds_dp_rowcol_b', sync=True) as ckpt_b,
        ):
            # Save with PP=2 -> DP = WORLD_SIZE // 2.
            Utils.initialize_model_parallel(
                tensor_model_parallel_size=1, pipeline_model_parallel_size=2
            )
            model_a, opt_a, pg_a = _build_pp_agnostic_md_dim0_sharded(seed=21, gains_mode='rowcol')
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=121)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=221)
            save(opt_a.sharded_state_dict(model_a.sharded_state_dict(), metadata=metadata), ckpt_a)
            Utils.destroy_model_parallel()

            # Load with PP=1 -> DP = WORLD_SIZE (2x DP ranks loading dp_group_idx_0 + gains).
            Utils.initialize_model_parallel(
                tensor_model_parallel_size=1, pipeline_model_parallel_size=1
            )
            model_b, opt_b, _ = _build_pp_agnostic_md_dim0_sharded(seed=88, gains_mode='rowcol')
            model_sd_b = model_b.sharded_state_dict()
            loaded = load(
                opt_b.sharded_state_dict(model_sd_b, is_loading=True, metadata=metadata), ckpt_a
            )
            opt_b.load_state_dict(loaded)
            save(opt_b.sharded_state_dict(model_sd_b, metadata=metadata), ckpt_b)

            # Compare LayerWise MD (chained_0) and dim0-sharded DistOpt(MD) buckets + all MD gain
            # extra-state tensors (chained_1) bit-for-bit across DP resharding. (chained_2 is
            # scalar DistOpt(Adam), whose multi-param bucket contains uninitialized torch.empty
            # intra-param alignment padding; per_bucket_numel varies with DP-dependent padding.)
            _assert_plain_checkpoints_equal(
                ckpt_a,
                ckpt_b,
                keys_filter=lambda k: not isinstance(k, str)
                or (
                    'dp_group_idx_1' not in k
                    and not k.startswith('chained_2.')
                    and not k.endswith('.per_bucket_numel')
                ),
            )

    def test_rejects_non_torch_dist_with_extra_state(self, tmp_path_dist_ckpt):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        model, opt, pg = _build_gpt_md_dim0_sharded(seed=31, gains_mode='rowcol')
        _step_with_synthetic_grads(model, opt, pg, seed=310)
        dim0_md = _get_dim0_sharded_md_opt(opt)

        with pytest.raises(NotImplementedError, match='extra optimizer state'):
            dim0_md.get_parameter_state_dp_zero(use_gloo_comm=False)

        with pytest.raises(NotImplementedError, match='extra optimizer state'):
            dim0_md.sharded_state_dict(
                model.sharded_state_dict(),
                metadata={'distrib_optim_sharding_type': 'dp_zero_gather_scatter'},
            )


class _FusedExpertCheckpointingModel(MegatronModule):
    """Minimal model with fused 3-D experts using production make_fused_experts_sharded_factory."""

    def __init__(self, config: TransformerConfig, num_global_experts: int):
        super().__init__(config=config)
        self.ep_group = parallel_state.get_expert_model_parallel_group()
        self.expt_dp_group = parallel_state.get_expert_data_parallel_group()
        self.num_global_experts = num_global_experts
        self.num_local_experts = num_global_experts // self.ep_group.size()
        self.norm = nn.LayerNorm(16)
        # Ensure DistOpt(Adam) has enough 1-D elements so no DP rank has an empty bucket up to DP=8.
        self.extra_norm = nn.LayerNorm(512)
        self.fc1 = nn.Linear(16, 16, bias=True)
        self.experts = nn.Module()
        self.experts.weight1 = nn.Parameter(torch.randn(self.num_local_experts, 32, 16))
        self.experts.weight2 = nn.Parameter(torch.randn(self.num_local_experts, 16, 32))
        for w in (self.experts.weight1, self.experts.weight2):
            w.merged_offload_expert = True
            w.allreduce = self.ep_group.size() == 1

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None):
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        dp_rank = parallel_state.get_data_parallel_rank(with_context_parallel=True)
        expt_replica = (pp_rank, tp_rank, self.expt_dp_group.rank())
        local_offset = self.ep_group.rank() * self.num_local_experts
        state = {}
        for name, param in self.named_parameters():
            if name in ('experts.weight1', 'experts.weight2'):
                wname = name.split('.')[-1]
                state[name] = make_fused_experts_sharded_factory(
                    param,
                    f'{prefix}experts.',
                    wname,
                    num_local_experts=self.num_local_experts,
                    local_expert_indices_offset=local_offset,
                    num_global_experts=self.num_global_experts,
                    sharded_offsets=sharded_offsets,
                    replica_id=expt_replica,
                    singleton_local_shards=False,
                )
            else:
                state[name] = ShardedTensor.from_rank_offsets(
                    f'{prefix}{name}', param, replica_id=(pp_rank, tp_rank, dp_rank)
                )
        return state


def _build_fused_expert_md(seed: int, num_global_experts: int, gains_mode: str = 'rowcol'):
    torch.manual_seed(seed + parallel_state.get_expert_model_parallel_rank())
    transformer_config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        bf16=True,
        pipeline_dtype=torch.bfloat16,
    )
    model = _FusedExpertCheckpointingModel(transformer_config, num_global_experts).bfloat16().cuda()
    return _wrap_and_build_optimizer(
        model, transformer_config, gains_mode, embedding_mode='external'
    )


@pytest.mark.skipif(int(os.getenv('WORLD_SIZE', '1')) < 4, reason='Requires WORLD_SIZE >= 4')
class TestMDDecouplingMergedExpertCheckpointing:

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_merged_expert_dp_reshardable_roundtrip(self, tmp_path_dist_ckpt):
        """Bit-exact save/load roundtrip for dim-0 sharded 3-D experts (EP=2, expt_dp=W/2)."""
        Utils.initialize_model_parallel(expert_model_parallel_size=2)
        metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}
        with TempNamedDir(tmp_path_dist_ckpt / 'md_expt3d_rt', sync=True) as ckpt_dir:
            model_a, opt_a, pg_a = _build_fused_expert_md(seed=41, num_global_experts=10)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=410)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=420)
            expt_md_a = _get_dim0_sharded_md_opt(opt_a)
            assert expt_md_a._has_extra_state()

            model_sd_a = model_a.sharded_state_dict()
            save(
                {
                    'model': model_sd_a,
                    'optimizer': opt_a.sharded_state_dict(model_sd_a, metadata=metadata),
                },
                ckpt_dir,
            )

            model_b, opt_b, pg_b = _build_fused_expert_md(seed=99, num_global_experts=10)
            expt_md_b = _get_dim0_sharded_md_opt(opt_b)
            assert len(expt_md_b.optimizer.state) == 0
            model_sd_b = model_b.sharded_state_dict()
            loaded = load(
                {
                    'model': model_sd_b,
                    'optimizer': opt_b.sharded_state_dict(
                        model_sd_b, is_loading=True, metadata=metadata
                    ),
                },
                ckpt_dir,
            )
            model_b.load_state_dict(loaded['model'], strict=False)
            opt_b.load_state_dict(loaded['optimizer'])

            # Every tensor (3-D moments + per-expert row/col gains) is uniquely owned per rank.
            for g_a, g_b in zip(expt_md_a.optimizer.param_groups, expt_md_b.optimizer.param_groups):
                for p_a, p_b in zip(g_a['params'], g_b['params']):
                    assert torch.equal(p_a, p_b)
                    s_a, s_b = expt_md_a.optimizer.state[p_a], expt_md_b.optimizer.state[p_b]
                    assert set(s_a.keys()) == set(s_b.keys())
                    for k in s_a:
                        assert torch.equal(s_a[k], s_b[k]), f'State mismatch on {k}'

            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=430)
            _step_with_synthetic_grads(model_b, opt_b, pg_b, seed=430)
            for (name, pa), (_, pb) in zip(
                model_a.module.named_parameters(), model_b.module.named_parameters()
            ):
                assert torch.equal(pa.data, pb.data), f'Post-resume mismatch: {name}'

    @pytest.mark.parametrize('src_ep,dest_ep', [(2, 4), (4, 2)])
    def test_merged_expert_fully_reshardable_ep_and_dp_reshard(
        self, tmp_path_dist_ckpt, src_ep, dest_ep
    ):
        """Simultaneous EP (2 <-> 4) and expt_dp (W/2 <-> W/4) reshard on fully_reshardable."""
        metadata = {
            'distrib_optim_sharding_type': 'fully_reshardable',
            'chained_optim_avoid_prefix': True,
        }
        with (
            TempNamedDir(
                tmp_path_dist_ckpt / f'md_expt3d_reshard_{src_ep}_to_{dest_ep}_a', sync=True
            ) as ckpt_a,
            TempNamedDir(
                tmp_path_dist_ckpt / f'md_expt3d_reshard_{src_ep}_to_{dest_ep}_b', sync=True
            ) as ckpt_b,
        ):
            Utils.initialize_model_parallel(expert_model_parallel_size=src_ep)
            model_a, opt_a, pg_a = _build_fused_expert_md(seed=51, num_global_experts=8)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=510)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=520)
            save(opt_a.sharded_state_dict(model_a.sharded_state_dict(), metadata=metadata), ckpt_a)
            Utils.destroy_model_parallel()

            Utils.initialize_model_parallel(expert_model_parallel_size=dest_ep)
            model_b, opt_b, _ = _build_fused_expert_md(seed=88, num_global_experts=8)
            model_sd_b = model_b.sharded_state_dict()
            loaded = load(
                opt_b.sharded_state_dict(model_sd_b, is_loading=True, metadata=metadata), ckpt_a
            )
            opt_b.load_state_dict(loaded)
            save(opt_b.sharded_state_dict(model_sd_b, metadata=metadata), ckpt_b)
            Utils.destroy_model_parallel()

            Utils.initialize_model_parallel(expert_model_parallel_size=1)
            _assert_plain_checkpoints_equal(ckpt_a, ckpt_b)


def _build_md_with_layout(
    model,
    transformer_config: TransformerConfig,
    *,
    use_layer_wise_param_layout: bool,
    layer_wise_param_layout: str = 'padded',
    use_orthogonal_updates: bool = True,
    gains_mode: str = 'rowcol',
    embedding_mode: str = 'row',
):
    if use_layer_wise_param_layout:
        ddp_model = wrap_model_chunks_with_ddp(
            [model],
            transformer_config,
            DistributedDataParallelConfig(),
            use_layer_wise_distributed_optimizer=True,
            layer_wise_param_layout=layer_wise_param_layout,
            layer_wise_param_predicate=md_layer_wise_param_predicate(),
            dim0_sharded_param_predicate=md_dim0_sharded_param_predicate(embedding_mode),
        )[0]
    else:
        ddp_model = wrap_model_chunks_with_ddp(
            [model],
            transformer_config,
            DistributedDataParallelConfig(),
            use_layer_wise_distributed_optimizer=False,
        )[0]
    ddp_model.broadcast_params()

    opt_config = OptimizerConfig(
        optimizer='md_decoupling',
        lr=0.01,
        min_lr=0.0,
        weight_decay=0.01,
        bf16=True,
        use_distributed_optimizer=False,
        clip_grad=0.0,
        use_orthogonal_updates=use_orthogonal_updates,
        muon_tp_mode='duplicated',
        hypersphere_embedding_mode=embedding_mode,
        hypersphere_gains_mode=gains_mode,
        hypersphere_gains_mode_embedding='inherit',
        gain_parametrization='softplus',
        hypersphere_preserve_init=True,
    )
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    pg_collection.dp_cp = parallel_state.get_data_parallel_group(with_context_parallel=True)
    pg_collection.expt_dp = parallel_state.get_expert_data_parallel_group()
    optimizer = get_megatron_mddecoupling_optimizer(
        opt_config,
        [ddp_model],
        use_gloo_process_groups=False,
        layer_wise_distributed_optimizer=True,
        pg_collection=pg_collection,
    )
    return ddp_model, optimizer, pg_collection


@pytest.mark.skipif(int(os.getenv('WORLD_SIZE', '1')) < 4, reason='Requires WORLD_SIZE >= 4')
class TestLegacyLayerWiseToNewLayoutCompat:

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        'use_orthogonal_updates,layer_wise_param_layout',
        [(False, 'padded'), (True, 'compact')],
    )
    def test_legacy_3d_experts_resume_into_new_layout(
        self, tmp_path_dist_ckpt, use_orthogonal_updates, layer_wise_param_layout
    ):
        """Legacy standalone LayerWise checkpoint (with 3-D experts and native FP32 params
        such as KDA A_log / dt_bias) resumes into the new LayerWise param layout."""
        Utils.initialize_model_parallel(expert_model_parallel_size=2)
        transformer_config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            bf16=True,
            pipeline_dtype=torch.bfloat16,
        )

        def _attach_native_fp32_params(mod):
            mod.a_log = nn.Parameter(torch.randn(1, 1, 8, 1, dtype=torch.float32, device='cuda'))
            mod.dt_bias = nn.Parameter(torch.randn(32, dtype=torch.float32, device='cuda'))
            for p in (mod.a_log, mod.dt_bias):
                p.is_kda_decay_parameter = True
            return mod

        with TempNamedDir(
            tmp_path_dist_ckpt / f'md_legacy_compat_ortho_{int(use_orthogonal_updates)}',
            sync=True,
        ) as ckpt_dir:
            torch.manual_seed(71)
            model_parallel_cuda_manual_seed(71)
            raw_leg = _attach_native_fp32_params(
                _FusedExpertCheckpointingModel(transformer_config, 8).bfloat16().cuda()
            )
            model_leg, opt_leg, pg_leg = _build_md_with_layout(
                raw_leg,
                transformer_config,
                use_layer_wise_param_layout=False,
                use_orthogonal_updates=use_orthogonal_updates,
                embedding_mode='external',
            )
            _step_with_synthetic_grads(model_leg, opt_leg, pg_leg, seed=710)
            _step_with_synthetic_grads(model_leg, opt_leg, pg_leg, seed=720)

            model_sd_leg = model_leg.sharded_state_dict()
            legacy_meta = {'chained_optim_avoid_prefix': True}
            save(
                {
                    'model': model_sd_leg,
                    'optimizer': opt_leg.sharded_state_dict(model_sd_leg, metadata=legacy_meta),
                },
                ckpt_dir,
            )

            plain_ckpt = load_plain_tensors(ckpt_dir)
            for fp32_name in ('a_log', 'dt_bias'):
                assert f'optimizer.state.fp32_param.module.{fp32_name}' not in plain_ckpt
                assert f'optimizer.state.exp_avg.module.{fp32_name}' in plain_ckpt
                assert f'optimizer.state.exp_avg_sq.module.{fp32_name}' in plain_ckpt

            torch.manual_seed(99)
            model_parallel_cuda_manual_seed(99)
            raw_new = _attach_native_fp32_params(
                _FusedExpertCheckpointingModel(transformer_config, 8).bfloat16().cuda()
            )
            model_new, opt_new, pg_new = _build_md_with_layout(
                raw_new,
                transformer_config,
                use_layer_wise_param_layout=True,
                layer_wise_param_layout=layer_wise_param_layout,
                use_orthogonal_updates=use_orthogonal_updates,
                embedding_mode='external',
            )
            from megatron.core.dist_checkpointing import load_common_state_dict

            common_sd = load_common_state_dict(ckpt_dir)
            assert is_legacy_layer_wise_checkpoint(opt_new, {}, common_sd)
            assert not is_legacy_layer_wise_checkpoint(
                opt_new, {'distrib_optim_sharding_type': 'dp_reshardable'}, common_sd
            )
            assert not is_legacy_layer_wise_checkpoint(opt_leg, {}, common_sd)

            with pytest.warns(DeprecationWarning, match='legacy_layer_wise_load_metadata'):
                compat_meta = legacy_layer_wise_load_metadata({})
            model_sd_new = model_new.sharded_state_dict()
            loaded = load(
                {
                    'model': model_sd_new,
                    '_legacy_layer_wise_optimizer': opt_new.sharded_state_dict(
                        model_sd_new, is_loading=True, metadata=compat_meta
                    ),
                },
                ckpt_dir,
            )
            model_new.load_state_dict(loaded['model'], strict=False)
            with pytest.warns(DeprecationWarning, match='adapt_legacy_layer_wise_optimizer_state'):
                adapted = adapt_legacy_layer_wise_optimizer_state(
                    opt_new,
                    loaded.pop('optimizer'),
                    loaded.pop('_legacy_layer_wise_optimizer'),
                )
            opt_new.load_state_dict(adapted)

            assert torch.equal(model_new.module.a_log.data, model_leg.module.a_log.data)
            assert torch.equal(model_new.module.dt_bias.data, model_leg.module.dt_bias.data)

            # Step counter is preserved on every sub-optimizer.
            for sub_opt in opt_new.chained_optimizers:
                for g in sub_opt.param_groups:
                    assert g['step'] == 2

            # Next step matches legacy model closely (exact same optimizer state + weights).
            _step_with_synthetic_grads(model_leg, opt_leg, pg_leg, seed=730)
            _step_with_synthetic_grads(model_new, opt_new, pg_new, seed=730)
            for (name, pa), (_, pb) in zip(
                model_leg.module.named_parameters(), model_new.module.named_parameters()
            ):
                torch.testing.assert_close(
                    pb.data, pa.data, rtol=2e-2, atol=2e-2, msg=lambda s, n=name: f'{n}: {s}'
                )
