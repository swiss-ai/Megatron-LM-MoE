# Copyright (c) 2026, Swiss AI Initiative. All rights reserved.

"""Distributed checkpointing tests for row-sharded DistributedOptimizer(MDDecoupling).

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
from megatron.core.optimizer.md_decoupling import (
    MDDecoupling,
    get_megatron_mddecoupling_optimizer,
    md_layer_wise_param_predicate,
    md_row_sharded_param_predicate,
)
from megatron.core.optimizer.optimizer import ChainedOptimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import MegatronModule
from megatron.training.training import wrap_model_chunks_with_ddp
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _wrap_and_build_optimizer(model, transformer_config: TransformerConfig, gains_mode: str):
    ddp_model = wrap_model_chunks_with_ddp(
        [model],
        transformer_config,
        DistributedDataParallelConfig(),
        use_layer_wise_distributed_optimizer=True,
        layer_wise_param_predicate=md_layer_wise_param_predicate(),
        row_sharded_param_predicate=md_row_sharded_param_predicate('row'),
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
        hypersphere_embedding_mode='row',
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


def _build_gpt_md_row_sharded(seed: int, gains_mode: str = 'rowcol'):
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


class _PPAgnosticRowShardedModel(MegatronModule):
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


def _build_pp_agnostic_md_row_sharded(seed: int, gains_mode: str = 'rowcol'):
    torch.manual_seed(seed)
    transformer_config = TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        bf16=True,
        pipeline_dtype=torch.bfloat16,
    )
    model = _PPAgnosticRowShardedModel(transformer_config).bfloat16().cuda()
    return _wrap_and_build_optimizer(model, transformer_config, gains_mode)


def _step_with_synthetic_grads(ddp_model, optimizer, pg_collection, seed: int):
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    dp_group = pg_collection.dp_cp
    dp_src = torch.distributed.get_process_group_ranks(dp_group)[0]
    torch.manual_seed(seed + tp_rank)
    for param in ddp_model.parameters():
        grad = torch.randn_like(param.main_grad)
        torch.distributed.broadcast(grad, src=dp_src, group=dp_group)
        param.main_grad.copy_(grad)
    optimizer.step()


def _get_row_sharded_md_opt(optimizer: ChainedOptimizer) -> DistributedOptimizer:
    (row_md,) = [
        opt
        for opt in optimizer.chained_optimizers
        if isinstance(opt, DistributedOptimizer) and isinstance(opt.optimizer, MDDecoupling)
    ]
    return row_md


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
class TestMDDecouplingRowShardedCheckpointing:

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
            tmp_path_dist_ckpt / f'md_rowshard_rt_{sharding_type}_{gains_mode}', sync=True
        ) as ckpt_dir:
            model_a, opt_a, pg_a = _build_gpt_md_row_sharded(seed=10, gains_mode=gains_mode)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=100)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=200)

            row_md_a = _get_row_sharded_md_opt(opt_a)
            assert row_md_a._has_extra_state()

            model_sd_a = model_a.sharded_state_dict()
            save(
                {
                    'model': model_sd_a,
                    'optimizer': opt_a.sharded_state_dict(model_sd_a, metadata=metadata),
                },
                ckpt_dir,
            )

            # Build fresh model & optimizer with different seed and empty optimizer state.
            model_b, opt_b, pg_b = _build_gpt_md_row_sharded(seed=99, gains_mode=gains_mode)
            row_md_b = _get_row_sharded_md_opt(opt_b)
            assert len(row_md_b.optimizer.state) == 0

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
            for g_a, g_b in zip(row_md_a.optimizer.param_groups, row_md_b.optimizer.param_groups):
                assert g_a['step'] == g_b['step'] == 2
                for p_a, p_b in zip(g_a['params'], g_b['params']):
                    assert torch.equal(p_a, p_b)
                    s_a, s_b = row_md_a.optimizer.state[p_a], row_md_b.optimizer.state[p_b]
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
                tmp_path_dist_ckpt / f'md_rs_full_{src_tp}_to_{dest_tp}_{gains_mode}_a', sync=True
            ) as ckpt_a,
            TempNamedDir(
                tmp_path_dist_ckpt / f'md_rs_full_{src_tp}_to_{dest_tp}_{gains_mode}_b', sync=True
            ) as ckpt_b,
        ):
            Utils.initialize_model_parallel(
                tensor_model_parallel_size=src_tp, pipeline_model_parallel_size=1
            )
            model_a, opt_a, pg_a = _build_gpt_md_row_sharded(seed=11, gains_mode=gains_mode)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=111)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=222)
            save(opt_a.sharded_state_dict(model_a.sharded_state_dict(), metadata=metadata), ckpt_a)
            Utils.destroy_model_parallel()

            Utils.initialize_model_parallel(
                tensor_model_parallel_size=dest_tp, pipeline_model_parallel_size=1
            )
            model_b, opt_b, _ = _build_gpt_md_row_sharded(seed=77, gains_mode=gains_mode)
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
            TempNamedDir(tmp_path_dist_ckpt / 'md_rs_dp_rowcol_a', sync=True) as ckpt_a,
            TempNamedDir(tmp_path_dist_ckpt / 'md_rs_dp_rowcol_b', sync=True) as ckpt_b,
        ):
            # Save with PP=2 -> DP = WORLD_SIZE // 2.
            Utils.initialize_model_parallel(
                tensor_model_parallel_size=1, pipeline_model_parallel_size=2
            )
            model_a, opt_a, pg_a = _build_pp_agnostic_md_row_sharded(seed=21, gains_mode='rowcol')
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=121)
            _step_with_synthetic_grads(model_a, opt_a, pg_a, seed=221)
            save(opt_a.sharded_state_dict(model_a.sharded_state_dict(), metadata=metadata), ckpt_a)
            Utils.destroy_model_parallel()

            # Load with PP=1 -> DP = WORLD_SIZE (2x DP ranks loading dp_group_idx_0 + gains).
            Utils.initialize_model_parallel(
                tensor_model_parallel_size=1, pipeline_model_parallel_size=1
            )
            model_b, opt_b, _ = _build_pp_agnostic_md_row_sharded(seed=88, gains_mode='rowcol')
            model_sd_b = model_b.sharded_state_dict()
            loaded = load(
                opt_b.sharded_state_dict(model_sd_b, is_loading=True, metadata=metadata), ckpt_a
            )
            opt_b.load_state_dict(loaded)
            save(opt_b.sharded_state_dict(model_sd_b, metadata=metadata), ckpt_b)

            # Compare LayerWise MD (chained_0) and row-sharded DistOpt(MD) buckets + all MD gain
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
        model, opt, pg = _build_gpt_md_row_sharded(seed=31, gains_mode='rowcol')
        _step_with_synthetic_grads(model, opt, pg, seed=310)
        row_md = _get_row_sharded_md_opt(opt)

        with pytest.raises(NotImplementedError, match='extra optimizer state'):
            row_md.get_parameter_state_dp_zero(use_gloo_comm=False)

        with pytest.raises(NotImplementedError, match='extra optimizer state'):
            row_md.sharded_state_dict(
                model.sharded_state_dict(),
                metadata={'distrib_optim_sharding_type': 'dp_zero_gather_scatter'},
            )
