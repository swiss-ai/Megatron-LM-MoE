# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
import pytest
import torch
from transformer_engine.pytorch.fp8 import check_fp8_support, fp8_autocast

from megatron.core import parallel_state
from megatron.core.dist_checkpointing import load, load_plain_tensors, save
from megatron.core.dist_checkpointing.dict_utils import diff
from megatron.core.dist_checkpointing.strategies.fully_parallel import (
    FullyParallelLoadStrategyWrapper,
    FullyParallelSaveStrategyWrapper,
)
from megatron.core.dist_checkpointing.strategies.torch import (
    TorchDistLoadShardedStrategy,
    TorchDistSaveShardedStrategy,
)
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_submodules,
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.experts import (
    GroupedMLPSubmodules,
    OffloadingExpertsMLP,
    SequentialMLP,
    TEGroupedMLP,
)
from megatron.core.transformer.moe.moe_layer import MoESubmodules
from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_te_min_version
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

fp8_available, reason_for_no_fp8 = check_fp8_support()


def initialize_expert_layer(seed, glu=True, expert_type='sequential', fp8=False, **config_kwargs):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    pg_collection = get_default_pg_collection()

    pp_size = parallel_state.get_pipeline_model_parallel_world_size()
    num_moe_experts = 8
    num_local_experts = num_moe_experts // parallel_state.get_expert_model_parallel_world_size()
    default_config_kwargs = dict(
        num_layers=pp_size,
        hidden_size=16,
        num_attention_heads=4,
        num_moe_experts=num_moe_experts,
        use_cpu_initialization=True,
        gated_linear_unit=glu,
        fp8="hybrid" if fp8 else None,
        add_bias_linear=False,
    )
    default_config_kwargs.update(**config_kwargs)
    transformer_config = TransformerConfig(**default_config_kwargs)
    if expert_type == 'te_grouped':
        layer_submodules = get_gpt_layer_with_transformer_engine_submodules(
            num_experts=num_moe_experts, moe_grouped_gemm=True
        )
        mlp_submodules = get_submodules(layer_submodules.mlp)
        assert isinstance(mlp_submodules, MoESubmodules)
        experts_submodules = get_submodules(mlp_submodules.experts)
        assert isinstance(experts_submodules, GroupedMLPSubmodules)
        model = TEGroupedMLP(
            num_local_experts, transformer_config, experts_submodules, pg_collection
        )
    elif expert_type == 'sequential':
        layer_submodules = get_gpt_layer_local_submodules(
            num_experts=num_moe_experts, moe_grouped_gemm=False
        )
        mlp_submodules = get_submodules(layer_submodules.mlp)
        assert isinstance(mlp_submodules, MoESubmodules)
        experts_submodules = get_submodules(mlp_submodules.experts)
        assert isinstance(experts_submodules, MLPSubmodules)
        model = SequentialMLP(
            num_local_experts, transformer_config, experts_submodules, pg_collection
        )
    elif expert_type == 'te_sequential':
        layer_submodules = get_gpt_layer_with_transformer_engine_submodules(
            num_experts=num_moe_experts, moe_grouped_gemm=False
        )
        mlp_submodules = get_submodules(layer_submodules.mlp)
        assert isinstance(mlp_submodules, MoESubmodules)
        experts_submodules = get_submodules(mlp_submodules.experts)
        assert isinstance(experts_submodules, MLPSubmodules)
        model = SequentialMLP(
            num_local_experts, transformer_config, experts_submodules, pg_collection
        )
    elif expert_type in ('offloading', 'offloading_fp8'):
        transformer_config.gradient_accumulation_fusion = True
        transformer_config.moe_use_offloading_experts = True
        transformer_config.moe_offloading_num_chunks = 1
        if expert_type == 'offloading_fp8':
            transformer_config.moe_use_inplace_fp8_param = True
            transformer_config.moe_use_extra_fp8_param_storage = True
        model = OffloadingExpertsMLP(num_local_experts, transformer_config, pg_collection)
    else:
        raise ValueError(
            'expert_type can only be one of '
            '["sequential", "te_sequential", "te_grouped", "offloading", "offloading_fp8"]'
        )
    return model


expert_type = ['sequential']
src_dest_expert_type = []
legacy_offloading_dest_type = ['sequential']
canonical_offloading_pairs = [
    ('sequential', 'offloading'),
    ('offloading', 'sequential'),
    ('sequential', 'offloading_fp8'),
    ('offloading_fp8', 'sequential'),
    ('offloading', 'offloading_fp8'),
    ('offloading_fp8', 'offloading'),
]
if is_te_min_version("1.7.0.dev0"):
    expert_type.append('te_sequential')
    src_dest_expert_type.append(('sequential', 'te_sequential'))
    src_dest_expert_type.append(('te_sequential', 'sequential'))
if is_te_min_version("1.9.0.dev0"):
    expert_type.append('te_grouped')
    src_dest_expert_type.append(('te_sequential', 'te_grouped'))
    src_dest_expert_type.append(('te_grouped', 'te_sequential'))
    legacy_offloading_dest_type.append('te_grouped')
    canonical_offloading_pairs.extend(
        [
            ('te_grouped', 'offloading'),
            ('offloading', 'te_grouped'),
            ('te_grouped', 'offloading_fp8'),
            ('offloading_fp8', 'te_grouped'),
        ]
    )


class TestExpertLayerReconfiguration:
    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.parametrize("src_type,dest_type", canonical_offloading_pairs)
    @pytest.mark.parametrize("use_glu", [False, True])
    @pytest.mark.parametrize("singleton_local_shards", [False, True])
    def test_offloading_checkpoint_uses_canonical_expert_schema(
        self, tmp_path_dist_ckpt, src_type, dest_type, use_glu, singleton_local_shards
    ):
        metadata = {
            'singleton_local_shards': singleton_local_shards,
            'moe_expert_checkpoint_schema': 'sequential',
            'moe_expert_checkpoint_has_te_extra_state': False,
        }
        Utils.initialize_model_parallel(1, 1)
        with TempNamedDir(
            tmp_path_dist_ckpt / f'test_canonical_{src_type}_to_{dest_type}'
        ) as ckpt_dir:
            source = initialize_expert_layer(1, use_glu, expert_type=src_type)
            save(source.sharded_state_dict(metadata=metadata), ckpt_dir)
            expected = load_plain_tensors(ckpt_dir)
            assert any('linear_fc1.weight' in key for key in expected)
            assert not any('experts.weight1' in key for key in expected)
            Utils.destroy_model_parallel()

            metadata.pop("dp_cp_group", None)
            Utils.initialize_model_parallel(1, 1)
            destination = initialize_expert_layer(2, use_glu, expert_type=dest_type)
            loaded = load(destination.sharded_state_dict(metadata=metadata), ckpt_dir)
            destination.load_state_dict(loaded, strict=False)

            roundtrip_dir = ckpt_dir / 'roundtrip'
            if Utils.rank == 0:
                roundtrip_dir.mkdir()
            torch.distributed.barrier()
            save(destination.sharded_state_dict(metadata=metadata), roundtrip_dir)
            actual = load_plain_tensors(roundtrip_dir)
            diffs = diff(expected, actual)
            assert not any(map(bool, diffs)), diffs

    @pytest.mark.internal
    @pytest.mark.parametrize("src_type", ['offloading', 'offloading_fp8'])
    @pytest.mark.parametrize("dest_type", legacy_offloading_dest_type)
    @pytest.mark.parametrize("use_glu", [False, True])
    @pytest.mark.parametrize("singleton_local_shards", [False, True])
    def test_legacy_offloading_checkpoint_loads_into_canonical_experts(
        self, tmp_path_dist_ckpt, src_type, dest_type, use_glu, singleton_local_shards
    ):
        metadata = {
            'singleton_local_shards': singleton_local_shards,
            'moe_expert_checkpoint_schema': 'legacy_offloading',
            'moe_expert_checkpoint_has_te_extra_state': False,
        }
        Utils.initialize_model_parallel(1, 1)
        with TempNamedDir(
            tmp_path_dist_ckpt / f'test_legacy_{src_type}_to_{dest_type}'
        ) as ckpt_dir:
            source = initialize_expert_layer(1, use_glu, expert_type=src_type)
            if src_type == 'offloading_fp8':
                expected_fc1 = [
                    source.weight1[i].detach().clone() for i in range(source.num_local_experts)
                ]
                expected_fc2 = [
                    source.weight2[i].detach().clone() for i in range(source.num_local_experts)
                ]
            else:
                expected_fc1 = [
                    getattr(source, f'weight1_expert_{i}').detach().t().contiguous()
                    for i in range(source.num_local_experts)
                ]
                expected_fc2 = [
                    getattr(source, f'weight2_expert_{i}').detach().t().contiguous()
                    for i in range(source.num_local_experts)
                ]
            save(source.sharded_state_dict(metadata=metadata), ckpt_dir)
            Utils.destroy_model_parallel()

            metadata.pop("dp_cp_group", None)
            Utils.initialize_model_parallel(1, 1)
            destination = initialize_expert_layer(2, use_glu, expert_type=dest_type)
            loaded = load(destination.sharded_state_dict(metadata=metadata), ckpt_dir)
            destination.load_state_dict(loaded, strict=False)

            for i in range(destination.num_local_experts):
                if dest_type == 'te_grouped':
                    actual_fc1 = getattr(destination.linear_fc1, f'weight{i}')
                    actual_fc2 = getattr(destination.linear_fc2, f'weight{i}')
                else:
                    actual_fc1 = destination.local_experts[i].linear_fc1.weight
                    actual_fc2 = destination.local_experts[i].linear_fc2.weight
                assert torch.equal(actual_fc1.cpu(), expected_fc1[i].cpu())
                assert torch.equal(actual_fc2.cpu(), expected_fc2[i].cpu())

    @pytest.mark.internal
    @pytest.mark.skipif(Utils.world_size < 4, reason="EP/ETP resharding test requires four ranks")
    @pytest.mark.parametrize("dest_type", legacy_offloading_dest_type)
    @pytest.mark.parametrize("use_glu", [False, True])
    def test_legacy_offloading_checkpoint_reshards_across_ep_and_expert_tp(
        self, tmp_path_dist_ckpt, dest_type, use_glu
    ):
        metadata = {
            'singleton_local_shards': False,
            'moe_expert_checkpoint_schema': 'legacy_offloading',
            'moe_expert_checkpoint_has_te_extra_state': False,
        }
        Utils.initialize_model_parallel(
            2, 1, expert_model_parallel_size=1, expert_tensor_parallel_size=1
        )
        with TempNamedDir(
            tmp_path_dist_ckpt / f'test_legacy_reshard_to_{dest_type}_glu{int(use_glu)}'
        ) as ckpt_dir:
            source = initialize_expert_layer(1, use_glu, expert_type='offloading_fp8')
            expected_fc1 = [
                source.weight1[i].detach().cpu().clone() for i in range(source.num_local_experts)
            ]
            expected_fc2 = [
                source.weight2[i].detach().cpu().clone() for i in range(source.num_local_experts)
            ]
            save(source.sharded_state_dict(metadata=metadata), ckpt_dir)
            Utils.destroy_model_parallel()

            metadata.pop("dp_cp_group", None)
            Utils.initialize_model_parallel(2, 1, expert_model_parallel_size=2)
            destination = initialize_expert_layer(2, use_glu, expert_type=dest_type)
            loaded = load(destination.sharded_state_dict(metadata=metadata), ckpt_dir)
            destination.load_state_dict(loaded, strict=False)

            ep_rank = parallel_state.get_expert_model_parallel_rank()
            etp_rank = parallel_state.get_expert_tensor_parallel_rank()
            etp_size = parallel_state.get_expert_tensor_parallel_world_size()
            assert etp_size == 2
            offset = ep_rank * destination.num_local_experts
            for i in range(destination.num_local_experts):
                g_idx = offset + i
                if dest_type == 'te_grouped':
                    actual_fc1 = getattr(destination.linear_fc1, f'weight{i}').cpu()
                    actual_fc2 = getattr(destination.linear_fc2, f'weight{i}').cpu()
                else:
                    actual_fc1 = destination.local_experts[i].linear_fc1.weight.cpu()
                    actual_fc2 = destination.local_experts[i].linear_fc2.weight.cpu()
                if use_glu:
                    w, v = torch.chunk(expected_fc1[g_idx], 2, dim=0)
                    exp_fc1 = torch.cat(
                        [torch.chunk(w, etp_size, dim=0)[etp_rank], torch.chunk(v, etp_size, dim=0)[etp_rank]],
                        dim=0,
                    )
                else:
                    exp_fc1 = torch.chunk(expected_fc1[g_idx], etp_size, dim=0)[etp_rank]
                exp_fc2 = torch.chunk(expected_fc2[g_idx], etp_size, dim=1)[etp_rank]
                assert torch.equal(actual_fc1, exp_fc1)
                assert torch.equal(actual_fc2, exp_fc2)

    @pytest.mark.internal
    @pytest.mark.parametrize(
        "use_fpsl,src_tp_pp_ep_etp,dest_tp_pp_ep_etp,use_glu",
        [
            # changing PP is impossible because the number of layers must be the same
            (False, (2, 4, 1, 2), (2, 4, 1, 2), False),
            (True, (2, 4, 1, 2), (2, 4, 1, 2), False),
            (False, (2, 4, 1, 2), (1, 4, 1, 2), False),
            (True, (2, 1, 1, 2), (1, 1, 1, 2), False),
            (False, (1, 1, 1, 1), (1, 1, 1, 1), False),
            (True, (1, 1, 1, 1), (1, 1, 4, 1), False),
            (False, (1, 1, 8, 1), (1, 1, 2, 1), False),
            (False, (2, 2, 2, 2), (4, 2, 1, 4), False),
            (True, (1, 1, 4, 1), (8, 1, 1, 1), False),
            (False, (1, 8, 1, 1), (1, 8, 1, 1), False),
            (False, (1, 1, 4, 1), (2, 1, 1, 2), False),
            (False, (2, 1, 4, 1), (2, 1, 1, 4), False),
            (False, (1, 1, 1, 1), (1, 1, 1, 1), True),
            (False, (1, 1, 1, 1), (1, 1, 4, 1), True),
            (True, (1, 1, 1, 1), (2, 1, 1, 1), True),
            (False, (1, 1, 4, 1), (8, 1, 1, 8), True),
        ],
    )
    @pytest.mark.parametrize("expert_type", expert_type)
    @pytest.mark.parametrize(
        "load_order,store_order",
        [
            ("tp-ep-dp-pp", "tp-ep-dp-pp"),
            # ("tp-ep-dp-pp", "ep-tp-dp-pp"),
            # ("ep-tp-dp-pp", "ep-tp-dp-pp"),
            # ("ep-tp-dp-pp", "tp-ep-dp-pp"),
        ],
    )
    @pytest.mark.parametrize('singleton_local_shards', [True, False])
    def test_parallel_reconfiguration_e2e(
        self,
        tmp_path_dist_ckpt,
        src_tp_pp_ep_etp,
        dest_tp_pp_ep_etp,
        use_glu,
        use_fpsl,
        expert_type,
        load_order,
        store_order,
        singleton_local_shards,
    ):
        """Test model saving and loading with different TP/PP/EP/ETP(expert-tensor-parallel)"""
        src_tp, src_pp, src_ep, src_etp = src_tp_pp_ep_etp
        dest_tp, dest_pp, dest_ep, dest_etp = dest_tp_pp_ep_etp
        metadata = {'singleton_local_shards': singleton_local_shards}
        # Save checkpoint A
        Utils.initialize_model_parallel(
            src_tp,
            src_pp,
            expert_model_parallel_size=src_ep,
            expert_tensor_parallel_size=src_etp,
            order=store_order,
        )
        with (
            TempNamedDir(
                tmp_path_dist_ckpt / 'test_expert_layer_reconfiguration_model_A'
            ) as ckpt_dir_A,
            TempNamedDir(
                tmp_path_dist_ckpt / 'test_expert_layer_reconfiguration_model_B'
            ) as ckpt_dir_B,
        ):
            layer_prefix = f'{parallel_state.get_pipeline_model_parallel_rank()}.'
            model_A = initialize_expert_layer(1, use_glu, expert_type)
            sharded_state_dict = model_A.sharded_state_dict(prefix=layer_prefix, metadata=metadata)

            save_strategy = TorchDistSaveShardedStrategy()
            if use_fpsl:
                save_strategy = FullyParallelSaveStrategyWrapper(
                    save_strategy,
                    parallel_state.get_data_parallel_group(with_context_parallel=True),
                    True,
                )
            save(sharded_state_dict, ckpt_dir_A, save_strategy)
            Utils.destroy_model_parallel()

            if "dp_cp_group" in metadata.keys():
                del metadata["dp_cp_group"]

            # Load checkpoint A with different TP/PP/EP and save as checkpoint B
            # No FPS this time, only FPL
            Utils.initialize_model_parallel(
                dest_tp,
                dest_pp,
                expert_model_parallel_size=dest_ep,
                expert_tensor_parallel_size=dest_etp,
                order=load_order,
            )
            model_B = initialize_expert_layer(1, use_glu, expert_type)
            if use_fpsl:
                load_strategy = TorchDistLoadShardedStrategy()
                load_strategy = FullyParallelLoadStrategyWrapper(
                    load_strategy,
                    parallel_state.get_data_parallel_group(with_context_parallel=True),
                )
            else:
                load_strategy = None
            state_dict = load(
                model_B.sharded_state_dict(prefix=layer_prefix, metadata=metadata),
                ckpt_dir_A,
                load_strategy,
            )
            model_B.load_state_dict(
                {k.removeprefix(layer_prefix): v for k, v in state_dict.items()}
            )
            save(model_B.sharded_state_dict(prefix=layer_prefix, metadata=metadata), ckpt_dir_B)
            Utils.destroy_model_parallel()

            # Test both checkpoints are equal
            Utils.initialize_model_parallel(1, 1)
            state_dict_A = load_plain_tensors(ckpt_dir_A)
            state_dict_B = load_plain_tensors(ckpt_dir_B)
            diffs = diff(state_dict_A, state_dict_B)
            assert not any(map(bool, diffs)), diffs

    @pytest.mark.internal
    @pytest.mark.parametrize(
        "src_tp_pp_exp,dest_tp_pp_exp,use_glu,singleton_local_shards",
        [
            # changing PP is impossible because the number of layers must be the same
            ((2, 4, 1), (2, 4, 1), False, False),
            ((1, 1, 1), (1, 1, 4), False, True),
            ((2, 2, 2), (4, 2, 1), False, False),
            ((1, 1, 4), (8, 1, 1), False, True),
            ((2, 1, 4), (1, 1, 8), False, False),
            ((2, 4, 1), (2, 4, 1), True, True),
            ((1, 1, 1), (1, 1, 4), True, False),
            ((2, 2, 2), (4, 2, 1), True, True),
            ((1, 1, 4), (8, 1, 1), True, False),
            ((2, 1, 4), (1, 1, 8), True, True),
        ],
    )
    @pytest.mark.parametrize("src_module,dest_module", src_dest_expert_type)
    def test_sequential_grouped_mlp_interchangeable(
        self,
        tmp_path_dist_ckpt,
        src_tp_pp_exp,
        dest_tp_pp_exp,
        use_glu,
        src_module,
        dest_module,
        singleton_local_shards,
    ):
        """Test model saving and loading with different TP/PP/expert parallelism"""
        src_tp, src_pp, src_exp = src_tp_pp_exp
        dest_tp, dest_pp, dest_exp = dest_tp_pp_exp
        metadata = {'singleton_local_shards': singleton_local_shards}
        uses_offloading = src_module.startswith('offloading') or dest_module.startswith(
            'offloading'
        )
        if uses_offloading:
            metadata['moe_expert_checkpoint_schema'] = 'sequential'
            metadata['moe_expert_checkpoint_has_te_extra_state'] = False
        # Save checkpoint A
        src_parallel_kwargs = {'expert_model_parallel_size': src_exp}
        if src_module.startswith('offloading'):
            src_parallel_kwargs['expert_tensor_parallel_size'] = 1
        Utils.initialize_model_parallel(src_tp, src_pp, **src_parallel_kwargs)
        with (
            TempNamedDir(
                tmp_path_dist_ckpt / 'test_sequential_grouped_mlp_interchangeable_model_A'
            ) as ckpt_dir_A,
            TempNamedDir(
                tmp_path_dist_ckpt / 'test_sequential_grouped_mlp_interchangeable_model_B'
            ) as ckpt_dir_B,
        ):
            layer_prefix = f'{parallel_state.get_pipeline_model_parallel_rank()}.'
            model_A = initialize_expert_layer(1, use_glu, expert_type=src_module)
            sharded_state_dict = model_A.sharded_state_dict(prefix=layer_prefix, metadata=metadata)

            save_strategy = TorchDistSaveShardedStrategy()
            save(sharded_state_dict, ckpt_dir_A, save_strategy)
            Utils.destroy_model_parallel()

            if "dp_cp_group" in metadata.keys():
                del metadata["dp_cp_group"]

            dest_parallel_kwargs = {'expert_model_parallel_size': dest_exp}
            if dest_module.startswith('offloading'):
                dest_parallel_kwargs['expert_tensor_parallel_size'] = 1
            Utils.initialize_model_parallel(dest_tp, dest_pp, **dest_parallel_kwargs)
            model_B = initialize_expert_layer(1, use_glu, expert_type=dest_module)
            load_strategy = None
            state_dict = load(
                model_B.sharded_state_dict(prefix=layer_prefix, metadata=metadata),
                ckpt_dir_A,
                load_strategy,
            )
            model_B.load_state_dict(
                {k.removeprefix(layer_prefix): v for k, v in state_dict.items()},
                strict=not uses_offloading,
            )
            save(model_B.sharded_state_dict(prefix=layer_prefix, metadata=metadata), ckpt_dir_B)
            Utils.destroy_model_parallel()

            # Test both checkpoints are equal
            Utils.initialize_model_parallel(1, 1)
            state_dict_A = load_plain_tensors(ckpt_dir_A)
            state_dict_B = load_plain_tensors(ckpt_dir_B)
            diffs = diff(state_dict_A, state_dict_B)
            assert not any(map(bool, diffs)), diffs
            Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(Utils.world_size < 4, reason="EP/ETP resharding test requires four ranks")
    @pytest.mark.parametrize(
        "src_module,dest_module,src_ep,dest_ep",
        [
            ('offloading', 'sequential', 1, 2),
            ('sequential', 'offloading', 2, 1),
            ('offloading_fp8', 'sequential', 1, 2),
            ('sequential', 'offloading_fp8', 2, 1),
        ],
    )
    def test_offloading_checkpoint_reshards_across_ep_and_expert_tp(
        self, tmp_path_dist_ckpt, src_module, dest_module, src_ep, dest_ep
    ):
        """Reshard canonical checkpoints between offloading (ETP=1) and Sequential (ETP=TP=2)."""
        self.test_sequential_grouped_mlp_interchangeable(
            tmp_path_dist_ckpt,
            src_tp_pp_exp=(2, 1, src_ep),
            dest_tp_pp_exp=(2, 1, dest_ep),
            use_glu=True,
            src_module=src_module,
            dest_module=dest_module,
            singleton_local_shards=False,
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_te_min_version("1.11.0"),
        reason="FP8 support of TEGroupedMLP is only available in TE 1.11.0 and later.",
    )
    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    @pytest.mark.parametrize(
        "src_module,dst_module,src_tp_pp_exp,dest_tp_pp_exp",
        [
            # Changing tp/pp/dp doesn't affect _extra_state
            ('te_sequential', 'te_grouped', (1, 1, 1), (1, 1, 4)),
            ('te_sequential', 'te_grouped', (1, 1, 4), (1, 1, 1)),
            ('te_grouped', 'te_sequential', (1, 1, 1), (1, 1, 4)),
            ('te_grouped', 'te_sequential', (1, 1, 4), (1, 1, 1)),
        ],
    )
    @pytest.mark.parametrize('singleton_local_shards', [True, False])
    def test_sequential_grouped_mlp_extra_state(
        self,
        tmp_path_dist_ckpt,
        src_tp_pp_exp,
        dest_tp_pp_exp,
        src_module,
        dst_module,
        singleton_local_shards,
    ):
        """Test saving and loading _extra_state"""
        src_tp, src_pp, src_exp = src_tp_pp_exp
        dest_tp, dest_pp, dest_exp = dest_tp_pp_exp
        metadata = {'singleton_local_shards': singleton_local_shards}
        use_glu = True
        Utils.initialize_model_parallel(src_tp, src_pp, expert_model_parallel_size=src_exp)
        with (
            TempNamedDir(tmp_path_dist_ckpt / 'test_grouped_mlp_extra_state_model_A') as ckpt_dir_A,
            TempNamedDir(tmp_path_dist_ckpt / 'test_grouped_mlp_extra_state_model_B') as ckpt_dir_B,
            fp8_autocast(),
        ):
            tokens_per_expert = torch.tensor([16] * (8 // src_exp))
            input_tensor = torch.randn(tokens_per_expert.sum(), 16, device="cuda")
            probs = torch.rand((tokens_per_expert.sum(),), dtype=torch.float32, device="cuda")

            # Save checkpoint A
            layer_prefix = f'{parallel_state.get_pipeline_model_parallel_rank()}.'
            model_A = initialize_expert_layer(1, use_glu, expert_type=src_module, fp8=True)
            model_A = model_A.cuda()
            # fp8 meta is initialized at the first step
            model_A(input_tensor, tokens_per_expert, probs)
            sharded_state_dict = model_A.sharded_state_dict(prefix=layer_prefix, metadata=metadata)

            save_strategy = TorchDistSaveShardedStrategy()
            save(sharded_state_dict, ckpt_dir_A, save_strategy)
            Utils.destroy_model_parallel()

            if "dp_cp_group" in metadata.keys():
                del metadata["dp_cp_group"]

            Utils.initialize_model_parallel(dest_tp, dest_pp, expert_model_parallel_size=dest_exp)
            load_strategy = None

            # model_A load checkpoint A
            model_A = initialize_expert_layer(1, use_glu, expert_type=src_module, fp8=True)
            model_A = model_A.cuda()
            state_dict = load(
                model_A.sharded_state_dict(prefix=layer_prefix, metadata=metadata),
                ckpt_dir_A,
                load_strategy,
            )
            model_A.load_state_dict(
                {k.removeprefix(layer_prefix): v for k, v in state_dict.items()}
            )

            # model_B load checkpoint A
            model_B = initialize_expert_layer(1, use_glu, expert_type=dst_module, fp8=True)
            model_B = model_B.cuda()
            state_dict = load(
                model_B.sharded_state_dict(prefix=layer_prefix, metadata=metadata),
                ckpt_dir_A,
                load_strategy,
            )
            model_B.load_state_dict(
                {k.removeprefix(layer_prefix): v for k, v in state_dict.items()}
            )

            # Should be bitwise equal
            if src_module == "te_grouped":
                model_A, model_B = model_B, model_A
            # Compare amax_history
            torch.testing.assert_close(
                torch.cat(
                    [
                        model_A.local_experts[i]
                        .linear_fc1.fp8_meta["scaling_fwd"]
                        .amax_history.view(-1, 1)
                        for i in range(8 // dest_exp)
                    ],
                    dim=1,
                ).view(model_A.local_experts[0].linear_fc1.fp8_meta["recipe"].amax_history_len, -1),
                model_B.linear_fc1.fp8_meta["scaling_fwd"].amax_history,
                rtol=0,
                atol=0,
            )
            # Compare scale
            torch.testing.assert_close(
                torch.cat(
                    [
                        model_A.local_experts[i]
                        .linear_fc1.fp8_meta["scaling_fwd"]
                        .scale.view(-1, 1)
                        for i in range(8 // dest_exp)
                    ],
                    dim=1,
                ).view(-1),
                model_B.linear_fc1.fp8_meta["scaling_fwd"].scale,
                rtol=0,
                atol=0,
            )

            Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(
        not is_te_min_version("1.9.0"),
        reason="TEGroupedMLP is only supported in TE 1.9.0 and later.",
    )
    @pytest.mark.parametrize("ep_size", [1, 2])
    def test_te_grouped_linear_torch_native(self, tmp_path_dist_ckpt, ep_size):
        """Test saving and loading torch native checkpoints"""
        use_glu = True
        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=ep_size)
        with TempNamedDir(tmp_path_dist_ckpt / 'test_te_grouped_linear_torch_native') as ckpt_dir:
            tokens_per_expert = torch.tensor([16] * (8 // ep_size))
            input_tensor = torch.randn(tokens_per_expert.sum(), 16, device="cuda")
            probs = torch.rand((tokens_per_expert.sum(),), dtype=torch.float32, device="cuda")

            # Save checkpoint
            model = initialize_expert_layer(1, use_glu, expert_type="te_grouped")
            model = model.cuda()
            model(input_tensor, tokens_per_expert, probs)
            torch.save(model.state_dict(), ckpt_dir / f"model_ep{torch.distributed.get_rank()}.pt")

            # Load checkpoint
            state_dict = torch.load(ckpt_dir / f"model_ep{torch.distributed.get_rank()}.pt")
            model.load_state_dict(state_dict)

            Utils.destroy_model_parallel()
