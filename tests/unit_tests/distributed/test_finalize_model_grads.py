# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import inspect
import os
from types import SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import (
    _allreduce_non_tensor_model_parallel_grads,
    _allreduce_word_embedding_grads,
    _log_global_router_metrics,
    _log_microbatch_router_metrics,
    _update_router_qb_beta,
    reset_model_temporary_tensors,
)
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def _router_qb_model(config, **buffers):
    model = torch.nn.Module()
    model.config = config
    model.ddp_config = DistributedDataParallelConfig()
    model.router = torch.nn.Module()
    for name, tensor in buffers.items():
        model.router.register_buffer(name, tensor.clone())
    return model


def _router_qb_config(ema=0.25, method="average", num_bins=1000):
    return TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=1,
        use_cpu_initialization=True,
        moe_router_load_balancing_type="quantile_balancing",
        moe_router_quantile_balancing_ema=ema,
        moe_router_quantile_balancing_method=method,
        moe_router_quantile_balancing_num_bins=num_bins,
    )


def _router_metric_model(sample_count=2):
    config = SimpleNamespace(
        moe_router_violation_metrics=["mbs", "seq"],
        moe_router_load_balancing_type="none",
        num_layers=1,
        mtp_num_layers=None,
    )
    model = torch.nn.Module()
    model.config = config
    model.router = torch.nn.Module()
    model.router.topk = 2
    model.router.layer_number = 1
    model.router.tp_cp_group = object()
    model.router.register_buffer(
        "mbs_expert_load_samples",
        torch.tensor([[4.0, 2.0, 1.0, 1.0, 4.0], [2.0, 2.0, 2.0, 2.0, 4.0]]),
        persistent=False,
    )
    model.router.register_buffer(
        "seq_expert_load_samples",
        torch.tensor(
            [
                [[2.0, 1.0, 1.0, 0.0, 2.0], [2.0, 1.0, 0.0, 1.0, 2.0]],
                [[1.0, 1.0, 1.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0, 2.0]],
            ]
        ),
        persistent=False,
    )
    model.router.register_buffer(
        "expert_load_sample_count", torch.tensor(sample_count), persistent=False
    )
    return model, config


def test_tensor_router_metric_samples_are_logged_and_reset(monkeypatch):
    model, config = _router_metric_model()
    saved_metrics = {}
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)

    def save_metric(name, value, *args, **kwargs):
        saved_metrics[name] = value.clone()

    monkeypatch.setitem(
        _log_microbatch_router_metrics.__globals__, "save_to_aux_losses_tracker", save_metric
    )

    _log_microbatch_router_metrics([model], config, dp_group=object())

    assert set(saved_metrics) == {
        f"{scope}_{metric}"
        for scope in ("expert", "seq_expert")
        for metric in (
            "max_violation",
            "min_violation",
            "median_violation",
            "std_violation",
            "entropy",
        )
    }
    buffer_data_ptrs = (
        model.router.mbs_expert_load_samples.data_ptr(),
        model.router.seq_expert_load_samples.data_ptr(),
        model.router.expert_load_sample_count.data_ptr(),
    )
    reset_model_temporary_tensors(config, [model])
    assert model.router.expert_load_sample_count.item() == 0
    assert buffer_data_ptrs == (
        model.router.mbs_expert_load_samples.data_ptr(),
        model.router.seq_expert_load_samples.data_ptr(),
        model.router.expert_load_sample_count.data_ptr(),
    )


def test_tensor_router_metric_sample_overflow_is_reported():
    model, config = _router_metric_model(sample_count=3)

    with pytest.raises(RuntimeError, match="exceeded the configured number of microbatches"):
        _log_microbatch_router_metrics([model], config, dp_group=object())


@pytest.mark.parametrize("visits", [1, 2])
def test_router_metrics_for_multiple_visits_per_microbatch(monkeypatch, visits):
    model, config = _router_metric_model(sample_count=0)
    config.moe_router_violation_metrics.append("ep")
    router = model.router
    router.config = SimpleNamespace(num_moe_experts=4, enable_cuda_graph=False, cuda_graph_impl="none")
    router.is_mtp_layer = False
    router.ep_group = object()
    router.router_visits_per_microbatch = visits
    mbs_sample = router.mbs_expert_load_samples[0]
    seq_sample = router.seq_expert_load_samples[0]
    router.mbs_expert_load_samples = None
    router.seq_expert_load_samples = None

    record = TopKRouter._record_expert_load_samples
    monkeypatch.setitem(record.__globals__, "get_num_microbatches", lambda: 5)
    for _ in range(5 * visits):
        record(router, mbs_sample, seq_sample)
    assert router.expert_load_sample_count.item() == 5 * visits
    assert router.mbs_expert_load_samples.shape[0] == 5 * visits
    assert router.seq_expert_load_samples.shape[0] == 5 * visits

    saved = {}
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setitem(
        _log_microbatch_router_metrics.__globals__,
        "save_to_aux_losses_tracker",
        lambda name, value, *args, **kwargs: saved.update({name: value.item()}),
    )
    _log_microbatch_router_metrics([model], config, dp_group=object())
    assert saved["expert_max_violation"] == pytest.approx(5.0)
    assert saved["seq_expert_max_violation"] == pytest.approx(5.0)
    assert saved["ep_expert_max_violation"] == pytest.approx(5.0)


def test_moe_router_violation_metrics_none_disables_optional_scopes(monkeypatch):
    import sys

    from megatron.training.arguments import parse_args

    cfg = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=1,
        use_cpu_initialization=True,
        moe_router_violation_metrics=["none"],
    )
    assert cfg.moe_router_violation_metrics == []

    with pytest.raises(ValueError, match="cannot be combined"):
        TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=1,
            use_cpu_initialization=True,
            moe_router_violation_metrics=["none", "mbs"],
        )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pretrain_gpt.py",
            "--num-layers",
            "1",
            "--hidden-size",
            "8",
            "--num-attention-heads",
            "1",
            "--moe-router-violation-metrics",
            "none",
        ],
    )
    args = parse_args()
    assert args.moe_router_violation_metrics == ["none"]

    # When normalized to [], _log_microbatch_router_metrics is a no-op (no all_reduce or median).
    model, _ = _router_metric_model()
    model.config = cfg

    def fail_all_reduce(*args, **kwargs):
        raise AssertionError("all_reduce should not run when moe_router_violation_metrics is empty")

    monkeypatch.setattr(torch.distributed, "all_reduce", fail_all_reduce)
    _log_microbatch_router_metrics([model], cfg, dp_group=object())


def test_global_router_metrics_include_std_and_entropy(monkeypatch):
    model, config = _router_metric_model()
    model.router.topk = 1
    model.router.register_buffer("local_tokens_per_expert", torch.tensor([4.0, 0.0, 0.0, 0.0]))
    saved_metrics = {}
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        parallel_state, "get_tensor_and_data_parallel_group", lambda **kwargs: object()
    )
    monkeypatch.setitem(_log_global_router_metrics.__globals__, "get_num_microbatches", lambda: 1)

    def save_metric(name, value, *args, **kwargs):
        saved_metrics[name] = value.clone()

    monkeypatch.setitem(
        _log_global_router_metrics.__globals__, "save_to_aux_losses_tracker", save_metric
    )

    _log_global_router_metrics([model], config)

    assert set(saved_metrics) == {
        "global_expert_max_violation",
        "global_expert_min_violation",
        "global_expert_median_violation",
        "global_expert_std_violation",
        "global_expert_entropy",
    }
    torch.testing.assert_close(
        saved_metrics["global_expert_std_violation"], torch.sqrt(torch.tensor(3.0))
    )
    torch.testing.assert_close(saved_metrics["global_expert_entropy"], torch.tensor(0.0))


class TestUpdateRouterQBBeta:
    def test_update_router_qb_beta_ema_centers_and_resets(self, monkeypatch):
        config = _router_qb_config(ema=0.25)
        model = _router_qb_model(
            config,
            qb_beta=torch.tensor([1.0, -1.0, 0.0]),
            qb_beta_accum=torch.tensor([4.0, 2.0, 0.0]),
            qb_beta_count=torch.tensor(2, dtype=torch.long),
        )
        dp_cp_group = object()
        all_reduce_calls = []
        waits = []

        class FakeWork:
            def __init__(self, index):
                self.index = index

            def wait(self):
                waits.append(self.index)

        def fake_all_reduce(tensor, op=None, group=None, async_op=False):
            all_reduce_calls.append(
                {"value": tensor.clone(), "op": op, "group": group, "async_op": async_op}
            )
            return FakeWork(len(all_reduce_calls) - 1)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        _update_router_qb_beta([model], config, dp_cp_group=dp_cp_group)

        local_avg = torch.tensor([2.0, 1.0, 0.0])
        expected = 0.25 * torch.tensor([1.0, -1.0, 0.0]) + 0.75 * local_avg
        expected = expected - expected.mean()
        torch.testing.assert_close(all_reduce_calls[0]["value"], torch.tensor([[4.0, 2.0, 0.0]]))
        torch.testing.assert_close(all_reduce_calls[1]["value"], torch.tensor([2]))
        assert all_reduce_calls[0]["op"] == torch.distributed.ReduceOp.SUM
        assert all_reduce_calls[1]["op"] == torch.distributed.ReduceOp.SUM
        assert all_reduce_calls[0]["group"] is dp_cp_group
        assert all_reduce_calls[1]["group"] is dp_cp_group
        assert all_reduce_calls[0]["async_op"] is True
        assert all_reduce_calls[1]["async_op"] is True
        assert waits == [0, 1]
        torch.testing.assert_close(model.router.qb_beta, expected)
        torch.testing.assert_close(model.router.qb_beta.mean(), torch.zeros(()))

        reset_model_temporary_tensors(config, [model])
        torch.testing.assert_close(
            model.router.qb_beta_accum, torch.zeros_like(model.router.qb_beta_accum)
        )
        assert model.router.qb_beta_count.item() == 0

    def test_update_router_qb_beta_skips_eval_modules(self, monkeypatch):
        config = _router_qb_config(ema=0.0)
        model = _router_qb_model(
            config,
            qb_beta=torch.tensor([1.0, -1.0, 0.0]),
            qb_beta_accum=torch.tensor([4.0, 2.0, 0.0]),
            qb_beta_count=torch.tensor(1, dtype=torch.long),
        )
        model.router.eval()
        before = model.router.qb_beta.clone()

        def fail_all_reduce(*args, **kwargs):
            raise AssertionError("all_reduce should not run for eval QB routers")

        monkeypatch.setattr(torch.distributed, "all_reduce", fail_all_reduce)

        _update_router_qb_beta([model], config, dp_cp_group=object())

        torch.testing.assert_close(model.router.qb_beta, before)

    def test_update_router_qb_beta_preserves_beta_without_observations(self, monkeypatch):
        config = _router_qb_config(ema=0.0)
        model = _router_qb_model(
            config,
            qb_beta=torch.tensor([2.0, -1.0, -1.0]),
            qb_beta_accum=torch.tensor([0.0, 0.0, 0.0]),
            qb_beta_count=torch.tensor(0, dtype=torch.long),
        )

        class FakeWork:
            def wait(self):
                pass

        def fake_all_reduce(tensor, op=None, group=None, async_op=False):
            del tensor, op, group, async_op
            return FakeWork()

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        _update_router_qb_beta([model], config, dp_cp_group=object())

        torch.testing.assert_close(model.router.qb_beta, torch.tensor([2.0, -1.0, -1.0]))

    def test_histogram_update_reduces_once_decodes_centers_and_resets(self, monkeypatch):
        config = _router_qb_config(ema=0.25, method="histogram", num_bins=4)
        histogram = torch.tensor(
            [
                [1, 3, 0, 0],
                [0, 2, 2, 0],
                [0, 0, 4, 0],
            ],
            dtype=torch.int64,
        )
        model = _router_qb_model(
            config,
            qb_beta=torch.tensor([0.2, 0.0, -0.2]),
            qb_histogram=histogram,
        )
        tp_dp_cp_group = object()
        all_reduce_calls = []

        def fake_all_reduce(tensor, op=None, group=None, async_op=False):
            all_reduce_calls.append(
                {"value": tensor.clone(), "op": op, "group": group, "async_op": async_op}
            )

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        _update_router_qb_beta(
            [model], config, dp_cp_group=object(), tp_dp_cp_group=tp_dp_cp_group
        )

        expected = torch.tensor([0.3375, -0.0875, -0.25])
        assert len(all_reduce_calls) == 1
        assert torch.equal(all_reduce_calls[0]["value"], histogram.unsqueeze(0))
        assert all_reduce_calls[0]["op"] == torch.distributed.ReduceOp.SUM
        assert all_reduce_calls[0]["group"] is tp_dp_cp_group
        assert all_reduce_calls[0]["async_op"] is False
        torch.testing.assert_close(model.router.qb_beta, expected)

        reset_model_temporary_tensors(config, [model])
        assert torch.equal(model.router.qb_histogram, torch.zeros_like(histogram))

    def test_histogram_update_preserves_beta_without_observations(self, monkeypatch):
        config = _router_qb_config(ema=0.0, method="histogram", num_bins=4)
        model = _router_qb_model(
            config,
            qb_beta=torch.tensor([2.0, -1.0, -1.0]),
            qb_histogram=torch.zeros((3, 4), dtype=torch.int64),
        )

        monkeypatch.setattr(
            torch.distributed,
            "all_reduce",
            lambda *args, **kwargs: None,
        )

        _update_router_qb_beta(
            [model], config, dp_cp_group=object(), tp_dp_cp_group=object()
        )

        torch.testing.assert_close(model.router.qb_beta, torch.tensor([2.0, -1.0, -1.0]))


class TestAllReduceLNGrads:

    def init_model(self, share_embeddings_and_output_weights: bool = False):
        self.transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            tensor_model_parallel_size=self.tp_size,
            pipeline_model_parallel_size=self.pp_size,
            qk_layernorm=True,
            pipeline_dtype=torch.float32,
        )

        self.model = GPTModel(
            config=self.transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(qk_layernorm=True),
            vocab_size=100,
            max_sequence_length=4,
            share_embeddings_and_output_weights=share_embeddings_and_output_weights,
        )

    def setup_method(self, method):
        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("freeze_model,tp_size", [(True, 2), (False, 2)])
    def test_allreduce_layernorm_grads(self, freeze_model, tp_size):
        self.tp_size = tp_size
        self.pp_size = 1
        Utils.initialize_model_parallel(tensor_model_parallel_size=self.tp_size)
        model_parallel_cuda_manual_seed(123)

        self.init_model()
        self.model.cuda()
        self.model.ddp_config = DistributedDataParallelConfig()

        for param in self.model.parameters():
            if freeze_model:
                param.requires_grad = False
            else:
                param.grad = torch.ones_like(param)

        _allreduce_non_tensor_model_parallel_grads(
            [self.model], self.transformer_config, parallel_state.get_tensor_model_parallel_group()
        )

    @pytest.mark.parametrize(
        ("freeze_model", "pp_size", "share_embeddings"),
        [(True, 2, True), (False, 2, True), (True, 2, False), (False, 2, False)],
    )
    def test_allreduce_word_embedding_grads(self, freeze_model, pp_size, share_embeddings):
        self.tp_size = 1
        self.pp_size = pp_size
        Utils.initialize_model_parallel(pipeline_model_parallel_size=self.pp_size)
        model_parallel_cuda_manual_seed(123)

        self.init_model(share_embeddings)
        self.model.cuda()
        self.model.ddp_config = DistributedDataParallelConfig()

        for param in self.model.parameters():
            if freeze_model:
                param.requires_grad = False
            else:
                param.grad = torch.ones_like(param)
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        embd_group = parallel_state.get_embedding_group()

        _allreduce_word_embedding_grads([self.model], self.transformer_config, embd_group, pp_group)


def test_nearly_full_gpu_reports_its_memory_in_the_first_two_steps(monkeypatch, capsys):
    """A GPU with little free memory at the end of the first backward pass prints its memory then and
    at the end of the second one; later calls and GPUs with enough free memory stay silent."""
    import importlib

    fmg = importlib.import_module("megatron.core.distributed.finalize_model_grads")

    free = {"gib": 1}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free["gib"] * 2**30, 95 * 2**30))
    for name in ("memory_allocated", "max_memory_allocated", "memory_reserved", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda: 70 * 2**30)
    monkeypatch.setattr(fmg, "_FIRST_STEPS_MEMORY", {"calls": 0, "tight": False})
    for _ in range(4):
        fmg._report_first_steps_memory()
    out = capsys.readouterr().out
    assert out.count("end of the first backward pass (GiB): free 1.00 of 95.00") == 1
    assert out.count("end of the second backward pass") == 1 and out.count("outside PyTorch 24.00") == 2
    free["gib"] = 30
    monkeypatch.setattr(fmg, "_FIRST_STEPS_MEMORY", {"calls": 0, "tight": False})
    for _ in range(3):
        fmg._report_first_steps_memory()
    assert capsys.readouterr().out == ""


def test_late_process_groups_are_warmed_up_once_each(monkeypatch):
    """warm_up_late_process_groups runs one small all-reduce on each distinct group that is built
    (a larger one would make NCCL keep memory that training may never need), skips the groups that
    are not built, and does nothing without CUDA."""
    calls = []
    built = {"dp_cp": object(), "tp_dp_cp": object(), "pp": object()}
    not_built = AssertionError("not initialized")

    def group(name):
        def getter(*args, **kwargs):
            if name not in built:
                raise not_built
            return built[name]
        return getter

    monkeypatch.setattr(parallel_state, "get_data_parallel_group", lambda with_context_parallel=False: built["dp_cp"])
    monkeypatch.setattr(parallel_state, "get_expert_data_parallel_group", group("expt_dp"))
    monkeypatch.setattr(parallel_state, "get_tensor_and_context_parallel_group", group("tp_cp"))
    monkeypatch.setattr(parallel_state, "get_expert_model_parallel_group", group("ep"))
    monkeypatch.setattr(parallel_state, "get_tensor_and_data_parallel_group", lambda with_context_parallel=False: built["tp_dp_cp"])
    monkeypatch.setattr(parallel_state, "get_model_parallel_group", group("mp"))
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_group", group("pp"))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group=None: calls.append((group, tensor.numel())))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch, "zeros", lambda n, device=None: torch.empty(n))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert parallel_state.warm_up_late_process_groups() == 0 and calls == []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert parallel_state.warm_up_late_process_groups() == 3          # dp_cp (twice in the list), tp_dp_cp, pp
    assert calls == [(built["dp_cp"], 8), (built["tp_dp_cp"], 8), (built["pp"], 8)]
