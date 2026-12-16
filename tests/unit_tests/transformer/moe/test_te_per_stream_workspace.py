# Copyright (c) 2026, Swiss AI Initiative.

import pytest
import torch

from megatron.core.extensions import transformer_engine as mcore_te
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

try:
    from transformer_engine.pytorch.cpp_extensions import gemm as te_gemm

    HAVE_TE_GEMM = hasattr(te_gemm, "get_cublas_workspace") and hasattr(
        te_gemm, "get_cublas_workspace_size_bytes"
    )
except ImportError:
    te_gemm = None
    HAVE_TE_GEMM = False


@pytest.fixture
def clean_te_workspace_patch():
    """Reset the TE per-stream workspace hook before and after each test."""
    saved_func = te_gemm.get_cublas_workspace if HAVE_TE_GEMM else None
    saved_orig = mcore_te._TE_PER_STREAM_WORKSPACES_ORIGINAL
    saved_cache = dict(mcore_te._TE_PER_STREAM_WORKSPACES_CACHE)

    if HAVE_TE_GEMM and saved_orig is not None:
        te_gemm.get_cublas_workspace = saved_orig
    mcore_te._TE_PER_STREAM_WORKSPACES_ORIGINAL = None
    mcore_te._TE_PER_STREAM_WORKSPACES_CACHE.clear()

    try:
        yield
    finally:
        if HAVE_TE_GEMM and saved_func is not None:
            te_gemm.get_cublas_workspace = saved_func
        mcore_te._TE_PER_STREAM_WORKSPACES_ORIGINAL = saved_orig
        mcore_te._TE_PER_STREAM_WORKSPACES_CACHE.clear()
        mcore_te._TE_PER_STREAM_WORKSPACES_CACHE.update(saved_cache)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TE_GEMM),
    reason="Requires CUDA and TransformerEngine get_cublas_workspace.",
)
class TestTEPerStreamWorkspaces:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_side_streams_get_isolated_workspaces(self, clean_te_workspace_patch):
        device = torch.cuda.current_device()
        orig_fn = te_gemm.get_cublas_workspace
        orig_default_ws = orig_fn(device, False, False)
        orig_grouped_ws = orig_fn(device, False, True)
        orig_ub_ws = orig_fn(device, True, False)

        s1 = torch.cuda.Stream(device=device)
        s2 = torch.cuda.Stream(device=device)

        # Unpatched TE shares the same buffer across streams.
        with torch.cuda.stream(s1):
            assert orig_fn(device, False, False) is orig_default_ws

        assert mcore_te.enable_te_per_stream_workspaces() is True
        patched_fn = te_gemm.get_cublas_workspace
        assert patched_fn is not orig_fn

        # Calling again is idempotent and does not double-wrap.
        assert mcore_te.enable_te_per_stream_workspaces() is True
        assert te_gemm.get_cublas_workspace is patched_fn

        # Default stream delegates to TE's original cached workspace (no extra allocation).
        assert te_gemm.get_cublas_workspace(device, False, False) is orig_default_ws

        with torch.cuda.stream(s1):
            ws_s1 = te_gemm.get_cublas_workspace(device, False, False)
            ws_s1_repeat = te_gemm.get_cublas_workspace(device, False, False)
            ws_s1_dev_obj = te_gemm.get_cublas_workspace(torch.device("cuda", device), False, False)
            grouped_s1 = te_gemm.get_cublas_workspace(device, False, True)
            ub_s1 = te_gemm.get_cublas_workspace(device, True, False)

        with torch.cuda.stream(s2):
            ws_s2 = te_gemm.get_cublas_workspace(device, False, False)

        assert ws_s1 is ws_s1_repeat
        assert ws_s1 is ws_s1_dev_obj
        assert ws_s1.dtype == torch.uint8
        assert ws_s1.numel() == te_gemm.get_cublas_workspace_size_bytes()
        assert ws_s1.data_ptr() != orig_default_ws.data_ptr()
        assert ws_s2.data_ptr() != orig_default_ws.data_ptr()
        assert ws_s2.data_ptr() != ws_s1.data_ptr()

        # Grouped GEMM and UB workspaces remain on TE's original implementation.
        assert grouped_s1 is orig_grouped_ws
        assert ub_s1 is orig_ub_ws

    def test_cuda_graph_capture_does_not_cache_capture_stream(self, clean_te_workspace_patch):
        device = torch.cuda.current_device()
        assert mcore_te.enable_te_per_stream_workspaces() is True

        comm_stream = torch.cuda.Stream(device=device)
        capture_stream = torch.cuda.Stream(device=device)

        torch.manual_seed(0)
        a_comp = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
        b_comp = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
        a_comm = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
        b_comm = torch.randn(64, 128, dtype=torch.bfloat16, device=device)

        # Warm up both default/comp and comm streams before capture (matches training).
        comm_stream.wait_stream(torch.cuda.current_stream())
        te_gemm.general_gemm(a_comp, b_comp, out_dtype=torch.bfloat16)
        with torch.cuda.stream(comm_stream):
            te_gemm.general_gemm(a_comm, b_comm, out_dtype=torch.bfloat16)
        torch.cuda.synchronize(device)

        comm_key = (device, comm_stream.cuda_stream)
        capture_key = (device, capture_stream.cuda_stream)
        assert comm_key in mcore_te._TE_PER_STREAM_WORKSPACES_CACHE
        assert capture_key not in mcore_te._TE_PER_STREAM_WORKSPACES_CACHE

        graph = torch.cuda.CUDAGraph()
        out_comp = None
        out_comm = None
        with torch.cuda.graph(graph, stream=capture_stream):
            fork_event = torch.cuda.Event()
            fork_event.record(capture_stream)
            out_comp = te_gemm.general_gemm(a_comp, b_comp, out_dtype=torch.bfloat16)[0]
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(fork_event)
                out_comm = te_gemm.general_gemm(a_comm, b_comm, out_dtype=torch.bfloat16)[0]
                join_event = torch.cuda.Event()
                join_event.record(comm_stream)
            capture_stream.wait_event(join_event)

        # Capture-stream allocation must not be pinned in the process-global cache.
        assert capture_key not in mcore_te._TE_PER_STREAM_WORKSPACES_CACHE
        assert comm_key in mcore_te._TE_PER_STREAM_WORKSPACES_CACHE

        graph.replay()
        torch.cuda.synchronize(device)

        ref_comp = torch.matmul(b_comp, a_comp.t())
        ref_comm = torch.matmul(b_comm, a_comm.t())
        torch.testing.assert_close(out_comp, ref_comp, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(out_comm, ref_comm, rtol=1e-2, atol=1e-2)

    def test_moe_layer_auto_enables_only_when_overlap_active(self, clean_te_workspace_patch):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        orig_fn = te_gemm.get_cublas_workspace

        base_config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_moe_experts=4,
            use_cpu_initialization=True,
            moe_token_dispatcher_type="alltoall",
            moe_router_topk=2,
            moe_router_violation_metrics=[],
            moe_ffn_hidden_size=64,
            moe_shared_expert_intermediate_size=64,
            activation_func=torch.nn.functional.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            moe_shared_expert_overlap=False,
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=4, moe_grouped_gemm=False)
        MoELayer(base_config, spec.submodules.mlp.submodules)
        assert te_gemm.get_cublas_workspace is orig_fn

        shared_overlap_config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_moe_experts=4,
            use_cpu_initialization=True,
            moe_token_dispatcher_type="alltoall",
            moe_router_topk=2,
            moe_router_violation_metrics=[],
            moe_ffn_hidden_size=64,
            moe_shared_expert_intermediate_size=64,
            activation_func=torch.nn.functional.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            moe_shared_expert_overlap=True,
        )
        MoELayer(shared_overlap_config, spec.submodules.mlp.submodules)
        assert te_gemm.get_cublas_workspace is not orig_fn
        assert mcore_te._TE_PER_STREAM_WORKSPACES_ORIGINAL is orig_fn

    def test_ep_overlap_moe_layer_enables_per_stream_workspaces(self, clean_te_workspace_patch):
        if Utils.world_size < 2:
            pytest.skip("overlap_moe_expert_parallel_comm requires expert_model_parallel_size > 1")

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=2,
        )
        model_parallel_cuda_manual_seed(123)
        orig_fn = te_gemm.get_cublas_workspace

        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_moe_experts=4,
            expert_model_parallel_size=2,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_token_dispatcher_type="alltoall",
            moe_router_topk=2,
            moe_router_violation_metrics=[],
            moe_ffn_hidden_size=64,
            moe_latent_size=16,
            activation_func=torch.nn.functional.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            overlap_moe_expert_parallel_comm=True,
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=4, moe_grouped_gemm=False)
        MoELayer(config, spec.submodules.mlp.submodules)
        assert te_gemm.get_cublas_workspace is not orig_fn
        assert mcore_te._TE_PER_STREAM_WORKSPACES_ORIGINAL is orig_fn

    def test_multi_layer_shared_expert_overlap_reuses_single_workspace(
        self, clean_te_workspace_patch
    ):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

        num_layers = 8
        config = TransformerConfig(
            num_layers=num_layers,
            hidden_size=32,
            num_attention_heads=4,
            num_moe_experts=4,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            moe_token_dispatcher_type="alltoall",
            moe_router_topk=2,
            moe_router_violation_metrics=[],
            moe_ffn_hidden_size=64,
            moe_shared_expert_intermediate_size=64,
            activation_func=torch.nn.functional.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            moe_shared_expert_overlap=True,
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=4, moe_grouped_gemm=False)
        layers = [
            MoELayer(config, spec.submodules.mlp.submodules, layer_number=i + 1).cuda()
            for i in range(num_layers)
        ]

        # All local SharedExpertMLP layers share one overlap stream on this device.
        streams = [layer.shared_experts.stream for layer in layers]
        assert all(stream is streams[0] for stream in streams)

        hidden_states = torch.randn(
            16, 2, config.hidden_size, dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        out = hidden_states
        for layer in layers:
            out, _ = layer(out)
        out.sum().backward()
        torch.cuda.synchronize()

        device = torch.cuda.current_device()
        expected_key = (device, streams[0].cuda_stream)
        assert list(mcore_te._TE_PER_STREAM_WORKSPACES_CACHE.keys()) == [expected_key]
        cached_bytes = sum(
            ws.numel() * ws.element_size()
            for ws in mcore_te._TE_PER_STREAM_WORKSPACES_CACHE.values()
        )
        assert cached_bytes == te_gemm.get_cublas_workspace_size_bytes()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and mcore_te.HAVE_TE),
    reason="Requires CUDA and TransformerEngine.",
)
class TestTEPerStreamWorkspacesMissingHelper:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_shared_expert_overlap_raises_when_helper_missing(
        self, clean_te_workspace_patch, monkeypatch
    ):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

        with monkeypatch.context() as mp:
            if te_gemm is not None:
                mp.delattr(te_gemm, "get_cublas_workspace", raising=False)

            assert mcore_te.enable_te_per_stream_workspaces() is False

            common_kwargs = dict(
                num_layers=1,
                hidden_size=32,
                num_attention_heads=4,
                num_moe_experts=4,
                use_cpu_initialization=True,
                moe_token_dispatcher_type="alltoall",
                moe_router_topk=2,
                moe_router_violation_metrics=[],
                moe_ffn_hidden_size=64,
                moe_shared_expert_intermediate_size=64,
                activation_func=torch.nn.functional.silu,
                gated_linear_unit=True,
                add_bias_linear=False,
            )

            te_spec = get_gpt_layer_with_transformer_engine_spec(
                num_experts=4, moe_grouped_gemm=False
            )
            local_spec = get_gpt_layer_local_spec(num_experts=4, moe_grouped_gemm=False)

            # Unaffected configs still succeed when the TE helper is missing.
            MoELayer(
                TransformerConfig(**common_kwargs, moe_shared_expert_overlap=False),
                te_spec.submodules.mlp.submodules,
            )
            MoELayer(
                TransformerConfig(**common_kwargs, moe_shared_expert_overlap=True),
                local_spec.submodules.mlp.submodules,
            )

            # Affected TE-backed shared-expert overlap fails fast with an upgrade message.
            with pytest.raises(RuntimeError, match="get_cublas_workspace.*Upgrade TransformerEngine"):
                MoELayer(
                    TransformerConfig(**common_kwargs, moe_shared_expert_overlap=True),
                    te_spec.submodules.mlp.submodules,
                )

    def test_ep_overlap_latent_raises_when_helper_missing(
        self, clean_te_workspace_patch, monkeypatch
    ):
        if Utils.world_size < 2:
            pytest.skip("overlap_moe_expert_parallel_comm requires expert_model_parallel_size > 1")

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=2,
        )
        model_parallel_cuda_manual_seed(123)

        with monkeypatch.context() as mp:
            if te_gemm is not None:
                mp.delattr(te_gemm, "get_cublas_workspace", raising=False)

            assert mcore_te.enable_te_per_stream_workspaces() is False

            common_kwargs = dict(
                num_layers=1,
                hidden_size=32,
                num_attention_heads=4,
                num_moe_experts=4,
                expert_model_parallel_size=2,
                use_cpu_initialization=True,
                bf16=True,
                params_dtype=torch.bfloat16,
                moe_token_dispatcher_type="alltoall",
                moe_router_topk=2,
                moe_router_violation_metrics=[],
                moe_ffn_hidden_size=64,
                activation_func=torch.nn.functional.silu,
                gated_linear_unit=True,
                add_bias_linear=False,
                overlap_moe_expert_parallel_comm=True,
            )
            te_spec = get_gpt_layer_with_transformer_engine_spec(
                num_experts=4, moe_grouped_gemm=False
            )

            # EP overlap without latent projection does not run TE fc2_latent_proj on comm_stream.
            MoELayer(
                TransformerConfig(**common_kwargs, moe_latent_size=None),
                te_spec.submodules.mlp.submodules,
            )

            # EP overlap with TE fc2_latent_proj fails fast when the TE helper is missing.
            with pytest.raises(RuntimeError, match="get_cublas_workspace.*Upgrade TransformerEngine"):
                MoELayer(
                    TransformerConfig(**common_kwargs, moe_latent_size=16),
                    te_spec.submodules.mlp.submodules,
                )
