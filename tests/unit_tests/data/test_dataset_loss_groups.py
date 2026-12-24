# Copyright (c) 2026, ETH Zurich / Swiss AI Initiative.

"""Unit tests for custom dataset-group training loss logging."""

import argparse
import ast
import importlib.util
import json
import math
from collections import deque
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

from megatron.core import utils as core_utils
from megatron.core.datasets.data_schedule import HybridCPDataLoaderWrapper
from megatron.core.datasets.dataset_loss_groups import (
    DATASET_LOSS_GROUPS_REPORT_KEY,
    _compress_id_ranges,
    format_dataset_loss_interval_shares,
    get_parsed_dataset_loss_groups,
    pack_dataset_group_losses,
    parse_dataset_loss_groups,
    reduce_dataset_group_losses,
)
from megatron.core.doc_aware_cp import get_doc_aware_batch_on_this_cp_rank
from megatron.core.packed_seq_params import PackedSeqParams

ROOT = Path(__file__).resolve().parents[3]


def _load_module_direct(rel_path, mod_name, monkeypatch=None):
    import sys

    spec = importlib.util.spec_from_file_location(mod_name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    if monkeypatch is not None:
        monkeypatch.setitem(sys.modules, mod_name, module)
    spec.loader.exec_module(module)
    return module


def load_function(path, name, namespace):
    namespace.setdefault("Optional", Optional)
    tree = ast.parse((ROOT / path).read_text())
    node = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / path), "exec"), namespace)
    return namespace[name]


def _make_loss_func(args, cp_all_reduce=None):
    parallel_state = SimpleNamespace(get_context_parallel_group=lambda: "cp_group")
    distributed = SimpleNamespace(
        all_reduce=cp_all_reduce if cp_all_reduce is not None else (lambda t, group=None: None)
    )
    torch_proxy = SimpleNamespace(
        **{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")}
    )
    torch_proxy.distributed = distributed
    return load_function(
        "pretrain_gpt.py",
        "loss_func",
        {
            "torch": torch_proxy,
            "GPTModel": object,
            "get_args": lambda: args,
            "has_nvidia_modelopt": False,
            "get_rerun_state_machine": lambda: None,
            "parallel_state": parallel_state,
            "DATASET_LOSS_GROUPS_REPORT_KEY": DATASET_LOSS_GROUPS_REPORT_KEY,
            "get_parsed_dataset_loss_groups": get_parsed_dataset_loss_groups,
            "pack_dataset_group_losses": pack_dataset_group_losses,
        },
    )


def test_parse_dataset_loss_groups_valid_specs_and_range_compression():
    groups = parse_dataset_loss_groups(
        ["pretrain=0,1", "sft=2-4", "overlap=1,3-4,1,7"], num_datasets=8
    )
    assert groups == [("pretrain", (0, 1)), ("sft", (2, 3, 4)), ("overlap", (1, 3, 4, 7))]
    assert _compress_id_ranges((0, 1)) == [(0, 1)]
    assert _compress_id_ranges((1, 3, 4, 7)) == [(1, 1), (3, 4), (7, 7)]
    assert _compress_id_ranges((5, 2, 3, 4, 0)) == [(0, 0), (2, 5)]


@pytest.mark.parametrize(
    "specs,num_datasets,match",
    [
        ("pretrain=0,1", 3, "bare string"),
        ([], 3, "at least one"),
        (["pretrain"], 3, "expected 'name=id1,id2"),
        (["=0,1"], 3, "invalid dataset loss group name"),
        (["bad name=0"], 3, "invalid dataset loss group name"),
        (["bad/name=0"], 3, "invalid dataset loss group name"),
        (["full=0"], 3, "reserved"),
        (["a=0", "a=1"], 3, "duplicate"),
        (["a="], 3, "cannot be empty"),
        (["a=0,,1"], 3, "empty dataset index"),
        (["a=foo"], 3, "invalid dataset index"),
        (["a=3-1"], 3, "start > end"),
        (["a=1-x"], 3, "invalid dataset index range"),
        (["a=3"], 3, "out of range"),
    ],
)
def test_parse_dataset_loss_groups_rejects_invalid_specs(specs, num_datasets, match):
    with pytest.raises(ValueError, match=match):
        parse_dataset_loss_groups(specs, num_datasets=num_datasets)


def test_logger_config_cli_flag_roundtrip(monkeypatch):
    import sys
    import types

    arg_utils = _load_module_direct(
        "megatron/training/argument_utils.py", "_test_argument_utils", monkeypatch
    )
    training_cfg = _load_module_direct(
        "megatron/training/config/training_config.py", "_test_training_config", monkeypatch
    )
    fake_training = types.ModuleType("megatron.training")
    fake_cfg_pkg = types.ModuleType("megatron.training.config")
    fake_cfg_pkg.LoggerConfig = training_cfg.LoggerConfig
    monkeypatch.setitem(sys.modules, "megatron.training", fake_training)
    monkeypatch.setitem(sys.modules, "megatron.training.config", fake_cfg_pkg)

    add_logging_args = load_function(
        "megatron/training/arguments.py",
        "_add_logging_args",
        {"ArgumentGroupFactory": arg_utils.ArgumentGroupFactory},
    )
    parser = add_logging_args(argparse.ArgumentParser())
    parsed = parser.parse_args(["--log-dataset-loss-groups", "pretrain=0,1", "sft=2-3"])
    assert parsed.log_dataset_loss_groups == ["pretrain=0,1", "sft=2-3"]


def _base_validate_args(**overrides):
    defaults = dict(
        log_dataset_loss_groups=["pretrain=0,1", "sft=2"],
        data_path=None,
        data_args_path=None,
        train_data_path=None,
        valid_data_path=None,
        test_data_path=None,
        per_split_data_args_path=None,
        mock_data=False,
        modelopt_enabled=False,
        perform_rl_step=False,
        dataloader_type="single",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_validate_dataset_loss_groups_flag_matrix(monkeypatch, tmp_path):
    import sys
    import types
    from megatron.core.datasets.utils import get_blend_from_list

    fake_training = types.ModuleType("megatron.training")
    fake_utils = types.ModuleType("megatron.training.utils")
    fake_utils.get_blend_and_blend_per_split = load_function(
        "megatron/training/utils.py",
        "get_blend_and_blend_per_split",
        {"get_blend_from_list": get_blend_from_list, "open_file": open, "json": json},
    )
    monkeypatch.setitem(sys.modules, "megatron.training", fake_training)
    monkeypatch.setitem(sys.modules, "megatron.training.utils", fake_utils)

    validate = load_function("megatron/training/arguments.py", "_validate_dataset_loss_groups", {})

    # 1. --data-path
    args = _base_validate_args(data_path=["1.0", "d0", "1.0", "d1", "1.0", "d2"])
    validate(args)
    assert args.parsed_dataset_loss_groups == [("pretrain", (0, 1)), ("sft", (2,))]
    with pytest.raises(ValueError, match="out of range"):
        validate(
            _base_validate_args(
                data_path=["1.0", "d0", "1.0", "d1"], log_dataset_loss_groups=["oob=2"]
            )
        )

    # 2. --train-data-path
    args = _base_validate_args(train_data_path=["1.0", "d0", "2.0", "d1", "3.0", "d2"])
    validate(args)
    assert args.parsed_dataset_loss_groups == [("pretrain", (0, 1)), ("sft", (2,))]

    # 3. --data-args-path
    data_args_file = tmp_path / "data_args.txt"
    data_args_file.write_text("1.0 d0 1.0 d1 1.0 d2\n")
    args = _base_validate_args(data_args_path=str(data_args_file))
    validate(args)
    assert args.parsed_dataset_loss_groups == [("pretrain", (0, 1)), ("sft", (2,))]

    # 4. --per-split-data-args-path
    per_split_file = tmp_path / "per_split.json"
    per_split_file.write_text(
        json.dumps({"train": "1.0 d0 1.0 d1 1.0 d2", "valid": "d0", "test": "d0"})
    )
    args = _base_validate_args(per_split_data_args_path=str(per_split_file))
    validate(args)
    assert args.parsed_dataset_loss_groups == [("pretrain", (0, 1)), ("sft", (2,))]

    # 5. --mock-data (single dataset: 0 valid, 1 out of range)
    args = _base_validate_args(mock_data=True, log_dataset_loss_groups=["mock=0"])
    validate(args)
    assert args.parsed_dataset_loss_groups == [("mock", (0,))]
    with pytest.raises(ValueError, match="out of range"):
        validate(_base_validate_args(mock_data=True, log_dataset_loss_groups=["oob=1"]))

    # 6. --dataloader-type external skips blend upper-bound check
    args = _base_validate_args(
        dataloader_type="external", data_path=["manifest_dir"], log_dataset_loss_groups=["ext=0,5"]
    )
    validate(args)
    assert args.parsed_dataset_loss_groups == [("ext", (0, 5))]

    # 7. --valid-data-path only (no train blend) skips upper-bound check
    args = _base_validate_args(valid_data_path=["v0"], log_dataset_loss_groups=["g=0,2"])
    validate(args)
    assert args.parsed_dataset_loss_groups == [("g", (0, 2))]

    # 8. Rejects --modelopt-enabled and --perform-rl-step
    with pytest.raises(AssertionError, match="modelopt"):
        validate(_base_validate_args(modelopt_enabled=True, log_dataset_loss_groups=["g=0"]))
    with pytest.raises(AssertionError, match="perform-rl-step"):
        validate(_base_validate_args(perform_rl_step=True, log_dataset_loss_groups=["g=0"]))


def test_validate_yaml_invokes_dataset_loss_groups_validation():
    src = (ROOT / "megatron/training/yaml_arguments.py").read_text()
    tree = ast.parse(src)
    validate_yaml = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "validate_yaml"
    )
    called = [
        ast.unparse(node.func) for node in ast.walk(validate_yaml) if isinstance(node, ast.Call)
    ]
    assert "_validate_dataset_loss_groups" in called


@pytest.mark.parametrize("pp,stage", [(1, 0), (3, 0), (3, 1), (3, 2)])
@pytest.mark.parametrize("mbs", [1, 2])
@pytest.mark.parametrize("has_dataset_id", [True, False])
@pytest.mark.parametrize("hybrid_cp", [False, True])
@pytest.mark.parametrize("track_dataset_id", [False, True])
def test_tp_broadcast_dataset_id_opt_in_contract(
    monkeypatch, pp, stage, mbs, has_dataset_id, hybrid_cp, track_dataset_id
):
    if hybrid_cp and (pp > 1 or mbs > 1):
        pytest.skip("hybrid CP uses flat 1-D microbatches on PP=1")
    args = SimpleNamespace(
        sft=False,
        ap_sft=False,
        dataloader_inter_document_masking=False,
        ap_sft_report_assistant_loss=False,
        hybrid_context_parallel=hybrid_cp,
        pipeline_model_parallel_size=pp,
        micro_batch_size=mbs,
        seq_length=8,
        create_attention_mask_in_dataloader=False,
        log_dataset_loss_groups=["g0=0"],
    )
    state = {"tp": 0}
    mpu = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: state["tp"],
        get_tensor_model_parallel_world_size=lambda: 2,
        get_tensor_model_parallel_src_rank=lambda: 0,
        get_tensor_model_parallel_group=lambda: None,
        is_pipeline_first_stage=lambda: stage == 0,
        is_pipeline_last_stage=lambda: stage == pp - 1,
    )
    messages = deque()

    def broadcast(tensor, *a, **kw):
        if state["tp"] == 0:
            messages.append(tensor.clone())
        else:
            src = messages.popleft()
            assert src.shape == tensor.shape
            assert src.dtype == tensor.dtype
            tensor.copy_(src)

    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor, **_: tensor)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    get_tp_batch = load_function(
        "megatron/training/utils.py",
        "get_batch_on_this_tp_rank",
        {"torch": torch, "mpu": mpu, "get_args": lambda: args},
    )

    if hybrid_cp:
        raw = {
            "tokens": torch.arange(8),
            "labels": torch.arange(8),
            "loss_mask": torch.ones(8),
            "position_ids": torch.arange(8),
            "local_cp_size": torch.tensor(1, dtype=torch.int32),
        }
        if has_dataset_id:
            raw["dataset_id"] = torch.tensor([0, 0, 0, 0, 2, 2, 2, 2], dtype=torch.int32)
    else:
        raw = {
            "tokens": torch.arange(mbs * 8).reshape(mbs, 8),
            "labels": torch.arange(mbs * 8).reshape(mbs, 8),
            "loss_mask": torch.ones(mbs, 8),
            "position_ids": torch.arange(8).repeat(mbs, 1),
        }
        if has_dataset_id:
            raw["dataset_id"] = torch.arange(1, mbs + 1, dtype=torch.int16)

    sent = get_tp_batch(iter([raw]), track_dataset_id=track_dataset_id)
    state["tp"] = 1
    received = get_tp_batch(None, track_dataset_id=track_dataset_id)
    assert not messages, "TP receiver did not consume all broadcasts"

    if track_dataset_id:
        assert "dataset_id" in sent and "dataset_id" in received
        assert torch.equal(sent["dataset_id"], received["dataset_id"])
        if has_dataset_id:
            assert torch.equal(received["dataset_id"], raw["dataset_id"].to(torch.int32))
        else:
            expected_shape = (8,) if hybrid_cp else (mbs,)
            assert torch.equal(
                received["dataset_id"], torch.zeros(expected_shape, dtype=torch.int32)
            )
    else:
        assert "dataset_id" not in sent and "dataset_id" not in received


def test_dummy_train_step_cp_gt_1_does_not_crash_with_dataset_loss_groups(monkeypatch):
    """Regression: dummy_train_step calls get_batch_on_this_tp_rank -> get_batch_on_this_cp_rank."""
    args = SimpleNamespace(
        sft=False,
        ap_sft=False,
        dataloader_inter_document_masking=False,
        ap_sft_report_assistant_loss=False,
        hybrid_context_parallel=False,
        pipeline_model_parallel_size=1,
        micro_batch_size=2,
        seq_length=8,
        create_attention_mask_in_dataloader=False,
        log_dataset_loss_groups=["g0=0"],
    )
    mpu = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_src_rank=lambda: 0,
        get_tensor_model_parallel_group=lambda: None,
        is_pipeline_first_stage=lambda: True,
        is_pipeline_last_stage=lambda: True,
    )
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor, **_: tensor)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *a, **kw: None)
    get_tp_batch = load_function(
        "megatron/training/utils.py",
        "get_batch_on_this_tp_rank",
        {"torch": torch, "mpu": mpu, "get_args": lambda: args},
    )
    raw = {
        "tokens": torch.arange(16).reshape(2, 8),
        "labels": torch.arange(16).reshape(2, 8),
        "loss_mask": torch.ones(2, 8),
        "position_ids": torch.arange(8).repeat(2, 1),
        "dataset_id": torch.tensor([0, 1], dtype=torch.int16),
    }
    batch = get_tp_batch(iter([raw]))  # default track_dataset_id=False (as in dummy_train_step)
    assert "dataset_id" not in batch
    monkeypatch.setattr(core_utils.parallel_state, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(core_utils.parallel_state, "get_context_parallel_rank", lambda: 0)
    sliced = core_utils.get_batch_on_this_cp_rank(batch)
    assert sliced["tokens"].shape == (2, 4)


@pytest.mark.parametrize("vp_stage,is_last_vp", [(0, False), (1, True)])
@pytest.mark.parametrize("grad_enabled", [True, False])
def test_pretrain_gpt_get_batch_vpp_and_eval_gating_and_cp_slicing(
    monkeypatch, vp_stage, is_last_vp, grad_enabled
):
    args = SimpleNamespace(
        sft=False,
        ap_sft=False,
        dataloader_inter_document_masking=False,
        cp_doc_aware=False,
        pretraining_packing_strategy="greedy",
        pipeline_model_parallel_size=2,
        log_dataset_loss_groups=["g0=0", "g1=1"],
    )
    seen_track_flag = []

    def fake_get_tp_batch(data_iterator, mtp_on_this_rank=False, track_dataset_id=False):
        seen_track_flag.append(track_dataset_id)
        batch = {
            "tokens": torch.arange(16).reshape(2, 8),
            "labels": torch.arange(16).reshape(2, 8),
            "loss_mask": torch.ones(2, 8),
            "attention_mask": None,
            "position_ids": torch.arange(8).repeat(2, 1),
            "cu_seqlens": None,
            "max_seqlen": None,
            "local_cp_size": None,
        }
        if track_dataset_id:
            batch["dataset_id"] = torch.tensor([0, 1], dtype=torch.int32)
        return batch

    monkeypatch.setattr(core_utils.parallel_state, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(core_utils.parallel_state, "get_context_parallel_rank", lambda: 1)

    namespace = {
        "torch": torch,
        "get_args": lambda: args,
        "core_transformer_config_from_args": lambda _: None,
        "mtp_on_this_rank": lambda *a, **kw: False,
        "is_first_or_last_pipeline_stage": lambda vps: True,
        "parallel_state": SimpleNamespace(
            is_pipeline_last_stage=lambda ignore_virtual=False, vp_stage=None: is_last_vp,
            get_context_parallel_world_size=lambda: 2,
            get_context_parallel_rank=lambda: 1,
        ),
        "get_batch_on_this_tp_rank": fake_get_tp_batch,
        "flatten_batch_for_packed_sequences": core_utils.flatten_batch_for_packed_sequences,
        "get_batch_on_this_cp_rank": core_utils.get_batch_on_this_cp_rank,
        "PackedSeqParams": PackedSeqParams,
    }
    load_function("pretrain_gpt.py", "_batch_outputs", namespace)
    get_batch = load_function("pretrain_gpt.py", "get_batch", namespace)

    ctx = nullcontext() if grad_enabled else torch.no_grad()
    with ctx:
        result = get_batch(None, vp_stage=vp_stage)

    expected_track = grad_enabled and is_last_vp
    assert seen_track_flag == [expected_track]
    if expected_track:
        ds = result[8]
        assert ds.shape == (2, 4)
        assert ds[0].tolist() == [0, 0, 0, 0]
        assert ds[1].tolist() == [1, 1, 1, 1]
    else:
        assert result[8] is None


def test_dataset_id_survives_flatten_pad_and_cp_slicing():
    batch = {
        "tokens": torch.arange(16).reshape(2, 8),
        "labels": torch.arange(16).reshape(2, 8),
        "loss_mask": torch.ones(2, 8),
        "position_ids": torch.arange(8).repeat(2, 1),
        "dataset_id": torch.tensor([0, 2], dtype=torch.int32)
        .unsqueeze(1)
        .expand(2, 8)
        .contiguous(),
        "cu_seqlens": torch.tensor([[0, 5, 8], [0, 8, 8]], dtype=torch.int32),
        "max_seqlen": torch.tensor([5, 8], dtype=torch.int32),
    }
    flat = core_utils.flatten_batch_for_packed_sequences(batch)
    assert flat["dataset_id"].shape == (1, 16)
    assert flat["dataset_id"][0, :8].tolist() == [0] * 8
    assert flat["dataset_id"][0, 8:].tolist() == [2] * 8

    # Inter-document CP padding preserves dataset_id on real tokens and zeroes padding.
    padded, cu_padded, _ = core_utils.pad_thd_batch_for_cp(
        {k: v.clone() for k, v in flat.items() if k != "cu_seqlens"},
        flat["cu_seqlens"][0],
        cp_size=2,
        sp_size=1,
    )
    assert padded["dataset_id"].shape == padded["loss_mask"].shape
    real = ~padded["padding_mask"]
    assert padded["dataset_id"][real].tolist() == [0] * 8 + [2] * 8

    # Doc-aware CP preserves dataset_id on gathered tokens.
    doc_batch, _ = get_doc_aware_batch_on_this_cp_rank(
        {k: v.clone() for k, v in flat.items() if k not in ("cu_seqlens", "max_seqlen")},
        flat["cu_seqlens"][0],
        cp_size=2,
        cp_rank=0,
    )
    assert doc_batch["dataset_id"].shape == doc_batch["loss_mask"].shape


@pytest.mark.parametrize("track_dataset_id", [False, True])
def test_hybrid_cp_unpack_batch_and_slicing_with_dataset_id(monkeypatch, track_dataset_id):
    wrapper = object.__new__(HybridCPDataLoaderWrapper)
    wrapper.track_dataset_id = track_dataset_id

    batch = [
        {
            "tokens": torch.arange(8),
            "labels": torch.arange(8),
            "loss_mask": torch.ones(8),
            "position_ids": torch.arange(8),
            "cu_seqlens": torch.tensor([0, 4, 8], dtype=torch.int32),
            "dataset_id": 3,
        },
        {
            "tokens": torch.arange(4),
            "labels": torch.arange(4),
            "loss_mask": torch.ones(4),
            "position_ids": torch.arange(4),
            # No dataset_id -> should default to 0 when track_dataset_id=True.
        },
    ]
    unpacked = wrapper.unpack_batch(batch)
    assert len(unpacked) == 3
    if track_dataset_id:
        assert unpacked[0]["dataset_id"].tolist() == [3, 3, 3, 3]
        assert unpacked[1]["dataset_id"].tolist() == [3, 3, 3, 3]
        assert unpacked[2]["dataset_id"].tolist() == [0, 0, 0, 0]

        # Verify get_batch_on_this_hybrid_cp_rank stacks and CP-slices dataset_id cleanly.
        cp_group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
        monkeypatch.setattr(core_utils, "get_pg_size", lambda g: g.size())
        monkeypatch.setattr(core_utils, "get_pg_rank", lambda g: g.rank())
        stacked, _ = core_utils.get_batch_on_this_hybrid_cp_rank(
            dict(unpacked[0]), local_cp_size=2, cp_group=cp_group
        )
        assert stacked["dataset_id"].shape == (1, 2)
        assert stacked["dataset_id"].tolist() == [[3, 3]]
    else:
        assert all("dataset_id" not in sample for sample in unpacked)


@pytest.mark.parametrize("ap_sft", [False, True])
def test_dataset_group_losses_per_token_loss_on_matches_gradients(ap_sft):
    args = SimpleNamespace(
        ap_sft=ap_sft,
        context_parallel_size=1,
        calculate_per_token_loss=True,
        check_for_nan_in_loss_and_grad=False,
        check_for_spiky_loss=False,
        log_dataset_loss_groups=["pretrain=0", "sft=1,2", "overlap=0,2"],
    )
    loss_func = _make_loss_func(args)

    # Includes ungrouped dataset 3, float weights (ap_sft), and a dummy all-zero sample.
    microbatches = [
        ([2.0, 4.0, 6.0, 8.0], [1.0, 1.0, 1.0, 1.0], [0, 0, 0, 0]),
        (
            [3.0, 5.0, 7.0, 9.0],
            [0.5 if ap_sft else 1.0, 0.0, 2.0 if ap_sft else 1.0, 0.0],
            [1, 1, 2, 2],
        ),
        ([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 0.0, 0.0], [2, 3, 3, 3]),
        ([10.0, 10.0, 10.0, 10.0], [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
    ]

    packed_reports = []
    lm_reports = []
    all_loss_tensors = []
    all_masks = []
    all_ds_ids = []
    total_tokens = 0

    for losses_vals, mask_vals, ds_vals in microbatches:
        logits_losses = torch.tensor(losses_vals, requires_grad=True)
        mask = torch.tensor(mask_vals)
        ds_id = torch.tensor(ds_vals, dtype=torch.int32)
        loss, num_tokens, report = loss_func(mask, logits_losses, dataset_id=ds_id)
        packed_reports.append(report[DATASET_LOSS_GROUPS_REPORT_KEY])
        lm_reports.append(report["lm loss"])
        all_loss_tensors.append(logits_losses)
        all_masks.append(mask)
        all_ds_ids.append(ds_id)
        total_tokens += int(num_tokens.item())

    metrics = reduce_dataset_group_losses(
        packed_reports, args.parsed_dataset_loss_groups, dp_cp_group=None
    )
    lm_reduced = torch.vstack(lm_reports).sum(dim=0)
    lm_loss = lm_reduced[0] / lm_reduced[1].clamp_min(1)

    flat_losses = torch.cat([t.detach() for t in all_loss_tensors])
    flat_masks = torch.cat(all_masks)
    flat_ds = torch.cat(all_ds_ids)
    weighted = flat_losses * flat_masks

    expected_raw_all = weighted.sum()
    expected_raw_pretrain = weighted[flat_ds == 0].sum()
    expected_raw_sft = weighted[(flat_ds == 1) | (flat_ds == 2)].sum()
    expected_raw_overlap = weighted[(flat_ds == 0) | (flat_ds == 2)].sum()

    torch.testing.assert_close(metrics["dataset-loss/full/raw-sum"], expected_raw_all)
    torch.testing.assert_close(metrics["dataset-loss/pretrain/raw-sum"], expected_raw_pretrain)
    torch.testing.assert_close(metrics["dataset-loss/sft/raw-sum"], expected_raw_sft)
    torch.testing.assert_close(metrics["dataset-loss/overlap/raw-sum"], expected_raw_overlap)
    torch.testing.assert_close(metrics["dataset-loss/full/grad-loss"], lm_loss)
    torch.testing.assert_close(
        metrics["dataset-loss/pretrain/grad-loss"], expected_raw_pretrain / total_tokens
    )
    torch.testing.assert_close(
        metrics["dataset-loss/sft/grad-loss"], expected_raw_sft / total_tokens
    )
    torch.testing.assert_close(
        metrics["dataset-loss/overlap/grad-share"], expected_raw_overlap / expected_raw_all
    )
    # Dataset 3 is ungrouped, so pretrain + sft < full.
    assert (
        metrics["dataset-loss/pretrain/grad-share"] + metrics["dataset-loss/sft/grad-share"]
    ).item() < 1.0


@pytest.mark.parametrize("cp_size", [1, 2])
def test_dataset_group_losses_per_token_loss_off_mixed_mbs_and_cp(cp_size):
    # Microbatch 0 (mbs=2, mixed datasets 0 and 1 in the SAME microbatch):
    #   sample 0 (ds=0): 4 valid tokens * loss 1.0 = 4.0
    #   sample 1 (ds=1): 4 valid tokens * loss 3.0 = 12.0
    #   total mb0 tokens = 8, raw=16.0, mb0 mean = 2.0 (ds0 contributes 4/8=0.5, ds1 contributes 12/8=1.5).
    # Microbatch 1 (mbs=2, sparse):
    #   sample 0 (ds=1): 2 valid tokens * loss 5.0 = 10.0
    #   sample 1 (ds=0): 0 valid tokens (all masked)
    #   total mb1 tokens = 2, raw=10.0, mb1 mean = 5.0 (ds0 contributes 0.0, ds1 contributes 10/2=5.0).
    # Global raw sums: ds0=4.0, ds1=22.0, full=26.0 -> raw shares: 4/26, 22/26.
    # Global grad objective: (2.0 + 5.0) / 2 = 3.5 -> ds0 = 0.25 (0.25/3.5), ds1 = 3.25 (3.25/3.5).
    args = SimpleNamespace(
        ap_sft=False,
        context_parallel_size=cp_size,
        calculate_per_token_loss=False,
        check_for_nan_in_loss_and_grad=False,
        check_for_spiky_loss=False,
        log_dataset_loss_groups=["ds0=0", "ds1=1"],
    )

    mb_specs = [
        (
            torch.tensor([[1.0] * 4, [3.0] * 4]),
            torch.tensor([[1.0] * 4, [1.0] * 4]),
            torch.tensor([0, 1], dtype=torch.int32).unsqueeze(1).expand(2, 4).contiguous(),
        ),
        (
            torch.tensor([[5.0, 5.0, 99.0, 99.0], [99.0] * 4]),
            torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0] * 4]),
            torch.tensor([1, 0], dtype=torch.int32).unsqueeze(1).expand(2, 4).contiguous(),
        ),
    ]

    packed_all_ranks = []
    grad_objective_sum = torch.tensor(0.0)
    num_microbatches = len(mb_specs)

    for mb_losses, mb_mask, mb_ds in mb_specs:
        full_mb_tokens = int(mb_mask.sum().item())

        def fake_cp_all_reduce(t, group=None):
            t.fill_(full_mb_tokens)

        loss_func = _make_loss_func(args, cp_all_reduce=fake_cp_all_reduce)
        chunk = 4 // cp_size
        for r in range(cp_size):
            sl = slice(r * chunk, (r + 1) * chunk)
            loss, num_tokens, report = loss_func(
                mb_mask[:, sl].contiguous(),
                mb_losses[:, sl].contiguous().clone().requires_grad_(),
                dataset_id=mb_ds[:, sl].contiguous(),
            )
            scaled_loss = loss / num_tokens.clamp(min=1) / num_microbatches / cp_size
            grad_objective_sum = grad_objective_sum + scaled_loss.detach()
            packed_all_ranks.append(report[DATASET_LOSS_GROUPS_REPORT_KEY])

    metrics = reduce_dataset_group_losses(
        packed_all_ranks, args.parsed_dataset_loss_groups, dp_cp_group=None
    )

    torch.testing.assert_close(metrics["dataset-loss/full/raw-sum"], torch.tensor(26.0))
    torch.testing.assert_close(metrics["dataset-loss/ds0/raw-sum"], torch.tensor(4.0))
    torch.testing.assert_close(metrics["dataset-loss/ds1/raw-sum"], torch.tensor(22.0))
    torch.testing.assert_close(metrics["dataset-loss/ds0/raw-share"], torch.tensor(4.0 / 26.0))
    torch.testing.assert_close(metrics["dataset-loss/ds1/raw-share"], torch.tensor(22.0 / 26.0))

    torch.testing.assert_close(grad_objective_sum, torch.tensor(3.5))
    torch.testing.assert_close(metrics["dataset-loss/full/grad-loss"], torch.tensor(3.5))
    torch.testing.assert_close(metrics["dataset-loss/ds0/grad-loss"], torch.tensor(0.25))
    torch.testing.assert_close(metrics["dataset-loss/ds1/grad-loss"], torch.tensor(3.25))
    torch.testing.assert_close(metrics["dataset-loss/ds0/grad-share"], torch.tensor(0.25 / 3.5))
    torch.testing.assert_close(metrics["dataset-loss/ds1/grad-share"], torch.tensor(3.25 / 3.5))


def test_train_step_reduction_loop_and_dp_cp_all_reduce(monkeypatch):
    """Exercise the actual train_step reduction loop with mocked dp_cp all_reduce."""
    args = SimpleNamespace(log_dataset_loss_groups=["g0=0", "g1=1"])
    groups = get_parsed_dataset_loss_groups(args)

    # Simulate 2 DP ranks contributing packed stats; all_reduce doubles local tensor.
    all_reduce_calls = []

    def fake_all_reduce(tensor, group=None):
        all_reduce_calls.append((tensor.shape, group))
        tensor.mul_(2.0)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    # Build two microbatches on rank 0.
    packed_mb0 = pack_dataset_group_losses(
        torch.tensor([2.0, 6.0]),
        torch.tensor(8.0),
        torch.tensor(2),
        torch.tensor([0, 1], dtype=torch.int32),
        groups,
        calculate_per_token_loss=True,
    )
    packed_mb1 = pack_dataset_group_losses(
        torch.tensor([4.0, 0.0]),
        torch.tensor(4.0),
        torch.tensor(2),
        torch.tensor([0, 1], dtype=torch.int32),
        groups,
        calculate_per_token_loss=True,
    )
    losses_reduced = [
        {"lm loss": torch.tensor([8.0, 2.0]), DATASET_LOSS_GROUPS_REPORT_KEY: packed_mb0},
        {"lm loss": torch.tensor([4.0, 2.0]), DATASET_LOSS_GROUPS_REPORT_KEY: packed_mb1},
    ]

    # Extract and execute the exact reduction block from train_step.
    tree = ast.parse((ROOT / "megatron/training/training.py").read_text())
    train_step_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_step"
    )
    last_stage_if = next(
        n
        for n in train_step_fn.body
        if isinstance(n, ast.If) and "is_pipeline_last_stage" in ast.unparse(n.test)
    )
    # Strip the trailing `return (...)` inside the if-block so we can inspect `loss_reduced`.
    reduce_body = [stmt for stmt in last_stage_if.body if not isinstance(stmt, ast.Return)]
    ns = {
        "torch": torch,
        "args": args,
        "losses_reduced": losses_reduced,
        "DATASET_LOSS_GROUPS_REPORT_KEY": DATASET_LOSS_GROUPS_REPORT_KEY,
        "get_parsed_dataset_loss_groups": get_parsed_dataset_loss_groups,
        "reduce_dataset_group_losses": reduce_dataset_group_losses,
        "mpu": SimpleNamespace(
            get_data_parallel_group=lambda with_context_parallel=True: "dp_cp_group"
        ),
    }
    exec(compile(ast.Module(body=reduce_body, type_ignores=[]), "train_step_reduce", "exec"), ns)
    loss_reduced = ns["loss_reduced"]

    assert DATASET_LOSS_GROUPS_REPORT_KEY not in loss_reduced
    assert len(all_reduce_calls) == 2  # one for lm loss, one for all dataset groups combined
    assert all(group == "dp_cp_group" for _, group in all_reduce_calls)
    torch.testing.assert_close(loss_reduced["lm loss"], torch.tensor(3.0))
    torch.testing.assert_close(loss_reduced["dataset-loss/full/raw-sum"], torch.tensor(24.0))
    torch.testing.assert_close(loss_reduced["dataset-loss/g0/raw-sum"], torch.tensor(12.0))
    torch.testing.assert_close(loss_reduced["dataset-loss/g1/raw-sum"], torch.tensor(12.0))
    torch.testing.assert_close(loss_reduced["dataset-loss/full/grad-loss"], torch.tensor(3.0))
    torch.testing.assert_close(loss_reduced["dataset-loss/g0/grad-share"], torch.tensor(0.5))
    torch.testing.assert_close(loss_reduced["dataset-loss/g1/grad-share"], torch.tensor(0.5))


def test_interval_stdout_shares_compute_ratio_of_sums_and_handle_empty_and_nan():
    # Step 1: full=100 (g0=90, g1=10); Step 2: full=10 (g0=0, g1=10); Step 3: all-masked (0, 0).
    # Interval totals: full=110, g0=90 (81.82%), g1=20 (18.18%).
    total = {
        "dataset-loss/full/raw-sum": torch.tensor([110.0]),
        "dataset-loss/g0/raw-sum": torch.tensor([90.0]),
        "dataset-loss/g1/raw-sum": torch.tensor([20.0]),
        "dataset-loss/g0/raw-share": torch.tensor([0.9]),  # accumulated per-step shares (unused)
        "dataset-loss/g1/raw-share": torch.tensor([1.1]),
        "dataset-loss/full/grad-loss": torch.tensor([4.0]),
        "dataset-loss/g0/grad-loss": torch.tensor([3.0]),
        "dataset-loss/g1/grad-loss": torch.tensor([1.0]),
        "dataset-loss/g0/grad-share": torch.tensor([0.5]),
        "dataset-loss/g1/grad-share": torch.tensor([0.5]),
    }
    shares = format_dataset_loss_interval_shares(total)
    assert shares["dataset-loss/g0/raw-share"] == pytest.approx(90.0 / 110.0)
    assert shares["dataset-loss/g1/raw-share"] == pytest.approx(20.0 / 110.0)
    assert shares["dataset-loss/g0/grad-share"] == pytest.approx(0.75)
    assert shares["dataset-loss/g1/grad-share"] == pytest.approx(0.25)

    # All-zero interval returns 0.0; NaN propagates NaN.
    zero_total = {k: torch.tensor([0.0]) for k in total}
    assert all(v == 0.0 for v in format_dataset_loss_interval_shares(zero_total).values())

    nan_total = dict(zero_total)
    nan_total["dataset-loss/full/raw-sum"] = torch.tensor([float("nan")])
    nan_shares = format_dataset_loss_interval_shares(nan_total)
    assert math.isnan(nan_shares["dataset-loss/g0/raw-share"])
    assert math.isnan(nan_shares["dataset-loss/g1/raw-share"])


def test_eval_exclusion_tiny_loss_zero_loss_nan_and_output_z_loss():
    args = SimpleNamespace(
        ap_sft=False,
        context_parallel_size=1,
        calculate_per_token_loss=True,
        check_for_nan_in_loss_and_grad=False,
        check_for_spiky_loss=False,
        output_z_loss_coeff=0.1,
        log_dataset_loss_groups=["g0=0", "g1=1"],
    )
    loss_func = _make_loss_func(args)
    mask = torch.tensor([1.0, 1.0])
    ds_id = torch.tensor([0, 1], dtype=torch.int32)

    # 1. Under torch.no_grad() (evaluate()), no dataset-group metrics are emitted.
    with torch.no_grad():
        _, _, eval_report = loss_func(mask, torch.tensor([0.2, 0.3]), dataset_id=ds_id)
    assert DATASET_LOSS_GROUPS_REPORT_KEY not in eval_report

    # 2. output_z_loss_coeff > 0: dataset-group metrics track LM CE only (matching 'lm loss').
    ce_and_z = torch.tensor([[[2.0, 0.5], [6.0, 1.5]]])  # [b=1, s=2, 2]
    loss, _, z_report = loss_func(mask, ce_and_z, dataset_id=ds_id)
    torch.testing.assert_close(loss, torch.tensor(10.0))  # 8.0 LM + 2.0 z-loss
    z_metrics = reduce_dataset_group_losses(
        [z_report[DATASET_LOSS_GROUPS_REPORT_KEY]], args.parsed_dataset_loss_groups
    )
    torch.testing.assert_close(z_metrics["dataset-loss/full/raw-sum"], torch.tensor(8.0))
    torch.testing.assert_close(z_metrics["dataset-loss/g0/grad-share"], torch.tensor(0.25))
    torch.testing.assert_close(z_metrics["dataset-loss/g1/grad-share"], torch.tensor(0.75))

    # 3. Tiny positive losses (< 1e-30) keep exact shares without 1e-30 clamping distortion.
    args.output_z_loss_coeff = 0.0
    tiny_losses = torch.tensor([2e-35, 3e-35])
    _, _, tiny_report = loss_func(mask, tiny_losses, dataset_id=ds_id)
    tiny_metrics = reduce_dataset_group_losses(
        [tiny_report[DATASET_LOSS_GROUPS_REPORT_KEY]], args.parsed_dataset_loss_groups
    )
    torch.testing.assert_close(tiny_metrics["dataset-loss/g0/raw-share"], torch.tensor(0.4))
    torch.testing.assert_close(tiny_metrics["dataset-loss/g1/raw-share"], torch.tensor(0.6))
    torch.testing.assert_close(tiny_metrics["dataset-loss/g0/grad-share"], torch.tensor(0.4))
    torch.testing.assert_close(tiny_metrics["dataset-loss/g1/grad-share"], torch.tensor(0.6))

    # 4. All-zero mask produces finite zeros.
    _, _, zero_report = loss_func(
        torch.zeros_like(mask), torch.tensor([1.0, 2.0]), dataset_id=ds_id
    )
    zero_metrics = reduce_dataset_group_losses(
        [zero_report[DATASET_LOSS_GROUPS_REPORT_KEY]], args.parsed_dataset_loss_groups
    )
    for key, val in zero_metrics.items():
        assert torch.isfinite(val), f"{key} was non-finite: {val}"
        assert val.item() == 0.0

    # 5. NaN loss propagates NaN to shares instead of masking as 0.0.
    _, _, nan_report = loss_func(mask, torch.tensor([float("nan"), 1.0]), dataset_id=ds_id)
    nan_metrics = reduce_dataset_group_losses(
        [nan_report[DATASET_LOSS_GROUPS_REPORT_KEY]], args.parsed_dataset_loss_groups
    )
    assert torch.isnan(nan_metrics["dataset-loss/g0/raw-share"])
    assert torch.isnan(nan_metrics["dataset-loss/g1/raw-share"])
    assert torch.isnan(nan_metrics["dataset-loss/g0/grad-share"])
    assert torch.isnan(nan_metrics["dataset-loss/g1/grad-share"])


def test_dataset_group_logging_does_not_alter_gradients():
    base_args = SimpleNamespace(
        ap_sft=True,
        context_parallel_size=1,
        calculate_per_token_loss=True,
        check_for_nan_in_loss_and_grad=False,
        check_for_spiky_loss=False,
        log_dataset_loss_groups=None,
    )
    grouped_args = SimpleNamespace(**vars(base_args))
    grouped_args.log_dataset_loss_groups = ["g0=0", "g1=1"]

    mask = torch.tensor([0.5, 1.5, 0.0, 2.0])
    ds_id = torch.tensor([0, 0, 1, 1], dtype=torch.int32)

    losses_a = torch.tensor([1.2, 2.3, 3.4, 4.5], requires_grad=True)
    loss_a, count_a, _ = _make_loss_func(base_args)(mask, losses_a)
    (loss_a / count_a).backward()

    losses_b = torch.tensor([1.2, 2.3, 3.4, 4.5], requires_grad=True)
    loss_b, count_b, report_b = _make_loss_func(grouped_args)(mask, losses_b, dataset_id=ds_id)
    (loss_b / count_b).backward()

    assert DATASET_LOSS_GROUPS_REPORT_KEY in report_b
    assert not report_b[DATASET_LOSS_GROUPS_REPORT_KEY].requires_grad
    torch.testing.assert_close(loss_a, loss_b)
    assert count_a == count_b
    torch.testing.assert_close(losses_a.grad, losses_b.grad)


@pytest.mark.parametrize("return_schedule_plan", [False, True])
def test_forward_step_forwards_dataset_id_to_loss_func(return_schedule_plan):
    args = SimpleNamespace(
        ap_sft=False,
        context_parallel_size=1,
        calculate_per_token_loss=True,
        check_for_nan_in_loss_and_grad=False,
        check_for_spiky_loss=False,
        use_legacy_models=False,
        overlap_moe_expert_parallel_comm=True,
        log_dataset_loss_groups=["g0=0", "g1=1"],
    )
    loss_func = _make_loss_func(args)
    losses = torch.tensor([2.0, 6.0])
    ds_id = torch.tensor([0, 1], dtype=torch.int32)
    batch = (None, None, torch.tensor([1.0, 1.0]), None, None, None, None, None, ds_id)

    class Model:
        def __call__(self, *a, **kw):
            assert "dataset_id" not in kw
            return losses

        build_schedule_plan = __call__

    class Tracker(nullcontext):
        def __call__(self, **kw):
            return nullcontext()

    forward = load_function(
        "pretrain_gpt.py",
        "forward_step",
        {
            "GPTModel": object,
            "get_args": lambda: args,
            "get_timers": lambda: lambda *a, **kw: SimpleNamespace(
                start=lambda **kw: None, stop=lambda **kw: None
            ),
            "get_attr_wrapped_model": lambda *a: None,
            "stimer": Tracker(),
            "get_batch": lambda *a: batch,
            "partial": partial,
            "loss_func": loss_func,
        },
    )
    output, callback = forward(None, Model(), return_schedule_plan=return_schedule_plan)
    _, _, report = callback(output)
    assert DATASET_LOSS_GROUPS_REPORT_KEY in report
    metrics = reduce_dataset_group_losses(
        [report[DATASET_LOSS_GROUPS_REPORT_KEY]], args.parsed_dataset_loss_groups
    )
    torch.testing.assert_close(metrics["dataset-loss/g0/raw-sum"], torch.tensor(2.0))
    torch.testing.assert_close(metrics["dataset-loss/g1/raw-sum"], torch.tensor(6.0))
    torch.testing.assert_close(metrics["dataset-loss/g0/grad-share"], torch.tensor(0.25))
    torch.testing.assert_close(metrics["dataset-loss/g1/grad-share"], torch.tensor(0.75))
