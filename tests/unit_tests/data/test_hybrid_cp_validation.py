"""Validation uses the same hybrid CP routing as training and reduces scored tokens."""

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.datasets.data_schedule import HybridCPDataLoaderWrapper
from megatron.core.utils import get_batch_on_this_hybrid_cp_rank
from tests.unit_tests.data.test_apertus_sft_batch import load_function


@pytest.fixture
def single_rank(monkeypatch):
    group = Mock()
    group.size.return_value = 1
    group.rank.return_value = 0
    groups = SimpleNamespace(dp_cp=group, dp=group, tp=group)
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw: tensor(*a, **dict(kw, device="cpu")))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor, **_: tensor)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda _: [0])
    monkeypatch.setattr(torch.distributed, "all_gather", lambda out, x, group: out[0].copy_(x))
    monkeypatch.setattr(
        torch.distributed, "all_to_all_single", lambda output, input, **kw: output.copy_(input)
    )
    return groups


def test_pooled_gpt_attention_and_bfd_survive_routing_and_tp(monkeypatch, single_rank):
    args = SimpleNamespace(
        hybrid_context_parallel=True,
        sft=False,
        ap_sft=False,
        pretraining_packing_strategy="bfd",
        micro_batch_size=4,
        seq_length=12,
        create_attention_mask_in_dataloader=True,
        pipeline_model_parallel_size=1,
    )
    tokens = torch.arange(8)
    mask = torch.ones(1, 8, 8, dtype=torch.bool).triu_(1)
    mask[:, 3:, :3] = True  # reset attention at EOD
    raw = dict(
        tokens=tokens,
        labels=tokens,
        position_ids=tokens,
        loss_mask=torch.ones(8),
        num_valid_tokens=torch.tensor(5),
        attention_mask=mask,
        dataset_id=2,
    )
    router = HybridCPDataLoaderWrapper(
        iter([[raw]]), SimpleNamespace(max_seqlen_per_dp_cp_rank=8), single_rank
    )
    routed, layout = next(router)
    assert layout == [[[0]]]
    sample = routed[0]
    assert "dataset_id" not in sample
    sample["local_cp_size"] = torch.tensor(1, dtype=torch.int32)

    rank = 0
    mpu = Mock()
    mpu.get_tensor_model_parallel_rank.side_effect = lambda: rank
    mpu.get_tensor_model_parallel_world_size.return_value = 2
    messages = deque()

    def broadcast(tensor, *args, **kwargs):
        if rank == 0:
            messages.append(tensor.clone())
        else:
            source = messages.popleft()
            assert (source.shape, source.dtype) == (tensor.shape, tensor.dtype)
            tensor.copy_(source)

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    get_batch = load_function(
        "megatron/training/utils.py",
        "get_batch_on_this_tp_rank",
        {"torch": torch, "mpu": mpu, "get_args": lambda: args},
    )
    get_batch(iter([sample]))
    rank = 1
    received = get_batch(None)
    assert not messages
    for key in ("cu_seqlens", "max_seqlen", "local_cp_size"):
        received.pop(key)
    result, _ = get_batch_on_this_hybrid_cp_rank(received, 1)
    assert torch.equal(result["attention_mask"], mask.unsqueeze(0))
    assert torch.equal(result["padding_mask"], (tokens >= 5).unsqueeze(0))
    assert torch.equal(result["tokens"], tokens.unsqueeze(0))


def test_hybrid_eval_reduces_all_routed_sft_tokens(monkeypatch, single_rank):
    args = SimpleNamespace(
        hybrid_context_parallel=True,
        sft=True,
        global_batch_size=2,
        micro_batch_size=2,
        data_parallel_size=1,
        vision_pretraining=False,
        cuda_graph_impl="none",
        decoder_seq_length=None,
        empty_unused_memory_level=0,
        consumed_valid_samples=0,
        exit_duration_in_mins=0,
    )
    config = SimpleNamespace(max_seqlen_per_dp_cp_rank=8)
    rows = [
        dict(tokens=torch.arange(8), loss_mask=torch.tensor(mask), cu_seqlens=torch.tensor(cu))
        for mask, cu in (([1, 0, 0, 0, 0, 1, 1, 0], [0, 4, 8, 8]), ([0] * 8, [0, 8]))
    ]

    def forward(data_iterator, forward_only, **kwargs):
        assert forward_only
        routed, layout = next(data_iterator)
        # The scheduler executes the long, entirely synthetic row first.
        assert layout == [[[2, 0, 1]]]
        reports = []
        for index in layout[0][0]:
            sample = routed[index]
            mask = sample["loss_mask"]
            reports.append({"lm loss": torch.stack([(sample["tokens"] * mask).sum(), mask.sum()])})
        return reports

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    evaluate = load_function(
        "megatron/training/training.py",
        "evaluate",
        {
            "get_args": lambda: args,
            "get_timers": Mock(),
            "get_rerun_state_machine": Mock(),
            "_pipeline_shape_args": lambda _: (8, 2),
            "get_evaluation_batch_size": lambda _: 2,
            "HybridCPDataLoaderWrapper": lambda it, cfg: HybridCPDataLoaderWrapper(
                it, cfg, single_rank
            ),
            "RerunMode": Mock(),
            "ft_integration": Mock(),
            "get_forward_backward_func": lambda: forward,
            "has_nvidia_modelopt": False,
            "torch": torch,
            "mpu": Mock(),
        },
    )
    loss, _, _ = evaluate(
        None, iter([rows]), [Mock()], None, config, eval_iters=1, full_validation_samples=1
    )
    assert loss["lm loss"].item() == pytest.approx((0 + 5 + 6) / 3)
    assert args.consumed_valid_samples == 1


@pytest.mark.internal
def test_static_cp_replicas_score_each_routed_target_once():
    """Exercise the actual DP all-gather, DP×CP all-to-all, and dynamic CP split."""
    import os

    if not torch.cuda.is_available() or int(os.getenv("WORLD_SIZE", "1")) not in (4, 8):
        pytest.skip("requires torchrun with 4 or 8 GPUs")

    from megatron.core import parallel_state as ps
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(context_parallel_size=2, hybrid_context_parallel=True)
    try:
        dp = ps.get_data_parallel_world_size()
        dp_rank = ps.get_data_parallel_rank()
        tokens = torch.arange(16) + 16 * dp_rank
        # Both static CP copies read identical rows. The final DP row is synthetic.
        raw = dict(tokens=tokens, loss_mask=(tokens % 3 == 0) & (dp_rank < dp - 1))
        routed, layout = next(
            HybridCPDataLoaderWrapper(iter([[raw]]), SimpleNamespace(max_seqlen_per_dp_cp_rank=8))
        )
        rank = ps.get_data_parallel_rank(with_context_parallel=True)
        histogram = torch.zeros(16 * dp, device="cuda", dtype=torch.long)
        for group in layout:
            for index in group[rank]:
                local_cp_size = sum(index in ids for ids in group)
                sample, _ = get_batch_on_this_hybrid_cp_rank(routed[index], local_cp_size)
                histogram.scatter_add_(
                    0, sample["tokens"].flatten(), sample["loss_mask"].flatten().long()
                )
        torch.distributed.all_reduce(
            histogram, group=ps.get_data_parallel_group(with_context_parallel=True)
        )
        indices = torch.arange(16 * dp, device="cuda")
        assert torch.equal(histogram, ((indices < 16 * (dp - 1)) & (indices % 3 == 0)).long())
    finally:
        Utils.destroy_model_parallel()
