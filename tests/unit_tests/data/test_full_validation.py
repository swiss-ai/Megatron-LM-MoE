"""Exact full-validation coverage, including data-parallel padding and per-set dispatch."""

import importlib.util
from itertools import chain
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader

from megatron.core.datasets.blended_dataset import BlendedDataset
from megatron.core.rerun_state_machine import RerunDataIterator
from tests.unit_tests.data.test_apertus_sft_batch import ROOT, load_function
from tests.unit_tests.data.test_apertus_sft_dataset import make_dataset


Sampler = load_function(
    'megatron/training/datasets/data_samplers.py', 'FullValidationBatchSampler', {}
)
TRAINING = 'megatron/training/training.py'


@pytest.mark.parametrize('samples', [0, 1, 63, 64, 65, 640, 641])
def test_every_index_once_across_ranks(samples):
    global_batch, dp, micro = 64, 8, 2
    batches = [list(Sampler(samples, global_batch, micro, rank, dp)) for rank in range(dp)]
    for rank, local in enumerate(batches):
        grouped = Sampler(samples, global_batch, micro, rank, dp, hybrid_context_parallel=True)
        assert list(chain.from_iterable(grouped)) == list(chain.from_iterable(local))
        assert len(grouped) == len(local) // 4
    steps = (samples + global_batch - 1) // global_batch
    assert all(len(local) == steps * 4 for local in batches)
    indices = list(chain.from_iterable(chain.from_iterable(zip(*batches))))
    assert indices == list(range(samples)) + [None] * (steps * global_batch - samples)


def test_apertus_blend_padding_and_masked_loss(tmp_path):
    rows = [[i, 90, i, 91, 92] for i in range(1, 6)]
    source = make_dataset(
        tmp_path, rows, [[0, 0.5, 0, 2, 1]] * len(rows), sft_report_assistant_loss=True
    )
    blend = BlendedDataset.__new__(BlendedDataset)
    blend.datasets = [source]
    blend.dataset_index = [0] * len(source)
    blend.dataset_sample_index = range(len(source))
    for rank in range(2):
        sampler = Sampler(len(source), 8, 2, rank, 2)
        loader = DataLoader(blend, batch_sampler=sampler)
        for batch, ids in zip(loader, sampler):
            for row, index in enumerate(ids):
                for key in ('loss_mask', 'assistant_mask'):
                    if index is None:
                        assert not batch[key][row].any()
                    else:
                        torch.testing.assert_close(batch[key][row], source[index][key])


@pytest.mark.parametrize('multiple', [False, True])
@pytest.mark.parametrize('virtual', [False, True])
def test_full_validation_dispatch_and_repeated_checks(monkeypatch, multiple, virtual):
    sizes = [5, 2] if multiple else [5]
    loaders = [DataLoader(list(range(n)), batch_size=1) for n in sizes]
    args = SimpleNamespace(
        virtual_pipeline_model_parallel_size=2 if virtual else None,
        multiple_validation_sets=multiple,
        global_batch_size=4,
    )
    cyclic = load_function(TRAINING, 'cyclic_iter', {})
    full_iterator = load_function(
        TRAINING,
        '_FullValidationIterator',
        {'RerunDataIterator': RerunDataIterator, 'cyclic_iter': cyclic},
    )
    args.full_validation = True
    args.dataloader_type = 'single'
    build_iters = load_function(
        TRAINING,
        'build_train_valid_test_data_iterators',
        {
            'get_args': lambda: args,
            '_FullValidationIterator': full_iterator,
            'build_train_valid_test_data_loaders': lambda _: (None, loaders, None),
        },
    )
    _, stage, _ = build_iters(None)
    assert int(next(stage[0] if multiple else stage).item()) == 0
    topology = [stage, None] if virtual else stage
    full_sets = load_function(TRAINING, '_full_validation_sets', {'torch': torch})
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    monkeypatch.setattr(torch.distributed, 'broadcast_object_list', lambda sizes, src: None)
    for _ in range(2):
        for index, iterator, steps, size in full_sets(topology, args):
            assert size == sizes[index] and steps == (size + 3) // 4
            if virtual:
                assert iterator[1] is None
                iterator = iterator[0]
            assert [int(next(iterator).item()) for _ in range(size)] == list(range(size))

    # TP ranks without a loader receive the same number of sets and global steps.
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 1)
    monkeypatch.setattr(
        torch.distributed,
        'broadcast_object_list',
        lambda payload, src: payload.__setitem__(0, sizes),
    )
    remote = list(full_sets([None, None] if virtual else None, args))
    assert [item[3] for item in remote] == sizes
    assert all(item[1] == ([None, None] if virtual else None) for item in remote)


@pytest.mark.parametrize('generic_sft,expected', [(False, 25 / 5), (True, 4.5)])
def test_eval_tail_contributes_only_real_rows(monkeypatch, generic_sft, expected):
    # Two microbatches per global batch. The second step ends with an all-padding microbatch.
    # Token mean = (2 + 3 + 20) / 5. Microbatch mean = (2 + 1.5 + 10) / 3.
    args = SimpleNamespace(
        global_batch_size=4,
        micro_batch_size=2,
        data_parallel_size=1,
        vision_pretraining=False,
        cuda_graph_impl='none',
        decoder_seq_length=None,
        empty_unused_memory_level=0,
        sft=generic_sft,
        consumed_valid_samples=0,
        exit_duration_in_mins=0,
    )
    reports = iter([[(2, 1), (3, 2)], [(20, 2), (0, 0)]])

    def forward(**kwargs):
        assert kwargs['forward_only'] and kwargs['num_microbatches'] == 2
        return [{'lm loss': torch.tensor(pair)} for pair in next(reports)]

    mpu = Mock()
    mpu.get_data_parallel_rank.return_value = 0
    evaluate = load_function(
        TRAINING,
        'evaluate',
        {
            'get_args': lambda: args,
            'get_timers': Mock(),
            '_pipeline_shape_args': lambda args: (8, 2),
            'get_rerun_state_machine': Mock(),
            'RerunMode': Mock(),
            'ft_integration': Mock(),
            'get_forward_backward_func': lambda: forward,
            'has_nvidia_modelopt': False,
            'torch': torch,
            'mpu': mpu,
        },
    )
    tensor = torch.tensor
    monkeypatch.setattr(torch, 'tensor', lambda *a, **kw: tensor(*a, **dict(kw, device='cpu')))
    monkeypatch.setattr(torch.distributed, 'all_reduce', lambda *a, **kw: None)
    losses, _, _ = evaluate(
        None, None, [Mock()], None, SimpleNamespace(), eval_iters=2, full_validation_samples=5
    )
    assert losses['lm loss'].item() == pytest.approx(expected)
    assert args.consumed_valid_samples == 5


def test_json_sft_exhaustive_length_and_padding():
    spec = importlib.util.spec_from_file_location(
        'sft_dataset_cpu', ROOT / 'megatron/training/datasets/sft_dataset.py'
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = module.SFTDataset.__new__(module.SFTDataset)
    dataset.indices = [0]
    dataset.num_samples = None
    dataset.dataset = [[{'role': 'assistant', 'content': 'response'}]]
    tokenizer = Mock(eod=9, pad=0)
    tokenizer.tokenize_conversation.return_value = (
        torch.tensor([1, 2, 3]),
        torch.tensor([-100, 2, 3]),
    )
    dataset.config = SimpleNamespace(
        sequence_length=8,
        tokenizer=tokenizer,
        reset_position_ids=False,
        context_parallel_size=1,
        create_attention_mask=False,
        reset_attention_mask=False,
    )
    assert len(dataset) == 1
    assert dataset[0]['loss_mask'].sum() == 2
    assert not dataset[None]['loss_mask'].any()


def test_test_split_keeps_its_own_budget():
    args = SimpleNamespace(full_validation=True, multiple_validation_sets=True, eval_iters=3)
    evaluate = Mock(return_value=({}, None, False))
    dispatch = load_function(
        TRAINING,
        'evaluate_and_print_results',
        {
            'get_args': lambda: args,
            'get_wandb_writer': lambda: None,
            'evaluate': evaluate,
            'print_rank_last': lambda msg: None,
        },
    )
    iterator = iter([])
    assert (
        dispatch(
            'test', None, iterator, [], 1, None, None, write_to_tensorboard=False, is_test=True
        )
        == 3
    )
    assert evaluate.call_args.args[1] is iterator
    assert evaluate.call_args.kwargs['eval_iters'] == args.eval_iters == 3
