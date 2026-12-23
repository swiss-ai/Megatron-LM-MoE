"""Exact full-validation coverage, including data-parallel padding and per-set dispatch."""

import importlib.util
from itertools import chain
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.datasets.utils import Split
from megatron.core.rerun_state_machine import RerunDataIterator
from megatron.core.utils import flatten_batch_for_packed_sequences
from tests.unit_tests.data.test_apertus_sft_batch import ROOT, load_function
from tests.unit_tests.data.test_apertus_sft_dataset import ApertusSFTDataset, Tokenizer, write_index


Sampler = load_function(
    'megatron/training/datasets/data_samplers.py', 'FullValidationBatchSampler', {}
)
evaluation_batch_size = load_function(
    'megatron/training/datasets/data_samplers.py', 'get_evaluation_batch_size', {}
)
TRAINING = 'megatron/training/training.py'


def load_evaluate(args, forward, **stubs):
    """Load evaluate() with its collaborators stubbed; `forward` stands in for the schedule."""
    return load_function(
        TRAINING,
        'evaluate',
        {
            'get_args': lambda: args,
            'get_evaluation_batch_size': evaluation_batch_size,
            'get_timers': Mock(),
            '_pipeline_shape_args': lambda args: (8, 2),
            'get_rerun_state_machine': Mock(),
            'RerunMode': Mock(),
            'ft_integration': Mock(),
            'get_forward_backward_func': lambda: forward,
            'has_nvidia_modelopt': False,
            'torch': torch,
            'mpu': Mock(),
            **stubs,
        },
    )


@pytest.mark.parametrize('samples', [0, 1, 64, 65])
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


@pytest.mark.parametrize(
    'separate,shared_split,weights',
    [(False, False, None), (True, False, None), (True, True, None), (False, False, [3, 1])],
    ids=['pooled', 'separate', 'split-by-domain', 'weighted'],
)
def test_indexed_validation_modes(tmp_path, monkeypatch, separate, shared_split, weights):
    pytest.importorskip('megatron.core.datasets.helpers')
    prefixes = [str(tmp_path / domain) for domain in ('A', 'B')]
    for domain, prefix in enumerate(prefixes):
        rows = [[1 + domain * 10 + i, 90, 4, 91] for i in range(6)]
        write_index(prefix, rows, np.int32)
        write_index(prefix + '.loss_weights', [[0, 0.5, 0, 1]] * len(rows), np.float32)
    config = GPTDatasetConfig(
        random_seed=42,
        sequence_length=8,
        tokenizer=Tokenizer(),
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        path_to_cache=str(tmp_path / 'cache'),
        full_validation=weights is None,
        multiple_validation_sets=separate,
        sft_report_assistant_loss=True,
        sft_loss_mask='on',
        blend=(prefixes, None) if shared_split else None,
        split='50,50,0' if shared_split else None,
        blend_per_split=None if shared_split else [None, (prefixes, weights), None],
    )
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    _, valid, _ = BlendedMegatronDatasetBuilder(
        ApertusSFTDataset, [0, 32 if weights else None, 0], lambda: True, config
    ).build()
    sets = valid if separate else [valid]
    assert len(sets) == (2 if separate else 1)
    args = SimpleNamespace(
        full_validation=weights is None,
        micro_batch_size=2,
        global_batch_size=8,
        data_parallel_size=2,
        dataloader_type='single',
        sft=False,
        hybrid_context_parallel=False,
        decrease_batch_size_if_needed=False,
        num_workers=0,
        exit_signal_handler=False,
        seed=42,
    )
    sampler_path = 'megatron/training/datasets/data_samplers.py'
    mpu = Mock()
    mpu.get_data_parallel_world_size.return_value = 2
    loader_for = load_function(
        sampler_path,
        'build_pretraining_data_loader',
        {
            'torch': torch,
            'Split': Split,
            'get_args': lambda: args,
            'mpu': mpu,
            'FullValidationBatchSampler': Sampler,
            'get_evaluation_batch_size': evaluation_batch_size,
            'MegatronPretrainingSampler': load_function(
                sampler_path, 'MegatronPretrainingSampler', {}
            ),
        },
    )
    for domain, dataset in enumerate(sets):

        def read_from(consumed):
            streams = []
            for rank in range(2):
                mpu.get_data_parallel_rank.return_value = rank
                streams.append(iter(loader_for(dataset, consumed)))
            rows = []
            for rank_batches in zip(*streams):
                for batch in rank_batches:
                    for token, mask, assistant in zip(
                        batch['tokens'][:, 0], batch['loss_mask'], batch['assistant_mask']
                    ):
                        if mask.any():
                            assert mask.sum() == 1.5 and assistant.sum() == 3
                            rows.append(int(token))
                        else:
                            assert not assistant.any()
            return rows

        seen = read_from(0)
        if weights:
            assert [sum(i <= 6 for i in seen), sum(i > 6 for i in seen)] == [24, 8]
            assert read_from(8) == seen[8:]
        else:
            expected = range(4, 7) if shared_split else range(1, 7)
            domains = [domain] if separate else [0, 1]
            assert sorted(seen) == [10 * d + i for d in domains for i in expected]
            assert read_from(0) == seen


@pytest.mark.parametrize('multiple', [False, True])
@pytest.mark.parametrize('virtual', [False, True])
def test_full_validation_dispatch_and_repeated_checks(monkeypatch, multiple, virtual):
    sizes = [5, 0, 2] if multiple else [5]  # An empty set is skipped and keeps its index.
    real = [index for index, size in enumerate(sizes) if size]
    loaders = [DataLoader(list(range(n)), batch_size=1) for n in sizes]
    args = SimpleNamespace(
        virtual_pipeline_model_parallel_size=2 if virtual else None,
        multiple_validation_sets=multiple,
        global_batch_size=4,
        decrease_batch_size_if_needed=False,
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
    full_sets = load_function(
        TRAINING,
        '_full_validation_sets',
        {'torch': torch, 'get_evaluation_batch_size': evaluation_batch_size},
    )
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    monkeypatch.setattr(torch.distributed, 'broadcast_object_list', lambda sizes, src: None)
    for _ in range(2):
        passes = list(full_sets(topology, args))
        assert [index for index, *_ in passes] == real
        for index, iterator, steps, size in passes:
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
    assert [(item[0], item[3]) for item in remote] == [(index, sizes[index]) for index in real]
    assert all(item[1] == ([None, None] if virtual else None) for item in remote)


@pytest.mark.parametrize('generic_sft,expected', [(False, 25 / 5), (True, 4.5)])
def test_eval_tail_contributes_only_real_rows(monkeypatch, generic_sft, expected):
    # Two microbatches per global batch. The second step ends with an all-padding microbatch.
    # Token mean = (2 + 3 + 20) / 5. Microbatch mean = (2 + 1.5 + 10) / 3.
    args = SimpleNamespace(
        global_batch_size=5,  # Rounded to four rows per global batch.
        decrease_batch_size_if_needed=True,
        micro_batch_size=2,
        data_parallel_size=1,
        vision_pretraining=False,
        cuda_graph_impl='none',
        decoder_seq_length=None,
        empty_unused_memory_level=0,
        sft=generic_sft,
        hybrid_context_parallel=False,
        consumed_valid_samples=0,
        exit_duration_in_mins=0,
    )
    reports = iter([[(2, 1), (3, 2)], [(20, 2), (0, 0)]])

    def forward(**kwargs):
        assert kwargs['forward_only'] and kwargs['num_microbatches'] == 2
        return [{'lm loss': torch.tensor(pair)} for pair in next(reports)]

    mpu = Mock()
    mpu.get_data_parallel_rank.return_value = 0
    evaluate = load_evaluate(args, forward, mpu=mpu)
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
    dataset.indices = [0, 1, 2]
    dataset.num_samples = None
    turns = [{'role': 'system', 'content': 'prompt'}, {'role': 'assistant', 'content': 'reply'}]
    dataset.dataset = [turns, turns, turns * 2]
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
    assert len(dataset) == 3
    assert dataset[0]['loss_mask'].sum() == 2
    collate = load_function(
        'megatron/training/datasets/data_samplers.py', '_collate_chat_samples', {'torch': torch}
    )
    loader = DataLoader(dataset, batch_sampler=Sampler(3, 4, 2, 0, 1), collate_fn=collate)
    _, tail = list(loader)
    assert not tail['loss_mask'][1].any()
    assert flatten_batch_for_packed_sequences(tail)['cu_seqlens'].tolist() == [[0, 3, 8, 16]]


def load_dispatch(args, **stubs):
    return load_function(
        TRAINING,
        'evaluate_and_print_results',
        {
            'get_args': lambda: args,
            'get_wandb_writer': lambda: None,
            'evaluate': Mock(return_value=({}, None, False)),
            'print_rank_last': lambda msg: None,
            **stubs,
        },
    )


def test_test_split_keeps_its_own_budget():
    args = SimpleNamespace(full_validation=True, multiple_validation_sets=True, eval_iters=3)
    evaluate = Mock(return_value=({}, None, False))
    dispatch = load_dispatch(args, evaluate=evaluate)
    assert (
        dispatch(
            'test', None, iter([]), [], 1, None, None, write_to_tensorboard=False, is_test=True
        )
        == 3
    )
    assert evaluate.call_args.kwargs['eval_iters'] == args.eval_iters == 3


@pytest.mark.parametrize('names', [None, ['instructions', 'safety']])
def test_validation_sets_report_under_their_names(names):
    args = SimpleNamespace(
        full_validation=True, multiple_validation_sets=True, validation_set_names=names
    )
    lines = []
    dispatch = load_dispatch(
        args,
        _full_validation_sets=lambda iterator, args: [(0, None, 1, 4), (1, None, 2, 9)],
        print_rank_last=lines.append,
    )
    assert dispatch('check', None, None, [], 1, None, None, write_to_tensorboard=False) == 3
    assert [line for line in lines if 'loss at' in line] == [
        f' validation-{suffix} loss at check | ' for suffix in names or [0, 1]
    ]


def budget_args(**changes):
    values = dict(
        global_batch_size=10,
        micro_batch_size=2,
        data_parallel_size=2,
        decrease_batch_size_if_needed=True,
        train_samples=None,
        train_iters=6,
        eval_iters=2,
        eval_interval=2,
        exit_on_tranche_end=False,
        phase_transition_iterations=None,
        skip_train=False,
        full_validation=False,
        multiple_validation_sets=False,
        validation_set_names=None,
        perform_rl_step=False,
        dataloader_type='cyclic',
        iteration=0,
        consumed_train_samples=0,
        consumed_valid_samples=0,
    )
    return SimpleNamespace(**{**values, **changes})


def test_evaluation_batch_size_rounds_down_to_whole_microbatches():
    args = budget_args()
    assert evaluation_batch_size(args) == 8
    assert [list(Sampler(9, 8, 2, rank, 2))[-2] for rank in range(2)] == [[8, None], [None, None]]
    args.global_batch_size = 3
    with pytest.raises(ValueError, match='at least one microbatch'):
        evaluation_batch_size(args)


def test_sampled_validation_budget_follows_the_saved_cursor():
    args = budget_args()
    sizes = load_function(
        TRAINING,
        'get_train_valid_test_num_samples',
        {'get_args': lambda: args, 'get_evaluation_batch_size': evaluation_batch_size},
    )
    # Three periodic checks plus the final check, each with two effective batches.
    assert sizes() == (60, 64, 16)
    args.iteration = 4
    args.consumed_valid_samples = 32
    assert sizes() == (60, 64, 16)
    # Older checkpoints counted ten samples per step. Preserve that cursor.
    args.consumed_valid_samples = 40
    assert sizes() == (60, 72, 16)
    args.full_validation = True
    assert sizes() == (60, None, 16)
    args.full_validation, args.skip_train = False, True
    assert sizes()[1] == 16


def load_loader_builder(args, make_loader):
    return load_function(
        TRAINING,
        'build_train_valid_test_data_loaders',
        {
            'get_args': lambda: args,
            'print_rank_0': lambda *_: None,
            'torch': SimpleNamespace(
                long=torch.long,
                tensor=lambda xs, **kw: torch.tensor(xs),
                distributed=SimpleNamespace(broadcast=lambda *_: None),
            ),
            'build_train_valid_test_datasets': lambda provider: provider(None),
            'build_pretraining_data_loader': make_loader,
        },
    )


def test_sampled_validation_loader_resumes_on_a_microbatch_boundary():
    # A legacy cyclic loader may resume between two distributed microbatches.
    args = budget_args(iteration=4, consumed_train_samples=40, consumed_valid_samples=10)
    random_sampler = load_function(
        'megatron/training/datasets/data_samplers.py',
        'MegatronPretrainingRandomSampler',
        {'torch': torch, 'RandomSeedDataset': torch.utils.data.TensorDataset},
    )

    def make_loader(dataset, offset):
        if dataset is not None:
            return random_sampler(dataset, len(dataset), offset, 2, 0, 2, False)

    provider = lambda _: (None, range(44), None)
    provider.is_distributed = True
    build = load_loader_builder(args, make_loader)
    _, (validation,), _ = build(provider)
    assert args.consumed_valid_samples == 12
    assert len(list(validation)) == 8  # 32 remaining samples over two DP ranks, MBS 2.

    args.skip_train = True
    _, (validation,), _ = build(provider)
    assert validation.consumed_samples == 0
    args.eval_iters = 0
    assert build(provider)[1] == []


@pytest.mark.parametrize(
    'changes,error,match',
    [
        (dict(full_validation=False), NotImplementedError, 'requires --full-validation'),
        (dict(dataloader_type='external'), NotImplementedError, '--dataloader-type external'),
        (dict(validation_set_names=['a', 'b']), None, None),
        (dict(validation_set_names=['a']), ValueError, 'must match'),
        (dict(validation_set_names=['a', 'a']), ValueError, 'must be unique'),
        (
            dict(validation_set_names=['a', 'b'], multiple_validation_sets=False),
            ValueError,
            'requires --multiple-validation-sets',
        ),
    ],
)
def test_validation_flags_are_checked_when_loaders_are_built(changes, error, match):
    # Two validation sets, evaluated separately in full unless a case changes it.
    args = budget_args(**{'full_validation': True, 'multiple_validation_sets': True, **changes})
    provider = lambda _: (None, [range(4), range(4)], None)
    provider.is_distributed = True
    build = load_loader_builder(args, lambda dataset, offset: dataset)
    if error is None:
        assert build(provider)[1] == [range(4), range(4)]
    else:
        with pytest.raises(error, match=match):
            build(provider)
