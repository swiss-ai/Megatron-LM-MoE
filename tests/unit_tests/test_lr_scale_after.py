"""--lr-scale-after-factor / --lr-scale-after-samples: a one-time multiplier on every group's LR."""

import pytest
import torch

from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler


class _Opt:
    def __init__(self):
        self.param_groups = [{'lr': 0.0, 'max_lr': 1.0, 'min_lr': 0.1}, {'lr': 0.0, 'max_lr': 4.0, 'min_lr': 0.4}]


def _sched(factor=None, after=None):
    return OptimizerParamScheduler(
        _Opt(), init_lr=0.0, max_lr=1.0, min_lr=0.1, lr_warmup_steps=0, lr_decay_steps=1000,
        lr_decay_style='linear', start_wd=0.0, end_wd=0.0, wd_incr_steps=1000, wd_incr_style='constant',
        lr_scale_after_factor=factor, lr_scale_after_steps=after,
    )


def test_scale_applies_to_every_group_only_after_the_switch():
    plain, scaled = _sched(), _sched(2 ** -0.5, 450)
    for _ in range(10):
        plain.step(100); scaled.step(100)
        f = 2 ** -0.5 if plain.num_steps > 450 else 1.0
        for gp, gs in zip(plain.optimizer.param_groups, scaled.optimizer.param_groups):
            assert gs['lr'] == pytest.approx(gp['lr'] * f)


def test_switch_is_strictly_after_the_sample_count():
    s = _sched(0.5, 400)
    s.step(400)
    assert s.optimizer.param_groups[0]['lr'] == pytest.approx(s.get_lr(s.optimizer.param_groups[0]))
    s.step(1)
    assert s.optimizer.param_groups[0]['lr'] == pytest.approx(0.5 * s.get_lr(s.optimizer.param_groups[0]))


def test_factor_and_samples_go_together():
    with pytest.raises(AssertionError):
        _sched(0.5, None)


def test_arguments_exist_with_none_defaults():
    from megatron.training.config.training_config import SchedulerConfig
    import dataclasses
    fields = {f.name: f.default for f in dataclasses.fields(SchedulerConfig)}
    assert fields['lr_scale_after_factor'] is None and fields['lr_scale_after_samples'] is None
