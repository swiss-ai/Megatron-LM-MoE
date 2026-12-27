# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MDDecoupling batched step (batched_step_size > 1) against the per-matrix step, on a small copy of
the matrices one rank of a latent-MoE model holds, with the md_decoupling recipe's optimizer
settings."""

import pytest
import torch

from megatron.core.optimizer import HAVE_EO_V03
from megatron.core.optimizer import md_decoupling
from megatron.core.optimizer.md_decoupling import MDDecoupling
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_EO_V03,
    reason="CUDA and emerging_optimizers >= 0.3.0 (batched Newton-Schulz) are required",
)

HIDDEN, LATENT, EXPERT, EXPERTS, LAYERS = 32, 16, 24, 6, 2


@pytest.fixture(scope="module", autouse=True)
def process_groups():
    Utils.initialize_model_parallel(1, 1)
    yield
    Utils.destroy_model_parallel()


def _make_params():
    gen = torch.Generator(device="cuda").manual_seed(0)
    col = dict(partition_dim=0, tensor_model_parallel=True)
    row = dict(partition_dim=1, tensor_model_parallel=True, is_out_proj=True)
    spec = [  # (shape, attributes, count)
        ((2 * EXPERT, LATENT), dict(col, glu_split_dim=0, expert_tp=True), EXPERTS * LAYERS),
        ((LATENT, EXPERT), dict(row, expert_tp=True), EXPERTS * LAYERS),
        ((2 * EXPERT, HIDDEN), dict(col, glu_split_dim=0), LAYERS),  # shared experts
        ((HIDDEN, EXPERT), dict(row), LAYERS),
        ((LATENT, HIDDEN), dict(partition_dim=0, tensor_model_parallel=False), LAYERS),
        ((HIDDEN, LATENT), dict(partition_dim=0, tensor_model_parallel=False), LAYERS),
        ((8, HIDDEN), dict(is_router=True), LAYERS),  # routers: per-matrix path
        ((4 * HIDDEN, HIDDEN), dict(col, glu_split_dim=0), 1),  # alone in its shape
    ]
    params = []
    for shape, attrs, count in spec:
        for _ in range(count):
            p = torch.nn.Parameter(
                torch.randn(*shape, device="cuda", generator=gen) / shape[1] ** 0.5
            )
            p.__dict__.update(attrs)
            params.append(p)
    return params


def _clone_params(params):
    out = [torch.nn.Parameter(p.detach().clone()) for p in params]
    for p, q in zip(params, out):
        q.__dict__.update(p.__dict__)
    return out


def _make_optimizer(params, batched, **overrides):
    kwargs = dict(
        hypersphere_mode="row",
        hypersphere_embedding_mode="row",
        hypersphere_router_mode="row",
        hypersphere_radius_mode="fan_in",
        hidden_size=HIDDEN,
        use_orthogonal_updates=True,
        momentum_beta=0.95,
        use_nesterov=True,
        split_fc1=True,
        fp32_matmul_prec="medium",
        coefficient_type="polar_express",
        num_ns_steps=5,
        scale_mode="shape_up",
        router_scale_mode="none",
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        tp_mode="duplicated",
        hypersphere_gains_mode="rowcol",
        hypersphere_gains_mode_router="rowcol",
        hypersphere_gains_mode_embedding="none",
        gains_lr=1e-3,
        gain_parametrization="softplus",
    )
    kwargs.update(overrides)
    kwargs["batched_step_size"] = 256 if batched else 1
    opt = MDDecoupling([{"params": params, "lr": 1e-2, "max_lr": 1e-2, "min_lr": 1e-3}], **kwargs)
    return opt


def _plan(opt, params):
    for p in params:
        p.grad = torch.zeros_like(p)
        opt._maybe_init_gain_state(p)
    return opt._batch_plan(opt.param_groups[0], params)


def _rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _step_both(per_matrix, batched, params_a, params_b, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for p, q in zip(params_a, params_b):
        p.grad = torch.randn(p.shape, device="cuda", generator=gen) * 1e-3
        q.grad = p.grad.clone()
    per_matrix.step()
    batched.step()


def test_batch_plan():
    """Stacks of same-shaped matrices sharing md_rowcol_gain_pull_coeff; routers, a matrix alone
    in its shape, and matrices with per-axis gain pull keep the per-matrix path."""
    params = _make_params()
    experts_fc2 = [p for p in params if tuple(p.shape) == (LATENT, EXPERT)]
    for p in experts_fc2[:3]:
        p.md_rowcol_gain_pull_coeff = 0.1
    experts_fc2[3].md_col_gain_pull_coeff = 0.1
    experts_fc2[4].md_row_gain_pull_coeff = 0.1
    batches = _plan(_make_optimizer(params, batched=True), params)
    n = EXPERTS * LAYERS
    assert sorted(len(b) for b in batches) == sorted([n, n - 5, 3] + [LAYERS] * 4)
    for batch in batches:
        assert len({(tuple(p.shape), getattr(p, "glu_split_dim", None),
                     float(getattr(p, "md_rowcol_gain_pull_coeff", 0.0))) for p in batch}) == 1
    assert sum(len(b) for b in batches) == len(params) - LAYERS - 1 - 2


def test_batched_step_matches_per_matrix_step():
    base = _make_params()
    params_a, params_b = _clone_params(base), _clone_params(base)
    per_matrix = _make_optimizer(params_a, batched=False)
    batched = _make_optimizer(params_b, batched=True)
    for step in range(3):
        _step_both(per_matrix, batched, params_a, params_b, seed=100 + step)
        for p, q in zip(params_a, params_b):
            sa, sb = per_matrix.state[p], batched.state[q]
            assert sa.keys() == sb.keys()
            # momentum: elementwise, identical; parameters and gains: up to GEMM rounding
            torch.testing.assert_close(sb["exp_avg"], sa["exp_avg"], rtol=1e-6, atol=0.0)
            assert _rel(q, p) < 2e-3, (step, tuple(p.shape))
            for name in ("row_gain", "col_gain"):
                if name in sa:
                    assert _rel(sb[name], sa[name]) < 2e-3, (step, name, tuple(p.shape))


@pytest.mark.parametrize("gain_parametrization", ["softplus", "direct"])
@pytest.mark.parametrize("gains_weight_decay", [0.0, 2.0])
def test_batched_step_with_rowcol_gain_pull_matches_per_matrix_step(
    gain_parametrization, gains_weight_decay
):
    base = _make_params()
    for p in base:
        if getattr(p, "expert_tp", False):
            p.md_rowcol_gain_pull_coeff = 5.0
    params_a, params_b = _clone_params(base), _clone_params(base)
    overrides = dict(
        gain_parametrization=gain_parametrization,
        gains_weight_decay=gains_weight_decay,
        gains_lr=1e-2,
        gains_no_clamp_min=(gain_parametrization == "direct"),
        attention_in_gain_pull_target=2.0,
    )
    per_matrix = _make_optimizer(params_a, batched=False, **overrides)
    batched = _make_optimizer(params_b, batched=True, **overrides)
    batches = _plan(batched, params_b)
    batched_ids = {id(p) for b in batches for p in b}
    pulled_ids = {id(p) for p in params_b if getattr(p, "md_rowcol_gain_pull_coeff", 0.0)}
    assert pulled_ids and pulled_ids.issubset(batched_ids)

    # Seed negative gains under "direct" so the sign-preserving pull (wd_target_signed=True)
    # is exercised in both directions, and keep the stored effective weight consistent.
    for opt, params in ((per_matrix, params_a), (batched, params_b)):
        for p in params:
            opt._maybe_init_gain_state(p)
            if gain_parametrization == "direct" and getattr(p, "md_rowcol_gain_pull_coeff", 0.0):
                st = opt.state[p]
                half_r, half_c = p.size(0) // 2, p.size(1) // 2
                with torch.no_grad():
                    st["row_gain"][:half_r].neg_()
                    st["col_gain"][:half_c].neg_()
                    p[:half_r].neg_()
                    p[:, :half_c].neg_()

    init_gains = {
        id(q): (batched.state[q]["row_gain"].clone(), batched.state[q]["col_gain"].clone())
        for q in params_b
        if id(q) in pulled_ids
    }

    for step in range(3):
        _step_both(per_matrix, batched, params_a, params_b, seed=200 + step)
        for p, q in zip(params_a, params_b):
            sa, sb = per_matrix.state[p], batched.state[q]
            assert sa.keys() == sb.keys()
            torch.testing.assert_close(sb["exp_avg"], sa["exp_avg"], rtol=1e-5, atol=1e-8)
            assert _rel(q, p) < 2e-3, (step, gain_parametrization, gains_weight_decay, tuple(p.shape))
            for name in ("row_gain", "col_gain", "row_gain_m", "row_gain_v", "col_gain_m", "col_gain_v"):
                if name in sa:
                    assert _rel(sb[name], sa[name]) < 2e-3, (step, name, tuple(p.shape))

    # Confirm the pull materially moved the batched gains (far above the 2e-3 parity tolerance).
    for q in params_b:
        if id(q) in pulled_ids:
            r0, c0 = init_gains[id(q)]
            assert _rel(batched.state[q]["row_gain"], r0) > 0.05
            assert _rel(batched.state[q]["col_gain"], c0) > 0.05


def test_unsupported_configuration_keeps_the_per_matrix_path():
    """Without row/column gains nothing is batched, and the step equals the per-matrix step."""
    base = _make_params()
    params_a, params_b = _clone_params(base), _clone_params(base)
    overrides = dict(hypersphere_gains_mode="none", hypersphere_gains_mode_router="none")
    per_matrix = _make_optimizer(params_a, batched=False, **overrides)
    batched = _make_optimizer(params_b, batched=True, **overrides)
    assert not _plan(batched, params_b)
    _step_both(per_matrix, batched, params_a, params_b, seed=7)
    for p, q in zip(params_a, params_b):
        torch.testing.assert_close(q, p, rtol=0.0, atol=0.0)


def test_older_emerging_optimizers_rejects_the_batched_step(monkeypatch):
    """An emerging_optimizers without batched Newton-Schulz stops the run instead of falling back."""
    monkeypatch.setattr(md_decoupling, "HAVE_EO_V03", False)
    with pytest.raises(ValueError, match="emerging-optimizers >= 0.3.0"):
        _make_optimizer(_make_params(), batched=True)
    _make_optimizer(_make_params(), batched=False)
