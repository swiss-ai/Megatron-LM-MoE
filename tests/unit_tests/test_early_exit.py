"""Tests for --early-exit-layer: the aux-loss gradient equals that of loss + coeff * loss_early."""

import types

import torch

from megatron.core.transformer.early_exit import EarlyExitLossAutoScaler, apply_early_exit_loss
from megatron.core.transformer.transformer_config import TransformerConfig


def _setup(seed=0):
    g = torch.Generator().manual_seed(seed)
    S, B, H, V = 6, 2, 8, 11
    head = torch.randn(V, H, generator=g, dtype=torch.float64, requires_grad=True)
    trunk = torch.randn(H, H, generator=g, dtype=torch.float64, requires_grad=True)
    x = torch.randn(S, B, H, generator=g, dtype=torch.float64)
    labels = torch.randint(0, V, (B, S), generator=g)
    mask = (torch.rand(B, S, generator=g) > 0.3).double()
    return head, trunk, x, labels, mask


def _lm_loss(labels, logits):  # logits [S, B, V] -> per-token loss [B, S]
    return torch.nn.functional.cross_entropy(logits.permute(1, 2, 0), labels, reduction='none')


def _rms(x):
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def _forward(head, trunk, x):
    early = torch.tanh(x @ trunk)                 # the tapped layer's output
    final = torch.tanh(early @ trunk.T)            # later layers
    return _rms(early) * 0.7, _rms(final)          # early norm (own gain) and final norm


def test_gradient_matches_explicit_combined_loss():
    coeff = 0.1
    cfg = types.SimpleNamespace(early_exit_loss_coeff=coeff, calculate_per_token_loss=False)
    head, trunk, x, labels, mask = _setup()
    out_layer = lambda h, weight=None, runtime_gather_output=None: (h @ head.T, None)

    # reference: explicit mean losses
    early, final = _forward(head, trunk, x)
    ref = ((_lm_loss(labels, final @ head.T) * mask).sum() + coeff * (_lm_loss(labels, early @ head.T) * mask).sum()) / mask.sum()
    g_ref = torch.autograd.grad(ref, [head, trunk])

    # under test: main loss only, aux attached through the autoscaler
    EarlyExitLossAutoScaler.set_loss_scale(torch.tensor(1.0, dtype=torch.float64))
    early, final = _forward(head, trunk, x)
    final = apply_early_exit_loss(final, early, labels, mask, output_layer=out_layer, output_weight=None,
                                  runtime_gather_output=None, compute_language_model_loss=_lm_loss, config=cfg)
    main = (_lm_loss(labels, final @ head.T) * mask).sum() / mask.sum()
    g = torch.autograd.grad(main, [head, trunk])
    for a, b in zip(g, g_ref):
        torch.testing.assert_close(a, b)


def test_config_fields_and_defaults():
    cfg = TransformerConfig(num_layers=2, hidden_size=8, num_attention_heads=2)
    assert cfg.early_exit_layer is None and cfg.early_exit_loss_coeff == 0.1 and cfg.early_exit_init_iteration is None
    assert cfg.early_exit_layers is None and cfg.early_exit_loss_coeffs is None and cfg.early_exit_detach_head is False


class _Head:
    """Stand-in output layer: uses the supplied weight (as the real ColumnParallelLinear does)."""

    def __init__(self, weight):
        self.weight = weight

    def __call__(self, h, weight=None, runtime_gather_output=None):
        return h @ (self.weight if weight is None else weight).T, None


def test_detached_head_gets_only_the_main_gradient():
    coeff = 0.1
    cfg = types.SimpleNamespace(early_exit_loss_coeff=coeff, calculate_per_token_loss=False,
                                early_exit_detach_head=True)
    head, trunk, x, labels, mask = _setup()
    n = mask.sum()

    early, final = _forward(head, trunk, x)
    main_ref = (_lm_loss(labels, final @ head.T) * mask).sum() / n
    early_ref = (_lm_loss(labels, early @ head.detach().T) * mask).sum() / n
    g_head_ref = torch.autograd.grad(main_ref, head, retain_graph=True)[0]
    g_trunk_ref = torch.autograd.grad(main_ref + coeff * early_ref, trunk)[0]

    EarlyExitLossAutoScaler.set_loss_scale(torch.tensor(1.0, dtype=torch.float64))
    early, final = _forward(head, trunk, x)
    final = apply_early_exit_loss(final, early, labels, mask, output_layer=_Head(head), output_weight=None,
                                  runtime_gather_output=None, compute_language_model_loss=_lm_loss, config=cfg)
    main = (_lm_loss(labels, final @ head.T) * mask).sum() / n
    g_head, g_trunk = torch.autograd.grad(main, [head, trunk])
    torch.testing.assert_close(g_head, g_head_ref)
    torch.testing.assert_close(g_trunk, g_trunk_ref)


def test_several_exits_add_their_weighted_gradients():
    from megatron.core.transformer.early_exit import exit_specs

    cfg = types.SimpleNamespace(early_exit_layers="6,2", early_exit_loss_coeffs="0.2,0.05",
                                early_exit_loss_coeff=0.1, calculate_per_token_loss=False)
    assert exit_specs(cfg) == [(2, 0.05), (6, 0.2)]
    assert exit_specs(types.SimpleNamespace(early_exit_layers="2,4", early_exit_loss_coeffs=None,
                                            early_exit_loss_coeff=0.1)) == [(2, 0.1), (4, 0.1)]
    assert exit_specs(types.SimpleNamespace(early_exit_layers=None, early_exit_layer=3,
                                            early_exit_loss_coeff=0.1)) == [(3, 0.1)]

    head, trunk, x, labels, mask = _setup()
    n = mask.sum()
    ce = lambda h: (_lm_loss(labels, h @ head.T) * mask).sum() / n

    def fwd():
        e1 = torch.tanh(x @ trunk)
        e2 = torch.tanh(e1 @ trunk.T)
        return _rms(e1) * 0.7, _rms(e2) * 1.3, _rms(torch.tanh(e2 @ trunk))

    e1, e2, final = fwd()
    g_ref = torch.autograd.grad(ce(final) + 0.05 * ce(e1) + 0.2 * ce(e2), [head, trunk])

    EarlyExitLossAutoScaler.set_loss_scale(torch.tensor(1.0, dtype=torch.float64))
    e1, e2, final = fwd()
    for (layer, c), early in zip(exit_specs(cfg), [e1, e2]):
        final = apply_early_exit_loss(final, early, labels, mask, output_layer=_Head(head), output_weight=None,
                                      runtime_gather_output=None, compute_language_model_loss=_lm_loss,
                                      config=cfg, coeff=c, layer_number=layer)
    g = torch.autograd.grad(ce(final), [head, trunk])
    for a, b in zip(g, g_ref):
        torch.testing.assert_close(a, b)


def test_shared_norm_readout_is_detached_from_the_final_norm():
    from megatron.core.transformer.transformer_block import _detached

    norm = torch.nn.LayerNorm(8, dtype=torch.float64)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    y = _detached(norm)(x)
    torch.testing.assert_close(y, norm(x))                 # same forward as the final norm
    y.pow(2).sum().backward()
    assert norm.weight.grad is None and norm.bias.grad is None   # no gradient into its parameters
    assert x.grad is not None and x.grad.abs().sum() > 0         # but it flows into the stream
    assert _detached(None) is None


def test_recompute_gives_the_same_gradients():
    def grads(recompute, detach):
        cfg = types.SimpleNamespace(early_exit_layers="1,2", early_exit_loss_coeffs="0.05,0.1",
                                    early_exit_loss_coeff=0.1, calculate_per_token_loss=False,
                                    early_exit_detach_head=detach, early_exit_recompute=recompute)
        head, trunk, x, labels, mask = _setup()
        e1 = torch.tanh(x @ trunk)
        e2 = torch.tanh(e1 @ trunk.T)
        final = _rms(torch.tanh(e2 @ trunk))
        EarlyExitLossAutoScaler.set_loss_scale(torch.tensor(1.0, dtype=torch.float64))
        for c, early in [(0.05, _rms(e1)), (0.1, _rms(e2) * 1.3)]:
            final = apply_early_exit_loss(final, early, labels, mask, output_layer=_Head(head), output_weight=None,
                                          runtime_gather_output=None, compute_language_model_loss=_lm_loss,
                                          config=cfg, coeff=c, layer_number=1)
        main = (_lm_loss(labels, final @ head.T) * mask).sum() / mask.sum()
        return torch.autograd.grad(main, [head, trunk])

    for detach in (False, True):
        for a, b in zip(grads(True, detach), grads(False, detach)):
            torch.testing.assert_close(a, b)


def test_recompute_is_on_by_default():
    cfg = TransformerConfig(num_layers=2, hidden_size=8, num_attention_heads=2)
    assert cfg.early_exit_recompute is True
