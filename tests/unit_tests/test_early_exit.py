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
