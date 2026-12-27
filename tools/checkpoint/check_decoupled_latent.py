# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU reference check for 3B latent QKNorm and compressed single-query decoding.

Run from the repo root with python -m tools.checkpoint.check_decoupled_latent.
Uses PyTorch linears in place of TE and exercises the real QKV packing code.
"""

import importlib.util
import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from megatron.core.transformer import MLATransformerConfig


# Loading the GPT package would import Triton-only expert kernels on CPU.
source = Path(__file__).resolve().parents[2] / "megatron/core/models/gpt/latent_qkv.py"
spec = importlib.util.spec_from_file_location("latent_qkv", source)
latent_qkv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(latent_qkv)


class Linear(nn.Linear):
    def __init__(self, inputs, outputs, **kwargs):
        super().__init__(inputs, outputs, bias=False)

    def forward(self, x):
        return super().forward(x), None


def rotate(x, angles):
    a, b = x.chunk(2, dim=-1)
    return x * angles.cos() + torch.cat((-b, a), dim=-1) * angles.sin()


def check_width(kv_width, learned_kv=False):
    torch.manual_seed(27)
    width = kv_width or 512
    d = width - 64
    cfg = MLATransformerConfig(
        num_layers=12, hidden_size=512, num_attention_heads=8, kv_channels=128,
        qk_head_dim=64, qk_pos_emb_head_dim=64, v_head_dim=128,
        multi_latent_attention=False, add_bias_linear=False, qk_layernorm=True,
    )
    with patch.object(latent_qkv, "TEColumnParallelLinear", Linear):
        module = latent_qkv.DecoupledLatentQKV(
            512, 3072, config=cfg, kv_width=kv_width, learned_kv=learned_kv
        ).double()
    assert sum(p.numel() for p in module.parameters()) == 512 * 1024 + d * 1536 + (512 * width if learned_kv else 0)
    x = torch.randn(37, 1, 512, dtype=torch.float64, requires_grad=True)
    packed, _ = module(x)
    q, k, v = packed.view(37, 8, 384).chunk(3, -1)
    kv = x[:, 0] @ module.kv_down_proj.weight.T if learned_kv else x[:, 0]
    content, pos = kv[:, :d], kv[:, -64:]
    wk = module.k_proj.weight.view(8, 64, d)
    wv = module.v_proj.weight.view(8, 128, d)
    if width < 512:
        with torch.no_grad():
            changed = x.clone()
            changed[..., d:-64] += 1
            q2, k2, v2 = module(changed)[0].view(37, 8, 384).chunk(3, -1)
            assert not torch.equal(q, q2)
            if learned_kv:
                assert not torch.equal(k, k2) and not torch.equal(v, v2)
            else:
                torch.testing.assert_close(k, k2)
                torch.testing.assert_close(v, v2)
    torch.testing.assert_close(k[..., :64], pos[:, None].expand(-1, 8, -1))
    torch.testing.assert_close(q.flatten(1), x[:, 0] @ module.q_proj.weight.T)
    torch.testing.assert_close(k[..., 64:], torch.einsum("td,hcd->thc", content, wk))
    torch.testing.assert_close(v, torch.einsum("td,hvd->thv", content, wv))
    eps = 1e-5
    angles = torch.randn(37, 32, dtype=x.dtype).repeat(1, 2)
    q_gain, k_gain = torch.rand(2, 128, dtype=x.dtype) + 0.5

    def normalize_rotate(t, gain):
        t = t * torch.rsqrt(t.square().mean(-1, keepdim=True) + eps) * gain
        return torch.cat((rotate(t[..., :64], angles[:, None]), t[..., 64:]), -1)

    query = normalize_rotate(q, q_gain)[-1]
    keys = normalize_rotate(k, k_gain)
    scores = torch.einsum("hd,thd->ht", query, keys) / math.sqrt(128)
    expected = torch.einsum("ht,thv->hv", scores.softmax(-1), v)
    expected.square().sum().backward()
    for tensor in (x, *module.parameters()):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0

    with torch.no_grad():
        # Store the unrotated position slice when recomputing the denominator.
        # With cached scales, apply the shared gain BEFORE rotation at append time.
        inv = torch.rsqrt(k.square().mean(-1) + eps)
        rotated = rotate(pos * k_gain[:64], angles)
        for save_scale in (False, True):
            parts = (content, rotated, inv) if save_scale else (content, pos)
            cache = torch.cat(parts, -1)
            assert cache.shape[-1] == width + (8 if save_scale else 0)
            c, r = cache[:, :d], cache[:, d:width]
            if save_scale:
                scale = cache[:, width:]
            else:
                kc = torch.einsum("td,hcd->thc", c, wk)
                norm2 = kc.square().sum(-1) + r.square().sum(-1, keepdim=True)
                scale = torch.rsqrt(norm2 / 128 + eps)
                r = rotate(r * k_gain[:64], angles)
            qc = torch.einsum("hc,hcd->hd", query[:, 64:] * k_gain[64:], wk)
            logits = (qc @ c.T + query[:, :64] @ r.T) * scale.T / math.sqrt(128)
            result = torch.einsum("hd,hvd->hv", logits.softmax(-1) @ c, wv)
            torch.testing.assert_close(result, expected, rtol=1e-10, atol=1e-10)
            print(f"PASS: learned_kv={learned_kv}, {cache.shape[-1]} scalars/token, cached scales={save_scale}")


if __name__ == "__main__":
    check_width(None)
    check_width(256)
    check_width(504, learned_kv=True)
