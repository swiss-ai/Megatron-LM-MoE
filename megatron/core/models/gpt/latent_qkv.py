# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import torch
from torch import Tensor

from megatron.core.extensions.transformer_engine import TEColumnParallelLinear
from megatron.core.transformer.module import MegatronModule


class DecoupledLatentQKV(MegatronModule):
    """Pack per-head Q, [shared rotary key, content key], V for SelfAttention.

    The input is the attention pre-norm output. SelfAttention applies per-head
    QKNorm before rotating the leading channels, including for packed sequences.
    The MoE and residual paths continue to use the complete latent width.
    """

    def __init__(
        self, input_size: int, output_size: int, *, config, kv_width: int | None = None, **kwargs
    ):
        super().__init__(config=config)
        self.rotary = config.qk_pos_emb_head_dim
        self.content = (input_size if kv_width is None else kv_width) - self.rotary
        self.head_dim = config.kv_channels
        heads = config.num_attention_heads
        self.local_heads = heads // config.tensor_model_parallel_size
        if output_size != 3 * heads * self.head_dim:
            raise ValueError("Decoupled latent QKV needs equal Q, K and V projection widths.")

        def project(width, channels):
            return TEColumnParallelLinear(width, heads * channels, config=config, **kwargs)

        self.q_proj = project(input_size, self.head_dim)
        self.k_proj = project(self.content, config.qk_head_dim)
        self.v_proj = project(self.content, self.head_dim)

    def forward(self, x: Tensor) -> tuple[Tensor, None]:
        """Return the interleaved QKV layout expected by ordinary self-attention."""
        # Keep the original rotary slice fixed. Only Q reads the intervening
        # channels directly, and the residual and MoE still see the entire state.
        content = x[..., : self.content].contiguous()
        position = x[..., -self.rotary :]
        shape = (*x.shape[:-1], self.local_heads, -1)
        q = self.q_proj(x)[0].view(shape)
        k = self.k_proj(content)[0].view(shape)
        v = self.v_proj(content)[0].view(shape)
        shared = position.unsqueeze(-2).expand(*position.shape[:-1], self.local_heads, -1)
        return torch.cat((q, shared, k, v), dim=-1).flatten(-2), None

    def backward_dw(self):
        """Compute deferred projection weight gradients."""
        for layer in (self.q_proj, self.k_proj, self.v_proj):
            layer.backward_dw()
