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
        self, input_size: int, output_size: int, *, config,
        kv_width: int | None = None, learned_kv: bool = False, **kwargs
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
        self.kv_down_proj = None
        if learned_kv:
            if kv_width is None or config.tensor_model_parallel_size != 1:
                raise ValueError("Learned latent KV requires an explicit KV width and TP=1.")
            self.kv_down_proj = TEColumnParallelLinear(input_size, kv_width, config=config, **kwargs)
        self.k_proj = project(self.content, config.qk_head_dim)
        self.v_proj = project(self.content, self.head_dim)

    def forward(self, x: Tensor) -> tuple[Tensor, None]:
        """Return the interleaved QKV layout expected by ordinary self-attention."""
        # Only KV is compressed. Q and the latent residual retain the full input.
        kv = x if self.kv_down_proj is None else self.kv_down_proj(x)[0]
        content = kv[..., : self.content].contiguous()
        position = kv[..., -self.rotary :]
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
        if self.kv_down_proj is not None:
            self.kv_down_proj.backward_dw()
