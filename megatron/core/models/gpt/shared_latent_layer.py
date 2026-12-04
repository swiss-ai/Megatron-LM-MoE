# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import math
from dataclasses import replace

from torch import Tensor

from megatron.core.extensions.transformer_engine import TELinear, TENorm
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules


class SharedLatentTransformerLayer(TransformerLayer):
    """Sandwich-normalized attention and MoE inside a shared bottleneck residual."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerLayerSubmodules,
        shared_expert_intermediate_size: int | None = None,
        **kwargs,
    ):
        latent_size = config.moe_latent_size
        # Preserve the outer attention geometry on the narrower residual stream.
        attention_overrides = {}
        if config.multi_latent_attention:
            attention_overrides = {
                "kv_channels": config.qk_head_dim + config.qk_pos_emb_head_dim,
                "cache_mla_latents": False,
            }
        latent_config = replace(
            config,
            hidden_size=latent_size,
            multi_latent_attention=False,
            moe_latent_size=None,
            shared_latent_block=False,
            shared_latent_block_shared_expert_widths=None,
            moe_shared_expert_intermediate_size=(
                config.moe_shared_expert_intermediate_size
                if shared_expert_intermediate_size is None
                else shared_expert_intermediate_size
            ),
            residual_output_scaling=False,
            **attention_overrides,
        )
        super().__init__(config=latent_config, submodules=submodules, **kwargs)

        self.latent_block_norms = config.shared_latent_block_norm_position == "latent"
        self.subtract_input = config.shared_latent_block_subtract_input
        norm_config = latent_config if self.latent_block_norms else config
        self.block_input_layernorm = TENorm(
            norm_config, norm_config.hidden_size, norm_config.layernorm_epsilon
        )
        self.block_output_layernorm = TENorm(
            norm_config, norm_config.hidden_size, norm_config.layernorm_epsilon
        )
        self.block_linear_fc1 = TELinear(
            config.hidden_size,
            latent_size,
            parallel_mode="duplicated",
            config=config,
            init_method=config.init_method,
            bias=config.add_bias_linear,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
        )
        self.block_linear_fc2 = TELinear(
            latent_size,
            config.hidden_size,
            parallel_mode="duplicated",
            config=config,
            init_method=config.output_layer_init_method,
            bias=config.add_bias_linear,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
        )
        # GQA gets the model's RoPE tensor. MLA owns RoPE, so its inner block makes one.
        self.block_rotary = None
        if config.multi_latent_attention:
            self.block_rotary = RotaryEmbedding(
                config.qk_pos_emb_head_dim,
                rotary_percent=config.rotary_percent,
                rotary_base=config.rotary_base,
                use_cpu_initialization=config.use_cpu_initialization,
                cp_group=self.pg_collection.cp,
            )
        self.block_output_scale = (
            1.0 / math.sqrt(2 * config.num_layers) if config.residual_output_scaling else 1.0
        )

    def forward(
        self, hidden_states: Tensor, attention_mask: Tensor | None = None, **kwargs
    ) -> tuple[Tensor, Tensor | None]:
        """Run the two latent residuals, then add the full-width block residual."""
        if kwargs.get("inference_context") is not None or kwargs.get("inference_params") is not None:
            raise ValueError("shared_latent_block does not support inference with a KV cache.")

        block_input = hidden_states
        if not self.latent_block_norms:
            block_input = self.block_input_layernorm(block_input)
        latent, _ = self.block_linear_fc1(block_input)
        if self.latent_block_norms:
            latent = self.block_input_layernorm(latent)
        latent_input = latent if self.subtract_input != "none" else None
        if self.block_rotary is not None:
            packed = kwargs.get("packed_seq_params")
            rotary_seq_len = self.block_rotary.get_rotary_seq_len(
                None, None, latent, self.config, packed
            )
            kwargs["rotary_pos_emb"] = self.block_rotary(
                rotary_seq_len, packed_seq=packed is not None and packed.qkv_format == "thd"
            )
        latent, context = super().forward(latent, attention_mask=attention_mask, **kwargs)
        if latent_input is not None and self.subtract_input == "before-exit-norm":
            latent = latent - latent_input
        if self.latent_block_norms:
            latent = self.block_output_layernorm(latent)
        if latent_input is not None and self.subtract_input == "before-up":
            latent = latent - latent_input
        write, _ = self.block_linear_fc2(latent)
        if not self.latent_block_norms:
            write = self.block_output_layernorm(write)
        return hidden_states + write * self.block_output_scale, context
