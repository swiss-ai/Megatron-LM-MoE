# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import math
from dataclasses import replace

from torch import Tensor, no_grad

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
            mla_loop_start_layer=0,
            mla_loop_end_layer=0,
            mla_loop_gated_passes=False,
            shared_latent_block=False,
            shared_latent_block_shared_expert_widths=None,
            shared_latent_block_loop_separate_projections=False,
            shared_latent_block_inner_residual_gate=False,
            moe_shared_expert_intermediate_size=(
                config.moe_shared_expert_intermediate_size
                if shared_expert_intermediate_size is None
                else shared_expert_intermediate_size
            ),
            residual_output_scaling=False,
            residual_gate=config.residual_gate or config.shared_latent_block_inner_residual_gate,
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

        def build_projection(input_size, output_size, init_method):
            return TELinear(
                input_size,
                output_size,
                parallel_mode="duplicated",
                config=config,
                init_method=init_method,
                bias=config.add_bias_linear,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
            )

        self.block_linear_fc1 = build_projection(config.hidden_size, latent_size, config.init_method)
        self.block_linear_fc2 = build_projection(
            latent_size, config.hidden_size, config.output_layer_init_method
        )
        self.block_linear_fc1_second_pass = None
        self.block_linear_fc2_second_pass = None
        if (
            config.shared_latent_block_loop_separate_projections
            and config.mla_loop_start_layer <= self.layer_number <= config.mla_loop_end_layer
        ):
            # The second pair owns separate parameters but draws no initialization RNG.
            self.block_linear_fc1_second_pass = build_projection(
                config.hidden_size, latent_size, lambda weight: None
            )
            self.block_linear_fc2_second_pass = build_projection(
                latent_size, config.hidden_size, lambda weight: None
            )
            if config.perform_initialization:
                with no_grad():
                    for original, copy in (
                        (self.block_linear_fc1, self.block_linear_fc1_second_pass),
                        (self.block_linear_fc2, self.block_linear_fc2_second_pass),
                    ):
                        copy.weight.copy_(original.weight)
                        if config.add_bias_linear:
                            copy.bias.copy_(original.bias)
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
        self, hidden_states: Tensor, attention_mask: Tensor | None = None,
        *, use_second_pass_projections: bool = False, **kwargs
    ) -> tuple[Tensor, Tensor | None]:
        """Run the two latent residuals, then add the full-width block residual."""
        if kwargs.get("inference_context") is not None or kwargs.get("inference_params") is not None:
            raise ValueError("shared_latent_block does not support inference with a KV cache.")

        down_projection = self.block_linear_fc1
        up_projection = self.block_linear_fc2
        if use_second_pass_projections:
            down_projection = self.block_linear_fc1_second_pass
            up_projection = self.block_linear_fc2_second_pass
            assert down_projection is not None and up_projection is not None

        block_input = hidden_states
        if not self.latent_block_norms:
            block_input = self.block_input_layernorm(block_input)
        latent, _ = down_projection(block_input)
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
        write, _ = up_projection(latent)
        if not self.latent_block_norms:
            write = self.block_output_layernorm(write)
        return hidden_states + write * self.block_output_scale, context
