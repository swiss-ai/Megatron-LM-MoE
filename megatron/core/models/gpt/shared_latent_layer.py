# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import math
from dataclasses import replace

from torch import Tensor

from megatron.core.extensions.transformer_engine import TELinear, TENorm
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules


class NestedMoETransformerLayer(TransformerLayer):
    """Full-width residual controls that preserve the original LatentMoE inside the layer."""

    def __init__(self, config: TransformerConfig, submodules: TransformerLayerSubmodules, **kwargs):
        super().__init__(config=config, submodules=submodules, **kwargs)
        self.mode = config.nested_moe_residual
        self.outer_scale = None
        if config.residual_scale_placement in ("outer", "outer-sqrt-l"):
            # Move the multiplier off both inner writes. Dense layers never enter this class.
            self.outer_scale = (
                1.0 / math.sqrt(config.num_layers)
                if config.residual_scale_placement == "outer-sqrt-l"
                else self.residual_output_scale
            )
            self.residual_output_scale = None
        width = config.hidden_size
        if self.mode != "plain":
            self.block_input_layernorm = TENorm(config, width, config.layernorm_epsilon)
            self.block_output_layernorm = TENorm(config, width, config.layernorm_epsilon)
        if self.mode == "projected":
            options = dict(
                parallel_mode="duplicated",
                config=config,
                bias=False,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
            )
            self.block_linear_fc1 = TELinear(width, width, init_method=config.init_method, **options)
            self.block_linear_fc2 = TELinear(
                width, width, init_method=config.output_layer_init_method, **options
            )

    def forward(
        self, hidden_states: Tensor, attention_mask: Tensor | None = None, **kwargs
    ) -> tuple[Tensor, Tensor | None]:
        """Write the full inner state, or just its change for the update control."""
        inner = hidden_states
        if self.mode == "projected":
            inner, _ = self.block_linear_fc1(inner)
        if self.mode != "plain":
            inner = self.block_input_layernorm(inner)
        write, context = super().forward(inner, attention_mask=attention_mask, **kwargs)
        if self.mode == "update":
            write = write - inner
        if self.mode != "plain":
            write = self.block_output_layernorm(write)
        if self.mode == "projected":
            write, _ = self.block_linear_fc2(write)
        if self.outer_scale is not None:
            write = self.outer_scale * write
        return hidden_states + write, context


class SharedLatentTransformerLayer(TransformerLayer):
    """Sandwich-normalized attention and MoE inside a shared bottleneck residual."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerLayerSubmodules,
        shared_expert_intermediate_size: int | None = None,
        block_entry: bool = True,
        block_exit: bool = True,
        **kwargs,
    ):
        latent_size = config.moe_latent_size
        # Preserve the outer attention geometry on the narrower residual stream.
        attention_overrides = {}
        if config.multi_latent_attention:
            attention_overrides = {
                "kv_channels": config.qk_head_dim + config.qk_pos_emb_head_dim,
                "num_query_groups": config.shared_latent_block_num_query_groups
                or config.num_attention_heads,
                "cache_mla_latents": False,
            }
        latent_config = replace(
            config,
            hidden_size=latent_size,
            multi_latent_attention=False,
            moe_latent_size=None,
            shared_latent_block=False,
            shared_latent_block_pair_layers=False,
            shared_latent_block_num_query_groups=None,
            shared_latent_block_decoupled_rope=False,
            shared_latent_block_kv_width=None,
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
        self.block_exit = block_exit
        norm_config = latent_config if self.latent_block_norms else config
        self.block_linear_fc1 = None
        if block_entry:
            self.block_input_layernorm = TENorm(
                norm_config, norm_config.hidden_size, norm_config.layernorm_epsilon
            )
        if block_exit:
            self.block_output_layernorm = TENorm(
                norm_config, norm_config.hidden_size, norm_config.layernorm_epsilon
            )
        if block_entry:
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
        if block_exit:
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
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        *,
        block_residual: Tensor | None = None,
        **kwargs,
    ) -> tuple[Tensor, Tensor | None]:
        """Run attention and MoE, projecting out only at the end of the block."""
        if kwargs.get("inference_context") is not None or kwargs.get("inference_params") is not None:
            raise ValueError("shared_latent_block does not support inference with a KV cache.")

        if self.block_linear_fc1 is None:
            if block_residual is None:
                raise ValueError("The second layer of a shared latent pair needs its block residual.")
            latent = hidden_states
        else:
            block_residual = hidden_states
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
        if not self.block_exit:
            return latent, context
        if latent_input is not None and self.subtract_input == "before-exit-norm":
            latent = latent - latent_input
        if self.latent_block_norms:
            latent = self.block_output_layernorm(latent)
        if latent_input is not None and self.subtract_input == "before-up":
            latent = latent - latent_input
        write, _ = self.block_linear_fc2(latent)
        if not self.latent_block_norms:
            write = self.block_output_layernorm(write)
        return block_residual + write * self.block_output_scale, context
