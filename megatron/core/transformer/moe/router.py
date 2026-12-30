# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
from abc import ABC, abstractmethod
from typing import Optional, Union

import torch

from megatron.core.jit import jit_fuser
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    ProcessGroupCollection,
    apply_biased_logits,
    apply_random_logits,
    apply_router_token_dropping,
    compute_qb_histogram,
    compute_routing_scores_for_aux_loss,
    dropped_token_fraction,
    get_tokens_per_expert_and_token_count,
    marin_qb_histogram_update,
    pop_routing_oob_accum,
    qb_dual_update,
    router_gating_linear,
    sinkhorn,
    switch_load_balancing_loss_func,
    topk_routing_with_score_function,
    z_loss_func,
)
from megatron.core.transformer.moe import router_input_logging
from megatron.core.transformer.moe.router_replay import RouterReplay
from megatron.core.transformer.transformer_config import TransformerConfig

# persistent MoE buffers for rerun state machine
_RERUN_ROUTER_BUFFERS = ('expert_bias', 'qb_beta')

class Router(ABC, MegatronModule):
    """Base Router class"""

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
    ) -> None:
        """
        Initialize the Router module.

        Args:
            config (TransformerConfig): Configuration object for the Transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
            is_mtp_layer (bool): Flag indicating if this router is part of an MTP layer.
        """
        super().__init__(config)
        self.config = config
        self.num_experts = self.config.num_moe_experts
        self.moe_aux_loss_func = None
        self.layer_number = None
        self.is_mtp_layer = is_mtp_layer
        self.tp_group = pg_collection.tp
        self.cp_group = pg_collection.cp
        self.tp_cp_group = pg_collection.tp_cp
        self.tp_dp_cp_group = pg_collection.tp_dp_cp
        self.ep_group = pg_collection.ep

        # Initialize the gate weights.
        # TODO: Add support for GPU initialization, which requires updating the golden values.
        self.weight = torch.nn.Parameter(
            torch.empty((self.config.num_moe_experts, self.config.hidden_size), dtype=torch.float32)
        )
        if self.config.add_bias_linear:
            self.bias = torch.nn.Parameter(
                torch.empty((self.config.num_moe_experts), dtype=torch.float32)
            )
        else:
            self.bias = None
        # If calculate per token loss, we need to scale up moe aux loss by the number of tokens.
        # So we need to know if the model is configured to calculate per token loss.
        self.calculate_per_token_loss = self.config.calculate_per_token_loss
        self.reset_parameters()

    def reset_parameters(self):
        """Reset the router parameters."""
        if self.config.perform_initialization:
            self.config.init_method(self.weight)
            if self.bias is not None:
                self.config.init_method(self.bias)
        self.weight.data = self.weight.data.to(dtype=self.config.params_dtype)
        setattr(self.weight, 'sequence_parallel', self.config.sequence_parallel)
        if self.bias is not None:
            self.bias.data = self.bias.data.to(dtype=self.config.params_dtype)
            setattr(self.bias, 'sequence_parallel', self.config.sequence_parallel)

    def gating(self, input: torch.Tensor):
        """Forward pass of the router gate.

        Args:
            input (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Logits tensor.
        """
        if self.weight.device.type == 'cpu':
            # move weights to GPU
            self.weight.data = self.weight.data.to(device=torch.cuda.current_device())
        if self.bias is not None and self.bias.device.type == 'cpu':
            self.bias.data = self.bias.data.to(device=torch.cuda.current_device())

        # Convert to specified datatype for routing computation if enabled
        router_dtype = input.dtype
        if self.config.moe_router_dtype == 'fp32':
            router_dtype = torch.float32
        elif self.config.moe_router_dtype == 'fp64':
            router_dtype = torch.float64
        logits = router_gating_linear(input, self.weight, self.bias, router_dtype)
        return logits

    @abstractmethod
    def routing(self, logits: torch.Tensor):
        """Routing function.

        Args:
            logits (torch.Tensor): Logits tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing token assignment
            probabilities and mapping.
        """
        raise NotImplementedError("Routing function not implemented.")

    @abstractmethod
    def forward(self, input: torch.Tensor):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
        """
        raise NotImplementedError("Forward function not implemented.")

    def set_layer_number(self, layer_number: int):
        """Set the layer number for the router."""
        self.layer_number = layer_number


class TopKRouter(Router):
    """Route each token to the top-k experts.

    The workflow of TopKRouter is as follows:
    (1) Calculate the logits by the router gating network.
    (2) Calculate the routing probabilities and map for top-k selection with score function.
    (3) [Optional] Apply token dropping to top-k expert selection.
    (4) [Optional] Apply the auxiliary load balancing loss for the given scores and routing map.

    Naming convention:
        logits: The output logits by the router gating network.
        scores: The scores after score function used to select the experts and calculate aux loss.
        probs: The topk weights used to combined the experts' outputs.
        routing_map: The masked routing map between tokens and experts.
    """

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
    ) -> None:
        """Initialize the zero token dropping router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
            is_mtp_layer (bool): Flag indicating if this router is part of an MTP layer.
        """
        super().__init__(config=config, pg_collection=pg_collection, is_mtp_layer=is_mtp_layer)
        self.topk = self.config.moe_router_topk
        self.routing_type = self.config.moe_router_load_balancing_type
        self.score_function = self.config.moe_router_score_function
        self.input_jitter = None

        self.register_buffer(
            'local_tokens_per_expert',
            torch.zeros(
                self.config.num_moe_experts,
                dtype=torch.float32,
                device=torch.cuda.current_device(),
            ),
            persistent=False,
        )
        # Retain local counts until finalization so TP/CP communication is batched. Fixed-size
        # registered buffers are required here: Python list appends run during CUDA graph capture,
        # but not during replay.
        self.register_buffer('mbs_expert_load_samples', None, persistent=False)
        self.register_buffer('seq_expert_load_samples', None, persistent=False)
        self.register_buffer(
            'expert_load_sample_count',
            torch.zeros((), dtype=torch.long, device=torch.cuda.current_device()),
            persistent=False,
        )
        # Inference samples have an independent consume/reset lifecycle. Inference CUDA graphs use
        # InferenceTopKRouter and do not currently collect these eager-only metrics.
        self.inference_mbs_expert_load_samples = []
        self.inference_seq_expert_load_samples = []

        self.enable_expert_bias = self.config.moe_router_enable_expert_bias
        if self.enable_expert_bias:
            self.register_buffer(
                'expert_bias',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
            )
        else:
            self.expert_bias = None

        # Initialize global tokens per expert for global aux loss
        if self.get_aux_loss_coeff("global_aux_loss") > 0:
            self.register_buffer(
                'global_tokens_per_expert',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
                persistent=False,
            )
            self.register_buffer(
                'ga_steps',
                torch.tensor(0, dtype=torch.float32, device=torch.cuda.current_device()),
                persistent=False,
            )
        else:
            self.global_tokens_per_expert = None
            self.ga_steps = None

        # Quantile balancing uses a per-expert threshold `qb_beta`; it may be combined with
        # sequence-level aux loss through the load-balancing type list. The average method
        # accumulates per-microbatch quantiles, while the histogram method accumulates local
        # counts and recovers the pooled quantile at the global-batch boundary. marin_exact keeps
        # every microbatch's raw-logit margins and runs Marin's estimator once per step.
        self.qb_exact = (
            "quantile_balancing" in self.routing_type
            and self.config.moe_router_quantile_balancing_method == 'marin_exact'
        )
        self._qb_exact_margins = None  # [capacity, experts] fp32, host-pinned or device
        self._qb_exact_valid = None  # [capacity] bool, same placement
        self._qb_exact_rows = 0  # write cursor; reset once per optimizer step
        if "quantile_balancing" in self.routing_type:
            self.register_buffer(
                'qb_beta',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
            )
            if self.config.moe_router_quantile_balancing_method == 'histogram':
                self.register_buffer(
                    'qb_histogram',
                    torch.zeros(
                        (
                            self.config.num_moe_experts,
                            self.config.moe_router_quantile_balancing_num_bins,
                        ),
                        dtype=torch.int64,
                        device=torch.cuda.current_device(),
                    ),
                    persistent=False,
                )
                self.qb_beta_accum = None
                self.qb_beta_count = None
            elif self.qb_exact:
                self.qb_histogram = None
                self.qb_beta_accum = None
                self.qb_beta_count = None
            else:
                self.qb_histogram = None
                self.register_buffer(
                    'qb_beta_accum',
                    torch.zeros(
                        self.config.num_moe_experts,
                        dtype=torch.float32,
                        device=torch.cuda.current_device(),
                    ),
                    persistent=False,
                )
                self.register_buffer(
                    'qb_beta_count',
                    torch.zeros((), dtype=torch.long, device=torch.cuda.current_device()),
                    persistent=False,
                )
        else:
            self.qb_beta = None
            self.qb_histogram = None
            self.qb_beta_accum = None
            self.qb_beta_count = None

        self.router_replay = None
        if self.config.moe_enable_routing_replay:
            self.router_replay = RouterReplay()

    def get_router_rerun_state(self):
        """Snapshot the router state that a replayed iteration must start from."""
        return {
            n: buf.detach().clone()
            for n in _RERUN_ROUTER_BUFFERS
            if (buf := getattr(self, n, None)) is not None
        }

    def set_router_rerun_state(self, state):
        """Restore the snapshot taken by get_rerun_state()."""
        for n, saved in state.items():
            getattr(self, n).copy_(saved)
        # A rejected/partial pass must not leave margins that its replay would append to.
        self._qb_exact_rows = 0

    def _store_marin_exact_margins(self, margins: torch.Tensor, padding_mask):
        """Append this microbatch's margins to the step buffer without a host sync.

        The buffer is sized for every microbatch of the step on first use and only grows
        (synchronizing once) if a later step has more rows, e.g. under batch-size ramp-up.
        """
        rows = margins.shape[0]
        start, end = self._qb_exact_rows, self._qb_exact_rows + rows
        store, valid_store = self._qb_exact_margins, self._qb_exact_valid
        if store is None or end > store.shape[0]:
            capacity = max(end, get_num_microbatches() * rows)
            on_host = self.config.moe_router_quantile_balancing_marin_exact_store == 'cpu'
            kwargs = (
                dict(device='cpu', pin_memory=torch.cuda.is_available())
                if on_host
                else dict(device=margins.device)
            )
            new_store = torch.empty((capacity, margins.shape[1]), dtype=torch.float32, **kwargs)
            new_valid = torch.empty((capacity,), dtype=torch.bool, **kwargs)
            if store is not None and start > 0:
                if margins.is_cuda:
                    torch.cuda.current_stream().synchronize()  # in-flight async copies
                new_store[:start].copy_(store[:start])
                new_valid[:start].copy_(valid_store[:start])
            store = self._qb_exact_margins = new_store
            valid_store = self._qb_exact_valid = new_valid
        store[start:end].copy_(margins, non_blocking=True)
        valid = (
            torch.ones(rows, dtype=torch.bool, device=margins.device)
            if padding_mask is None
            else ~padding_mask.bool()
        )
        valid_store[start:end].copy_(valid, non_blocking=True)
        self._qb_exact_rows = end

    def _maintain_float32_expert_bias(self):
        """
        Maintain the expert bias in float32.

        When using bf16/fp16, the expert bias gets converted to lower precision in Float16Module.
        We keep it in float32 to avoid routing errors when updating the expert_bias.
        """
        if hasattr(self, 'expert_bias') and self.expert_bias is not None:
            if self.expert_bias.dtype != torch.float32:
                self.expert_bias.data = self.expert_bias.data.to(torch.float32)
        # Keep the QB bias in fp32 for the same reason.
        if hasattr(self, 'qb_beta') and self.qb_beta is not None:
            if self.qb_beta.dtype != torch.float32:
                self.qb_beta.data = self.qb_beta.data.to(torch.float32)
        if hasattr(self, 'qb_beta_accum') and self.qb_beta_accum is not None:
            if self.qb_beta_accum.dtype != torch.float32:
                self.qb_beta_accum.data = self.qb_beta_accum.data.to(torch.float32)

    def sinkhorn_load_balancing(self, logits: torch.Tensor):
        """Apply sinkhorn routing to the logits tensor.

        Args:
            logits (torch.Tensor): The logits tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing token assignment
            probabilities and mask.
        """

        def _sinkhorn_activation(logits):
            if self.topk == 1:
                logits = torch.sigmoid(logits)
            else:  # k > 1
                logits = torch.softmax(logits, dim=-1, dtype=torch.float32).type_as(logits)
            return logits

        assert self.config.moe_aux_loss_coeff == 0, "Sinkhorn routing does not support aux loss."
        if self.training:
            with torch.no_grad():
                norm_logits = sinkhorn(
                    logits.to(dtype=torch.float32)
                )  # explicit fp32 conversion for stability
                _, indices = torch.topk(norm_logits, k=self.topk, dim=1)
            logits = _sinkhorn_activation(logits)
        else:
            logits = _sinkhorn_activation(logits)
            _, indices = torch.topk(logits, k=self.topk, dim=1)
        map = torch.zeros_like(logits).int().scatter(1, indices, 1).bool()
        scores = logits * map
        return scores, map

    def quantile_balancing(
        self, logits: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ):
        """Apply the configured quantile-balancing routing estimator.

        The average methods gather TP/CP values and accumulate one quantile per
        microbatch for later averaging. ``legacy_average`` uses raw logits for
        compatibility with older QB checkpoints, while ``average`` uses bounded
        router scores. The histogram method performs no forward-pass communication:
        it accumulates local counts that are pooled once at the batch boundary.
        ``marin_histogram`` uses raw logits and a live global histogram per forward,
        then token-weights its quantiles across microbatches at the batch boundary.
        ``marin_exact`` uses raw logits too but retains every microbatch's margins and runs
        Marin's single global-batch estimator once at the step boundary (no forward collectives).

        Returns probs, routing_map and, when a capacity factor is set, the selection margin
        ``(qb_scores - qb_beta) - alpha`` used to rank tokens for dropping, where ``alpha`` is
        each token's Top-(k+1) biased score. It is the quantity whose per-expert quantile the
        beta update estimates, so dropping the smallest margins acts like raising the
        overloaded expert's threshold for this microbatch. It is None otherwise.
        """
        assert (
            not self.config.moe_router_fusion
        ), "Quantile balancing routing does not support moe_router_fusion."
        assert (
            self.config.moe_router_num_groups is None and self.config.moe_router_group_topk is None
        ), "Quantile balancing routing does not support group-limited routing."

        local_num_tokens = logits.shape[0]
        # The average estimators gather QB scores across TP/CP. The histogram estimator
        # does not use this group during the forward pass.
        gather_group = self.tp_cp_group
        gather_size = gather_group.size() if gather_group is not None else 1

        should_update_beta = (
            self.training
            and torch.is_grad_enabled()
            and not self.config.moe_router_quantile_balancing_freeze
        )

        with torch.no_grad():
            logits_fp32 = logits.detach().to(dtype=torch.float32)
            if self.score_function == "sigmoid":
                scores = torch.sigmoid(logits_fp32)
            elif self.score_function == "softmax":
                scores = torch.softmax(logits_fp32, dim=-1)
            else:
                raise ValueError(f"Invalid score_function: {self.score_function}")

            # NOTE: Legacy average is so that previous checkpoints that used the average method can still be loaded and work correctly.
            # This backwards compatibility should probably be removed in 1 or 2 months from this git blame
            qb_scores = (
                logits_fp32
                if self.config.moe_router_quantile_balancing_method in (
                    'legacy_average', 'marin_histogram', 'marin_exact'
                )
                else scores
            )
            biased_scores = qb_scores - self.qb_beta
            use_histogram = (
                self.config.moe_router_quantile_balancing_method == 'histogram'
            )
            use_marin = self.config.moe_router_quantile_balancing_method == 'marin_histogram'
            use_exact = self.config.moe_router_quantile_balancing_method == 'marin_exact'
            compute_drop_priority = (
                self.config.moe_expert_capacity_factor is not None
                and self.config.moe_token_drop_policy == "probs"
            )
            if (
                should_update_beta and (use_histogram or use_marin or use_exact)
            ) or compute_drop_priority:
                topk_result = biased_scores.topk(self.topk + 1, dim=1)
                indices = topk_result.indices[:, : self.topk]
            else:
                indices = biased_scores.topk(self.topk, dim=1).indices
            drop_priority = None
            if compute_drop_priority:
                drop_priority = biased_scores - topk_result.values[:, -1:]

            if should_update_beta:
                if use_marin:
                    if self.tp_dp_cp_group is None:
                        raise RuntimeError("marin_histogram requires a TP+DP+CP process group")
                    beta_local, token_count = marin_qb_histogram_update(
                        qb_scores,
                        topk_result.values[:, -1],
                        self.qb_beta,
                        self.topk,
                        self.config.moe_router_quantile_balancing_marin_num_bins,
                        group=self.tp_dp_cp_group,
                        padding_mask=padding_mask,
                    )
                    self.qb_beta_accum.add_(beta_local * token_count)
                    self.qb_beta_count.add_(token_count)
                elif use_exact:
                    # No forward collectives: margins wait for the step boundary, where
                    # Marin's estimator runs once over every token of the global batch.
                    self._store_marin_exact_margins(
                        qb_scores - topk_result.values[:, -1:], padding_mask
                    )
                elif use_histogram:
                    # Hand the mask down instead of compacting the rows here:
                    # scores[~padding_mask] lowers to nonzero(), which synchronizes the
                    # device and makes the shape data-dependent, so the router can no
                    # longer be CUDA-graph captured. Counts are identical.
                    self.qb_histogram.add_(
                        compute_qb_histogram(
                            scores,
                            topk_result.values[:, -1],
                            self.qb_beta,
                            self.config.moe_router_quantile_balancing_num_bins,
                            padding_mask=padding_mask,
                        )
                    )
                else:
                    beta_scores = qb_scores
                    beta_padding_mask = padding_mask
                    if gather_size > 1:
                        # TODO: we could cache a reusable gather buffer sized for the max token count.
                        gathered_beta_scores = torch.empty(
                            (local_num_tokens * gather_size, self.config.num_moe_experts),
                            dtype=logits_fp32.dtype,
                            device=logits_fp32.device,
                        )
                        scores_work = torch.distributed.all_gather_into_tensor(
                            gathered_beta_scores,
                            beta_scores.contiguous(),
                            group=gather_group,
                            async_op=True,
                        )
                        mask_work = None
                        if padding_mask is not None:
                            local_padding_mask = padding_mask.to(dtype=torch.uint8)
                            beta_padding_mask = torch.empty(
                                local_num_tokens * gather_size,
                                dtype=local_padding_mask.dtype,
                                device=local_padding_mask.device,
                            )
                            mask_work = torch.distributed.all_gather_into_tensor(
                                beta_padding_mask,
                                local_padding_mask,
                                group=gather_group,
                                async_op=True,
                            )

                        scores_work.wait()
                        if mask_work is not None:
                            mask_work.wait()

                        beta_scores = gathered_beta_scores
                        if padding_mask is not None:
                            beta_padding_mask = beta_padding_mask.bool()

                    if beta_padding_mask is not None:
                        beta_scores = beta_scores[~beta_padding_mask]
                    if beta_scores.numel() > 0:
                        _, beta_local = qb_dual_update(
                            beta_scores, self.topk, self.qb_beta, update_beta=True
                        )
                        self.qb_beta_accum.add_(beta_local)
                        self.qb_beta_count.add_(1)

        # QB only picks the experts; reuse the shared score function for the probs.
        probs, routing_map = topk_routing_with_score_function(
            logits,
            self.topk,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            scaling_factor=self.config.moe_router_topk_scaling_factor,
            score_function=self.score_function,
            fused=False,
            precomputed_indices=indices,
            sigmoid_normalization_epsilon=(
                1e-9
                if self.config.moe_router_quantile_balancing_method
                in ('marin_histogram', 'marin_exact')
                else 1e-20
            ),
        )
        return probs, routing_map, drop_priority

    def get_aux_loss_coeff(self, aux_loss_type: str) -> float:
        """Return the aux loss coeff for the given auxiliary loss type.
        If the auxiliary loss type is not found, return 0.0.
        """
        if isinstance(self.routing_type, str):
            if self.routing_type == aux_loss_type:
                return self.config.moe_aux_loss_coeff
        if isinstance(self.routing_type, list):
            try:
                idx = self.routing_type.index(aux_loss_type)
                return self.config.moe_aux_loss_coeff[idx]
            except ValueError:
                return 0.0
        return 0.0

    def is_aux_loss_enabled(self) -> bool:
        """Check if the auxiliary loss is enabled."""
        for aux_loss_type in ["aux_loss", "seq_aux_loss", "global_aux_loss"]:
            if self.get_aux_loss_coeff(aux_loss_type) > 0:
                return True
        return False

    def _apply_aux_loss(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        routing_map: torch.Tensor,
        with_padding_mask: bool = False,
    ):
        """Apply the auxiliary loss for the given scores and routing map."""
        aux_loss_coeff = self.get_aux_loss_coeff("aux_loss")
        if aux_loss_coeff == 0:
            return probs

        global_tokens_per_expert, local_num_tokens, total_num_tokens = (
            get_tokens_per_expert_and_token_count(
                routing_map=routing_map,
                reduce_group=self.tp_cp_group,
                topk=self.topk,
                with_padding_mask=with_padding_mask,
            )
        )

        aux_loss = switch_load_balancing_loss_func(
            probs=scores_for_aux_loss,
            tokens_per_expert=global_tokens_per_expert,
            total_num_tokens=total_num_tokens,
            topk=self.topk,
            num_experts=self.config.num_moe_experts,
            moe_aux_loss_coeff=aux_loss_coeff,
            fused=self.config.moe_router_fusion,
        )
        probs = self.attach_and_log_load_balancing_loss(
            probs,
            aux_loss_coeff,
            aux_loss,
            "load_balancing_loss",
            self.tp_cp_group,
            valid_token_count=local_num_tokens,
        )
        return probs

    def _apply_seq_aux_loss(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        routing_map: torch.Tensor,
        seq_length: int,
        bsz: int,
        with_padding_mask: bool = False,
    ):
        """Apply the sequence-level auxiliary loss for the given scores and routing map.

        To calculate the sequence-level aux loss, we reshape the batch_size dimension to
        experts dimension. The resulted loss by switch_load_balancing_loss_func is equal
        to the sum of aux loss for each sequence in the batch. And then we divide the aux
        loss by the batch size to get averaged aux loss.
        """
        seq_aux_loss_coeff = self.get_aux_loss_coeff("seq_aux_loss")
        if seq_aux_loss_coeff == 0:
            return probs

        scores_for_aux_loss = scores_for_aux_loss.reshape(seq_length, -1)
        routing_map = routing_map.reshape(seq_length, -1)

        global_tokens_per_expert, local_num_tokens, total_num_tokens = (
            get_tokens_per_expert_and_token_count(
                routing_map=routing_map,
                reduce_group=self.tp_cp_group,
                with_padding_mask=with_padding_mask,
                topk=self.topk * bsz,
            )
        )

        aux_loss = (
            switch_load_balancing_loss_func(
                probs=scores_for_aux_loss,
                tokens_per_expert=global_tokens_per_expert,
                total_num_tokens=total_num_tokens,
                topk=self.topk,
                num_experts=self.config.num_moe_experts,
                moe_aux_loss_coeff=seq_aux_loss_coeff,
                fused=self.config.moe_router_fusion,
            )
            / bsz
        )

        probs = self.attach_and_log_load_balancing_loss(
            probs,
            seq_aux_loss_coeff,
            aux_loss,
            "seq_load_balancing_loss",
            self.tp_cp_group,
            # local_num_tokens is per-sequence (bsz folded into the expert dim above);
            # * bsz recovers the micro-batch total, else per-token-loss scaling keeps a 1/MBS.
            valid_token_count=local_num_tokens * bsz,
        )
        return probs

    def _apply_global_aux_loss(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        routing_map: torch.Tensor,
        with_padding_mask: bool = False,
    ):
        """Apply the global auxiliary loss for the given scores and routing map."""
        global_aux_loss_coeff = self.get_aux_loss_coeff("global_aux_loss")
        if global_aux_loss_coeff == 0:
            return probs

        # Use unified function to compute tokens_per_expert and num_tokens
        global_tokens_per_expert, local_num_tokens, total_num_tokens = (
            get_tokens_per_expert_and_token_count(
                routing_map=routing_map,
                reduce_group=self.tp_dp_cp_group,
                with_padding_mask=with_padding_mask,
                topk=self.topk,
            )
        )

        self.global_tokens_per_expert += global_tokens_per_expert
        self.ga_steps += 1
        averated_tokens_per_expert = self.global_tokens_per_expert / self.ga_steps

        global_aux_loss = switch_load_balancing_loss_func(
            probs=scores_for_aux_loss,
            tokens_per_expert=averated_tokens_per_expert,
            total_num_tokens=total_num_tokens,
            topk=self.topk,
            num_experts=self.config.num_moe_experts,
            moe_aux_loss_coeff=global_aux_loss_coeff,
            fused=self.config.moe_router_fusion,
        )
        probs = self.attach_and_log_load_balancing_loss(
            probs,
            global_aux_loss_coeff,
            global_aux_loss,
            "global_load_balancing_loss",
            self.tp_dp_cp_group,
            needs_dp_avg=False,
            valid_token_count=local_num_tokens,
        )
        return probs

    def attach_and_log_load_balancing_loss(
        self,
        activation: torch.Tensor,
        aux_loss_coeff: float,
        aux_loss: torch.Tensor,
        aux_loss_name: str,
        reduce_group: torch.distributed.ProcessGroup,
        needs_dp_avg: bool = True,
        valid_token_count: Optional[Union[int, torch.Tensor]] = None,
    ):
        """Attach aux loss function to activation and add to logging.

        Args:
            activation (torch.Tensor): Activation tensor to attach the aux loss to.
            aux_loss_coeff (float): Coefficient for the aux loss.
            aux_loss (torch.Tensor): Computed aux loss.
            aux_loss_name (str): Name of the aux loss for logging.
            reduce_group (torch.distributed.ProcessGroup): Process group for reduction.
            needs_dp_avg (bool): Whether to average this metric across DP ranks after reduce_group.
            valid_token_count (int or torch.Tensor, optional): Number of valid tokens excluding
                padding tokens. Can be a Python int or a torch.Tensor (typically 0-d tensor).
                If None, uses activation.shape[0]. Defaults to None.
        """
        # When using repeated MTP layers, the loss is counted "mtp_num_layers" times.
        # To avoid accumulating the load balancing loss multiple times, we scale it by
        # 1/mtp_num_layers so the total loss is correct.
        if (
            self.is_mtp_layer
            and self.config.mtp_use_repeated_layer
            and self.config.mtp_num_layers is not None
        ):
            aux_loss = aux_loss / self.config.mtp_num_layers

        # TODO (zijiey): fix the per_layer_logging for MTP, currently it will incorrectly
        # add the aux loss logging value to other layer's since it is difficult to get the
        # correct layer_number for MTP. It does not affect the correctness of the calculation
        # results and the reduced load_balancing_loss logging value.
        num_layers = self.config.num_layers
        if self.config.mtp_num_layers is not None:
            num_layers += self.config.mtp_num_layers

        if self.is_mtp_layer:
            layer_number = self.layer_number + self.config.num_layers
        else:
            layer_number = self.layer_number

        get_moe_metrics_tracker().record(
            aux_loss_name,
            aux_loss / aux_loss_coeff,
            layer_number,
            num_layers,
            reduce_group=reduce_group,
            needs_dp_avg=needs_dp_avg,
        )
        if self.calculate_per_token_loss:
            # Target final scaling on aux_loss gradients: 1 / (num_micro_batches * dp_size),
            # matching the !calculate_per_token_loss path.
            #
            # --calculate-per-token-loss already divides every parameter gradient by
            # total_global_tokens (the global non-padded token count summed in
            # finalize_model_grads). The router's `num_local_tokens` (= activation.shape[0])
            # is sequence-parallel sharded — the router weight is marked
            # `sequence_parallel=True` in Router.reset_parameters (see
            # `setattr(self.weight, 'sequence_parallel', ...)` above), so each TP rank
            # computes a partial gradient on the router weight from its local sequence
            # shard, and `_allreduce_non_tensor_model_parallel_grads` SUMS those partial
            # gradients across the TP group. Re-expressing total_global_tokens in terms of the
            # router's `num_local_tokens`:
            #     total_global_tokens
            #         = num_micro_batches * dp_cp_size * loss_func_local_tokens
            #         = num_micro_batches * dp_cp_size * tp_size * num_local_tokens
            #         = num_micro_batches * dp_size * (num_local_tokens * tp_cp_group.size())
            # (using loss_func_local_tokens = tp_size * num_local_tokens, then regrouping
            # dp_cp_size * tp_size as dp_size * tp_cp_group.size()).
            #
            # So pre-multiplying aux_loss by num_local_tokens * tp_cp_group.size() cancels
            # that same factor in total_global_tokens above, leaving 1 / (num_micro_batches *
            # dp_size) as the effective scaling on the aux_loss gradient — the target.
            # Use valid_token_count (excluding padding) if provided, otherwise use total tokens.
            num_local_tokens = (
                valid_token_count if valid_token_count is not None else activation.shape[0]
            )
            activation = MoEAuxLossAutoScaler.apply(
                activation, aux_loss * num_local_tokens * self.tp_cp_group.size()
            )
        else:
            activation = MoEAuxLossAutoScaler.apply(activation, aux_loss)
        return activation

    def apply_z_loss(self, logits, padding_mask: Optional[torch.Tensor] = None):
        """Encourages the router's logits to remain small to enhance stability.
        Please refer to the ST-MoE paper (https://arxiv.org/pdf/2202.08906.pdf) for details.

        Args:
            logits (torch.Tensor): The logits of the router.
            padding_mask (torch.Tensor, optional): Boolean mask indicating non-padding tokens.
                                                   Shape in [num_tokens]. True for valid tokens,
                                                   False for padding tokens. Defaults to None.

        Returns:
            torch.Tensor: The logits after applying the z-loss.
        """
        apply_penalty = self.config.moe_z_loss_coeff not in (None, 0.0)
        if (apply_penalty or self.config.moe_router_log_z_loss) and self.training and torch.is_grad_enabled():
            # Skip Z loss calculations when using torch.no_grad() or checkpointing.
            if apply_penalty:
                moe_z_loss_coeff = self.config.moe_z_loss_coeff / self.tp_cp_group.size()
                z_loss = z_loss_func(logits, moe_z_loss_coeff, padding_mask=padding_mask)
                if self.calculate_per_token_loss:
                    # Same derivation as in attach_and_log_load_balancing_loss:
                    #   - Target final scaling on z_loss gradients: 1 / (num_micro_batches * dp_size).
                    #   - In terms of the router's `num_local_tokens`, the total_global_tokens
                    #     divisor that finalize_model_grads applies factors as
                    #         num_micro_batches * dp_size * (num_local_tokens * tp_cp_group.size()).
                    #   - Pre-multiplying z_loss by num_local_tokens * tp_cp_group.size() cancels
                    #     that same factor in total_global_tokens, leaving
                    #     1 / (num_micro_batches * dp_size) as the effective scaling — the target.
                    # The /tp_cp_group.size() on moe_z_loss_coeff above is a separate forward-side
                    # correction: z_loss is computed independently on each TP+CP rank's local
                    # logits and must be averaged across TP+CP rather than summed.
                    # Count valid tokens: sum of inverted mask (False -> True = valid)
                    num_local_tokens = (
                        (~padding_mask).sum() if padding_mask is not None else logits.shape[0]
                    )
                    logits = MoEAuxLossAutoScaler.apply(
                        logits, z_loss * num_local_tokens * self.tp_cp_group.size()
                    )
                else:
                    logits = MoEAuxLossAutoScaler.apply(logits, z_loss)

            else:
                # Diagnostic only: retain no autograd graph and attach no auxiliary gradient.
                moe_z_loss_coeff = 1.0
                with torch.no_grad():
                    z_loss = z_loss_func(logits.detach().float(), 1.0, padding_mask=padding_mask)

            # When using repeated MTP layers, the same MTP layer is called mtp_num_layers times.
            # To avoid accumulating the z_loss multiple times, we scale it by 1/mtp_num_layers
            # so the total loss is correct.
            if (
                self.is_mtp_layer
                and self.config.mtp_use_repeated_layer
                and self.config.mtp_num_layers is not None
            ):
                z_loss = z_loss / self.config.mtp_num_layers

            num_layers = self.config.num_layers
            if self.config.mtp_num_layers is not None:
                num_layers += self.config.mtp_num_layers

            if self.is_mtp_layer:
                layer_number = self.layer_number + self.config.num_layers
            else:
                layer_number = self.layer_number

            get_moe_metrics_tracker().record(
                "z_loss", z_loss / moe_z_loss_coeff, layer_number, num_layers
            )
        return logits

    def apply_input_jitter(self, input: torch.Tensor):
        """Add noise to the input tensor.
        Refer to https://arxiv.org/abs/2101.03961.

        Args:
            input (Tensor): Input tensor.

        Returns:
            Tensor: Jittered input.
        """
        if self.config.moe_input_jitter_eps is not None:
            eps = self.config.moe_input_jitter_eps
            if self.input_jitter is None:
                self.input_jitter = torch.distributions.uniform.Uniform(
                    torch.tensor(1.0 - eps, dtype=input.dtype, device=input.device),
                    torch.tensor(1.0 + eps, dtype=input.dtype, device=input.device),
                ).rsample
            return input * self.input_jitter(input.shape)
        else:
            return input

    @jit_fuser
    def _apply_expert_bias(
        self, routing_map: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ):
        """
        Update expert bias and tokens_per_expert
        Prevent extra local tokens accumulation on evaluation or activation recomputation
        """
        if torch.is_grad_enabled():
            with torch.no_grad():
                if padding_mask is not None:
                    routing_map = routing_map & (~padding_mask.unsqueeze(-1))
                self.local_tokens_per_expert += routing_map.sum(dim=0)

    def _record_expert_load_samples(
        self, mbs_sample: torch.Tensor, seq_sample: Optional[torch.Tensor]
    ) -> None:
        """Store one microbatch of expert counts in CUDA-graph-stable buffers."""
        capacity = get_num_microbatches()
        if (
            self.is_mtp_layer
            and self.config.mtp_use_repeated_layer
            and self.config.mtp_num_layers is not None
        ):
            capacity *= self.config.mtp_num_layers
        num_experts_with_token_count = self.config.num_moe_experts + 1

        graph_enabled = self.config.enable_cuda_graph or self.config.cuda_graph_impl != "none"

        def allocate_buffer(name: str, shape: tuple[int, ...]) -> None:
            buffer = getattr(self, name)
            if buffer is not None and buffer.shape == shape:
                return
            if buffer is not None and (
                graph_enabled or self.expert_load_sample_count.item() != 0
            ):
                raise RuntimeError(
                    f"Cannot resize router metric buffer {name} from {tuple(buffer.shape)} to "
                    f"{shape} while CUDA graphs are enabled or samples are pending."
                )
            # Eager batch-size ramp-up can change the capacity between collection windows.
            setattr(
                self,
                name,
                torch.empty(shape, dtype=mbs_sample.dtype, device=mbs_sample.device),
            )

        allocate_buffer("mbs_expert_load_samples", (capacity, num_experts_with_token_count))
        if seq_sample is not None:
            allocate_buffer(
                "seq_expert_load_samples",
                (capacity, seq_sample.shape[0], num_experts_with_token_count),
            )

        sample_index = torch.remainder(self.expert_load_sample_count, capacity).reshape(1)
        self.mbs_expert_load_samples.index_copy_(0, sample_index, mbs_sample.unsqueeze(0))
        if seq_sample is not None:
            self.seq_expert_load_samples.index_copy_(0, sample_index, seq_sample.unsqueeze(0))
        self.expert_load_sample_count.add_(1)

    def _log_dropped_token_fraction(
        self,
        routing_map: torch.Tensor,
        dropped_routing_map: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ):
        """Log the fraction of valid token-expert assignments the capacity factor dropped.

        Recorded only in training with grad enabled, like the aux losses: under activation
        recompute the no-grad forward is skipped and the recompute is counted, so each
        microbatch counts once. The logged value is the mean over microbatches and over
        TP/DP/CP ranks, which equals the global fraction when every microbatch has the same
        number of valid tokens.
        """
        if not (self.training and torch.is_grad_enabled()):
            return
        fraction = dropped_token_fraction(routing_map, dropped_routing_map, padding_mask)
        num_layers = self.config.num_layers
        if self.config.mtp_num_layers is not None:
            num_layers += self.config.mtp_num_layers
        layer_number = (
            self.layer_number + self.config.num_layers if self.is_mtp_layer else self.layer_number
        )
        get_moe_metrics_tracker().record(
            "dropped_token_fraction",
            fraction,
            layer_number,
            num_layers,
            avg_group=self.tp_dp_cp_group,
        )

    def routing(self, logits: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        """Top-k routing function

        Args:
            logits (torch.Tensor): Logits tensor after gating.
            padding_mask (torch.Tensor, optional): Boolean mask indicating non-padding tokens.
                                                   Shape [seq_length, bsz]. True for valid tokens,
                                                   False for padding tokens. Defaults to None.

        Returns:
            probs (torch.Tensor): The probabilities of token to experts assignment.
            routing_map (torch.Tensor): The mapping of token to experts assignment,
                with shape [num_tokens, num_experts].
        """
        if logits.ndim == 2:
            seq_length, bsz = logits.shape[0], 1
        else:
            seq_length, bsz = logits.shape[:2]
        logits = logits.view(-1, self.config.num_moe_experts)

        # Flatten padding_mask to [num_tokens] if provided
        if padding_mask is not None:
            padding_mask = padding_mask.reshape(-1)

        # Apply Z-Loss
        logits = self.apply_z_loss(logits, padding_mask=padding_mask)

        # Calculate probs and routing_map for token dispatching
        drop_priority = None
        if self.routing_type == "sinkhorn":
            probs, routing_map = self.sinkhorn_load_balancing(logits)
        elif "quantile_balancing" in self.routing_type:
            probs, routing_map, drop_priority = self.quantile_balancing(
                logits, padding_mask=padding_mask
            )
        else:
            probs, routing_map = topk_routing_with_score_function(
                logits,
                self.topk,
                use_pre_softmax=self.config.moe_router_pre_softmax,
                num_groups=self.config.moe_router_num_groups,
                group_topk=self.config.moe_router_group_topk,
                scaling_factor=self.config.moe_router_topk_scaling_factor,
                score_function=self.score_function,
                expert_bias=self.expert_bias,
                fused=self.config.moe_router_fusion,
                router_replay=self.router_replay,
            )

        # Debug ($MOE_VALIDATE_ROUTING=1): surface how often the router emitted an
        # out-of-bounds expert index (clamped upstream to keep the run alive). Logged
        # per layer via the aux-loss tracker, so the host read happens at the normal
        # logging interval, not on the hot path. Drained here -- before the aux-loss
        # recompute below re-invokes the score function -- so the count is not doubled.
        if os.environ.get("MOE_VALIDATE_ROUTING", "0") == "1":
            oob = pop_routing_oob_accum(routing_map.device)
            if oob is not None:
                num_layers = self.config.num_layers
                if self.config.mtp_num_layers is not None:
                    num_layers += self.config.mtp_num_layers
                layer_number = (
                    self.layer_number + self.config.num_layers
                    if self.is_mtp_layer
                    else self.layer_number
                )
                get_moe_metrics_tracker().record(
                    "routing_oob_tokens", oob.float(), layer_number, num_layers
                )

        # Apply token dropping to probs and routing_map.
        if self.config.moe_expert_capacity_factor is not None:
            dropless_routing_map = routing_map
            probs, routing_map = apply_router_token_dropping(
                probs,
                routing_map,
                router_topk=self.topk,
                capacity_factor=self.config.moe_expert_capacity_factor,
                drop_policy=self.config.moe_token_drop_policy,
                pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
                drop_priority=drop_priority,
                padding_mask=padding_mask,
            )
            self._log_dropped_token_fraction(dropless_routing_map, routing_map, padding_mask)

        # Apply each aux loss type and attach aux loss autograd function to probs
        if self.training and torch.is_grad_enabled() and self.is_aux_loss_enabled():
            # Calculate scores and routing_map for aux loss
            routing_map_for_aux_loss, scores_for_aux_loss = compute_routing_scores_for_aux_loss(
                logits,
                self.topk,
                self.score_function,
                fused=self.config.moe_router_fusion,
                padding_mask=padding_mask,
            )
            probs = self._apply_aux_loss(
                probs,
                scores_for_aux_loss,
                routing_map_for_aux_loss,
                with_padding_mask=padding_mask is not None,
            )
            probs = self._apply_seq_aux_loss(
                probs,
                scores_for_aux_loss,
                routing_map_for_aux_loss,
                seq_length,
                bsz,
                with_padding_mask=padding_mask is not None,
            )
            probs = self._apply_global_aux_loss(
                probs,
                scores_for_aux_loss,
                routing_map_for_aux_loss,
                with_padding_mask=padding_mask is not None,
            )

        # Optionally apply expert bias
        self._apply_expert_bias(routing_map, padding_mask=padding_mask)

        collect_training_metrics = (
            self.training
            and torch.is_grad_enabled()
            and self.config.moe_router_violation_metrics
        )
        collect_inference_metrics = (
            not self.training
            and not torch.is_grad_enabled()
            and self.config.moe_router_inference_violation_metrics
        )

        if collect_training_metrics or collect_inference_metrics:
            violation_metrics = (
                self.config.moe_router_violation_metrics
                if collect_training_metrics
                else self.config.moe_router_inference_violation_metrics
            )
            with torch.no_grad():
                expert_load_routing_map = routing_map.reshape(seq_length, bsz, -1)
                if padding_mask is not None:
                    valid_tokens = ~padding_mask.reshape(seq_length, bsz)
                    expert_load_routing_map = expert_load_routing_map & valid_tokens.unsqueeze(-1)
                    seq_num_tokens = valid_tokens.sum(dim=0, dtype=torch.float32).unsqueeze(-1)
                else:
                    seq_num_tokens = torch.full(
                        (bsz, 1),
                        seq_length,
                        dtype=torch.float32,
                        device=routing_map.device,
                    )

                seq_tokens_per_expert = expert_load_routing_map.sum(dim=0, dtype=torch.float32)
                seq_sample = None
                if "seq" in violation_metrics:
                    seq_sample = torch.cat((seq_tokens_per_expert, seq_num_tokens), dim=-1)

                mbs_sample = None
                if "mbs" in violation_metrics or "ep" in violation_metrics:
                    mbs_tokens_per_expert = seq_tokens_per_expert.sum(dim=0)
                    mbs_num_tokens = seq_num_tokens.sum(dim=0)
                    mbs_sample = torch.cat((mbs_tokens_per_expert, mbs_num_tokens))

                if collect_training_metrics:
                    if mbs_sample is None:
                        mbs_sample = torch.cat(
                            (seq_tokens_per_expert.sum(dim=0), seq_num_tokens.sum(dim=0))
                        )
                    self._record_expert_load_samples(mbs_sample, seq_sample)
                else:
                    if seq_sample is not None:
                        self.inference_seq_expert_load_samples.append(seq_sample)
                    if mbs_sample is not None:
                        self.inference_mbs_expert_load_samples.append(mbs_sample)

        return probs, routing_map

    def reset_global_aux_loss_tracker(self):
        """Reset the global aux loss tracker."""
        if self.global_tokens_per_expert is not None:
            self.global_tokens_per_expert.zero_()
            self.ga_steps.zero_()

    def forward(self, input: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
            padding_mask (torch.Tensor, optional): Boolean mask indicating non-padding tokens.
                                                   Shape [seq_length, bsz]. True for valid tokens,
                                                   False for padding tokens. Defaults to None.
        """
        self._maintain_float32_expert_bias()

        # Apply input jitter
        input = self.apply_input_jitter(input)
        logits = self.gating(input)

        log_router_input = router_input_logging.is_active() and self.layer_number is not None
        if log_router_input:
            layer_index = self.layer_number - 1
            if getattr(self, "is_mtp_layer", False):
                layer_index += self.config.num_layers
            router_input_logging.record(layer_index, input, logits, padding_mask)

        if self.config.moe_router_force_load_balancing:
            # Apply force load balancing with random logits for benchmark
            logits = apply_random_logits(logits)

        if self.config.moe_router_force_biased is not None:
            # Apply biased logits with shared random bias across all ranks
            logits = apply_biased_logits(
                logits, self.config.moe_router_force_biased, self.layer_number
            )

        probs, routing_map = self.routing(logits, padding_mask=padding_mask)

        if log_router_input:
            # Selected-expert statistics: the raw logits that actually feed the gates.
            router_input_logging.record_selected(
                layer_index, logits, probs, routing_map, padding_mask
            )

        return probs, routing_map

    def _load_from_state_dict(self, *args, **kwargs):
        """Load the state dict of the router."""
        self._maintain_float32_expert_bias()  # switch to float32 before loading
        return super()._load_from_state_dict(*args, **kwargs)

    def _save_to_state_dict(self, *args, **kwargs):
        """Save the state dict of the router."""
        self._maintain_float32_expert_bias()  # switch to float32 before saving
        return super()._save_to_state_dict(*args, **kwargs)


class InferenceTopKRouter(TopKRouter):
    """Inference-only top-k router that strips out training-specific overhead.

    A stripped-down version of TopKRouter that skips z-loss, auxiliary load
    balancing losses, token dropping, and expert bias updates. The _forward()
    method is @torch.compile()'d and returns dense [num_tokens, topk] tensors
    instead of sparse [num_tokens, num_experts] for compatibility with FlashInfer.

    Uses compact routing for optimized Torch/FlashInfer inference and falls back
    to the parent TopKRouter.forward() for training and TE inference, where dense
    routing tensors are required by the standard dispatcher.
    """

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
    ) -> None:
        """Initialize the specialized inference top-k router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
        """
        from megatron.core.inference.moe import InferenceGroupedGemmBackend

        # Enforce constraints before calling super().__init__.
        # TE uses the parent router and standard dispatcher, so the compact
        # inference routing restrictions do not apply to its eager path.
        if config.inference_grouped_gemm_backend != InferenceGroupedGemmBackend.TE:
            assert config.moe_router_num_groups is None, (
                f"InferenceTopKRouter requires moe_router_num_groups=None, "
                f"got {config.moe_router_num_groups}"
            )
            assert config.moe_router_score_function in ["sigmoid", "softmax"], (
                f"InferenceTopKRouter requires moe_router_score_function in "
                f"['sigmoid', 'softmax'], got '{config.moe_router_score_function}'"
            )

        super().__init__(config=config, pg_collection=pg_collection)

    @staticmethod
    @torch.compile
    def _compiled_topk_routing(
        logits,
        topk,
        use_pre_softmax,
        num_groups,
        group_topk,
        scaling_factor,
        score_function,
        expert_bias,
        fused,
        router_replay,
        dense_output,
        precomputed_indices,
        sigmoid_normalization_epsilon=1e-20,
    ):
        return topk_routing_with_score_function(
            logits,
            topk,
            use_pre_softmax=use_pre_softmax,
            num_groups=num_groups,
            group_topk=group_topk,
            scaling_factor=scaling_factor,
            score_function=score_function,
            expert_bias=expert_bias,
            fused=fused,
            router_replay=router_replay,
            dense_output=dense_output,
            precomputed_indices=precomputed_indices,
            sigmoid_normalization_epsilon=sigmoid_normalization_epsilon,
        )

    def _forward(self, input: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        logits = self.gating(input).squeeze(1)  # [num_tokens, num_experts]

        # QB uses the configured score space with a fixed inference-time qb_beta.
        precomputed_indices = None
        if self.qb_beta is not None:
            logits_fp32 = logits.to(dtype=torch.float32)
            if self.config.moe_router_quantile_balancing_method in (
                'legacy_average', 'marin_histogram', 'marin_exact'
            ):
                qb_scores = logits_fp32
            elif self.score_function == "sigmoid":
                qb_scores = torch.sigmoid(logits_fp32)
            elif self.score_function == "softmax":
                qb_scores = torch.softmax(logits_fp32, dim=-1)
            else:
                raise ValueError(f"Invalid score_function: {self.score_function}")
            precomputed_indices = (qb_scores - self.qb_beta).topk(self.topk, dim=1).indices

        probs, top_indices = self._compiled_topk_routing(
            logits,
            self.topk,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            num_groups=self.config.moe_router_num_groups,
            group_topk=self.config.moe_router_group_topk,
            scaling_factor=self.config.moe_router_topk_scaling_factor,
            score_function=self.score_function,
            expert_bias=self.expert_bias,
            fused=self.config.moe_router_fusion,
            router_replay=self.router_replay,
            dense_output=True,
            precomputed_indices=precomputed_indices,
            sigmoid_normalization_epsilon=(
                1e-9 if self.qb_beta is not None
                and self.config.moe_router_quantile_balancing_method
                in ('marin_histogram', 'marin_exact')
                else 1e-20
            ),
        )
        return probs.squeeze(1), top_indices.squeeze(1)

    def forward(self, input: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        """Simplified forward pass for inference - returns dense tensors only.

        Args:
            input (torch.Tensor): Input tensor of shape [seq_length, bsz, hidden_size].
            padding_mask (torch.Tensor, optional): Not used in inference.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - probs: Normalized routing probabilities [num_tokens, topk]
                - top_indices: Selected expert indices [num_tokens, topk]
        """

        if self.training:
            return super().forward(input, padding_mask)

        # TE inference uses the regular MoE dispatcher, which requires the dense
        # routing map and probabilities produced by TopKRouter. Torch and
        # FlashInfer inference consume compact top-k routing and can use the
        # compiled inference path on every eval iteration (not only graph replay).
        from megatron.core.inference.moe import InferenceGroupedGemmBackend

        if self.config.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.TE:
            return super().forward(input, padding_mask)

        return self._forward(input, padding_mask)
