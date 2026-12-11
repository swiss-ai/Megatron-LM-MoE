"""Early-exit auxiliary loss (--early-exit-layer).

The output of one decoder layer is decoded with the model's own LM head (same parameters, gradient
flowing into it) through a separate norm, and its cross-entropy is added to the training loss:

    loss' = loss + early_exit_loss_coeff * loss_early

The early norm has its own gain (and, with --residual-gate, its own pre-affine, since the stream at
that depth is scaled per channel differently from the final stream). With --early-exit-init-iteration
they are initialized when that checkpoint is loaded: the gain from the final norm, the pre-affine from
the pre-affine of the layer that normally reads that point of the stream.

The aux-loss gradient enters the backward pass the way the MTP loss does (an autograd function on
the hidden states feeding the main loss), so the reported lm loss is unchanged and the early loss is
logged separately as "early exit loss". Single pipeline stage only.

--early-exit-layers "2,5,8" (with optional --early-exit-loss-coeffs) gives several exits, each with
its own norm and pre-affine, logged as "early exit loss L<k>". --early-exit-detach-head decodes the
exits with a detached copy of the LM head weight, so their gradient does not reach the head.
--early-exit-shared-norm makes the exits read through the final norm (and final pre-affine) with
detached parameters instead of their own, so the early-loss gradient reaches only the trunk.
--early-exit-recompute (default on) recomputes each exit's logits in the backward pass instead of
storing them, so several exits cost about one exit's logits of peak memory.
"""

from typing import Callable, Optional

import torch
import torch.utils.checkpoint

from megatron.core import parallel_state


def exit_specs(config):
    """[(1-based layer, coeff)] of the configured early exits, shallowest first."""
    layers = getattr(config, "early_exit_layers", None)
    if layers:
        ls = [int(x) for x in str(layers).split(",") if x.strip()]
        coeffs = getattr(config, "early_exit_loss_coeffs", None)
        cs = [float(x) for x in str(coeffs).split(",")] if coeffs else [config.early_exit_loss_coeff] * len(ls)
        assert len(cs) == len(ls), "--early-exit-loss-coeffs needs one weight per early-exit layer"
        return sorted(zip(ls, cs))
    if getattr(config, "early_exit_layer", None):
        return [(int(config.early_exit_layer), float(config.early_exit_loss_coeff))]
    return []


class EarlyExitLossAutoScaler(torch.autograd.Function):
    """Adds the early-exit loss's gradient when the main loss's backward reaches the hidden states."""

    main_loss_backward_scale: torch.Tensor = torch.tensor(1.0)

    @staticmethod
    def forward(ctx, output: torch.Tensor, aux_loss: torch.Tensor):
        ctx.save_for_backward(aux_loss)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (aux_loss,) = ctx.saved_tensors
        return grad_output, torch.ones_like(aux_loss) * EarlyExitLossAutoScaler.main_loss_backward_scale

    @staticmethod
    def set_loss_scale(scale: torch.Tensor):
        EarlyExitLossAutoScaler.main_loss_backward_scale = scale


class EarlyExitLossLogging:
    """Accumulates the (unscaled) early-exit loss per micro-batch for logging."""

    tracker = {}

    @staticmethod
    def save(loss: torch.Tensor, name: str = "early exit loss"):
        tracker = EarlyExitLossLogging.tracker
        if name not in tracker:
            tracker[name] = torch.zeros((), device=loss.device)
        tracker[name] += loss.detach()

    @staticmethod
    def track(loss_scale, iteration, writer, wandb_writer=None, total_loss_dict=None):
        tracker = EarlyExitLossLogging.tracker
        group = parallel_state.get_data_parallel_group(with_context_parallel=True)
        for name in sorted(tracker):
            value = tracker[name].clone()
            torch.distributed.all_reduce(value, group=group, op=torch.distributed.ReduceOp.AVG)
            loss = value * loss_scale
            if total_loss_dict is not None:
                total_loss_dict[name] = total_loss_dict.get(name, 0.0) + loss
            if writer is not None:
                writer.add_scalar(name, loss, iteration)
            if wandb_writer is not None:
                wandb_writer.log({name: loss}, iteration)
            tracker[name].zero_()


def apply_early_exit_loss(
    hidden_states: torch.Tensor,
    early_hidden: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    output_layer: Callable,
    output_weight: Optional[torch.Tensor],
    runtime_gather_output: Optional[bool],
    compute_language_model_loss: Callable,
    config,
    scale_logits_fn: Optional[Callable] = None,
    coeff: Optional[float] = None,
    layer_number: Optional[int] = None,
) -> torch.Tensor:
    """Decode the normalized early hidden states with the LM head, log the loss and attach coeff
    (default early_exit_loss_coeff) times its gradient to hidden_states (returned unchanged)."""
    weight = output_weight
    if getattr(config, "early_exit_detach_head", False):
        weight = (output_weight if output_weight is not None else output_layer.weight).detach()

    def exit_loss(h, w):
        logits, _ = output_layer(h, weight=w, runtime_gather_output=runtime_gather_output)
        if scale_logits_fn is not None:
            logits = scale_logits_fn(logits)
        return compute_language_model_loss(labels, logits)

    if getattr(config, "early_exit_recompute", False) and torch.is_grad_enabled():
        # Keep only the exit's input; the logits are rebuilt when the backward pass reaches it.
        assert not getattr(config, "defer_embedding_wgrad_compute", False), (
            "early-exit recompute would append the exit input twice to the deferred-wgrad buffer"
        )
        loss = torch.utils.checkpoint.checkpoint(exit_loss, early_hidden, weight, use_reentrant=False)
    else:
        loss = exit_loss(early_hidden, weight)
    mask = torch.ones_like(loss) if loss_mask is None else loss_mask.to(loss.dtype)
    loss = loss * mask
    num_tokens = mask.sum().clamp(min=1)
    multi = bool(getattr(config, "early_exit_layers", None))
    EarlyExitLossLogging.save(loss.sum() / num_tokens,
                              f"early exit loss L{layer_number}" if multi else "early exit loss")
    coeff = config.early_exit_loss_coeff if coeff is None else coeff
    scaled = coeff * loss if config.calculate_per_token_loss else coeff * loss / num_tokens
    return EarlyExitLossAutoScaler.apply(hidden_states, scaled)


@torch.no_grad()
def init_early_exit_from_final(model_chunks) -> dict:
    """At --early-exit-init-iteration: early norm gain (and bias) <- final norm; with --residual-gate,
    early pre-affine <- the attention pre-affine of the layer after the tapped one."""
    from megatron.core.transformer.residual_gate import _decoder, _set

    summary = {}
    for model in model_chunks if isinstance(model_chunks, (list, tuple)) else [model_chunks]:
        decoder = _decoder(model)
        final = decoder.final_layernorm
        assert final is not None and decoder._early_exit_layers, "--early-exit-init-iteration needs an early exit"
        if getattr(decoder.config, "early_exit_shared_norm", False):
            summary["shared_norm"] = True  # nothing to initialize: the exits read through the final norm
            continue
        final_params = dict(final.named_parameters())
        for i, k in enumerate(decoder._early_exit_layers):
            norm, pre = decoder.early_exit_modules(i)
            for name, p in norm.named_parameters():
                _set(p, final_params[name].detach())
            entry = {"norm_gain_median": float(norm.weight.detach().float().abs().median())}
            if pre is not None:
                # 1-based tapped layer k -> the pre-affine of the layer that reads the stream next
                reader = decoder.layers[k].attn_pre_affine if k < len(decoder.layers) else decoder.final_pre_affine
                _set(pre.weight, reader.weight.detach())
                entry["pre_affine_median"] = float(pre.weight.detach().float().median())
            summary[f"L{k}"] = entry
    return summary
