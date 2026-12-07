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
"""

from typing import Callable, Optional

import torch

from megatron.core import parallel_state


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
    def save(loss: torch.Tensor):
        tracker = EarlyExitLossLogging.tracker
        if "value" not in tracker:
            tracker["value"] = torch.zeros((), device=loss.device)
        tracker["value"] += loss.detach()

    @staticmethod
    def track(loss_scale, iteration, writer, wandb_writer=None, total_loss_dict=None):
        tracker = EarlyExitLossLogging.tracker
        if "value" not in tracker:
            return
        value = tracker["value"].clone()
        group = parallel_state.get_data_parallel_group(with_context_parallel=True)
        torch.distributed.all_reduce(value, group=group, op=torch.distributed.ReduceOp.AVG)
        loss = value * loss_scale
        name = "early exit loss"
        if total_loss_dict is not None:
            total_loss_dict[name] = total_loss_dict.get(name, 0.0) + loss
        if writer is not None:
            writer.add_scalar(name, loss, iteration)
        if wandb_writer is not None:
            wandb_writer.log({name: loss}, iteration)
        tracker["value"].zero_()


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
) -> torch.Tensor:
    """Decode the normalized early hidden states with the LM head, log the loss and attach
    early_exit_loss_coeff times its gradient to hidden_states (returned unchanged in value)."""
    logits, _ = output_layer(early_hidden, weight=output_weight, runtime_gather_output=runtime_gather_output)
    if scale_logits_fn is not None:
        logits = scale_logits_fn(logits)
    loss = compute_language_model_loss(labels, logits)
    mask = torch.ones_like(loss) if loss_mask is None else loss_mask.to(loss.dtype)
    loss = loss * mask
    num_tokens = mask.sum().clamp(min=1)
    EarlyExitLossLogging.save(loss.sum() / num_tokens)
    coeff = config.early_exit_loss_coeff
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
        norm, final = decoder.early_exit_norm, decoder.final_layernorm
        assert norm is not None and final is not None, "--early-exit-init-iteration needs --early-exit-layer"
        for name, p in norm.named_parameters():
            _set(p, dict(final.named_parameters())[name].detach())
        summary["norm_gain_median"] = float(norm.weight.detach().float().abs().median())
        if decoder.early_exit_pre_affine is not None:
            k = decoder.config.early_exit_layer          # 1-based tapped layer -> 0-based index of the next one
            reader = decoder.layers[k].attn_pre_affine if k < len(decoder.layers) else decoder.final_pre_affine
            _set(decoder.early_exit_pre_affine.weight, reader.weight.detach())
            summary["pre_affine_median"] = float(decoder.early_exit_pre_affine.weight.detach().float().median())
    return summary
