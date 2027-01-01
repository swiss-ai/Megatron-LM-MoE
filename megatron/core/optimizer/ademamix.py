# Copyright (c) 2026, Swiss AI / NVIDIA CORPORATION. All rights reserved.
"""AdEMAMix optimizer (https://arxiv.org/abs/2409.03137) with a fused Triton step kernel."""

import math
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

_TRITON_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_TRITON_BLOCK_SIZE = 1024

if HAVE_TRITON:

    @triton.jit
    def _ademamix_step_kernel(
        param_ptr,
        grad_ptr,
        exp_avg_fast_ptr,
        exp_avg_slow_ptr,
        exp_avg_sq_ptr,
        num_elements,
        lr,
        beta1,
        beta2,
        beta3,
        alpha,
        inv_bias_correction1,
        inv_sqrt_bias_correction2,
        eps,
        weight_decay,
        HAS_EXP_AVG_FAST: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        program_id = tl.program_id(axis=0).to(tl.int64)
        offset = program_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offset < num_elements

        param = tl.load(param_ptr + offset, mask=mask).to(tl.float32)
        grad = tl.load(grad_ptr + offset, mask=mask).to(tl.float32)
        exp_avg_slow = tl.load(exp_avg_slow_ptr + offset, mask=mask).to(tl.float32)
        exp_avg_sq = tl.load(exp_avg_sq_ptr + offset, mask=mask).to(tl.float32)

        if HAS_EXP_AVG_FAST:
            exp_avg_fast = tl.load(exp_avg_fast_ptr + offset, mask=mask).to(tl.float32)
            exp_avg_fast = beta1 * exp_avg_fast + (1.0 - beta1) * grad  # m_1 = b1*m_1 + (1-b1)*g
            tl.store(
                exp_avg_fast_ptr + offset,
                exp_avg_fast.to(exp_avg_fast_ptr.dtype.element_ty),
                mask=mask,
            )
        else:
            exp_avg_fast = grad  # beta1 == 0 => m_1 = g

        exp_avg_slow = beta3 * exp_avg_slow + (1.0 - beta3) * grad  # m_2 = b3*m_2 + (1-b3)*g
        exp_avg_sq = beta2 * exp_avg_sq + (1.0 - beta2) * grad * grad  # v = b2*v + (1-b2)*g^2

        denominator = tl.sqrt(exp_avg_sq) * inv_sqrt_bias_correction2 + eps  # sqrt(v / (1-b2^t)) + eps
        update = (
            exp_avg_fast * inv_bias_correction1 + alpha * exp_avg_slow
        ) / denominator + weight_decay * param  # (m_1/(1-b1^t) + alpha*m_2) / denom + wd*theta
        param = param - lr * update  # theta = theta - lr * update

        tl.store(
            exp_avg_slow_ptr + offset,
            exp_avg_slow.to(exp_avg_slow_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            exp_avg_sq_ptr + offset,
            exp_avg_sq.to(exp_avg_sq_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(param_ptr + offset, param.to(param_ptr.dtype.element_ty), mask=mask)


def linear_warmup_scheduler(
    step: int, alpha_end: float, alpha_start: float = 0.0, warmup: int = 1
) -> float:
    """Linear warmup scheduler for the alpha mixing coefficient."""
    if step < warmup:
        progress = step / float(warmup)
        return (1.0 - progress) * alpha_start + progress * alpha_end
    return alpha_end


def linear_hl_warmup_scheduler(
    step: int, beta_end: float, beta_start: float = 0.0, warmup: int = 1
) -> float:
    """Half-life warmup scheduler for the slow-momentum beta3 parameter."""

    def beta_to_half_life(beta: float, eps: float = 1e-8) -> float:
        return math.log(0.5) / math.log(beta + eps) - 1.0

    def half_life_to_beta(half_life: float) -> float:
        return math.pow(0.5, 1.0 / (half_life + 1.0))

    if step < warmup:
        progress = step / float(warmup)
        return half_life_to_beta(
            (1.0 - progress) * beta_to_half_life(beta_start)
            + progress * beta_to_half_life(beta_end)
        )
    return beta_end


def _can_use_triton(
    param: torch.Tensor,
    grad: torch.Tensor,
    exp_avg_fast: Optional[torch.Tensor],
    exp_avg_slow: torch.Tensor,
    exp_avg_sq: torch.Tensor,
) -> bool:
    return (
        HAVE_TRITON
        and param.is_cuda
        and param.numel() > 0
        and param.dtype in _TRITON_SUPPORTED_DTYPES
        and grad.dtype in _TRITON_SUPPORTED_DTYPES
        and param.is_contiguous()
        and grad.is_contiguous()
        and exp_avg_slow.is_contiguous()
        and exp_avg_sq.is_contiguous()
        and (exp_avg_fast is None or exp_avg_fast.is_contiguous())
    )


class AdEMAMix(torch.optim.Optimizer):
    """AdEMAMix optimizer combining fast and slow gradient EMAs with decoupled weight decay.

    Uses a single-pass fused Triton kernel on CUDA (zero transient memory, fp32 accumulation)
    when ``fused`` is ``None`` (default) or ``True``, falling back to eager PyTorch on CPU,
    float64, or non-contiguous tensors.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float, float] = (0.9, 0.999, 0.9999),
        alpha: float = 5.0,
        beta3_warmup: Optional[int] = None,
        alpha_warmup: Optional[int] = None,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        fused: Optional[bool] = None,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 parameter: {betas[1]}")
        if not 0.0 <= betas[2] < 1.0:
            raise ValueError(f"Invalid beta3 parameter: {betas[2]}")
        if not 0.0 <= alpha:
            raise ValueError(f"Invalid alpha value: {alpha}")
        if fused is True and not HAVE_TRITON:
            raise RuntimeError("AdEMAMix fused=True requires Triton to be installed.")

        defaults = dict(
            lr=lr,
            betas=betas,
            alpha=alpha,
            beta3_warmup=beta3_warmup,
            alpha_warmup=alpha_warmup,
            eps=eps,
            weight_decay=weight_decay,
            step=0,
        )
        super().__init__(params, defaults)
        self.fused = fused

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            group["step"] += 1
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            beta1, beta2, beta3_final = group["betas"]
            beta3_warmup = group["beta3_warmup"]
            alpha_final = group["alpha"]
            alpha_warmup = group["alpha_warmup"]
            step = group["step"]

            bias_correction1 = 1.0 - (beta1**step)
            bias_correction2 = 1.0 - (beta2**step)
            inv_bias_correction1 = 1.0 / bias_correction1
            inv_sqrt_bias_correction2 = 1.0 / math.sqrt(bias_correction2)

            if alpha_warmup is not None and alpha_warmup > 0:
                alpha = linear_warmup_scheduler(
                    step, alpha_end=alpha_final, alpha_start=0.0, warmup=alpha_warmup
                )
            else:
                alpha = alpha_final

            if beta3_warmup is not None and beta3_warmup > 0:
                beta3 = linear_hl_warmup_scheduler(
                    step, beta_end=beta3_final, beta_start=beta1, warmup=beta3_warmup
                )
            else:
                beta3 = beta3_final

            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("AdEMAMix does not support sparse gradients.")

                state = self.state[param]

                if len(state) == 0:
                    if beta1 != 0.0:
                        state["exp_avg_fast"] = torch.zeros_like(
                            param, memory_format=torch.preserve_format
                        )
                    state["exp_avg_slow"] = torch.zeros_like(
                        param, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        param, memory_format=torch.preserve_format
                    )

                exp_avg_fast = state["exp_avg_fast"] if beta1 != 0.0 else None
                exp_avg_slow = state["exp_avg_slow"]
                exp_avg_sq = state["exp_avg_sq"]

                use_triton = self.fused is not False and _can_use_triton(
                    param, grad, exp_avg_fast, exp_avg_slow, exp_avg_sq
                )
                if self.fused is True and not use_triton:
                    raise RuntimeError(
                        "AdEMAMix fused=True requires contiguous CUDA float32/bfloat16/float16 "
                        "tensors."
                    )

                if use_triton:
                    num_elements = param.numel()
                    grid = (triton.cdiv(num_elements, _TRITON_BLOCK_SIZE),)
                    with torch.cuda.device(param.device):
                        _ademamix_step_kernel[grid](
                            param,
                            grad,
                            exp_avg_fast if exp_avg_fast is not None else exp_avg_slow,
                            exp_avg_slow,
                            exp_avg_sq,
                            num_elements,
                            lr,
                            beta1,
                            beta2,
                            beta3,
                            alpha,
                            inv_bias_correction1,
                            inv_sqrt_bias_correction2,
                            eps,
                            weight_decay,
                            HAS_EXP_AVG_FAST=(exp_avg_fast is not None),
                            BLOCK_SIZE=_TRITON_BLOCK_SIZE,
                            num_warps=8,
                            num_stages=1,
                        )
                else:
                    if exp_avg_fast is not None:
                        exp_avg_fast.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                        fast_term = exp_avg_fast
                    else:
                        fast_term = grad
                    exp_avg_slow.mul_(beta3).add_(grad, alpha=1.0 - beta3)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    denominator = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    update = (fast_term.div(bias_correction1) + alpha * exp_avg_slow) / denominator
                    update.add_(param, alpha=weight_decay)
                    param.add_(update, alpha=-lr)

        return loss
