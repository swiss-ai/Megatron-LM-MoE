# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Output layer + cross entropy without materialising the full logits (training, TP = 1).

Tokens are processed in chunks of CHUNK rows. For each chunk a bf16 GEMM writes the logits into one
reused [CHUNK, V] buffer, a Triton kernel computes the per-token loss and overwrites the logits with
their gradient (softmax minus one-hot, times the loss mask), and two GEMMs give dh and accumulate dW
in fp32.

The gradient is computed in the forward. This is valid because the training loss is
Σ loss_i · mask_i times scalar factors, so the incoming gradient is mask_i · c with one scalar c per
micro-batch. The backward computes c on the device and scales dh and dW by it. A loss that weights
tokens differently must not use this path.

MEGATRON_FUSED_LINEAR_CE=1 switches it on (off by default), and GPTModel uses it only where it
computes the same thing (see GPTModel._postprocess). FUSED_LINEAR_CE_CHUNK sets the chunk size
(default 4096).
"""
import os
from typing import Any

import torch

CHUNK = int(os.environ.get("FUSED_LINEAR_CE_CHUNK", "4096"))
_KERNEL = None


def enabled() -> bool:
    """True if MEGATRON_FUSED_LINEAR_CE=1."""
    return os.environ.get("MEGATRON_FUSED_LINEAR_CE", "0") == "1"


def _ce_rows_kernel() -> Any:
    """The Triton kernel, built on first use (Triton is imported only when the fused path runs)."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def ce_rows(logits_ptr, target_ptr, mask_ptr, loss_ptr, stride_row, V, BLOCK_V: tl.constexpr):
        row = tl.program_id(0)
        base = logits_ptr + row.to(tl.int64) * stride_row
        t = tl.load(target_ptr + row).to(tl.int32)
        w = tl.load(mask_ptr + row).to(tl.float32)
        offs = tl.arange(0, BLOCK_V)
        # pass 1: row maximum (fp32 of the stored logits)
        mx = tl.full((BLOCK_V,), float("-inf"), tl.float32)
        for v0 in range(0, V, BLOCK_V):
            x = tl.load(base + v0 + offs, mask=v0 + offs < V, other=float("-inf")).to(tl.float32)
            mx = tl.maximum(mx, x)
        m = tl.max(mx, axis=0)
        # pass 2: sums of exp(l - m), over all entries and over all entries but the target
        s_all = tl.zeros((BLOCK_V,), tl.float32)
        s_oth = tl.zeros((BLOCK_V,), tl.float32)
        for v0 in range(0, V, BLOCK_V):
            idx = v0 + offs
            x = tl.load(base + idx, mask=idx < V, other=float("-inf")).to(tl.float32)
            e = tl.exp(x - m)
            s_all += e
            s_oth += tl.where(idx == t, 0.0, e)
        S = tl.sum(s_all, axis=0)
        So = tl.sum(s_oth, axis=0)
        lt = tl.load(base + t).to(tl.float32)
        z = tl.log(So) - (lt - m)
        loss = tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z)))  # softplus (torch: threshold 20)
        tl.store(loss_ptr + row, loss)
        # pass 3: gradient (softmax, target entry -S_o / S) times the loss mask, over the logits
        inv = 1.0 / S
        tgrad = -So * inv
        for v0 in range(0, V, BLOCK_V):
            idx = v0 + offs
            x = tl.load(base + idx, mask=idx < V, other=0.0).to(tl.float32)
            gr = tl.where(idx == t, tgrad, tl.exp(x - m) * inv) * w
            tl.store(base + idx, gr.to(logits_ptr.dtype.element_ty), mask=idx < V)

    _KERNEL = ce_rows
    return _KERNEL


def _wgrad_accum(h: torch.Tensor, d: torch.Tensor, buf: torch.Tensor) -> None:
    """buf (fp32 [V, H]) += dᵀ · h, as the output layer accumulates its weight gradient."""
    try:
        import fused_weight_gradient_mlp_cuda
    except ImportError:
        buf.add_(torch.matmul(d.t(), h).float())
        return
    fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(h, d, buf)


class _FusedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, h: torch.Tensor, weight: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        # h [N, H], weight [V, H] (same dtype), target [N] integer, mask [N]
        N, H = h.shape
        V = weight.shape[0]
        h = h.contiguous()
        target = target.contiguous()
        maskf = mask.to(torch.float32).contiguous()
        loss = torch.empty(N, dtype=torch.float32, device=h.device)
        dh = torch.empty_like(h)
        dw = torch.zeros((V, H), dtype=torch.float32, device=h.device)
        C = max(1, min(CHUNK, N))
        buf = torch.empty((C, V), dtype=h.dtype, device=h.device)
        kernel = _ce_rows_kernel()
        for s in range(0, N, C):
            e = min(s + C, N)
            lc = buf[: e - s]
            torch.matmul(h[s:e], weight.t(), out=lc)
            kernel[(e - s,)](
                lc, target[s:e], maskf[s:e], loss[s:e], lc.stride(0), V, BLOCK_V=4096, num_warps=8
            )
            torch.matmul(lc, weight, out=dh[s:e])
            _wgrad_accum(h[s:e], lc, dw)
        ctx.save_for_backward(dh, dw, maskf)
        ctx.weight = weight
        return loss

    @staticmethod
    def backward(ctx, g: torch.Tensor) -> tuple:
        dh, dw, maskf = ctx.saved_tensors
        weight = ctx.weight
        g = g.reshape(-1).float()
        c = g.sum() / maskf.sum().clamp_min(1.0)  # 0-dim device tensor, no synchronisation
        dx = (dh.float() * c).to(dh.dtype)
        dw.mul_(c)
        if hasattr(weight, "main_grad") and hasattr(weight, "grad_added_to_main_grad"):
            # As LinearWithGradAccumulationAndAsyncCommunication: the gradient goes into main_grad
            # and the returned .grad is a placeholder that DistributedDataParallel's hook skips.
            # With weights shared with the embedding (zero_out_wgrad) the hook does add .grad, so
            # the placeholder must be zero.
            weight.main_grad.add_(dw)
            weight.grad_added_to_main_grad = True
            if getattr(weight, "zero_out_wgrad", False):
                dweight = torch.zeros_like(weight)
            else:
                dweight = torch.empty_like(weight)
        else:
            dweight = dw.to(weight.dtype)
        return dx, dweight, None, None


def fused_linear_cross_entropy(
    hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, loss_mask: torch.Tensor
) -> torch.Tensor:
    """Per-token cross entropy of logits = hidden · weightᵀ without materialising all logits.

    Args:
        hidden (Tensor): [s, b, H], the input of the output layer.
        weight (Tensor): [V, H], the weight of the output layer (no bias).
        labels (Tensor): [b, s], target token ids.
        loss_mask (Tensor): [b, s], the mask the training loss multiplies the per-token losses with.

    Returns:
        Tensor: the loss [b, s] in fp32, as LanguageModule.compute_language_model_loss returns it.
    """
    s, b, H = hidden.shape
    tgt = labels.transpose(0, 1).reshape(-1)
    msk = loss_mask.transpose(0, 1).reshape(-1)
    loss = _FusedLinearCrossEntropy.apply(hidden.reshape(s * b, H), weight, tgt, msk)
    return loss.view(s, b).transpose(0, 1).contiguous()
