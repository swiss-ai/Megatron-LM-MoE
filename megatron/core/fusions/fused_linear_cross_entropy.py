# Copyright (c) 2026, Swiss AI Initiative.

"""Chunked fused output linear + cross-entropy (TP = 1).

Processes tokens in chunks to avoid full [tokens, vocab] logits:
- mode='recompute' (4 GEMMs): saves (row_max, inv_sum, target_grad) in forward, recomputes chunk
  logits in backward, supports arbitrary per-token grad_output, accumulates dW into main_grad.
- mode='forward' (3 GEMMs): computes dh and fp32 dW in forward with a 2-pass Triton kernel and
  scales by scalar c in backward (fastest; requires uniform grad_output = c * loss_mask).
"""

from typing import Optional, Tuple

import torch

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    from unittest.mock import MagicMock

    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()

try:
    import fused_weight_gradient_mlp_cuda
except ImportError:
    fused_weight_gradient_mlp_cuda = None

try:
    from transformer_engine.pytorch.module.base import get_dummy_wgrad as _te_get_dummy_wgrad
except ImportError:
    _te_get_dummy_wgrad = None


def _get_dummy_wgrad(weight: torch.Tensor) -> torch.Tensor:
    """Return a placeholder gradient tensor matching LinearWithGradAccumulation semantics."""
    zero = getattr(weight, "zero_out_wgrad", False)
    if _te_get_dummy_wgrad is not None:
        if zero:
            return _te_get_dummy_wgrad(list(weight.shape), weight.dtype, zero=True)
        return _te_get_dummy_wgrad(list(weight.shape), weight.dtype)
    if zero:
        return torch.zeros_like(weight)
    return torch.empty_like(weight)


def _ddp_main_grad(weight: torch.Tensor) -> Optional[torch.Tensor]:
    """Return weight.main_grad when DDP's main_grad protocol is active (excluding FSDP)."""
    if (
        hasattr(weight, "main_grad")
        and hasattr(weight, "grad_added_to_main_grad")
        and not hasattr(weight, "__fsdp_param__")
    ):
        return weight.main_grad
    return None


@triton.jit
def _ce_fwd_kernel(
    logits_ptr,
    target_ptr,
    loss_ptr,
    row_max_ptr,
    inv_sum_ptr,
    target_grad_ptr,
    stride_row,
    V,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    base = logits_ptr + row.to(tl.int64) * stride_row
    t = tl.load(target_ptr + row).to(tl.int64)
    valid = (t >= 0) & (t < V)
    offs = tl.arange(0, BLOCK_V)

    # Single-pass online softmax tracking both sum_all and sum_others (excluding target).
    m = tl.full((), float("-inf"), tl.float32)
    s_all = tl.zeros((), tl.float32)
    s_oth = tl.zeros((), tl.float32)
    for v0 in range(0, V, BLOCK_V):
        idx = v0 + offs
        in_bounds = idx < V
        x = tl.load(base + idx, mask=in_bounds, other=float("-inf")).to(tl.float32)
        block_m = tl.max(x, axis=0)
        m_new = tl.maximum(m, block_m)
        scale = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_new))
        e = tl.where(in_bounds & (m_new > float("-inf")), tl.exp(x - m_new), 0.0)
        s_all = s_all * scale + tl.sum(e, axis=0)
        is_target = valid & (idx.to(tl.int64) == t)
        s_oth = s_oth * scale + tl.sum(tl.where(is_target, 0.0, e), axis=0)
        m = m_new

    safe_t = tl.where(valid, t, 0)
    lt = tl.load(base + safe_t, mask=valid, other=m).to(tl.float32)
    z = tl.log(s_oth) - (lt - m)
    # Accurate softplus(z) = log1p(exp(z)) using Kahan's identity (matches torch softplus).
    u = tl.exp(z)
    y = 1.0 + u
    loss = tl.where(z > 20.0, z, tl.where(y == 1.0, u, tl.log(y) * (u / (y - 1.0))))
    inv_s = 1.0 / s_all
    tgrad = -s_oth * inv_s

    tl.store(loss_ptr + row, loss)
    tl.store(row_max_ptr + row, m)
    tl.store(inv_sum_ptr + row, inv_s)
    tl.store(target_grad_ptr + row, tgrad)


@triton.jit
def _ce_bwd_kernel(
    logits_ptr,
    target_ptr,
    grad_ptr,
    row_max_ptr,
    inv_sum_ptr,
    target_grad_ptr,
    stride_row,
    V,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    base = logits_ptr + row.to(tl.int64) * stride_row
    g = tl.load(grad_ptr + row).to(tl.float32)
    offs = tl.arange(0, BLOCK_V)
    if g == 0.0:
        zero = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
        for v0 in range(0, V, BLOCK_V):
            idx = v0 + offs
            tl.store(base + idx, zero, mask=idx < V)
    else:
        t = tl.load(target_ptr + row).to(tl.int64)
        m = tl.load(row_max_ptr + row).to(tl.float32)
        inv_s = tl.load(inv_sum_ptr + row).to(tl.float32)
        tgrad = tl.load(target_grad_ptr + row).to(tl.float32)
        for v0 in range(0, V, BLOCK_V):
            idx = v0 + offs
            in_bounds = idx < V
            x = tl.load(base + idx, mask=in_bounds, other=0.0).to(tl.float32)
            gr = tl.where(idx.to(tl.int64) == t, tgrad, tl.exp(x - m) * inv_s) * g
            tl.store(base + idx, gr.to(logits_ptr.dtype.element_ty), mask=in_bounds)


@triton.jit
def _ce_fwd_grad_kernel(
    logits_ptr,
    target_ptr,
    mask_ptr,
    loss_ptr,
    stride_row,
    V,
    BLOCK_V: tl.constexpr,
):
    """2-pass forward CE + in-place logit gradient scaled by loss_mask (for 3-GEMM mode)."""
    row = tl.program_id(0)
    base = logits_ptr + row.to(tl.int64) * stride_row
    t = tl.load(target_ptr + row).to(tl.int64)
    w = tl.load(mask_ptr + row).to(tl.float32)
    valid = (t >= 0) & (t < V)
    offs = tl.arange(0, BLOCK_V)

    # Pass 1: 1-pass online softmax tracking both sum_all and sum_others (excluding target).
    m = tl.full((), float("-inf"), tl.float32)
    s_all = tl.zeros((), tl.float32)
    s_oth = tl.zeros((), tl.float32)
    for v0 in range(0, V, BLOCK_V):
        idx = v0 + offs
        in_bounds = idx < V
        x = tl.load(base + idx, mask=in_bounds, other=float("-inf")).to(tl.float32)
        block_m = tl.max(x, axis=0)
        m_new = tl.maximum(m, block_m)
        scale = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_new))
        e = tl.where(in_bounds & (m_new > float("-inf")), tl.exp(x - m_new), 0.0)
        s_all = s_all * scale + tl.sum(e, axis=0)
        is_target = valid & (idx.to(tl.int64) == t)
        s_oth = s_oth * scale + tl.sum(tl.where(is_target, 0.0, e), axis=0)
        m = m_new

    safe_t = tl.where(valid, t, 0)
    lt = tl.load(base + safe_t, mask=valid, other=m).to(tl.float32)
    z = tl.log(s_oth) - (lt - m)
    u = tl.exp(z)
    y = 1.0 + u
    loss = tl.where(z > 20.0, z, tl.where(y == 1.0, u, tl.log(y) * (u / (y - 1.0))))
    tl.store(loss_ptr + row, loss)

    # Pass 2: overwrite logits with gradient * w (fast zero-fill when masked out).
    if w == 0.0:
        zero = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
        for v0 in range(0, V, BLOCK_V):
            idx = v0 + offs
            tl.store(base + idx, zero, mask=idx < V)
    else:
        inv_s = 1.0 / s_all
        tgrad = -s_oth * inv_s
        for v0 in range(0, V, BLOCK_V):
            idx = v0 + offs
            in_bounds = idx < V
            x = tl.load(base + idx, mask=in_bounds, other=0.0).to(tl.float32)
            gr = tl.where(idx.to(tl.int64) == t, tgrad, tl.exp(x - m) * inv_s) * w
            tl.store(base + idx, gr.to(logits_ptr.dtype.element_ty), mask=in_bounds)


def _wgrad_accum(
    h: torch.Tensor, d: torch.Tensor, buf: torch.Tensor, use_fused_wgrad: bool = True
) -> None:
    """Accumulate d^T @ h into buf ([V, H]) without extra [V, H] allocations when possible."""
    if buf.dtype == h.dtype:
        torch.addmm(buf, d.t(), h, out=buf)
        return
    if (
        use_fused_wgrad
        and fused_weight_gradient_mlp_cuda is not None
        and buf.dtype == torch.float32
        and buf.is_contiguous()
        and h.is_cuda
    ):
        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(h, d, buf)
        return
    buf.add_(torch.matmul(d.t(), h).to(buf.dtype))


class _FusedLinearCrossEntropy(torch.autograd.Function):
    """4-GEMM backward-recompute mode: lowest memory, exact for arbitrary grad_output."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        chunk_size: int,
        gradient_accumulation_fusion: bool,
    ) -> torch.Tensor:
        if not HAVE_TRITON:
            raise RuntimeError("fused_linear_cross_entropy requires Triton")
        N, _H = h.shape
        V = weight.shape[0]
        h = h.contiguous()
        target = target.contiguous()
        loss = torch.empty(N, dtype=torch.float32, device=h.device)
        row_max = torch.empty(N, dtype=torch.float32, device=h.device)
        inv_sum = torch.empty(N, dtype=torch.float32, device=h.device)
        target_grad = torch.empty(N, dtype=torch.float32, device=h.device)

        if N > 0:
            C = max(1, min(chunk_size, N))
            buf = torch.empty((C, V), dtype=h.dtype, device=h.device)
            for s in range(0, N, C):
                e = min(s + C, N)
                lc = buf[: e - s]
                torch.matmul(h[s:e], weight.t(), out=lc)
                _ce_fwd_kernel[(e - s,)](
                    lc,
                    target[s:e],
                    loss[s:e],
                    row_max[s:e],
                    inv_sum[s:e],
                    target_grad[s:e],
                    lc.stride(0),
                    V,
                    BLOCK_V=4096,
                    num_warps=8,
                )

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(h, weight, target, row_max, inv_sum, target_grad)
            ctx.chunk_size = chunk_size
            ctx.gradient_accumulation_fusion = gradient_accumulation_fusion
            ctx.main_grad = _ddp_main_grad(weight)
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
        h, weight, target, row_max, inv_sum, target_grad = ctx.saved_tensors
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not need_dh and not need_dw:
            return None, None, None, None, None

        N, H = h.shape
        V = weight.shape[0]
        use_main_grad = need_dw and ctx.main_grad is not None

        if N == 0:
            dx = torch.zeros_like(h) if need_dh else None
            if use_main_grad:
                weight.main_grad = ctx.main_grad
                weight.grad_added_to_main_grad = True
                dweight = _get_dummy_wgrad(weight)
            elif need_dw:
                dweight = torch.zeros_like(weight)
            else:
                dweight = None
            return dx, dweight, None, None, None

        g = grad_output.reshape(-1).contiguous()
        dx = torch.empty_like(h) if need_dh else None
        if use_main_grad:
            dw_buf: Optional[torch.Tensor] = ctx.main_grad
        elif need_dw:
            dw_buf = torch.zeros((V, H), dtype=torch.float32, device=h.device)
        else:
            dw_buf = None

        C = max(1, min(ctx.chunk_size, N))
        buf = torch.empty((C, V), dtype=h.dtype, device=h.device)
        for s in range(0, N, C):
            e = min(s + C, N)
            lc = buf[: e - s]
            torch.matmul(h[s:e], weight.t(), out=lc)
            _ce_bwd_kernel[(e - s,)](
                lc,
                target[s:e],
                g[s:e],
                row_max[s:e],
                inv_sum[s:e],
                target_grad[s:e],
                lc.stride(0),
                V,
                BLOCK_V=4096,
                num_warps=8,
            )
            if need_dh:
                torch.matmul(lc, weight, out=dx[s:e])
            if dw_buf is not None:
                _wgrad_accum(
                    h[s:e],
                    lc,
                    dw_buf,
                    use_fused_wgrad=ctx.gradient_accumulation_fusion,
                )

        if use_main_grad:
            weight.main_grad = ctx.main_grad
            weight.grad_added_to_main_grad = True
            dweight = _get_dummy_wgrad(weight)
        elif need_dw:
            assert dw_buf is not None
            dweight = dw_buf.to(weight.dtype)
        else:
            dweight = None
        return dx, dweight, None, None, None


class _FusedLinearCrossEntropyForwardGrad(torch.autograd.Function):
    """3-GEMM forward-grad mode: fastest; assumes uniform upstream grad_output = c * loss_mask."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        chunk_size: int,
        gradient_accumulation_fusion: bool,
    ) -> torch.Tensor:
        if not HAVE_TRITON:
            raise RuntimeError("fused_linear_cross_entropy requires Triton")
        N, H = h.shape
        V = weight.shape[0]
        h = h.contiguous()
        target = target.contiguous()
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        loss = torch.empty(N, dtype=torch.float32, device=h.device)

        if not need_dh and not need_dw:
            if N > 0:
                C = max(1, min(chunk_size, N))
                buf = torch.empty((C, V), dtype=h.dtype, device=h.device)
                row_max = torch.empty(N, dtype=torch.float32, device=h.device)
                inv_sum = torch.empty(N, dtype=torch.float32, device=h.device)
                target_grad = torch.empty(N, dtype=torch.float32, device=h.device)
                for s in range(0, N, C):
                    e = min(s + C, N)
                    lc = buf[: e - s]
                    torch.matmul(h[s:e], weight.t(), out=lc)
                    _ce_fwd_kernel[(e - s,)](
                        lc,
                        target[s:e],
                        loss[s:e],
                        row_max[s:e],
                        inv_sum[s:e],
                        target_grad[s:e],
                        lc.stride(0),
                        V,
                        BLOCK_V=4096,
                        num_warps=8,
                    )
            return loss

        maskf = mask.to(torch.float32).contiguous()
        dh = torch.empty_like(h) if need_dh else None
        dw = torch.zeros((V, H), dtype=torch.float32, device=h.device) if need_dw else None

        if N > 0:
            C = max(1, min(chunk_size, N))
            buf = torch.empty((C, V), dtype=h.dtype, device=h.device)
            for s in range(0, N, C):
                e = min(s + C, N)
                lc = buf[: e - s]
                torch.matmul(h[s:e], weight.t(), out=lc)
                _ce_fwd_grad_kernel[(e - s,)](
                    lc,
                    target[s:e],
                    maskf[s:e],
                    loss[s:e],
                    lc.stride(0),
                    V,
                    BLOCK_V=4096,
                    num_warps=8,
                )
                if dh is not None:
                    torch.matmul(lc, weight, out=dh[s:e])
                if dw is not None:
                    _wgrad_accum(h[s:e], lc, dw, use_fused_wgrad=gradient_accumulation_fusion)

        ctx.save_for_backward(dh, dw, maskf, weight)
        ctx.main_grad = _ddp_main_grad(weight)
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
        dh, dw, maskf, weight = ctx.saved_tensors
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not need_dh and not need_dw:
            return None, None, None, None, None, None

        g = grad_output.reshape(-1).float()
        c = g.sum() / maskf.sum().clamp_min(1.0)
        dx = (dh.float() * c).to(dh.dtype) if (need_dh and dh is not None) else None

        if need_dw and dw is not None:
            dw.mul_(c)
            if ctx.main_grad is not None:
                ctx.main_grad.add_(dw.to(ctx.main_grad.dtype))
                weight.main_grad = ctx.main_grad
                weight.grad_added_to_main_grad = True
                dweight = _get_dummy_wgrad(weight)
            else:
                dweight = dw.to(weight.dtype)
        else:
            dweight = None
        return dx, dweight, None, None, None, None


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int,
    gradient_accumulation_fusion: bool = True,
    *,
    loss_mask: Optional[torch.Tensor] = None,
    mode: str = "recompute",
) -> torch.Tensor:
    """Compute per-token CE loss [b, s] for hidden [s, b, H] and weight [V, H] in token chunks."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if mode not in ("recompute", "forward"):
        raise ValueError(f"Unsupported fused_linear_cross_entropy mode: {mode!r}")
    s, b, H = hidden.shape
    tgt = labels.transpose(0, 1).contiguous().reshape(-1)
    if mode == "forward" and loss_mask is not None:
        msk = loss_mask.transpose(0, 1).contiguous().reshape(-1)
        loss = _FusedLinearCrossEntropyForwardGrad.apply(
            hidden.reshape(s * b, H), weight, tgt, msk, chunk_size, gradient_accumulation_fusion
        )
    else:
        loss = _FusedLinearCrossEntropy.apply(
            hidden.reshape(s * b, H), weight, tgt, chunk_size, gradient_accumulation_fusion
        )
    return loss.view(s, b).transpose(0, 1).contiguous()
