"""Sample MuonMD gradient L2 norms without retaining the vocabulary matrices."""

import torch

_NAMES = ("embedding", "lm_head", "final_rmsnorm_gain", "lm_head_row_gain", "lm_head_col_gain")
_active = False
_stats = {}
_undo_clip = 1.0


def set_active(enabled: bool) -> None:
    """Start a fresh optimizer step, discarding any skipped attempt."""
    global _active, _undo_clip
    _stats.clear()
    _undo_clip = 1.0
    _active = enabled


def is_active() -> bool:
    """Whether this optimizer step is sampled."""
    return _active


def _record(name, grad, sharded, scale=1.0):
    norm = torch.linalg.vector_norm(grad.detach(), dtype=torch.float32)
    _stats[name] = ((norm.double() * scale).reshape(()).square(), sharded)


def record_parameters(parameters, total_norm, max_norm, use_decoupled_grad=False):
    """Read unscaled master gradients before clipping or hypersphere preprocessing."""
    global _undo_clip
    if not _active:
        return
    from .md_decoupling import _tp_partition_dim

    for param in parameters:
        if getattr(param, "is_md_embedding_parameter", False):
            name = "embedding"
        elif getattr(param, "is_md_output_parameter", False):
            name = "lm_head"
        elif getattr(param, "is_md_final_norm_parameter", False):
            name = "final_rmsnorm_gain"
        else:
            continue
        grad = getattr(param, "decoupled_grad", None) if use_decoupled_grad else param.grad
        if grad is None:
            continue
        _record(name, grad, _tp_partition_dim(param) is not None)
        if name == "lm_head" and max_norm > 0:
            # Invert clip_grad_by_total_norm_fp32 only for derived gain diagnostics.
            ratio = (total_norm + 1.0e-6) / max_norm
            _undo_clip = ratio.clamp_min(1.0) if torch.is_tensor(ratio) else max(1.0, ratio)


def record_head_gains(gain_grads, partition_dim):
    """Gain gradients are linear in the clipped weight gradient, after TP sync and chain rule."""
    if not _active or not gain_grads:
        return
    for axis, key in enumerate(("row_gain", "col_gain")):
        if key in gain_grads:
            _record("lm_head_" + key, gain_grads[key], partition_dim == axis, _undo_clip)


def collect(device, tp_size: int) -> dict[str, float]:
    """Sum TP shards and average replicated copies across ranks owning each parameter."""
    if not _active:
        return {}
    # One TP shard contributes 1/TP of a logical copy. Non-owners (PP or
    # layer-wise optimizer sharding) contribute neither a norm nor a count.
    packed = torch.zeros((len(_NAMES), 2), device=device, dtype=torch.float64)
    for i, name in enumerate(_NAMES):
        if name in _stats:
            squared, sharded = _stats[name]
            packed[i, 0] = squared
            packed[i, 1] = 1.0 / tp_size if sharded else 1.0
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(packed)
    set_active(False)
    return {
        "md_grad_norm/" + name: (squared / copies) ** 0.5
        for name, (squared, copies) in zip(_NAMES, packed.tolist())
        if copies
    }
