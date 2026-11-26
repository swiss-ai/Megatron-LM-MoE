"""The optimizer geometry of DAiSY's reference direction.

DAiSY labels a trained document x by the first-order change of the target loss L_V caused by the optimizer step's
dependence on x's gradient g_x. For AdamW (the DAiSY paper) the step is -eta * P_t ⊙ m with a coordinatewise
preconditioner P_t = 1 / (sqrt(v_hat) + eps) held fixed, so the label is < P_t ⊙ grad L_V , g_x >.

For Muon (Megatron's TensorParallelMuon) a matrix W moves by -eta * s * O(B), where B is the momentum (Nesterov-combined
with the gradient), O is the Newton-Schulz orthogonalization (with Megatron's QKV / GLU splits) and s the scale factor.
Holding the momentum's linearization point fixed, as DAiSY holds Adam's second moment fixed, the first-order change of
L_V from adding g_x to the update's input is

    dL_V = -eta * < grad L_V , J_O(B)[g_x] >  =  -eta * < J_O(B)^T [grad L_V] , g_x >

so the reference matrix is K = J_O(B)^T [grad L_V], the vector-Jacobian product of the optimizer's own orthogonalization
map at the current momentum, computed by autograd through `TensorParallelMuon.orthogonalize` (the exact function the
optimizer applies: same splits, coefficients, step count, scale factors, fp32 matmul precision). One VJP per matrix per
target refresh (every R steps). Before the optimizer's first step (no momentum yet) the geometry is the identity.

With --optimizer dist_muon (LayerWiseDistributedOptimizer) each data-parallel rank holds the momentum of its own shard of
the matrices; every rank computes K for the matrices it owns, and an all-reduce (sum, zeros elsewhere) gives every rank
all of K. With --optimizer muon every rank owns every matrix and no reduction is needed.

`mode="identity"` skips the geometry (K = grad L_V): plain gradient alignment.
"""

import contextlib

import torch
import torch.distributed as dist


def _chained(optimizer):
    return list(getattr(optimizer, "chained_optimizers", [optimizer]))


def muon_state_map(optimizer):
    """{id(model_param): (TensorParallelMuon, momentum buffer or None)} for every Muon-managed matrix this rank owns."""
    out = {}
    for o in _chained(optimizer):
        inner = getattr(o, "optimizer", o)
        if type(inner).__name__ != "TensorParallelMuon":
            continue
        pairs = []
        if hasattr(o, "float16_groups"):
            for g16, g32 in zip(o.float16_groups, o.fp32_from_float16_groups):
                pairs += list(zip(g16, g32))
            for g in getattr(o, "fp32_from_fp32_groups", []):
                pairs += [(p, p) for p in g]
        else:
            for group in inner.param_groups:
                pairs += [(p, p) for p in group["params"]]
        for model_p, main_p in pairs:
            buf = inner.state.get(main_p, {}).get("momentum_buffer")
            out[id(model_p)] = (inner, buf)
    return out


def is_layer_wise(optimizer):
    return type(optimizer).__name__ == "LayerWiseDistributedOptimizer"


@contextlib.contextmanager
def _matmul_precision(prec):
    try:
        from emerging_optimizers import utils as eo_utils
        ctx = eo_utils.fp32_matmul_precision(prec)
    except Exception:  # noqa: BLE001 -- older/newer emerging_optimizers layout
        ctx = None
    if ctx is not None:
        with ctx:
            yield
        return
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(prec)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old)


def muon_vjp(inner, weight, momentum, grad):
    """K = J_O(momentum)^T [grad] for one matrix, through inner.orthogonalize (TP = 1: run with partition_dim None,
    which is the same math as the duplicated TP mode on one rank and keeps the graph free of collectives)."""
    X = momentum.detach().float().clone().requires_grad_(True)
    old_mode = inner.mode
    inner.mode = "blockwise"
    try:
        with torch.enable_grad(), _matmul_precision(getattr(inner, "fp32_matmul_prec", "medium")):
            Y = inner.orthogonalize(weight, X)
            (K,) = torch.autograd.grad(Y, X, grad_outputs=grad.float().reshape(Y.shape))
    finally:
        inner.mode = old_mode
    return K.reshape(weight.shape)


@torch.no_grad()
def reference_directions(optimizer, weights, grads, mode="muon_vjp", dp_group=None):
    """weights: {name: model param}, grads: {name: target gradient (every rank holds the full, DP-reduced gradient)}.
    -> ({name: reference K (fp32)}, info dict)."""
    info = {"mode": mode, "n": len(weights), "owned": 0, "no_momentum": 0, "not_owned_here": 0}
    if mode == "identity":
        return {n: grads[n].float() for n in weights}, info
    if mode != "muon_vjp":
        raise ValueError(f"unknown preconditioner mode {mode}")
    smap = muon_state_map(optimizer)
    layer_wise = is_layer_wise(optimizer)
    any_momentum = torch.tensor([0.0], device=next(iter(grads.values())).device)
    out = {}
    for n, w in weights.items():
        ent = smap.get(id(w))
        if ent is None:
            info["not_owned_here"] += 1
            out[n] = torch.zeros_like(grads[n], dtype=torch.float32) if layer_wise else grads[n].float()
            continue
        inner, buf = ent
        info["owned"] += 1
        if buf is None:
            info["no_momentum"] += 1
            out[n] = grads[n].float()
            continue
        any_momentum.fill_(1.0)
        out[n] = muon_vjp(inner, w, buf, grads[n])
    if layer_wise and dist.is_initialized():
        cnt = torch.tensor([float(info["owned"]), float(info["no_momentum"])], device=any_momentum.device)
        dist.all_reduce(cnt, group=dp_group)
        info["owned_all_ranks"], info["no_momentum_all_ranks"] = int(cnt[0]), int(cnt[1])   # owned_all_ranks == n
        dist.all_reduce(any_momentum, op=dist.ReduceOp.MAX, group=dp_group)
        if float(any_momentum) == 0.0:      # before the first optimizer step on every rank: identity geometry
            info["identity_fallback"] = True
            return {n: grads[n].float() for n in weights}, info
        for n in weights:                   # each matrix is owned by exactly one DP rank
            dist.all_reduce(out[n], group=dp_group)
    return out, info
