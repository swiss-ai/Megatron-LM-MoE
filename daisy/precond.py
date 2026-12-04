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

md_decoupling (Megachonk's optimizer, megatron/core/optimizer/md_decoupling.py; `mode="md_vjp"`): a matrix holds
W_eff = W ⊙ Gm, a direction W on a row sphere times per-axis gains Gm = phi(r)[:, None] phi(c)[None, :]. One step:
grad -> G = Gm ⊙ grad (gradient of the bare W), momentum, U = O(B) (Newton-Schulz with Megatron's QKV/GLU splits and
the fan-in scale), W <- normalize_rows(W - eta_m U); gains r, c by Adam; W_eff <- W ⊙ phi(r') phi(c'). To first order
in x's gradient g_x (momentum, Adam's v and the sphere point held fixed), the change of L_V is -eta_m c_m < K, g_x >
with
    K = K_dir + (eta_g c_g / eta_m c_m) K_gain,
    K_dir  = Gm ⊙ J_O(B)^T [ P_W (Gm ⊙ grad L_V) ]     P_W: the row sphere's tangent projection at W (the
                                                       normalization's derivative), J_O: the update map's Jacobian
    K_gain = W_eff ⊙ (u[:, None] + v[None, :]),  u = rho_r ⊙ grad_r L_V / D_r,  rho = phi'/phi,
             grad_r L_V = rho_r ⊙ sum_j (W_eff ⊙ grad L_V)_ij,  D = sqrt(v_hat) + eps (the gains' Adam), same for c
    c_m = (1 - beta)(1 + beta) (Nesterov) or (1 - beta), c_g = (1 - beta1) / (1 - beta1^step), eta: the groups' LRs.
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


def md_state_map(optimizer):
    """{id(model_param): (MDDecoupling, main param, param group)} for every md_decoupling-managed matrix this rank
    owns (the optimizer state is keyed by the fp32 main param)."""
    out = {}
    for o in _chained(optimizer):
        inner = getattr(o, "optimizer", o)
        if "MDDecoupling" not in type(inner).__name__:
            continue
        group_of = {id(q): g for g in inner.param_groups for q in g["params"]}
        pairs = []
        if hasattr(o, "float16_groups"):
            for g16, g32 in zip(o.float16_groups, o.fp32_from_float16_groups):
                pairs += list(zip(g16, g32))
            for g in getattr(o, "fp32_from_fp32_groups", []):
                pairs += [(q, q) for q in g]
        else:
            for group in inner.param_groups:
                pairs += [(q, q) for q in group["params"]]
        for model_p, main_p in pairs:
            if id(main_p) in group_of:
                out[id(model_p)] = (inner, main_p, group_of[id(main_p)])
    return out


def _md_flags(inner, p):
    is_embedding = getattr(p, "is_embedding_or_output_parameter", False)
    is_router = getattr(p, "is_router", False)
    return dict(is_qkv=inner.is_qkv_fn(p), is_out_proj=getattr(p, "is_out_proj", False), is_embedding=is_embedding,
                is_router=is_router, mode=inner._resolve_mode(is_embedding, is_router))


def md_gain_multiplier(inner, p, state):
    """Gm = phi(row gain)[:, None] * phi(col gain)[None, :] (ones without gains) and the phi'/phi factors."""
    lay = inner._gain_layout(p)
    if state.get("flat_gain") is not None:
        raise NotImplementedError("md_vjp: flat gains")
    Gm = torch.ones_like(p, dtype=torch.float32)
    rho = {}
    for name, bk in (("row_gain", "row_bk"), ("col_gain", "col_bk")):
        g = state.get(name)
        if g is None:
            continue
        ph = inner._phi(g.float())
        if not inner.gains_no_clamp_min:
            ph = ph.clamp_min(1e-8)
        Gm = Gm * ph[lay[bk]]
        dphi = inner._phi_prime(g.float())
        rho[name] = (dphi if torch.is_tensor(dphi) else torch.full_like(ph, float(dphi))) / ph
    return Gm, rho, lay


def md_update_map(inner, p, X, flags):
    """The direction update U = O(X) of md_decoupling for one matrix (TP = 1, no collectives in the graph)."""
    old = inner.tp_mode
    inner.tp_mode = "blockwise"
    try:
        U = inner._orthogonalize_param(p, X, is_qkv=flags["is_qkv"],
                                       use_radius_scale=inner._use_radius_scale(flags["mode"], flags["is_router"]),
                                       is_merged_offload_expert=False, is_router=flags["is_router"])
    finally:
        inner.tp_mode = old
    rs = inner._resolve_radius_scale(flags["is_out_proj"])
    if rs != 1.0 and not inner.normalize_update_to_weight_norm:
        U = U * rs
    return U


def md_reference(inner, p, group, grad_eff, lin_point=None, parts=False):
    """K for one md_decoupling matrix (module docstring). p: the fp32 main param (W_eff), grad_eff: grad L_V w.r.t.
    W_eff. lin_point: the update map's input to linearize at (default: the momentum buffer exp_avg). None when the
    matrix has no momentum yet."""
    state = inner.state.get(p, {})
    B = state.get("exp_avg") if lin_point is None else lin_point
    if B is None:
        return None
    flags = _md_flags(inner, p)
    if flags["mode"] not in (None, "row"):
        raise NotImplementedError(f"md_vjp: hypersphere mode {flags['mode']}")
    if inner.hypersphere_tangential_grad:
        raise NotImplementedError("md_vjp: --hypersphere-tangential-grad")
    Gm, rho, lay = md_gain_multiplier(inner, p, state)
    pf = p.detach().float()
    gV = grad_eff.float()
    W = pf / Gm
    w = Gm * gV
    if flags["mode"] == "row":                                   # tangent of the row sphere at W
        w = w - W * ((W * w).sum(1, keepdim=True) / (W * W).sum(1, keepdim=True).clamp_min(inner.hypersphere_eps))
    X = B.detach().float().clone().requires_grad_(True)
    with torch.enable_grad(), _matmul_precision(getattr(inner, "fp32_matmul_prec", "medium")):
        U = md_update_map(inner, p, X, flags)
        (Kd,) = torch.autograd.grad(U, X, grad_outputs=w.reshape(U.shape))
    K_dir = Gm * Kd.reshape(p.shape)
    beta = group.get("momentum_beta", group.get("beta1", 0.95))
    c_m = (1 - beta) * (1 + beta) if inner.use_nesterov else (1 - beta)
    eta_m = float(group["lr"])
    K_gain = torch.zeros_like(K_dir)
    ratio = 0.0
    if rho:
        beta1, beta2 = inner.gains_betas
        step = int(group["step"]) + 1                            # the next step's bias corrections
        bc1, bc2 = 1 - beta1 ** step, 1 - beta2 ** step
        c_g, eta_g = (1 - beta1) / bc1, float(inner._gains_lr(group))
        ratio = (eta_g * c_g) / max(eta_m * c_m, 1e-30)
        WG = pf * gV
        for name, sum_dim, bk in (("row_gain", lay["row_sum"], "row_bk"), ("col_gain", lay["col_sum"], "col_bk")):
            if name not in rho:
                continue
            grad_gain = rho[name] * WG.sum(sum_dim)
            D = state[f"{name}_v"].float().sqrt() / bc2 ** 0.5 + inner.gains_eps
            K_gain = K_gain + pf * (rho[name] * grad_gain / D)[lay[bk]]
    K = K_dir + ratio * K_gain
    if parts:
        return K, {"dir": K_dir, "gain": K_gain, "ratio": ratio, "eta_m": eta_m, "c_m": c_m}
    return K


def md_simulated_step(inner, p, group, grad, dtype=None):
    """W_eff after one md_decoupling step of matrix p with gradient `grad`, run by the optimizer's own methods on copies
    of p and its state (p, its state and the group are untouched); dtype=torch.float64 runs the copy in double."""
    dt = dtype or p.dtype
    q = p.detach().to(dt).clone()
    q.__dict__.update(p.__dict__)                    # is_qkv / is_out_proj / partition_dim ... flags
    q.grad = grad.detach().clone().to(dt)
    inner.state[q] = {k: (v.to(dt).clone() if torch.is_tensor(v) and v.is_floating_point() else
                          (v.clone() if torch.is_tensor(v) else v)) for k, v in inner.state[p].items()}
    g = dict(group)
    g["step"] = group["step"] + 1
    g["params"] = [q]
    try:
        with torch.no_grad():
            gain_grads = inner._preprocess_gains(q) if hasattr(inner, "_preprocess_gains") else None
            inner._param_step(q, g)
            if gain_grads:
                inner._gains_step(q, g, gain_grads)
                inner._apply_gains(q)
    finally:
        del inner.state[q]
    return q.detach()


def md_step_fd_check(inner, p, group, seed=0, rel_eps=1e-3):
    """d/de < G, W_eff'(e E) > at e = 0 by central differences of the simulated step, against -eta_m c_m < K(G), E >
    from md_reference linearized where the simulated step is (momentum input beta^2 m at a zero gradient, gains' v
    scaled by beta2). Agreement up to O(lr) terms (the step's own movement of W and the gains)."""
    dev = p.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    G = torch.randn(p.shape, device=dev, generator=gen)
    E = torch.randn(p.shape, device=dev, generator=gen)
    state = inner.state[p]
    beta = group.get("momentum_beta", group.get("beta1", 0.95))
    m = state["exp_avg"].float()
    lin = beta * beta * m if inner.use_nesterov else beta * m
    E = E * (rel_eps * float(lin.norm()) / float(E.norm()))    # small against the update map's input (linear regime)
    v_saved = {k: state[k] for k in ("row_gain_v", "col_gain_v") if k in state}
    try:
        for k in v_saved:                                    # the step's v at a zero gradient
            state[k] = v_saved[k] * inner.gains_betas[1]
        K, parts = md_reference(inner, p, group, G, lin_point=lin, parts=True)
    finally:
        for k, v in v_saved.items():
            state[k] = v
    fds = {}
    # the optimizer runs Newton-Schulz at its own fp32_matmul_prec ("medium": bf16-level products), whose rounding
    # swamps a small perturbation: the simulated steps use "highest" (as the dense Muon check does)
    old_prec = getattr(inner, "fp32_matmul_prec", None)
    inner.fp32_matmul_prec = "highest"
    try:
        with _matmul_precision("highest"):
            for tag, k in (("highest_0.1x", 0.1), ("highest_1x", 1.0), ("highest_10x", 10.0)):
                wp = md_simulated_step(inner, p, group, k * E)
                wm = md_simulated_step(inner, p, group, -k * E)
                fds[tag] = float((G.double() * (wp.double() - wm.double())).sum()) / (2.0 * k)
    finally:
        if old_prec is not None:
            inner.fp32_matmul_prec = old_prec
    fd, fd10 = fds.get("highest_1x"), fds.get("highest_10x")
    pred = -parts["eta_m"] * parts["c_m"] * float((K.double() * E.double()).sum())
    pred_dir = -parts["eta_m"] * parts["c_m"] * float((parts["dir"].double() * E.double()).sum())
    # the update map alone: VJP through md_update_map vs central differences of U at the same linearization point
    flags = _md_flags(inner, p)
    X = lin.detach().float().clone().requires_grad_(True)
    with torch.enable_grad(), _matmul_precision("highest"):
        U = md_update_map(inner, p, X, flags)
        (KU,) = torch.autograd.grad(U, X, grad_outputs=G.reshape(U.shape))
    with torch.no_grad(), _matmul_precision("highest"):
        Up = md_update_map(inner, p, lin + E, flags)
        Um = md_update_map(inner, p, lin - E, flags)
    u_fd = float((G.double() * (Up.double() - Um.double())).sum()) / 2.0
    u_vjp = float((KU.double() * E.double()).sum())
    ref = fd
    return {"fd": fd, "fd_10x": fd10, "fds": fds, "pred": pred, "pred_dir_only": pred_dir,
            "rel_err": abs(ref - pred) / max(abs(ref), 1e-30), "U_fd": u_fd, "U_vjp": u_vjp,
            "gain_ratio": parts["ratio"], "norm_dir": float(parts["dir"].norm()),
            "norm_gain_scaled": float(parts["ratio"] * parts["gain"].norm()),
            "group": {k: (v if isinstance(v, (int, float, bool, str)) or v is None else str(type(v)))
                      for k, v in group.items() if k != "params"},
            "flags": {k: v for k, v in flags.items()}, "shape": list(p.shape),
            "state_keys": sorted(inner.state[p].keys()), "norm_lin": float(lin.norm()), "norm_E": float(E.norm()),
            "row_norm_W": float((p.float() / md_gain_multiplier(inner, p, inner.state[p])[0]).norm(dim=1).mean())}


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
def reference_directions(optimizer, weights, grads, mode="muon_vjp", dp_group=None, expert_dp_group=None):
    """weights: {name: model param}, grads: {name: target gradient (every rank holds the full, DP-reduced gradient)}.
    -> ({name: reference K (fp32)}, info dict). Expert-parallel weights (param.allreduce False) are owned within the
    expert data-parallel group (LayerWiseDistributedOptimizer) and reduced over expert_dp_group."""
    info = {"mode": mode, "n": len(weights), "owned": 0, "no_momentum": 0, "not_owned_here": 0}
    if mode == "identity":
        return {n: grads[n].float() for n in weights}, info
    if mode not in ("muon_vjp", "md_vjp"):
        raise ValueError(f"unknown preconditioner mode {mode}")
    if mode == "md_vjp":
        mmap = md_state_map(optimizer)
        smap = {}
        for k, (inner, main_p, group) in mmap.items():
            smap[k] = (inner, (main_p, group))
    else:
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
        if mode == "md_vjp":
            main_p, group = buf
            K = md_reference(inner, main_p, group, grads[n])
            if K is None:
                info["no_momentum"] += 1
                out[n] = grads[n].float()
                continue
            any_momentum.fill_(1.0)
            out[n] = K
            continue
        if buf is None:
            info["no_momentum"] += 1
            out[n] = grads[n].float()
            continue
        any_momentum.fill_(1.0)
        out[n] = muon_vjp(inner, w, buf, grads[n])
    if layer_wise and dist.is_initialized():
        cnt = torch.tensor([float(info["owned"]), float(info["no_momentum"])], device=any_momentum.device)
        dist.all_reduce(cnt, group=dp_group)
        info["owned_all_ranks"], info["no_momentum_all_ranks"] = int(cnt[0]), int(cnt[1])
        # each matrix should be owned by exactly one rank of its reduction group; a matrix no rank owns (not managed
        # by md_decoupling / Muon) keeps K = 0, as before 2026-12-04 -- logged, not fatal, so the dense labels stay
        # those of the runs started earlier
        dev = any_momentum.device
        names = list(weights)
        expert = [not getattr(weights[n], "allreduce", True) for n in names]
        if any(expert) and expert_dp_group is None:
            raise RuntimeError("reference_directions: expert-parallel weights need expert_dp_group")
        own = torch.tensor([1.0 if id(weights[n]) in smap else 0.0 for n in names], device=dev)
        own_d = own * torch.tensor([0.0 if e else 1.0 for e in expert], device=dev)
        own_e = own - own_d
        dist.all_reduce(own_d, group=dp_group)
        if any(expert):
            dist.all_reduce(own_e, group=expert_dp_group)
        own_all = own_d + own_e
        bad = [n for n, c in zip(names, own_all.tolist()) if c != 1.0]
        info["n_expert"] = int(sum(expert))
        info["n_not_owned_once"] = len(bad)
        if bad:
            info["not_owned_once"] = [(n, own_all[names.index(n)].item()) for n in bad[:10]]
        dist.all_reduce(any_momentum, op=dist.ReduceOp.MAX, group=dp_group)
        if float(any_momentum) == 0.0:      # before the first optimizer step on every rank: identity geometry
            info["identity_fallback"] = True
            return {n: grads[n].float() for n in weights}, info
        for n, e in zip(names, expert):     # each matrix is owned by exactly one rank of its group
            dist.all_reduce(out[n], group=expert_dp_group if e else dp_group)
    return out, info
