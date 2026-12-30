"""Label gates: the utility label of every trained document, read off Megatron's ordinary training backward pass.

For a gated linear layer y = W a (weight W of shape [out, in], per-token input a_t, output gradient g_t = dL/dy_t),

    y_layer(doc) = < M , grad_W L |_doc >  =  sum_{t in doc} g_t^T M a_t

where M is the layer's reference direction: the target gradient seen through the optimizer's geometry
(daisy/precond.py). The label of a document is the sum over its tokens and over all gated layers. With document-masked
attention (Megatron's THD packing, --dataloader-inter-document-masking) the per-document sums are exact.

Implementation: a forward hook on each gated module wraps its output in `_LabelGate`, which is the identity in the
forward and in the backward, and as a side effect adds s_t = g_t^T M a_t into a per-token accumulator of the current
micro-batch. Weight and input gradients are untouched, so training is bit-identical with and without gates.

Gated modules: every linear layer inside the transformer blocks (decoder.layers.*) -- TE linears (with the fused input
norm of TELayerNormColumnParallelLinear recomputed in the hook) and Megatron's local Column/RowParallelLinear. The
embedding and the output layer are not gated (as in the DAiSY release). TP = 1 is assumed (asserted at attach time).

MoE routers and routed experts (moe=True, --daisy-gate-moe, 2026-12-04). Without it the router weights (not Linear
modules) and the routed experts' grouped GEMMs are not gated. With it:
  router   logits z_t = W_r x_t (RouterGatingLinearFunction): the router's `gating` method is wrapped and its logits
           pass through _LabelGate with the gating input, s_t = g_t^T M_r x_t, in token order like the linears.
  experts  TEGroupedMLP's linear_fc1 / linear_fc2 (TE GroupedLinear, one weight_i per local expert, rows grouped by
           expert after the dispatch): _GroupedLabelGate adds s_r = g_r^T M_{e(r)} a_r per dispatched row r (a
           (token, expert) copy) into a per-layer row accumulator. The rows live on the expert's EP rank in dispatch
           order, so the terms travel back to their token's rank through the dispatch's own backward: the latent
           hidden states get TAG_COLS zero columns before the dispatcher's permute (_TagRows; the dispatcher's shape
           records are reset to the untagged shape so the combine is unchanged), the experts drop them before fc1
           (_StripRows), and in the backward _StripRows puts each row's s_r into the first extra column. The
           dispatch's backward (all-to-all back, then the permute's backward, which sums a token's top-k copies)
           brings sum_k s_{t,e_k} to token t, where _TagRows adds it to the sink. The extra columns are zeros in the
           forward and are removed before any weight sees them, so training values and weight gradients are
           unchanged; they are added only on labelled micro-batches (every EP rank labels the same micro-batches, so
           the all-to-all shapes agree). The carried value is rounded to the activation dtype (bf16) once per row.
"""

from collections import OrderedDict

import torch

GATED_CLASS_NAMES = {
    "TELinear", "TEColumnParallelLinear", "TERowParallelLinear", "TELayerNormColumnParallelLinear",
    "ColumnParallelLinear", "RowParallelLinear", "Linear",
}
FUSED_NORM_CLASS_NAMES = {"TELayerNormColumnParallelLinear"}
TAG_COLS = 16          # extra dispatched columns on labelled micro-batches (16 keeps bf16 rows 32-byte aligned)


class _Sink:
    """Per-micro-batch accumulator of the per-token label terms (fp32, one entry per token of the flattened batch)."""

    __slots__ = ("acc", "n_adds")

    def __init__(self, n_tokens, device):
        self.acc = torch.zeros(n_tokens, dtype=torch.float32, device=device)
        self.n_adds = 0

    def add(self, s):
        self.acc.add_(s.reshape(-1).float())
        self.n_adds += 1


class _LabelGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, a, M, sink):
        ctx.sink = sink
        ctx.save_for_backward(a, M)
        return y.view_as(y)

    @staticmethod
    def backward(ctx, g):
        a, M = ctx.saved_tensors
        with torch.no_grad():
            g2 = g.reshape(-1, g.shape[-1])
            a2 = a.reshape(-1, a.shape[-1]).to(g2.dtype)
            Mc = M.to(g2.dtype)
            if Mc.shape[0] <= Mc.shape[1]:            # (tok, out) intermediate
                s = ((a2 @ Mc.T).float() * g2.float()).sum(-1)
            else:                                      # (tok, in) intermediate
                s = ((g2 @ Mc).float() * a2.float()).sum(-1)
            ctx.sink.add(s)
        return g, None, None, None


def _row_terms(g2, a2, M):
    """s_r = g_r^T M a_r for rows of g2 [n, out], a2 [n, in], M [out, in] (fp32 result)."""
    Mc = M.to(g2.dtype)
    if Mc.shape[0] <= Mc.shape[1]:
        return ((a2 @ Mc.T).float() * g2.float()).sum(-1)
    return ((g2 @ Mc).float() * a2.float()).sum(-1)


class _GroupedLabelGate(torch.autograd.Function):
    """Identity on a grouped GEMM's output y [rows, out]; in the backward adds s_r = g_r^T M_e a_r into rows.acc, with
    the rows grouped by local expert e in `splits` order (TE GroupedLinear's m_splits)."""

    @staticmethod
    def forward(ctx, y, a, rows, splits, *Ms):
        ctx.rows, ctx.splits = rows, list(splits)
        ctx.save_for_backward(a, *Ms)
        return y.view_as(y)

    @staticmethod
    def backward(ctx, g):
        a, *Ms = ctx.saved_tensors
        with torch.no_grad():
            g2 = g.reshape(-1, g.shape[-1])
            a2 = a.reshape(-1, a.shape[-1]).to(g2.dtype)
            s = torch.zeros(g2.shape[0], dtype=torch.float32, device=g2.device)
            off = 0
            for M, n in zip(Ms, ctx.splits):
                if n:
                    s[off:off + n] = _row_terms(g2[off:off + n], a2[off:off + n], M)
                off += n
            ctx.rows.add(s)
        return (g, None, None, None) + (None,) * len(Ms)


class _TagRows(torch.autograd.Function):
    """Token side, before the dispatcher's permute: [h, 0 (TAG_COLS)]. Backward: column 0 of the extra block (the
    expert-side label terms of the token's routed copies, summed by the permute's backward) -> sink; h gets its own
    gradient."""

    @staticmethod
    def forward(ctx, h, sink):
        ctx.sink, ctx.H = sink, h.shape[-1]
        return torch.cat([h, h.new_zeros(h.shape[:-1] + (TAG_COLS,))], dim=-1)

    @staticmethod
    def backward(ctx, g):
        ctx.sink.add(g[..., ctx.H].float())
        return g[..., :ctx.H].contiguous(), None


class _StripRows(torch.autograd.Function):
    """Expert side, before fc1: drop the TAG_COLS columns. Backward: the rows' label terms into extra column 0."""

    @staticmethod
    def forward(ctx, x, rows):
        ctx.rows, ctx.H = rows, x.shape[-1] - TAG_COLS
        return x[..., :ctx.H].contiguous()

    @staticmethod
    def backward(ctx, g):
        ext = g.new_zeros(g.shape[:-1] + (TAG_COLS,))
        ext[..., 0] = ctx.rows.acc.reshape(g.shape[:-1]).to(g.dtype)
        return torch.cat([g, ext], dim=-1), None


def _fused_norm(mod, x):
    """The normalized input of a TELayerNormColumnParallelLinear (its layer norm is fused into the linear kernel, so the
    hook sees the pre-norm hidden state)."""
    eps = getattr(mod, "eps", 1e-5)
    w = mod.layer_norm_weight
    if getattr(mod, "zero_centered_gamma", False):
        w = w + 1
    xf = x.float()
    if getattr(mod, "normalization", "LayerNorm") == "RMSNorm":
        xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    else:
        mu = xf.mean(-1, keepdim=True)
        var = (xf - mu).pow(2).mean(-1, keepdim=True)
        xn = (xf - mu) * torch.rsqrt(var + eps) * w.float()
        b = getattr(mod, "layer_norm_bias", None)
        if b is not None:
            xn = xn + b.float()
    return xn.to(x.dtype)


def find_gated_modules(model, covered_extra=()):
    """-> (OrderedDict name -> module of the gated linears, list of (name, class, numel) of decoder 2-D weights that are
    NOT covered), for one unwrapped model chunk. covered_extra: ids of further gated weights (MoE routers / experts)."""
    gated, skipped = OrderedDict(), []
    covered = set(covered_extra)
    for name, mod in model.named_modules():
        if ".layers." not in f".{name}." or "decoder" not in name:
            continue
        cls = type(mod).__name__
        w = getattr(mod, "weight", None)
        if cls in GATED_CLASS_NAMES and isinstance(w, torch.Tensor) and w.dim() == 2:
            gated[name] = mod
            covered.add(id(w))
    for name, p in model.named_parameters():
        if "decoder" in name and ".layers." in name and p.dim() == 2 and id(p) not in covered:
            skipped.append((name, p.shape, p.numel()))
    return gated, skipped


def find_moe_layers(model):
    """OrderedDict name -> MoE layer (a module with router, experts and token_dispatcher) inside decoder.layers.*; each
    layer's experts must be a TE grouped MLP (linear_fc1 / linear_fc2 with num_gemms weights)."""
    out = OrderedDict()
    for name, mod in model.named_modules():
        if "decoder" not in name or ".layers." not in f".{name}.":
            continue
        if all(hasattr(mod, k) for k in ("router", "experts", "token_dispatcher")) and mod.experts is not None:
            ex = mod.experts
            for fc in ("linear_fc1", "linear_fc2"):
                lin = getattr(ex, fc, None)
                if lin is None or not hasattr(lin, "num_gemms"):
                    raise NotImplementedError(f"--daisy-gate-moe: {name}.experts.{fc} is not a TE grouped linear "
                                              f"({type(lin).__name__})")
            if not isinstance(getattr(mod.router, "weight", None), torch.Tensor) or not hasattr(mod.router, "gating"):
                raise NotImplementedError(f"--daisy-gate-moe: {name}.router has no weight / gating")
            out[name] = mod
    return out


class LabelGates:
    """Owns the hooks and the reference matrices.

        gates = LabelGates(unwrapped_model, moe=False)
        gates.set_refs({key: M})             # after each target refresh (M: weight-shaped, any float dtype)
        sink = gates.open(n_tokens, device)  # before the forward of a labelled micro-batch
        ... forward, backward ...
        gates.close()                        # stop gating new forwards (backward of open micro-batches still adds)
        sink.acc                             # per-token label terms of that micro-batch

    Keys (weights(), set_refs): the gated linear's module name; with moe=True also each MoE layer's router module name
    ("<layer>.router", its weight) and "<layer>.experts.linear_fc{1,2}.weight<i>" per local expert. expert_keys: the
    keys of expert-parallel weights (gradients reduced over the expert data-parallel group).
    """

    def __init__(self, model, ref_dtype=torch.bfloat16, moe=False):
        self.moe_layers = find_moe_layers(model) if moe else OrderedDict()
        if moe and not self.moe_layers:
            raise RuntimeError("--daisy-gate-moe: no MoE layers found in the model")
        self.router_keys, self.grouped = OrderedDict(), OrderedDict()   # key -> router; (layer, fc) -> [keys]
        moe_weights = OrderedDict()
        for lname, layer in self.moe_layers.items():
            rkey = f"{lname}.router"
            self.router_keys[rkey] = layer.router
            moe_weights[rkey] = layer.router.weight
            for fc in ("linear_fc1", "linear_fc2"):
                lin = getattr(layer.experts, fc)
                keys = []
                for i in range(lin.num_gemms):
                    k = f"{lname}.experts.{fc}.weight{i}"
                    moe_weights[k] = getattr(lin, f"weight{i}")
                    keys.append(k)
                self.grouped[(lname, fc)] = keys
        self.layers, self.skipped = find_gated_modules(model, covered_extra={id(w) for w in moe_weights.values()})
        if not self.layers:
            raise RuntimeError("no gated linear layers found in the model")
        for name, mod in self.layers.items():
            tp = getattr(mod, "tp_size", 1)
            if tp not in (None, 1):
                raise NotImplementedError(f"label gates assume tensor-parallel size 1 ({name} has tp_size={tp})")
        self._weights = OrderedDict((n, m.weight) for n, m in self.layers.items())
        self._weights.update(moe_weights)
        self.expert_keys = {k for k, w in moe_weights.items() if not getattr(w, "allreduce", True)}
        self.ref_dtype = ref_dtype
        self.refs = {}
        self.sink = None
        self.handles = [mod.register_forward_hook(self._hook(name, mod)) for name, mod in self.layers.items()]
        self._restore = []                      # (object, attribute) of wrapped methods
        for lname, layer in self.moe_layers.items():
            self._wrap_router(f"{lname}.router", layer.router)
            self._wrap_dispatcher(layer.token_dispatcher)
            self.handles.append(layer.experts.register_forward_pre_hook(self._strip_hook(layer.experts)))
            for fc in ("linear_fc1", "linear_fc2"):
                self.handles.append(getattr(layer.experts, fc).register_forward_hook(
                    self._grouped_hook(self.grouped[(lname, fc)], layer.experts)))
        self.n_gated_params = sum(w.numel() for w in self._weights.values())
        self.n_moe_params = sum(w.numel() for w in moe_weights.values())

    def weights(self):
        return OrderedDict(self._weights)

    @torch.no_grad()
    def set_refs(self, refs):
        missing = [n for n in self._weights if n not in refs]
        if missing:
            raise KeyError(f"no reference for gated weights {missing[:3]} ...")
        self.refs = {n: refs[n].to(self.ref_dtype).contiguous() for n in self._weights}

    def ready(self):
        return bool(self.refs)

    def open(self, n_tokens, device):
        self.sink = _Sink(n_tokens, device)
        return self.sink

    def close(self):
        self.sink = None

    def _active(self):
        return self.sink is not None and torch.is_grad_enabled() and bool(self.refs)

    def _hook(self, name, mod):
        fused = type(mod).__name__ in FUSED_NORM_CLASS_NAMES

        def hook(module, inputs, output):
            sink = self.sink
            if sink is None or not torch.is_grad_enabled():
                return None
            M = self.refs.get(name)
            if M is None:
                return None
            x = inputs[0]
            a = _fused_norm(module, x) if fused else x
            if isinstance(output, tuple):
                y = _LabelGate.apply(output[0], a, M, sink)
                return (y,) + tuple(output[1:])
            return _LabelGate.apply(output, a, M, sink)

        return hook

    # ------------------------------------------------------------------ MoE routers and routed experts
    def _wrap_router(self, key, router):
        orig = router.gating

        def gating(input, _orig=orig, _key=key):
            logits = _orig(input)
            if not self._active():
                return logits
            return _LabelGate.apply(logits, input, self.refs[_key], self.sink)

        router.gating = gating
        self._restore.append((router, "gating"))

    def _wrap_dispatcher(self, disp):
        orig = disp.dispatch_preprocess

        def dispatch_preprocess(hidden_states, routing_map, probs, _orig=orig, _disp=disp):
            if not self._active():
                return _orig(hidden_states, routing_map, probs)
            shape = hidden_states.shape
            out = _orig(_TagRows.apply(hidden_states, self.sink), routing_map, probs)
            # the combine restores the untagged shape (the experts' output has the latent width)
            _disp.hidden_shape = shape
            _disp.hidden_shape_before_permute = torch.Size((shape.numel() // shape[-1], shape[-1]))
            return out

        disp.dispatch_preprocess = dispatch_preprocess
        self._restore.append((disp, "dispatch_preprocess"))

    def _strip_hook(self, experts):
        width = getattr(experts.linear_fc1, "in_features", None)

        def pre(module, args):
            if not self._active():
                module._daisy_rows = None
                return None
            x = args[0]
            if width is not None and x.shape[-1] != width + TAG_COLS:
                raise RuntimeError(f"--daisy-gate-moe: dispatched width {x.shape[-1]}, expected {width} + {TAG_COLS}")
            rows = _Sink(x.shape[0], x.device)
            module._daisy_rows = rows
            return (_StripRows.apply(x, rows),) + tuple(args[1:])

        return pre

    def _grouped_hook(self, keys, experts):
        def hook(module, inputs, output):
            rows = getattr(experts, "_daisy_rows", None)
            if rows is None or not self._active():
                return None
            x, m_splits = inputs[0], inputs[1]
            splits = [int(v) for v in (m_splits.tolist() if torch.is_tensor(m_splits) else m_splits)]
            if len(splits) != len(keys) or sum(splits) != x.shape[0]:
                raise RuntimeError(f"--daisy-gate-moe: m_splits {len(splits)} / {sum(splits)} vs {len(keys)} experts / "
                                   f"{x.shape[0]} rows")
            Ms = [self.refs[k] for k in keys]
            y = output[0] if isinstance(output, tuple) else output
            y = _GroupedLabelGate.apply(y, x, rows, splits, *Ms)
            if isinstance(output, tuple):
                return (y,) + tuple(output[1:])
            return y

        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        for obj, attr in self._restore:
            if attr in obj.__dict__:
                del obj.__dict__[attr]
        self._restore = []
