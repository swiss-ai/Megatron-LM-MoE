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
"""

from collections import OrderedDict

import torch

GATED_CLASS_NAMES = {
    "TELinear", "TEColumnParallelLinear", "TERowParallelLinear", "TELayerNormColumnParallelLinear",
    "ColumnParallelLinear", "RowParallelLinear", "Linear",
}
FUSED_NORM_CLASS_NAMES = {"TELayerNormColumnParallelLinear"}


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


def find_gated_modules(model):
    """-> (OrderedDict name -> module of the gated linears, list of (name, class, numel) of decoder 2-D weights that are
    NOT covered), for one unwrapped model chunk."""
    gated, skipped = OrderedDict(), []
    covered = set()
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


class LabelGates:
    """Owns the hooks and the reference matrices.

        gates = LabelGates(unwrapped_model)
        gates.set_refs({name: M})            # after each target refresh (M: weight-shaped, any float dtype)
        sink = gates.open(n_tokens, device)  # before the forward of a labelled micro-batch
        ... forward, backward ...
        gates.close()                        # stop gating new forwards (backward of open micro-batches still adds)
        sink.acc                             # per-token label terms of that micro-batch
    """

    def __init__(self, model, ref_dtype=torch.bfloat16):
        self.layers, self.skipped = find_gated_modules(model)
        if not self.layers:
            raise RuntimeError("no gated linear layers found in the model")
        for name, mod in self.layers.items():
            tp = getattr(mod, "tp_size", 1)
            if tp not in (None, 1):
                raise NotImplementedError(f"label gates assume tensor-parallel size 1 ({name} has tp_size={tp})")
        self.ref_dtype = ref_dtype
        self.refs = {}
        self.sink = None
        self.handles = [mod.register_forward_hook(self._hook(name, mod)) for name, mod in self.layers.items()]
        self.n_gated_params = sum(m.weight.numel() for m in self.layers.values())

    def weights(self):
        return OrderedDict((n, m.weight) for n, m in self.layers.items())

    @torch.no_grad()
    def set_refs(self, refs):
        missing = [n for n in self.layers if n not in refs]
        if missing:
            raise KeyError(f"no reference for gated layers {missing[:3]} ...")
        self.refs = {n: refs[n].to(self.ref_dtype).contiguous() for n in self.layers}

    def ready(self):
        return bool(self.refs)

    def open(self, n_tokens, device):
        self.sink = _Sink(n_tokens, device)
        return self.sink

    def close(self):
        self.sink = None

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

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
