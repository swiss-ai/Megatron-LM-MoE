"""Gated residual stream (--residual-gate).

Every sublayer (attention, MLP/MoE) updates the stream as

    x <- sqrt(1 - beta^2) * x + beta * h,        beta = sigmoid(gate / temperature)   per channel

with h the sandwich post-norm output (its gain frozen at +-1), instead of x <- x + c * gamma * h. A
per-channel pre-affine lambda scales the stream before every norm that reads it (the sublayer
pre-norms and the final norm): the reader sees Norm(lambda * x).

A model trained with the plain residual converts without changing its function
(convert_to_residual_gates): the gated stream is the plain stream times a per-channel factor s_k, with

    s_0 = 1,    beta_k = s_k w_k / sqrt(1 + (s_k w_k)^2),    s_{k+1} = sqrt(1 - beta_k^2) s_k,
    lambda_k = 1 / s_k,                                       w_k = c * |gamma_k|

so that every sublayer reads and writes the same values as before (the sign of gamma_k stays in the
frozen post-norm gain). This is exact in exact arithmetic. In practice the gate coefficients are
computed in fp32 and the gates and pre-affines are stored in their parameter dtype, and three clamps
apply: beta in [1e-7, 1 - 1e-6] (a zero write becomes a tiny positive one), alpha^2 >= eps = 1e-3 (a
write larger than 1 / sqrt(eps) ~ 31.6 times the kept stream is capped) and |embedding gain| >= 1e-6.
The conversion summary counts the writes that end up more than 1% off.

With --embedding-norm the plain stream starts as g * n(e) (n the RMS normalization, g the embedding
norm gain). The conversion leaves +-1 in that gain (frozen under --residual-gate) and starts the gated
stream at sign(g) * n(e), i.e. s_0 = 1 / |g|: the first pre-affine (lambda_0 = |g|) and the gates
(through s_k) take over the gain.
"""

import math

import torch

_BETA_MIN = 1e-7          # a zero post-norm gain cannot be a sigmoid gate; this is the smallest write kept
_BETA_MAX = 1.0 - 1e-6


def _gate_forward(residual, hidden, alpha, beta):
    return (alpha * residual.float() + beta * hidden.float()).to(residual.dtype)


def _gate_backward(grad, residual, hidden, alpha, beta):
    g = grad.float()
    s_r = (g * residual.float()).reshape(-1, g.shape[-1]).sum(0)
    s_h = (g * hidden.float()).reshape(-1, g.shape[-1]).sum(0)
    return (g * alpha).to(residual.dtype), (g * beta).to(hidden.dtype), s_r, s_h


def _affine_forward(x, weight):
    return (x.float() * weight.float()).to(x.dtype)


def _affine_backward(grad, x, weight):
    g = grad.float()
    dw = (g * x.float()).reshape(-1, g.shape[-1]).sum(0)
    return (g * weight.float()).to(x.dtype), dw.to(weight.dtype)


_COMPILED = {}


def _run(fn, *args):
    """fn(*args), compiled on CUDA so that each body runs as one or two fused kernels instead of
    several activation-sized fp32 passes; eager on other devices."""
    if not args[0].is_cuda:
        return fn(*args)
    if fn not in _COMPILED:
        _COMPILED[fn] = torch.compile(fn)
    return _COMPILED[fn](*args)


def _weight_state(norm):
    """Identity of a norm's weight storage and its in-place version: unchanged means unchanged values
    (writes through ``.data`` bypass the version counter, as for every tensor autograd saves)."""
    w = norm.weight
    return w.data_ptr(), w.untyped_storage().nbytes(), w._version


def _is_param_gather_wait(hook):
    """Megatron DDP's forward pre-hook: it waits for parameter all-gathers and does not touch the
    module's input or output."""
    return (getattr(hook, "__module__", "") == "megatron.core.distributed.distributed_data_parallel"
            and getattr(hook, "__qualname__", "").startswith(
                "DistributedDataParallel._make_forward_pre_hook"))


def _autocast_enabled():
    for device_type in ("cuda", "cpu"):
        try:
            if torch.is_autocast_enabled(device_type):
                return True
        except TypeError:                                  # older torch: no device argument
            return torch.is_autocast_enabled()
    return False


def norm_output_recomputable(norm) -> bool:
    """True when ``norm.forward(x)`` in the backward pass gives the forward's ``norm(x)`` bit for bit:
    no autocast now (the forward of ``norm`` has just run in this context) and no forward hooks, own
    or global, that could change the input or output (Megatron DDP's all-gather wait is allowed)."""
    from torch.nn.modules import module as _module

    if _autocast_enabled():
        return False
    if norm._forward_hooks or _module._global_forward_hooks or _module._global_forward_pre_hooks:
        return False
    return all(_is_param_gather_wait(h) for h in norm._forward_pre_hooks.values())


def _fast_forward(residual, hidden, gate, temperature, eps):
    w = gate.float() / temperature
    b, q = torch.sigmoid(w), torch.sigmoid(-w)
    a = torch.sqrt(torch.clamp(q * (1 + b), min=eps))
    return _gate_forward(residual, hidden, a, b), a, b, q


def _fast_backward(grad, residual, hidden, a, b, q, temperature, eps):
    dr, dh, da, db = _gate_backward(grad, residual, hidden, a, b)
    # Differentiate both sigmoids to match the stable reference near saturation.
    du = torch.where(q * (1 + b) >= eps, da / (2 * a), 0.0)
    dw = (db + du * q) * b * (1 - b) - du * (1 + b) * q * (1 - q)
    return dr, dh, dw / temperature


class _FastGateFunction(torch.autograd.Function):
    """Retain the normalized write and three channel vectors to avoid replay."""

    @staticmethod
    def forward(ctx, residual, hidden, gate, temperature, eps):
        y, a, b, q = _run(_fast_forward, residual, hidden, gate, temperature, eps)
        ctx.save_for_backward(residual, hidden, a, b, q)
        ctx.params = temperature, eps
        ctx.dtype = gate.dtype
        return y

    @staticmethod
    def backward(ctx, grad):
        dr, dh, dg = _run(_fast_backward, grad, *ctx.saved_tensors, *ctx.params)
        return dr, dh, dg.to(ctx.dtype), None, None


class _GateFunction(torch.autograd.Function):
    """out = alpha(gate) * residual + beta(gate) * hidden, computed in fp32 and returned in the
    residual's dtype. Only the inputs are kept for the backward pass (no fp32 copies).

    The gate gradient needs ``hidden`` (an activation) in the backward pass. When ``hidden`` is
    ``norm(norm_input)`` and ``norm`` is given, the backward pass keeps ``norm_input`` instead, which
    the norm keeps for its own backward anyway (shared storage, no new memory), and recomputes
    ``hidden`` with the same call, ``norm.forward(norm_input)``: a deterministic norm gives the
    forward's ``hidden`` bit for bit. The forward pass is the same either way."""

    @staticmethod
    def forward(ctx, residual, hidden, gate, module, norm_input, norm):
        alpha, beta = module.coefficients(gate)
        ctx.save_for_backward(residual, hidden if norm is None else norm_input, gate)
        ctx.module, ctx.norm = module, norm
        if norm is not None:
            ctx.norm_weight_state = _weight_state(norm)
        return _run(_gate_forward, residual, hidden, alpha, beta)

    @staticmethod
    def backward(ctx, grad):
        residual, hidden, gate = ctx.saved_tensors
        if ctx.norm is not None:
            assert _weight_state(ctx.norm) == ctx.norm_weight_state, (
                "residual gate: the post-norm weight changed between forward and backward (e.g. "
                "parameters resharded after the forward), so its output cannot be recomputed exactly")
            with torch.no_grad():
                hidden = ctx.norm.forward(hidden)
        with torch.enable_grad():
            g = gate.detach().requires_grad_()
            alpha, beta = ctx.module.coefficients(g)
        d_residual, d_hidden, s_r, s_h = _run(
            _gate_backward, grad, residual, hidden, alpha.detach(), beta.detach())
        (grad_gate,) = torch.autograd.grad((alpha, beta), g, (s_r, s_h))
        return d_residual, d_hidden, grad_gate.to(gate.dtype), None, None, None


def _paired_forward(old, current, write, a, b, c, d):
    # Retain the original rounding point even when the compiler inlines the mix.
    skip = _gate_forward(old, current, a, b)
    return _gate_forward(skip, write, c, d)


def _paired_backward(grad, old, current, write, a, b, c, d):
    skip = _gate_forward(old, current, a, b)
    ds, dw, dc, dd = _gate_backward(grad, skip, write, c, d)
    dx, dy, da, db = _gate_backward(ds, old, current, a, b)
    return dx, dy, dw, da, db, dc, dd


class _PairedGateFunction(torch.autograd.Function):
    """Rebuild the mixed skip in backward and differentiate the small coefficients separately."""

    @staticmethod
    def forward(ctx, old, current, write, a, b, c, d, inner, norm):
        ctx.norm = norm
        if norm is not None:
            ctx.norm_weight_state = _weight_state(norm)
        ctx.save_for_backward(old, current, write if norm is None else inner, a, b, c, d)
        return _run(_paired_forward, old, current, write, a, b, c, d)

    @staticmethod
    def backward(ctx, grad):
        old, current, write, *coeff = ctx.saved_tensors
        if ctx.norm is not None:
            if _weight_state(ctx.norm) != ctx.norm_weight_state:
                raise RuntimeError("NOR output norm weight changed before recomputation")
            with torch.no_grad():
                write = ctx.norm.forward(write)
        return (*_run(_paired_backward, grad, old, current, write, *coeff), None, None)


class _AffineFunction(torch.autograd.Function):
    """y = x * weight per channel, computed in fp32, returned in x's dtype. Keeps x (no fp32 copy)."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return _run(_affine_forward, x, weight)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        return _run(_affine_backward, grad, x, weight)


class AdditiveResidual(torch.nn.Module):
    """Parameter-free merge for the NOR control. The caller already normalized the write."""

    def forward(self, residual: torch.Tensor, hidden_states: torch.Tensor,
                norm_input=None, norm=None) -> torch.Tensor:
        return residual + hidden_states


class ResidualGate(torch.nn.Module):
    """x <- alpha * residual + beta * hidden, beta = sigmoid(gate / T), alpha = sqrt(1 - beta^2).

    With sequence parallelism each tensor-parallel rank sees a different slice of the sequence, so
    the gate's gradient is partial: ``sequence_parallel`` makes finalize_model_grads sum it over TP."""

    def __init__(self, hidden_size: int, temperature: float = 0.3, eps: float = 1e-3,
                 sequence_parallel: bool = False):
        super().__init__()
        assert temperature > 0, f"residual gate temperature must be > 0; got {temperature}"
        self.gate = torch.nn.Parameter(torch.zeros(hidden_size))
        setattr(self.gate, "sequence_parallel", bool(sequence_parallel))
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.fast = False

    @torch.no_grad()
    def init_write_fraction(self, fraction: float) -> None:
        """Set the initial squared write coefficient, beta**2."""
        beta = math.sqrt(fraction)
        self.gate.fill_(self.temperature * math.log(beta / (1 - beta)))

    def coefficients(self, gate: torch.Tensor):
        """(alpha, beta) in fp32 for a gate tensor, as used by forward."""
        w = gate.float() / self.temperature
        beta = torch.sigmoid(w)
        # sigmoid(-w) * (1 + beta) = (1 - beta) * (1 + beta) = 1 - beta^2, without cancellation
        alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=self.eps))
        return alpha, beta

    def forward(self, residual: torch.Tensor, hidden_states: torch.Tensor,
                norm_input: torch.Tensor = None, norm: torch.nn.Module = None) -> torch.Tensor:
        """With ``norm_input`` and ``norm`` (hidden_states == norm(norm_input), just computed), the
        backward pass keeps norm_input instead of hidden_states; see _GateFunction. It keeps
        hidden_states when there is no backward pass or the norm call cannot be replayed exactly
        (norm_output_recomputable)."""
        if self.fast and type(self) is ResidualGate:
            return _FastGateFunction.apply(
                residual, hidden_states, self.gate, self.temperature, self.eps
            )
        assert (norm_input is None) == (norm is None), "pass both norm_input and norm, or neither"
        if norm is not None and not (torch.is_grad_enabled() and norm_output_recomputable(norm)):
            norm_input, norm = None, None
        return _GateFunction.apply(residual, hidden_states, self.gate, self, norm_input, norm)

    def extra_repr(self):
        return f"{tuple(self.gate.shape)}, temperature={self.temperature}"


class ZeroStartSkip(ResidualGate):
    """Unit-length (skip, inner) coefficients with a nonzero skip derivative at zero."""

    def __init__(self, width, sequence_parallel=False, *, per_channel=False):
        super().__init__(width if per_channel else 1, sequence_parallel=sequence_parallel)
        self.width = width
        self.enabled = True

    def coefficients(self, gate):
        # Only the legacy scalar gate broadcasts and sums gradients across channels.
        g = gate.float().expand(self.width)
        if not self.enabled:
            g = g * 0.0  # Keep the DDP hook active during baseline replay.
        inner = torch.rsqrt(1.0 + g.square())
        return g * inner, inner


class PreAffine(torch.nn.Module):
    """Per-channel scale applied to the stream before a norm reads it: Norm(weight * x)."""

    def __init__(self, hidden_size: int, sequence_parallel: bool = False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        setattr(self.weight, "sequence_parallel", bool(sequence_parallel))   # see ResidualGate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _AffineFunction.apply(x, self.weight)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}"


class DepthWeightedAverage(torch.nn.Module):
    """DenseFormer Eq. (depth mixing): one unconstrained scalar per raw state."""

    def __init__(self, layer_number: int, sequence_parallel: bool):
        super().__init__()
        weights = torch.zeros(layer_number + 1)
        weights[-1] = 1.0
        self.weights = torch.nn.Parameter(weights)
        self.weights.sequence_parallel = sequence_parallel

    def forward(self, states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        if len(states) != self.weights.numel():
            raise ValueError(f"Expected {self.weights.numel()} depth states, got {len(states)}")
        # Broadcast one-element FP32 slices to accumulate without stacking activations.
        weights = self.weights.float().split(1)
        result = states[0] * weights[0]
        for state, weight in zip(states[1:], weights[1:]):
            result = torch.addcmul(result, state, weight)
        return result.to(states[-1].dtype)


class DepthRetrieval(torch.nn.Module):
    """Channel-wise skip retrieval from preceding layer inputs within one group.

    Keep the current input's unnormalized weight at one. Zero-initialized older
    weights give exactly the ordinary skip and still receive gradients. Using
    separate vectors keeps depth coefficients out of MuonMD's matrix optimizer.
    """

    def __init__(self, width: int, older_count: int, sequence_parallel: bool):
        super().__init__()
        self.older_count = older_count
        self.weights = torch.nn.ParameterList(
            torch.nn.Parameter(torch.zeros(width)) for _ in range(older_count)
        )
        for weight in self.weights:
            weight.sequence_parallel = sequence_parallel

    def forward(self, current: torch.Tensor, older: tuple) -> torch.Tensor:
        if len(older) != len(self.weights):
            raise ValueError(f"Expected {len(self.weights)} earlier NOR states, got {len(older)}")
        if not older:
            return current
        value = current.float()
        squared = 1.0
        for state, weight in zip(older, self.weights):
            w = weight.float()
            value = torch.addcmul(value, state.float(), w)
            squared = squared + w.square()
        return (value * squared.rsqrt()).to(current.dtype)


class SigmoidDepthRetrieval(torch.nn.Module):
    """Fold group inputs oldest first, leaving the normalized write to the outer gate."""

    def __init__(self, width: int, older_count: int, sequence_parallel: bool, temperature: float):
        super().__init__()
        self.older_count = older_count
        self.gates = torch.nn.ModuleList()
        for j in range(2, older_count + 2):
            gate = ResidualGate(width, temperature, sequence_parallel=sequence_parallel)
            # beta_j = 1/sqrt(j) gives all j skip states equal initial coefficients.
            gate.init_write_fraction(1.0 / j)
            self.gates.append(gate)

    def forward(self, current: torch.Tensor, older: tuple) -> torch.Tensor:
        if len(older) != self.older_count:
            raise ValueError(f"Expected {self.older_count} earlier NOR states, got {len(older)}")
        if not older:
            return current
        skip = older[0]
        for gate, state in zip(self.gates, (*older[1:], current)):
            skip = gate(skip, state)
        return skip


class CorrectedSkipGate(ResidualGate):
    """Rescale only the gated skip per token, targeting unit RMS after the merge."""

    def forward(self, residual, hidden_states, norm_input=None, norm=None):
        alpha, beta = self.coefficients(self.gate)
        skip = alpha * residual.float()
        write = beta * hidden_states.float()
        # Use the actual gated directions. A zero skip cannot supply missing energy.
        direction = skip * skip.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()
        power = write.square().mean(-1, keepdim=True)
        # A unit-RMS write times sigmoid gates has power <= 1 in exact arithmetic.
        # Handle rounding above one and keep the square-root derivative finite.
        write = write * power.clamp_min(1.0).rsqrt()
        dot = (direction * write).mean(-1, keepdim=True)
        length = (dot.square() + (1.0 - power).clamp_min(0.0)).clamp_min(1e-12).sqrt() - dot
        return (write + length * direction).to(residual.dtype)


class NestedResidualGate(torch.nn.Module):
    """A full-width gated outer residual around the two existing gated sublayers."""

    def __init__(self, config, norm_factory, *, layer_number=None):
        super().__init__()
        width = config.hidden_size
        self.block_pre_affine = (
            torch.nn.Identity()
            if getattr(config, "nor_skip_entry_scale", False)
            else PreAffine(width, sequence_parallel=config.sequence_parallel)
        )
        norm_args = dict(config=config, hidden_size=width, eps=config.layernorm_epsilon)
        self.input_norm = (
            torch.nn.Identity() if config.nor_skip_entry_norm else norm_factory(**norm_args)
        )
        self.output_norm = None if config.nor_skip_exit_norm else norm_factory(**norm_args)
        self.post_gate_norm = getattr(config, "nor_post_gate_norm", False)
        self.alignment = getattr(config, "nor_alignment", "none")
        if self.alignment == "learned":
            # One logit per layer. Sigmoid starts at the half-projection control.
            self.projection_logit = torch.nn.Parameter(torch.zeros(1))
            self.projection_logit.sequence_parallel = config.sequence_parallel
        if self.output_norm is not None:
            self.output_norm.weight.requires_grad_(False)
        if getattr(config, "nor_local_weighted_average", False):
            # Raw states start with the latest state alone, which already includes x.
            self.local_mix = DepthWeightedAverage(2, config.sequence_parallel)
            if self.output_norm is not None:
                with torch.no_grad():
                    self.local_mix.weights[0] = 1.0
        else:
            self.local_mix = None
        if getattr(config, "nor_zero_start", False):
            self.write_gate = ZeroStartSkip(
                width, config.sequence_parallel,
                per_channel=getattr(config, "nor_zero_start_per_channel", False),
            )
            return
        gate_cls = CorrectedSkipGate if self.alignment == "corrected" else ResidualGate
        self.write_gate = (
            AdditiveResidual()
            if getattr(config, "nor_additive_merges", False)
            or getattr(config, "nor_additive_outer", False)
            else gate_cls(
                width, config.residual_gate_temperature, sequence_parallel=config.sequence_parallel
            )
        )

        if type(self.write_gate) is ResidualGate:
            self.write_gate.fast = getattr(config, "fast_residual_gate", False)
        if getattr(config, "nor_fixed_outer_gate", False):
            # Preserve the usual gate computation and gradients through both branches.
            self.write_gate.gate.requires_grad_(False)

        if getattr(config, "nor_equal_init", False):
            if layer_number is None or layer_number < 1:
                raise ValueError("Equal NOR initialization needs a one-based layer number")
            # The incoming stream already represents layer_number terms, including x_0.
            self.write_gate.init_write_fraction(1.0 / (layer_number + 1))

    def enter(self, residual: torch.Tensor) -> torch.Tensor:
        return self.input_norm(self.block_pre_affine(residual))

    def forward(self, residual: torch.Tensor, inner: torch.Tensor,
                paired_skip=None, *, post_attention: torch.Tensor | None = None) -> torch.Tensor:
        if self.local_mix is not None:
            if post_attention is None or paired_skip is not None:
                raise ValueError("Local mixing needs only the current block's post-attention state")
            write = self.output_norm(inner) if self.output_norm is not None else inner
            return self.local_mix((residual, post_attention, write))
        if paired_skip is not None:
            old, history_gate = paired_skip
            norm = self.output_norm
            write = norm(inner) if norm is not None else inner
            if norm is not None and not (torch.is_grad_enabled() and norm_output_recomputable(norm)):
                norm = None
            return _PairedGateFunction.apply(
                old, residual, write, *history_gate.coefficients(history_gate.gate),
                *self.write_gate.coefficients(self.write_gate.gate), inner, norm,
            )
        # Write the complete inner state. The gate replaces any fixed depth multiplier.
        if self.post_gate_norm:
            return self.output_norm(self.write_gate(residual, inner))
        if self.output_norm is None:
            return self.write_gate(residual, inner)
        if self.alignment in ("half", "learned", "full"):
            # Project the raw block state before the existing exit RMSNorm.
            # Orthogonality here does not imply orthogonality after channel-wise gating.
            x, h = residual.float(), inner.float()
            coeff = (x * h).mean(-1, keepdim=True) / x.square().mean(-1, keepdim=True).clamp_min(1e-12)
            if self.alignment == "learned":
                coeff = coeff * self.projection_logit.float().sigmoid()
            elif self.alignment == "half":
                coeff = coeff * 0.5
            inner = (h - coeff * x).to(inner.dtype)
        return self.write_gate(residual, self.output_norm(inner), inner, self.output_norm)


@torch.no_grad()
def residual_gate_plan(write_gains, gates, dtype=torch.float32, initial_scale=None, stats=None):
    """Gate and pre-affine values that reproduce a plain residual stream.

    Args:
        write_gains: per sublayer, in stream order, the signed per-channel coefficient of the
            normalized sublayer output in the plain update x <- x + write_gain * h.
        gates: the ResidualGate of each sublayer (its temperature / eps define beta and alpha).
        dtype: dtype the parameters are stored in; the plan is built from the rounded values, so
            rounding does not accumulate along the stream.
        initial_scale: s_0, the factor between the gated and the plain stream at the input (default
            1). With --embedding-norm it is 1 / |embedding norm gain|.
        stats: optional dict, filled with how far the realized writes are from the plain ones:
            the effective plain write of a channel is beta / (alpha * s); "writes_off_1pct" counts
            the nonzero writes more than 1% away from |write gain|, "write_rel_err_max" is the
            largest relative error and "zero_writes" the channels whose write gain is zero.

    Returns (gate_values, signs, affines, final_affine, scale): lists per sublayer of the gate
    parameter, the sign kept in the post-norm gain and the pre-affine of the sublayer's reader; the
    pre-affine of the final norm; and the final stream scale s_K (fp64).
    """
    s = (torch.ones_like(write_gains[0], dtype=torch.float64) if initial_scale is None
         else initial_scale.double().clone())
    gate_values, signs, affines = [], [], []
    for gain, gate in zip(write_gains, gates):
        gain = gain.double()
        affines.append((1.0 / s).to(dtype))
        signs.append(torch.where(gain < 0, -1.0, 1.0).to(dtype))
        sw = s * gain.abs()
        beta = (sw / torch.sqrt(1.0 + sw * sw)).clamp(_BETA_MIN, _BETA_MAX)
        value = (gate.temperature * torch.logit(beta)).to(dtype)
        gate_values.append(value)
        alpha, beta_used = gate.coefficients(value)  # what the forward pass will really use
        if stats is not None:
            target = gain.abs()
            nonzero = target > 0
            realized = beta_used.double() / (alpha.double() * s)
            rel = (realized[nonzero] - target[nonzero]).abs() / target[nonzero]
            stats["writes_off_1pct"] = stats.get("writes_off_1pct", 0) + int((rel > 0.01).sum())
            stats["write_rel_err_max"] = max(stats.get("write_rel_err_max", 0.0),
                                             float(rel.max()) if rel.numel() else 0.0)
            stats["zero_writes"] = stats.get("zero_writes", 0) + int((~nonzero).sum())
        s = alpha.double() * s
    return gate_values, signs, affines, (1.0 / s).to(dtype), s


def _set(param: torch.nn.Parameter, value: torch.Tensor) -> None:
    """Write a value into a model parameter and, on the rank that owns it, its fp32 main copy."""
    param.data.copy_(value.to(device=param.device, dtype=param.dtype))
    main = getattr(param, "main_param", None)
    if main is not None:
        assert main.numel() == param.numel(), (
            "residual-gate conversion: the fp32 main copy of a gate / pre-affine is a shard "
            f"({main.numel()} of {param.numel()} values), e.g. under --use-distributed-optimizer; "
            "the conversion only supports whole main copies (no distributed optimizer, or the "
            "layer-wise one)")
        main.data.copy_(param.data.to(device=main.device, dtype=main.dtype))


def _unwrap(model):
    while not hasattr(model, "decoder") and hasattr(model, "module"):
        model = model.module
    return model


def _decoder(model):
    return _unwrap(model).decoder


_EMBEDDING = -1                  # key of the embedding stream scale s_0 among the gathered write gains
_EMBEDDING_GAIN_MIN = 1e-6       # |embedding norm gain| below this is treated as this (s_0 <= 1e6)
_EXCHANGE_VALUES = 512           # fp64 values per all-reduce when the stages exchange their write gains (4 KB)


def _gather_write_gains(local, group):
    """local: {global sublayer index: write gain (fp64, cpu)} of this pipeline stage -> the same for
    every stage, merged. Without a group (or a group of one) it is returned unchanged.

    The gains travel in small all-reduces (_EXCHANGE_VALUES fp64 values each), the only kind of
    collective training itself runs on this group. NCCL sets up more connections and buffers at the
    first gather on a process group and at its first larger all-reduce, and keeps them on the GPU
    for the rest of the job: measured on a 16-stage group with one rank per node, 3.4 to 4.2 GiB per
    rank for a gather and 0.2 to 0.6 GiB for an all-reduce of 64 KB or more, nothing up to 8 KB.
    Each value of the sum has one contributing stage and zeros from the others, so the gains
    arrive bit for bit (a -0.0 arrives as +0.0, which the plan treats the same).
    """
    if group is None or not torch.distributed.is_initialized() or torch.distributed.get_world_size(group) == 1:
        return dict(local)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Row 0 is the embedding stream scale (key _EMBEDDING = -1), row k + 1 sublayer k.
    shape = torch.tensor(
        [max(local, default=_EMBEDDING) + 2, max((v.numel() for v in local.values()), default=0)],
        dtype=torch.long, device=device)
    torch.distributed.all_reduce(shape, op=torch.distributed.ReduceOp.MAX, group=group)
    rows, channels = shape.tolist()
    table = torch.zeros(rows, channels + 1, dtype=torch.float64, device=device)   # last column: stages holding the row
    for k, v in local.items():
        assert v.numel() == channels, f"sublayer {k} has {v.numel()} channels, another one {channels}"
        table[k + 1, :channels] = v.to(device=device, dtype=torch.float64)
        table[k + 1, channels] = 1.0
    flat = table.view(-1)
    for start in range(0, flat.numel(), _EXCHANGE_VALUES):
        torch.distributed.all_reduce(flat[start:start + _EXCHANGE_VALUES], group=group)
    table = table.cpu()
    merged = {}
    for row in range(rows):
        holders = int(table[row, channels])
        assert holders <= 1, f"sublayer {row - 1} is held by {holders} pipeline stages"
        if holders == 1:
            merged[row - 1] = table[row, :channels].clone()
    return merged


@torch.no_grad()
def convert_to_residual_gates(model_chunks, pp_group=None) -> dict:
    """One-shot, function-preserving switch of a plain-residual checkpoint to the gated residual,
    run right after the checkpoint is loaded (--residual-gate-convert-iteration). Function-preserving
    up to the clamps and the rounding described in the module docstring: the returned summary has
    "writes_off_1pct" / "write_rel_err_max" / "zero_writes" for the whole stream.

    Reads every sandwich post-norm gain (as stored in the model, the values the forward pass uses),
    sets the residual gates and pre-affines from residual_gate_plan and leaves +-1 in the (frozen)
    post-norm gains. The rank that owns a new parameter in the optimizer also gets its fp32 main
    copy set.

    With pipeline parallelism each stage holds only its own layers, but a stage's gates depend on
    every earlier sublayer (through s). The write gains of all stages are gathered over
    ``pp_group`` and every stage computes the plan for the whole stream, in global layer order,
    then sets its own sublayers; the stage holding the final norm sets its pre-affine.

    With --embedding-norm the stage that holds the embedding also contributes s_0 = 1 / |g| (g the
    embedding norm gain) to the gathered plan, so every stage starts the stream scale from it, and
    leaves sign(g) in the (frozen) embedding norm gain.
    """
    summary = {"sublayers": 0, "negative_gains": 0, "gates_below_1e-3": 0, "channels": 0}
    chunks = model_chunks if isinstance(model_chunks, (list, tuple)) else [model_chunks]
    local, slots, final = {}, {}, None
    template = None
    emb_norm, emb_sign, expect_embedding = None, None, False
    temperature = None
    for model in chunks:
        module = _unwrap(model)
        assert getattr(module, "mtp", None) is None, (
            "convert_to_residual_gates covers the decoder layers only, not MTP layers")
        decoder = module.decoder
        temperature = getattr(getattr(decoder, "config", None), "residual_gate_temperature", temperature)
        expect_embedding = expect_embedding or bool(getattr(getattr(decoder, "config", None), "embedding_norm", False))
        embedding = getattr(module, "embedding", None)
        norm = getattr(embedding, "embedding_norm", None) if embedding is not None else None
        if norm is not None:
            assert emb_norm is None, "more than one embedding norm on this rank"
            assert not getattr(embedding.config, "layernorm_zero_centered_gamma", False), \
                "zero-centered embedding norm gain not handled"
            assert not norm.weight.requires_grad, "the embedding norm gain must be frozen under --residual-gate"
            emb_norm = norm
            g = norm.weight.detach().double().cpu()
            local[_EMBEDDING] = 1.0 / g.abs().clamp_min(_EMBEDDING_GAIN_MIN)
            emb_sign = torch.where(g < 0, -1.0, 1.0)
            summary["embedding_gain_abs_min"] = float(g.abs().min())
            summary["embedding_gain_abs_median"] = float(g.abs().median())
            summary["embedding_gain_abs_max"] = float(g.abs().max())
            summary["embedding_gain_negative"] = int((g < 0).sum())
            summary["embedding_gain_below_floor"] = int((g.abs() < _EMBEDDING_GAIN_MIN).sum())
        for layer in decoder.layers:
            assert getattr(layer, "residual_gate", False), "convert_to_residual_gates needs --residual-gate"
            for j, (affine, norm, gate) in enumerate((
                (layer.attn_pre_affine, layer.post_self_attn_layernorm, layer.post_attn_residual_gate),
                (layer.mlp_pre_affine, layer.post_mlp_layernorm, layer.post_mlp_residual_gate),
            )):
                assert not norm.weight.requires_grad, "post-norm gains must be frozen under --residual-gate"
                k = 2 * (layer.layer_number - 1) + j              # global position in the stream
                local[k] = norm.weight.detach().double().cpu() * layer.residual_gate_plain_scale
                slots[k] = (norm, gate, affine)
                template = gate
        if getattr(decoder, "final_pre_affine", None) is not None:
            final = decoder.final_pre_affine
    merged = _gather_write_gains(local, pp_group)
    initial_scale = merged.pop(_EMBEDDING, None)
    assert (initial_scale is not None) == expect_embedding, (
        "--embedding-norm and the gathered embedding stream scale disagree: "
        f"embedding_norm={expect_embedding}, scale gathered={initial_scale is not None}")
    if emb_norm is not None:     # the plan is complete: only now overwrite the gain with its sign
        emb_norm.weight.data.copy_(emb_sign.to(device=emb_norm.weight.device, dtype=emb_norm.weight.dtype))
    n = len(merged)
    assert sorted(merged) == list(range(n)), f"sublayers missing from the gathered plan: {sorted(merged)[:5]}..."
    if template is None:                                   # a stage without decoder layers
        if final is None:
            return summary
        # It still holds the final norm (e.g. a pipeline layout ending in a stage with only the
        # loss): its pre-affine needs the whole plan. The coefficients only depend on T and eps.
        template = ResidualGate(final.weight.numel(), 0.3 if temperature is None else temperature)
        template.gate.data = template.gate.data.to(final.weight.dtype)
    dtype = template.gate.dtype
    gates = [slots[k][1] if k in slots else template for k in range(n)]   # coefficients only depend on T, eps
    plan_stats = {}
    gate_values, signs, affine_values, final_affine, s = residual_gate_plan(
        [merged[k] for k in range(n)], gates, dtype, initial_scale, stats=plan_stats)
    summary.update(plan_stats)                             # whole stream, the same on every stage
    for k, (norm, gate, affine) in sorted(slots.items()):
        g, sign, lam = gate_values[k], signs[k], affine_values[k]
        _set(gate.gate, g)
        _set(affine.weight, lam)
        norm.weight.data.copy_(sign.to(device=norm.weight.device, dtype=norm.weight.dtype))
        summary["sublayers"] += 1
        summary["negative_gains"] += int((sign < 0).sum())
        summary["gates_below_1e-3"] += int((gate.coefficients(g)[1] < 1e-3).sum())
        summary["channels"] += g.numel()
    if final is not None:
        _set(final.weight, final_affine)
    summary["stream_sublayers"] = n
    summary["final_stream_scale_min"] = float(s.min())
    summary["final_stream_scale_median"] = float(s.median())
    summary["final_stream_scale_max"] = float(s.max())
    return summary
