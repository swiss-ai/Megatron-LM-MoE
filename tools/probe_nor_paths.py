"""Single-site interventions on serial 0.6B checkpoints. Run via run_nor_paths.sh."""
import csv
import hashlib
import math
import os
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from probe_nor import windows


def capture(stack, layer):
    state = {}

    def route(module, args, result):
        probs, mask = result
        state["mask"] = mask.bool().clone()
        state["p"] = F.normalize(probs.float().clamp_min(0), p=1, dim=-1)

    def write(module, args, result):
        value = result[0] if isinstance(result, tuple) else result
        state["write"] = value.float().clone()

    stack.enter_context(layer.mlp.router.register_forward_hook(route))
    stack.enter_context(layer.mlp.register_forward_hook(write))
    return state


def compare(a, b):
    p, q = a["p"], b["p"]
    mid = (p + q) / 2
    def entropy(t):
        return -(t * t.clamp_min(1e-30).log()).sum(-1).mean()

    x, y = a["write"], b["write"]
    overlap = (a["mask"] & b["mask"]).sum(-1) / a["mask"].sum(-1)
    return dict(overlap=overlap.mean().item(),
                js_nats=(entropy(mid) - (entropy(p) + entropy(q)) / 2).item(),
                write_cos=F.cosine_similarity(x, y, dim=-1).mean().item(),
                write_ratio=(y.norm() / x.norm()).item(),
                read_change=b["read_change"])


def intervene(layer, loss, condition, fraction, seed=None):
    attention = layer._forward_attention
    mlp = layer._forward_mlp
    norm = layer._forward_pre_mlp_layernorm
    before = None
    called = []

    def attn(hidden_states, *args, **kwargs):
        nonlocal before
        before = hidden_states.clone()
        y, context = attention(hidden_states, *args, **kwargs)
        if condition in ("attention", "both"):
            y = torch.lerp(y, before, fraction)
        called.append("attention")
        return y, context

    def read(y):
        if condition in ("matched", "random"):
            clean = norm(y)
            target = norm(before)
            a, b = (clean[0], target[0]) if isinstance(clean, tuple) else (clean, target)
            direction = b.float() - a.float()
            if condition == "random":
                generator = torch.Generator(device=a.device).manual_seed(seed)
                direction = torch.randn(a.shape, device=a.device, generator=generator)
            # Match each token separately, after pre-affine and RMSNorm.
            scale = a.float().norm(dim=-1, keepdim=True)
            delta = F.normalize(direction, dim=-1) * (fraction * scale)
            edited = (a.float() + delta).to(a.dtype)
            state["read_change"] = ((edited.float() - a.float()).norm() / a.float().norm()).item()
            return (edited, clean[1]) if isinstance(clean, tuple) else edited
        edited = torch.lerp(y, before, fraction)
        state["read_change"] = ((edited.float() - y.float()).norm() / y.float().norm()).item()
        result = norm(edited)
        # Fused norms may also return a residual. Keep that path intact.
        return (result[0], y) if isinstance(result, tuple) else result

    def feed(y, *args, **kwargs):
        z = mlp(y, *args, **kwargs)
        called.append("moe")
        return torch.lerp(z, y, fraction) if condition in ("moe", "both") else z

    with ExitStack() as stack:
        state = {}
        if condition in ("path", "matched", "random"):
            state = capture(stack, layer)
            stack.enter_context(patch.object(layer, "_forward_pre_mlp_layernorm", read))
        stack.enter_context(patch.object(layer, "_forward_attention", attn))
        stack.enter_context(patch.object(layer, "_forward_mlp", feed))
        value = loss()
    if called != ["attention", "moe"]:
        raise RuntimeError(f"Unexpected layer execution {called}")
    return value, state


def skip_loss(gate, loss, kind):
    calls = []
    def edit(module, inputs, result):
        calls.append(1)
        write = inputs[1]
        if kind == "write_only":
            return write
        _, beta = module.coefficients(module.gate)
        return (beta * write.float()).to(result.dtype)

    with gate.register_forward_hook(edit):
        value = loss()
    if len(calls) != 1:
        raise RuntimeError("Expected exactly one global merge")
    return value


def probe(layers, loss, mode, only_skip):
    global_mode = mode in ("nor7", "global", "localglobal")
    if only_skip and not global_mode:
        raise ValueError("ONLY_SKIP requires a global checkpoint")
    with ExitStack() as stack:
        clean = [] if only_skip else [capture(stack, layer) for layer in layers[1:]]
        base = loss()
    if global_mode:
        wrapper = layers[0].global_residual if mode == "localglobal" else layers[0].pair_residual
        yield dict(layer=0, fraction=1, clean=base, **{
            k: skip_loss(wrapper.write_gate, loss, k) - base for k in ("drop_skip", "write_only")
        })
    for index, ref in enumerate(clean, 1):
        for fraction in (0.5, 1.0):
            row = dict(layer=index + 1, fraction=fraction, clean=base)
            for k in ("attention", "moe", "both", "path"):
                value, edited = intervene(layers[index], loss, k, fraction)
                row[k] = value - base
            row["interaction"] = row["attention"] + row["moe"] - row["both"]
            yield dict(row, **compare(ref, edited))


@torch.no_grad()
def main():
    mode, out, data = sys.argv[1:4]
    step, count, length, only_skip = map(int, sys.argv[4:8])
    del sys.argv[1:8]
    if count < 1 or not 1 <= length <= 8192 or only_skip not in (0, 1):
        raise ValueError("Check WINDOWS, LENGTH and ONLY_SKIP")
    from megatron.training import get_args
    from megatron.training.initialize import initialize_megatron
    from megatron.training.training import get_model
    from megatron.training.checkpointing import load_checkpoint
    from gpt_builders import gpt_builder
    from model_provider import model_provider

    initialize_megatron()
    args = get_args()
    if (args.world_size != 1 or args.num_layers != 7 or args.hidden_size != 512
            or getattr(args, "moe_read_before_attention", False)
            or args.attention_dropout or args.hidden_dropout):
        raise RuntimeError("Require a single GPU and serial 0.6B checkpoint with zero dropout")
    models = get_model(partial(model_provider, gpt_builder), wrap_with_ddp=False)
    loaded, _ = load_checkpoint(models, None, None, strict=True)
    if loaded != step:
        raise RuntimeError(f"Expected {step}, loaded {loaded}")
    net = model = models[0].eval()
    while hasattr(net, "module"):
        net = net.module
    layers = list(net.decoder.layers)
    diagnostic = os.getenv("DIAGNOSTIC", "paths")
    if diagnostic != "paths":
        from nor_diagnostics import run
        if only_skip:
            raise ValueError("ONLY_SKIP is only supported with DIAGNOSTIC=paths")
        run(diagnostic, mode, step, Path(out), Path(data), count, length, args.padded_vocab_size,
            model, net.decoder, layers, capture, compare, intervene)
        torch.distributed.destroy_process_group()
        return
    ids = windows(Path(data), count, length)
    if ids.min() < 0 or ids.max() >= args.padded_vocab_size:
        raise ValueError("Out-of-vocabulary probe input")
    pos = torch.arange(length, device="cuda")[None, :]
    dest = Path(out) / f"{mode}-{step}.csv"
    fields = ("model step window digest layer fraction clean attention moe both interaction "
              "path overlap js_nats write_cos write_ratio read_change drop_skip write_only").split()
    tmp = dest.with_suffix(".partial")
    with tmp.open("x", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for i, tokens in enumerate(torch.from_numpy(ids).cuda()):
            def loss():
                return model(tokens[None, :-1], pos, None, labels=tokens[None, 1:]).float().mean().item()
            for row in probe(layers, loss, mode, only_skip):
                if not all(math.isfinite(v) for v in row.values()):
                    raise ValueError(row)
                writer.writerow(dict(row, model=mode, step=step, window=i,
                                     digest=hashlib.sha256(ids[i].tobytes()).hexdigest()))
            f.flush()
            print(f"{mode} step={step} window={i + 1}/{count}", flush=True)
    tmp.rename(dest)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
