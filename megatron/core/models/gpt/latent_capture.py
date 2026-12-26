"""Opt-in rank-zero statistics for TP=PP=CP=EP=1, batch-one Spellbook evaluation."""
import hashlib
import os
from pathlib import Path

import torch


def attach(model, filename, checkpoint):
    target = Path(filename)
    if target.exists():
        raise FileExistsError(target)
    moments = {}
    position = os.environ.get("LB_BOUNDARY_PROBE")
    post = {}
    norms = {}
    digest = hashlib.sha256()
    tokens = 0
    seen = set()
    handles = []
    active = False
    mask = None

    def begin(module, args, kwargs):
        nonlocal tokens, active, mask
        if module.training:
            raise RuntimeError("Latent capture only supports evaluation")
        if tokens == 0 and position and os.environ.get("LB_VERIFY_WIDTHS"):
            widths = [int(v) for v in os.environ["LB_VERIFY_WIDTHS"].split(",")]
            actual = [0] + [layer.mlp.shared_experts.linear_fc2.weight.shape[-1]
                            for layer in list(model.decoder.layers)[1:]]
            expected = model.config.hidden_size if position == "sandwich" else model.config.moe_latent_size
            if actual != widths or not norms or any(n.weight.numel() != expected for n in norms.values()):
                raise ValueError(f"Unexpected loaded geometry: widths={actual}, expected {widths}, "
                                 f"boundary norm width should be {expected}")
            print(f"Verified loaded shared widths {actual}, boundary norms {expected}", flush=True)
        ids = args[0] if args else kwargs["input_ids"]
        if ids.ndim != 2 or ids.size(0) != 1:
            raise ValueError("Expected one sequence per forward")
        mask = kwargs.get("padding_mask")
        if mask is not None:
            mask = ~mask.reshape(-1).bool()
            ids = ids.reshape(-1)[mask]
        digest.update(ids.numel().to_bytes(8, "little"))
        digest.update(ids.detach().cpu().long().numpy().tobytes())
        tokens += ids.numel()
        seen.clear()
        active = True

    def observe(layer, dest):
        def hook(module, args, output):
            if not active:
                return
            if dest is moments:
                if layer in seen:
                    raise ValueError("Duplicate latent write")
                seen.add(layer)
            x = output[0] if isinstance(output, tuple) else output
            x = x.detach().reshape(-1, x.size(-1)).float()
            if mask is not None:
                x = x[mask]
            if layer not in dest:
                dest[layer] = torch.zeros(x.size(1), x.size(1), device=x.device)
            dest[layer].addmm_(x.T, x)
        return hook

    def finish(module, args, output):
        nonlocal active
        active = False
        if seen != layers:
            raise ValueError(f"Missing latent writes {layers-seen}")
        # First 32k input positions, rounded up to the end of a forward.
        if tokens >= 32768:
            tmp = target.with_suffix(".partial")
            extra = {}
            if position:
                if position == "sandwich" and set(post) != layers:
                    raise ValueError("Missing output RMSNorm captures")
                # Read gains after checkpoint loading, not when hooks are attached.
                extra = dict(position=position, post={i: m.cpu() for i, m in post.items()},
                             gains={key: norm.weight.detach().float().cpu() +
                                    int(getattr(norm, "zero_centered_gamma", False))
                                    for key, norm in norms.items()})
            torch.save(dict(checkpoint=checkpoint, tokens=tokens, digest=digest.hexdigest(),
                            moments={i: m.cpu() for i, m in moments.items()}, **extra), tmp)
            tmp.replace(target)
            for handle in handles:
                handle.remove()
            moments.clear()
            post.clear()
            print(f"Captured {tokens} positions in {target}", flush=True)

    layers = set()
    for i, layer in enumerate(model.decoder.layers, 1):
        if position and hasattr(layer, "latent_block_norms"):
            if position != ("latent" if layer.latent_block_norms else "sandwich"):
                raise ValueError("Unexpected boundary norm position")
            if layer.block_linear_fc1 is not None:
                norms[i, "in"] = layer.block_input_layernorm
            if layer.block_linear_fc2 is not None:
                norms[i, "out"] = layer.block_output_layernorm
                if position == "sandwich":
                    handles.append(layer.block_output_layernorm.register_forward_hook(observe(i, post)))
        up = getattr(layer, "block_linear_fc2", None)
        if up is None:
            up = getattr(getattr(layer, "mlp", None), "fc2_latent_proj", None)
        if up is not None:
            layers.add(i)
            handles.append(up.register_forward_hook(observe(i, moments)))
    if not layers:
        raise ValueError("No latent projections found")
    handles.append(model.register_forward_pre_hook(begin, with_kwargs=True))
    handles.append(model.register_forward_hook(finish))
