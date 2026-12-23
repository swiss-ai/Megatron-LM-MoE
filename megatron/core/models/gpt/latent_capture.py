"""Opt-in rank-zero statistics for TP=PP=CP=EP=1, batch-one Spellbook evaluation."""
import hashlib
from pathlib import Path

import torch


def attach(model, filename, checkpoint):
    target = Path(filename)
    if target.exists():
        raise FileExistsError(target)
    moments = {}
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

    def observe(layer):
        def hook(module, args, output):
            if not active:
                return
            if layer in seen:
                raise ValueError("Duplicate latent write")
            seen.add(layer)
            x = output[0] if isinstance(output, tuple) else output
            x = x.detach().reshape(-1, x.size(-1)).float()
            if mask is not None:
                x = x[mask]
            if layer not in moments:
                moments[layer] = torch.zeros(x.size(1), x.size(1), device=x.device)
            moments[layer].addmm_(x.T, x)
        return hook

    def finish(module, args, output):
        nonlocal active
        active = False
        if seen != layers:
            raise ValueError(f"Missing latent writes {layers-seen}")
        # First 32k input positions, rounded up to the end of a forward.
        if tokens >= 32768:
            tmp = target.with_suffix(".partial")
            torch.save(dict(checkpoint=checkpoint, tokens=tokens, digest=digest.hexdigest(),
                            moments={i: m.cpu() for i, m in moments.items()}), tmp)
            tmp.replace(target)
            for handle in handles:
                handle.remove()
            moments.clear()
            print(f"Captured {tokens} positions in {target}", flush=True)

    layers = set()
    for i, layer in enumerate(model.decoder.layers, 1):
        up = getattr(layer, "block_linear_fc2", None)
        if up is None:
            up = getattr(getattr(layer, "mlp", None), "fc2_latent_proj", None)
        if up is not None:
            layers.add(i)
            handles.append(up.register_forward_hook(observe(i)))
    if not layers:
        raise ValueError("No latent projections found")
    handles.append(model.register_forward_pre_hook(begin, with_kwargs=True))
    handles.append(model.register_forward_hook(finish))
