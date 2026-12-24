"""Evaluation-only matched perturbations of one latent up-projection, on every DP rank."""
import atexit
import hashlib
import json
import os
from pathlib import Path

import torch


def projection(layer, up):
    result = getattr(layer, "block_linear_fc2" if up else "block_linear_fc1", None)
    if result is None:
        result = getattr(layer.mlp, "fc2_latent_proj" if up else "fc1_latent_proj", None)
    if result is None:
        raise ValueError("Selected layer is inside a paired block. Choose an exit boundary.")
    return result


def bases(read, far, k, seed):
    # Compute once, after checkpoint loading. A private RNG leaves evaluation untouched.
    r = read.detach().cpu().double()
    f = far.detach().cpu().double()
    if r.shape != f.shape or not 0 < k <= min(r.size(0), r.size(1)-r.size(0)):
        raise ValueError("Invalid projection shapes or intervention rank")
    rng = torch.Generator().manual_seed(seed)
    random = torch.randn(r.size(1), k, generator=rng, dtype=r.dtype)
    q = torch.linalg.qr(r.T).Q
    null = random - q @ (q.T @ random)
    spaces = {
        "next": torch.linalg.svd(r, full_matrices=False).Vh[:k].T,
        "far": torch.linalg.svd(f, full_matrices=False).Vh[:k].T,
        "random": torch.linalg.qr(random).Q,
        "null": torch.linalg.qr(null).Q,
    }
    return {name: b.to(device=read.device, dtype=torch.float32).contiguous()
            for name, b in spaces.items()}


def perturb(x, spaces, mode, fraction):
    # Match ||delta|| per token, preventing reversal of any projected component.
    # The change in total write energy need not be the same across conditions.
    y = x.float()
    norm = lambda z: torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    amount = norm(y) * fraction
    for name, basis in spaces.items():
        coords = y @ basis
        length = norm(coords)
        amount = torch.minimum(amount, length)
        if name == mode:
            direction = (coords / length.clamp_min(1e-30)) @ basis.T
    if mode == "clean":
        return x
    return (y - amount * direction).to(x.dtype)


def install(model):
    mode = os.environ["LB_INTERVENTION"]
    layer = int(os.environ["LB_WRITE_LAYER"])
    seed = int(os.environ["LB_DIRECTION_SEED"])
    fraction = float(os.environ["LB_FRACTION"])
    if mode not in ("next", "far", "random", "null", "clean") or not 0 < fraction <= 1:
        raise ValueError("Invalid intervention")
    layers = model.decoder.layers
    width = {7: 512, 12: 1024, 17: 1536}.get(len(layers))
    k = int(os.environ.get("LB_SUBSPACE_RANK", "64"))
    if not width or not 2 <= layer <= len(layers)-2 or not 1 <= k <= width//2:
        raise ValueError("Expected a ladder model with distinct next and final reads")
    up = projection(layers[layer-1], True)
    read = projection(layers[layer], False)
    far = projection(layers[-1], False)
    rank = int(os.environ.get("RANK", "0"))
    path = Path(os.environ["LB_AUDIT_DIR"]) / f"{mode}-{rank}.json"
    digest = hashlib.sha256()
    stats = dict(mode=mode, layer=layer, seed=seed, fraction=fraction, calls=0, tokens=0,
                 subspace_rank=k, width=width)
    spaces = None
    totals = None

    def begin(module, args, kwargs):
        if module.training:
            raise RuntimeError("Intervention requires evaluation mode")
        ids = args[0] if args else kwargs["input_ids"]
        digest.update(str(tuple(ids.shape)).encode())
        digest.update(ids.detach().cpu().long().numpy().tobytes())
        stats["tokens"] += ids.numel()

    @torch.no_grad()
    def change(module, args, output):
        nonlocal spaces, totals
        x = output[0] if isinstance(output, tuple) else output
        if spaces is None:
            if read.weight.shape != (width//2, width) or x.size(-1) != width:
                raise ValueError("Expected unsharded ladder projections")
            spaces = bases(read.weight, far.weight, k, seed)
            totals = torch.zeros(2, dtype=torch.float64)
            print(f"LB intervention rank={rank} write={layer} mode={mode}", flush=True)
        changed = perturb(x, spaces, mode, fraction)
        totals.add_(torch.stack([x.float().square().sum(),
                                 (x.float() - changed.float()).square().sum()]).cpu())
        stats["calls"] += 1
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    def finish():
        if totals is not None:
            stats["write_sq"], stats["delta_sq"] = totals.cpu().tolist()
            stats["digest"] = digest.hexdigest()
            path.write_text(json.dumps(stats))

    model.register_forward_pre_hook(begin, with_kwargs=True)
    up.register_forward_hook(change)
    atexit.register(finish)
