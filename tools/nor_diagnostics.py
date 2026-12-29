"""0.6B frozen checkpoint diagnostics. Use DIAGNOSTIC=all bash tools/run_nor_paths.sh."""
import csv
import hashlib
import math
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from probe_nor import windows


def save(path, rows):
    if not rows:
        raise ValueError(f"No measurements for {path}")
    tmp = path.with_suffix(".partial")
    with tmp.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        for row in rows:
            if not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
                raise ValueError(row)
            writer.writerow(row)
    tmp.rename(path)


def global_wrapper(layers, mode):
    if mode in ("global", "nor7"):
        return layers[0].pair_residual
    if mode == "localglobal":
        return layers[0].global_residual
    return None


def gate_rows(layers, mode):
    """Track only the direct skip coefficient. Separate global and inner routes."""
    def record(name, depth, gates, product):
        alpha = 1.
        for gate in gates:
            alpha = alpha * gate.coefficients(gate.gate)[0].flatten().double()
        product = product * alpha
        row = dict(route=name, depth=depth, alpha_mean=alpha.mean().item(),
                   cumulative_mean=product.mean().item(),
                   cumulative_rms=product.square().mean().sqrt().item(),
                   cumulative_p50=product.median().item())
        return product, row

    wrapper = global_wrapper(layers, mode)
    if wrapper is not None:
        _, row = record("global_skip", len(layers), [wrapper.write_gate], 1.)
        yield row
    product = 1.
    for depth, layer in enumerate(layers, 1):
        if layer.outer_residual is None:
            gates = [layer.post_attn_residual_gate, layer.post_mlp_residual_gate]
            name = "inner_chain" if wrapper is not None else "serial_skip"
        else:
            gates = [layer.outer_residual.write_gate]
            name = "local_skip"
        product, row = record(name, depth, gates, product)
        yield row


def collect(stack, decoder, layers, mode, positions):
    states = {}

    def sample(name, t):
        if name in states or t.ndim != 3 or t.shape[1] != 1:
            raise RuntimeError(f"Unexpected {name} shape or repeated call: {t.shape}")
        states[name] = t[:, 0].index_select(0, positions).float()

    def initial(module, args, kwargs):
        sample("input", args[0] if args else kwargs["hidden_states"])

    def observe(name):
        def hook(module, args, output):
            sample(name, output[0] if isinstance(output, tuple) else output)
        return hook

    stack.enter_context(decoder.register_forward_pre_hook(initial, with_kwargs=True))
    stack.enter_context(layers[0].self_attention.register_forward_hook(observe("attention1")))
    wrapper = global_wrapper(layers, mode)
    for i, layer in enumerate(layers, 1):
        name = "pre_global" if wrapper is not None and i == len(layers) else f"layer{i}"
        stack.enter_context(layer.register_forward_hook(observe(name)))
    if wrapper is not None:
        stack.enter_context(wrapper.register_forward_hook(observe("post_global")))
    return states


def retention(states, tokens):
    """Fit on entire windows, never split tokens within a document across folds."""
    count, n = tokens.shape
    split = 3 * count // 4
    cut = split * n
    if cut < 1024 or count - split < 2:
        raise ValueError("Retention needs at least 8 windows and 1024 sampled training tokens")
    targets = torch.cat([states["input"], states["attention1"]], dim=-1).double()
    width = states["input"].size(-1)
    center = targets[:cut].mean(0)
    targets -= center
    # Closed-set retrieval from unique token embeddings in the held-out windows.
    ids = tokens[split:].flatten()
    unique, labels = torch.unique(ids, return_inverse=True)
    prototypes = torch.zeros(len(unique), width, device=targets.device, dtype=torch.float64)
    prototypes.index_add_(0, labels, targets[cut:, :width] + center[:width])
    prototypes = F.normalize(prototypes, dim=-1)
    for name, state in states.items():
        if name in ("input", "attention1"):
            continue
        x = state.double()
        x -= x[:cut].mean(0)
        train, test = x[:cut], x[cut:]
        gram = train.T @ train
        ridge = gram.diagonal().mean() * 1e-3
        gram.diagonal().add_(ridge)
        estimate = test @ torch.linalg.solve(gram, train.T @ targets[:cut])
        scores = {}
        for key, sl in [("input", slice(None, width)), ("attention1", slice(width, None))]:
            y = targets[cut:, sl]
            scores[key + "_r2"] = (1 - (estimate[:, sl] - y).square().sum() /
                                    (y - y.mean(0)).square().sum()).item()
        a = test - test.mean(0)
        b = targets[cut:, :width] - targets[cut:, :width].mean(0)
        cka = (a.T @ b).square().sum() / ((a.T @ a).norm() * (b.T @ b).norm())
        query = F.normalize(estimate[:, :width] + center[:width], dim=-1)
        best = torch.cat([(chunk @ prototypes.T).argmax(1) for chunk in query.split(256)])
        yield dict(site=name, train_windows=split, test_windows=count-split, tokens_per_window=n,
                   candidates=len(unique), retrieval=(best == labels).float().mean().item(),
                   input_cka=cka.item(), **scores)


def matched_rows(layers, loss, window, capture, compare, intervene):
    with ExitStack() as stack:
        refs = [capture(stack, layer) for layer in layers[1:]]
        clean = loss()
    for depth, ref in enumerate(refs, 2):
        for fraction in (0.1, 0.2):
            row = dict(window=window, layer=depth, fraction=fraction, clean=clean)
            for kind in ("matched", "random"):
                value, edited = intervene(layers[depth-1], loss, kind, fraction,
                                          seed=42000 + 100 * window + depth)
                stats = compare(ref, edited)
                if abs(stats["read_change"] - fraction) > 0.005:
                    raise RuntimeError(f"Unmatched perturbation at layer {depth}: {stats}")
                row[kind] = value - clean
                row.update({kind + "_" + k: v for k, v in stats.items()})
            row["excess"] = row["matched"] - row["random"]
            yield row


@torch.no_grad()
def run(kind, mode, step, out, data, count, length, vocab, model, decoder, layers,
        capture, compare, intervene):
    prefix = f"{mode}-{step}"
    meta = dict(model=mode, step=step)
    if kind in ("gates", "all"):
        if getattr(layers[0], "post_attn_residual_gate", None) is not None:
            save(out / f"{prefix}-gates.csv", [dict(meta, **r) for r in gate_rows(layers, mode)])
        else:
            print(f"{mode}: no learned residual gates, skipping gate coefficients")
    if kind == "gates":
        return
    ids = windows(data, count, length)
    if ids.min() < 0 or ids.max() >= vocab:
        raise ValueError("Invalid token IDs")
    meta["digest"] = hashlib.sha256(ids.tobytes()).hexdigest()
    device = next(model.parameters()).device
    pos = torch.arange(length, device=device)[None, :]
    positions = torch.linspace(0, length - 1, min(256, length), device=device).long()
    inputs = torch.from_numpy(ids).to(device)
    samples, rows = [], []
    for i, tokens in enumerate(inputs):
        def loss():
            return model(tokens[None, :-1], pos, None, labels=tokens[None, 1:]).float().mean().item()

        if kind in ("retention", "all"):
            with ExitStack() as stack:
                states = collect(stack, decoder, layers, mode, positions)
                loss()
                if len(states) != 2 + len(layers) + int(global_wrapper(layers, mode) is not None):
                    raise RuntimeError(f"Missing activation hooks: {list(states)}")
                samples.append(states)
        if kind in ("matched", "all"):
            rows.extend(dict(meta, **r) for r in matched_rows(layers, loss, i, capture, compare, intervene))
        print(f"{prefix} {kind} window {i+1}/{count}", flush=True)
    if rows:
        save(out / f"{prefix}-matched.csv", rows)
    if samples:
        states = {k: torch.cat([s[k] for s in samples]) for k in samples[0]}
        save(out / f"{prefix}-retention.csv", [
            dict(meta, **r) for r in retention(states, inputs[:, positions])
        ])
