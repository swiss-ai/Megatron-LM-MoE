"""Paired v4 residual diagnostics. See run_nor_probe.sh for the cluster entry point."""
import csv
import hashlib
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def windows(data, count, length):
    """Uniformly sample distinct eligible indexed sequences, one contiguous window each."""
    rng = np.random.default_rng(42)
    if data.suffix == ".npy":
        a = np.load(data, allow_pickle=False, mmap_mode="r")
        if a.ndim != 2 or a.shape[1] != length + 1 or a.dtype.kind not in "iu":
            raise ValueError("Expected integer [windows, length+1] unpadded token IDs")
        if len(a) < count:
            raise ValueError("Insufficient windows")
        return np.array(a[:count], dtype=np.int64)
    from megatron.core.datasets.indexed_dataset import IndexedDataset

    shards = [IndexedDataset(str(p.with_suffix(""))) for p in sorted(data.glob("*.idx"))]
    eligible = [(i, int(j)) for i, ds in enumerate(shards)
                for j in np.flatnonzero(ds.sequence_lengths >= length + 1)]
    if len(eligible) < count:
        raise ValueError(f"Only {len(eligible)} eligible sequences in {data}. Reduce LENGTH or WINDOWS.")
    rows = []
    for k in rng.choice(len(eligible), count, replace=False):
        i, j = eligible[k]
        ds = shards[i]
        offset = int(rng.integers(int(ds.sequence_lengths[j]) - length))
        rows.append(ds.get(j, offset=offset, length=length + 1))
    return np.asarray(rows, dtype=np.int64)


def rms(x):
    return x.float().square().mean().sqrt()


def cosine(x, y):
    return F.cosine_similarity(x.float(), y.float(), dim=-1).mean()


def sites(layers):
    for i, layer in enumerate(layers, 1):
        yield i, "attention", layer.post_attn_residual_gate
        yield i, "dense" if i == 1 else "moe", layer.post_mlp_residual_gate
        if layer.outer_residual is not None:
            yield i, "outer", layer.outer_residual.write_gate


class Trace:
    def __init__(self, layers):
        self.rows = {}
        self.handles = []
        for i, layer in enumerate(layers, 1):
            self.handles.append(layer.register_forward_hook(
                partial(self.block, i), with_kwargs=True))
        for i, name, module in sites(layers):
            self.handles.append(module.register_forward_hook(partial(self.gate, i, name)))

    def close(self):
        for handle in self.handles:
            handle.remove()

    def record(self, key, x, y):
        if key in self.rows:
            raise RuntimeError(f"Unexpected repeated site {key}")
        row = self.rows[key] = dict(input_rms=rms(x), output_rms=rms(y),
                                    input_output_cos=cosine(x, y), change_rms=rms(y.float()-x.float()))
        def capture(name, grad):
            row[name] = rms(grad.detach())
        x.register_hook(partial(capture, "grad_input_rms"))
        y.register_hook(partial(capture, "grad_output_rms"))
        return row

    @torch.no_grad()
    def block(self, i, module, args, kwargs, output):
        x = args[0] if args else kwargs["hidden_states"]
        self.record((i, "block"), x, output[0])

    @torch.no_grad()
    def gate(self, i, name, module, args, output):
        x, h = args[:2]
        row = self.record((i, name), x, output)
        alpha, beta = module.coefficients(module.gate)
        skip, write = alpha * x.float(), beta * h.float()
        low, median, high = torch.quantile(beta, beta.new_tensor([.05, .5, .95]))
        row.update(beta_mean=beta.mean(), beta_p05=low, beta_p50=median, beta_p95=high,
                   skip_rms=rms(skip), write_rms=rms(write), skip_write_cos=cosine(skip, write),
                   write_over_skip=rms(write)/rms(skip).clamp_min(1e-12))

    def finish(self):
        result = {}
        for key, row in self.rows.items():
            for name in ("grad_input_rms", "grad_output_rms"):
                if name not in row:
                    raise RuntimeError(f"No {name} for {key}")
            result[key] = dict(zip(row, torch.stack(list(row.values())).tolist()))
        self.rows.clear()
        return result


def probe(layers, rows, loss_fn, n_bypass):
    trace = Trace(layers)
    records = []
    try:
        for j, row in enumerate(rows):
            loss = loss_fn(row)
            loss.backward()
            values = trace.finish()
            nll = float(loss.detach())
            print(f"window {j+1}/{len(rows)} NLL={nll:.5f}", flush=True)
            for (i, name), stats in values.items():
                records.append(dict(window=j, layer=i, site=name, nll=nll, **stats))
    finally:
        trace.close()
    # Compare interventions with a separate clean forward under identical no-grad settings.
    if n_bypass:
        with torch.no_grad():
            subset = rows[:n_bypass]
            clean = torch.stack([loss_fn(row) for row in subset])
            by_key = {(r["window"], r["layer"], r["site"]): r for r in records}
            for i, name, gate in sites(layers):
                handle = gate.register_forward_hook(lambda m, args, y: args[0])
                try:
                    delta = torch.stack([loss_fn(row) for row in subset]) - clean
                finally:
                    handle.remove()
                for j, value in enumerate(delta.tolist()):
                    by_key[j, i, name]["bypass_delta_nll"] = value
                print(f"bypass {i} {name} delta NLL={delta.mean().item():+.6f}", flush=True)
                if name == "outer":
                    # Force beta=1: keep the normalized inner state, remove the direct skip.
                    handle = gate.register_forward_hook(lambda m, args, y: args[1])
                    try:
                        delta = torch.stack([loss_fn(row) for row in subset]) - clean
                    finally:
                        handle.remove()
                    for j, value in enumerate(delta.tolist()):
                        by_key[j, i, name]["inner_only_delta_nll"] = value
    if not all(np.isfinite(v) for r in records for k, v in r.items() if k != "site"):
        raise ValueError("Non-finite metric")
    return records


def main():
    mode, out, data = sys.argv[1:4]
    step, count, length, bypass = map(int, sys.argv[4:8])
    del sys.argv[1:8]
    if not (0 <= bypass <= count and count > 0 and 0 < length <= 8192):
        raise ValueError("Require 0 <= BYPASS <= WINDOWS, WINDOWS > 0, 0 < LENGTH <= 8192")
    from megatron.training import get_args
    from megatron.training.initialize import initialize_megatron
    from megatron.training.training import get_model
    from megatron.training.checkpointing import load_checkpoint
    from megatron.core.transformer.moe.router import TopKRouter
    from gpt_builders import gpt_builder
    from model_provider import model_provider

    initialize_megatron()
    args = get_args()
    if (args.world_size != 1 or args.num_layers != 7 or args.hidden_size != 512
            or not args.residual_gate or not args.sandwich_norm
            or args.nested_residual_gate != (mode == "nested")
            or args.attention_dropout or args.hidden_dropout):
        raise RuntimeError("Expected a single GPU and the matching zero-dropout 0.6B v4 checkpoint")
    models = get_model(partial(model_provider, gpt_builder), wrap_with_ddp=False)
    loaded, _ = load_checkpoint(models, None, None, strict=True)
    if loaded != step:
        raise RuntimeError(f"Expected step {step}, got {loaded}")
    model = models[0]
    net = model
    while hasattr(net, "module"):
        net = net.module
    layers = list(net.decoder.layers)
    assert len(layers) == 7
    assert all((l.outer_residual is not None) == (mode == "nested")
               and l.residual_output_scale is None for l in layers)
    # Transformer Engine needs training kernels for backward. Freeze routing statistics.
    model.train()
    routers = [m for m in model.modules() if isinstance(m, TopKRouter)]
    assert len(routers) == 6, len(routers)
    for router in routers:
        router.eval()
    ids = windows(Path(data), count, length)
    if ids.min() < 0 or ids.max() >= args.padded_vocab_size:
        raise ValueError("Out-of-vocabulary probe input")
    pos = torch.arange(length, device="cuda").unsqueeze(0)
    def loss_fn(row):
        model.zero_grad(set_to_none=True)
        tokens = row[:-1].contiguous().unsqueeze(0)
        labels = row[1:].contiguous().unsqueeze(0)
        return model(tokens, pos, None, labels=labels).float().mean()

    records = probe(layers, torch.from_numpy(ids).cuda(), loss_fn, bypass)
    expected = 28 if mode == "nested" else 21
    if len(records) != count * expected:
        raise RuntimeError("Some layer/gate hooks were skipped")
    save(Path(out), mode, records, dict(
        mode=mode, checkpoint=args.load, step=step, windows=count, length=length,
        bypass=bypass, data=data, tokens_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
    torch.distributed.destroy_process_group()


def save(out, mode, records, meta):
    with (out / f"{mode}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)
    (out / f"{mode}.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
