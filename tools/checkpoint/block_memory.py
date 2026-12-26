"""Synthetic single-GPU inference memory and throughput for one MoE layer."""
import argparse
import csv
import gc
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from compressed_decode import DecodeAttention, SIZES, norm, relative_error, rope

# (routed width, largest shared width used in each model)
WIDTHS = {
    "0.6b": (320, dict(gqa=432, mla=320, lb=1088, **{"lb-gqa": 1344, "lb-decoupled": 1248})),
    "3b": (576, dict(gqa=824, mla=576, lb=2032, **{"lb-gqa": 2544, "lb-decoupled": 2272})),
    "8.7b": (832, dict(gqa=1208, mla=832, lb=2976, **{"lb-gqa": 3744, "lb-decoupled": 3296})),
}
MIB = 2**20


def prefill(a, x):
    """Causal attention over the complete prompt, including persistent cache writes."""
    b, n, _ = x.shape
    a.length = n
    angles = a.angles_at(0, n)
    if a.mode == "mla":
        q = F.linear(norm(F.linear(x, a.q_down), a.q_gain), a.q_up).view(b, n, a.heads, 128)
        q = torch.cat((q[..., :64], rope(q[..., 64:], angles)), -1)
        a.cache[:, :n].copy_(a.compress_mla(x, 0))
        k, v = a.expand(a.cache[:, :n], 0)
    else:
        q = rope(norm(F.linear(x, a.q).view(b, n, a.heads, 128), a.q_gain), angles)
        if a.mode == "lb-decoupled":
            content, pos = x.split((a.rank, 64), -1)
            k = F.linear(content, a.wk.flatten(0, 1)).view(b, n, a.heads, 64)
            v = F.linear(content, a.wv.flatten(0, 1)).view(b, n, a.heads, 128)
            k = torch.cat((pos.unsqueeze(2).expand_as(k), k), -1)
            a.inv_rms[:, :, :n].copy_((k.float().square().mean(-1) + 1e-5).rsqrt().transpose(1, 2))
            a.cache[:, :n, :a.rank].copy_(content)
            a.cache[:, :n, a.rank:].copy_(rope((pos * a.k_gain[:64]).unsqueeze(2), angles).squeeze(2))
            k = rope(norm(k, a.k_gain), angles)
        else:
            k, v = a.expand(x, 0)
            if a.mode == "lb":
                a.cache[:, :n].copy_(x)
            else:
                cache = a.cache[:, :n].view(b, n, 2, a.groups, 128)
                cache[:, :, 0].copy_(k)
                cache[:, :, 1].copy_(v)
    z = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                      v.transpose(1, 2), is_causal=True,
                                      enable_gqa=a.groups != a.heads)
    return F.linear(z.transpose(1, 2).flatten(2), a.out)


def swiglu(x, up, down):
    gate, value = F.linear(x, up).chunk(2, -1)
    return F.linear(F.silu(gate) * value, down)


class Block:
    def __init__(self, size, mode, scope, width, batch, length, device, dtype, seed):
        d = SIZES[size][0]
        self.lb = mode.startswith("lb")
        h = d // 2 if self.lb else d
        r = d // 2
        m = WIDTHS[size][0]
        self.splits = None
        self.input_dim = d if scope == "block" else h
        rng = torch.Generator(device=device).manual_seed(seed)

        def weight(*shape):
            return torch.empty(*shape, device=device, dtype=dtype).normal_(
                generator=rng, std=1 / math.sqrt(shape[-1]))

        if scope != "shared":
            self.a = DecodeAttention(mode, d, batch, length, device, dtype, seed)
            if mode == "mla":
                # The absorbed path uses copies of the projection slices.
                # Keep only the canonical weight and use views in this benchmark.
                self.a.wk, self.a.wv = self.a.kv_up.view(self.a.heads, 192, -1).split([64, 128], 1)
        if scope == "block":
            self.down, self.up = weight(r, d), weight(d, r)
            self.gains = torch.ones(6 if self.lb else 4, h, device=device, dtype=dtype)
            self.router = weight(256, h)
            self.fc1 = weight(256, 2*m, r)
            self.fc2 = weight(256, r, m)
        if scope != "attention":
            self.shared_in, self.shared_out = weight(2*width, h), weight(h, width)

    def shared(self, x):
        return swiglu(x, self.shared_in, self.shared_out)

    def moe(self, x):
        flat = x.flatten(0, 1)
        scores, ids = F.linear(flat, self.router).float().sigmoid().topk(8, dim=-1)
        weights = scores / scores.sum(-1, keepdim=True)
        order = ids.flatten().argsort()
        # The identical input is replayed. Freeze only split sizes outside capture.
        if self.splits is None:
            self.splits = torch.bincount(ids.flatten(), minlength=256).tolist()
        routed = flat if self.lb else F.linear(flat, self.down)
        packed = routed.index_select(0, order // 8)
        chunks = packed.split(self.splits)
        out = torch.cat([swiglu(chunks[i], self.fc1[i], self.fc2[i])
                         for i, count in enumerate(self.splits) if count])
        del packed, chunks
        out = out.index_select(0, order.argsort()).view(len(flat), 8, -1)
        y = (out * weights.to(out.dtype).unsqueeze(-1)).sum(1)
        del out
        if not self.lb:
            y = F.linear(y, self.up)
        return (y + self.shared(flat)).view_as(x)

    def run(self, x, scope, phase):
        if scope == "shared":
            return self.shared(x)

        def attention(z):
            if phase == "prefill":
                return prefill(self.a, z)
            self.a.length = self.a.cache.size(1) - 1
            return self.a.step(z)

        if scope == "attention":
            return attention(x)
        g = self.gains
        z = norm(F.linear(x, self.down), g[4]) if self.lb else x
        z = z + norm(attention(norm(z, g[0])), g[1])
        z = z + norm(self.moe(norm(z, g[2])), g[3])
        return x + F.linear(norm(z, g[5]), self.up) if self.lb else z


@torch.inference_mode()
def check(device, dtype):
    for mode, width in WIDTHS["0.6b"][1].items():
        model = Block("0.6b", mode, "block", width, 2, 17, device, dtype, 42)
        x = torch.randn(2, 17, 512, device=device, dtype=dtype)
        y = model.run(x, "block", "prefill")
        assert sum(model.splits) == 2 * 17 * 8
        model.splits = None
        z = model.run(x[:, -1:], "block", "decode")
        # BF16 absorption can change top-k routing. Check full equivalence in FP32.
        if dtype == torch.float32:
            relative_error(z, y[:, -1:])
        assert torch.isfinite(z).all() and torch.isfinite(y).all()
        a = model.a
        h = x[..., :a.input_dim]
        expected = prefill(a, h)[:, -1:]
        relative_error(model.run(h[:, -1:], "attention", "decode"), expected)
    print("Checks passed", device, dtype, flush=True)


def summarize_times(times_us, tokens):
    times = sorted(times_us)
    if not times or any(t <= 0 or not math.isfinite(t) for t in times):
        raise ValueError("Invalid CUDA event timings")
    mean = statistics.fmean(times)
    return dict(reps=len(times), tokens_per_call=tokens, mean_us=round(mean, 3),
                median_us=round(statistics.median(times), 3),
                p95_us=round(times[math.ceil(.95 * len(times)) - 1], 3),
                tokens_per_s=round(tokens * 1e6 / mean, 2))


def time_calls(run, reps, warmup, tokens):
    # Allocate event handles before timing. Keep host sync outside the loop.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(reps + 1)]
    for event in events:
        event.record()
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    events[0].record()
    for event in events[1:]:
        run()
        event.record()
    events[-1].synchronize()
    return summarize_times([a.elapsed_time(b) * 1000 for a, b in zip(events, events[1:])], tokens)


@torch.inference_mode()
def measure(args, size, mode, phase, scope, width, *, profile=False):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    b, n = args.batch, args.length
    torch.manual_seed(args.seed)
    model = Block(size, mode, scope, width, b, n, "cuda", torch.bfloat16, args.seed)
    cache = 0
    if scope != "shared":
        a = model.a
        cache = a.cache.nbytes + (a.inv_rms.nbytes if hasattr(a, "inv_rms") else 0)
        if phase == "decode":
            prefix = torch.randn(b, n-1, a.input_dim, device="cuda", dtype=torch.bfloat16)
            a.append(prefix)
            del prefix
    state = torch.cuda.memory_allocated() - initial
    x = torch.randn(b, n if phase == "prefill" else 1, model.input_dim,
                    device="cuda", dtype=torch.bfloat16)

    def run():
        return model.run(x, scope, phase)

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    assert torch.isfinite(y).all()
    del y
    row = dict(size=size, mode=mode, scope=scope, phase=phase, batch=b, length=n,
               shared_width=width, cache_mib=cache/MIB, state_ex_cache_mib=(state-cache)/MIB,
               input_mib=x.nbytes/MIB, eager_peak_mib=(peak-initial)/MIB,
               eager_extra_mib=(peak-base)/MIB, graph_capture_peak_mib="",
               graph_extra_mib="", graph_live_mib="", replay_increment_mib="",
               gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, seed=args.seed)
    timed = run
    if not args.eager_only:
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with torch.cuda.graph(graph):
            output = run()
        torch.cuda.synchronize()
        capture = torch.cuda.max_memory_allocated()
        graph_live = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        replay = torch.cuda.max_memory_allocated()
        relative_error(output, run())
        timed = graph.replay
        if profile:
            # Isolate exactly one fixed-context graph, excluding setup and warmup.
            for _ in range(args.warmup):
                timed()
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            try:
                timed()
                torch.cuda.synchronize()
            finally:
                torch.cuda.profiler.stop()
            return
        row.update(graph_capture_peak_mib=(capture-initial)/MIB,
                   graph_extra_mib=(capture-before)/MIB,
                   graph_live_mib=(graph_live-initial)/MIB,
                   replay_increment_mib=(replay-graph_live)/MIB)
    row.update(execution="eager" if args.eager_only else "cuda_graph",
               warmup=args.warmup, active_experts=sum(bool(c) for c in model.splits)
               if model.splits is not None else "")
    row.update(time_calls(timed, args.reps, args.warmup, b * x.shape[1]))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    p.add_argument("--modes", nargs="+", choices=WIDTHS["3b"][1], default=list(WIDTHS["3b"][1]))
    p.add_argument("--phases", nargs="+", choices=["decode", "prefill"], default=["decode", "prefill"])
    p.add_argument("--scopes", nargs="+", choices=["attention", "shared", "block"],
                   default=["attention", "shared", "block"])
    p.add_argument("--controls", action="store_true", help="Also run LB variants at baseline shared widths")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--eager-only", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.batch < 1 or args.length < 2:
        p.error("batch must be positive and length at least two")
    if min(args.reps, args.warmup) < 1:
        p.error("reps and warmup must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    check("cpu", torch.float32)
    if torch.cuda.is_available():
        check("cuda", torch.bfloat16)
    if args.check_only:
        return
    if not torch.cuda.is_available() or not args.out:
        p.error("CUDA and --out required for measurement")
    with args.out.open("x", newline="") as f:
        writer = None
        for size in args.sizes:
            widths = WIDTHS[size][1]
            for mode in args.modes:
                for phase in args.phases:
                    for scope in args.scopes:
                        values = [0 if scope == "attention" else widths[mode]]
                        if args.controls and mode.startswith("lb") and scope != "attention":
                            values.append(widths["gqa" if mode == "lb-gqa" else "mla"])
                        matched = None
                        for width in values:
                            row = measure(args, size, mode, phase, scope, width)
                            if writer is None:
                                writer = csv.DictWriter(f, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            f.flush()
                            print(size, mode, phase, scope, width, row["execution"],
                                  row["tokens_per_s"], "tokens/s", row["mean_us"], "mean us",
                                  row["median_us"], "median us", row["p95_us"], "p95 us",
                                  "active experts", row["active_experts"], "MiB: cache", row["cache_mib"],
                                  "eager peak", round(row["eager_peak_mib"], 2),
                                  "extra", round(row["eager_extra_mib"], 2),
                                  "graph extra", row["graph_extra_mib"], flush=True)
                            if matched is None:
                                matched = row
                            else:
                                print("WIDTH EFFECT", size, mode, phase, scope,
                                      f"{width} -> {matched['shared_width']}",
                                      *(f"{key}={matched[key]-row[key]:+.3f}" for key in
                                        ("state_ex_cache_mib", "eager_peak_mib",
                                         "eager_extra_mib", "graph_extra_mib", "tokens_per_s", "mean_us")
                                        if row[key] != ""), flush=True)


if __name__ == "__main__":
    main()
