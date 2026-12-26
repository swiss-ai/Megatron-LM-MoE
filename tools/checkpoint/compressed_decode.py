"""Single-layer incremental attention benchmark for the Latent Blocks ladder.

Synthetic normalized attention inputs, untied random weights, batch-first tensors.
No training model imports. See compressed_decode.md for the measurement boundary.
"""
import argparse
import csv
import math
import platform
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F


SIZES = {"0.6b": (512, 7), "3b": (1024, 12), "8.7b": (1536, 17)}
MODES = ("gqa", "mla", "lb", "lb-gqa", "lb-decoupled", "lb-tiled", "lb-expanded", "mla-expanded")
HEAD = 128


def norm(x, gain):
    return F.rms_norm(x, (x.size(-1),), gain, eps=1e-5)


def rope(x, angles):
    # Rotate the leading coordinates, in split-half order.
    cos, sin = angles
    dim = cos.size(-1) * 2
    a, b = x[..., :dim].chunk(2, -1)
    parts = [a * cos - b * sin, b * cos + a * sin]
    if dim < x.size(-1):
        parts.append(x[..., dim:])
    return torch.cat(parts, dim=-1)


class DecodeAttention:
    """Caches one sequence batch with a shared length and no padding."""

    def __init__(self, mode, width, batch, capacity, device, dtype, seed):
        self.mode = mode
        self.heads = h = width // HEAD
        self.groups = g = h // 4 if mode in ("gqa", "lb-gqa") else h
        self.input_dim = d = width // 2 if mode.startswith("lb") else width
        self.rank = r = width // 2 - 64
        self.length = 0
        rng = torch.Generator(device=device).manual_seed(seed)

        def rand(*shape):
            return torch.randn(*shape, device=device, generator=rng, dtype=torch.float32)

        def matrix(n, m):
            return (rand(n, m) / math.sqrt(m)).to(dtype)

        def gain(n):
            return (1 + .1 * rand(n)).to(dtype)

        if mode == "lb-decoupled":
            self.q = matrix(width, d)
            self.wk = matrix(h * 64, r).view(h, 64, r)
            self.wv = matrix(h * HEAD, r).view(h, HEAD, r)
            self.q_gain, self.k_gain = gain(HEAD), gain(HEAD)
        elif mode.startswith("mla"):
            self.q_down = matrix(width // 2, d)
            self.q_up = matrix(width, width // 2)
            self.kv_down = matrix(r + 64, d)
            self.kv_up = matrix(h * 192, r)
            self.q_gain, self.k_gain = gain(width // 2), gain(r)
            wk, wv = self.kv_up.view(h, 192, r).split([64, 128], dim=1)
            self.wk, self.wv = wk.contiguous(), wv.contiguous()
        else:
            self.q = matrix(width, d)
            self.kv = matrix(2 * g * HEAD, d)
            self.q_gain, self.k_gain = gain(HEAD), gain(HEAD)
        self.out = matrix(d, width)
        # The shared latent GQA recipes retain the block's 64 rotary channels.
        rot = 128 if mode == "gqa" else 64
        freq = 10000. ** (-torch.arange(0, rot, 2, device=device).float() / rot)
        angle = torch.arange(capacity, device=device).float()[:, None, None] * freq
        self.angles = (angle.cos().to(dtype), angle.sin().to(dtype))
        cache_width = width // 2 if mode in ("lb", "lb-tiled", "mla") else 2 * g * HEAD
        if mode == "lb-decoupled":
            cache_width = r + 64
            # Shared rotary key, but each head has a different key RMS.
            self.inv_rms = torch.empty(batch, h, capacity, device=device, dtype=dtype)
        self.cache = torch.empty(batch, capacity, cache_width, device=device, dtype=dtype)

    def angles_at(self, start, end):
        return tuple(t[start:end] for t in self.angles)

    def query(self, x, pos):
        if self.mode.startswith("mla"):
            low = norm(F.linear(x, self.q_down), self.q_gain)
            q = F.linear(low, self.q_up).unflatten(-1, (self.heads, HEAD))
            return torch.cat((q[..., :64], rope(q[..., 64:], self.angles_at(pos, pos+1))), -1)
        q = F.linear(x, self.q).unflatten(-1, (self.heads, HEAD))
        return rope(norm(q, self.q_gain), self.angles_at(pos, pos+1))

    def compress_mla(self, x, start):
        low, key = F.linear(x, self.kv_down).split([self.rank, 64], -1)
        angles = self.angles_at(start, start+x.size(1))
        key = rope(key.unsqueeze(2), angles).squeeze(2)
        return torch.cat((norm(low, self.k_gain), key), -1)

    def expand(self, x, start):
        if self.mode.startswith("mla"):
            low, key = x.split([self.rank, 64], -1)
            kv = F.linear(low, self.kv_up).unflatten(-1, (self.heads, 192))
            k, v = kv.split([64, 128], -1)
            return torch.cat((k, key.unsqueeze(2).expand_as(k)), -1), v
        kv = F.linear(x, self.kv).unflatten(-1, (self.groups, 2 * HEAD))
        k, v = kv.chunk(2, -1)
        return rope(norm(k, self.k_gain), self.angles_at(start, start+x.size(1))), v

    def append(self, x):
        start = self.length
        end = start + x.size(1)
        if end > self.cache.size(1) or x.shape[0] != self.cache.shape[0]:
            raise ValueError("cache capacity or batch mismatch")
        if self.mode == "lb-decoupled":
            content, pos = x.split([self.rank, 64], -1)
            k = F.linear(content, self.wk.flatten(0, 1)).unflatten(-1, (self.heads, 64))
            sq = k.float().square().sum(-1) + pos.float().square().sum(-1, keepdim=True)
            self.inv_rms[:, :, start:end].copy_((sq / HEAD + 1e-5).rsqrt().transpose(1, 2))
            rotated = rope((pos * self.k_gain[:64]).unsqueeze(2), self.angles_at(start, end))
            self.cache[:, start:end, :self.rank].copy_(content)
            self.cache[:, start:end, self.rank:].copy_(rotated.squeeze(2))
            self.length = end
            return
        if self.mode.startswith("mla"):
            x = self.compress_mla(x, start)
        if self.mode in ("lb", "lb-tiled", "mla"):
            self.cache[:, start:end].copy_(x)
        else:
            k, v = self.expand(x, start)
            dest = self.cache[:, start:end].unflatten(-1, (2, self.groups, HEAD))
            dest[:, :, 0].copy_(k)
            dest[:, :, 1].copy_(v)
        self.length = end

    def absorbed(self, q, cache):
        # QK and PV in the compressed space. Scale by the original head width.
        q = q.squeeze(1)
        if self.mode == "lb-decoupled":
            rotary, feature = q.split(64, -1)
            feature = feature * self.k_gain[64:]
        else:
            feature, rotary = q.split(64, -1)
        content = torch.bmm(feature.transpose(0, 1), self.wk).transpose(0, 1)
        scores = torch.bmm(torch.cat((content, rotary), -1), cache.transpose(1, 2))
        if self.mode == "lb-decoupled":
            scores.mul_(self.inv_rms[:, :, :self.length])
        p = (scores.float() / math.sqrt(HEAD)).softmax(-1).to(q.dtype)
        z = torch.bmm(p, cache[:, :, :self.rank])
        return torch.bmm(z.transpose(0, 1), self.wv.transpose(1, 2)).transpose(0, 1).unsqueeze(1)

    def tiled(self, q, cache, tile=1024):
        # Online softmax over reconstructed chunks. Keep accumulators in FP32.
        query = q.transpose(1, 2)
        peak = total = acc = None
        for start in range(0, cache.size(1), tile):
            k, v = self.expand(cache[:, start:start+tile], start)
            logits = (query @ k.permute(0, 2, 3, 1)).float() / math.sqrt(HEAD)
            high = logits.amax(-1, keepdim=True)
            if peak is not None:
                high = torch.maximum(high, peak)
                scale = (peak - high).exp()
            prob = (logits - high).exp()
            part = (prob.to(v.dtype) @ v.transpose(1, 2)).float()
            denom = prob.sum(-1, keepdim=True)
            acc = part if peak is None else acc * scale + part
            total = denom if peak is None else total * scale + denom
            peak = high
            del k, v
        return (acc / total).to(q.dtype).transpose(1, 2)

    def step(self, x):
        if x.size(1) != 1:
            raise ValueError("decode expects one token")
        q = self.query(x, self.length)
        self.append(x)
        cache = self.cache[:, :self.length]
        if self.mode in ("mla", "lb-decoupled"):
            z = self.absorbed(q, cache)
        elif self.mode == "lb-tiled":
            z = self.tiled(q, cache)
        else:
            if self.mode == "lb":
                k, v = self.expand(cache, 0)
            else:
                k, v = cache.unflatten(-1, (2, self.groups, HEAD)).unbind(2)
            # All positions in the prefix are visible to the newest query.
            z = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                enable_gqa=self.groups != self.heads,
            ).transpose(1, 2)
        return F.linear(z.flatten(2), self.out)

    def reference(self, x):
        # Explicit, full-prefix attention independent of cache state and SDPA.
        q = self.query(x[:, -1:], x.size(1)-1)
        if self.mode.startswith("mla"):
            x = self.compress_mla(x, 0)
        if self.mode == "lb-decoupled":
            content, pos = x.split([self.rank, 64], -1)
            k = torch.einsum("btd,hkd->bthk", content, self.wk)
            k = torch.cat((pos.unsqueeze(2).expand_as(k), k), -1)
            k = rope(norm(k, self.k_gain), self.angles_at(0, x.size(1)))
            v = torch.einsum("btd,hvd->bthv", content, self.wv)
        else:
            k, v = self.expand(x, 0)
        repeat = self.heads // self.groups
        k, v = (a.repeat_interleave(repeat, dim=2).float() for a in (k, v))
        scores = torch.einsum("bqhd,bthd->bhqt", q.float(), k) / math.sqrt(HEAD)
        z = torch.einsum("bhqt,bthd->bqhd", scores.softmax(-1), v)
        return F.linear(z.to(q.dtype).flatten(2), self.out)


def relative_error(y, ref):
    err = ((y.float()-ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()
    if not math.isfinite(err) or err > (.03 if y.dtype == torch.bfloat16 else 1e-4):
        raise ValueError(f"decode relative L2 error {err}")
    return err


@torch.inference_mode()
def check(device, dtype):
    cases = [(mode, 512) for mode in MODES]
    cases.extend((mode, width) for mode in ("lb-gqa", "lb-decoupled") for width, _ in SIZES.values() if width != 512)
    for mode, width in cases:
        model = DecodeAttention(mode, width, 2, 19, device, dtype, 42)
        if mode == "lb-gqa":
            assert model.groups == width // 512
            assert model.input_dim == width // 2
            assert model.angles[0].size(-1) * 2 == 64
        x = torch.randn(2, 19, model.input_dim, device=device, dtype=dtype)
        model.append(x[:, :15])
        for pos in range(15, 19):
            y = model.step(x[:, pos:pos+1])
            relative_error(y, model.reference(x[:, :pos+1]))
        assert model.length == 19
        if mode == "lb-tiled":
            z = model.tiled(model.query(x[:, -1:], 18), model.cache, tile=5)
            relative_error(F.linear(z.flatten(2), model.out), model.reference(x))
        assert model.cache.size(-1) == (2 * width if mode.endswith("expanded") else width // 2)
        if mode == "lb-gqa":
            # Check that the persistent cache contains projected, rotated K and V.
            k, v = model.expand(x, 0)
            relative_error(model.cache, torch.stack((k, v), dim=2).flatten(2))
    print(f"Incremental checks passed: {device}, {dtype}", flush=True)

@torch.inference_mode()
def measure(args, size, mode, batch, length):
    width, layers = SIZES[size]
    model = DecodeAttention(mode, width, batch, length, "cuda", torch.bfloat16, args.seed)
    torch.manual_seed(args.seed)
    x = torch.randn(batch, length, model.input_dim, device="cuda", dtype=torch.bfloat16)
    model.append(x[:, :-1])
    token = x[:, -1:].contiguous()
    err = relative_error(model.step(token), model.reference(x))
    del x

    def step():
        model.length = length - 1
        return model.step(token)

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del y
    run = step
    if not args.eager:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = step()
        run = graph.replay
        run()
        relative_error(output, step())
    for _ in range(args.warmup):
        run()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(args.reps+1)]
    for e in events:
        e.record()
    torch.cuda.synchronize()
    events[0].record()
    for e in events[1:]:
        run()
        e.record()
    torch.cuda.synchronize()
    times = sorted(a.elapsed_time(b)*1000 for a, b in zip(events, events[1:]))
    cache_bytes = model.cache.numel() * model.cache.element_size()
    if mode == "lb-decoupled":
        cache_bytes += model.inv_rms.numel() * model.inv_rms.element_size()
    # LB retains an MLA first layer. Expanded LB expands only the MoE layers.
    stack_bytes = cache_bytes * layers
    if mode in ("lb-expanded", "lb-decoupled"):
        stack_bytes = cache_bytes * (layers-1) + batch * length * width
    return dict(size=size, mode=mode, batch=batch, length=length,
                mean_us=round(statistics.fmean(times), 3),
                median_us=round(statistics.median(times), 3),
                p95_us=round(times[math.ceil(.95*len(times))-1], 3),
                cache_mib=cache_bytes / 2**20, stack_cache_mib=stack_bytes / 2**20,
                eager_extra_mib=round(peak / 2**20, 3), rel_l2=err,
                gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                cuda=torch.version.cuda, platform=platform.system(), graph=not args.eager,
                reps=args.reps, seed=args.seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--lengths", nargs="+", type=int, default=[2048, 8192])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--eager", action="store_true")
    args = p.parse_args()
    if min(args.lengths) < 2 or min(args.batches + [args.warmup, args.reps]) < 1:
        p.error("lengths must be >=2 and other counts positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    check("cpu", torch.float32)
    if not torch.cuda.is_available():
        if args.check_only:
            return
        p.error("CUDA required for timing")
    torch.backends.cuda.matmul.allow_tf32 = False
    check("cuda", torch.bfloat16)
    if args.check_only:
        return
    if not args.out:
        p.error("supply --out with a new CSV path")
    with args.out.open("x", newline="") as f:
        writer = None
        for size in args.sizes:
            for batch in args.batches:
                for length in args.lengths:
                    for mode in args.modes:
                        row = measure(args, size, mode, batch, length)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()
                        print(size, batch, length, mode, "mean", row["mean_us"], "us",
                              "median", row["median_us"], "us", "reps", row["reps"],
                              row["cache_mib"], "MiB", flush=True)


if __name__ == "__main__":
    main()
