"""Measure GPU allocations for training a synthetic MoE block."""

import argparse
import csv
import gc
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from block_memory import MIB, WIDTHS, Block
from compressed_decode import norm, rope


MODES = ("gqa", "gqa-latent-write", "lb-gqa", "mla", "lb")


class TrainingBlock(Block):
    def __init__(self, mode, width, batch, length, device, dtype, seed):
        attention_mode = "gqa" if mode == "gqa-latent-write" else mode
        super().__init__("3b", attention_mode, "block", width, batch, length, device, dtype, seed)
        del self.a.cache  # Training does not persist KV across calls.
        if attention_mode == "gqa":
            # The 3B training recipes rotate 64 of the 128 Q/K coordinates.
            freq = 10000.0 ** (-torch.arange(0, 64, 2, device=device).float() / 64)
            angle = torch.arange(length, device=device).float()[:, None, None] * freq
            self.a.angles = angle.cos().to(dtype), angle.sin().to(dtype)
        self.latent_write = mode == "gqa-latent-write"
        if self.latent_write:
            rng = torch.Generator(device=device).manual_seed(seed + 1)
            self.write_down = torch.randn(512, 1024, device=device, dtype=dtype, generator=rng)
            self.write_up = torch.randn(1024, 512, device=device, dtype=dtype, generator=rng)
            self.write_down.mul_(1 / math.sqrt(1024))
            self.write_up.mul_(1 / math.sqrt(512))

        # Each expert is a separate leaf. Backward through a slice of a single
        # trainable bank would allocate a bank-sized gradient for every expert.
        self.fc1 = tuple(weight.detach().requires_grad_() for weight in self.fc1.unbind())
        self.fc2 = tuple(weight.detach().requires_grad_() for weight in self.fc2.unbind())
        self.params = list(self.fc1) + list(self.fc2)
        for obj in (self, self.a):
            for name, value in vars(obj).items():
                if isinstance(value, torch.Tensor) and name not in {"wk", "wv"}:
                    self.params.append(value.requires_grad_())

    def attention(self, x):
        a = self.a
        angles = a.angles_at(0, x.size(1))
        if a.mode == "mla":
            q = F.linear(norm(F.linear(x, a.q_down), a.q_gain), a.q_up)
            content, pos = q.unflatten(-1, (a.heads, 128)).split(64, dim=-1)
            q = torch.cat((content, rope(pos, angles)), dim=-1)
            k, v = a.expand(a.compress_mla(x, 0), 0)
        else:
            q = F.linear(x, a.q).unflatten(-1, (a.heads, 128))
            q = rope(norm(q, a.q_gain), angles)
            k, v = a.expand(x, 0)
        # Keep the attention backend fixed across modes for the CUDA comparison.
        backend = SDPBackend.FLASH_ATTENTION if x.is_cuda else SDPBackend.MATH
        with sdpa_kernel(backend):
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                is_causal=True, enable_gqa=a.groups != a.heads,
            )
        return F.linear(y.transpose(1, 2).flatten(2), a.out)

    def forward(self, x):
        self.splits = None
        g = self.gains
        state = norm(F.linear(x, self.down), g[4]) if self.lb else x
        attn_write = norm(self.attention(norm(state, g[0])), g[1])
        state = state + attn_write
        if not self.latent_write:
            del attn_write
        moe_write = norm(self.moe(norm(state, g[2])), g[3])
        if self.latent_write:
            return x + F.linear(F.linear(attn_write + moe_write, self.write_down), self.write_up)
        state = state + moe_write
        return x + F.linear(norm(state, g[5]), self.up) if self.lb else state

    def clear_grads(self, x):
        x.grad = None
        for param in self.params:
            param.grad = None


def measure(args, mode, width):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    model = TrainingBlock(mode, width, args.batch, args.length, "cuda", torch.bfloat16, args.seed)
    rng = torch.Generator(device="cuda").manual_seed(args.seed + 2)
    x = torch.randn(args.batch, args.length, 1024, device="cuda", dtype=torch.bfloat16, generator=rng)
    x.requires_grad_()
    dy = torch.randn(x.shape, device="cuda", dtype=x.dtype, generator=rng)

    for _ in range(args.warmup):
        model.forward(x).backward(dy)
        model.clear_grads(x)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = model.forward(x)
    torch.cuda.synchronize()
    forward_live = torch.cuda.memory_allocated()
    forward_peak = torch.cuda.max_memory_allocated()

    torch.cuda.reset_peak_memory_stats()
    y.backward(dy)
    torch.cuda.synchronize()
    backward_peak = torch.cuda.max_memory_allocated()
    backward_live = torch.cuda.memory_allocated()
    if x.grad is None or not (torch.isfinite(y).all() and torch.isfinite(x.grad).all()):
        raise RuntimeError(f"{mode}: non-finite output or missing/non-finite input gradient")

    return {
        "mode": mode, "batch": args.batch, "length": args.length, "shared_width": width,
        "seed": args.seed, "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
        "baseline_mib": (base - start) / MIB,
        "forward_live_extra_mib": (forward_live - base) / MIB,
        "forward_peak_extra_mib": (forward_peak - base) / MIB,
        "backward_peak_extra_mib": (backward_peak - base) / MIB,
        "forward_backward_peak_mib": (max(forward_peak, backward_peak) - start) / MIB,
        "after_backward_extra_mib": (backward_live - base) / MIB,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES[:3])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--shared-width", type=int, help="Override the shared expert width in all modes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch, args.length) < 1 or args.warmup < 0:
        parser.error("batch and length must be positive and warmup must be nonnegative")
    if args.shared_width is not None and args.shared_width < 1:
        parser.error("shared width must be positive")

    with args.out.open("w", newline="") as stream:
        writer = None
        for mode in args.modes:
            width_key = "gqa" if mode == "gqa-latent-write" else mode
            width = args.shared_width or WIDTHS["3b"][1][width_key]
            row = measure(args, mode, width)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(f"{mode:18} forward live extra {row['forward_live_extra_mib']:8.1f} MiB"
                  f" | forward/backward peak {row['forward_backward_peak_mib']:8.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
