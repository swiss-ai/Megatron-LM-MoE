"""Batch/context sweep and optional Nsight Compute profiling for one decoded token."""
import argparse
import csv
import itertools
import math
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from block_memory import WIDTHS, SIZES, check, measure

METRICS = {
    "read_bytes": "dram__bytes_read.sum",
    "write_bytes": "dram__bytes_write.sum",
    "duration_ns": "gpu__time_duration.sum",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "tensor_active_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
}


def estimate(size, mode, scope, batch, length):
    """Dense MACs count twice. Exclude normalization, RoPE, softmax and routing selection."""
    d = SIZES[size][0]
    h, latent = d // 128, d // 2
    rank = latent - 64
    inner = latent if mode.startswith("lb") else d
    absorbed = mode in ("mla", "lb-decoupled")
    cache_bytes = 2 * batch * length * (latent + (h if mode == "lb-decoupled" else 0))
    core = 2 * batch * length * h * (latent + rank if absorbed else 256)
    # Per-sequence query, output, key and value projections, including absorption.
    if mode == "mla":
        macs = 3 * d * latent + d * d + h * rank * 192
    elif mode == "lb-decoupled":
        macs = 2 * inner * d + h * rank * (64 + 64 + 128)
    elif mode == "lb":
        macs = 2 * inner * d + length * inner * 2 * d
    else:
        macs = 2 * inner * d + inner * (h // 4) * 256
    if scope == "block":
        routed, widths = WIDTHS[size]
        macs += 2 * d * latent + inner * 256 + 3 * inner * widths[mode] + 8 * 3 * latent * routed
    return dict(cache_bytes=cache_bytes, score_value_flops=core,
                ideal_core_flops_per_cache_byte=core / cache_bytes,
                modeled_matmul_flops=core + 2 * batch * macs)


def parse_profile(path):
    # Raw NCU CSV has a units line between the header and data. Accept a single graph.
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        rows = list(csv.reader(stream))
    headers = [i for i, row in enumerate(rows) if METRICS["read_bytes"] in row]
    if len(headers) != 1:
        raise ValueError("Missing or repeated NCU metric header")
    i = headers[0]
    header = rows[i]
    data = [dict(zip(header, r)) for r in rows[i+1:] if len(r) == len(header)
            and r[header.index("ID")].strip().isdigit()]
    if len(data) != 1:
        raise ValueError(f"Expected one profiled CUDA graph, got {len(data)}")
    units = dict(zip(header, rows[i+1]))
    result = {}
    for key, metric in METRICS.items():
        raw = data[0].get(metric, "").replace(",", "").strip()
        if raw.lower() in ("", "n/a", "nan"):
            if key in ("read_bytes", "write_bytes", "duration_ns"):
                raise ValueError(f"Missing required metric {metric}")
            result[key] = ""
            continue
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {metric}: {raw}")
        unit = units.get(metric, "").strip().lower()
        if key == "duration_ns":
            value *= {"nsecond": 1, "ns": 1, "usecond": 1000, "us": 1000,
                      "msecond": 1e6, "ms": 1e6, "second": 1e9, "s": 1e9}[unit]
        elif key.endswith("_bytes") and unit not in ("byte", "bytes", "b"):
            raise ValueError(f"Unexpected DRAM unit: {unit}")
        result[key] = value
    total = result["read_bytes"] + result["write_bytes"]
    if total <= 0 or result["duration_ns"] <= 0:
        raise ValueError("Empty traffic or duration")
    result.update(dram_bytes=total, profiled_GB_s=total / result["duration_ns"])
    return result


def profile_one(args, size, mode, scope, b, n):
    name = f"{size}-{mode}-{scope}-b{b}-n{n}"
    for count in (len(METRICS), 3):
        raw = args.out / f"{name}-{count}.csv"
        cmd = [args.ncu, "--profile-from-start", "off", "--graph-profiling", "graph",
               "--replay-mode", "kernel", "--cache-control", "none",
               "--clock-control", "none", "--csv", "--page", "raw", "--print-units", "base",
               "--metrics", ",".join(list(METRICS.values())[:count]), "--log-file", str(raw),
               sys.executable, str(Path(__file__).resolve()), "capture", "--sizes", size,
               "--modes", mode, "--scopes", scope, "--batches", str(b), "--lengths", str(n),
               "--seed", str(args.seed), "--warmup", str(args.warmup)]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        raw.with_suffix(".log").write_text(result.stdout, encoding="utf-8")
        log = result.stdout + (raw.read_text(errors="replace") if raw.exists() else "")
        if "ERR_NVGPUCTRPERM" in log:
            raise PermissionError("GPU counter access denied (ERR_NVGPUCTRPERM). Timing needs no counters.")
        try:
            if result.returncode:
                raise ValueError(f"ncu returned {result.returncode}")
            return parse_profile(raw)
        except (OSError, ValueError, KeyError) as exc:
            if count == 3:
                raise RuntimeError(f"{exc}. Inspect {raw} and {raw.with_suffix('.log')}\n{log[-600:]}") from exc
            print(f"{exc}. Retrying with DRAM and duration only.", flush=True)


def cases(args):
    for size, scope, b, n, mode in itertools.product(
            args.sizes, args.scopes, args.batches, args.lengths, args.modes):
        yield size, mode, scope, b, n


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if args.action == "plan":
        print("Cases:", math.prod(map(len, (args.sizes, args.scopes, args.batches,
                                            args.lengths, args.modes))))
        for case in cases(args):
            print(*case, estimate(*case))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Run on a CUDA node")
    if args.action == "capture":
        case, = cases(args)
        size, mode, scope, args.batch, args.length = case
        measure(args, size, mode, "decode", scope, WIDTHS[size][1][mode] if scope == "block" else 0,
                profile=True)
        return
    if args.action == "profile":
        if not shutil.which(args.ncu):
            raise RuntimeError("ncu unavailable in container. Set NCU to its executable path.")
        subprocess.run([args.ncu, "--version"], check=True)
    else:
        check("cuda", torch.bfloat16)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (args.action + ".csv")
    print("Results:", path, flush=True)
    with path.open("x", newline="") as f:
        writer = None
        for case in cases(args):
            size, mode, scope, args.batch, args.length = case
            row = estimate(*case)
            if args.action == "profile":
                row.update(size=size, mode=mode, scope=scope, batch=args.batch, length=args.length,
                           gpu=torch.cuda.get_device_name(), seed=args.seed, torch_version=torch.__version__)
                row.update(profile_one(args, *case))
                row.update(modeled_flops_per_dram_byte=row["modeled_matmul_flops"] / row["dram_bytes"],
                           dram_to_cache_ratio=row["dram_bytes"] / row["cache_bytes"])
                print(*case, "read/write MiB", round(row["read_bytes"]/2**20, 2),
                      round(row["write_bytes"]/2**20, 2), "GB/s", round(row["profiled_GB_s"], 1),
                      flush=True)
            else:
                width = WIDTHS[size][1][mode] if scope == "block" else 0
                row.update(measure(args, size, mode, "decode", scope, width))
                assert row["cache_bytes"] == row["cache_mib"] * 2**20
                print(*case, row["mean_us"], "us", row["tokens_per_s"], "tokens/s", flush=True)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "sweep", "profile", "capture"])
    p.add_argument("--out", type=Path)
    p.add_argument("--sizes", nargs="+", choices=SIZES, default=["8.7b"])
    p.add_argument("--modes", nargs="+", choices=WIDTHS["3b"][1], default=list(WIDTHS["3b"][1]))
    p.add_argument("--scopes", nargs="+", choices=["attention", "block"], default=["attention", "block"])
    p.add_argument("--batches", type=int, nargs="+")
    p.add_argument("--lengths", type=int, nargs="+")
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ncu", default="ncu")
    p.set_defaults(eager_only=False)
    args = p.parse_args()
    args.batches = args.batches or ([8] if args.action == "profile" else [1, 4, 8, 16, 32, 64])
    args.lengths = args.lengths or ([8192] if args.action == "profile" else [512, 2048, 8192, 32768])
    if min(args.lengths) < 2 or min(args.batches + [args.reps, args.warmup]) < 1:
        p.error("lengths must be >=2, counts positive")
    if args.action in ("profile", "sweep") and not args.out:
        p.error("--out is required")
    run(args)
