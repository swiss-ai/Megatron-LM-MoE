"""Summarize decode_hardware results with the standard library on a login node."""
import argparse
import csv
from pathlib import Path


def read(path, kind):
    if not path:
        return {}
    if path.is_dir():
        path = path / (kind + ".csv")
    out = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (row["size"], row["scope"], int(row["batch"]), int(row["length"]), row["mode"])
            if key in out:
                raise ValueError("Duplicate case: %s" % (key,))
            out[key] = row
    if not out:
        raise ValueError("Empty input: %s" % path)
    return out


def report(sweep, profile):
    print("size scope batch context mode mean_us tokens/s vs_GQA cache_MiB "
          "read_MiB write_MiB GB/s L2_hit% SM% tensor% modeled_FLOP/B")
    for key in sorted(sweep.keys() | profile.keys()):
        s, p = sweep.get(key, {}), profile.get(key, {})
        if s and p:
            for name in ("seed", "gpu", "torch_version", "cache_bytes", "modeled_matmul_flops"):
                if s[name] != p[name]:
                    raise ValueError("Mismatched %s for %s" % (name, key))
        base = sweep.get(key[:-1] + ("gqa",))
        change = "-"
        if s and base:
            change = "{:+.2%}".format(float(s["tokens_per_s"]) / float(base["tokens_per_s"]) - 1)
        stats = [float((s or p)["cache_bytes"]) / 2**20]
        for col in ("read_bytes", "write_bytes", "profiled_GB_s", "l2_hit_pct",
                    "sm_throughput_pct", "tensor_active_pct", "modeled_flops_per_dram_byte"):
            stats.append(float(p[col]) / (2**20 if col.endswith("_bytes") else 1) if p.get(col) else None)
        print(*key, s.get("mean_us", "-"), s.get("tokens_per_s", "-"), change,
              *["-" if v is None else "%.2f" % v for v in stats])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if not args.sweep and not args.profile:
        parser.error("pass --sweep and/or --profile with a results directory or CSV")
    report(read(args.sweep, "sweep"), read(args.profile, "profile"))
