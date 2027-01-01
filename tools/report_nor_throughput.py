"""Summarize one matched run from rank-zero Slurm logs."""

import argparse
import json
from pathlib import Path

MODES = ("plain", "gated", "gatedfast", "noentrynoscale", "norfast")


def summarize(rows):
    settings = None
    rates = {}
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        if sorted(r["step"] for r in group) != [45, 70, 95, 120]:
            raise ValueError(f"{mode}: missing or duplicate measurement windows")
        if len({r["job"] for r in group}) != 1:
            raise ValueError(f"{mode}: mixed jobs")
        for row in group:
            meta = {k: v for k, v in row.items() if k not in (
                "mode", "job", "step", "seconds", "allocated", "reserved"
            )}
            if settings is not None and meta != settings:
                raise ValueError(f"{mode}: unmatched settings {meta} vs {settings}")
            settings = meta
        tokens = settings["batch"] * settings["seq"] * 25 / settings["world"]
        times = [r["seconds"] for r in group]
        rates[mode] = (
            4 * tokens / sum(times), tokens / max(times), tokens / min(times),
            max(r["allocated"] for r in group) / 2**30,
            max(r["reserved"] for r in group) / 2**30,
        )
    print(json.dumps(settings, sort_keys=True))
    print("Method             tok/s/GPU    vs gatedfast     window range    alloc GiB  reserved GiB")
    for mode, (rate, low, high, alloc, reserved) in rates.items():
        diff = rate / rates["gatedfast"][0] - 1
        print(f"{mode:16} {rate:11,.1f} {diff:+13.2%}   {low:7,.0f}–{high:7,.0f}"
              f" {alloc:11.2f} {reserved:13.2f}")
    print(f"NOR speed change {rates['norfast'][0] / rates['noentrynoscale'][0] - 1:+.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Benchmark ID printed by run_v4_gated.sh")
    parser.add_argument("--logs", type=Path, default=Path("_research/logs"))
    parser.add_argument("--size", choices=["all", "0.6b", "3b", "8.7b"], default="all")
    args = parser.parse_args()
    rows = []
    for path in args.logs.rglob(f"*{args.run}*"):
        if not path.is_file():
            continue
        with path.open(errors="replace") as source:
            for line in source:
                _, marker, payload = line.partition("NOR_BENCH {")
                if marker:
                    row, _ = json.JSONDecoder().raw_decode("{" + payload)
                    if row["run"] == args.run:
                        rows.append(row)
    for size in (["0.6b", "3b", "8.7b"] if args.size == "all" else [args.size]):
        summarize([r for r in rows if r["size"] == size])


if __name__ == "__main__":
    main()
