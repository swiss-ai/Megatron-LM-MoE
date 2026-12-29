"""Host-side paired window report. No Megatron or GPU dependencies."""
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def interval(values):
    rng = random.Random(42)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(5000))
    return "{:+.6f} [{:+.6f}, {:+.6f}]".format(mean(values), samples[125], samples[4874])


def main(root):
    groups = defaultdict(lambda: defaultdict(list))
    digests = {}
    for file in sorted(root.glob("*.csv")):
        with file.open() as f:
            for row in csv.DictReader(f):
                i = int(row["window"])
                if digests.setdefault(i, row["digest"]) != row["digest"]:
                    raise ValueError("Input mismatch at window {}".format(i))
                key = (row["step"], row["model"], float(row["fraction"]), int(row["layer"]) == 0)
                groups[key][i].append(row)
    if not groups:
        raise SystemExit("No complete checkpoint CSVs")
    paths = {}
    print("All NLL effects are edited minus clean. Intervals resample windows, not training runs.")
    for (step, mode, fraction, skip), windows in sorted(groups.items()):
        if set(windows) != set(digests):
            raise ValueError("Mismatched windows")
        for rows in windows.values():
            if sorted(int(r["layer"]) for r in rows) != ([0] if skip else list(range(2, 8))):
                raise ValueError("Missing or duplicate layers")
        print("{} {} fraction={} windows={}".format(step, mode, fraction, len(windows)))
        fields = ("clean drop_skip write_only" if skip else
                  "clean attention moe both interaction path overlap js_nats write_cos write_ratio read_change")
        for field in fields.split():
            values = [mean(float(r[field]) for r in windows[i]) for i in sorted(windows)]
            if field == "path":
                paths[step, mode, fraction] = values
            print("  {:14s} {}".format(field, interval(values) if field in
                  ("path", "interaction", "drop_skip", "write_only") else "{:.6f}".format(mean(values))))
    for (step, mode, fraction), values in sorted(paths.items()):
        for ref in {"lb": ["mla", "gqa"], "lb-gqa": ["gqa"]}.get(mode, ["gated"]):
            key = (step, ref, fraction)
            if key in paths and mode not in ("gated", "gqa", "mla"):
                diffs = [a - b for a, b in zip(values, paths[key])]
                print("{} path penalty {} minus {} fraction={} {}".format(
                    step, mode, ref, fraction, interval(diffs)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
