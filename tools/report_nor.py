"""Report paired, equal-length NOR windows. No dependencies outside Python."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def report(root):
    summary = []
    paired = {}
    reference = None
    for mode in ("gated", "nested"):
        meta = json.loads((root / f"{mode}.json").read_text())
        if meta.pop("mode") != mode:
            raise ValueError("Model names are swapped")
        print(mode, meta.pop("checkpoint"))
        if reference is not None and reference != meta:
            raise ValueError("Step, input windows or intervention settings differ")
        reference = meta
        grouped = defaultdict(list)
        with (root / f"{mode}.csv").open() as f:
            for row in csv.DictReader(f):
                grouped[int(row["layer"]), row["site"]].append(row)
        paired[mode] = {}
        for (i, site), rows in grouped.items():
            if [int(r["window"]) for r in rows] != list(range(meta["windows"])):
                raise ValueError(f"Missing or repeated windows at {i} {site}")
            values = dict(model=mode, layer=i, site=site)
            for k in rows[0]:
                if k not in ("layer", "site", "window") and rows[0][k]:
                    values[k] = fmean(float(r[k]) for r in rows if r[k])
            summary.append(values)
            paired[mode][i, site] = values
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in summary for k in r)))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Step {meta['step']} | {meta['windows']} x {meta['length']} predicted tokens")
    a, b = [p[1, "block"]["nll"] for p in paired.values()]
    print(f"Probe NLL gated={a:.6f} NOR={b:.6f} NOR minus gated={b-a:+.6f}")
    print("Layer  Model    Block RMS in->out   cos(x,y)   grad RMS in->out     beta A/F/outer")
    for i in sorted({i for i, _ in paired["gated"]}):
        for mode, groups in paired.items():
            r = groups[i, "block"]
            betas = "/".join(f"{groups[i,s]['beta_mean']:.3f}"
                             for s in ("attention", "dense", "moe", "outer") if (i,s) in groups)
            print(f"{i:5}  {mode:7}  {r['input_rms']:6.3f}->{r['output_rms']:6.3f}    "
                  f"{r['input_output_cos']:7.3f}   {r['grad_input_rms']:.2e}->{r['grad_output_rms']:.2e}   {betas}")
    if meta["bypass"]:
        print(f"Mean bypass delta NLL across {meta['bypass']} windows, averaged over layers")
        for mode, groups in paired.items():
            for site in ("attention", "dense", "moe", "outer"):
                vals = [v["bypass_delta_nll"] for (_, s), v in groups.items() if s == site]
                if vals:
                    print(f"{mode:7} {site:10} {fmean(vals):+.6f}")
        inner = [v["inner_only_delta_nll"] for (_, s), v in paired["nested"].items() if s == "outer"]
        print(f"NOR with outer skip removed (beta=1) {fmean(inner):+.6f}")
    print(root / "summary.csv")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
