"""Report full UE BPB and adjacent write/read alignment for 3B controls."""
import argparse
from pathlib import Path

import torch

from latent_ladder import energy
from latent_runs import LADDER
from latent_subspaces import analyze, read_checkpoint, report, write_csv
from report_latent_intervention import score


def fold_gains(blocks, data):
    """Fold channel gains into projections, excluding token-dependent RMS scalars."""
    result = []
    for i, j, d, u in blocks:
        entry = data["gains"][i, "in"]
        exit_gain = data["gains"][j, "out"]
        if data["position"] == "latent":
            d, u = entry[:, None] * d, u * exit_gain
        else:
            d, u = d * entry, exit_gain[:, None] * u
        result.append((i, j, d, u))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--group", choices=["experts", "norms", "both"], default="both")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lb-gqa", choices=["matched", "824", "all"])
    p.add_argument("--sizes", nargs="+", choices=LADDER, default=list(LADDER))
    p.add_argument("--captures-only", action="store_true",
                   help="Read clean moments from a limited sweep without reporting full UE BPB")
    args = p.parse_args()
    torch.set_num_threads(8)
    names = []
    if args.group != "norms":
        names += ["lb-576", "double-lb"]
    if args.group != "experts":
        names += ["lb", "lb-outer"]
    summary, pairs = [], []
    fingerprint = None
    ranks = [16, 32, 64, 128, 256, 512]
    plan = [("3b", name) for name in names]
    if args.lb_gqa:
        plan = ([("3b", "lb-gqa-824")] if args.lb_gqa == "824"
                else [(size, "lb-gqa") for size in args.sizes])
        if args.lb_gqa == "all" and "3b" in args.sizes:
            plan.append(("3b", "lb-gqa-824"))
    for size, name in plan:
        step, depth, width = LADDER[size]
        label = f"{size}-{name}"
        bpb = ""
        if not args.captures_only:
            bpb = score(args.root / "eval" / label / f"step_{step}/full")
        print(label, "capture only" if bpb == "" else f"BPB {bpb:.7f}", flush=True)
        data = torch.load(args.root / (label + ".pt"), weights_only=True, map_location="cpu")
        key = data["tokens"], data["digest"]
        if fingerprint is not None and key != fingerprint:
            raise ValueError("Different input sequences across captures")
        fingerprint = key
        path = Path(data["checkpoint"])
        if args.lb_gqa:
            from submit_latent_capture import gqa_path
            expected = gqa_path(path.parent.parent, size, name)[name]
            if path.parent != expected:
                raise ValueError(f"Wrong checkpoint for {label}: {path}")
        kind, blocks, _ = read_checkpoint(path)
        outer = name == "lb-outer"
        stride = 2 if name == "double-lb" else 1
        if (path.name != f"iter_{step:07d}" or any(d.shape != (width//2, width) for _, _, d, _ in blocks) or kind != ("double-lb" if stride == 2 else "lb")
                or data["position"] != ("sandwich" if outer else "latent")
                or [(i,j) for i,j,_,_ in blocks] != [(i,min(i+stride-1,depth)) for i in range(2,depth+1,stride)]):
            raise ValueError(f"Unexpected checkpoint or boundary layout for {label}")
        for mode in ("raw", "gain-adjusted"):
            mats = blocks if mode == "raw" else fold_gains(blocks, data)
            moments = data["post"] if outer and mode != "raw" else data["moments"]
            rows = list(analyze(mats, 0, sweep=ranks)) + list(energy(mats, moments, ranks))
            meta = dict(model=label, bpb=bpb, mode=mode, tokens=key[0], digest=key[1], checkpoint=str(path))
            pairs.extend({**meta, **r} for r in rows)
            for r in report(rows, quiet=True):
                summary.append({**meta, **r})
                if (r["comparison"] in ("write-read", "write-energy")
                        and r["space"] in ("top64", "full") and r["distance"] == "adjacent"):
                    print(mode, r["space"], r["comparison"], f"{r['overlap']:.3%}")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "pairs.csv", pairs)
    write_csv(args.out / "summary.csv", summary)
    if args.lb_gqa:
        from plot_lb_gqa_writes import plot
        plot(summary, args.out / "alignment.svg")


if __name__ == "__main__":
    main()
