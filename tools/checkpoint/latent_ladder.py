"""Multi-scale weight analysis and scoring of held-out write second moments."""
import argparse
import csv
from pathlib import Path

import torch

from latent_runs import LADDER, ROOT, checkpoints, runs
from latent_subspaces import analyze, basis, read_checkpoint, report


def random_control(blocks, attention, seed):
    # A scalar initialization std changes neither singular directions nor overlaps.
    rng = torch.Generator().manual_seed(seed)

    def draw(x):
        return torch.randn(x.shape, generator=rng).to(x.dtype)

    return ([(i, j, draw(d), draw(u)) for i, j, d, u in blocks],
            {i: (draw(q), draw(kv)) for i, (q, kv) in attention.items()})


def energy(blocks, moments, ranks):
    """Fraction of actual write energy in each subsequent read subspace."""
    if set(moments) != {j for _, j, _, _ in blocks}:
        raise ValueError("Unexpected write layers")
    for j, (start, end, down, _) in enumerate(blocks):
        q = basis(down.T)
        for i, (a, b, _, _) in enumerate(blocks[:j+1]):
            gram = moments[b].double()
            total = gram.trace()
            if not torch.isfinite(gram).all() or total <= 0:
                raise ValueError(f"Invalid write statistics at layer {b}")
            cumulative = ((gram @ q) * q).sum(0).cumsum(0) / total
            for k in [0, *ranks]:
                if k > q.size(1):
                    continue
                rank = k or q.size(1)
                value = cumulative[rank-1].item()
                ref = rank / q.size(0)
                yield dict(space=f"top{k}" if k else "full", comparison="write-energy",
                           start_a=a, end_a=b, start_b=start, end_b=end, block_distance=j-i,
                           rank_a=q.size(0), rank_b=rank, overlap=value, random_expected=ref,
                           excess=value-ref)


def append(path, rows, meta):
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*meta, *rows[0]])
        if new:
            writer.writeheader()
        writer.writerows({**meta, **r} for r in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "_research/results/ckpts/scaling-ladder-v3")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", nargs="+", choices=LADDER, default=list(LADDER))
    p.add_argument("--ranks", nargs="+", type=int, default=[16, 32, 64, 128, 256, 512])
    p.add_argument("--fractions", nargs="*", type=float, default=[.1, .25, .5, .75])
    p.add_argument("--seeds", nargs="*", type=int, default=[11, 22, 33])
    p.add_argument("--init-root", type=Path,
                   help="Optional real initialization DCP directories <root>/<size>-<model>/.metadata")
    p.add_argument("--activations", type=Path, help="Score Spellbook captures only")
    p.add_argument("--no-paired", action="store_true")
    args = p.parse_args()
    if args.init_root and args.activations:
        p.error("--init-root is for weights only")
    ranks = sorted(set(args.ranks))
    if min(ranks) <= 0:
        p.error("Ranks must be positive")
    torch.set_num_threads(8)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("*.csv")):
        p.error("Use a fresh output directory")
    for size in args.sizes:
        final, layers, width = LADDER[size]
        paths = runs(args.root, size, not args.no_paired)
        steps = checkpoints(paths.values(), final, args.fractions) if not args.activations else [final]
        if args.init_root:
            steps.insert(0, 0)
        print(size, "matched steps", steps, flush=True)
        fingerprint = None
        for step in steps:
            for model, path in paths.items():
                ckpt = path / f"iter_{step:07d}"
                if step == 0:
                    ckpt = args.init_root / f"{size}-{model}"
                print("Reading", ckpt, flush=True)
                name, blocks, attention = read_checkpoint(ckpt)
                stride = 2 if model == "double-lb" else 1
                expected = [(i, min(i+stride-1, layers)) for i in range(2, layers+1, stride)]
                if (name != model or [(i,j) for i,j,_,_ in blocks] != expected
                        or any(d.shape != (width//2, width) for _,_,d,_ in blocks)):
                    raise ValueError(f"Unexpected model geometry for {ckpt}")
                seeds = args.seeds if step == final and not args.activations else []
                for seed in [None, *seeds]:
                    meta = dict(size=size, model=model, step=step, progress=step/final,
                                source="trained" if step else "model-init", seed="",
                                checkpoint=str(ckpt), tokens="", digest="")
                    if args.activations:
                        data = torch.load(args.activations / f"{size}-{model}.pt",
                                          map_location="cpu", weights_only=True)
                        if data["checkpoint"] != str(ckpt):
                            raise ValueError("Capture checkpoint mismatch")
                        key = (data["tokens"], data["digest"])
                        if fingerprint is not None and key != fingerprint:
                            raise ValueError("Different evaluation inputs. Discard partial scores.")
                        fingerprint = key
                        meta.update(source="activation", tokens=key[0], digest=key[1])
                        rows = list(energy(blocks, data["moments"], ranks))
                    else:
                        b, att = blocks, attention
                        if seed is not None:
                            b, att = random_control(blocks, attention, seed)
                            meta.update(source="gaussian-init", seed=seed, step=0, progress=0)
                        rows = list(analyze(b, 0, att, sweep=ranks))
                    summary = report(rows, quiet=True)
                    append(args.out / "pairs.csv", rows, meta)
                    append(args.out / "summary.csv", summary, meta)
                    for r in summary:
                        if (r["comparison"] in ("write-read", "write-energy")
                                and r["space"] == "top64" and r["distance"] == "adjacent"):
                            print(size, model, meta["step"], meta["source"], seed,
                                  "adjacent top64", f"{r['overlap']:.3%}", flush=True)
    (args.out / "COMPLETE").touch()


if __name__ == "__main__":
    main()
