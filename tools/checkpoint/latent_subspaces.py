"""Compare latent block read and write spaces from trusted torch_dist checkpoints.

Run with plain Python, one process. Pass iteration directories or run roots
(latest tracked iteration). CSV layer numbers are one-based. Each row describes
one pair of subspaces of the wide residual stream, not measured activations.
"""
import argparse
import csv
import re
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

KEY = re.compile(r"(?:(?:model\d*|module)\.)*decoder\.layers\.(?:(\d+)\.)?block_linear_fc([12])\.weight")


def resolve(path):
    if not (path / ".metadata").is_file():
        tracker = path / "latest_checkpointed_iteration.txt"
        if not tracker.is_file():
            raise ValueError(f"Expected a torch_dist iteration or run directory: {path}")
        path = path / f"iter_{int(tracker.read_text().strip()):07d}"
    if not (path / ".metadata").is_file():
        raise ValueError(f"No .metadata in {path}")
    return path.resolve()


def read_blocks(path):
    reader = dcp.FileSystemReader(path)
    # MuonMD materializes effective weights in the model. Exclude optimizer copies.
    tensors = {
        k: torch.empty(tuple(m.size), dtype=m.properties.dtype)
        for k, m in reader.read_metadata().state_dict_metadata.items()
        if KEY.fullmatch(k) and isinstance(m, TensorStorageMetadata)
    }
    if not tensors:
        raise ValueError(f"No latent block projection weights in {path}")
    dcp.load(tensors, storage_reader=reader, planner=dcp.DefaultLoadPlanner(flatten_state_dict=False))
    return pair_weights(tensors)


def pair_weights(tensors):
    downs, ups = {}, {}
    for key, weight in tensors.items():
        index, kind = KEY.fullmatch(key).groups()
        target = downs if kind == "1" else ups
        if index is None and weight.ndim == 3:
            items = enumerate(weight, 1)
        elif index is not None and weight.ndim == 2:
            items = [(int(index) + 1, weight)]
        else:
            raise ValueError(f"Unexpected shape for {key}: {weight.shape}")
        for layer, matrix in items:
            if layer in target:
                raise ValueError(f"Duplicate projection at {key}")
            target[layer] = matrix
    if not downs or len(downs) != len(ups):
        raise ValueError("Incomplete set of down/up projections")
    blocks = []
    for start, end in zip(sorted(downs), sorted(ups)):
        down, up = downs[start], ups[end]
        if end - start not in (0, 1) or (blocks and start != blocks[-1][1] + 1):
            raise ValueError(f"Unexpected block boundaries {start}-{end}")
        if down.shape != up.T.shape or down.size(0) >= down.size(1):
            raise ValueError(f"Incompatible weights at {start}-{end}")
        blocks.append((start, end, down, up))
    return blocks


def basis(matrix):
    if not torch.isfinite(matrix).all():
        raise ValueError("Nonfinite projection")
    q, s, _ = torch.linalg.svd(matrix.double(), full_matrices=False)
    rank = int((s > s[0] * max(matrix.shape) * torch.finfo(s.dtype).eps).sum())
    if not rank:
        raise ValueError("Zero projection")
    return q[:, :rank]


def compare(q, r):
    # Squared cosines averaged over min(rank_i, rank_j) principal angles.
    cosines = torch.linalg.svdvals(q.T @ r).clamp(0, 1)
    overlap = cosines.square().mean().item()
    expected = max(q.size(1), r.size(1)) / q.size(0)
    angles = torch.rad2deg(cosines.acos())
    return dict(rank_a=q.size(1), rank_b=r.size(1), overlap=overlap,
                random_expected=expected, excess=overlap - expected,
                median_angle_deg=angles.quantile(0.5).item())


def analyze(blocks, top):
    spaces = [(basis(down.T), basis(up)) for _, _, down, up in blocks]
    if top and min(q.size(1) for pair in spaces for q in pair) < top:
        raise ValueError("Requested top-k exceeds numerical rank. Lower --top or use 0.")
    for k in [0] + ([top] if top else []):
        for i, (read, write) in enumerate(spaces):
            for j in range(i, len(spaces)):
                next_read, next_write = spaces[j]
                pairs = [("write-read", write, next_read)]
                if i != j:
                    pairs.extend([("read-read", read, next_read),
                                  ("write-write", write, next_write)])
                for name, a, b in pairs:
                    yield dict(space=f"top{k}" if k else "full", comparison=name,
                               start_a=blocks[i][0], end_a=blocks[i][1],
                               start_b=blocks[j][0], end_b=blocks[j][1],
                               block_distance=j-i, **compare(a[:, :k or None], b[:, :k or None]))


def report(rows):
    print("space   comparison   distance    n    overlap   random   excess (pp)")
    for space, name in sorted({(r["space"], r["comparison"]) for r in rows}):
        for group in ("same", "next", "farther"):
            subset = [r for r in rows if r["space"] == space and r["comparison"] == name
                      and ("same", "next", "farther")[min(2, r["block_distance"])] == group]
            if subset:
                obs, ref = [sum(r[key] for r in subset)/len(subset)
                            for key in ("overlap", "random_expected")]
                print(f"{space:7} {name:12} {group:9} {len(subset):3}   "
                      f"{obs:8.3%} {ref:8.3%} {100*(obs-ref):+9.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True, help="New CSV file")
    parser.add_argument("--top", type=int, default=64, help="Leading directions, 0 for full only")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.top < 0 or args.threads < 1:
        parser.error("Invalid top or threads")
    torch.set_num_threads(args.threads)
    paths = list(dict.fromkeys(resolve(p) for p in args.checkpoints))
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    results = []
    for path in paths:
        print(f"Reading {path}", flush=True)
        blocks = read_blocks(path)
        print("Layer ranges:", [(i, j) for i, j, _, _ in blocks], flush=True)
        rows = list(analyze(blocks, args.top))
        report(rows)
        results.extend(dict(checkpoint=str(path), **r) for r in rows)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
