"""Compare latent block and LatentMoE weight spaces in trusted torch_dist checkpoints.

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

PREFIX = r"(?:(?:model\d*|module)\.)*decoder\.layers\.(?:(\d+)\.)?"
LB = re.compile(PREFIX + r"block_linear_fc([12])\.weight")
MOE = re.compile(PREFIX + r"mlp\.fc([12])_latent_proj\.weight")
MLA = re.compile(PREFIX + r"self_attention\.linear_(q|kv)_down_proj\.weight")


def resolve(path):
    if not (path / ".metadata").is_file():
        tracker = path / "latest_checkpointed_iteration.txt"
        if not tracker.is_file():
            raise ValueError(f"Expected a torch_dist iteration or run directory: {path}")
        path = path / f"iter_{int(tracker.read_text().strip()):07d}"
    if not (path / ".metadata").is_file():
        raise ValueError(f"No .metadata in {path}")
    return path.resolve()


def read_checkpoint(path):
    reader = dcp.FileSystemReader(path)
    metadata = reader.read_metadata().state_dict_metadata
    patterns = [p for p in (LB, MOE) if any(p.fullmatch(k) for k in metadata)]
    if len(patterns) != 1:
        raise ValueError(f"Expected one of latent block or LatentMoE projections in {path}")
    pattern = patterns[0]
    # Latent Blocks also have MLA in the dense first layer. Ignore it.
    has_mla = pattern is MOE and any(MLA.fullmatch(k) for k in metadata)
    # MuonMD materializes effective weights in the model. Exclude optimizer copies.
    tensors = {
        k: torch.empty(tuple(m.size), dtype=m.properties.dtype)
        for k, m in metadata.items()
        if isinstance(m, TensorStorageMetadata)
        and (pattern.fullmatch(k) or (has_mla and MLA.fullmatch(k)))
    }
    if not tensors:
        raise ValueError(f"No latent block projection weights in {path}")
    dcp.load(tensors, storage_reader=reader, planner=dcp.DefaultLoadPlanner(flatten_state_dict=False))
    blocks = pair_weights(tensors, pattern)
    if pattern is LB:
        name = "double-lb" if any(i != j for i, j, _, _ in blocks) else "lb"
        return name, blocks, {}
    if not has_mla:
        # The non-MLA baseline on this ladder uses GQA.
        return "gqa-lmoe", blocks, {}
    queries, keys = split_weights(tensors, MLA, "q")
    attention = {}
    for i, _, down, _ in blocks:
        if i not in queries or i not in keys:
            raise ValueError(f"Missing MLA Q or KV projection in layer {i}")
        if queries[i].size(1) != down.size(1) or keys[i].size(1) != down.size(1):
            raise ValueError(f"Wrong model width for MLA in layer {i}")
        attention[i] = queries[i], keys[i]
    return "mla-lmoe", blocks, attention


def read_blocks(path):
    return read_checkpoint(path)[1]


def split_weights(tensors, pattern, first):
    downs, ups = {}, {}
    for key, weight in tensors.items():
        match = pattern.fullmatch(key)
        if not match:
            continue
        index, kind = match.groups()
        target = downs if kind == first else ups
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
    return downs, ups


def pair_weights(tensors, pattern=LB):
    downs, ups = split_weights(tensors, pattern, "1")
    if not downs or len(downs) != len(ups):
        raise ValueError("Incomplete set of down/up projections")
    blocks = []
    for start, end in zip(sorted(downs), sorted(ups)):
        down, up = downs[start], ups[end]
        if pattern is MOE and start != end:
            raise ValueError(f"Mismatched LatentMoE layers {start}-{end}")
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


def analyze(blocks, top, attention=None, rope_dim=64, *, sweep=None):
    spaces = [(basis(down.T), basis(up)) for _, _, down, up in blocks]
    # Megatron concatenates [compressed KV, positional key] along output rows.
    # Report both the complete projection and just its content rows.
    mla_spaces = []
    if attention:
        for i, (start, _, _, _) in enumerate(blocks):
            query, kv = attention[start]
            if not 0 < rope_dim < kv.size(0):
                raise ValueError(f"Invalid positional key width {rope_dim} for {kv.shape}")
            mla_spaces.append((basis(query.T), basis(kv.T), basis(kv[:-rope_dim].T), spaces[i][0]))
    if top and min(q.size(1) for pair in spaces + mla_spaces for q in pair) < top:
        raise ValueError("Requested top-k exceeds numerical rank. Lower --top or use 0.")
    def measure(a, b, k):
        if sweep is None:
            return compare(a[:, :k or None], b[:, :k or None])
        a, b = a[:, :k or None], b[:, :k or None]
        ra, rb = a.size(1), b.size(1)
        overlap = (a.T @ b).square().sum().item() / min(ra, rb)
        expected = max(ra, rb) / a.size(0)
        return dict(rank_a=ra, rank_b=rb, overlap=overlap,
                    random_expected=expected, excess=overlap-expected)

    for k in [0] + (list(sweep) if sweep is not None else ([top] if top else [])):
        for i, (read, write) in enumerate(spaces):
            for j in range(i, len(spaces)):
                next_read, next_write = spaces[j]
                pairs = [("write-read", write, next_read)]
                if i != j:
                    pairs.extend([("read-read", read, next_read),
                                  ("write-write", write, next_write)])
                for name, a, b in pairs:
                    if k > min(a.size(1), b.size(1)):
                        continue
                    yield dict(space=f"top{k}" if k else "full", comparison=name,
                               start_a=blocks[i][0], end_a=blocks[i][1],
                               start_b=blocks[j][0], end_b=blocks[j][1],
                               block_distance=j-i, **measure(a, b, k))
        for i, (q, kv, content, moe) in enumerate(mla_spaces):
            # Top-k cross-layer pairs control for alignment common to the whole model.
            for j in (range(len(blocks)) if k else [i]):
                _, other_kv, other_content, other_moe = mla_spaces[j]
                for name, a, b in (("q-kv", q, other_kv), ("q-content", q, other_content),
                                   ("q-moe", q, other_moe), ("kv-moe", kv, other_moe),
                                   ("content-moe", content, other_moe)):
                    if k > min(a.size(1), b.size(1)):
                        continue
                    yield dict(space=f"top{k}" if k else "full", comparison=name,
                               start_a=blocks[i][0], end_a=blocks[i][1],
                               start_b=blocks[j][0], end_b=blocks[j][1],
                               block_distance=abs(j-i), **measure(a, b, k))


def report(rows, quiet=False):
    summary = []
    if not quiet:
        print("space   comparison   distance    n    overlap   random   excess (pp)")
    for space, name in sorted({(r["space"], r["comparison"]) for r in rows}):
        for group in ("same", "adjacent", "farther"):
            subset = [r for r in rows if r["space"] == space and r["comparison"] == name
                      and ("same", "adjacent", "farther")[min(2, r["block_distance"])] == group]
            if subset:
                obs, ref = [sum(r[key] for r in subset)/len(subset)
                            for key in ("overlap", "random_expected")]
                if not quiet:
                    print(f"{space:7} {name:12} {group:9} {len(subset):3}   "
                          f"{obs:8.3%} {ref:8.3%} {100*(obs-ref):+9.3f}")
                summary.append(dict(space=space, comparison=name, distance=group, n=len(subset),
                                    overlap=obs, random_expected=ref, excess_pp=100*(obs-ref)))
    return summary


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True, help="New CSV file")
    parser.add_argument("--top", type=int, default=64, help="Leading directions, 0 for full only")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rope-dim", type=int, default=64, help="MLA positional key rows")
    parser.add_argument("--summary", type=Path, help="Optional CSV of mean overlaps")
    parser.add_argument("--compare-3b", action="store_true",
                        help="Validate the final 3B ladder checkpoints in launcher order")
    args = parser.parse_args()
    if args.top < 0 or args.threads < 1:
        parser.error("Invalid top or threads")
    torch.set_num_threads(args.threads)
    paths = list(dict.fromkeys(resolve(p) for p in args.checkpoints))
    if args.out.exists() or (args.summary and (args.summary.exists() or args.summary == args.out)):
        parser.error("Use distinct new output files")
    expected = ["gqa-lmoe", "mla-lmoe", "lb", "double-lb"]
    if args.compare_3b and (len(paths) != 4 or any(p.name != "iter_0017345" for p in paths)):
        parser.error("Expected four distinct final 3B checkpoints at step 17345")
    results, summaries = [], []
    for index, path in enumerate(paths):
        print(f"Reading {path}", flush=True)
        name, blocks, attention = read_checkpoint(path)
        ranges = [(i, j) for i, j, _, _ in blocks]
        print(name, "layer ranges:", ranges, flush=True)
        if args.compare_3b:
            stride = 2 if name == "double-lb" else 1
            wanted = [(i, min(i+stride-1, 12)) for i in range(2, 13, stride)]
            if name != expected[index] or ranges != wanted:
                raise ValueError(f"Expected {expected[index]} and layer ranges {wanted}")
            matrices = [d for _, _, d, _ in blocks] + [w for pair in attention.values() for w in pair]
            if any(tuple(w.shape) != (512, 1024) for w in matrices) or args.rope_dim != 64:
                raise ValueError("Unexpected 3B projection geometry")
        rows = list(analyze(blocks, args.top, attention, args.rope_dim))
        summaries.extend(dict(model=name, checkpoint=str(path), **r) for r in report(rows))
        results.extend(dict(model=name, checkpoint=str(path), **r) for r in rows)
    write_csv(args.out, results)
    if args.summary:
        write_csv(args.summary, summaries)


if __name__ == "__main__":
    main()
