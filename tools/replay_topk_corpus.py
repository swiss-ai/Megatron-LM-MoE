#!/usr/bin/env python3
"""Build a replay manifest from Megachonk logs and verify it in Slurm shards."""

import argparse
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from zipfile import BadZipFile


ITERATION = re.compile(r"iteration\s+(\d+)\s*/[^|]*\|\s*consumed samples:\s*(\d+)")
TRANCHE = re.compile(
    r"\[TRANCHE\] samples=(\d+), consumed_in_tranche=\d+, "
    r"stop_consumed_samples=(\d+), unused_tail_samples=(\d+)"
)
DATASET = re.compile(r"Load the dataset index from\s+(\S+-BlendedDataset-train-dataset_index\.npy)")
CONFIG = re.compile(r"^\s*\d+:\s+([a-z_]+)\s+\.+\s+(\S+)")
REQUIRED = {
    "context_parallel_size": "1",
    "dataloader_type": "single",
    "dataloader_inter_document_masking": "True",
    "pretraining_packing_strategy": "greedy",
}


def collect_candidates(logs, steps):
    candidates = defaultdict(set)
    for path in logs:
        config = {}
        blend = None
        tranche_start = None
        with path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                cfg = CONFIG.match(line)
                if cfg:
                    config[cfg[1]] = cfg[2]
                dataset = DATASET.search(line)
                if dataset:
                    blend = dataset[1]
                tranche = TRANCHE.search(line)
                if tranche:
                    samples, stop, tail = map(int, tranche.groups())
                    tranche_start = stop - (samples - tail)
                iteration = ITERATION.search(line)
                if not iteration:
                    continue
                step, consumed = map(int, iteration.groups())
                if step not in steps:
                    continue
                batch = re.search(r"global batch size:\s*(\d+)", line)
                if not (
                    blend and tranche_start is not None and batch
                    and all(config.get(key) == value for key, value in REQUIRED.items())
                    and {"data_parallel_size", "seq_length"} <= config.keys()
                    and config.get("add_extra_token_to_sequence", "True") == "True"
                ):
                    candidates[step].add(None)
                    continue
                gbs = int(batch[1])
                candidates[step].add((
                    blend, consumed - gbs - tranche_start,
                    int(config["data_parallel_size"]), gbs, int(config["seq_length"]),
                ))
    return candidates


def manifest(args):
    steps = {
        int(directory.name[5:])
        for directory in args.dumps.glob("iter_*")
        if directory.name[5:].isdigit() and next(directory.glob("rank_*.npz"), None)
    }
    if not steps:
        raise SystemExit(f"No rank dumps found in {args.dumps}")
    candidates = collect_candidates(args.logs, steps)
    resolved = 0
    with args.manifest.open("x", encoding="utf-8") as output, args.unresolved.open(
        "x", encoding="utf-8"
    ) as unresolved:
        for step in sorted(steps):
            matches = candidates[step]
            if len(matches) != 1 or None in matches:
                reason = "conflicting_metadata" if len(matches) > 1 else "missing_or_unsupported_metadata"
                print(f"{step}\t{reason}", file=unresolved)
                continue
            blend, offset, dp, gbs, seq = matches.pop()
            print(json.dumps(dict(step=step, blend=blend, offset=offset, dp=dp, gbs=gbs, seq=seq)),
                  file=output)
            resolved += 1
    print(f"{resolved:,} steps ready to verify. {len(steps) - resolved:,} unresolved.")


def _verify_step(row, args):
    from replay_topk_samples import main as replay

    step = row["step"]
    directory = args.dumps / f"iter_{step:07d}"
    valid = 0
    sidecars = args.sidecars / directory.name if args.sidecars else None
    try:
        expected = {directory / f"rank_{rank:05d}.npz" for rank in range(row["dp"])}
        found = set(directory.glob("rank_*.npz"))
        if found != expected:
            raise ValueError(f"{len(expected - found)} missing and {len(found - expected)} extra ranks")
        if sidecars:
            sidecars.mkdir(parents=True, exist_ok=True)
            verified = sidecars / "verified.json"
            if verified.is_file():
                completed = json.loads(verified.read_text(encoding="utf-8"))
                if completed.get("source") == row and all(
                    (sidecars / dump.name).is_file() for dump in expected
                ):
                    print(f"COMPLETE\t{step}\t{completed['valid']}", flush=True)
                    return False
                verified.unlink()
        for dump in sorted(expected):
            options = [
                str(dump), "--blend-index", row["blend"], "--start-sample", str(row["offset"]),
                "--dp", str(row["dp"]), "--gbs", str(row["gbs"]), "--seq-length", str(row["seq"]),
                "--pad-id", str(args.pad_id),
            ]
            if sidecars:
                temporary = sidecars / f".{dump.name}.{os.getpid()}.tmp"
                try:
                    options += ["--out", str(temporary)]
                    if args.fast:
                        options.append("--fast")
                    _, rank_valid = replay(options)
                    temporary.replace(sidecars / dump.name)
                finally:
                    temporary.unlink(missing_ok=True)
            else:
                _, rank_valid = replay(options)
            valid += rank_valid
        if sidecars:
            marker = sidecars / f".verified.{os.getpid()}.tmp"
            result = {"source": row, "valid": valid, "spot_checked": args.fast}
            marker.write_text(json.dumps(result), encoding="utf-8")
            marker.replace(verified)
    except (SystemExit, OSError, ValueError, KeyError, IndexError, BadZipFile) as error:
        print(f"FAILED\t{step}\t{error}", flush=True)
        return True
    print(f"COMPLETE\t{step}\t{valid}", flush=True)
    return False


def verify(args):
    if not 0 <= args.shard < args.shards:
        raise SystemExit("Shard must be between 0 and shards - 1.")
    if args.workers < 1 or (args.fast and args.sidecars is None):
        raise SystemExit("Use positive --workers and pass --sidecars with --fast.")
    with args.manifest.open(encoding="utf-8") as manifest_file:
        rows = [json.loads(line) for i, line in enumerate(manifest_file)
                if i % args.shards == args.shard]
    run = partial(_verify_step, args=args)
    if args.workers == 1:
        failures = sum(map(run, rows))
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            failures = sum(workers.map(run, rows))
    return int(failures > 0)


def catalog(args):
    entries = []
    spot_checked = 0
    for marker in sorted(args.sidecars.glob("iter_*/verified.json")):
        result = json.loads(marker.read_text(encoding="utf-8"))
        row = result["source"]
        per_rank = row["gbs"] // row["dp"]
        if result.get("spot_checked", False):
            spot_checked += row["gbs"]
        for rank in range(row["dp"]):
            name = f"rank_{rank:05d}.npz"
            aligned = marker.parent / name
            dump = args.dumps / marker.parent.name / name
            if not aligned.is_file() or not dump.is_file():
                raise SystemExit(f"Missing verified sidecar or dump: {aligned}, {dump}")
            entries.append([str(aligned.resolve()), str(dump.resolve()), per_rank, row["seq"]])
    if not entries:
        raise SystemExit("No verified steps found.")
    with args.manifest.open("x", encoding="utf-8") as output:
        json.dump(entries, output)
    total = sum(entry[2] for entry in entries)
    print(f"{total:,} prepared replay sequences "
          f"({total - spot_checked:,} exhaustively checked, {spot_checked:,} from spot-checked dumps).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode")
    build = subparsers.add_parser("manifest")
    run = subparsers.add_parser("verify")
    merge = subparsers.add_parser("catalog")
    for command in (build, run, merge):
        command.add_argument("dumps", type=Path)
        command.add_argument("manifest", type=Path)
    build.add_argument("unresolved", type=Path)
    build.add_argument("logs", type=Path, nargs="+")
    run.add_argument("--pad-id", type=int, default=3)
    run.add_argument("--shards", type=int, default=1)
    run.add_argument("--shard", type=int, default=0)
    run.add_argument("--sidecars", type=Path)
    run.add_argument("--fast", action="store_true")
    run.add_argument("--workers", type=int, default=1)
    merge.add_argument("sidecars", type=Path)
    args = parser.parse_args()
    if args.mode is None:
        parser.error("choose a command: manifest, verify, or catalog")
    return {"manifest": manifest, "verify": verify, "catalog": catalog}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
