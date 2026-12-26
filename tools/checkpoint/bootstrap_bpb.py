"""Paired, stratified document bootstrap for full Uncheatable Eval sample logs.

Positive differences favor LB. Intervals condition on the fitted checkpoints.
Run with Python 3.9+ and NumPy. No model or GPU required.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from latent_runs import LADDER

MODELS = ("lb", "mla-lmoe", "gqa-lmoe")


def documents(path):
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line, text in enumerate(f, 1):
            item = json.loads(text)
            key = (int(item["doc_id"]), item["doc_hash"])
            ll, length = item["bits_per_byte"]
            ll, length = float(ll), int(length)
            if (not key[1] or key in rows or not math.isfinite(ll)
                    or ll > 0 or length <= 0):
                raise ValueError(f"Invalid or duplicate document at {path}:{line}")
            rows[key] = (-ll / math.log(2), length)
    if not rows or len({k[0] for k in rows}) != len(rows):
        raise ValueError(f"Missing documents or repeated doc_id in {path}")
    return rows


def metric(row):
    return float(next(v for k, v in row.items() if k.split(",")[0] == "bits_per_byte"))


def load_run(folder):
    files = list(folder.rglob("results*.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one complete evaluation in {folder}, found {len(files)}")
    data = json.loads(files[0].read_text(encoding="utf-8"))
    if data.get("config", {}).get("limit") is not None:
        raise ValueError(f"Limited evaluation in {folder}")
    group = next(metric(row) for name, row in data["groups"].items()
                 if name.lower().replace(" ", "_") == "uncheatable_eval")
    tasks = {}
    for task, metrics in data["results"].items():
        if task.lower().replace(" ", "_") == "uncheatable_eval":
            continue
        paths = list(files[0].parent.glob(f"samples_{task}_*.jsonl"))
        if len(paths) != 1:
            raise ValueError(f"Expected one sample log for {task} in {folder}, found {len(paths)}")
        rows = documents(paths[0])
        counts = data["n-samples"][task]
        if len(rows) != counts["effective"] or len(rows) != counts["original"]:
            raise ValueError(f"Incomplete sample log for {task} in {folder}")
        bits, lengths = zip(*rows.values())
        if not math.isclose(sum(bits) / sum(lengths), metric(metrics), abs_tol=1e-6):
            raise ValueError(f"Could not reproduce {task} BPB in {folder}")
        tasks[task] = rows
    if len(tasks) != 15:
        raise ValueError(f"Expected 15 subsets in {folder}, got {len(tasks)}")
    return tasks, group


def paired(rows, draws, rng):
    keys = sorted(rows[0])
    if any(r.keys() != rows[0].keys() for r in rows[1:]):
        raise ValueError("Document IDs or hashes differ across models")
    values = np.array([[r[k] for k in keys] for r in rows])
    lengths = values[0, :, 1]
    if not np.all(values[:, :, 1] == lengths):
        raise ValueError("Document byte counts differ across models")
    bits = values[:, :, 0]
    scores = bits.sum(axis=1) / lengths.sum()
    # Same document indices for all models. Recompute the ratio per draw.
    differences = bits[1:] - bits[0]
    samples = np.empty((draws, len(differences)))
    batch = max(1, 250000 // len(keys))
    for start in range(0, draws, batch):
        result = samples[start:start + batch]
        ids = rng.integers(len(keys), size=(len(result), len(keys)))
        total = lengths[ids].sum(axis=1)
        for i, diff in enumerate(differences):
            result[:, i] = diff[ids].sum(axis=1) / total
    return scores, samples


def analyze(root, size, draws, seed, models=MODELS, baseline_root=None):
    runs = [load_run((root if m == models[0] else (baseline_root or root)) / "eval" / f"{size}-{m}" / f"step_{LADDER[size][0]}" / "full")
            for m in models]
    tasks = runs[0][0].keys()
    if any(r.keys() != tasks for r, _ in runs):
        raise ValueError("Subset names differ across models")
    rng = np.random.default_rng(seed)
    results = {}
    count = 0
    for task in sorted(tasks):
        rows = [r[task] for r, _ in runs]
        score, samples = paired(rows, draws, rng)
        results[task] = score, samples, len(rows[0])
        count += len(rows[0])
    # Equal weight per subset, regardless of document length or count.
    scores = np.mean([v[0] for v in results.values()], axis=0)
    if not np.allclose(scores, [g for _, g in runs], atol=1e-6, rtol=0):
        raise ValueError(f"Recomputed averages disagree with harness group BPB for {size}")
    results["overall"] = scores, np.mean([v[1] for v in results.values()], axis=0), count
    for task, (score, samples, n) in results.items():
        bounds = np.percentile(samples, [2.5, 97.5], axis=0)
        for i, name in enumerate(models[1:]):
            yield (size, task, name, n, score[0], score[i+1], score[i+1]-score[0],
                   *bounds[:, i], draws, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sizes", choices=LADDER, nargs="+", default=list(LADDER))
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lb-gqa", choices=["matched", "824"])
    parser.add_argument("--baseline-root", type=Path, help="Existing primary UE bootstrap output")
    args = parser.parse_args()
    models = MODELS
    if args.lb_gqa:
        if args.lb_gqa == "824" and args.sizes != ["3b"]:
            parser.error("Use --sizes 3b with the width control")
        models = ("lb-gqa" if args.lb_gqa == "matched" else "lb-gqa-824", *MODELS)
    if args.draws < 1:
        parser.error("--draws must be positive")
    rows = [row for size in args.sizes for row in analyze(args.root, size, args.draws, args.seed, models, args.baseline_root)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    header = "size subset baseline documents lb_bpb baseline_bpb improvement ci_low ci_high draws seed".split()
    header[4] = models[0].replace("-", "_") + "_bpb"
    writer.writerow(header)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
