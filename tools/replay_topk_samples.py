#!/usr/bin/env python3
"""Verify one top-k logit dump against a cached Megatron training blend.

Supports the sequential Megatron pretraining sampler, CP=1, greedy GPT packing
with inter-document masking, and v2 dumps. Pass the blend index and the
tranche-local sampler offset from the teacher job that wrote the dump.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from megatron.core.datasets.gpt_dataset import GPTDataset
from megatron.core.datasets.indexed_dataset import IndexedDataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path, help="Path to one iter_*/rank_*.npz file.")
    parser.add_argument("--blend-index", required=True, type=Path)
    parser.add_argument("--start-sample", required=True, type=int, help="Sampler offset before this step.")
    parser.add_argument("--dp", required=True, type=int, help="Teacher data parallel size at this step.")
    parser.add_argument("--gbs", required=True, type=int, help="Teacher effective global batch size.")
    parser.add_argument("--seq-length", default=8192, type=int)
    parser.add_argument("--pad-id", default=-1, type=int, help="Effective teacher dataset pad ID.")
    parser.add_argument("--out", type=Path, help="Optional aligned input sidecar for this rank.")
    args = parser.parse_args(argv)

    rank_match = re.fullmatch(r"rank_(\d+)\.npz", args.dump.name)
    step_match = re.fullmatch(r"iter_(\d+)", args.dump.parent.name)
    if rank_match is None or step_match is None:
        parser.error("Expected an iter_XXXXXXX/rank_XXXXX.npz dump.")
    rank = int(rank_match[1])
    if args.dp < 1 or rank >= args.dp or args.gbs < 1 or args.gbs % args.dp or args.start_sample < 0:
        parser.error("Check the teacher DP, GBS, writer rank, and sampler offset.")

    with np.load(args.dump, allow_pickle=False) as dump:
        if not {"batch", "sample", "position", "loss_valid"}.issubset(dump.files):
            parser.error("This replay requires a v2 dump.")
        step, microbatch = int(dump["step"]), int(dump["batch"])
        if step != int(step_match[1]):
            parser.error("The saved step does not match the iteration directory.")
        sample, position = dump["sample"], dump["position"]
        labels, loss_valid = dump["labels"], dump["loss_valid"].astype(bool)

    per_rank = args.gbs // args.dp
    if microbatch < 1 or per_rank % microbatch:
        parser.error("The dump microbatch size is incompatible with the teacher DP and GBS.")
    seq = args.seq_length
    if sample.size != per_rank * seq:
        parser.error("The dump row count does not match GBS / DP × sequence length.")
    row_index = np.lexsort((position, sample)).reshape(per_rank, seq)
    if not (
        np.all(sample[row_index] == np.arange(per_rank)[:, None])
        and np.all(position[row_index] == np.arange(seq)[None, :])
    ):
        parser.error("The dump does not contain each sample position exactly once.")

    suffix = "-dataset_index.npy"
    if not args.blend_index.name.endswith(suffix):
        parser.error("Pass the teacher's *-BlendedDataset-train-dataset_index.npy file.")
    prefix = str(args.blend_index)[: -len(suffix)]
    blend = json.loads(Path(prefix + "-description.txt").read_text(encoding="utf-8"))
    dataset_ids = np.load(args.blend_index, mmap_mode="r")
    sample_ids = np.load(prefix + "-dataset_sample_index.npy", mmap_mode="r")
    local_sample = np.arange(per_rank)
    blend_rows = (
        args.start_sample
        + (local_sample // microbatch) * args.dp * microbatch
        + rank * microbatch
        + local_sample % microbatch
    )
    if blend_rows[-1] >= len(dataset_ids):
        parser.error("Sampler offset exceeds the cached blend.")

    children = {}
    tokens = np.empty((per_rank, seq), dtype=np.int32)
    cutoffs = np.full((per_rank, seq + 1), seq, dtype=np.int32)
    for i, row in enumerate(blend_rows):
        child_id = int(dataset_ids[row])
        if child_id not in children:
            description = blend["datasets"][child_id]
            cache_dir = args.blend_index.parent
            digest = hashlib.md5(json.dumps(description, indent=4).encode(), usedforsecurity=False)
            child = cache_dir / f"{digest.hexdigest()}-{description['class']}-{description['index_split']}"
            if Path(f"{child}-chunk_map.npy").exists() or Path(f"{child}-bfd_docs.npy").exists():
                parser.error("This job used BFD packing. Replay it with the BFD dataset path.")
            children[child_id] = SimpleNamespace(
                dataset=IndexedDataset(description["dataset_path"]),
                document_index=np.load(f"{child}-document_index.npy", mmap_mode="r"),
                sample_index=np.load(f"{child}-sample_index.npy", mmap_mode="r"),
                shuffle_index=np.load(f"{child}-shuffle_index.npy", mmap_mode="r"),
                config=SimpleNamespace(
                    sequence_length=seq, add_extra_token_to_sequence=True,
                    pretraining_packing_strategy="greedy",
                ),
                _pad_token_id=args.pad_id,
            )
        text, _, doc_lengths = GPTDataset._query_document_sample_shuffle_indices(
            children[child_id], int(sample_ids[row])
        )
        text[text == args.pad_id] = 0
        saved_labels = labels[row_index[i]]
        mismatch, = np.where(text[1:] != saved_labels)
        if mismatch.size:
            pos = int(mismatch[0])
            raise SystemExit(
                f"Step {step}, rank {rank}, sample {i}, position {pos}: "
                f"replayed label {text[pos + 1]}, saved {saved_labels[pos]}. "
                f"Check the blend, tranche offset, and parallelism."
            )
        tokens[i] = text[:-1]
        doc_lengths[-1] -= 1
        if doc_lengths[-1] == 0:
            doc_lengths.pop()
        shortfall = seq - sum(doc_lengths)
        if doc_lengths:
            doc_lengths[-1] += shortfall
        else:
            doc_lengths.append(shortfall)
        cuts = np.cumsum([0, *doc_lengths], dtype=np.int32)
        cutoffs[i, :len(cuts)] = cuts

    print(f"Verified step {step}, rank {rank}: {labels.size:,} labels, {loss_valid.sum():,} KD-valid.")
    if args.out is not None:
        with args.out.open("xb") as output:
            np.savez(
                output, tokens=tokens, labels=labels[row_index], cu_seqlens=cutoffs,
                loss_valid=loss_valid[row_index], dump_row=row_index.astype(np.int32),
                blend_row=blend_rows,
            )
    return labels.size, int(loss_valid.sum())


if __name__ == "__main__":
    main()
