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
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from megatron.core.datasets.gpt_dataset import GPTDataset
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.datasets.replay_io import dump_identity, map_array, writer_rows


@lru_cache(maxsize=2)
def _load_blend(index):
    suffix = "-dataset_index.npy"
    if not index.name.endswith(suffix):
        raise ValueError("Pass the teacher's *-BlendedDataset-train-dataset_index.npy file.")
    prefix = str(index)[:-len(suffix)]
    return (
        json.loads(Path(prefix + "-description.txt").read_text(encoding="utf-8")),
        np.load(index, mmap_mode="r"),
        np.load(prefix + "-dataset_sample_index.npy", mmap_mode="r"),
    )


@lru_cache(maxsize=96)
def _load_child(blend_index, child_id, seq, pad_id):
    blend, _, _ = _load_blend(blend_index)
    description = blend["datasets"][child_id]
    digest = hashlib.md5(json.dumps(description, indent=4).encode(), usedforsecurity=False)
    child = blend_index.parent / (
        f"{digest.hexdigest()}-{description['class']}-{description['index_split']}"
    )
    if Path(f"{child}-chunk_map.npy").exists() or Path(f"{child}-bfd_docs.npy").exists():
        raise ValueError("This job used BFD packing. Replay it with the BFD dataset path.")
    return SimpleNamespace(
        dataset=IndexedDataset(description["dataset_path"]),
        document_index=np.load(f"{child}-document_index.npy", mmap_mode="r"),
        sample_index=np.load(f"{child}-sample_index.npy", mmap_mode="r"),
        shuffle_index=np.load(f"{child}-shuffle_index.npy", mmap_mode="r"),
        config=SimpleNamespace(
            sequence_length=seq, add_extra_token_to_sequence=True,
            pretraining_packing_strategy="greedy",
        ),
        _pad_token_id=pad_id,
    )


def _boundaries(lengths, seq):
    lengths[-1] -= 1
    if lengths[-1] == 0:
        lengths.pop()
    shortfall = seq - sum(lengths)
    if shortfall < 0:
        raise ValueError("Packed sample extends beyond its sequence length.")
    if lengths:
        lengths[-1] += shortfall
    else:
        lengths.append(shortfall)
    return np.cumsum([0, *lengths], dtype=np.int32)


def _index_context(child, sample, seq, pad_id):
    shuffled = child.shuffle_index[sample]
    (beg, offset), (end, end_offset) = child.sample_index[shuffled:shuffled + 2]
    ids = child.document_index[beg:end + 1]
    lengths = child.dataset.sequence_lengths[ids].astype(np.int64)
    lengths[-1] = int(end_offset) + 1
    lengths[0] -= int(offset)
    if np.any(lengths < 0):
        raise ValueError("Negative document length in the teacher sample index.")
    first = pad_id
    for i, length in enumerate(lengths):
        if length > 0:
            first = int(child.dataset.get(ids[i], offset=int(offset) if i == 0 else 0, length=1)[0])
            break
    return 0 if first == pad_id else first, _boundaries(lengths.tolist(), seq)


def _blend_rows(offset, per_rank, microbatch, rank, dp):
    local = np.arange(per_rank)
    return offset + (local // microbatch) * dp * microbatch + rank * microbatch + local % microbatch


def _fast_replay(args, rank, step):
    if args.out is None:
        raise ValueError("--fast requires --out.")
    dump = args.dump
    identity = dump_identity(dump)
    microbatch = int(map_array(dump, "batch"))
    if int(map_array(dump, "step")) != step:
        raise ValueError("The saved step does not match the iteration directory.")
    per_rank, seq = args.gbs // args.dp, args.seq_length
    if microbatch < 1 or per_rank % microbatch:
        raise ValueError("Dump microbatch size is incompatible with teacher DP and GBS.")
    labels = map_array(dump, "labels")
    valid = map_array(dump, "loss_valid")
    samples = map_array(dump, "sample")
    positions = map_array(dump, "position")
    if any(array.shape != (per_rank * seq,) for array in (labels, valid, samples, positions)):
        raise ValueError("Dump arrays do not match teacher GBS / DP × sequence length.")

    _, dataset_ids, sample_ids = _load_blend(args.blend_index)
    blend_rows = _blend_rows(args.start_sample, per_rank, microbatch, rank, args.dp)
    if blend_rows[-1] >= len(dataset_ids):
        raise ValueError("Sampler offset exceeds the cached blend.")
    spots = {0, per_rank // 2, per_rank - 1}
    first_tokens, boundaries = [], []
    for i, row in enumerate(blend_rows):
        child = _load_child(args.blend_index, int(dataset_ids[row]), seq, args.pad_id)
        sample = int(sample_ids[row])
        first, cuts = _index_context(child, sample, seq, args.pad_id)
        if i in spots:
            rows = writer_rows(i, seq, microbatch)
            if not (np.all(samples[rows] == i) and np.array_equal(positions[rows], np.arange(seq))):
                raise ValueError(f"Unexpected writer row order at step {step}, rank {rank}, sample {i}.")
            text, _, lengths = GPTDataset._query_document_sample_shuffle_indices(child, sample)
            text[text == args.pad_id] = 0
            if not (text[0] == first and np.array_equal(text[1:], labels[rows])
                    and np.array_equal(cuts, _boundaries(lengths, seq))):
                raise ValueError(f"Alignment spot check failed at step {step}, rank {rank}, sample {i}.")
        first_tokens.append(first)
        boundaries.append(cuts)

    cutoffs = np.full((per_rank, max(map(len, boundaries))), seq, dtype=np.int32)
    for i, cuts in enumerate(boundaries):
        cutoffs[i, :len(cuts)] = cuts
    count = int(np.count_nonzero(valid))
    if dump_identity(dump) != identity:
        raise ValueError(f"Teacher dump changed during preparation: {dump}")
    with args.out.open("xb") as output:
        np.savez(output, first_token=np.asarray(first_tokens, dtype=np.int32), cu_seqlens=cutoffs,
                 microbatch=np.int64(microbatch), dump_identity=np.asarray(identity, dtype=np.int64))
    print(f"Prepared step {step}, rank {rank}: {len(spots)} samples spot-checked, {count:,} KD-valid.")
    return labels.size, count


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
    parser.add_argument("--fast", action="store_true", help="Prepare a compact sidecar with label spot checks.")
    args = parser.parse_args(argv)

    rank_match = re.fullmatch(r"rank_(\d+)\.npz", args.dump.name)
    step_match = re.fullmatch(r"iter_(\d+)", args.dump.parent.name)
    if rank_match is None or step_match is None:
        parser.error("Expected an iter_XXXXXXX/rank_XXXXX.npz dump.")
    rank = int(rank_match[1])
    if args.dp < 1 or rank >= args.dp or args.gbs < 1 or args.gbs % args.dp or args.start_sample < 0:
        parser.error("Check the teacher DP, GBS, writer rank, and sampler offset.")
    if args.fast:
        return _fast_replay(args, rank, int(step_match[1]))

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

    _, dataset_ids, sample_ids = _load_blend(args.blend_index)
    blend_rows = _blend_rows(args.start_sample, per_rank, microbatch, rank, args.dp)
    if blend_rows[-1] >= len(dataset_ids):
        parser.error("Sampler offset exceeds the cached blend.")

    children = {}
    tokens = np.empty((per_rank, seq), dtype=np.int32)
    cutoffs = np.full((per_rank, seq + 1), seq, dtype=np.int32)
    for i, row in enumerate(blend_rows):
        child_id = int(dataset_ids[row])
        if child_id not in children:
            children[child_id] = _load_child(args.blend_index, child_id, seq, args.pad_id)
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
        cuts = _boundaries(doc_lengths, seq)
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
