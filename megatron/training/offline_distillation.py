"""Mix indexed text and verified top-k replay for packed GPT training."""

import json
import zipfile
from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset

from megatron.core.datasets.replay_io import dump_identity, map_array as _map_array, writer_rows
from megatron.core.transformer.topk_logit_saving import decode_indices_ef


@lru_cache(maxsize=64)
def _compact_microbatch(aligned, dump):
    with zipfile.ZipFile(aligned) as sidecar:
        if "first_token.npy" not in sidecar.namelist():
            return None
    if tuple(_map_array(aligned, "dump_identity")) != dump_identity(dump):
        raise ValueError(f"Teacher dump changed since preparation: {dump}")
    return int(_map_array(aligned, "microbatch"))


class OfflineDistillationDataset(Dataset):
    """Interleave both sources deterministically by global sampler index."""

    def __init__(self, fresh, manifest, total, replay, seq_length, vocab):
        if not 0 < replay < total or total - replay > len(fresh):
            raise ValueError("Offline KD needs enough fresh samples and a nonzero replay allocation.")
        with open(manifest, encoding="utf-8") as source:
            self.entries = json.load(source)
        self.ends = list(accumulate(entry[2] for entry in self.entries))
        if not self.ends or self.ends[-1] < replay:
            raise ValueError(f"Offline KD requires {replay:,} verified replay sequences.")
        if any(count <= 0 or seq != seq_length for _, _, count, seq in self.entries):
            raise ValueError("Replay catalog contains an invalid sample count or sequence length.")
        _, first, _, _ = self.entries[0]
        self.k = int(_map_array(first, "k"))
        self.vocab = vocab
        self.seq_length = seq_length
        self.fresh = fresh
        self.total = total
        self.replay = replay
        self.empty_ids = torch.zeros(seq_length, self.k, dtype=torch.int32)
        self.empty_logp = torch.zeros(seq_length, self.k, dtype=torch.float32)

    def __len__(self):
        return self.total

    def __getitem__(self, index):
        replay_before = index * self.replay // self.total
        if (index + 1) * self.replay // self.total == replay_before:
            fresh = dict(self.fresh[index - replay_before])
            # BlendedDataset tags its samples; the packed training batch does not use the tag.
            fresh.pop("dataset_id", None)
            return {
                **fresh, "kd_ids": self.empty_ids,
                "kd_logp": self.empty_logp, "kd_replay": False,
            }

        entry = bisect_right(self.ends, replay_before)
        sample = replay_before - (self.ends[entry - 1] if entry else 0)
        aligned, dump, _, _ = self.entries[entry]
        microbatch = _compact_microbatch(aligned, dump)
        rows = (_map_array(aligned, "dump_row")[sample] if microbatch is None
                else writer_rows(sample, self.seq_length, microbatch))
        labels = _map_array(dump, "labels")[rows]
        valid = _map_array(dump, "loss_valid")[rows].astype(bool)
        if microbatch is None:
            if not (np.array_equal(labels, _map_array(aligned, "labels")[sample])
                    and np.array_equal(valid, _map_array(aligned, "loss_valid")[sample])):
                raise ValueError(f"Teacher dump no longer matches its verification sidecar: {dump}")
            tokens = _map_array(aligned, "tokens")[sample].astype(np.int64)
        else:
            tokens = np.empty(self.seq_length, dtype=np.int64)
            tokens[0] = _map_array(aligned, "first_token")[sample]
            tokens[1:] = labels[:-1]
        k, vocab = int(_map_array(dump, "k")), int(_map_array(dump, "vocab"))
        if k != self.k or vocab != self.vocab:
            raise ValueError(f"Teacher/student top-k layout or padded vocabulary mismatch in {dump}.")
        ids = decode_indices_ef(_map_array(dump, "idx_ef")[rows], vocab, k, chunk=512)
        gap = _map_array(dump, "q")[rows].astype(np.float32) * (float(_map_array(dump, "clip")) / 255)
        logp = (_map_array(dump, "top1")[rows] - _map_array(dump, "lse")[rows])[:, None] - gap

        stored = _map_array(aligned, "cu_seqlens")[sample]
        cuts = stored[:np.searchsorted(stored, self.seq_length) + 1]
        cutoffs = np.full(self.seq_length + 1, self.seq_length, dtype=np.int32)
        cutoffs[:len(cuts)] = cuts
        positions = np.arange(self.seq_length)
        positions -= cuts[np.searchsorted(cuts[1:], positions, side="right")]
        return {
            "tokens": torch.from_numpy(tokens),
            "labels": torch.from_numpy(labels.astype(np.int64)),
            "loss_mask": torch.from_numpy(valid.astype(np.float32)),
            "position_ids": torch.from_numpy(positions),
            "cu_seqlens": torch.from_numpy(cutoffs),
            "max_seqlen": torch.tensor(int(np.diff(cuts).max())),
            "kd_ids": torch.from_numpy(ids.astype(np.int32)),
            "kd_logp": torch.from_numpy(logp),
            "kd_replay": True,
        }


def _chunk_losses(logits, labels, teacher_ids, teacher_logp, kd_mask):
    logits = logits.float()
    log_z = logits.logsumexp(dim=-1)
    ce = log_z - logits.gather(1, labels[:, None]).squeeze(1)
    student_logp = logits.gather(1, teacher_ids.long()) - log_z[:, None]
    # Quantization can round the summed teacher probability slightly above one.
    teacher_logp = teacher_logp - teacher_logp.logsumexp(-1, keepdim=True).clamp_min(0)
    teacher_tail = (-torch.expm1(teacher_logp.logsumexp(-1).clamp_max(0))).clamp_min(1e-12)
    student_tail = (-torch.expm1(student_logp.logsumexp(-1).clamp_max(0))).clamp_min(1e-12)
    kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(-1)
    kl = kl + teacher_tail * (teacher_tail.log() - student_tail.log())
    return ce, torch.where(kd_mask, kl, 0.0)


def offline_losses(logits, labels, mask, data):
    """Compute CE and the coarsened forward KL in bounded FP32 chunks."""
    ids = data["kd_ids"].reshape(labels.numel(), -1).to(logits.device, non_blocking=True)
    teacher = data["kd_logp"].reshape_as(ids).to(logits.device, non_blocking=True)
    valid = data["kd_replay"][:, None].expand(data["kd_ids"].shape[:2]).reshape(-1)
    valid = valid.to(logits.device, non_blocking=True) & mask.reshape(-1).bool()
    rows = logits.reshape(labels.numel(), logits.size(-1))
    values = [
        checkpoint(_chunk_losses, *parts, use_reentrant=False)
        for parts in zip(*(tensor.split(128) for tensor in (rows, labels.reshape(-1), ids, teacher, valid)))
    ]
    ce, kl = (torch.cat(parts) for parts in zip(*values))
    return ce, kl, valid
