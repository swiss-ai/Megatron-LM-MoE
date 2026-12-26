"""Target and held-out rows: packing of fixed document sets into Megatron THD batches, the target gradient of the
gated weights, and held-out losses.

A document directory holds train.bin / train.len (and optionally val.bin / val.len): the concatenated uint32 token
ids of its documents and the length of each (meta.json: {"dtype": "uint32", "eos_id": 2}), as in the DAiSY release's
multilingual targets.

The target is ONE set of documents (2026-12-13, user: a data-distribution target "MUST use the average loss on the
target set"): a target directory with its documents directly in it, or one or more part directories (one per domain,
e.g. mix_set/{web,code,math}; the earlier layouts' random "tasks" hq_t00..15 or web_t00.. are pooled into their domain).
The target loss of a refresh is the mean token loss over every token of every document of the set, read whole (no
token cap, no seeded subset); a domain's weight is its share of the set's tokens. The parts only label per-domain
diagnostic losses. Its gradient with respect to the gated weights is computed with Megatron's own forward/backward into
the main_grad buffers (gradient-accumulation fusion writes weight gradients there, not to .grad) under no_sync, reduced
over data parallel, copied out, and the buffers are zeroed again before the training step.
(Until 2026-12-13 the loss was the mean over tasks of each task's mean token loss over a seeded subset of 32,768
tokens per task, so the runs up to then read only part of their target: am3b HQ 337 of 1,024 documents, web/math/code
314 of 832.)
"""

import json
import os
import re

import numpy as np
import torch
import torch.distributed as dist


def target_groups(target_dir, parts=()):
    """The target set's documents by domain: {domain: [token arrays]}. A directory with its own train.bin is one
    domain named after it; otherwise `parts` (default: every subdirectory holding train.bin, sorted) are pooled, a
    trailing _tNN (the earlier layouts' tasks) stripped from each name, so hq_t00..hq_t15 are all "hq"."""
    from daisy.tranche import documents, prefixes
    if prefixes(target_dir):
        if any(parts):
            raise ValueError("Numbered tranches are a single mixed group")
        return {os.path.basename(os.path.normpath(target_dir)): documents(target_dir)}
    if os.path.exists(os.path.join(target_dir, "train.bin")):
        return {os.path.basename(os.path.normpath(target_dir)): load_task(target_dir)}
    parts = [p for p in parts if p] or sorted(p for p in os.listdir(target_dir)
                                              if os.path.exists(os.path.join(target_dir, p, "train.bin")))
    if not parts:
        raise FileNotFoundError(f"{target_dir}: no train.bin and no part directories")
    groups = {}
    for p in parts:
        groups.setdefault(re.sub(r"_t\d+$", "", p), []).extend(load_task(os.path.join(target_dir, p)))
    return groups


def heldout_groups(path, limit):
    from daisy.tranche import prefixes
    if prefixes(path):
        return target_groups(path), None
    groups = {sub: load_task(os.path.join(path, sub)) for sub in sorted(os.listdir(path))
              if os.path.exists(os.path.join(path, sub, "train.bin"))}
    if not groups:
        raise FileNotFoundError(f"{path}: no held-out documents")
    return groups, limit


def load_task(task_dir, split="train"):
    meta = {}
    mp = os.path.join(task_dir, "meta.json")
    if os.path.exists(mp):
        with open(mp) as f:
            meta = json.load(f)
    dt = np.dtype(meta.get("dtype", "uint32"))
    toks = np.fromfile(os.path.join(task_dir, f"{split}.bin"), dtype=dt)
    lens = np.load(os.path.join(task_dir, f"{split}.len")).astype(np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    if offs[-1] != len(toks):
        raise ValueError(f"{task_dir}/{split}: .len sums to {offs[-1]}, .bin has {len(toks)} tokens")
    return [toks[s:e] for s, e in zip(offs[:-1], offs[1:])]


def pack_docs(docs, seq, max_tokens=None, seed=0, max_doc_tokens=None, whole_rows=True):
    """Seeded order of the docs, each cut at max_doc_tokens, concatenated into rows of seq+1 tokens.
    -> (rows int64 (n, seq+1), slot int32 (n, seq+1) = doc index (into `docs`) per position)."""
    order = np.random.default_rng(seed).permutation(len(docs))
    W = seq + 1
    budget = None if max_tokens is None else max(W, (max_tokens // W) * W)
    parts, slots, have = [], [], 0
    for i in order:
        d = docs[i] if max_doc_tokens is None else docs[i][:max_doc_tokens]
        if budget is not None and have >= budget:
            break
        take = len(d) if budget is None else min(len(d), budget - have)
        parts.append(np.asarray(d[:take], dtype=np.int64))
        slots.append(np.full(take, i, dtype=np.int32))
        have += take
    buf, sl = np.concatenate(parts), np.concatenate(slots)
    n = len(buf) // W if whole_rows else -(-len(buf) // W)
    if n == 0:
        raise ValueError("not enough tokens for one row")
    if not whole_rows and len(buf) < n * W:                 # pad the last row with a masked filler segment
        pad = n * W - len(buf)
        buf = np.concatenate([buf, np.full(pad, 2, dtype=np.int64)])
        sl = np.concatenate([sl, np.full(pad, -1, dtype=np.int32)])
    return buf[: n * W].reshape(n, W), sl[: n * W].reshape(n, W)


def rows_to_batch(rows, slot, eos=2):
    """Rows (B, seq+1) and slots -> Megatron batch dict (doc-masked THD) + the per-position slot (B*seq,) and mask."""
    B, W = rows.shape
    S = W - 1
    tokens = torch.from_numpy(rows[:, :-1].copy())
    labels = torch.from_numpy(rows[:, 1:].copy())
    tslot = slot[:, :-1]
    loss_mask = torch.ones(B, S, dtype=torch.float32)
    # positions whose label belongs to another document (cut document, or EOS -> next BOS) and padding
    cross = (slot[:, :-1] != slot[:, 1:])
    loss_mask[torch.from_numpy(cross)] = 0.0
    loss_mask[torch.from_numpy(tslot < 0)] = 0.0
    position_ids = torch.empty(B, S, dtype=torch.long)
    cu = torch.full((B, S + 1), S, dtype=torch.int32)
    max_seqlen = torch.empty(B, dtype=torch.int32)
    for r in range(B):
        sr = tslot[r]
        starts = np.flatnonzero(np.concatenate([[True], sr[1:] != sr[:-1]]))
        bounds = np.concatenate([starts, [S]])
        lens = np.diff(bounds)
        cu[r, : len(bounds)] = torch.from_numpy(bounds.astype(np.int32))
        max_seqlen[r] = int(lens.max())
        position_ids[r] = torch.from_numpy(np.arange(S) - np.repeat(starts, lens))
    return {"tokens": tokens, "labels": labels, "loss_mask": loss_mask, "position_ids": position_ids,
            "cu_seqlens": cu, "max_seqlen": max_seqlen}, torch.from_numpy(tslot.reshape(-1).copy())


class RowSet:
    """A fixed set of packed rows with a group id per document (task / held-out set / dataset), split over the DP
    ranks (rows[rank::world]) and batched by `mbs` rows."""

    def __init__(self, groups, seq, mbs, rank, world, max_tokens=None, max_doc_tokens=None, seed=0,
                 whole_rows=True):
        """groups: {name: list of token arrays}."""
        self.names = list(groups)
        all_rows, all_slot, all_grp = [], [], []
        for gi, name in enumerate(self.names):
            rows, slot = pack_docs(groups[name], seq, max_tokens=max_tokens, seed=seed,
                                   max_doc_tokens=max_doc_tokens, whole_rows=whole_rows)
            all_rows.append(rows)
            all_slot.append(slot)
            all_grp.append(np.where(slot >= 0, gi, -1).astype(np.int32))
        rows, slot, grp = np.concatenate(all_rows), np.concatenate(all_slot), np.concatenate(all_grp)
        self.n_rows = len(rows)
        self.tokens_per_group = np.zeros(len(self.names), np.int64)
        mine = np.arange(rank, self.n_rows, world)
        self.batches = []
        # every rank runs the same number of micro-batches (MoE expert parallelism: each forward is a collective
        # all-to-all over the EP group), padded with fully masked rows
        n_batches = -(-(-(-self.n_rows // world)) // mbs)
        for i in range(0, n_batches * mbs, mbs):
            idx = mine[i:i + mbs]
            if len(idx) < mbs:                               # pad to a full micro-batch with fully masked rows
                pad = mbs - len(idx)
                r = np.concatenate([rows[idx], np.full((pad, seq + 1), 2, np.int64)])
                s = np.concatenate([slot[idx], np.full((pad, seq + 1), -1, np.int32)])
                g = np.concatenate([grp[idx], np.full((pad, seq + 1), -1, np.int32)])
            else:
                r, s, g = rows[idx], slot[idx], grp[idx]
            batch, _ = rows_to_batch(r, s)
            gpos = torch.from_numpy(g[:, :-1].reshape(-1).copy()).long()
            gpos[batch["loss_mask"].reshape(-1) == 0] = -1
            self.batches.append((batch, gpos))
        # tokens with a loss term per group (all ranks), for the means
        gl = grp[:, :-1].copy()
        _, ls = rows_to_batch(rows[:1], slot[:1])            # (shape check only)
        lm = (slot[:, :-1] == slot[:, 1:]) & (slot[:, :-1] >= 0)
        for gi in range(len(self.names)):
            self.tokens_per_group[gi] = int(((gl == gi) & lm).sum())


def model_losses(model, batch, get_batch_fn):
    """Per-token losses (flattened) of one batch dict through the (wrapped) model: Megatron's own batch path."""
    tokens, labels, loss_mask, attention_mask, position_ids, padding_mask, psp = get_batch_fn(iter([batch]))
    out = model(tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask,
                padding_mask=padding_mask, packed_seq_params=psp)
    return out.reshape(-1).float()


class frozen_routers:
    """MoE routers in eval mode with their buffers restored afterwards: DAiSY's own forward / backward passes (target
    gradient) must not update the routers' balancing state (quantile-balancing histograms and beta, token counts,
    violation metrics) nor run its per-forward collectives. Routing uses the current state, as at inference."""

    def __init__(self, model):
        self.routers = [m for m in model.modules() if type(m).__name__.endswith("Router")]

    def __enter__(self):
        self.saved = [(m, m.training, {k: b.detach().clone() for k, b in m.named_buffers(recurse=False)
                                       if b is not None}) for m in self.routers]
        for m in self.routers:
            m.training = False
        return self

    def __exit__(self, *exc):
        for m, tr, bufs in self.saved:
            m.training = tr
            for k, b in m.named_buffers(recurse=False):
                if k in bufs:
                    b.copy_(bufs[k])
        return False


def target_gradient(model_chunks, rowset, gated_weights, get_batch_fn, dp_group, expert_dp_group=None):
    """Mean token loss over all tokens of the row set (every group together: the plain average over the target set);
    its gradient w.r.t. the gated weights (fp32, DP-reduced, every rank holds the full gradient) and each group's own
    mean token loss (diagnostics). Uses the main_grad buffers under
    no_sync and leaves them zeroed. Expert-parallel weights (param.allreduce False: the routed experts, gated with
    --daisy-gate-moe) are reduced over expert_dp_group: an expert's main_grad already holds the terms of every token
    its EP group routed to it, and the expert data-parallel replicas hold the other EP groups' tokens."""
    model = model_chunks[0]
    dev = torch.cuda.current_device()
    ngroup = len(rowset.names)
    w_tok = torch.tensor(rowset.tokens_per_group, dtype=torch.float32, device=dev).clamp_min(1)
    n_all = float(rowset.tokens_per_group.sum())               # loss tokens of the whole set (all ranks)
    lsum = torch.zeros(ngroup, dtype=torch.float64, device=dev)
    for m in model_chunks:
        m.zero_grad_buffer()
    was_training = model.training
    model.train()                                            # dropout is 0; keeps the training code path
    with model.no_sync(), frozen_routers(model):
        for batch, gpos in rowset.batches:
            g = gpos.to(dev)
            tl = model_losses(model, batch, get_batch_fn)
            keep = g >= 0
            gk = g[keep]
            lk = tl[keep]
            lsum.index_add_(0, gk, lk.detach().double())
            loss = lk.sum() / n_all                             # each token 1/n_all: the set's mean token loss
            loss.backward()
    grads = {}
    for n, w in gated_weights.items():
        mg = getattr(w, "main_grad", None)
        src = mg if mg is not None else w.grad
        grads[n] = torch.zeros_like(w, dtype=torch.float32) if src is None else src.detach().float().clone()
    if dist.is_initialized():
        for n, w in gated_weights.items():
            expert = not getattr(w, "allreduce", True)
            if expert and expert_dp_group is None:
                raise RuntimeError(f"target_gradient: expert-parallel weight {n} needs expert_dp_group")
            dist.all_reduce(grads[n], group=expert_dp_group if expert else dp_group)
        dist.all_reduce(lsum, group=dp_group)
    for m in model_chunks:
        m.zero_grad_buffer()
    for w in gated_weights.values():
        w.grad = None
    model.train(was_training)
    losses = (lsum / w_tok.double()).tolist()
    return grads, dict(zip(rowset.names, losses))


@torch.no_grad()
def heldout_losses(model, rowset, get_batch_fn, dp_group):
    """Mean token loss per group of a held-out row set (forward only)."""
    dev = torch.cuda.current_device()
    lsum = torch.zeros(len(rowset.names), dtype=torch.float64, device=dev)
    was_training = model.training
    model.eval()
    for batch, gpos in rowset.batches:
        g = gpos.to(dev)
        tl = model_losses(model, batch, get_batch_fn)
        keep = g >= 0
        lsum.index_add_(0, g[keep], tl[keep].double())
    if dist.is_initialized():
        dist.all_reduce(lsum, group=dp_group)
    model.train(was_training)
    w = torch.tensor(rowset.tokens_per_group, dtype=torch.float64, device=dev).clamp_min(1)
    return dict(zip(rowset.names, (lsum / w).tolist()))
