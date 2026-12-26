"""Per-rank document stream over the pool, DAiSY's candidate windows and top-score selection, and packing into the
batches Megatron's GPT forward step expects (THD document masking: tokens, labels, loss_mask, position_ids,
cu_seqlens, max_seqlen).

DocStream (one per data-parallel rank)
  * pass p: a seeded permutation of all chunks (the same on every rank); rank r takes every world-th chunk from r on.
  * `open_chunks` chunks are open at a time; each item is drawn from an open chunk with probability proportional to
    the items it has left, and within a chunk in a seeded random order (so the stream is a uniformly random order of
    the items of the open chunks). A used-up chunk is replaced by the rank's next chunk; when the rank's chunk list
    is used up the next pass starts (new permutation): items are seen again as candidates.
  * excluded documents (target and held-out documents and their exact copies) are removed after the within-chunk
    permutation, so excluding a document never changes the order of the others.
  * optional `include` (HQ-only uniform baseline): only these documents are items, removed the same way; the chunk
    list is then the chunks holding at least one of them (others would yield nothing).
  * upcoming chunks are read in background threads (tokens + phi).

SelectingStream (the Megatron data iterator; one micro-batch = MBS rows of seq+1 tokens)
  1. candidate window: items in stream order until they hold `mult` (lambda) x MBS x (seq+1) tokens;
  2. selection: the items of highest score w^T [phi; 1] fill the micro-batch; before the scorer has weights, a
     uniformly random subset of the window (mult = 1: every candidate, i.e. uniform training);
  3. the last chosen item (lowest score among the chosen) is cut to fill exactly; the chosen items are packed in random
     order; rows are consecutive (seq+1)-token slices.
The rest of the window is discarded. Each micro-batch carries `daisy_*` tensors (item slot per token, phi and keys of
the items) for the label gates; Megatron's batch reader ignores them.
"""

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from daisy.pool import EOS, PHI_DIM


class _Chunk:
    __slots__ = ("cid", "toks", "offs", "phi", "doc", "start", "length", "order", "pos")

    def __init__(self, cid, toks, offs, phi, doc, start, length, order):
        self.cid, self.toks, self.offs, self.phi = cid, toks, offs, phi
        self.doc, self.start, self.length, self.order = doc, start, length, order
        self.pos = 0

    def left(self):
        return len(self.order) - self.pos


class DocStream:
    def __init__(self, pool, rank, world, seed=1234, open_chunks=16, exclude=None, prefetch=4, io_threads=2,
                 chunk_subset=None, include=None):
        self.pool, self.rank, self.world, self.seed = pool, rank, world, int(seed)
        self.K, self.prefetch = int(open_chunks), int(prefetch)
        self.exclude = exclude or {}             # dataset index -> sorted int64 array of excluded global rows
        self.include = include                   # None (every document) or dataset index -> sorted int64 global rows
        if chunk_subset is None and include is not None:
            chunk_subset = self.chunks_with_rows(pool, include)
        self.chunk_ids = np.arange(len(pool.chunks)) if chunk_subset is None else np.asarray(chunk_subset)
        self.rng = np.random.default_rng([self.seed, rank, 17])
        self.epoch, self.next_idx = 0, 0
        self.open = []
        self._io = ThreadPoolExecutor(io_threads, thread_name_prefix="daisy-io")
        self._futures = {}
        self._lock = threading.Lock()
        self._list = self._rank_list(0)
        self.stats = {"chunks_opened": 0, "items": 0, "excluded_items": 0, "io_wait_s": 0.0, "passes": 0}

    @staticmethod
    def chunks_with_rows(pool, rows):
        """Chunks holding at least one of `rows` (dataset index -> sorted int64 global rows)."""
        keep = []
        for c in range(len(pool.chunks)):
            di, r0, r1 = pool.chunk_rows(c)
            r = rows.get(di)
            if r is not None and np.searchsorted(r, r1) > np.searchsorted(r, r0):
                keep.append(c)
        return np.array(keep, dtype=np.int64)

    # ------------------------------------------------------------------ chunk order
    def _rank_list(self, epoch):
        perm = np.random.default_rng([self.seed, 104729, epoch]).permutation(len(self.chunk_ids))
        return self.chunk_ids[perm][self.rank::self.world]

    def upcoming(self, n):
        out, e, i, lst = [], self.epoch, self.next_idx, self._list
        while len(out) < n:
            if i >= len(lst):
                e, i, lst = e + 1, 0, self._rank_list(e + 1)
            out.append(int(lst[i]))
            i += 1
        return out

    # ------------------------------------------------------------------ loading
    def _load(self, cid):
        toks, offs = self.pool.load_tokens(cid)
        phi = self.pool.load_phi(cid)
        doc, start, length = self.pool.items_of(offs)
        return toks, offs, phi, doc, start, length

    def _want(self):
        for cid in self.upcoming(self.prefetch):
            if cid not in self._futures:
                self._futures[cid] = self._io.submit(self._load, cid)

    def _open_chunk(self, cid, pos=0):
        import time
        fut = self._futures.pop(cid, None)
        t = time.perf_counter()
        data = fut.result() if fut is not None else self._load(cid)
        self.stats["io_wait_s"] += time.perf_counter() - t
        toks, offs, phi, doc, start, length = data
        di, r0, _ = self.pool.chunk_rows(cid)
        order = np.random.default_rng([self.seed, 7, int(cid), self.epoch]).permutation(len(doc))
        ex = self.exclude.get(di)
        if ex is not None and len(ex):
            rows = r0 + doc[order].astype(np.int64)
            keep = ~np.isin(rows, ex)
            self.stats["excluded_items"] += int((~keep).sum())
            order = order[keep]
        if self.include is not None:
            inc = self.include.get(di)
            if inc is not None:                  # this chunk's slice of the sorted list (cheap; same membership)
                inc = inc[np.searchsorted(inc, r0): np.searchsorted(inc, r0 + int(doc[-1]) + 1 if len(doc) else r0)]
            keep = (np.isin(r0 + doc[order].astype(np.int64), inc) if inc is not None
                    else np.zeros(len(order), dtype=bool))
            self.stats["not_included_items"] = self.stats.get("not_included_items", 0) + int((~keep).sum())
            order = order[keep]
        ch = _Chunk(int(cid), toks, offs, phi, doc, start, length, order)
        ch.pos = int(pos)
        self.stats["chunks_opened"] += 1
        return ch

    def _fill(self):
        while len(self.open) < self.K:
            if self.next_idx >= len(self._list):
                if self.open:                     # finish this pass's open chunks before the next pass starts
                    break
                self.epoch += 1
                self.stats["passes"] = self.epoch
                self._list, self.next_idx = self._rank_list(self.epoch), 0
                print(f"[daisy-stream] rank {self.rank}: chunk list used up, pass {self.epoch} starts", flush=True)
            cid = int(self._list[self.next_idx])
            self.next_idx += 1
            self.open.append(self._open_chunk(cid))
        self._want()

    # ------------------------------------------------------------------ items
    def next_item(self):
        """-> (chunk, index into the chunk's item arrays)."""
        while True:
            if len(self.open) < self.K:
                self._fill()
            left = np.array([c.left() for c in self.open], dtype=np.float64)
            if left.sum() <= 0:
                self.open = [c for c in self.open if c.left() > 0]
                continue
            j = int(np.searchsorted(np.cumsum(left), self.rng.random() * left.sum(), side="right"))
            j = min(j, len(self.open) - 1)
            ch = self.open[j]
            if ch.left() <= 0:
                continue
            it = int(ch.order[ch.pos])
            ch.pos += 1
            if ch.left() == 0:
                self.open.pop(j)
            self.stats["items"] += 1
            return ch, it

    @staticmethod
    def item_tokens(ch, it):
        d, s, n = int(ch.doc[it]), int(ch.start[it]), int(ch.length[it])
        o = int(ch.offs[d])
        return ch.toks[o + s: o + s + n]

    def item_key(self, ch, it):
        """int64 key: dataset index (16 bits) | global row (40 bits) | piece index (8 bits)."""
        di, r0, _ = self.pool.chunk_rows(ch.cid)
        piece = min(int(ch.start[it]) // self.pool.cap, 255)
        return (di << 48) | ((r0 + int(ch.doc[it])) << 8) | piece

    # ------------------------------------------------------------------ checkpoint
    def state_dict(self):
        return {"epoch": self.epoch, "next_idx": self.next_idx, "rng": self.rng.bit_generator.state,
                "open": [[c.cid, c.pos] for c in self.open], "stats": dict(self.stats)}

    def load_state_dict(self, st):
        self.epoch, self.next_idx = int(st["epoch"]), int(st["next_idx"])
        self._list = self._rank_list(self.epoch)
        self.rng.bit_generator.state = st["rng"]
        self.open = [self._open_chunk(int(c), int(p)) for c, p in st["open"]]
        self.stats.update(st.get("stats", {}))
        self._want()


class SelectingStream:
    """Megatron data iterator: one call = one micro-batch dict."""

    def __init__(self, docs, mbs, seq, mult, seed, rank, mask_token_ids=(), goldfish=None):
        if mult < 1:
            raise ValueError("the window factor lambda must be >= 1")
        self.docs, self.mbs, self.seq, self.mult = docs, int(mbs), int(seq), float(mult)
        self.rng = np.random.default_rng([int(seed), rank, 7919])
        self.mask_ids = tuple(int(t) for t in mask_token_ids)
        self.goldfish = goldfish                  # None or dict(k, h, token_id, exemption_ids, vocab_size)
        self.w = None
        self.stats = {"microbatches": 0, "candidates": 0, "chosen": 0, "selected_tokens": 0, "random_tokens": 0,
                      "window_tokens": 0}

    def set_weights(self, w):
        self.w = None if w is None else np.asarray(w, dtype=np.float32)

    def __iter__(self):
        return self

    def __next__(self):
        return self.next_microbatch()

    # ------------------------------------------------------------------ plan
    def _draw_window(self, need):
        cands, tok = [], 0
        while tok < self.mult * need:
            ch, it = self.docs.next_item()
            cands.append((ch, it))
            tok += int(ch.length[it])
        return cands

    def plan(self):
        need = self.mbs * (self.seq + 1)
        cands = self._draw_window(need)
        lens = np.array([int(ch.length[it]) for ch, it in cands], dtype=np.int64)
        order = self.rng.permutation(len(cands))      # drawn every micro-batch so the generator advances identically
        chosen, flags, have = [], [], 0
        if self.w is None or self.mult <= 1:
            for i in order:
                if have >= need:
                    break
                chosen.append(int(i)); flags.append(1); have += int(lens[i])
        else:
            phi = np.stack([ch.phi[int(ch.doc[it])] for ch, it in cands]).astype(np.float32)
            s = phi @ self.w[:-1] + self.w[-1]
            for i in np.argsort(-s, kind="stable"):
                if have >= need:
                    break
                chosen.append(int(i)); flags.append(0); have += int(lens[i])
        while have < need:                             # rare: the window ran short
            ch, it = self.docs.next_item()
            cands.append((ch, it)); lens = np.append(lens, int(ch.length[it]))
            chosen.append(len(cands) - 1); flags.append(1); have += int(lens[-1])
        takes, acc = [], 0
        for i in chosen:
            take = int(min(lens[i], need - acc)); takes.append(take); acc += take
        pack = self.rng.permutation(len(chosen))
        segs = [(cands[chosen[j]], takes[j], flags[j]) for j in pack if takes[j] > 0]
        st = self.stats
        st["microbatches"] += 1
        st["candidates"] += len(cands)
        st["window_tokens"] += int(lens.sum())
        st["chosen"] += len(segs)
        st["random_tokens"] += int(sum(t for _, t, f in segs if f))
        st["selected_tokens"] += int(sum(t for _, t, f in segs if not f))
        return segs

    # ------------------------------------------------------------------ pack
    def build(self, segs):
        S, B = self.seq, self.mbs
        need = B * (S + 1)
        buf = np.empty(need, dtype=np.int64)
        slot = np.empty(need, dtype=np.int32)
        ends_eos = np.zeros(len(segs), dtype=bool)
        phi = np.empty((len(segs), PHI_DIM), dtype=np.float16)
        keys = np.empty(len(segs), dtype=np.int64)
        p = 0
        for k, ((ch, it), take, _) in enumerate(segs):
            t = DocStream.item_tokens(ch, it)[:take]
            buf[p:p + take] = t
            slot[p:p + take] = k
            ends_eos[k] = take > 0 and int(t[-1]) == EOS
            phi[k] = ch.phi[int(ch.doc[it])]
            keys[k] = self.docs.item_key(ch, it)
            p += take
        assert p == need, (p, need)
        rows, srow = buf.reshape(B, S + 1), slot.reshape(B, S + 1)
        tokens = torch.from_numpy(rows[:, :-1].copy())
        labels = torch.from_numpy(rows[:, 1:].copy())
        tslot = srow[:, :-1]
        loss_mask = torch.ones(B, S, dtype=torch.float32)
        # a piece of a longer document that ends inside the row: its last position would predict an unrelated token
        cross = (srow[:, :-1] != srow[:, 1:]) & ~ends_eos[srow[:, :-1]]
        loss_mask[torch.from_numpy(cross)] = 0.0
        for tid in self.mask_ids:
            loss_mask[labels == tid] = 0.0
        if self.goldfish is not None:
            from megatron.core.datasets.goldfish import apply_goldfish, get_exemption_lut, get_hash_table
            g = self.goldfish
            lut = (get_exemption_lut(g["exemption_ids"], g["vocab_size"], device=labels.device)
                   if g.get("exemption_ids") else None)
            for r in range(B):
                gl = apply_goldfish(labels[r], goldfish_token_id=g["token_id"], k=g["k"],
                                    goldfish_hash_table=get_hash_table(labels.device), goldfish_context_width=g["h"],
                                    exemption_lut=lut)
                loss_mask[r][gl == g["token_id"]] = 0.0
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
        return {
            "tokens": tokens, "labels": labels, "loss_mask": loss_mask, "position_ids": position_ids,
            "cu_seqlens": cu, "max_seqlen": max_seqlen,
            "daisy_slot": torch.from_numpy(tslot.reshape(-1).copy()),       # (MBS*seq,) item slot per input position
            "daisy_phi": torch.from_numpy(phi), "daisy_key": torch.from_numpy(keys),
            "daisy_random": torch.tensor([f for _, _, f in segs], dtype=torch.int8),
        }

    def next_microbatch(self):
        return self.build(self.plan())

    # ------------------------------------------------------------------ checkpoint
    def _tranche_config(self):
        identity = getattr(self.docs.pool, "identity", None)
        if identity is not None:
            return (identity, self.docs.world, self.docs.seed, self.docs.K, self.mbs, self.seq, self.mult)

    def state_dict(self):
        return {"tranche": self._tranche_config(), "docs": self.docs.state_dict(), "rng": self.rng.bit_generator.state,
                "w": None if self.w is None else self.w.tolist(), "stats": dict(self.stats)}

    def load_state_dict(self, st):
        if st.get("tranche") != self._tranche_config():
            raise ValueError("DAiSY tranche or sampler configuration changed since checkpoint")
        self.docs.load_state_dict(st["docs"])
        self.rng.bit_generator.state = st["rng"]
        self.w = None if st["w"] is None else np.asarray(st["w"], dtype=np.float32)
        self.stats.update(st.get("stats", {}))
