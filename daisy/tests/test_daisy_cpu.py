"""CPU tests of the DAiSY pieces that do not need Megatron or the datastore.

    cd <repo> && python -m pytest -q daisy/tests/test_daisy_cpu.py
"""

import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from daisy.gates import LabelGates                      # noqa: E402
from daisy.ridge import RunningRidge, rank_transform     # noqa: E402
from daisy.stream import DocStream, SelectingStream      # noqa: E402
from daisy.pool import PHI_DIM                           # noqa: E402
from daisy.targets import pack_docs, rows_to_batch       # noqa: E402


# --------------------------------------------------------------------------- label gates
class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, 3 * d, bias=False)
        self.fc2 = nn.Linear(3 * d, d, bias=False)

    def forward(self, x):
        return x + self.fc2(torch.tanh(self.fc1(x)))


class _Decoder(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.layers = nn.ModuleList([_Block(d) for _ in range(n)])


class _Toy(nn.Module):
    """Token-wise model (no mixing across positions, so documents are independent as with document masking)."""

    def __init__(self, d=8, n=2, vocab=11):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.decoder = _Decoder(d, n)
        self.out = nn.Linear(d, vocab, bias=False)

    def forward(self, tok):
        h = self.emb(tok)
        for b in self.decoder.layers:
            h = b(h)
        return self.out(h)


def test_gates_match_autograd():
    torch.manual_seed(0)
    m = _Toy().double()
    gates = LabelGates(m, ref_dtype=torch.float64)
    assert len(gates.layers) == 4
    refs = {n: torch.randn_like(w) for n, w in gates.weights().items()}
    gates.set_refs(refs)
    T = 30
    tok = torch.randint(0, 11, (T,))
    tgt = torch.randint(0, 11, (T,))
    doc = torch.tensor([0] * 7 + [1] * 13 + [2] * 10)
    sink = gates.open(T, "cpu")
    logits = m(tok)
    gates.close()
    loss = nn.functional.cross_entropy(logits, tgt, reduction="sum")
    loss.backward()
    lab = torch.zeros(3, dtype=torch.float64).index_add_(0, doc, sink.acc.double())
    # explicit: per-document gradient dotted with the references
    for d in range(3):
        m.zero_grad()
        sel = doc == d
        l2 = nn.functional.cross_entropy(m(tok)[sel], tgt[sel], reduction="sum")
        g = torch.autograd.grad(l2, list(gates.weights().values()))
        ref = sum(float((gi * refs[n]).sum()) for gi, n in zip(g, gates.weights()))
        assert abs(ref - float(lab[d])) < 1e-6 * max(1.0, abs(ref)), (d, ref, float(lab[d]))


def test_gates_do_not_change_gradients():
    torch.manual_seed(1)
    m = _Toy()
    tok = torch.randint(0, 11, (20,))
    tgt = torch.randint(0, 11, (20,))
    nn.functional.cross_entropy(m(tok), tgt).backward()
    g0 = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    gates = LabelGates(m)
    gates.set_refs({n: torch.randn_like(w) for n, w in gates.weights().items()})
    gates.open(20, "cpu")
    out = m(tok)
    gates.close()
    nn.functional.cross_entropy(out, tgt).backward()
    for a, b in zip(g0, [p.grad for p in m.parameters()]):
        assert torch.equal(a, b)


# --------------------------------------------------------------------------- MoE routers and routed experts
# A one-rank stand-in for Megatron's MoE layer (router -> latent projection -> dispatcher permute -> grouped experts ->
# combine -> latent projection), with the attribute names LabelGates(moe=True) looks for.
class _FakeGroupedLinear(nn.Module):
    def __init__(self, n, din, dout):
        super().__init__()
        self.num_gemms, self.in_features = n, din
        for i in range(n):
            setattr(self, f"weight{i}", nn.Parameter(0.3 * torch.randn(dout, din)))

    def forward(self, x, m_splits):
        outs, off = [], 0
        for i, m in enumerate(m_splits):
            outs.append(x[off:off + m] @ getattr(self, f"weight{i}").T)
            off += m
        return torch.cat(outs), None


class _FakeExperts(nn.Module):
    def __init__(self, n, d, f):
        super().__init__()
        self.linear_fc1 = _FakeGroupedLinear(n, d, 2 * f)
        self.linear_fc2 = _FakeGroupedLinear(n, f, d)

    def forward(self, x, tokens_per_expert, probs):
        tpe = tokens_per_expert.tolist()
        h, _ = self.linear_fc1(x, tpe)
        a, b = h.chunk(2, dim=-1)
        y, _ = self.linear_fc2(torch.tanh(a) * b * probs[:, None], tpe)
        return y, None


class _FakeRouter(nn.Module):
    def __init__(self, n, d, k):
        super().__init__()
        self.weight = nn.Parameter(0.5 * torch.randn(n, d))
        self.k = k

    def gating(self, x):
        return x.reshape(-1, x.shape[-1]) @ self.weight.T

    def forward(self, x):
        scores = torch.sigmoid(self.gating(x))
        top = scores.topk(self.k, dim=-1).indices
        rmap = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, top, True)
        return scores * rmap, rmap


class _FakeDispatcher:
    """Permute (token, expert) copies into expert order and back; the combine allocates from the recorded shapes."""

    def __init__(self, n):
        self.n = n

    def dispatch_preprocess(self, h, routing_map, probs):
        self.hidden_shape = h.shape
        h2 = h.reshape(-1, h.shape[-1])
        self.hidden_shape_before_permute = h2.shape
        e_idx, t_idx = routing_map.T.nonzero(as_tuple=True)          # expert-major, as Megatron's permute
        self.perm, self.tpe = t_idx, torch.bincount(e_idx, minlength=self.n)
        return h2[t_idx], probs[t_idx, e_idx]

    def combine(self, y):
        out = y.new_zeros(self.hidden_shape_before_permute[0], y.shape[-1]).index_add(0, self.perm, y)
        return out.reshape(*self.hidden_shape[:-1], -1)


class _FakeMoE(nn.Module):
    def __init__(self, d, n_exp=4, k=2, latent=6, f=5):
        super().__init__()
        self.router = _FakeRouter(n_exp, d, k)
        self.fc1_latent_proj = nn.Linear(d, latent, bias=False)
        self.fc2_latent_proj = nn.Linear(latent, d, bias=False)
        self.experts = _FakeExperts(n_exp, latent, f)
        self.token_dispatcher = _FakeDispatcher(n_exp)

    def forward(self, x):
        probs, rmap = self.router(x)
        h = self.fc1_latent_proj(x)
        hp, pp = self.token_dispatcher.dispatch_preprocess(h, rmap, probs)
        y, _ = self.experts(hp, self.token_dispatcher.tpe, pp)
        return x + self.fc2_latent_proj(self.token_dispatcher.combine(y))


class _MoEToy(_Toy):
    def __init__(self, d=8, vocab=11):
        super().__init__(d=d, n=1, vocab=vocab)
        self.decoder.layers.append(_FakeMoE(d))


def _labels_vs_explicit(m, gates, refs, T=30, seed=3):
    g = torch.Generator().manual_seed(seed)
    tok = torch.randint(0, 11, (T,), generator=g)
    tgt = torch.randint(0, 11, (T,), generator=g)
    doc = torch.tensor([0] * 7 + [1] * 13 + [2] * 10)
    sink = gates.open(T, "cpu")
    logits = m(tok)
    gates.close()
    nn.functional.cross_entropy(logits, tgt, reduction="sum").backward()
    lab = torch.zeros(3, dtype=torch.float64).index_add_(0, doc, sink.acc.double())
    expl = []
    for d in range(3):
        sel = doc == d
        l2 = nn.functional.cross_entropy(m(tok)[sel], tgt[sel], reduction="sum")
        gr = torch.autograd.grad(l2, list(gates.weights().values()))
        expl.append(sum(float((gi * refs[n]).sum()) for gi, n in zip(gr, gates.weights())))
    return lab, torch.tensor(expl, dtype=torch.float64)


def test_moe_gates_cover_router_and_experts():
    torch.manual_seed(0)
    m = _MoEToy().double()
    dense_only = LabelGates(m, ref_dtype=torch.float64)
    names = {n for n, _, _ in dense_only.skipped}
    assert any("router.weight" in n for n in names) and any("linear_fc1.weight0" in n for n in names)
    dense_only.remove()
    gates = LabelGates(m, ref_dtype=torch.float64, moe=True)
    assert not gates.skipped, gates.skipped
    assert len(gates.router_keys) == 1 and len(gates.weights()) == len(gates.layers) + 1 + 2 * 4


def test_moe_gates_match_autograd():
    torch.manual_seed(0)
    m = _MoEToy().double()
    gates = LabelGates(m, ref_dtype=torch.float64, moe=True)
    refs = {n: torch.randn_like(w) for n, w in gates.weights().items()}
    gates.set_refs(refs)
    lab, expl = _labels_vs_explicit(m, gates, refs)
    assert torch.allclose(lab, expl, rtol=1e-6, atol=1e-6), (lab, expl)
    # the router and expert terms are a real part of the label: with only them referenced, labels are nonzero
    moe_only = {n: (r if ("router" in n or "experts" in n) else torch.zeros_like(r)) for n, r in refs.items()}
    gates.set_refs(moe_only)
    lab2, expl2 = _labels_vs_explicit(m, gates, moe_only)
    assert torch.allclose(lab2, expl2, rtol=1e-6, atol=1e-6) and lab2.abs().min() > 1e-6, (lab2, expl2)


def test_moe_gates_do_not_change_values_or_gradients():
    torch.manual_seed(1)
    m = _MoEToy()
    tok = torch.randint(0, 11, (20,))
    tgt = torch.randint(0, 11, (20,))
    out0 = m(tok)
    nn.functional.cross_entropy(out0, tgt).backward()
    g0 = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    gates = LabelGates(m, moe=True)
    gates.set_refs({n: torch.randn_like(w) for n, w in gates.weights().items()})
    gates.open(20, "cpu")
    out1 = m(tok)
    gates.close()
    assert torch.equal(out0, out1)
    nn.functional.cross_entropy(out1, tgt).backward()
    for a, b in zip(g0, [p.grad for p in m.parameters()]):
        assert torch.equal(a, b)
    # a closed sink: no extra columns, the dispatcher sees the latent width
    out2 = m(tok)
    assert torch.equal(out0, out2) and m.decoder.layers[1].token_dispatcher.hidden_shape[-1] == 6
    gates.remove()
    assert "gating" not in m.decoder.layers[1].router.__dict__


# --------------------------------------------------------------------------- ridge
def test_ridge_recovers_linear_ranks():
    torch.manual_seed(0)
    d = 16
    w = torch.randn(d)
    r = RunningRidge(d, "cpu", lam=1e-4, decay=1.0)
    for _ in range(20):
        phi = torch.randn(256, d)
        r.add(phi, rank_transform(phi @ w))
    r.solve()
    phi = torch.randn(1000, d)
    s = r.score(phi)
    c = np.corrcoef(s.numpy(), (phi @ w).numpy())[0, 1]
    assert c > 0.95, c


# --------------------------------------------------------------------------- stream
class _FakePool:
    """Pool stand-in: n_chunks chunks of docs with random lengths; tokens = (chunk*1000 + doc) per position, BOS/EOS
    at the ends; phi = one-hot-ish per chunk."""

    def __init__(self, n_chunks=12, docs=40, cap=64, seed=0):
        rng = np.random.default_rng(seed)
        self.cap = cap
        self.chunks = np.array([[c % 3, c * docs, docs, 0] for c in range(n_chunks)], dtype=np.int64)
        self.lens = [rng.integers(3, 150, size=docs) for _ in range(n_chunks)]
        self.names = ["a", "b", "c"]

    def chunk_rows(self, c):
        di, r0, n, _ = (int(x) for x in self.chunks[c])
        return di, r0, r0 + n

    def load_tokens(self, c):
        lens = self.lens[c]
        parts = []
        for d, L in enumerate(lens):
            t = np.full(L, 10 + c * 1000 + d, dtype=np.uint32)
            t[0], t[-1] = 1, 2
            parts.append(t)
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        return np.concatenate(parts), offs

    def load_phi(self, c):
        phi = np.zeros((len(self.lens[c]), PHI_DIM), np.float16)
        phi[:, c] = 1
        phi[:, 100 + np.arange(len(self.lens[c])) % 50] = 0.5
        return phi

    def items_of(self, offs):
        from daisy.pool import Pool
        return Pool.items_of(self, offs)


def _drain(stream, n):
    return [stream.next_microbatch() for _ in range(n)]


def test_stream_uniform_covers_pass_once():
    pool = _FakePool()
    docs = DocStream(pool, rank=0, world=1, seed=3, open_chunks=4, prefetch=2)
    total_items = sum(len(pool.items_of(np.concatenate([[0], np.cumsum(l)]))[0]) for l in pool.lens)
    seen = []
    for _ in range(total_items):
        ch, it = docs.next_item()
        seen.append((ch.cid, int(ch.doc[it]), int(ch.start[it])))
    assert len(set(seen)) == total_items           # every item exactly once in pass 0
    assert docs.epoch == 0


def test_stream_exclusion_keeps_order_of_others():
    pool = _FakePool()
    a = DocStream(pool, 0, 1, seed=5, open_chunks=3)
    b = DocStream(pool, 0, 1, seed=5, open_chunks=3, exclude={0: np.array([0, 1, 2], np.int64)})
    sa = [(c.cid, int(c.doc[i])) for c, i in (a.next_item() for _ in range(200))]
    sb = [(c.cid, int(c.doc[i])) for c, i in (b.next_item() for _ in range(200))]
    ex = {(0, 0), (0, 1), (0, 2)}
    assert not any(x in ex for x in sb)
    # within each chunk, b's order is a's order without the excluded docs
    for cid in {c for c, _ in sb}:
        oa = [d for c, d in sa if c == cid and (c, d) not in ex]
        ob = [d for c, d in sb if c == cid]
        n = min(len(oa), len(ob))
        assert oa[:n] == ob[:n]


def test_stream_include_only_listed_docs():
    pool = _FakePool()                     # chunk c: dataset c % 3, global rows c*40 .. c*40+39
    inc = {0: np.array([0, 5, 7, 125], np.int64), 2: np.array([83, 239], np.int64)}
    ex = {0: np.array([7], np.int64)}
    s = DocStream(pool, 0, 1, seed=5, open_chunks=3, include=inc, exclude=ex)
    assert sorted(s.chunk_ids.tolist()) == [0, 2, 3, 5]          # chunks without an included row are never read
    want = {(0, 0), (0, 5), (3, 5), (2, 3), (5, 39)}               # (chunk, doc in chunk); row 7 is excluded
    n_items = sum(len(np.flatnonzero(pool.items_of(np.concatenate([[0], np.cumsum(pool.lens[c])]))[0] == d))
                  for c, d in want)
    got = [(c.cid, int(c.doc[i]), int(c.start[i])) for c, i in (s.next_item() for _ in range(n_items))]
    assert {(c, d) for c, d, _ in got} == want and len(set(got)) == n_items and s.epoch == 0
    nxt = [(c.cid, int(c.doc[i]), int(c.start[i])) for c, i in (s.next_item() for _ in range(n_items))]
    assert set(nxt) == set(got) and s.epoch == 1                  # pass 2: the same items again
    # stop / resume mid-pass gives the same continuation
    r1 = DocStream(pool, 0, 1, seed=5, open_chunks=3, include=inc, exclude=ex)
    for _ in range(n_items + 3):
        r1.next_item()
    r2 = DocStream(pool, 0, 1, seed=5, open_chunks=3, include=inc, exclude=ex)
    r2.load_state_dict(r1.state_dict())
    k1 = [(c.cid, int(c.doc[i]), int(c.start[i])) for c, i in (r1.next_item() for _ in range(2 * n_items))]
    k2 = [(c.cid, int(c.doc[i]), int(c.start[i])) for c, i in (r2.next_item() for _ in range(2 * n_items))]
    assert k1 == k2
    # within a chunk, the included docs keep the unfiltered stream's order
    a = DocStream(pool, 0, 1, seed=5, open_chunks=12)
    sa = [(c.cid, int(c.doc[i])) for c, i in (a.next_item() for _ in range(2000))]
    b = DocStream(pool, 0, 1, seed=5, open_chunks=3, include={0: np.arange(0, 40, 2, dtype=np.int64)})
    sb = [(c.cid, int(c.doc[i])) for c, i in (b.next_item() for _ in range(30))]
    oa = [d for c, d in sa if c == 0 and d % 2 == 0]
    ob = [d for c, d in sb if c == 0]
    assert ob and oa[:len(ob)] == ob


def test_microbatch_layout_and_resume():
    pool = _FakePool()
    s = SelectingStream(DocStream(pool, 0, 1, seed=1, open_chunks=4), mbs=2, seq=32, mult=4, seed=1, rank=0,
                        mask_token_ids=(10,))
    w = np.zeros(PHI_DIM + 1, np.float32)
    w[3] = 1.0                                     # prefer chunk 3
    s.set_weights(w)
    mbs = _drain(s, 3)
    b = mbs[-1]
    assert b["tokens"].shape == (2, 32) and b["cu_seqlens"].shape == (2, 33)
    # position ids restart at every segment start; cu_seqlens end at seq
    for r in range(2):
        cu = b["cu_seqlens"][r]
        k = int((cu < 32).sum())
        starts = cu[:k]
        assert int(cu[k]) == 32
        for st in starts.tolist():
            assert int(b["position_ids"][r, st]) == 0
    # resume: state after 3 micro-batches reproduces the next 2
    st = s.state_dict()
    nxt = _drain(s, 2)
    s2 = SelectingStream(DocStream(pool, 0, 1, seed=1, open_chunks=4), mbs=2, seq=32, mult=4, seed=1, rank=0,
                         mask_token_ids=(10,))
    s2.load_state_dict(st)
    nxt2 = _drain(s2, 2)
    for x, y in zip(nxt, nxt2):
        assert torch.equal(x["tokens"], y["tokens"]) and torch.equal(x["loss_mask"], y["loss_mask"])


def test_selection_prefers_scored_chunk():
    pool = _FakePool(n_chunks=8)
    s = SelectingStream(DocStream(pool, 0, 1, seed=2, open_chunks=8), mbs=1, seq=64, mult=8, seed=2, rank=0)
    w = np.zeros(PHI_DIM + 1, np.float32)
    w[5] = 10.0
    s.set_weights(w)
    share = []
    for _ in range(5):
        b = s.next_microbatch()
        chunk_of = ((b["daisy_key"] >> 8) & ((1 << 40) - 1)) // 40      # global row // docs per chunk
        slot = b["daisy_slot"].numpy()
        share.append(np.mean(chunk_of.numpy()[slot] == 5))
    assert np.mean(share) > 0.5, share


def test_pack_docs_rows():
    docs = [np.arange(1, 1 + n, dtype=np.uint32) for n in (5, 9, 3, 20)]
    rows, slot = pack_docs(docs, seq=7, max_tokens=None, seed=0, whole_rows=False)
    assert rows.shape[1] == 8
    batch, tslot = rows_to_batch(rows, slot)
    assert batch["loss_mask"].shape == (rows.shape[0], 7)
    # no loss across document boundaries or on padding
    lm = batch["loss_mask"].numpy()
    assert np.all(lm[(slot[:, :-1] != slot[:, 1:])] == 0)


# --------------------------------------------------------------------------- copy detection
def test_token_hash_finds_exact_copies_only():
    from daisy.tools.build_pool import token_hash
    rng = np.random.default_rng(0)
    docs = [rng.integers(0, 200064, size=n).astype(np.uint32) for n in (5, 700, 70000, 1, 0, 33)]
    docs.append(docs[1].copy())                      # exact copy
    d2 = docs[1].copy(); d2[17] += 1; docs.append(d2)  # one token differs
    docs.append(docs[1][:-1].copy())                 # prefix
    offs = np.concatenate([[0], np.cumsum([len(d) for d in docs])]).astype(np.int64)
    h = token_hash(np.concatenate(docs), offs)
    assert h[6] == h[1]
    assert len({int(x) for i, x in enumerate(h) if i != 6}) == len(h) - 1
    # chunking does not change a document's hash
    h2 = token_hash(np.concatenate(docs[1:3]), np.array([0, len(docs[1]), len(docs[1]) + len(docs[2])]))
    assert h2[0] == h[1] and h2[1] == h[2]


def test_rowset_same_batch_count_on_every_rank():
    """MoE expert parallelism: every rank must run the same number of target / held-out micro-batches (each forward is
    an all-to-all); the padding rows carry no loss and every real row is used exactly once."""
    from daisy.targets import RowSet
    rng = np.random.default_rng(0)
    groups = {"a": [rng.integers(3, 1000, size=n).astype(np.uint32) for n in (100, 700, 50, 900, 300)],
              "b": [rng.integers(3, 1000, size=n).astype(np.uint32) for n in (64, 1200, 400)]}
    for world, mbs in ((3, 2), (4, 1), (5, 3), (8, 2)):
        sets = [RowSet(groups, 512, mbs, r, world, seed=0, whole_rows=False) for r in range(world)]
        counts = {len(s.batches) for s in sets}
        assert len(counts) == 1, (world, mbs, counts)
        loss_tokens = sum(int((g >= 0).sum()) for s in sets for _, g in s.batches)
        assert loss_tokens == int(sets[0].tokens_per_group.sum()), (world, mbs)


# --------------------------------------------------------------------------- target set (2026-12-13)
def test_target_groups_pool_parts_into_domains(tmp_path):
    """The target is one set: part directories are pooled, the earlier layouts' tasks (<domain>_tNN) into their domain;
    a directory holding train.bin itself is a one-domain set."""
    from daisy.targets import target_groups
    from daisy.tools.build_pool import _write_docs
    rng = np.random.default_rng(0)
    doc = lambda n: rng.integers(3, 1000, size=n).astype(np.uint32)            # noqa: E731
    old = tmp_path / "old"
    for k, ns in enumerate(((5, 9), (7,), (11, 3, 4))):
        _write_docs(str(old / f"hq_t{k:02d}"), [doc(n) for n in ns])
    g = target_groups(str(old))
    assert list(g) == ["hq"] and [len(d) for d in g["hq"]] == [5, 9, 7, 11, 3, 4]
    assert list(target_groups(str(old), ["hq_t01", ""])) == ["hq"]                  # an explicit part list
    new = tmp_path / "mix_set"
    for dom, ns in (("code", (40, 2)), ("math", (6,)), ("web", (8, 8, 8))):
        _write_docs(str(new / dom), [doc(n) for n in ns])
    g = target_groups(str(new), "".split(","))                                  # --daisy-targets '' -> every part
    assert {k: len(v) for k, v in g.items()} == {"code": 2, "math": 1, "web": 3}
    one = tmp_path / "flat"
    _write_docs(str(one), [doc(12), doc(13)])
    assert {k: len(v) for k, v in target_groups(str(one)).items()} == {"flat": 2}


def test_target_rows_read_every_token():
    """The whole set is packed (no token cap): every document token is in exactly one row of one rank."""
    from daisy.targets import RowSet
    rng = np.random.default_rng(1)
    groups = {"web": [rng.integers(3, 1000, size=n).astype(np.uint32) for n in (100, 700, 50, 900, 300)],
              "code": [rng.integers(3, 1000, size=n).astype(np.uint32) for n in (2048, 64, 1500)]}
    total = sum(len(d) for v in groups.values() for d in v)
    for world, mbs in ((1, 1), (3, 2), (8, 1)):
        sets = [RowSet(groups, 256, mbs, r, world, seed=0, whole_rows=False) for r in range(world)]
        real = 0
        for s in sets:
            for b, _ in s.batches:
                real += int((b["loss_mask"].numpy() > 0).sum())
        assert real == int(sets[0].tokens_per_group.sum())
        # loss tokens = every token after the first of each piece of a document inside one row
        rows_of = {g: -(-sum(len(d) for d in v) // 257) for g, v in groups.items()}
        assert int(sets[0].tokens_per_group.sum()) <= total - sum(len(v) for v in groups.values())
        assert int(sets[0].tokens_per_group.sum()) >= total - sum(len(v) for v in groups.values()) - sum(rows_of.values())


def test_target_gradient_is_plain_token_average(monkeypatch):
    """target_gradient's loss is the mean token loss over the whole set: each token weighs 1/N, so a domain weighs its
    share of the tokens (not 1/number-of-groups, the earlier mean over tasks)."""
    import contextlib
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")             # CPU stand-in for the GPU path
    from daisy.targets import RowSet, target_gradient

    class Toy(nn.Module):                     # per-token loss w[label]^2, Megatron's call signature
        def __init__(self, v):
            super().__init__()
            self.w = nn.Parameter(torch.linspace(0.5, 2.0, v))

        def forward(self, tokens, position_ids, attention_mask, labels=None, loss_mask=None, padding_mask=None,
                    packed_seq_params=None):
            return self.w[labels] ** 2

        def zero_grad_buffer(self):
            self.w.grad = None

        def no_sync(self):
            return contextlib.nullcontext()

    def get_batch(it):
        b = next(it)
        return b["tokens"], b["labels"], b["loss_mask"], None, b["position_ids"], None, None

    rng = np.random.default_rng(2)
    V = 50
    groups = {"web": [rng.integers(3, 20, size=n).astype(np.uint32) for n in (50, 80, 30)],      # low losses
              "code": [rng.integers(30, V, size=200).astype(np.uint32)]}                          # high losses
    rs = RowSet(groups, 512, 1, 0, 1, seed=0, whole_rows=False)      # each domain fits in one row: no row cuts
    model = Toy(V)
    grads, per_group = target_gradient([model], rs, {"w": model.w}, get_batch, None)
    labels = np.concatenate([d[1:] for v in groups.values() for d in v]).astype(np.int64)
    w = model.w.detach().double().numpy()
    want = np.mean(w[labels] ** 2)
    got = np.average([per_group[g] for g in rs.names], weights=rs.tokens_per_group)
    assert np.isclose(got, want, rtol=1e-6)
    assert not np.isclose(np.mean(list(per_group.values())), want, rtol=1e-3)   # the mean over groups differs here
    g_want = np.bincount(labels, minlength=V) * 2 * w / len(labels)
    assert np.allclose(grads["w"].double().numpy(), g_want, rtol=1e-5, atol=1e-7)


def test_take_tokens_budget():
    from daisy.tools.build_pool import take_tokens
    assert take_tokens([5, 5, 5], 0) == 3
    assert take_tokens([5, 5, 5], 5) == 1
    assert take_tokens([5, 5, 5], 6) == 2
    with pytest.raises(ValueError):
        take_tokens([5, 5], 11)
