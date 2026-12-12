"""Which documents of a set did a finished run's DocStream read? (2026-12-12, for reusing am3b-uniform as the baseline of
the three-domain (web / math / code) target: its pool excluded only exclude.npz, so it may have trained on documents
that targets_mix later drew for the new target and held-out sets.)

The stream is deterministic given its saved state (daisy/stream.py): rank r's chunks in pass e are
default_rng([seed, 104729, e]).permutation(n_chunks)[r::world]; it has opened list[:next_idx] of its current pass and
every chunk of earlier passes; an open chunk (state "open": [cid, pos]) has consumed the first pos items of its order,
default_rng([seed, 7, cid, epoch]).permutation(n_items) with the run's excluded documents removed. A document counts as
read if any of its items was consumed or sits in a chunk that was opened and closed. This is an upper bound on what the
run trained on (a uniform run, lambda = 1, trains every item it reads; items read ahead of the last step are counted).

  python daisy/tools/stream_coverage.py --prep PREP --state EXP/ckpts/daisy_state/iter_NNNNNNN --exclude PREP/exclude.npz
      [--write-clean NAME]   # also write PREP/heldout/NAME/<category>: the targets_mix held-out documents NOT read

Output: PREP/stream_coverage_<run>.json (per set and category: documents, read, unread) and, with --write-clean, the
held-out documents that were not read, in the order of heldout/mix (same files as build_pool._write_task).
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from daisy.pool import Pool  # noqa: E402
from daisy.tools.build_pool import MIX_DOMAIN, _category, _parse_counts, _write_task  # noqa: E402


def task_tokens(d):
    """token arrays of one written task / held-out directory (train.bin + train.len), in written order"""
    lens = np.load(open(os.path.join(d, "train.len"), "rb"))
    toks = np.fromfile(os.path.join(d, "train.bin"), dtype=np.uint32)
    assert len(toks) == lens.sum(), d
    offs = np.concatenate([[0], np.cumsum(lens)])
    return [toks[offs[i]:offs[i + 1]] for i in range(len(lens))]


def read_rows(pool, states, world, seed, exclude, query):
    """-> bool array: query (dataset index, global row) pairs read by the stream."""
    n = len(pool.chunks)
    cid_of = {}
    starts = {di: [] for di in range(len(pool.names))}
    for c in range(n):
        di, r0, r1 = pool.chunk_rows(c)
        starts[di].append((r0, c))
    starts = {di: (np.array([s for s, _ in v], np.int64), np.array([c for _, c in v], np.int64))
              for di, v in starts.items()}
    for d, r in query:
        s, cs = starts[int(d)]
        cid_of[(int(d), int(r))] = int(cs[np.searchsorted(s, int(r), side="right") - 1])
    closed, partial = set(), {}     # closed: chunks read to the end (in some pass); partial: open now -> (pos, pass)
    for rank, st in enumerate(states):
        ep, nxt = int(st["epoch"]), int(st["next_idx"])
        for e in range(ep):
            closed.update(int(c) for c in np.random.default_rng([seed, 104729, e]).permutation(n)[rank::world])
        cur = set(int(c) for c in np.random.default_rng([seed, 104729, ep]).permutation(n)[rank::world][:nxt])
        for c, pos in st["open"]:
            assert int(c) in cur, f"rank {rank}: open chunk {c} is not in its chunk list (rank / world / seed wrong?)"
            partial[int(c)] = (int(pos), ep)
            cur.discard(int(c))
        closed |= cur
    out = np.zeros(len(query), bool)
    need = {}
    for i, (d, r) in enumerate(query):
        c = cid_of[(int(d), int(r))]
        if c in closed:
            out[i] = True
        elif c in partial:
            need.setdefault(c, []).append(i)
    for c, idx in need.items():
        pos, ep = partial[c]
        di, r0, _ = pool.chunk_rows(c)
        _, offs = pool.load_tokens(c)
        doc, _, _ = pool.items_of(offs)
        order = np.random.default_rng([seed, 7, c, ep]).permutation(len(doc))
        ex = exclude.get(pool.names[di])
        if ex is not None and len(ex):
            order = order[~np.isin(r0 + doc[order].astype(np.int64), ex)]
        consumed = set((r0 + doc[order[:pos]].astype(np.int64)).tolist())
        for i in idx:
            out[i] = int(query[i][1]) in consumed
    return out, {"chunks_closed": len(closed), "chunks_open": len(partial), "chunks": n,
                 "open_chunks_with_query_docs": len(need)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prep", required=True)
    p.add_argument("--state", required=True, help="EXP/ckpts/daisy_state/iter_NNNNNNN (one rankNNNNN.pt per DP rank)")
    p.add_argument("--exclude", required=True, help="the run's --daisy-exclude")
    p.add_argument("--seed", type=int, default=1234, help="the run's --daisy-stream-seed")
    p.add_argument("--cap", type=int, default=8192, help="the run's item cap (--daisy-item-cap or --seq-length)")
    p.add_argument("--mix-tasks", default="web:9,code:3,math:1")
    p.add_argument("--mix-heldout", default="web:1024,code:192,math:192")
    p.add_argument("--docs-per-task", type=int, default=64)
    p.add_argument("--write-clean", default="")
    a = p.parse_args()
    import torch
    files = sorted(glob.glob(os.path.join(a.state, "rank*.pt")))
    states = [torch.load(f, weights_only=False)["stream"]["docs"] for f in files]   # SelectingStream -> DocStream
    world = len(states)
    run = a.state.rstrip("/").split("/")[-4]
    pool = Pool(os.path.join(a.prep, "manifest.json"), cap=a.cap)
    names = pool.names
    exclude = dict(np.load(a.exclude))
    chosen = np.load(os.path.join(a.prep, "chosen_docs_mix.npz"))["chosen"]
    tasks, held = _parse_counts(a.mix_tasks), _parse_counts(a.mix_heldout)
    # chosen = per domain (in --mix-tasks order): its target documents, then its held-out documents
    sets, off = [], 0
    for dom in tasks:
        nt, nh = tasks[dom] * a.docs_per_task, held.get(dom, 0)
        sets += [("target", dom)] * nt + [("heldout", dom)] * nh
        off += nt + nh
    assert off == len(chosen), (off, len(chosen))
    read, info = read_rows(pool, states, world, a.seed, exclude, chosen)
    rec = {"run": run, "state": a.state, "dp_world": world, "epochs": sorted({int(s["epoch"]) for s in states}),
           **info, "sets": {}}
    cats = [_category(names[int(d)]) for d, _ in chosen]
    for i, ((kind, dom), c) in enumerate(zip(sets, cats)):
        k = f"{kind}/{c}"
        r = rec["sets"].setdefault(k, {"docs": 0, "read": 0})
        r["docs"] += 1
        r["read"] += int(read[i])
    for r in rec["sets"].values():
        r["unread"] = r["docs"] - r["read"]
    if a.write_clean:
        off, rec["clean"] = 0, {}
        for dom in tasks:
            nt, nh = tasks[dom] * a.docs_per_task, held.get(dom, 0)
            ho = np.arange(off + nt, off + nt + nh)
            hcat = np.array([cats[j] for j in ho])
            for c in sorted(set(hcat.tolist())):
                sel = ho[hcat == c]                       # heldout/mix/<c> holds these, in this order
                toks = task_tokens(os.path.join(a.prep, "heldout", "mix", c))
                assert len(toks) == len(sel), (c, len(toks), len(sel))
                keep = [t for t, j in zip(toks, sel) if not read[j]]
                _write_task(os.path.join(a.prep, "heldout", a.write_clean, c), keep)
                rec["clean"][c] = {"docs": len(keep), "tokens": int(sum(len(t) for t in keep))}
            off += nt + nh
    assert all(MIX_DOMAIN.get(c) for c in set(cats))
    out = os.path.join(a.prep, f"stream_coverage_{run}.json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
