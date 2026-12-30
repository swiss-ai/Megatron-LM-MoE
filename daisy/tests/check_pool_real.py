"""Checks of daisy/pool.py and daisy/stream.py against the real datastore (compute node; small datasets only).

    python daisy/tests/check_pool_real.py OUTDIR [dataset ...]
Builds a manifest for the given datasets, then for a few chunks: tokens framed by BOS/EOS and lengths equal to
stored_tokens; phi rows equal to a direct read of the mmbert view at the same global rows (also across file and
row-group boundaries); a few micro-batches from the selecting stream.
"""

import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from daisy.pool import MMBERT_VIEW, TOKENS_VIEW, Pool, build_manifest   # noqa: E402
from daisy.stream import DocStream, SelectingStream                     # noqa: E402

ROOT = "/capstor/store/cscs/swissai/infra01/datasets/datastore-apertus-sample-200B"
out = sys.argv[1]
names = sys.argv[2:] or ["finemath@v2", "coderforge@v2", "biocollection@v2"]
os.makedirs(out, exist_ok=True)
t = time.time()
m = build_manifest(ROOT, datasets=names)
mp = os.path.join(out, "manifest_check.json")
json.dump(m, open(mp, "w"))
print(f"manifest {time.time() - t:.1f}s: {[d['name'] for d in m['datasets']]} skipped {m['skipped']}")
pool = Pool(mp, cap=4096)
print("chunks", len(pool.chunks), "per dataset", np.bincount(pool.chunks[:, 0]).tolist())


def direct_phi(di, rows):
    """mmbert rows by global index, read file by file without the pool's addressing."""
    d = pool.ds[di]
    vd = os.path.join(ROOT, d["name"], MMBERT_VIEW)
    starts = np.concatenate([[0], np.cumsum(d["mmbert"]["rows"])])
    outp = []
    for r in rows:
        fi = int(np.searchsorted(starts, r, side="right") - 1)
        tab = pq.read_table(os.path.join(vd, d["mmbert"]["files"][fi]), columns=["embeddings"])
        outp.append(np.asarray(tab.column(0)[int(r - starts[fi])].as_py(), np.float32))
    return np.stack(outp)


def direct_tokens(di, r):
    d = pool.ds[di]
    vd = os.path.join(ROOT, d["name"], TOKENS_VIEW)
    starts = np.concatenate([[0], np.cumsum(d["tokens"]["rows"])])
    fi = int(np.searchsorted(starts, r, side="right") - 1)
    tab = pq.read_table(os.path.join(vd, d["tokens"]["files"][fi]), columns=["tokens", "stored_tokens"])
    b = tab.column(0)[int(r - starts[fi])].as_py()
    return np.frombuffer(b, np.uint32), int(tab.column(1)[int(r - starts[fi])].as_py())


rng = np.random.default_rng(0)
for c in rng.choice(len(pool.chunks), size=min(4, len(pool.chunks)), replace=False):
    t = time.time()
    toks, offs = pool.load_tokens(int(c))
    tt = time.time() - t
    t = time.time()
    phi = pool.load_phi(int(c), standardize=False)
    tp = time.time() - t
    di, r0, r1 = pool.chunk_rows(int(c))
    lens = np.diff(offs)
    assert len(lens) == r1 - r0 == len(phi), (len(lens), r1 - r0, len(phi))
    firsts = toks[offs[:-1][lens > 0]]
    lasts = toks[offs[1:][lens > 0] - 1]
    print(f"chunk {c} ({pool.names[di]} rows {r0}-{r1}): tokens {len(toks)} in {tt:.2f}s, phi {phi.shape} in {tp:.2f}s; "
          f"BOS share {np.mean(firsts == 1):.4f}, EOS share {np.mean(lasts == 2):.4f}")
    pick = rng.choice(r1 - r0, size=3, replace=False)
    pick = np.unique(np.concatenate([pick, [0, r1 - r0 - 1]]))
    dp = direct_phi(di, r0 + pick)
    err = np.abs(dp - phi[pick].astype(np.float32)).max()
    assert err < 1e-2 * max(1.0, np.abs(dp).max()), err
    for i in pick[:2]:
        dt, st = direct_tokens(di, r0 + int(i))
        assert np.array_equal(dt, toks[offs[i]:offs[i + 1]]) and st == len(dt), (i, st, len(dt))
    print(f"   phi and tokens match direct reads at rows {pick.tolist()} (max |dphi| {err:.2e})")
    doc, start, length = pool.items_of(offs)
    assert int(length.sum()) == len(toks) and length.max() <= pool.cap
print("stream:")
docs = DocStream(pool, rank=0, world=1, seed=1, open_chunks=4, prefetch=2)
s = SelectingStream(docs, mbs=2, seq=4096, mult=4, seed=1, rank=0, mask_token_ids=(10, 11))
t = time.time()
for k in range(5):
    b = s.next_microbatch()
print(f"5 micro-batches in {time.time() - t:.1f}s; keys {b['daisy_key'][:3].tolist()} max_seqlen {b['max_seqlen'].tolist()}"
      f" loss share {float(b['loss_mask'].mean()):.4f}; stream stats {s.stats}; docs stats {docs.stats}")
print("ALL CHECKS PASSED")
