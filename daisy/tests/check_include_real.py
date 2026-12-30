"""The HQ-only stream (DocStream include=include_hq.npz) against the real pool (compute node, CPU):
  * every item is an included document: HQ by the targets stage's definition (targets_info.json: mfwedu >= hq_min,
    >= min_doc_tokens tokens), not excluded, and its token count equals the document's length in prep/docs;
  * the stream's rate per rank (tokens/s, chunk opens, I/O wait) against what training needs:
    GBS x seq / world / step time = 1,048,576 / 32 / 1.41 s ~ 23k tokens/s per rank.

    python daisy/tests/check_include_real.py PREP [seconds per rank] [world]
"""

import json
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from daisy.pool import Pool                 # noqa: E402
from daisy.stream import DocStream          # noqa: E402

prep = sys.argv[1]
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
world = int(sys.argv[3]) if len(sys.argv) > 3 else 32
pool = Pool(os.path.join(prep, "manifest.json"), os.path.join(prep, "phi_stats.npz"), cap=8192)
info = json.load(open(os.path.join(prep, "targets_info.json")))
inc_npz, ex_npz = np.load(os.path.join(prep, "include_hq.npz")), np.load(os.path.join(prep, "exclude.npz"))
include = {di: np.sort(inc_npz[n].astype(np.int64)) for di, n in enumerate(pool.names) if n in inc_npz.files}
exclude = {di: np.sort(ex_npz[n].astype(np.int64)) for di, n in enumerate(pool.names) if n in ex_npz.files}
print(f"include: {sum(len(v) for v in include.values())} documents in {len(include)} datasets; "
      f"exclude: {sum(len(v) for v in exclude.values())} rows", flush=True)
docs = {}
fail = 0
for rank in (0, world - 1):
    t0 = time.time()
    s = DocStream(pool, rank, world, seed=1234, open_chunks=16, exclude=exclude, include=include)
    print(f"rank {rank}/{world}: {len(s.chunk_ids)} of {len(pool.chunks)} chunks in the list "
          f"({len(s._list)} for this rank per pass), setup {time.time() - t0:.1f}s", flush=True)
    t0 = time.time()
    n = tok = bad = 0
    by_ds = Counter()
    first = None
    while time.time() - t0 < secs:
        ch, it = s.next_item()
        if first is None:
            first = time.time() - t0
        di, r0, _ = pool.chunk_rows(ch.cid)
        d = int(ch.doc[it])
        row, name = r0 + d, pool.names[di]
        if name not in docs:
            docs[name] = np.load(os.path.join(prep, "docs", name + ".npz"))
        L, mf = int(docs[name]["len"][row]), float(docs[name]["mfwedu"][row])
        ok = (L >= info["min_doc_tokens"] and mf >= info["hq_min"] and int(ch.offs[d + 1] - ch.offs[d]) == L
              and not (di in exclude and np.isin(row, exclude[di]))
              and np.isin(row, include[di]))
        bad += not ok
        n += 1
        tok += int(ch.length[it])
        by_ds[name] += int(ch.length[it])
    dt = time.time() - t0
    fail += bad
    top = ", ".join(f"{k} {100 * v / tok:.0f}%" for k, v in by_ds.most_common(8))
    print(f"rank {rank}: {n} items, {tok} tokens in {dt:.0f}s (first item after {first:.1f}s) = "
          f"{tok / dt:,.0f} tokens/s; non-HQ / excluded / length-mismatch items: {bad}", flush=True)
    print(f"  stream stats {s.stats}", flush=True)
    print(f"  datasets by tokens: {top}", flush=True)
print("CHECK", "FAILED" if fail else "OK", flush=True)
sys.exit(1 if fail else 0)
