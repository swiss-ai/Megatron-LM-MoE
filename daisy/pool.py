"""The apertus-v2 datastore sample as DAiSY's candidate pool, read in place from its parquet views.

Layout of the datastore (one directory per dataset, row-aligned views):
  <ds>/tokens@preliminary-mul-200k/*.parquet   tokens: large_binary (uint32 LE, BOS 1 ... EOS 2), stored_tokens: int64
                                                row groups of up to 32,768 rows
  <ds>/mmbert@v1/*.parquet                      embeddings: list<float> (768, bf16 values; mmBERT-base, mean over up to
                                                8,192 tokens), row groups of 64 rows
  <ds>/quality@v1/*.parquet                     mfwedu_score, mdclm_score (FineWeb2-HQ++ classifier heads), when present
Row i of every view is the same document (global row = position in the files' sorted concatenation).

A *chunk* is one row group of the tokens view: the unit a rank opens, loads (tokens + standardized phi) and draws
items from. An *item* is a document, or a piece of at most `cap` tokens of a longer document (all pieces keep the
document's phi), so no token of the pool is dropped.

The manifest (built once by daisy/tools/build_pool.py manifest) records every dataset's files, row counts and row-group
sizes, so chunks are addressed without opening parquet footers at training time.
"""

import bisect
import json
import os
import threading

import numpy as np

TOKENS_VIEW = "tokens@preliminary-mul-200k"
MMBERT_VIEW = "mmbert@v1"
QUALITY_VIEW = "quality@v1"
PHI_DIM = 768
BOS, EOS = 1, 2


def _pq():
    import pyarrow.parquet as pq   # imported lazily: tests of the stream logic run without pyarrow
    return pq


def list_parquet(d):
    """The data files of a view: NNNNN.parquet in name order. Views of the megachonk-200B datastore also hold an
    _index.parquet (one row per data file), which is not data and must not shift the global row numbering."""
    return sorted(f for f in os.listdir(d) if f.endswith(".parquet") and f[:-8].isdigit())


def build_manifest(root, datasets=None):
    """Scan the parquet footers of the tokens / mmbert / quality views. -> manifest dict (JSON-serializable)."""
    pq = _pq()
    out = {"root": root, "datasets": [], "skipped": {}}
    for ds in sorted(os.listdir(root)):
        if datasets and ds not in datasets:
            continue
        d = os.path.join(root, ds)
        if not os.path.isdir(d):
            continue
        views = set(os.listdir(d))
        if TOKENS_VIEW not in views or MMBERT_VIEW not in views:
            out["skipped"][ds] = f"missing view(s): {sorted({TOKENS_VIEW, MMBERT_VIEW} - views)}"
            continue
        rec = {"name": ds}
        for key, view in (("tokens", TOKENS_VIEW), ("mmbert", MMBERT_VIEW), ("quality", QUALITY_VIEW)):
            vd = os.path.join(d, view)
            if not os.path.isdir(vd):
                rec[key] = None
                continue
            files, rows, rg_rows = list_parquet(vd), [], []
            for f in files:
                md = pq.ParquetFile(os.path.join(vd, f)).metadata
                rows.append(md.num_rows)
                rgr = [md.row_group(i).num_rows for i in range(md.num_row_groups)]
                # mmbert/quality: thousands of 64-row groups per file; when all but the last have one size, store
                # ["fixed", size, count] instead of the list
                if key != "tokens" and len(rgr) > 1 and all(r == rgr[0] for r in rgr[:-1]):
                    rg_rows.append(["fixed", rgr[0], len(rgr)])
                else:
                    rg_rows.append(rgr)
            rec[key] = {"files": files, "rows": rows, "rg_rows": rg_rows}
        n_tok, n_mm = sum(rec["tokens"]["rows"]), sum(rec["mmbert"]["rows"])
        n_q = sum(rec["quality"]["rows"]) if rec["quality"] else None
        if n_tok != n_mm or (n_q is not None and n_q != n_tok):
            out["skipped"][ds] = f"row counts differ: tokens {n_tok}, mmbert {n_mm}, quality {n_q}"
            continue
        rec["rows"] = n_tok
        out["datasets"].append(rec)
    return out


class _View:
    """Global-row addressing of one view: (file index, row group index, row offset) for a global row."""

    def __init__(self, root, ds, view, spec):
        self.dir = os.path.join(root, ds, view)
        self.files = spec["files"]
        self.file_start = np.concatenate([[0], np.cumsum(spec["rows"])]).astype(np.int64)
        # per file: ("fixed", size) for equal-size row groups, else the row-group start offsets
        self.rg = []
        for r in spec["rg_rows"]:
            if r and r[0] == "fixed":
                self.rg.append(("fixed", int(r[1])))
            else:
                self.rg.append(("var", np.concatenate([[0], np.cumsum(r)]).astype(np.int64)))
        self._tls = threading.local()           # ParquetFile objects are not shared across reader threads

    def pf(self, i):
        cache = getattr(self._tls, "pf", None)
        if cache is None:
            cache = self._tls.pf = {}
        f = cache.get(i)
        if f is None:
            if len(cache) > 64:
                cache.clear()
            f = cache[i] = _pq().ParquetFile(os.path.join(self.dir, self.files[i]), memory_map=False)
        return f

    def read_rows(self, r0, r1, column):
        """The column for global rows [r0, r1) as one pyarrow array (row groups read whole, then sliced)."""
        import pyarrow as pa
        parts = []
        r = r0
        while r < r1:
            fi = int(np.searchsorted(self.file_start, r, side="right") - 1)
            f0, f1 = int(self.file_start[fi]), int(self.file_start[fi + 1])
            lo, hi = r - f0, min(r1, f1) - f0
            kind, spec = self.rg[fi]
            if kind == "fixed":
                g0, g1 = lo // spec, (hi - 1) // spec
                base = g0 * spec
            else:
                g0 = bisect.bisect_right(spec, lo) - 1
                g1 = bisect.bisect_right(spec, hi - 1) - 1
                base = int(spec[g0])
            tab = self.pf(fi).read_row_groups(list(range(g0, g1 + 1)), columns=[column], use_threads=False)
            parts.append(tab.column(0).slice(lo - base, hi - lo))
            r = min(r1, f1)
        return pa.chunked_array([c for p in parts for c in p.chunks]).combine_chunks() if parts else None


def binary_to_flat(arr):
    """pyarrow large_binary array -> (flat uint32 tokens, int64 offsets in tokens), zero-copy where possible."""
    import pyarrow as pa
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    if arr.offset != 0:
        arr = pa.concat_arrays([arr])          # materialize the slice so the buffers start at 0
    bufs = arr.buffers()
    offs = np.frombuffer(bufs[1], dtype=np.int64)[: len(arr) + 1]
    data = np.frombuffer(bufs[2], dtype=np.uint8) if bufs[2] is not None else np.zeros(0, np.uint8)
    o0 = int(offs[0])
    if o0 % 4 or any(int(x) % 4 for x in (offs[-1],)):
        raise ValueError("token blobs are not uint32-aligned")
    toks = data[o0: int(offs[-1])].view(np.uint32)
    return toks, (offs - o0) // 4


class Pool:
    """Chunk-level access to the pool described by a manifest.

    chunks: int64 array (n_chunks, 4): dataset index, global first row, number of rows, tokens-file index."""

    def __init__(self, manifest_path, phi_stats_path=None, cap=8192, datasets=None):
        with open(manifest_path) as f:
            self.manifest = json.load(f)
        self.root = self.manifest["root"]
        self.ds = [d for d in self.manifest["datasets"] if not datasets or d["name"] in datasets]
        self.names = [d["name"] for d in self.ds]
        self.cap = int(cap)
        self.tok_views = [_View(self.root, d["name"], TOKENS_VIEW, d["tokens"]) for d in self.ds]
        self.mm_views = [_View(self.root, d["name"], MMBERT_VIEW, d["mmbert"]) for d in self.ds]
        self.q_views = [_View(self.root, d["name"], QUALITY_VIEW, d["quality"]) if d.get("quality") else None
                        for d in self.ds]
        rows = []
        for di, d in enumerate(self.ds):
            start = 0
            for fi, rgr in enumerate(d["tokens"]["rg_rows"]):
                for n in rgr:
                    rows.append((di, start, n, fi))
                    start += n
        self.chunks = np.array(rows, dtype=np.int64).reshape(-1, 4)
        self.mu = self.sd = None
        if phi_stats_path:
            st = np.load(phi_stats_path)
            self.mu, self.sd = st["mean"].astype(np.float32), st["std"].astype(np.float32)

    def chunk_rows(self, c):
        di, r0, n, _ = (int(x) for x in self.chunks[c])
        return di, r0, r0 + n

    def load_tokens(self, c):
        """-> (flat uint32 tokens, int64 offsets (n_docs + 1)) of chunk c."""
        di, r0, r1 = self.chunk_rows(c)
        arr = self.tok_views[di].read_rows(r0, r1, "tokens")
        return binary_to_flat(arr)

    def load_phi(self, c, standardize=True):
        """-> (n_docs, 768) float16 phi of chunk c (standardized with the pool statistics when available)."""
        di, r0, r1 = self.chunk_rows(c)
        arr = self.mm_views[di].read_rows(r0, r1, "embeddings")
        phi = np.asarray(arr.flatten().to_numpy(zero_copy_only=False), dtype=np.float32).reshape(-1, PHI_DIM)
        if phi.shape[0] != r1 - r0:
            raise ValueError(f"chunk {c}: {phi.shape[0]} embeddings for {r1 - r0} rows")
        if standardize and self.mu is not None:
            phi = (phi - self.mu) / self.sd
        return phi.astype(np.float16)

    def items_of(self, offs):
        """Split the documents of a chunk into items of at most `cap` tokens.
        -> (doc index in chunk int32, start int32, length int32), one entry per item."""
        lens = np.diff(offs).astype(np.int64)
        npieces = np.maximum(1, -(-lens // self.cap))
        doc = np.repeat(np.arange(len(lens), dtype=np.int64), npieces)
        first = np.concatenate([[0], np.cumsum(npieces)[:-1]])
        piece = np.arange(len(doc), dtype=np.int64) - np.repeat(first, npieces)
        start = piece * self.cap
        length = np.minimum(self.cap, lens[doc] - start)
        return doc.astype(np.int32), start.astype(np.int32), length.astype(np.int32)
