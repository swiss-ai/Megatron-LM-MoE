"""One-time preparation of the apertus-v2 datastore sample for DAiSY (runs on compute nodes, never the login node).

Stages (OUT = the preparation directory):
  manifest  OUT/manifest.json: datasets with tokens + mmbert views, files, row counts, row-group sizes
  scan      per tokens row group (chunk): every document's length, 64-bit token hash, mfwedu / mdclm quality scores
            -> OUT/scan/c<chunk>.npz; run as --task i --ntasks n (chunks i::n), then `merge`. Scores come from the
            dataset's quality@v1 view; a dataset without one (the megachonk-200B datastore has none) is scored here by
            the FineWeb2-HQ++ classifier (--classifier) on its stored mmBERT vectors, the same function quality@v1
            holds (`checkscore` verifies this on a datastore that has both)
  checkscore  score chunks of a datastore WITH quality@v1 (--check-manifest) from their mmBERT vectors and compare
            with the stored mfwedu_score / mdclm_score -> OUT/checkscore.json
  merge     OUT/docs/<dataset>.npz: len int32, hash uint64, mfwedu float16, mdclm float16 (global row order)
  phistats  OUT/phi_stats.npz: per-coordinate mean / std of mmBERT phi over a document-uniform sample
  targets   the HQ target (documents with mfwedu >= --hq-min, FineWeb-Edu++ classifier), the held-out HQ and
            natural sets, and OUT/exclude.npz: every target / held-out document and every exact copy of one
            (same token hash) anywhere in the pool, as global rows per dataset
  include   OUT/include_hq.npz: the HQ pool as training documents (stream of the HQ-only uniform baseline,
            --daisy-include): global rows per dataset with the targets stage's HQ definition (targets_info.json:
            mfwedu >= hq_min and >= min_doc_tokens tokens), minus every excluded row; OUT/include_hq_info.json:
            documents, tokens and the chunks the stream has to read per dataset
  targets_mix  three-domain target (web: mfwedu, math: mFineMath, code: Stackifiers; scores from
            daisy/tools/score_domains.py): one target set with a token budget per domain, held-out per domain,
            OUT/exclude_mix.npz

Targets layout (DAiSY release format, uint32 tokens, meta.json):
  OUT/targets/hq_set/hq/train.{bin,len}          the HQ target set (docs sampled uniformly among HQ docs; until
                                                  2026-12-13 written as 16 "tasks" OUT/targets/hq/hq_t00..t15)
  OUT/heldout/hq/<category>/train.{bin,len}       held-out HQ docs (evaluation only)
  OUT/heldout/nat/<category>/train.{bin,len}      held-out natural docs (uniform over pool documents)
  OUT/targets/mix_set/{web,code,math}/            the three-domain target set, one directory per domain (targets_mix;
                                                  until 2026-12-13 written as tasks OUT/targets/mix/<domain>_tNN)
  OUT/heldout/mix/<category>/train.{bin,len}      held-out HQ docs of the three-domain definition
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from daisy.pool import PHI_DIM, QUALITY_VIEW, Pool, _View, binary_to_flat, build_manifest  # noqa: E402

DATASTORE = "/capstor/store/cscs/swissai/infra01/datasets/datastore-apertus-sample-200B"
DATASTORE_MC = "/capstor/store/cscs/swissai/infra01/datasets/datastore-apertus-sample-megachonk-200B"
CLASSIFIER = ("/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy/models/"
              "FineWeb2-HQ-PlusPlus-Classifier")      # mfwedu.pt, mdclm.pt (HF snapshot d66455806e468f9fb71a54fca4f980eac3e6e723)


def load_heads(clf, device):
    """The two heads of epfml/FineWeb2-HQ-PlusPlus-Classifier (Linear 768-3072, ReLU, Linear 3072-3072, ReLU,
    Linear 3072-1) on the mean-pooled mmBERT-base vector (as DataJev companion/tokenize/fw2_tokenize.py)."""
    import torch
    heads = {}
    for name in ("mfwedu", "mdclm"):
        sd = torch.load(os.path.join(clf, f"{name}.pt"), weights_only=True, map_location="cpu")
        net = torch.nn.Sequential(torch.nn.Linear(PHI_DIM, 3072), torch.nn.ReLU(), torch.nn.Linear(3072, 3072),
                                  torch.nn.ReLU(), torch.nn.Linear(3072, 1))
        net.load_state_dict({k.replace("classifier.", "", 1): v for k, v in sd.items()})
        heads[name] = net.eval().to(device)
    return heads


def score_vectors(heads, v, device, batch=8192):
    """v: (n, 768) raw (unstandardized) mmBERT vectors -> (mfwedu raw output on the 0-5 edu scale, mdclm sigmoid),
    float32 arrays."""
    import torch
    mf, md = [], []
    with torch.no_grad():
        for i in range(0, len(v), batch):
            x = torch.from_numpy(np.ascontiguousarray(v[i:i + batch], dtype=np.float32)).to(device)
            mf.append(heads["mfwedu"](x).squeeze(-1).float().cpu().numpy())
            md.append(torch.sigmoid(heads["mdclm"](x)).squeeze(-1).float().cpu().numpy())
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.float32)
    return cat(mf), cat(md)


def _score_device(a):
    """cuda:<local rank mod #GPUs> when GPUs are visible (scan runs many processes per node), else cpu."""
    import torch
    if a.score_device != "auto":
        return a.score_device
    if torch.cuda.is_available():
        return f"cuda:{int(os.environ.get('SLURM_LOCALID', a.task)) % torch.cuda.device_count()}"
    return "cpu"


def _mm_rows(pool, di, r0, r1):
    arr = pool.mm_views[di].read_rows(r0, r1, "embeddings")
    return np.asarray(arr.flatten().to_numpy(zero_copy_only=False), np.float32).reshape(-1, PHI_DIM)
_HASH_P = 1 << 16
_HASH_C = np.random.default_rng(20261126).integers(1, np.iinfo(np.uint64).max, size=_HASH_P, dtype=np.uint64) | 1


def token_hash(toks, offs):
    """64-bit hash per document: sum_i (tok_i + 1) * C[i mod 2^16] (wrapping uint64), xor-mixed with the length."""
    lens = np.diff(offs)
    n = len(lens)
    out = np.zeros(n, dtype=np.uint64)
    if len(toks) == 0:
        return out
    pos = np.arange(len(toks), dtype=np.int64) - np.repeat(offs[:-1], lens)
    with np.errstate(over="ignore"):
        prod = (toks.astype(np.uint64) + np.uint64(1)) * _HASH_C[pos & (_HASH_P - 1)]
        nz = lens > 0
        sums = np.add.reduceat(prod, offs[:-1][nz]) if nz.any() else np.zeros(0, np.uint64)
        out[nz] = sums
        out ^= (lens.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
    return out


def stage_manifest(a):
    m = build_manifest(a.root, datasets=[d for d in a.datasets.split(",") if d] or None)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(m, f)
    print(f"manifest: {len(m['datasets'])} datasets; skipped: {m['skipped']}")


def stage_scan(a):
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    od = os.path.join(a.out, "scan")
    os.makedirs(od, exist_ok=True)
    qv = [(_View(pool.root, d["name"], QUALITY_VIEW, d["quality"]) if d.get("quality") else None) for d in pool.ds]
    mine = list(range(a.task, len(pool.chunks), a.ntasks))
    heads = dev = None
    if a.classifier and any(q is None for q in qv):
        dev = _score_device(a)
        heads = load_heads(a.classifier, dev)
        print(f"[task {a.task}] scoring datasets without quality@v1 with {a.classifier} on {dev}", flush=True)
    t0 = time.time()
    for k, c in enumerate(mine):
        p = os.path.join(od, f"c{c:07d}.npz")
        if os.path.exists(p):
            continue
        di, r0, r1 = pool.chunk_rows(c)
        arr = pool.tok_views[di].read_rows(r0, r1, "tokens")
        toks, offs = binary_to_flat(arr)
        lens = np.diff(offs).astype(np.int32)
        h = token_hash(toks, offs)
        if qv[di] is not None:
            mf = np.asarray(qv[di].read_rows(r0, r1, "mfwedu_score").to_numpy(zero_copy_only=False), np.float16)
            md = np.asarray(qv[di].read_rows(r0, r1, "mdclm_score").to_numpy(zero_copy_only=False), np.float16)
        elif heads is not None:
            v = _mm_rows(pool, di, r0, r1)
            assert len(v) == r1 - r0, (c, len(v), r1 - r0)
            mf, md = (x.astype(np.float16) for x in score_vectors(heads, v, dev))
        else:
            mf = md = np.full(r1 - r0, np.nan, np.float16)
        np.savez(p + ".tmp.npz", len=lens, hash=h, mfwedu=mf, mdclm=md, ds=di, r0=r0)
        os.replace(p + ".tmp.npz", p)
        if k % 20 == 0:
            print(f"[task {a.task}] {k + 1}/{len(mine)} chunks, {time.time() - t0:.0f}s", flush=True)
    print(f"[task {a.task}] done {len(mine)} chunks in {time.time() - t0:.0f}s")


def stage_checkscore(a):
    """Classifier on stored mmBERT vectors vs the stored quality@v1 scores, on --check-chunks chunks of a datastore that
    has both (--check-manifest, e.g. the apertus-v2 200B sample's prep/manifest.json)."""
    pool = Pool(a.check_manifest, cap=1 << 30)
    rng = np.random.default_rng(1)
    withq = [c for c in range(len(pool.chunks)) if pool.q_views[int(pool.chunks[c, 0])] is not None]
    picks = rng.choice(withq, size=min(a.check_chunks, len(withq)), replace=False)
    dev = _score_device(a)
    heads = load_heads(a.classifier, dev)
    rows, out = 0, {"classifier": a.classifier, "device": dev, "chunks": []}
    d_mf, d_md, ref_mf, mine_mf = [], [], [], []
    for c in picks:
        di, r0, r1 = pool.chunk_rows(int(c))
        r1 = min(r1, r0 + a.check_rows)
        mf, md = score_vectors(heads, _mm_rows(pool, di, r0, r1), dev)
        q = pool.q_views[di]
        smf = np.asarray(q.read_rows(r0, r1, "mfwedu_score").to_numpy(zero_copy_only=False), np.float32)
        smd = np.asarray(q.read_rows(r0, r1, "mdclm_score").to_numpy(zero_copy_only=False), np.float32)
        ok = np.isfinite(smf)
        d_mf.append(np.abs(mf - smf)[ok]); d_md.append(np.abs(md - smd)[ok])
        ref_mf.append(smf[ok]); mine_mf.append(mf[ok])
        rows += int(ok.sum())
        out["chunks"].append({"chunk": int(c), "dataset": pool.names[di], "rows": int(ok.sum()),
                              "mfwedu_maxabs": float(np.abs(mf - smf)[ok].max()) if ok.any() else None})
    d_mf, d_md, ref_mf, mine_mf = map(np.concatenate, (d_mf, d_md, ref_mf, mine_mf))
    out.update(rows=rows, mfwedu_maxabs=float(d_mf.max()), mfwedu_p99abs=float(np.quantile(d_mf, .99)),
               mdclm_maxabs=float(d_md.max()), mfwedu_corr=float(np.corrcoef(ref_mf, mine_mf)[0, 1]),
               hq_agree=float(np.mean((ref_mf >= 3.0) == (mine_mf >= 3.0))),
               hq_share_stored=float(np.mean(ref_mf >= 3.0)), hq_share_mine=float(np.mean(mine_mf >= 3.0)))
    with open(os.path.join(a.out, "checkscore.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "chunks"}, indent=1))
    if out["mfwedu_corr"] < 0.995 or out["hq_agree"] < 0.98:     # a dependent scan job must not start
        print("checkscore FAILED: the classifier does not reproduce the stored scores")
        sys.exit(3)


def _root_view(pool, di):
    """The root view (text) of dataset di, addressed like the manifest's views (footers read here)."""
    from daisy.pool import _pq, list_parquet
    d = os.path.join(pool.root, pool.names[di], "root")
    files = list_parquet(d)
    rows, rgr = [], []
    for f in files:
        md = _pq().ParquetFile(os.path.join(d, f)).metadata
        rows.append(md.num_rows)
        rgr.append([md.row_group(i).num_rows for i in range(md.num_row_groups)])
    return _View(pool.root, pool.names[di], "root", {"files": files, "rows": rows, "rg_rows": rgr})


def stage_checkalign(a):
    """Row alignment of the views on sampled rows: decode(tokens view row) == root text of the same global row, and the
    stored mmBERT vector == mmBERT-base recomputed on that text (mean of the last hidden states over <= 8192 tokens).
    -> OUT/checkalign.json; exit 4 when the tokens or the embeddings do not match their text."""
    import difflib
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    rng = np.random.default_rng(2)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.tokenizer, "tokenizer.json"))
    mm = None
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
        mtok = AutoTokenizer.from_pretrained(a.mmbert)
        mm = AutoModel.from_pretrained(a.mmbert, torch_dtype=torch.bfloat16).to(_score_device(a)).eval()
    except Exception as e:  # noqa: BLE001 -- reported; the token check still runs
        mm_err = repr(e)
    out = {"datasets": {}, "mmbert": a.mmbert if mm is not None else f"unavailable: {mm_err}"}
    names = [n for n in pool.names if not a.datasets or n in a.datasets.split(",")]
    for n in names:
        di = pool.names.index(n)
        rv = _root_view(pool, di)
        nrows = int(pool.ds[di]["rows"])
        assert int(rv.file_start[-1]) == nrows, (n, int(rv.file_start[-1]), nrows)
        picks = np.sort(rng.choice(nrows, size=min(a.align_rows, nrows), replace=False))
        rec = {"rows": nrows, "checked": int(len(picks)), "text_equal": 0, "text_ratio_min": 1.0, "cos_min": None}
        coss = []
        for r in picks:
            r = int(r)
            text = rv.read_rows(r, r + 1, "text").to_pylist()[0]
            t, o = binary_to_flat(pool.tok_views[di].read_rows(r, r + 1, "tokens"))
            ids = [int(x) for x in t[o[0]:o[1]] if int(x) not in (1, 2)]
            dec = tok.decode(ids, skip_special_tokens=False)
            if dec == text:
                rec["text_equal"] += 1
            else:
                rec["text_ratio_min"] = min(rec["text_ratio_min"],
                                            difflib.SequenceMatcher(None, dec[:2000], text[:2000]).ratio())
            if mm is not None:
                import torch
                enc = mtok([text], truncation=True, max_length=8192, return_tensors="pt").to(mm.device)
                with torch.no_grad():
                    v = mm(**enc).last_hidden_state.float().mean(1).cpu().numpy()[0]
                s = _mm_rows(pool, di, r, r + 1)[0]
                coss.append(float(np.dot(v, s) / (np.linalg.norm(v) * np.linalg.norm(s) + 1e-12)))
        if coss:
            rec["cos_min"], rec["cos_median"] = float(min(coss)), float(np.median(coss))
        out["datasets"][n] = rec
        print(n, rec, flush=True)
    bad_tok = [n for n, r in out["datasets"].items() if r["text_ratio_min"] < 0.9]
    bad_mm = [n for n, r in out["datasets"].items() if r["cos_min"] is not None and r["cos_min"] < 0.98]
    out.update(bad_tokens=bad_tok, bad_mmbert=bad_mm)
    with open(os.path.join(a.out, "checkalign.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "datasets"}, indent=1))
    if bad_tok or bad_mm or mm is None:
        print("checkalign FAILED (or mmBERT unavailable)")
        sys.exit(4)


def stage_merge(a):
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    od = os.path.join(a.out, "docs")
    os.makedirs(od, exist_ok=True)
    summary = {}
    for di, d in enumerate(pool.ds):
        cs = np.flatnonzero(pool.chunks[:, 0] == di)
        parts = [np.load(os.path.join(a.out, "scan", f"c{c:07d}.npz")) for c in cs]
        rows = [int(p["r0"]) for p in parts]
        assert rows == sorted(rows)
        out = {k: np.concatenate([p[k] for p in parts]) for k in ("len", "hash", "mfwedu", "mdclm")}
        assert len(out["len"]) == d["rows"], (d["name"], len(out["len"]), d["rows"])
        np.savez(os.path.join(od, d["name"] + ".npz"), **out)
        mf = out["mfwedu"].astype(np.float32)
        L = out["len"].astype(np.int64)
        has_q = np.isfinite(mf)
        summary[d["name"]] = {"docs": int(len(L)), "tokens": int(L.sum()), "has_quality": bool(has_q.any()),
                              "hq_docs": int((mf >= a.hq_min).sum()), "hq_tokens": int(L[mf >= a.hq_min].sum()),
                              "mfwedu_median": float(np.nanmedian(mf)) if has_q.any() else None,
                              "len_median": float(np.median(L)), "len_p99": float(np.quantile(L, .99))}
        print(d["name"], summary[d["name"]], flush=True)
    with open(os.path.join(a.out, "docs_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


def stage_phistats(a):
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    rng = np.random.default_rng(0)
    n_docs = np.array([d["rows"] for d in pool.ds], dtype=np.float64)
    # document-uniform sample: chunks drawn with probability proportional to their rows, then rows within
    probs = pool.chunks[:, 2] / pool.chunks[:, 2].sum()
    picks = rng.choice(len(pool.chunks), size=a.phi_chunks, replace=False, p=probs)
    s1 = np.zeros(PHI_DIM, np.float64); s2 = np.zeros(PHI_DIM, np.float64); n = 0
    for k, c in enumerate(picks):
        di, r0, r1 = pool.chunk_rows(int(c))
        take = min(a.phi_rows_per_chunk, r1 - r0)
        s = int(rng.integers(0, r1 - r0 - take + 1))
        arr = pool.mm_views[di].read_rows(r0 + s, r0 + s + take, "embeddings")
        phi = np.asarray(arr.flatten().to_numpy(zero_copy_only=False), np.float64).reshape(-1, PHI_DIM)
        s1 += phi.sum(0); s2 += (phi ** 2).sum(0); n += len(phi)
        if k % 50 == 0:
            print(f"phistats {k}/{len(picks)} n={n}", flush=True)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    np.savez(os.path.join(a.out, "phi_stats.npz"), mean=mean.astype(np.float32), std=std.astype(np.float32), n=n,
             docs_total=n_docs.sum())
    print(f"phi stats from {n} docs; std range {std.min():.4f}..{std.max():.4f}")


def _category(name):
    n = name.split("@")[0]
    if n.startswith("sft-"):
        return "sft"
    if n in ("stack", "coderforge", "swe-hero", "swe-rebench", "swe-rebench-contree", "swe-zero", "davinci-ctx",
             "davinci-env", "nemotron-terminal"):
        return "code"
    if "math" in n or n in ("finemath", "infiwebmath", "megamath", "oproofs"):
        return "math"
    if n in ("fineweb2", "hplt", "finetranslations", "romansh", "legal-mc4", "multi-legal-pile"):
        return "multilingual"
    return "web_en_other"


def _write_docs(d, docs):
    os.makedirs(d, exist_ok=True)
    toks = np.concatenate(docs).astype(np.uint32) if docs else np.zeros(0, np.uint32)
    toks.tofile(os.path.join(d, "train.bin"))
    np.save(os.path.join(d, "train.len"), np.array([len(x) for x in docs], np.int64))
    os.replace(os.path.join(d, "train.len.npy"), os.path.join(d, "train.len"))
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"dtype": "uint32", "eos_id": 2, "bos_id": 1, "n_docs": len(docs), "n_tokens": int(len(toks))}, f)


def _sample_by_chunks(pool, docs, names, ok_fn, n_docs, n_chunks, per_chunk, rng, avoid=frozenset()):
    """Two-stage sample: chunks with probability proportional to their eligible documents, then documents uniformly
    within them (at most per_chunk each). Reading a document means reading its whole row group, so this keeps the
    number of row groups read at n_chunks. -> int64 array (n, 2) of (dataset index, global row)."""
    elig = []
    for c in range(len(pool.chunks)):
        di, r0, r1 = pool.chunk_rows(c)
        m = ok_fn(names[di], r0, r1)
        elig.append(int(m.sum()))
    elig = np.array(elig, np.float64)
    cs = rng.choice(len(pool.chunks), size=min(n_chunks, int((elig > 0).sum())), replace=False, p=elig / elig.sum())
    out = []
    for c in cs:
        di, r0, r1 = pool.chunk_rows(int(c))
        rows = r0 + np.flatnonzero(ok_fn(names[di], r0, r1))
        rows = np.array([r for r in rows if (di, int(r)) not in avoid], np.int64)
        take = rng.choice(rows, size=min(per_chunk, len(rows)), replace=False)
        out += [(di, int(r)) for r in take]
    out = np.array(out, np.int64)
    if len(out) < n_docs:
        raise ValueError(f"only {len(out)} documents sampled, {n_docs} needed: raise n_chunks / per_chunk")
    return out[rng.permutation(len(out))[:n_docs]]


def _fetch(pool, pairs):
    """Token arrays of (dataset index, global row) pairs, in order; one read per row group."""
    out = [None] * len(pairs)
    starts = {}
    for c in range(len(pool.chunks)):
        di, r0, _ = pool.chunk_rows(c)
        starts.setdefault(di, []).append((r0, c))
    by_chunk = {}
    for j, (di, r) in enumerate(pairs):
        lst = starts[int(di)]
        k = int(np.searchsorted([x[0] for x in lst], int(r), side="right") - 1)
        by_chunk.setdefault(lst[k][1], []).append(j)
    for n, (c, js) in enumerate(sorted(by_chunk.items())):
        di, r0, _ = pool.chunk_rows(c)
        toks, offs = pool.load_tokens(c)
        for j in js:
            i = int(pairs[j][1]) - r0
            out[j] = np.array(toks[offs[i]:offs[i + 1]], dtype=np.uint32)
        if n % 100 == 0:
            print(f"fetch {n}/{len(by_chunk)} row groups", flush=True)
    return out


def stage_targets(a):
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    rng = np.random.default_rng(a.seed)
    names = pool.names
    docs = {n: np.load(os.path.join(a.out, "docs", n + ".npz")) for n in names}
    L = {n: docs[n]["len"] for n in names}
    MF = {n: docs[n]["mfwedu"].astype(np.float32) for n in names}

    def hq_ok(n, r0, r1):
        return (L[n][r0:r1] >= a.min_doc_tokens) & (MF[n][r0:r1] >= a.hq_min)

    def nat_ok(n, r0, r1):
        return L[n][r0:r1] >= a.min_doc_tokens

    n_tgt = a.target_docs
    hq = _sample_by_chunks(pool, docs, names, hq_ok, n_tgt + a.heldout_hq, a.hq_chunks, a.per_chunk, rng)
    tgt, hq_ho = hq[:n_tgt], hq[n_tgt:]
    nat = _sample_by_chunks(pool, docs, names, nat_ok, a.heldout_nat, a.nat_chunks, a.per_chunk, rng,
                            avoid=frozenset(map(tuple, hq.tolist())))
    rec = {"hq_min": a.hq_min, "seed": a.seed, "min_doc_tokens": a.min_doc_tokens,
           "hq_docs_pool": int(sum(int(((L[n] >= a.min_doc_tokens) & (MF[n] >= a.hq_min)).sum()) for n in names)),
           "hq_tokens_pool": int(sum(int(L[n][(L[n] >= a.min_doc_tokens) & (MF[n] >= a.hq_min)].sum()) for n in names)),
           "nat_docs_pool": int(sum(int((L[n] >= a.min_doc_tokens).sum()) for n in names))}
    toks = _fetch(pool, np.concatenate([tgt, hq_ho, nat]))
    t_tok, h_tok, n_tok = toks[:n_tgt], toks[n_tgt:n_tgt + len(hq_ho)], toks[n_tgt + len(hq_ho):]
    # one target set (2026-12-13, user: a data-distribution target uses the average loss over the target set, no
    # tasks); DAiSY reads all of it (daisy/targets.py)
    _write_docs(os.path.join(a.out, "targets", "hq_set", "hq"), t_tok)
    for setname, pairs, tk in (("hq", hq_ho, h_tok), ("nat", nat, n_tok)):
        cats = np.array([_category(names[int(d)]) for d, _ in pairs])
        rec[f"heldout_{setname}"] = {}
        for c in sorted(set(cats.tolist())):
            sel = np.flatnonzero(cats == c)
            _write_docs(os.path.join(a.out, "heldout", setname, c), [tk[j] for j in sel])
            rec[f"heldout_{setname}"][c] = int(len(sel))
        dsi = pairs[:, 0]
        rec[f"heldout_{setname}_datasets"] = {names[int(d)]: int((dsi == d).sum()) for d in np.unique(dsi)}
    rec["target_datasets"] = {names[int(d)]: int((tgt[:, 0] == d).sum()) for d in np.unique(tgt[:, 0])}
    # exclusion: chosen docs + exact copies (same token hash and length) anywhere in the pool
    chosen = np.concatenate([hq, nat])
    hashes = np.unique(np.array([docs[names[int(d)]]["hash"][int(r)] for d, r in chosen], dtype=np.uint64))
    excl, n_copies = {}, 0
    for di, n in enumerate(names):
        rows = set(np.flatnonzero(np.isin(docs[n]["hash"], hashes)).tolist())
        own = {int(r) for d, r in chosen if int(d) == di}
        n_copies += len(rows - own)
        rows |= own
        if rows:
            excl[n] = np.array(sorted(rows), dtype=np.int64)
    np.savez(os.path.join(a.out, "exclude.npz"), **excl)
    np.savez(os.path.join(a.out, "chosen_docs.npz"), target=tgt, heldout_hq=hq_ho, heldout_nat=nat)
    rec["excluded_rows"] = int(sum(len(v) for v in excl.values()))
    rec["exact_copies_elsewhere"] = int(n_copies)
    rec["target_tokens_written"] = int(sum(len(t) for t in t_tok))
    with open(os.path.join(a.out, "targets_info.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))


MIX_DOMAIN = {"web_en_other": "web", "multilingual": "web", "math": "math", "code": "code"}
CODE_METRICS = ("pretraining_value", "repo_quality", "coding_standard", "difficulty", "educational_value")


def _parse_counts(spec):
    return {k: int(v) for k, v in (x.split(":") for x in spec.split(",") if x)}


def take_tokens(lens, budget):
    """How many leading documents a set keeps for a token budget: whole documents until the budget is reached (the
    last one may pass it); budget 0 keeps all."""
    if budget <= 0:
        return len(lens)
    total = 0
    for i, n in enumerate(lens):
        total += int(n)
        if total >= budget:
            return i + 1
    raise ValueError(f"{len(lens)} documents hold {total} tokens, fewer than the budget {budget}: draw more")


def stage_targets_mix(a):
    """Three-domain target: each domain's HQ documents by its own classifier, in one target set, with held-out docs.
      web   web_en_other + multilingual datasets, mfwedu >= --hq-min (the HQ definition of the 'targets' stage)
      math  math datasets, mFineMath >= --math-min           (score_domains.py: OUT/domain/math/<dataset>.npy)
      code  code datasets, Stackifiers --code-metric >= --code-min (OUT/domain/code/<dataset>.npy, (rows, 5))
    The target loss is the mean token loss over the whole set (daisy/targets.py), so a domain's weight is its share
    of the set's tokens: --mix-docs documents are drawn per domain (their order is random), cut at
    --target-max-doc-tokens, and the set keeps each domain's first documents up to --mix-tokens tokens (whole
    documents, the last one may pass the budget; 0 = all drawn). Drawn documents the set does not keep are still
    excluded from training, so the held-out sets and the exclusion list do not depend on the budgets. Held-out documents
    are written whole (the evaluation cuts them at --daisy-eval-max-doc-tokens). Documents already in exclude.npz (the
    HQ target, its held-out sets and their copies) are not drawn again.
    (Until 2026-12-13 the set was written as tasks of 64 documents, --mix-tasks web:9,code:3,math:1, and the loss was
    the mean over tasks: the domains weighed 9/13, 3/13, 1/13 whatever their tokens. The default --mix-docs draws the
    same documents.)
    -> OUT/targets/mix_set/<domain>, OUT/heldout/mix/<category>, OUT/exclude_mix.npz (exclude.npz + the new documents
       and their exact copies anywhere in the pool), OUT/chosen_docs_mix.npz, OUT/targets_mix_info.json"""
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    rng = np.random.default_rng(a.seed + 101)
    names = pool.names
    docs = {n: np.load(os.path.join(a.out, "docs", n + ".npz")) for n in names}
    L = {n: docs[n]["len"] for n in names}
    cat = {n: _category(n) for n in names}
    col = CODE_METRICS.index(a.code_metric)
    score, thr = {}, {"web": a.hq_min, "math": a.math_min, "code": a.code_min}
    for n in names:
        d = MIX_DOMAIN.get(cat[n])
        if d == "web":
            score[n] = docs[n]["mfwedu"].astype(np.float32)
        elif d == "math":
            score[n] = np.load(os.path.join(a.out, "domain", "math", n + ".npy")).astype(np.float32)
        elif d == "code":
            score[n] = np.load(os.path.join(a.out, "domain", "code", n + ".npy"))[:, col].astype(np.float32)
        if n in score and len(score[n]) != len(L[n]):
            raise ValueError(f"{n}: {len(score[n])} scores for {len(L[n])} documents")
    old = dict(np.load(os.path.join(a.out, "exclude.npz")))

    def ok_for(dom):
        def ok(n, r0, r1):
            if MIX_DOMAIN.get(cat[n]) != dom:
                return np.zeros(r1 - r0, bool)
            m = (L[n][r0:r1] >= a.min_doc_tokens) & (score[n][r0:r1] >= thr[dom])     # NaN (unscored): never
            if n in old:
                ex = old[n][(old[n] >= r0) & (old[n] < r1)]
                m[ex - r0] = False
            return m
        return ok

    drawn, held, budget = _parse_counts(a.mix_docs), _parse_counts(a.mix_heldout), _parse_counts(a.mix_tokens)
    rec = {"seed": a.seed + 101, "min_doc_tokens": a.min_doc_tokens, "thresholds": thr, "code_metric": a.code_metric,
           "target_max_doc_tokens": a.target_max_doc_tokens, "docs_drawn": drawn, "token_budget": budget,
           "domains": {}}
    chosen, written = [], {}
    for dom in drawn:
        ok = ok_for(dom)
        hq_docs = hq_tok = 0
        for n in names:
            if MIX_DOMAIN.get(cat[n]) == dom:
                m = ok(n, 0, len(L[n]))
                hq_docs += int(m.sum())
                hq_tok += int(L[n][m].sum())
        n_tgt = drawn[dom]
        pairs = _sample_by_chunks(pool, docs, names, ok, n_tgt + held.get(dom, 0), a.hq_chunks, a.per_chunk, rng)
        tgt, ho = pairs[:n_tgt], pairs[n_tgt:]
        toks = _fetch(pool, pairs)
        t_tok = [t[:a.target_max_doc_tokens] for t in toks[:n_tgt]]
        keep = take_tokens([len(t) for t in t_tok], budget.get(dom, 0))
        _write_docs(os.path.join(a.out, "targets", "mix_set", dom), t_tok[:keep])
        written[dom] = int(sum(len(t) for t in t_tok[:keep]))
        hcat = np.array([cat[names[int(d)]] for d, _ in ho])
        hrec = {}
        for c in sorted(set(hcat.tolist())):
            sel = np.flatnonzero(hcat == c)
            _write_docs(os.path.join(a.out, "heldout", "mix", c), [toks[n_tgt + j] for j in sel])
            hrec[c] = {"docs": int(len(sel)), "tokens": int(sum(len(toks[n_tgt + j]) for j in sel))}
        rec["domains"][dom] = {
            "hq_docs_pool": hq_docs, "hq_tokens_pool": hq_tok,
            "docs_drawn": int(n_tgt), "target_docs": int(keep),
            "target_tokens_uncut": int(sum(len(t) for t in toks[:keep])), "target_tokens": written[dom],
            "target_docs_cut": int(sum(len(t) > a.target_max_doc_tokens for t in toks[:keep])),
            "target_datasets": {names[int(d)]: int((tgt[:keep, 0] == d).sum()) for d in np.unique(tgt[:keep, 0])},
            "heldout": hrec}
        chosen.append(pairs)
        print(dom, json.dumps(rec["domains"][dom]), flush=True)
    rec["target_tokens"] = written
    rec["target_token_share"] = {d: v / max(1, sum(written.values())) for d, v in written.items()}
    chosen = np.concatenate(chosen)
    hashes = np.unique(np.array([docs[names[int(d)]]["hash"][int(r)] for d, r in chosen], dtype=np.uint64))
    excl, n_copies = {}, 0
    for di, n in enumerate(names):
        rows = set(np.flatnonzero(np.isin(docs[n]["hash"], hashes)).tolist())
        own = {int(r) for d, r in chosen if int(d) == di}
        n_copies += len(rows - own)
        rows |= own | set(old.get(n, np.zeros(0, np.int64)).tolist())
        if rows:
            excl[n] = np.array(sorted(rows), dtype=np.int64)
    np.savez(os.path.join(a.out, "exclude_mix.npz"), **excl)
    np.savez(os.path.join(a.out, "chosen_docs_mix.npz"), chosen=chosen)
    rec["excluded_rows_old"] = int(sum(len(v) for v in old.values()))
    rec["excluded_rows"] = int(sum(len(v) for v in excl.values()))
    rec["exact_copies_elsewhere"] = int(n_copies)
    with open(os.path.join(a.out, "targets_mix_info.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "domains"}, indent=1))


def stage_include(a):
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    info = json.load(open(os.path.join(a.out, "targets_info.json")))
    hq_min, min_tok = float(info["hq_min"]), int(info["min_doc_tokens"])
    ex = np.load(os.path.join(a.out, "exclude.npz"))
    inc = {}
    rec = {"hq_min": hq_min, "min_doc_tokens": min_tok, "datasets": {}}
    for di, n in enumerate(pool.names):
        d = np.load(os.path.join(a.out, "docs", n + ".npz"))
        L, mf = d["len"].astype(np.int64), d["mfwedu"].astype(np.float32)
        rows = np.flatnonzero((L >= min_tok) & (mf >= hq_min)).astype(np.int64)    # NaN (no quality view): never HQ
        n_hq = len(rows)
        if n in ex.files and n_hq:
            rows = rows[~np.isin(rows, ex[n])]
        if not len(rows):
            continue
        inc[n] = rows
        ch = pool.chunks[pool.chunks[:, 0] == di]                   # (dataset, first row, rows, file) in row order
        hit = np.unique(np.searchsorted(ch[:, 1], rows, side="right") - 1)
        cs = np.concatenate([[0], np.cumsum(L)])
        read = int(sum(int(cs[r0 + k] - cs[r0]) for r0, k in ch[hit][:, 1:3]))
        rec["datasets"][n] = {"docs": int(len(rows)), "excluded": int(n_hq - len(rows)), "tokens": int(L[rows].sum()),
                              "chunks_read": int(len(hit)), "chunks": int(len(ch)), "tokens_in_chunks_read": read}
    D = rec["datasets"].values()
    rec["total"] = {k: int(sum(v[k] for v in D)) for k in ("docs", "excluded", "tokens", "chunks_read",
                                                             "tokens_in_chunks_read")}
    rec["total"]["chunks"] = int(len(pool.chunks))
    np.savez(os.path.join(a.out, "include_hq.npz"), **inc)
    with open(os.path.join(a.out, "include_hq_info.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec["total"], indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["manifest", "checkalign", "scan", "checkscore", "merge", "phistats", "targets",
                                     "include", "targets_mix"])
    p.add_argument("--root", default=DATASTORE)
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", default="", help="manifest: comma list of datasets ('' = all)")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--ntasks", type=int, default=1)
    p.add_argument("--hq-min", type=float, default=3.0, help="HQ: mfwedu_score >= this (multilingual FineWeb-Edu)")
    p.add_argument("--min-doc-tokens", type=int, default=64)
    p.add_argument("--target-docs", type=int, default=1024, help="targets: documents in the HQ target set (the "
                   "earlier 16 tasks x 64 documents: the same draw)")
    p.add_argument("--hq-chunks", type=int, default=1024, help="row groups the HQ docs are sampled from")
    p.add_argument("--nat-chunks", type=int, default=512)
    p.add_argument("--per-chunk", type=int, default=8)
    p.add_argument("--heldout-hq", type=int, default=1024)
    p.add_argument("--heldout-nat", type=int, default=2048)
    p.add_argument("--phi-chunks", type=int, default=2000)
    p.add_argument("--phi-rows-per-chunk", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mix-docs", default="web:576,code:192,math:64",
                   help="targets_mix: target documents drawn per domain (the earlier 9/3/1 tasks x 64: the same draw)")
    p.add_argument("--mix-tokens", default="web:0,code:0,math:0",
                   help="targets_mix: tokens the target set keeps per domain (0 = every drawn document); a domain's "
                        "weight in the target loss is its share of the set's tokens")
    p.add_argument("--mix-heldout", default="web:1024,code:192,math:192", help="targets_mix: held-out docs per domain")
    p.add_argument("--math-min", type=float, default=3.5, help="targets_mix: HQ math = mFineMath >= this (FineMath 4+)")
    p.add_argument("--code-min", type=float, default=3.0, help="targets_mix: HQ code = Stackifiers metric >= this")
    p.add_argument("--code-metric", default="educational_value", choices=CODE_METRICS)
    p.add_argument("--target-max-doc-tokens", type=int, default=2048, help="targets_mix: target docs cut here")
    p.add_argument("--classifier", default=CLASSIFIER, help="scan/checkscore: FineWeb2-HQ++ heads dir ('' = no scoring)")
    p.add_argument("--score-device", default="auto", help="auto (GPU by local rank, else cpu), cpu, cuda:N")
    p.add_argument("--check-manifest", default="/capstor/scratch/cscs/fsimin/apertus_daisy/prep/manifest.json")
    p.add_argument("--check-chunks", type=int, default=24)
    p.add_argument("--check-rows", type=int, default=4096)
    p.add_argument("--align-rows", type=int, default=6, help="checkalign: sampled rows per dataset")
    p.add_argument("--tokenizer", default="/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy/tokenizers/"
                                          "apertus-mul-200k")
    p.add_argument("--mmbert", default="jhu-clsp/mmBERT-base", help="checkalign: HF id (HF_HOME cache) or directory")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"manifest": stage_manifest, "checkalign": stage_checkalign, "scan": stage_scan, "checkscore": stage_checkscore,
     "merge": stage_merge,
     "phistats": stage_phistats, "targets": stage_targets, "include": stage_include,
     "targets_mix": stage_targets_mix}[a.stage](a)


if __name__ == "__main__":
    main()
