"""Domain quality scores for the three-domain target (web / math / code), on compute nodes only.

The current HQ target uses one classifier (multilingual FineWeb-Edu, mfwedu >= 3) for every document, so code is
almost absent from it (The Stack's edu median is 1.26). The mixed target scores each domain with its own classifier:
  web   (web_en_other + multilingual datasets)  mfwedu, already in OUT/docs/<dataset>.npz (build_pool.py scan)
  math  (math datasets)                          mFineMath: MLP 768-3072-3072-1 on the stored mmBERT vectors
                                                 (Olivia-umich/mfinemath-classifier = run all_s0; FineMath 0-5 scale,
                                                 3+ = score >= 2.5, 4+ = score >= 3.5)
  code  (code datasets)                          Stackifiers-repo (Machacini/stackifiers-repo, revision mmbert-base): a
                                                 fully fine-tuned mmBERT-base on the document text, five 0-5 scores
                                                 (pretraining_value, repo_quality, coding_standard, difficulty,
                                                 educational_value); full context, 8,192-token chunks averaged

Stages (OUT = a build_pool.py preparation directory with manifest.json and docs/<dataset>.npz):
  fetch      HF snapshots of both classifiers at pinned commits (STORE/models, domain_classifiers.json)
  peek       first characters and lengths of a few root texts per code dataset -> stdout
  math       mFineMath for every document of the math datasets -> OUT/domain/math/parts/<unit>.npz
  code       Stackifiers for every document of the code datasets, one unit per root-view row group
             -> OUT/domain/code/parts/<unit>.npz (resumable: finished units are skipped; --task/--ntasks split)
  codecheck  this file's batched scorer (bf16 encoder, length-sorted chunk batches) against the model's own predict()
             (fp32) on sampled documents -> OUT/domain/codecheck.json; exit 5 when they disagree
  codebench  throughput of the batched scorer on the first --bench-units units of the largest code dataset
  merge      parts -> OUT/domain/<kind>/<dataset>.npy (float16, global row order; code: (rows, 5)) and
             OUT/domain/<kind>_info.json (coverage, quantiles, documents and tokens above the thresholds)
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from daisy.pool import PHI_DIM, Pool  # noqa: E402
from daisy.tools.build_pool import _category, _mm_rows, _root_view  # noqa: E402

STORE = "/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy"
MFINEMATH = f"{STORE}/models/mfinemath-classifier"            # HF snapshot of Olivia-umich/mfinemath-classifier
STACKIFIERS = f"{STORE}/models/stackifiers-repo-mmbert-base"   # HF snapshot of Machacini/stackifiers-repo@mmbert-base
METRICS = ("pretraining_value", "repo_quality", "coding_standard", "difficulty", "educational_value")


def _device(a):
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    return f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % torch.cuda.device_count()}"


def _save_npz(path, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + ".tmp.npz", **kw)
    os.replace(path + ".tmp.npz", path)


def _datasets(pool, kind):
    return [di for di, n in enumerate(pool.names) if _category(n) == kind]


# ---------------------------------------------------------------- math (mFineMath on the stored mmBERT vectors)

def load_mfinemath(path, device):
    import torch
    sd = torch.load(os.path.join(path, "model.pt"), weights_only=True, map_location="cpu")
    net = torch.nn.Sequential(torch.nn.Linear(PHI_DIM, 3072), torch.nn.ReLU(), torch.nn.Linear(3072, 3072),
                              torch.nn.ReLU(), torch.nn.Linear(3072, 1))
    net.load_state_dict({k.replace("classifier.", "", 1): v for k, v in sd.items()})
    return net.eval().to(device)


def stage_math(a):
    import torch
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    dev = _device(a)
    net = load_mfinemath(a.mfinemath, dev)
    dsets = set(_datasets(pool, "math"))
    units = [c for c in range(len(pool.chunks)) if pool.chunk_rows(c)[0] in dsets]
    mine = units[a.task::a.ntasks]
    t0, done = time.time(), 0
    for c in mine:
        di, r0, r1 = pool.chunk_rows(c)
        p = os.path.join(a.out, "domain", "math", "parts", f"{pool.names[di]}_{r0:012d}.npz")
        if os.path.exists(p):
            continue
        v = _mm_rows(pool, di, r0, r1)
        out = []
        with torch.no_grad():
            for i in range(0, len(v), 8192):
                x = torch.from_numpy(np.ascontiguousarray(v[i:i + 8192])).to(dev)
                out.append(net(x).squeeze(-1).float().cpu().numpy())
        s = np.concatenate(out) if out else np.zeros(0, np.float32)
        _save_npz(p, dataset=pool.names[di], r0=r0, scores=s.astype(np.float16)[:, None])
        done += 1
        if done % 20 == 0:
            print(f"[math {a.task}] {done}/{len(mine)} chunks, {time.time() - t0:.0f} s", flush=True)
    print(f"[math {a.task}] done: {len(mine)} chunks", flush=True)


# ---------------------------------------------------------------- code (Stackifiers on the root text)

def load_stackifiers(path, device, dtype="bf16", attn="sdpa"):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModel.from_pretrained(path, trust_remote_code=True, attn_implementation=attn).to(device).eval()
    if dtype == "bf16":
        model.backbone.to(torch.bfloat16)      # the head keeps fp32 (it casts its input to fp32 itself)
    chunk_ids = sys.modules[type(model).__module__].chunk_ids     # the model's own chunking and special tokens
    return tok, model, chunk_ids


def code_units(pool, dsets):
    """(dataset index, root file index, row group, global r0, r1) for every row group of the root views."""
    units = []
    for di in dsets:
        rv = _root_view(pool, di)
        for fi in range(len(rv.files)):
            starts = rv.rg[fi][1] if rv.rg[fi][0] == "var" else None
            assert starts is not None, "root views are addressed by explicit row-group sizes"
            for g in range(len(starts) - 1):
                f0 = int(rv.file_start[fi])
                units.append((di, fi, g, f0 + int(starts[g]), f0 + int(starts[g + 1])))
    return units


def tokenize_unit(tok, chunk_ids, texts, max_length):
    """-> (chunks: list of (owner, ids), weights float32, n_tokens per doc int64, empty mask)."""
    empty = np.array([not (isinstance(t, str) and t.strip()) for t in texts])
    enc = tok([t if not e else "x" for t, e in zip(texts, empty)], add_special_tokens=False,
              truncation=False)["input_ids"]
    chunks, weights, ntok = [], [], np.zeros(len(texts), np.int64)
    for i, ids in enumerate(enc):
        if empty[i]:
            continue
        ntok[i] = len(ids)
        seqs, ws = chunk_ids(ids, tok, max_length)
        for s, w in zip(seqs, ws):
            chunks.append((i, s))
            weights.append(w)
    return chunks, np.array(weights, np.float32), ntok, empty


def score_chunks(model, tok, chunks, weights, n_docs, device, budget, max_batch):
    """Content-token-weighted mean of the chunk features per document, then the model's head (as predict())."""
    import torch
    H = model.head.output.in_features
    feats = torch.zeros((n_docs, H), device=device, dtype=torch.float32)
    tots = torch.zeros((n_docs, 1), device=device, dtype=torch.float32)
    order = sorted(range(len(chunks)), key=lambda j: -len(chunks[j][1]))
    pad = tok.pad_token_id
    i = 0
    with torch.inference_mode():
        while i < len(order):
            width = len(chunks[order[i]][1])
            n = max(1, min(max_batch, budget // max(width, 1)))
            js = order[i:i + n]
            ids = np.full((len(js), width), pad, np.int64)
            mask = np.zeros((len(js), width), np.int64)
            for k, j in enumerate(js):
                s = chunks[j][1]
                ids[k, :len(s)] = s
                mask[k, :len(s)] = 1
            ids_t = torch.from_numpy(ids).to(device, non_blocking=True)
            mask_t = torch.from_numpy(mask).to(device, non_blocking=True)
            pooled = model._encode(ids_t, mask_t).float()
            own = torch.tensor([chunks[j][0] for j in js], device=device, dtype=torch.long)
            w = torch.from_numpy(weights[js]).to(device)
            feats.index_add_(0, own, pooled * w[:, None])
            tots.index_add_(0, own, w[:, None])
            i += n
        return model.head(feats / tots.clamp_min(1)).float().cpu().numpy()


def _read_text(pool, unit, rv_cache):
    di, fi, g, r0, r1 = unit
    rv = rv_cache.get(di)
    if rv is None:
        rv = rv_cache[di] = _root_view(pool, di)
    col = rv.pf(fi).read_row_group(g, columns=["text"], use_threads=False).column(0).to_pylist()
    assert len(col) == r1 - r0, (pool.names[di], fi, g, len(col), r1 - r0)
    return col


def run_code(a, pool, units, tag):
    from concurrent.futures import ThreadPoolExecutor
    dev = _device(a)
    tok, model, chunk_ids = load_stackifiers(a.stackifiers, dev, a.dtype, a.attn)
    maxlen = int(model.config.max_length)
    rv_cache = {}

    def load(u):
        texts = _read_text(pool, u, rv_cache)
        return u, len(texts), tokenize_unit(tok, chunk_ids, texts, maxlen)

    todo = [u for u in units
            if not os.path.exists(os.path.join(a.out, "domain", "code", "parts", f"{pool.names[u[0]]}_{u[3]:012d}.npz"))
            or tag == "bench"]
    t0, ndoc, ntoks = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(load, todo[0]) if todo else None
        for k in range(len(todo)):
            u, n, (chunks, w, ntok, empty) = fut.result()
            if k + 1 < len(todo):
                fut = ex.submit(load, todo[k + 1])
            s = (score_chunks(model, tok, chunks, w, n, dev, a.budget, a.max_batch) if chunks
                 else np.zeros((n, 5), np.float32))
            s[empty] = np.nan
            ndoc += n
            ntoks += int(ntok.sum())
            if tag != "bench":
                _save_npz(os.path.join(a.out, "domain", "code", "parts", f"{pool.names[u[0]]}_{u[3]:012d}.npz"),
                          dataset=pool.names[u[0]], r0=u[3], scores=s.astype(np.float16), mmbert_tokens=ntok)
            dt = time.time() - t0
            print(f"[code {tag} {a.task}] unit {k + 1}/{len(todo)} {pool.names[u[0]]} rows {u[3]}-{u[4]}: "
                  f"{ndoc} docs, {ntoks / 1e6:.1f}M mmBERT tokens, {dt:.0f} s ({ntoks / max(dt, 1e-9):.0f} tok/s)",
                  flush=True)
    return ndoc, ntoks, time.time() - t0


def balance(pool, out, units, ntasks):
    """Longest-processing-time assignment of units to tasks by their tokens (OUT/docs lengths): trajectory datasets
    have few rows of up to a million tokens, so a round-robin split would leave some GPUs with far more work."""
    import heapq
    L = {}
    size = []
    for u in units:
        n = pool.names[u[0]]
        if n not in L:
            L[n] = np.concatenate([[0], np.cumsum(np.load(os.path.join(out, "docs", n + ".npz"))["len"].astype(np.int64))])
        size.append(int(L[n][u[4]] - L[n][u[3]]))
    heap = [(0, t) for t in range(ntasks)]
    assign = [[] for _ in range(ntasks)]
    for j in sorted(range(len(units)), key=lambda j: -size[j]):
        load, t = heapq.heappop(heap)
        assign[t].append(units[j])
        heapq.heappush(heap, (load + size[j], t))
    return assign, sorted(load for load, _ in heap)


def stage_code(a):
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    units = code_units(pool, _datasets(pool, "code"))
    assign, loads = balance(pool, a.out, units, a.ntasks)
    if a.task == 0:
        print(f"[code] {len(units)} units over {a.ntasks} tasks; tokens per task {loads[0] / 1e9:.2f}B .. "
              f"{loads[-1] / 1e9:.2f}B", flush=True)
    run_code(a, pool, sorted(assign[a.task], key=lambda u: (u[0], u[3])), "run")
    print(f"[code {a.task}] done", flush=True)


def stage_codebench(a):
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    code = _datasets(pool, "code")
    big = max(code, key=lambda di: int(pool.ds[di]["rows"]))
    units = code_units(pool, [big])
    nd, nt, dt = run_code(a, pool, units[:a.bench_units], "bench")
    allu = code_units(pool, code)
    rows = sum(u[4] - u[3] for u in allu)
    rec = {"dataset": pool.names[big], "units": a.bench_units, "docs": nd, "mmbert_tokens": nt, "seconds": dt,
           "docs_per_s": nd / dt, "tokens_per_s": nt / dt, "code_units_total": len(allu), "code_docs_total": rows,
           "gpu_hours_est_by_docs": rows / (nd / dt) / 3600, "budget": a.budget, "dtype": a.dtype, "attn": a.attn}
    print(json.dumps(rec, indent=1), flush=True)
    with open(os.path.join(a.out, "domain", "codebench.json"), "w") as f:
        json.dump(rec, f, indent=1)


def stage_codecheck(a):
    import torch
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    dev = _device(a)
    tok, fast, chunk_ids = load_stackifiers(a.stackifiers, dev, a.dtype, a.attn)
    _, ref, _ = load_stackifiers(a.stackifiers, dev, "fp32", "sdpa")
    rng = np.random.default_rng(7)
    texts, names = [], []
    for di in _datasets(pool, "code"):
        us = code_units(pool, [di])
        u = us[int(rng.integers(len(us)))]
        col = _read_text(pool, u, {})
        k = 24 if pool.names[di].startswith("stack@") else 4
        for j in rng.choice(len(col), size=min(k, len(col)), replace=False):
            if isinstance(col[j], str) and col[j].strip():
                texts.append(col[j])
                names.append(pool.names[di])
    chunks, w, ntok, _ = tokenize_unit(tok, chunk_ids, texts, int(fast.config.max_length))
    s_fast = score_chunks(fast, tok, chunks, w, len(texts), dev, a.budget, a.max_batch)
    s_ref = []
    for t in texts:
        r = ref.predict(t, tokenizer=tok, chunk_batch_size=4)
        s_ref.append([r[m] for m in METRICS])
    s_ref = np.array(s_ref, np.float32)
    d = np.abs(s_fast - s_ref)

    def spearman(x, y):
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1])

    rec = {"docs": len(texts), "datasets": {n: names.count(n) for n in sorted(set(names))},
           "mmbert_tokens_median": float(np.median(ntok)), "mmbert_tokens_max": int(ntok.max()),
           "max_abs_diff": {m: float(d[:, i].max()) for i, m in enumerate(METRICS)},
           "mean_abs_diff": {m: float(d[:, i].mean()) for i, m in enumerate(METRICS)},
           "spearman": {m: spearman(s_fast[:, i], s_ref[:, i]) for i, m in enumerate(METRICS)},
           "ref_educational_value": [round(float(x), 3) for x in s_ref[:, 4]], "dtype": a.dtype, "attn": a.attn,
           "torch": torch.__version__}
    import transformers
    rec["transformers"] = transformers.__version__
    ok = max(rec["max_abs_diff"].values()) <= 0.1 and min(rec["spearman"].values()) >= 0.99
    rec["ok"] = bool(ok)
    print(json.dumps(rec, indent=1), flush=True)
    os.makedirs(os.path.join(a.out, "domain"), exist_ok=True)
    with open(os.path.join(a.out, "domain", "codecheck.json"), "w") as f:
        json.dump(rec, f, indent=1)
    if not ok:
        print("codecheck FAILED")
        sys.exit(5)


def stage_peek(a):
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    for di in _datasets(pool, "code"):
        u = code_units(pool, [di])[0]
        col = _read_text(pool, u, {})
        lens = [len(t) for t in col if isinstance(t, str)]
        print(f"===== {pool.names[di]}: unit rows {u[4] - u[3]}, chars median {np.median(lens):.0f} max {max(lens)}")
        for t in col[:2]:
            print(repr(t[:700]))
            print("-----")


# ---------------------------------------------------------------- fetch

def stage_fetch(a):
    """HF snapshots of both classifiers at pinned commits -> --stackifiers / --mfinemath dirs + domain_classifiers.json."""
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    path = os.path.join(os.path.dirname(a.stackifiers), "domain_classifiers.json")
    rec = json.load(open(path)) if os.path.exists(path) else {}
    for repo, rev, d in ((f"Machacini/stackifiers-repo", a.stackifiers_revision, a.stackifiers),
                         ("Olivia-umich/mfinemath-classifier", "main", a.mfinemath)):
        sha = api.model_info(repo, revision=rev).sha
        snapshot_download(repo, revision=sha, local_dir=d)
        rec[repo if repo.endswith("classifier") else f"{repo}@{rev}"] = {"revision": rev, "sha": sha, "dir": d}
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1), flush=True)


# ---------------------------------------------------------------- merge

def stage_merge(a):
    pool = Pool(os.path.join(a.out, "manifest.json"), cap=1 << 30)
    for kind, k, thr, col in (("math", 1, a.math_min, 0), ("code", 5, a.code_min, METRICS.index(a.code_metric))):
        pdir = os.path.join(a.out, "domain", kind, "parts")
        if not os.path.isdir(pdir):
            continue
        info = {"threshold": thr, "metric": "mfinemath" if kind == "math" else a.code_metric,
                "min_doc_tokens": a.min_doc_tokens, "datasets": {}}
        parts = {}
        for f in sorted(os.listdir(pdir)):
            if f.endswith(".npz") and not f.endswith(".tmp.npz"):
                p = np.load(os.path.join(pdir, f))
                parts.setdefault(str(p["dataset"]), []).append((int(p["r0"]), p["scores"]))
        for di in _datasets(pool, kind):
            n = pool.names[di]
            L = np.load(os.path.join(a.out, "docs", n + ".npz"))["len"]
            arr = np.full((len(L), k), np.nan, np.float16)
            for r0, s in parts.get(n, []):
                arr[r0:r0 + len(s)] = s
            filled = int(np.isfinite(arr[:, 0]).sum())
            np.save(os.path.join(a.out, "domain", kind, n + ".npy"), arr if k > 1 else arr[:, 0])
            x = arr[:, col].astype(np.float32)
            ok = np.isfinite(x)
            hq = ok & (x >= thr) & (L >= a.min_doc_tokens)
            info["datasets"][n] = {"rows": int(len(L)), "scored": filled, "coverage": filled / max(len(L), 1),
                                   "quantiles": {q: float(np.nanquantile(x, q)) if ok.any() else None
                                                 for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)},
                                   "hq_docs": int(hq.sum()), "hq_tokens": int(L[hq].sum()), "tokens": int(L.sum())}
            print(kind, n, info["datasets"][n], flush=True)
        tot = info["datasets"].values()
        info["hq_docs"] = sum(d["hq_docs"] for d in tot)
        info["hq_tokens"] = sum(d["hq_tokens"] for d in tot)
        info["coverage"] = sum(d["scored"] for d in tot) / max(sum(d["rows"] for d in tot), 1)
        with open(os.path.join(a.out, "domain", f"{kind}_info.json"), "w") as f:
            json.dump(info, f, indent=1)
        print(kind, {k_: v for k_, v in info.items() if k_ != "datasets"}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fetch", "peek", "math", "code", "codecheck", "codebench", "merge"])
    p.add_argument("--out", required=True)
    p.add_argument("--task", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    p.add_argument("--ntasks", type=int, default=int(os.environ.get("SLURM_NTASKS", 1)))
    p.add_argument("--mfinemath", default=MFINEMATH)
    p.add_argument("--stackifiers", default=STACKIFIERS)
    p.add_argument("--stackifiers-revision", default="mmbert-base", help="fetch: branch of Machacini/stackifiers-repo")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--budget", type=int, default=65536, help="padded tokens per encoder batch")
    p.add_argument("--max-batch", type=int, default=256)
    p.add_argument("--bench-units", type=int, default=2)
    p.add_argument("--math-min", type=float, default=3.5, help="merge: HQ math = mFineMath >= this (FineMath 4+)")
    p.add_argument("--code-min", type=float, default=3.0, help="merge: HQ code = code metric >= this")
    p.add_argument("--code-metric", default="educational_value", choices=METRICS)
    p.add_argument("--min-doc-tokens", type=int, default=64)
    a = p.parse_args()
    {"fetch": stage_fetch, "peek": stage_peek, "math": stage_math, "code": stage_code, "codecheck": stage_codecheck,
     "codebench": stage_codebench, "merge": stage_merge}[a.stage](a)


if __name__ == "__main__":
    main()
