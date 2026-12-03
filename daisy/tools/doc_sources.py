"""Where the target and held-out documents come from (2026-11-28, for the target's language composition).

For every document of prep/chosen_docs.npz (target, heldout_hq, heldout_nat: (dataset index in manifest order, global
row)) this reads the dataset's `root` view at that row -- the datastore's provenance columns (source_unit, source_root,
source_row: the upstream file / subset the document came from, e.g. a FineWeb2 language subset) -- and decodes the start
of the document's tokens from the files the prep wrote (targets/hq/hq_tNN/train.bin in target order; heldout/<set>/<cat>/
train.bin in the order build_pool.stage_targets wrote them). The root view is row-aligned with the tokens view (same
row count per dataset, checked).

  python daisy/tools/doc_sources.py --prep PREP --out PREP/doc_sources.jsonl [--chars 600] [--threads 16]

One JSON line per document: set, k (index within the set), dataset, row, the root's source_* columns, n_tokens,
text (the first --chars characters of the decoded document).
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from daisy.tools.build_pool import _category  # noqa: E402

SETS = ("target", "heldout_hq", "heldout_nat")


def task_tokens(d):
    """token arrays of one written task / held-out directory (train.bin + train.len), in written order"""
    lens = np.load(open(os.path.join(d, "train.len"), "rb"))
    toks = np.fromfile(os.path.join(d, "train.bin"), dtype=np.uint32)
    assert len(toks) == lens.sum(), d
    offs = np.concatenate([[0], np.cumsum(lens)])
    return [toks[offs[i]:offs[i + 1]] for i in range(len(lens))]


def doc_tokens(prep, names, chosen):
    """set -> list of token arrays aligned with chosen[set]"""
    out = {}
    tasks = sorted(x for x in os.listdir(os.path.join(prep, "targets", "hq")) if x.startswith("hq_t"))
    out["target"] = [t for x in tasks for t in task_tokens(os.path.join(prep, "targets", "hq", x))]
    for s, sub in (("heldout_hq", "hq"), ("heldout_nat", "nat")):
        pairs = chosen[s]
        cats = np.array([_category(names[int(d)]) for d, _ in pairs])
        toks = [None] * len(pairs)
        for c in sorted(set(cats.tolist())):
            sel = np.flatnonzero(cats == c)
            tk = task_tokens(os.path.join(prep, "heldout", sub, c))
            assert len(tk) == len(sel), (s, c, len(tk), len(sel))
            for j, t in zip(sel, tk):
                toks[j] = t
        out[s] = toks
    for s in SETS:
        assert len(out[s]) == len(chosen[s]), s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy/tokenizers/apertus-mul-200k")
    ap.add_argument("--chars", type=int, default=600)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.prep, "manifest.json")))
    names = [d["name"] for d in man["datasets"]]
    chosen = np.load(os.path.join(a.prep, "chosen_docs.npz"))
    toks = doc_tokens(a.prep, names, chosen)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.tokenizer, "tokenizer.json"))

    want = {}                                   # dataset index -> [(set, k, row)]
    for s in SETS:
        for k, (d, r) in enumerate(chosen[s]):
            want.setdefault(int(d), []).append((s, k, int(r)))

    def one_dataset(di):
        rd = os.path.join(man["root"], names[di], "root")
        files = sorted(x for x in os.listdir(rd) if x.endswith(".parquet"))
        pfs = [pq.ParquetFile(os.path.join(rd, x)) for x in files]
        starts = np.concatenate([[0], np.cumsum([p.metadata.num_rows for p in pfs])]).astype(np.int64)
        assert starts[-1] == man["datasets"][di]["rows"], (names[di], starts[-1], man["datasets"][di]["rows"])
        cols = [c for c in pfs[0].schema_arrow.names if c.startswith("source_")]
        groups = {}                             # (file, row group) -> [(set, k, row, offset in group)]
        for s, k, r in want[di]:
            fi = int(np.searchsorted(starts, r, side="right") - 1)
            off = r - int(starts[fi])
            md = pfs[fi].metadata
            g0 = np.concatenate([[0], np.cumsum([md.row_group(g).num_rows for g in range(md.num_row_groups)])])
            g = int(np.searchsorted(g0, off, side="right") - 1)
            groups.setdefault((fi, g), []).append((s, k, r, off - int(g0[g])))
        recs = []
        for (fi, g), items in sorted(groups.items()):
            t = pfs[fi].read_row_group(g, columns=cols)
            for s, k, r, o in items:
                recs.append({"set": s, "k": k, "dataset": names[di], "row": r,
                             **{c: t.column(c)[o].as_py() for c in cols}})
        return recs

    with ThreadPoolExecutor(a.threads) as ex:
        recs = [r for part in ex.map(one_dataset, sorted(want)) for r in part]
    for rec in recs:
        t = toks[rec["set"]][rec["k"]]
        rec["n_tokens"] = int(len(t))
        rec["text"] = tok.decode(t[:max(64, a.chars // 2)].tolist(), skip_special_tokens=True)[:a.chars]
    recs.sort(key=lambda r: (SETS.index(r["set"]), r["k"]))
    with open(a.out + ".tmp", "w") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"{len(recs)} documents -> {a.out}; source columns: {sorted(k for k in recs[0] if k.startswith('source_'))}")
    for rec in recs[:3] + [r for r in recs if r["dataset"].startswith(("fineweb2", "hplt", "finetranslations"))][:6]:
        print({k: (v[:80] if isinstance(v, str) else v) for k, v in rec.items()})


if __name__ == "__main__":
    main()
