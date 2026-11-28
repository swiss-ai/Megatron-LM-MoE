#!/usr/bin/env python
"""Zero-shot downstream accuracy of a DAiSY-on-Megatron checkpoint with EleutherAI lm-evaluation-harness (0.4.13).

No HF export (the KDA hybrid has no transformers class): Megatron itself builds the model from the run's pinned code
snapshot and its own training arguments (daisy/launch/lm_eval.sbatch takes them from train.sbatch's DRY_RUN) and loads
one checkpoint, on one GPU. `MegatronLM` (a TemplateLM, after DataJev's companion/eval/lm_eval_run.py) scores every
request from the model's logits: multiple choice and LAMBADA, no generation. Each request is one document, as in
training: BOS + context + continuation. Requests are packed into rows of seq tokens and kept apart by the document
masking training used (cu_seqlens: daisy.targets.rows_to_batch -> pretrain_gpt.get_batch, the held-out losses' path).
Prompts, normalization and metrics are the harness' own task YAMLs, so the numbers compare with published zero-shot
results. Before the tasks, a self-check scores a few requests packed together and each alone: the log-likelihoods
must agree (document masking really separates them).

  python daisy/tools/lm_eval_megatron.py <the run's Megatron + DAiSY args> --load EXP/ckpts --ckpt-step STEP \\
      --no-load-optim --no-load-rng --lmeval-out OUT.json [--lmeval-tasks T1,T2@N,...] [--lmeval-limit N]

A task may be a group (e.g. the swiss-ai harness fork's swissai_eval members m_arc, xnli, include_base_44): its
subtasks are scored with it and kept. T@N caps that task at N examples per subtask (first N, the same for every run).
The output JSON (rewritten after every task; a rerun skips the tasks it already holds) has per task and subtask the
harness metrics (acc, acc_norm, their stderr, perplexity) and n, per requested task also seconds and limit; _groups maps
groups to subtasks; _meta holds the run, checkpoint step, code commit, lm_eval version and harness (LMEVAL_HARNESS).
"""

import json
import math
import os
import sys
import time
from functools import partial

import numpy as np
import torch

import pretrain_gpt as pg
from lm_eval.api.model import TemplateLM
from megatron.core.enums import ModelType
from megatron.training import get_args
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.training.training import get_model
from model_provider import model_provider
from gpt_builders import gpt_builder
from pretrain_gpt_daisy import add_daisy_args

from daisy.targets import rows_to_batch

TASKS = "arc_easy,arc_challenge,piqa,sciq,hellaswag,winogrande,openbookqa,lambada_openai"
BOS, EOS = 1, 2                      # apertus-mul-200k; every training document starts with BOS (datastore tokens)


def add_args(parser):
    parser = add_daisy_args(parser)
    g = parser.add_argument_group(title="lm_eval")         # the checkpoint: Megatron's own --load + --ckpt-step
    g.add_argument("--lmeval-out", type=str, required=True)
    g.add_argument("--lmeval-tasks", type=str, default=TASKS)
    g.add_argument("--lmeval-limit", type=int, default=0, help="examples per task (0 = all)")
    g.add_argument("--lmeval-run", type=str, default="", help="run name for the output's _meta")
    return parser


def left_truncate(seq, n_cont, max_len):
    """Fit one request (BOS, context, continuation; n_cont = continuation tokens) into max_len tokens by dropping
    context tokens right after the BOS (at least one context token stays)."""
    over = len(seq) - max_len
    if over <= 0:
        return seq, n_cont
    n_ctx = len(seq) - n_cont - 1
    if over > n_ctx - 1:
        raise ValueError(f"continuation of {n_cont} tokens does not fit {max_len} tokens")
    return seq[:1] + seq[1 + over:], n_cont


class MegatronLM(TemplateLM):
    def __init__(self, model, tokenizer, seq):
        super().__init__()
        self.model, self.tokenizer, self.seq = model, tokenizer, int(seq)
        self.rows_run = 0

    @property
    def eot_token_id(self):
        return EOS

    @property
    def prefix_token_id(self):
        return BOS

    @property
    def max_length(self):
        return self.seq + 1             # a row holds seq + 1 tokens: seq inputs, the last token is only a label

    @property
    def max_gen_toks(self):
        return 0

    @property
    def batch_size(self):
        return 1

    @property
    def device(self):
        return torch.device("cuda")

    @property
    def rank(self):
        return 0

    @property
    def world_size(self):
        return 1

    def tok_encode(self, string, add_special_tokens=None, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=False)

    def tok_decode(self, tokens, skip_special_tokens=False):
        return self.tokenizer.decode(list(tokens), skip_special_tokens=skip_special_tokens)

    @torch.no_grad()
    def _score_row(self, items):
        """items: [(seq tokens, n_cont)] whose lengths sum to <= seq + 1 -> [(loglik, greedy)] from one forward."""
        W = self.seq + 1
        row = np.full(W, EOS, dtype=np.int64)
        slot = np.full(W, -1, dtype=np.int32)          # -1: filler segment after the last request
        pos, a = [], 0
        for k, (s, n_cont) in enumerate(items):
            n = len(s)
            row[a:a + n] = s
            slot[a:a + n] = k
            pos.append((a + n - n_cont - 1, a + n - 1))    # input positions predicting the continuation tokens
            a += n
        batch, _ = rows_to_batch(row[None], slot[None])
        tokens, labels, loss_mask, attention_mask, position_ids, padding_mask, psp = pg.get_batch(iter([batch]), None)
        logits = self.model(tokens, position_ids, attention_mask, labels=None, padding_mask=padding_mask,
                            packed_seq_params=psp)
        logits = logits.reshape(-1, logits.shape[-1])                 # (seq, vocab): MBS 1, THD flattened
        idx = torch.cat([torch.arange(p, q, device=logits.device) for p, q in pos])
        tgt = torch.from_numpy(row[1:]).to(logits.device)[idx]
        sel = logits[idx].float()
        lp = torch.log_softmax(sel, dim=-1).gather(1, tgt[:, None])[:, 0]
        hit = sel.argmax(-1) == tgt
        out, o = [], 0
        for p, q in pos:
            out.append((float(lp[o:o + q - p].sum()), bool(hit[o:o + q - p].all())))
            o += q - p
        self.rows_run += 1
        return out

    def _prepare(self, ctx, cont):
        ctx, cont = list(ctx), list(cont)
        if not ctx or ctx[0] != BOS:
            ctx = [BOS] + ctx
        return left_truncate(ctx + cont, len(cont), self.max_length)

    def _loglikelihood_tokens(self, requests, disable_tqdm=False, **kwargs):
        reqs = list(requests)
        prep = [(i, key) + self._prepare(ctx, cont) for i, (key, ctx, cont) in enumerate(reqs)]
        prep.sort(key=lambda t: -len(t[2]))                     # longest first, next-fit into rows
        out = [None] * len(reqs)
        W = self.seq + 1

        def flush(chunk):
            for (i, key, _, _), v in zip(chunk, self._score_row([(s, nc) for _, _, s, nc in chunk])):
                out[i] = v
                if key is not None and self.cache_hook is not None:
                    self.cache_hook.add_partial("loglikelihood", key, v)

        chunk, used = [], 0
        for t in prep:
            if used + len(t[2]) > W:
                flush(chunk)
                chunk, used = [], 0
            chunk.append(t)
            used += len(t[2])
        if chunk:
            flush(chunk)
        return out

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        from lm_eval import utils as U

        res = []
        for (string,) in [r.args for r in requests]:
            wins = [(None,) + w for w in map(U.make_disjoint_window, U.get_rolling_token_windows(
                token_list=self.tok_encode(string), prefix_token=self.prefix_token_id, max_seq_len=self.seq,
                context_len=1))]
            res.append(float(sum(ll for ll, _ in self._loglikelihood_tokens(wins, disable_tqdm=True))))
        return res

    def generate_until(self, requests, disable_tqdm=False):
        raise NotImplementedError("loglikelihood tasks only")


def self_check(lm):
    """Requests packed into one row vs each in its own row: equal log-likelihoods up to bf16 noise."""
    texts = ["The capital of France is", "Water boils at a temperature of", "In 1492, Columbus sailed",
             "Photosynthesis converts light energy into", "Die Hauptstadt der Schweiz ist", "def fibonacci(n):"]
    conts = [" Paris.", " 100 degrees Celsius.", " across the Atlantic Ocean.", " chemical energy.", " Bern.",
             "\n    return n"]
    items = [lm._prepare(lm.tok_encode(c), lm.tok_encode(k)) for c, k in zip(texts, conts)]
    packed = lm._score_row(items)
    alone = [lm._score_row([it])[0] for it in items]
    diff = max(abs(a[0] - b[0]) for a, b in zip(packed, alone))
    for t, k, (ll, g) in zip(texts, conts, alone):
        print(f"[lm_eval] self-check  {ll:8.3f}  greedy={g}  {t!r} -> {k!r}", flush=True)
    print(f"[lm_eval] self-check: max |packed - alone| log-likelihood = {diff:.4f}", flush=True)
    if diff > 0.1:
        raise SystemExit(f"self-check failed: packed and single-request log-likelihoods differ by {diff:.3f}")
    return diff


def main():
    import lm_eval
    from transformers import AutoTokenizer

    initialize_megatron(extra_args_provider=add_args, args_defaults={"tokenizer_type": "GPT2BPETokenizer"})
    args = get_args()
    assert args.ckpt_step, "--ckpt-step is required (evaluate a retained checkpoint, not the moving latest)"
    model = get_model(partial(model_provider, gpt_builder), ModelType.encoder_or_decoder, wrap_with_ddp=False)
    iteration, _ = load_checkpoint(model, None, None, strict=True)
    assert iteration == args.ckpt_step, (iteration, args.ckpt_step)
    net = model[0]
    net.eval()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_model)
    assert (tok.bos_token_id, tok.eos_token_id) == (BOS, EOS), (tok.bos_token_id, tok.eos_token_id)
    lm = MegatronLM(net, tok, args.seq_length)
    t0 = time.time()
    diff = self_check(lm)
    code = os.path.join(os.path.dirname(args.load.rstrip("/")), "code.json")
    res = {"_meta": {"run": args.lmeval_run, "load": args.load, "step": int(iteration),
                     "code": json.load(open(code)).get("commit") if os.path.exists(code) else None,
                     "lm_eval": getattr(lm_eval, "__version__", "?"), "harness": os.environ.get("LMEVAL_HARNESS", ""),
                     "limit": args.lmeval_limit or None, "num_fewshot": 0, "bos_prefix": True, "seq": args.seq_length,
                     "self_check_max_diff": diff, "params": sum(p.numel() for p in net.parameters())},
           "_groups": {}}
    # resume: keep the tasks a killed job already finished (same checkpoint, harness and global limit)
    if os.path.exists(args.lmeval_out):
        old = json.load(open(args.lmeval_out))
        om = old.get("_meta", {})
        if all(om.get(k) == res["_meta"][k] for k in ("step", "lm_eval", "harness", "limit")):
            res.update({k: v for k, v in old.items() if not k.startswith("_")})
            res["_groups"] = old.get("_groups", {})
    print(f"[lm_eval] {args.lmeval_run} step {iteration}, lm_eval {res['_meta']['lm_eval']} {res['_meta']['harness']}, "
          f"{res['_meta']['params'] / 1e9:.2f}B params, self-check {time.time() - t0:.0f} s", flush=True)
    # TASK or TASK@N (N examples per (sub)task, e.g. m_hellaswag@1000); a group is scored with all its subtasks and
    # every subtask's metrics are kept next to the group's (unweighted mean over subtasks, as the group YAML defines)
    for spec in [t.strip() for t in args.lmeval_tasks.split(",") if t.strip()]:
        task, lim = (spec.split("@") + [""])[:2]
        lim = int(lim) if lim else (args.lmeval_limit or 0)
        if task in res:
            print(f"[lm_eval] {task}: already in {args.lmeval_out}, skipped", flush=True)
            continue
        t0, r0 = time.time(), lm.rows_run
        r = lm_eval.simple_evaluate(model=lm, tasks=[task], num_fewshot=0, batch_size=1, limit=lim or None,
                                    log_samples=False)
        nsamp = r.get("n-samples", {})
        for name, block in r["results"].items():
            m = {k.split(",")[0]: float(v) for k, v in block.items()
                 if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))}
            m["n"] = int(nsamp.get(name, {}).get("effective", -1))
            res[name] = m
        subs = {g: list(s) for g, s in (r.get("group_subtasks") or {}).items() if s}
        res["_groups"].update(subs)
        groups = res["_groups"]

        def leaf_n(t):                                  # examples of a (nested) group = sum over its leaf tasks
            if t in groups:
                return sum(leaf_n(c) for c in groups[t])
            return max(0, res.get(t, {}).get("n", 0))
        for g in groups:
            if g in res and res[g].get("n", -1) < 0:
                res[g]["n"] = leaf_n(g)
        m = res.setdefault(task, {"n": -1})
        if m["n"] < 0:
            m["n"] = leaf_n(task)
        m.update({"seconds": round(time.time() - t0, 1), "rows": lm.rows_run - r0, "limit": lim or None,
                  "subtasks": len(subs.get(task, []))})
        print(f"[lm_eval] {task}: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items() if k in
                                                ("acc", "acc_norm", "acc_stderr", "perplexity"))
              + f"  n={m['n']}  {m['seconds']:.0f} s, {m['rows']} rows"
              + (f", {m['subtasks']} subtasks" if m["subtasks"] else "") + (f", limit {lim}" if lim else ""),
              flush=True)
        tmp = args.lmeval_out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, args.lmeval_out)


if __name__ == "__main__":
    main()
