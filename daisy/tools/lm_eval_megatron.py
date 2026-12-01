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

Generation (2026-12-01; GSM8K, MATH, HumanEval, MBPP): generate_until runs greedy decoding with Megatron's own dynamic
inference engine (KV cache for the global-attention layers, recurrent state for the KDA layers; the swiss-ai harness
fork's megatron_lm backend does the same). Each prompt is BOS + context, as in training. Decoding stops at the task's
stop strings, at EOS, or after max_gen_toks (the task's, else 256). Before the tasks, a second self-check
(--lmeval-gen-check) decodes a few prompts with the engine and feeds prompt + generated tokens through the packed
scoring path above: the argmax there must equal the engine's token at >= 90% of the positions (bf16 near-ties aside).
--lmeval-fewshot -1 uses each task's own number of shots (GSM8K 5, Minerva MATH 4, MBPP 3, HumanEval 0); the metric
of a filtered output is stored as METRIC/FILTER (gsm8k: exact_match/strict-match, exact_match/flexible-extract).
--lmeval-samples N writes the first N samples of every (sub)task (prompt tail, output, target, metrics) next to the
JSON, as OUT.samples.jsonl.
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
    g.add_argument("--lmeval-fewshot", type=int, default=0, help="shots per task (-1 = the task's own default)")
    g.add_argument("--lmeval-unsafe-code", action="store_true", help="allow tasks that run generated code")
    g.add_argument("--lmeval-samples", type=int, default=0, help="samples per (sub)task written to OUT.samples.jsonl")
    g.add_argument("--lmeval-gen-check", action="store_true", help="generation self-check before the tasks")
    g.add_argument("--lmeval-gen-buffer-gb", type=float, default=30.0, help="dynamic engine KV + KDA state memory")
    g.add_argument("--lmeval-gen-chunk", type=int, default=1024, help="prompts handed to the engine at once")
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
    def __init__(self, model, tokenizer, seq, gen_buffer_gb=30.0, gen_chunk=1024):
        super().__init__()
        self.model, self.tokenizer, self.seq = model, tokenizer, int(seq)
        self.rows_run = 0
        self.gen_buffer_gb, self.gen_chunk = float(gen_buffer_gb), int(gen_chunk)
        self._engine = None
        self.gen_tokens = 0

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
        return 256                      # lm-eval's default when a task sets no max_gen_toks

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

    @torch.no_grad()
    def teacher_forced_argmax(self, items):
        """items: [(seq tokens, n)] -> per item the argmax token at each of the last n positions' predecessors, i.e.
        what greedy decoding would pick for the last n tokens given everything before them (one packed forward)."""
        W = self.seq + 1
        row = np.full(W, EOS, dtype=np.int64)
        slot = np.full(W, -1, dtype=np.int32)
        pos, a = [], 0
        for k, (s, n) in enumerate(items):
            row[a:a + len(s)] = s
            slot[a:a + len(s)] = k
            pos.append((a + len(s) - n - 1, a + len(s) - 1))
            a += len(s)
        batch, _ = rows_to_batch(row[None], slot[None])
        tokens, labels, loss_mask, attention_mask, position_ids, padding_mask, psp = pg.get_batch(iter([batch]), None)
        logits = self.model(tokens, position_ids, attention_mask, labels=None, padding_mask=padding_mask,
                            packed_seq_params=psp)
        logits = logits.reshape(-1, logits.shape[-1])
        return [logits[p:q].argmax(-1).tolist() for p, q in pos]

    def engine(self):
        """Megatron's dynamic inference engine around the loaded model (built once)."""
        if self._engine is None:
            from megatron.core.inference.config import InferenceConfig, KDAInferenceStateConfig
            from megatron.core.inference.contexts import DynamicInferenceContext
            from megatron.core.inference.engines import DynamicInferenceEngine
            from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
                GPTInferenceWrapper)
            from megatron.core.inference.text_generation_controllers.text_generation_controller import (
                TextGenerationController)
            from megatron.training import get_tokenizer

            cfg = InferenceConfig(block_size_tokens=256, buffer_size_gb=self.gen_buffer_gb,
                                  max_sequence_length=self.seq, materialize_only_last_token_logits=True,
                                  kda_inference_state_config=KDAInferenceStateConfig.from_model(self.model))
            ctx = DynamicInferenceContext(self.model.config, cfg)
            ctrl = TextGenerationController(GPTInferenceWrapper(self.model, ctx), get_tokenizer())
            # The engine tokenizes stop words with controller.tokenize_prompt (Megatron's tokenizer wrapper) and
            # matches them against the generated token ids. In the first smoke tests no request ever stopped (every
            # one ran to max_gen_toks although its text held a stop string): stop words are tokenized here the way
            # the prompts are (HF encode, no special tokens), and both versions are logged once.
            meg = ctrl.tokenize_prompt
            hf = lambda tokenizer, text, add_BOS=False: self.tok_encode(text)  # noqa: E731
            for s in ("Question:", "\n\nQuestion:", "\ndef", "[DONE]", "Problem:"):
                print(f"[lm_eval] stop word {s!r}: megatron {meg(ctrl.tokenizer, s, add_BOS=False)} "
                      f"hf {hf(None, s)}", flush=True)
            ctrl.tokenize_prompt = hf
            self._engine = DynamicInferenceEngine(ctrl, ctx)
            print(f"[lm_eval] dynamic inference engine: {self.gen_buffer_gb:g} GB buffer, max_requests "
                  f"{getattr(ctx, 'max_requests', '?')}, max_tokens {getattr(ctx, 'max_tokens', '?')}", flush=True)
        return self._engine

    def greedy(self, prompts, n, until=()):
        """Greedy continuations of token-list prompts (BOS included): [(generated token ids, text cut at the first
        stop string)]. The engine stops at EOS, a stop string or n tokens."""
        from megatron.core.inference.sampling_params import SamplingParams

        # the engine matches stop words as token sequences (the stop string tokenized alone); in context the string
        # often merges with the whitespace before it (" Question", "\nQuestion"), so the common prefixed forms are
        # stops too: each contains the stop string, and the text is cut at its first occurrence below anyway
        stops = list(dict.fromkeys(v for s in until if s for v in (s, " " + s, "\n" + s, "\n\n" + s)))
        sp = SamplingParams(temperature=1.0, top_k=1, top_p=0.0, num_tokens_to_generate=int(n), termination_id=EOS,
                            stop_words=stops or None)
        out = []
        for c0 in range(0, len(prompts), self.gen_chunk):
            recs = self.engine().generate(prompts=[list(map(int, p)) for p in prompts[c0:c0 + self.gen_chunk]],
                                          sampling_params=sp)
            for rec in recs:
                toks = [int(t) for t in rec.merge().generated_tokens]
                self.gen_tokens += len(toks)
                text = self.tok_decode(toks)
                cut = [text.find(s) for s in until if s and s in text]
                out.append((toks, text[:min(cut)] if cut else text))
        return out

    def generate_until(self, requests, disable_tqdm=False):
        reqs = [r.args for r in requests]
        out = [None] * len(reqs)
        groups = {}
        for i, (ctx, kw) in enumerate(reqs):
            kw = dict(kw or {})
            until = kw.get("until") or []
            until = [until] if isinstance(until, str) else list(until)
            n = int(kw.get("max_gen_toks", self.max_gen_toks))
            if kw.get("do_sample") or float(kw.get("temperature", 0.0) or 0.0) > 0.0:
                raise ValueError(f"greedy decoding only, got {kw}")
            groups.setdefault((tuple(until), n), []).append(i)
        t0, g0 = time.time(), self.gen_tokens
        for (until, n), idx in groups.items():
            prompts = []
            for i in idx:
                t = [BOS] + self.tok_encode(reqs[i][0])
                keep = self.seq - n                      # prompt + generation must fit the engine's max length
                if len(t) > keep:
                    t = t[:1] + t[len(t) - keep + 1:]
                prompts.append(t)
            for i, (_, text) in zip(idx, self.greedy(prompts, n, until)):
                out[i] = text
                if self.cache_hook is not None:
                    self.cache_hook.add_partial("generate_until", reqs[i], text)
            dt = time.time() - t0
            print(f"[lm_eval] generated {len(idx)} requests (max {n} tokens, stop {list(until)}): "
                  f"{self.gen_tokens - g0} tokens in {dt:.0f} s", flush=True)
        return out


def gen_self_check(lm, n=48):
    """Engine greedy decoding vs the packed scoring path, teacher-forced on the engine's own output."""
    texts = ["Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
             "How many clips did Natalia sell altogether in April and May?\nAnswer:",
             "def is_prime(n):\n    \"\"\"Return True if n is a prime number.\"\"\"\n",
             "The theory of general relativity states that",
             "Die Alpen sind ein Hochgebirge in"]
    prompts = [[BOS] + lm.tok_encode(t) for t in texts]
    gens = lm.greedy(prompts, n)
    items = [(p + g, len(g)) for p, (g, _) in zip(prompts, gens) if len(g) > 0]
    tf = lm.teacher_forced_argmax(items)
    agree = tot = 0
    for (s, k), am, t in zip(items, tf, texts):
        g = s[-k:]
        same = sum(int(a == b) for a, b in zip(am, g))
        agree, tot = agree + same, tot + k
        print(f"[lm_eval] gen-check {same}/{k} tokens agree  {t[:40]!r} -> {lm.tok_decode(g)[:80]!r}", flush=True)
    frac = agree / max(tot, 1)
    print(f"[lm_eval] gen-check: engine vs packed forward agree on {agree}/{tot} = {frac:.3f} of generated tokens",
          flush=True)
    if tot == 0 or frac < 0.9:
        raise SystemExit(f"generation self-check failed: agreement {frac:.3f}")
    return frac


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
    lm = MegatronLM(net, tok, args.seq_length, args.lmeval_gen_buffer_gb, args.lmeval_gen_chunk)
    t0 = time.time()
    diff = self_check(lm)
    gen_agree = gen_self_check(lm) if args.lmeval_gen_check else None
    fewshot = None if args.lmeval_fewshot < 0 else args.lmeval_fewshot      # None: each task's own default
    code = os.path.join(os.path.dirname(args.load.rstrip("/")), "code.json")
    res = {"_meta": {"run": args.lmeval_run, "load": args.load, "step": int(iteration),
                     "code": json.load(open(code)).get("commit") if os.path.exists(code) else None,
                     "lm_eval": getattr(lm_eval, "__version__", "?"), "harness": os.environ.get("LMEVAL_HARNESS", ""),
                     "limit": args.lmeval_limit or None,
                     "num_fewshot": "task default" if fewshot is None else fewshot, "bos_prefix": True,
                     "seq": args.seq_length, "self_check_max_diff": diff, "gen_check_agreement": gen_agree,
                     "decoding": "greedy, Megatron dynamic inference engine" if args.lmeval_gen_check else None,
                     "params": sum(p.numel() for p in net.parameters())},
           "_groups": {}}
    samples_out = args.lmeval_out[:-5] + ".samples.jsonl" if args.lmeval_out.endswith(".json") else None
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
        t0, r0, g0 = time.time(), lm.rows_run, lm.gen_tokens
        kw = {"confirm_run_unsafe_code": True} if args.lmeval_unsafe_code else {}
        r = lm_eval.simple_evaluate(model=lm, tasks=[task], num_fewshot=fewshot, batch_size=1, limit=lim or None,
                                    log_samples=args.lmeval_samples > 0, **kw)
        nsamp = r.get("n-samples", {})
        nshot = r.get("n-shot", {})
        for name, block in r["results"].items():
            m = {}
            for k, v in block.items():                  # "acc,none" -> acc; "exact_match,strict-match" -> keep filter
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    met, _, flt = k.partition(",")
                    m[met if flt in ("", "none") else f"{met}/{flt}"] = float(v)
            m["n"] = int(nsamp.get(name, {}).get("effective", -1))
            if name in nshot:
                m["num_fewshot"] = nshot[name]
            res[name] = m
        if samples_out and args.lmeval_samples > 0:
            with open(samples_out, "a") as f:
                for name, ss in (r.get("samples") or {}).items():
                    for s in ss[:args.lmeval_samples]:
                        a = s.get("arguments")
                        prompt = a[0][0] if a and isinstance(a[0], (list, tuple)) else str(a)
                        f.write(json.dumps({
                            "run": args.lmeval_run, "step": int(iteration), "task": name, "doc_id": s.get("doc_id"),
                            "filter": s.get("filter"), "prompt_tail": str(prompt)[-400:],
                            "resp": str((s.get("resps") or [[""]])[0][0])[:3000],
                            "filtered": str(s.get("filtered_resps"))[:1000], "target": str(s.get("target"))[:1000],
                            "metrics": {k: s[k] for k in s.get("metrics", []) if k in s}}, default=str) + "\n")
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
                  "subtasks": len(subs.get(task, [])), "gen_tokens": lm.gen_tokens - g0})
        shown = ("acc", "acc_norm", "acc_stderr", "perplexity", "exact_match", "math_verify", "pass@1", "pass_at_1")
        print(f"[lm_eval] {task}: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()
                                                if isinstance(v, float) and k.split("/")[0] in shown)
              + f"  n={m['n']}  {m['seconds']:.0f} s, {m['rows']} rows, {m['gen_tokens']} generated tokens"
              + (f", {m['subtasks']} subtasks" if m["subtasks"] else "") + (f", limit {lim}" if lim else ""),
              flush=True)
        tmp = args.lmeval_out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, args.lmeval_out)


if __name__ == "__main__":
    main()
