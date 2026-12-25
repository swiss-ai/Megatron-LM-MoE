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

pass@k (2026-12-10; --lmeval-passk N, or LMEVAL_PASSK=N in the environment, so lm_eval.sbatch needs no change): every
problem of a (leaf) task is sampled N times (the task's prompt, shots, stop strings and max_gen_toks; temperature
--lmeval-temperature and nucleus --lmeval-top-p replace the task's greedy setting; the engine's sampling generator is
reseeded with --lmeval-sample-seed before each task). Each sample is scored on its own with the task's own filters and
process_results (gsm8k: exact_match per filter; minerva_math*: exact_match and math_verify) or, for code tasks
(unsafe_code: humaneval, mbpp), with the harness' code_eval metric on the task's own target (the tests) and filtered
candidate, all samples of a task in one call. pass@k for each k in --lmeval-passk-ks is the unbiased estimator of
Chen et al. (2021), 1 - C(n - c, k) / C(n, k) per problem (n samples, c correct), averaged over problems; its stderr is
the standard error of that mean over problems. Stored per task as pass@K/METRIC (code: pass@K/code_eval), with
pass@K_stderr/METRIC; the per-problem counts go to OUT.passk.jsonl. The harness' own result (first sample, or for
code_eval tasks all samples at k = 1) is kept as harness/METRIC and must match pass@1 on the first sample / all samples.

Held-out losses (2026-12-12; --lmeval-heldout NAME=DIR,..., or LMEVAL_HELDOUT in the environment): instead of lm-eval
tasks, write the mean token loss of each group (subdirectory) of each held-out set, computed as training computes its
held-out evaluation (daisy.targets.RowSet + heldout_losses, documents cut at --daisy-eval-max-doc-tokens), under
"heldout" in the output JSON. With lm_eval.sbatch: TASKS=heldout TAG=ho LMEVAL_HELDOUT=... (TASKS only names the key
the launcher's skip check looks for).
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
    g.add_argument("--lmeval-gen-chunk", type=int, default=int(os.environ.get("LMEVAL_GEN_CHUNK", "1024")),
                   help="prompts handed to the engine at once (env LMEVAL_GEN_CHUNK)")
    # pass@k by sampling; defaults from the environment so the shared launcher passes them through unchanged
    env = os.environ.get
    g.add_argument("--lmeval-passk", type=int, default=int(env("LMEVAL_PASSK", "0")),
                   help="samples per problem for pass@k (0 = greedy decoding, one sample; env LMEVAL_PASSK)")
    g.add_argument("--lmeval-passk-ks", type=str, default=env("LMEVAL_PASSK_KS", "1,2,4,16,64"),
                   help="k values reported (each <= samples per problem; env LMEVAL_PASSK_KS)")
    g.add_argument("--lmeval-temperature", type=float, default=float(env("LMEVAL_TEMPERATURE", "0.6")),
                   help="sampling temperature for pass@k (env LMEVAL_TEMPERATURE)")
    g.add_argument("--lmeval-top-p", type=float, default=float(env("LMEVAL_TOP_P", "0.95")),
                   help="nucleus sampling for pass@k (env LMEVAL_TOP_P)")
    g.add_argument("--lmeval-sample-seed", type=int, default=int(env("LMEVAL_SAMPLE_SEED", "1234")),
                   help="engine sampling seed, reset before each task (env LMEVAL_SAMPLE_SEED)")
    g.add_argument("--lmeval-score-workers", type=int, default=int(env("LMEVAL_SCORE_WORKERS", "32")),
                   help="processes scoring samples / threads running generated code (env LMEVAL_SCORE_WORKERS)")
    g.add_argument("--lmeval-heldout", type=str, default=env("LMEVAL_HELDOUT", ""),
                   help="NAME=DIR,... held-out sets: write their mean token losses instead of running lm-eval tasks "
                        "(env LMEVAL_HELDOUT)")
    return parser


def heldout_eval(net, args, iteration):
    """Held-out losses of one checkpoint, computed as training computes them (DaisyController.setup + before_step:
    every group's documents cut at --daisy-eval-max-doc-tokens, packed into rows with document masking, mean token loss
    per group; the set's mean is token-weighted), on one GPU (rank 0 of 1). For runs whose training did not evaluate a
    set: am3b-uniform on the three-domain target's held-out documents (2026-12-12)."""
    from daisy.targets import RowSet, heldout_losses, load_task
    out = {}
    for spec in [x for x in args.lmeval_heldout.split(",") if x]:
        name, path = spec.split("=", 1)
        groups = {sub: load_task(os.path.join(path, sub)) for sub in sorted(os.listdir(path))
                  if os.path.exists(os.path.join(path, sub, "train.bin"))}
        rs = RowSet(groups, args.seq_length, args.micro_batch_size, 0, 1,
                    max_doc_tokens=args.daisy_eval_max_doc_tokens, seed=0, whole_rows=False)
        t0 = time.time()
        hl = heldout_losses(net, rs, lambda it: pg.get_batch(it, None), None)
        out[name] = {"path": path, "groups": hl, "tokens": dict(zip(rs.names, rs.tokens_per_group.tolist())),
                     "rows": int(rs.n_rows), "mean": float(np.average(list(hl.values()), weights=rs.tokens_per_group)),
                     "seconds": round(time.time() - t0, 1)}
        print(f"[lm_eval] heldout/{name} step {iteration}: mean {out[name]['mean']:.4f}  "
              + "  ".join(f"{k}={v:.4f}" for k, v in hl.items()), flush=True)
    return out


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
        self.sampling = None            # (temperature, top_p) while a pass@k task runs; None: greedy decoding
        self.n_vocab = len(tokenizer)   # the model's padded vocabulary has ids the tokenizer cannot decode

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
        # sampling can draw a padding id (>= the tokenizer's vocabulary): dropped, as it has no text
        return self.tokenizer.decode([t for t in tokens if t < self.n_vocab], skip_special_tokens=skip_special_tokens)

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

    def greedy(self, prompts, n, until=(), sampling=None):
        """Greedy continuations of token-list prompts (BOS included): [(generated token ids, text cut at the first
        stop string)]. The engine stops at EOS, a stop string or n tokens. sampling = (temperature, top_p) samples
        instead (each prompt independently; a prompt given m times gets m samples)."""
        from megatron.core.inference.sampling_params import SamplingParams

        # the engine matches stop words as token sequences (the stop string tokenized alone); in context the string
        # often merges with the whitespace before it (" Question", "\nQuestion"), so the common prefixed forms are
        # stops too: each contains the stop string, and the text is cut at its first occurrence below anyway
        stops = list(dict.fromkeys(v for s in until if s for v in (s, " " + s, "\n" + s, "\n\n" + s)))
        if sampling is None:
            temp, top_k, top_p = 1.0, 1, 0.0
        else:
            temp, top_k, top_p = float(sampling[0]), 0, float(sampling[1])
        sp = SamplingParams(temperature=temp, top_k=top_k, top_p=top_p, num_tokens_to_generate=int(n),
                            termination_id=EOS, stop_words=stops or None)
        out = []
        for c0 in range(0, len(prompts), self.gen_chunk):
            recs = self.engine().generate(prompts=[list(map(int, p)) for p in prompts[c0:c0 + self.gen_chunk]],
                                          sampling_params=sp)
            for rec in recs:
                # a request the engine evicted and resumed comes back as a record of several requests (each resumed
                # one's prompt is the earlier prompt plus its tokens), so the tokens are those of all its requests in
                # order. rec.merge() is not used: it also merges per-token timings, which a resumed request that has
                # not generated yet leaves at None (TypeError in the full pass@k runs, jobs 4152337/38).
                toks = [int(t) for r in (getattr(rec, "requests", None) or [rec])
                        if r.generated_tokens is not None for t in r.generated_tokens]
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
            # greedy unless a pass@k task set self.sampling (which then replaces the task's own decoding settings)
            if self.sampling is None and (kw.get("do_sample") or float(kw.get("temperature", 0.0) or 0.0) > 0.0):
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
            for i, (_, text) in zip(idx, self.greedy(prompts, n, until, self.sampling)):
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


def pass_at_k(n, c, k):
    """Unbiased pass@k from n samples with c correct (Chen et al. 2021, eq. 1): 1 - C(n - c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


_SCORE_TASK = None                     # the task whose samples the forked scoring workers score


def _score_doc(item):
    """One problem: (doc, {filter: [filtered sample, ...]}) -> {METRIC[/FILTER]: [score per sample]}, each sample
    scored alone by the task's own process_results (the harness' metric code)."""
    doc, filtered = item
    out = {}
    for fname, vals in filtered.items():
        for v in vals:
            for met, x in _SCORE_TASK.process_results(doc, [v]).items():
                out.setdefault(met if fname in ("", "none") else f"{met}/{fname}", []).append(float(x))
    return out


def code_eval_bits(refs, cands, workers):
    """Run every candidate program against its problem's tests (the harness' code_eval metric, HF evaluate):
    [[1.0 if candidate j passed else 0.0 for j] per problem]."""
    import evaluate as hf_evaluate
    ce = hf_evaluate.load("code_eval")
    _, details = ce.compute(references=refs, predictions=cands, k=[1], num_workers=workers)
    return [[float(r["passed"]) for _, r in sorted(details[i], key=lambda t: t[0])] for i in range(len(refs))]


def run_passk(lm, args, task, lim, fewshot, iteration, out_base):
    """pass@k of one leaf task (see the module docstring) -> the metrics dict stored under the task's name."""
    global _SCORE_TASK
    import multiprocessing as mp
    import lm_eval
    from lm_eval.api.task import Task
    from lm_eval.tasks import TaskManager, get_task_dict

    N = args.lmeval_passk
    ks = sorted({int(k) for k in args.lmeval_passk_ks.split(",") if k.strip()})
    assert ks and max(ks) <= N, (ks, N)
    td = get_task_dict([task], TaskManager())
    assert len(td) == 1, f"pass@k takes leaf tasks, {task} gave {list(td)}"
    (name, t), = td.items()
    if not isinstance(t, Task):
        raise SystemExit(f"pass@k takes leaf tasks, {task} is a group")
    t.set_config(key="repeats", value=N)
    lm.sampling = (args.lmeval_temperature, args.lmeval_top_p)
    lm.engine().controller.sampling_rng.manual_seed(args.lmeval_sample_seed)
    kw = {"confirm_run_unsafe_code": True} if args.lmeval_unsafe_code else {}
    t0, g0 = time.time(), lm.gen_tokens
    try:
        r = lm_eval.simple_evaluate(model=lm, tasks=[t], num_fewshot=fewshot, batch_size=1, limit=lim or None,
                                    log_samples=True, **kw)
    finally:
        lm.sampling = None
    t_gen, n_gen = time.time() - t0, lm.gen_tokens - g0
    name = next(iter(r["results"]))
    by_doc = {}
    for s in r["samples"][name]:                       # one record per (doc, filter): the responses are the same
        by_doc.setdefault(s["doc_id"], s)
    docs = [by_doc[i] for i in sorted(by_doc)]
    raws = [[x if isinstance(x, str) else x[0] for x in s["resps"][0]] for s in docs]
    assert all(len(x) == N for x in raws), {len(x) for x in raws}
    filtered = []                                      # each sample through each of the task's filter pipelines
    for s, rs in zip(docs, raws):
        fd = {}
        for ens in t._filters:
            vals = [[x] for x in rs]
            for f in ens.filters:
                vals = list(f().apply(vals, [s["doc"]] * len(vals)))
            fd[ens.name] = vals
        filtered.append(fd)
    t1 = time.time()
    if getattr(t.config, "unsafe_code", False):        # code: run all candidates of the task in one call
        assert len(t._filters) == 1, [e.name for e in t._filters]
        cands = [[v[0] if isinstance(v, (list, tuple)) else v for v in next(iter(fd.values()))] for fd in filtered]
        bits = {"code_eval": code_eval_bits([s["target"] for s in docs], cands, args.lmeval_score_workers)}
    else:
        _SCORE_TASK = t
        items = list(zip([s["doc"] for s in docs], filtered))
        try:                                           # forked workers (sympy / math_verify use SIGALRM timeouts)
            with mp.get_context("fork").Pool(max(1, args.lmeval_score_workers)) as pool:
                per = pool.map(_score_doc, items, chunksize=1)
        except Exception as e:                         # noqa: BLE001
            print(f"[lm_eval] {name}: scoring pool failed ({e!r}), scoring serially", flush=True)
            per = [_score_doc(it) for it in items]
        bits = {}
        for d in per:
            for met, b in d.items():
                bits.setdefault(met, []).append(b)
    t_score = time.time() - t1
    m = {"n": len(docs), "samples_per_problem": N}
    for met, rows in bits.items():
        assert len(rows) == len(docs) and all(len(b) == N for b in rows), met
        c = [int(round(sum(b))) for b in rows]
        for k in ks:
            v = np.array([pass_at_k(N, ci, k) for ci in c])
            m[f"pass@{k}/{met}"] = float(v.mean())
            m[f"pass@{k}_stderr/{met}"] = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
        m[f"first_sample/{met}"] = float(np.mean([b[0] for b in rows]))
    for key, block in r["results"].items():           # the harness' own numbers, for the agreement check
        for k2, v in block.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) \
                    and "stderr" not in k2 and k2 != "alias":
                met, _, flt = k2.partition(",")
                m[f"harness/{met if flt in ('', 'none') else f'{met}/{flt}'}"] = float(v)
    m.update({"seconds": round(time.time() - t0, 1), "seconds_generate": round(t_gen, 1),
              "seconds_score": round(t_score, 1), "gen_tokens": n_gen,
              "mean_gen_tokens": round(n_gen / max(1, len(docs) * N), 1), "limit": lim or None,
              "temperature": args.lmeval_temperature, "top_p": args.lmeval_top_p, "seed": args.lmeval_sample_seed})
    with open(out_base + ".passk.jsonl", "a") as f:     # per-problem counts (bootstrap / per-problem analyses)
        for i, s in enumerate(docs):
            f.write(json.dumps({"run": args.lmeval_run, "step": int(iteration), "task": name, "doc_id": s["doc_id"],
                                "n": N, "c": {met: int(round(sum(rows[i]))) for met, rows in bits.items()}}) + "\n")
    if args.lmeval_samples > 0:
        with open(out_base + ".samples.jsonl", "a") as f:
            for i, s in enumerate(docs[:args.lmeval_samples]):
                a = s.get("arguments")
                prompt = a[0][0] if a and isinstance(a[0], (list, tuple)) else str(a)
                f.write(json.dumps({"run": args.lmeval_run, "step": int(iteration), "task": name,
                                    "doc_id": s["doc_id"], "prompt_tail": str(prompt)[-400:],
                                    "resps": [x[:1500] for x in raws[i][:4]], "target": str(s.get("target"))[:1000],
                                    "scores": {met: rows[i][:4] for met, rows in bits.items()}},
                                   default=str) + "\n")
    return name, m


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
    if args.lmeval_heldout:                 # held-out losses only (no lm-eval tasks): {"_meta", "heldout": {set: ...}}
        res = {"_meta": {"run": args.lmeval_run, "load": args.load, "step": int(iteration),
                         "max_doc_tokens": args.daisy_eval_max_doc_tokens, "seq": args.seq_length,
                         "micro_batch_size": args.micro_batch_size},
               "heldout": heldout_eval(net, args, iteration)}
        with open(args.lmeval_out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(args.lmeval_out + ".tmp", args.lmeval_out)
        return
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
                     "decoding": (f"sampling, temperature {args.lmeval_temperature:g}, top_p {args.lmeval_top_p:g}, "
                                  f"{args.lmeval_passk} samples per problem, seed {args.lmeval_sample_seed}, "
                                  f"pass@k k={args.lmeval_passk_ks}; Megatron dynamic inference engine")
                                 if args.lmeval_passk > 0 else
                                 "greedy, Megatron dynamic inference engine" if args.lmeval_gen_check else None,
                     "params": sum(p.numel() for p in net.parameters())},
           "_groups": {}}
    samples_out = args.lmeval_out[:-5] + ".samples.jsonl" if args.lmeval_out.endswith(".json") else None
    # resume: keep the tasks a killed job already finished (same checkpoint, harness and global limit)
    if os.path.exists(args.lmeval_out):
        old = json.load(open(args.lmeval_out))
        om = old.get("_meta", {})
        if all(om.get(k) == res["_meta"][k] for k in ("step", "lm_eval", "harness", "limit", "decoding")):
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
        if args.lmeval_passk > 0:
            name, m = run_passk(lm, args, task, lim, fewshot, iteration, args.lmeval_out[:-5])
            res[name] = m
            if task != name:
                res[task] = m
            print(f"[lm_eval] {name} pass@k ({m['n']} problems x {m['samples_per_problem']} samples, "
                  f"{m['mean_gen_tokens']} tokens per sample; {m['seconds_generate']:.0f} s generating, "
                  f"{m['seconds_score']:.0f} s scoring): "
                  + "  ".join(f"{k}={v:.4f}" for k, v in m.items() if k.startswith(("pass@", "harness/",
                                                                                     "first_sample/"))
                              and "_stderr" not in k), flush=True)
            tmp = args.lmeval_out + ".tmp"
            with open(tmp, "w") as f:
                json.dump(res, f, indent=1)
            os.replace(tmp, args.lmeval_out)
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
