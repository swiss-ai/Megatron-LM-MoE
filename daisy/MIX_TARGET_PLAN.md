# Three-domain target (web / math / code) on the 3B MoE: run plan

12 December 2026. Nothing below is launched; the runs need the user's go.

## Why

With the HQ target (multilingual FineWeb-Edu score >= 3), DAiSY trains on little code. The share of
code in the trained tokens (steps 521-9520) is 22.8% for am3b-uniform, about 5% for the λ4 arms and
1.2-1.3% for the λ16 arms. MBPP pass@64 follows the same order: uniform 46.0, am3b-daisy-l4 44.6,
am3b-daisy-l16 28.2. The new target gives each domain its own tasks, so code now carries part of the
target gradient.

## What is ready

**Target** (`build_pool.py targets_mix`, job 4161458, `prep_mc/targets_mix_info.json`)

| domain | HQ rule | HQ pool | tasks (weight) | target documents |
|---|---|---|---|---|
| web | mfwedu >= 3 | 14.6M docs, 15.5B tokens | 9 (69%) | fineweb-edu 244, dclm-edu 110, nemotron-cc 78, fineweb2 56, other 88 |
| code | Stackifiers educational_value >= 3 | 3.10M docs, 19.35B tokens | 3 (23%) | stack 180, swe-zero 6, swe-rebench-contree 3, davinci-ctx 2, nemotron-terminal 1 |
| math | mFineMath >= 3.5 (FineMath 4+) | 3.87M docs, 4.78B tokens | 1 (8%) | ultradata-math-l3 29, megamath 14, ultradata-math-l1 9, finemath 7, infiwebmath 5 |

- **Task size:** each task has 64 documents. Training reads a fixed 32,768-token subset of each task, so a domain's
  share of the target loss is its share of the tasks.
- **Code documents cut:** 167 of the 192 code documents were cut at 2,048 tokens (mean uncut length 7.5k).
- **Exclusion list:** `exclude_mix.npz` removes 6,962 documents from the pool. These are the old 4,489, the 2,240 new
  target and held-out documents, and 233 exact copies of them.

**Launcher**: `TARGET=mix` in `train_moe.sbatch` (commit 780d66722).
- It is on for run names containing `-mix-`.
- It uses `targets/mix` and `exclude_mix.npz`.
- It adds the held-out set `mix=heldout/mix_uniform_unread` and keeps `hq` and `nat`.
- A dry run shows the existing runs' arguments are unchanged.

**Baseline check**: `daisy/tools/stream_coverage.py` (commits 03eed0b20, 83073ba74; job 4164258).
- **What it does:** it rebuilds each data-parallel rank's chunk order and open-chunk positions from
  am3b-uniform's saved stream state at step 9,536.
- **Validation:** on a simulated stream it flags exactly the documents that were read, over one to three passes.
- **What it found:** am3b-uniform stayed in its first pass and read 34,971 of 105,774 chunks (33%). It read some of the
  new documents, because its pool excluded only `exclude.npz`:

| set | documents | read by am3b-uniform | not read (clean) |
|---|---|---|---|
| held-out web (English and other) | 890 | 279 | 611 |
| held-out multilingual | 134 | 35 | 99 |
| held-out code | 192 | 71 | 121 (752k tokens) |
| held-out math | 192 | 68 | 124 (190k tokens) |
| target (all domains) | 832 | 286 | 546 |

The clean held-out documents are written to `prep_mc/heldout/mix_uniform_unread/<category>`.

## Proposed runs

| run | λ | target | label gates | differs from | GPU-h |
|---|---|---|---|---|---|
| am3b-daisy-mix-l16 | 16 | mix | as am3b-daisy-l16 (no experts / routers) | am3b-daisy-l16: target only (+2,473 excluded docs) | ~460 (am3b-daisy-l16 used 460) |
| am3b-daisy-mix-l4 | 4 | mix | as am3b-daisy-l4 | am3b-daisy-l4: target only (+2,473 excluded docs) | ~460 (am3b-daisy-l4 used 458) |

Launch from the store checkout. The snapshot clones the committed HEAD. `ALLOW_DIRTY=1` is needed only because the
checkout holds uncommitted edits to `lm_eval.sbatch` and `doc_sources.py` from other work; the snapshot leaves those
edits out.

```bash
RUN=am3b-daisy-mix-l16 MODEL=3b LAMBDA=16 LEARN=1 ALLOW_DIRTY=1 sbatch --job-name=am3b-daisy-mix-l16 daisy/launch/train_moe.sbatch
RUN=am3b-daisy-mix-l4  MODEL=3b LAMBDA=4  LEARN=1 ALLOW_DIRTY=1 sbatch --job-name=am3b-daisy-mix-l4  daisy/launch/train_moe.sbatch
```

**Baseline: reuse am3b-uniform, with no new uniform run.** This is a fair comparison for two reasons:
- Its training data differs from a uniform run with `exclude_mix.npz` only in the at most 2,473 documents that it read
  and the new runs exclude. That is a few million tokens of 50B.
- The comparison on the new held-out set uses only the documents it never read, and none of the compared runs trained
  on those documents.

The old DAiSY runs (l4, l16 and the experts-and-routers runs) may have trained on new held-out documents, so they are
compared on the `hq` and `nat` held-out sets and on the benchmarks, which all runs share.

## Evaluation

1. **During training:** `hq` and `nat` (comparable with all six existing runs) and `mix` (clean subset; web,
   multilingual, code and math groups), every 40 steps.
2. **am3b-uniform on the clean subset:**
   - **Tool:** a small post-hoc held-out evaluation tool (new), run on the kept checkpoints (every 800 steps and 9,536).
   - **Check:** it must reproduce am3b-uniform's logged `hq` and `nat` values at step 9,536.
   - **Cost:** about 5 GPU-h on debug.
3. **Benchmarks:** lm-eval (English and multilingual) at the kept checkpoints, and math and code pass@k at the final
   checkpoint. Past runs used about 25 and 6 GPU-h per run.
4. **Questions to answer:**
   - **Code:** does the code share of trained tokens rise from about 1.3% (am3b-daisy-l16)? Do code held-out loss and
     MBPP/HumanEval pass@k recover towards uniform?
   - **Cost to the rest:** what does that cost on English, multilingual and math?

## Early check

Natural held-out code loss at step 1,600 (about 8.4B tokens, roughly 2.5 h after a run starts) was:
- am3b-uniform: 1.002
- am3b-daisy-l4: 1.303
- am3b-daisy-l16: 1.526

If am3b-daisy-mix-l16 is not clearly below am3b-daisy-l16 at that step (say >= 1.45), the code tasks are not changing
what DAiSY selects. In that case, stop both runs and report before spending the rest. This caps the loss at about
150 GPU-h.

### Result (2026-12-12, step 1,600, logged 10:54 CET)

Both runs launched 08:10 CET on 12 Dec (jobs 4164297 / 4164298, successors 4164400 / 4164402). The check passed, so both
continue.

| run | natural code | mix code | mix math | mix web | mix multilingual | mix mean (token-weighted) |
|---|---|---|---|---|---|---|
| am3b-uniform | 1.002 | 1.240 | 1.465 | 2.747 | 3.021 | 2.248 |
| am3b-daisy-l4 (HQ target) | 1.303 | | | | | |
| am3b-daisy-l16 (HQ target) | 1.526 | | | | | |
| am3b-daisy-mix-l4 | 1.087 | 1.255 | 1.428 | 2.622 | 3.275 | 2.206 |
| am3b-daisy-mix-l16 | 1.112 | 1.339 | 1.411 | 2.641 | 3.513 | 2.258 |

- With code in the target, λ16's natural code loss is 1.112 instead of 1.526, so the code tasks do change what DAiSY selects.
- On the clean mix subset, both runs are still behind uniform on code (by 0.015 at λ4 and 0.099 at λ16). Both are ahead
  on math and web, and behind on multilingual.
- At step 800 the λ4 code gap to uniform on the mix subset was 0.059 (1.400 vs 1.341), so it is closing.
- The old runs' "mix" columns are blank because they may have trained on those documents.

## Budget

| item | GPU-h |
|---|---|
| two training runs | ~920 |
| evaluations | ~65 |
| **total** | **about 1,000** |

On 8 preemptable nodes a run takes about 15 h of training. The earlier MoE runs took one to two days each, including
preemptions.

## Not proposed now

- **Experts-and-routers variants with the new target** (`am3b-daisy-er-mix-*`): about 1,100 GPU-h. Of the earlier runs,
  am3b-daisy-er-l4 was the best on GSM8K.
- **A new uniform run with `exclude_mix.npz`:** about 470 GPU-h. Needed only if the clean subset turns out too small for
  the differences we see.
- **A mixture replay of am3b-daisy-mix-l16:** about 470 GPU-h. It separates how much code is trained from which code
  documents are trained, as am3b-mixture-replay-l16 did for the HQ target.
