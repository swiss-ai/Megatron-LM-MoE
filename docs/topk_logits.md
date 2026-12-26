# Top-k logit dumps for distillation

During training we can save the model's top-k output logits for every token, to use as teacher
targets later. The code is in `megatron/core/transformer/topk_logit_saving.py` (branch
`feat/save-topk-logits`). `tools/decode_topk_logits.py` reads the files with numpy only.

## What is saved

For every token of a saved step (including loss-masked ones):

| Field | Type | Meaning |
|---|---|---|
| `indices` | int64 `[T, k]` | token ids of the top-k, ascending within a token |
| `logits` | float32 `[T, k]` | their logits, in the same order (see Precision) |
| `lse` | float32 `[T]` | log-sum-exp over the **whole** vocabulary (log-prob = `logit - lse`) |
| `labels` | int32 `[T]` | the target token at that position |
| `position` | int32 `[T]` | position inside the sequence (0 to seq-1) |
| `sample` | int32 `[T]` | `microbatch * batch + index in the microbatch`, counted per rank and step |
| `loss_valid` | bool `[T]` | True if the token counts in the training loss |

`k` defaults to 256. The `top1` logit is stored separately (float32) and `logits` are rebuilt from it.

## Where and how files are named

`<--save-topk-logits-dir>/iter_<step>/rank_<dp>.npz`

- One file per step per data-parallel rank (`<dp>` includes context parallelism). At world size
  2048 (TP2 / PP16 / EP16) there are 64 ranks, so 64 files per step, about 0.5 GB each.
- Only the last pipeline stage's TP rank 0 writes.
- A rank's rows are its microbatches in order. Within a microbatch the rows are
  sequence-major, so `sample == s` gives one sample's tokens in order with `position` 0 to seq-1.

## Which steps are saved

`--save-topk-logits-interval N` starts a window at steps 1, N+1, 2N+1, ...
`--save-topk-logits-tokens T` sets the window length to `ceil(T / (global_batch_size * seq_length))`
whole iterations, capped at N. Every token of those iterations is saved.

At GBS 6144 and sequence length 8192, one iteration is 50,331,648 tokens, so 30B tokens is a
window of 597 iterations.

**Windows written so far (fill in):**

- TODO: the interval and tokens used, and the first iteration written with format version 2.

## Reading

```python
from decode_topk_logits import load              # tools/decode_topk_logits.py

d = load("iter_0083001/rank_00000.npz")          # rows=N reads only the first N tokens
d["indices"], d["logits"], d["lse"], d["labels"]
d["position"], d["sample"], d["loss_valid"]
log_prob = d["logits"] - d["lse"][:, None]
```

or, from a shell, a summary of a directory or file:

```bash
python tools/decode_topk_logits.py /ritom/datacache/cscs/swissai/infra01/topk-logits
```

Files are large; use `rows=` for a quick look. `decode()` in `topk_logit_saving.py` returns the same
fields if you already have Megatron's environment.

### Format versions

- **Version 1** (earlier iterations, for example 79501 to 79910) has no `position`, `sample` or
  `loss_valid`, and **loss-masked tokens are missing**. The reader returns `None` for the missing
  fields. These files cannot be aligned with the data by themselves.
- **Version 2** includes every token and the three locator/mask fields above.
- **Version 3** retains the v2 logit layout and adds the following input context.
  The standard GPT loader writes v3 automatically for greedy CP=1 pretraining with
  packed document masking or plain causal attention. SFT, BFD, context-parallel
  batches, explicit EOD attention resets and loaders without context capture
  continue to use v2. Check each file, especially across checkpoint resumes.
  Existing v1 and v2 files have no explicit version scalar.

| Additional field | Shape and type | Meaning |
|---|---|---|
| `format_version` | scalar int64 | 3 |
| `seq_length` | scalar int64 | Original sample length S before THD flattening |
| `first_token` | int32 [N] | Actual input at position zero of each original sample |
| `reset_bits` | uint8 [N, ceil(S/8)] | Little-endian bits, one for each input position |

N counts original samples in this rank file, in microbatch order. Each row of
`reset_bits` begins on a byte boundary. Bit `p % 8` in byte `p // 8` means
reset **before** input p. Position zero is always a reset, even for a continuation.
Internal resets come from the teacher's packed cumulative lengths. The end
sentinel is implicit. At S=8192 this adds 1,028 bytes per sample plus file headers.

## Precision and size

- **Exact:** the token ids, `top1`, `lse` and the labels.
- **Lossy:** the other logits are uint8 fixed-point below the top-1 logit, in steps of
  `clip / 255` (default clip 16, so about 0.063 nats). The error is at most `clip / 510`
  (about 0.031 nats) for logits within `clip` nats of the top-1. Logits further below are clipped
  to `clip`. That is a 1.03x relative change in probability at worst; it is not a float format
  (not fp8).
- **Ids** are stored with Elias-Fano coding: the sorted ids, as low bits plus a unary-coded high
  part, about 1.44 bytes per id at k = 256 and a 200k vocabulary.
- **Truncation:** only the top-k is kept. The mass outside is `1 - sum(exp(logit - lse))`.
- **Size:** 646 bytes per token (256 `q`, 369 ids, 21 bytes of `top1`, `lse`, label, `position`,
  `sample`, `loss_valid`). That is about 32.5 GB per iteration and about 19.4 TB per 597-iteration
  window.
- **Cost while saving:** about 6% more time per iteration inside a window, measured on version 1
  (40.7 s against 38.2 s).

## Using it for distillation

```python
t_logp = torch.from_numpy(d["logits"] - d["lse"][:, None])      # teacher log-probs [T, k]
ids = torch.from_numpy(d["indices"])
s_logp = torch.log_softmax(s_logits.float(), -1).gather(1, ids)  # student at the same ids
p = t_logp.exp()
t_tail = (1 - p.sum(1)).clamp_min(1e-12)                         # mass outside the top-k
s_tail = (1 - s_logp.exp().sum(1)).clamp_min(1e-12)
kl = (p * (t_logp - s_logp)).sum(1) + t_tail * (t_tail.log() - s_tail.log())
loss = kl[d["loss_valid"]].mean()                                # mirror the training loss mask
```

This treats everything outside the top-k as one bucket. Drop the tail term to ignore it.

### Rebuilding the input

For v3, A2F can read the inputs directly without the teacher's sampler, training
logs, or original dataset. The student can re-batch complete samples at its own
GBS. Preserve their internal document resets and use `loss_valid` for the loss.

```python
import numpy as np
from tools.decode_topk_logits import load_context

ctx = load_context(path)  # reads only context and labels, no top-k decompression
i = 0
tokens = ctx["tokens"][i]
rows = ctx["rows"][i]  # use these indices for all flat teacher arrays
starts = np.flatnonzero(ctx["reset"][i])
cu_seqlens = np.append(starts, len(tokens)).astype(np.int32)
with np.load(path) as f:
    labels = f["labels"][rows]
    loss_valid = f["loss_valid"][rows].astype(bool)
```

Within each original sample, inputs are `[first_token, *labels[:-1]]`.
Keep the shift within the sample even when multiple samples were flattened
into one THD sequence. The v2-compatible `batch`, `sample` and `position`
describe the cross-entropy layout. For THD the writer sees batch one. For
unpacked batches the writer interleaves rows by position. `load_context`
handles both and returns arrays of shape [N, S].

### Recovering historical v2 context

Greedy packing can start mid-document. Assuming BOS at position zero or
inferring every reset from EOD is unsafe. The replay tools on
`feat/offline-topk-shared-latent` support the sequential CP=1 greedy sampler.
`tools/replay_topk_corpus.py` maps each dump to the teacher's cached blend,
tranche-local offset, GBS and DP layout using the teacher logs.
`tools/replay_topk_samples.py` uses the writer rank and microbatch order to
replay the sample, shuffle and document indices against the original indexed
data. It checks labels and writes `first_token` and `cu_seqlens` sidecars.
Fast mode checks only selected samples per dump. Keep sidecars paired with
the exact dump revision. This recovery procedure does not run the model.

## Caveats

- **The teacher moves.** These logits are from the training forward pass at that step, before the
  update on that batch. Different steps are different teachers; they are not the final model.
- **Sample order.** `sample` is a counter within a rank and step. It does not give the dataset
  index; mapping it to the dataset needs the sampler's order for that iteration and rank.
- **Padded vocabulary.** Token ids are in the padded vocabulary.

## Launching

Add to the training command (`EXTRA_NETWORK_ARGS` in the size script):

```bash
--save-topk-logits-dir /ritom/datacache/cscs/swissai/infra01/topk-logits
--save-topk-logits-interval 2000
--save-topk-logits-tokens 30000000000
```

`--save-topk-logits-k` (default 256) and `--save-topk-logits-clip` (default 16.0) are optional.
Saving is skipped, with a warning, with CUDA graphs on, MoE EP overlap on, or the TE cross-entropy
implementation. Each rank allows one background write at a time and waits for it before assembling
the next dump. Slow storage can therefore stall a sampled step. Training waits for the final write
before exiting.

Each completed dump is published atomically. If checkpoint replay regenerates the same
iteration/rank file, the new dump replaces the previous one. Use separate output directories
to keep dumps from different runs.

## Tests

```bash
python tests/unit_tests/transformer/test_topk_logit_saving_cpu.py
```
