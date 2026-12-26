# Compressed attention decoding

Run from the analysis/latent-subspaces checkout on Clariden.

```bash
bash tools/checkpoint/run_compressed_decode.sh
```

One highprio allocation runs every configuration sequentially on the same GPU.
Default sizes are 0.6b, 3b and 8.7b. Context lengths (including the new token)
are 2048 and 8192, with batch sizes 1 and 8. For an inexpensive first check:

```bash
bash tools/checkpoint/run_compressed_decode.sh --sizes 3b --lengths 8192 --batches 1
```

Compare shared latent GQA against the three matched-cache baselines at all sizes:

```bash
bash tools/checkpoint/run_compressed_decode.sh --modes gqa mla lb lb-gqa
```

Outside Slurm, use Python with CUDA PyTorch and a fresh output filename:

```bash
python tools/checkpoint/compressed_decode.py --out results.csv
```

Use --check-only for CPU and available GPU correctness checks, or --eager
to disable graph replay. No Megatron, checkpoints or tokenizer are required.

## Scope

This benchmark measures a single attention layer at the paper's dimensions
with synthetic normalized inputs and Gaussian weights. The timed region
starts at the attention input and includes projection of the new token,
normalization within attention, RoPE, cache update, attention over the
prefix and output projection. It excludes prefill, boundary projections,
sublayer sandwich norms, residual addition, MoE, communication, and the
vocabulary head. It cannot measure whole-model tokens per second. All
samples in a batch have the same length. Each timed replay overwrites the
last slot to hold length fixed. Decode checks also grow the cache across
multiple tokens and compare outputs to explicit full-prefix attention.

## Methods

- gqa caches projected K/V with four queries per KV head and full RoPE.
- lb-gqa projects from and back to the latent width (256, 512, 768).
  It uses 4/1, 8/2 and 12/3 query/KV heads respectively, per-head QK
  RMSNorm and 64 rotary channels per 128-wide head. Only the new token
  needs K/V projection. The cache holds rotated keys and values, with
  256, 512 or 768 scalars per token, matching the first MLA layer.
  The timed layer is one of the subsequent latent blocks.
- mla caches the normalized compressed KV vector plus 64 rotary coordinates.
  It absorbs content key and value maps into query and output computations.
  mla-expanded uses the same attention weights with explicit per-head K/V.
- lb stores the normalized input of the attention projection. It reconstructs
  keys and values, normalizes keys per head, and rotates the first 64 channels.
  lb-tiled reconstructs the same tensors in chunks and merges softmax sums
  online. lb-expanded caches conventional projected K/V for the same weights.

The implementations use PyTorch operators and SDPA where applicable. The MLA
and tiled LB paths use explicit matrix products. These are reference paths,
not optimized serving kernels. The same seed gives identical inputs and
weights for the compressed and expanded versions of each architecture.
The relative L2 tolerance is 1e-4 for FP32 and 0.03 for BF16. All timed shapes
are checked against their own uncached attention reference before replay.

## Reading results.csv

- mean_us, median_us and p95_us summarize CUDA event times for one batch of
  one-token updates through a single attention layer. The arithmetic mean
  includes all timed replays (100 by default) and excludes warmup. Default
  timing uses CUDA graphs.
- cache_mib is the allocated payload of the persistent cache for one layer
  across the entire batch. stack_cache_mib extrapolates to the full stack,
  including a compressed MLA first layer for lb-expanded. Divide by batch
  for a per-sequence estimate. No allocator overhead or position tables.
- eager_extra_mib is peak additional live PyTorch allocation during one
  warmed eager step, including output. It excludes existing cache, model
  weights, CUDA graph pools and memory outside the PyTorch allocator.
- rel_l2 compares the final attention output with the uncached reference.

For publication, repeat on the target hardware, vary method order, and
report configuration, runtime versions and variability. Fast repeated
replay on one layer can benefit from GPU cache residency. Hardware, weight
distribution and backend selection can all affect these measurements.
