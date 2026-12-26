# Peak memory and throughput for a single MoE block

Run on Clariden in the analysis/latent-subspaces checkout.

```bash
bash tools/checkpoint/run_block_memory.sh --controls
# Only complete blocks, including paired shared-width controls
bash tools/checkpoint/run_block_memory.sh --scopes block --controls --reps 100
```

One highprio job uses one GPU. Default batch is 8, context length 8192.
Use `--sizes 3b --modes lb lb-gqa --controls` for a smaller comparison.
The launcher prints the results directory. Each result is flushed to
results.csv and the paired differences appear in run.log as WIDTH EFFECT.
Use `--eager-only` to skip CUDA graph capture. Use `--check-only` for
incremental consistency checks without measurements.

The default sweep measures 90 cases, or 126 with controls. The scopes are
attention including cache updates, standalone shared SwiGLU, and a full
synthetic sandwich-normalized MoE block with 256 resident routed experts,
sigmoid top-8 routing and a shared expert. Baselines project only the routed
path into latent space. LB variants project the entire block and use two
extra latent norms. Prefill uses causal SDPA. Decode measures one new token
after a synthetic prefix of length 8191. All inputs and weights are synthetic.
The attention kernels mirror compressed_decode.py with MLA projection
slices viewed from one weight tensor to avoid duplicate weight storage.

The matched setting uses the widest shared expert present at each scale.
Controls change only the shared width, using the GQA baseline width for
LB-GQA and the MLA baseline width for LB and LB-decoupled. Sizes in order
are 0.6B, 3B and 8.7B. Positive differences mean widening costs memory.
Random inputs and routed weights are fixed within each width comparison.
Routing counts come from warmup for identical inputs. Dispatch sorts by
expert and evaluates experts sequentially, then combines results. No
communication, training state, backward pass or production fused MoE kernel
is modeled. This is an inference reference, not a whole-model memory figure.

All memory columns are MiB of PyTorch allocated tensors on one GPU.
- cache_mib includes the extra per-head inverse RMS in LB-decoupled.
- state_ex_cache_mib includes weights, gains and rotary lookup tensors.
- eager_peak_mib includes state, input, cache and peak live intermediates.
- eager_extra_mib subtracts the pre-forward baseline, including input and cache.
- graph_capture_peak_mib and graph_extra_mib measure capture with the same
  baseline convention. graph_live_mib is the live allocation after capture.
- replay_increment_mib is the additional allocator peak during a replay.
  It can be zero when replay reuses graph allocations. It does not measure
  the size of the graph's reserved pool.

The scopes have separate lifetimes and their peaks must not be summed.
These readings exclude allocator reserves, non-PyTorch allocations and
CUDA context overhead. Warmup, correctness checks and prefix construction
are outside the peak measurement. Peak allocation is measured once per
case, independently of the timing loop.

## Timing

CUDA events time 100 calls after 10 timing warmups by default. The CSV
reports mean, median and nearest-rank p95 microseconds per batch. Tokens/s
is total tokens divided by total measured seconds. For batch 8 and length
8192, each prefill processes 65,536 tokens and each decode processes eight
new tokens with 8191 prior positions. The input and prefix are identical
on every replay. Timing uses CUDA graph replay unless --eager-only is set.

For scope block, timing spans the entire forward pass including both
residual updates, normalization, attention, cache writes, routing, experts,
and the latent projections. The reference dispatch code loops over active
experts. The CSV records their count because it can vary across models,
especially for small decode batches. Compare the same execution mode and
phase. The result is single-block throughput, not model generation speed.
