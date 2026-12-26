# Decode scaling and hardware traffic

From the analysis/latent-subspaces checkout on Clariden, run each command
from a shared directory. Each invocation requests one GPU on highprio.
No checkpoints are loaded. No job arrays or background submissions.

```bash
bash tools/checkpoint/run_decode_hardware.sh sweep
bash tools/checkpoint/run_decode_hardware.sh profile
```

The sweep defaults to 8.7B, batches 1/4/8/16/32/64, contexts
512/2048/8192/32768, and attention and single-block scopes for all five
models. Each case uses ten warmups and 100 CUDA graph replays. The profile
defaults to batch 8 and context 8192 across the same modes and scopes.
To check counter access first, run this smaller profile.

```bash
bash tools/checkpoint/run_decode_hardware.sh profile --modes gqa --scopes attention
```

Both actions accept --sizes 0.6b 3b 8.7b, --modes gqa mla lb lb-gqa lb-decoupled,
--scopes attention block, --lengths and --batches. Override TIME_LIMIT if
expanding the grid. Set NCU to an absolute profiler path inside the container
if ncu is outside PATH. ERR_NVGPUCTRPERM means the system restricts counter
access. The timing sweep is independent of Nsight Compute.

The launcher prints unique output directories. Combine the desired pair
using the login node Python with the actual paths printed by the launcher.

```bash
python3 tools/checkpoint/report_decode_hardware.py --sweep "$sweep" --profile "$profile"
```

Either option may be omitted. The reporter leaves missing measurements
blank as dashes. It checks GPU model, seed, PyTorch version and modeled
dimensions before joining rows. Each run writes a log and incremental CSV.
The profile also retains raw Nsight output and diagnostics per case.

## Interpretation

The sweep reports unprofiled latency and aggregate throughput for one new
token per sequence. Replays reuse the prefix and overwrite its last slot.
The 32K contexts are synthetic systems tests. No accuracy extrapolation
is implied. See block_memory.md for the reference MoE and peak allocations.
It uses sequential expert execution and no distributed communication.
Compare active expert counts before interpreting small timing gaps.

The profiler brackets one warmed graph replay with cudaProfilerStart/Stop.
It uses Nsight Compute graph profiling with kernel replay and no forced
cache flush. Counter collection may replay the graph. Read and write
bytes include all DRAM traffic for the scope, including weights and
temporary tensors. The ratio to persistent cache size can be below one
when data is resident in L2. GB/s uses profiled duration, separately from
the sweep's CUDA event times. L2 sector hit rate, SM throughput and tensor
pipe activity are optional. Unsupported metrics are left empty or the
launcher retries with DRAM bytes and duration only.

- ideal_core_flops_per_cache_byte counts score and weighted-value products
  for a single logical BF16 cache read. It excludes K/V reconstruction.
- modeled_matmul_flops includes attention projections, absorption or full
  prefix reconstruction as appropriate. Block scope adds the router,
  latent projections and SwiGLU matrices for eight routed and one shared
  expert. One multiply-add counts twice. Norms, softmax, RoPE, indexing,
  activation functions and padding are excluded.
- modeled_flops_per_dram_byte divides that analytical count by observed
  DRAM reads plus writes. It is not an executed instruction count.

References: https://arxiv.org/abs/2505.21487v1 and
https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
