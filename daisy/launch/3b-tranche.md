# DAiSY on the Clariden 3B KDA model

Run from the Megatron checkout with the Apertus launcher installed under
`_research/launch/framework`. The wrapper copies the size file there if absent.
It upgrades the original unmodified 8-node size and preserves custom copies. Use `DAISY_ROOT` to override
the mixture root. The default is the Ritom megachonk-r2 DAiSY ablation directory.

```bash
bash daisy/launch/run_3b.sh smoke --dry-run
bash daisy/launch/run_3b.sh smoke
```

Smoke uses one highprio node, GBS 16 and eight updates. The launcher prints
its default single loader during dry run. At startup the tranche switch
selects the external DAiSY iterator. Check for the DAiSY pool message, a
nonzero selected_tokens count, and finite heldout_mean/hq and
heldout_mean/natural in the run's checkpoint directory under daisy/metrics.jsonl.
Check for four rank files under daisy_state/iter_0000008. A failed smoke
test should be investigated before launching long runs.

```bash
bash daisy/launch/run_3b.sh uniform
bash daisy/launch/run_3b.sh learn
bash daisy/launch/run_3b.sh baseline
```

Each command submits a separate 16-node highprio job (64 GPUs, five microbatches per rank). W&B defaults to
apertus/daisy-3b. Each mode uses a separate checkpoint directory.
Full runs use 19,073 updates of 640 sequences at length 8,192
(99,997,450,240 positions). Warmup takes 190 updates and minus-sqrt
decay starts immediately afterward. Each run starts from scratch or
resumes its own DAiSY checkpoint. Keep the input files and sampler settings fixed.
Set DAISY_SUFFIX to use a new run directory.

### Resuming with a different node count

Indexed tranche runs recover the original stream count from the checkpoint.
Use the same run tag and checkpoint path. An 8-node checkpoint resumed on
16 nodes should print `mapping 32 saved streams onto 64 DP ranks, 5 microbatches per rank`.
Each pair of ranks replays the same selection plans and packs disjoint halves
of the ten microbatches. This costs extra CPU work and host memory. Subsequent
checkpoints still contain 32 stream files, so returning to 8 nodes works with
the same files. Missing original files are errors.

For fixed batches, GBS divided by MBS must be an integer multiple of both
the saved stream count and the current DP size. With TP = PP = CP = 1,
four GPUs per node and MBS 2, switching between 512 and 640 nodes requires
GBS divisible by 20,480. The 3B preset uses GBS 640 and cannot run at those
node counts unchanged. This mapping preserves the global set of packed
microbatches for fixed selector weights. Changing GPU grouping can change
training numerics and subsequent learned selection.

On every 40th update (every fourth for smoke), W&B logs
`router_z_loss/layer_02/expert_000` through layer 12 and expert 255.
Each value averages squared logsumexp over all router logits for the
non-padding tokens dispatched to that expert in that update, across all
microbatches and ranks. A token contributes to each of its eight experts.
Experts with no assignments are omitted. The `expert_z_loss` record in
`daisy/metrics.jsonl` includes assignment counts, including zeros.
These diagnostics exclude target and held-out passes and add no penalty.

Compare learn against uniform first. Both draw a 4x candidate window from
daisy-candidates-400b. Uniform selects randomly throughout. Learn uses
md_vjp labels on dense linears starting at step 400, fits the ridge every
four steps and starts using scores after 500 updates. The separate baseline
uses a 1x window on daisy-baseline-100b. Packing cuts the last selected
piece to fit. The sampler can cycle, so this is a training budget and
does not guarantee one pass. Check docs.passes in the metrics.

Each indexed sequence owns one 768-dimensional BF16 mmBERT vector. Pieces
of long sequences share that vector. Counts and byte sizes are validated.
The producer must preserve index order. The .map files are not consulted.
The HQ target supplies the gradient. Each mixed held-out directory yields
one aggregate token loss with no per-document length cap. The reader
assumes the provider handled train/target/held-out deduplication.
