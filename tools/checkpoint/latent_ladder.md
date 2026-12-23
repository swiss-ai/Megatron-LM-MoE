# Latent subspace analysis on Clariden

Run from the analysis/latent-subspaces checkout. The original run_latent_subspaces.sh
still supports individual checkpoints and reports principal angles.

    bash tools/checkpoint/run_latent_ladder.sh

One highprio allocation runs the three main variants at each size, plus paired
3B. It reads only the projection weights. The default intermediate steps are
the nearest common saved checkpoints to 10%, 25%, 50%, and 75% within each
size. Missing targets may collapse to one step. Check actual step and progress
before comparing sizes. Final steps are 8717, 17345, and 28240.

    bash tools/checkpoint/run_latent_ladder.sh --sizes 3b --fractions --seeds
    bash tools/checkpoint/run_latent_ladder.sh --sizes 0.6b 8.7b --ranks 32 64 --fractions .5

Empty --fractions selects finals only. Empty --seeds skips Gaussian controls.
Use --no-paired to omit the paired 3B ablation. Set --root to an alternate
ladder checkpoint directory. Use only trusted checkpoint files.

Each output directory contains pairs.csv, summary.csv and a COMPLETE marker on
success. Overlap is the mean squared cosine of principal angles. Full uses all
nonzero directions. Each top rank is omitted for pairs narrower than that rank.
The random expectation is max(rank_a, rank_b) / model_width. Excess in the
summary is in percentage points. Distance is in blocks, so a paired block can
span two layers. Compare adjacent with farther within the same architecture.
Layer pairs share weights and are correlated observations.

The gaussian-init rows use independent Gaussian draws with the projection
shapes and dtypes from the indicated final checkpoint. Seeds are 11, 22, 33.
These test an isotropic null. For actual untrained weights additionally pass
--init-root DIR with torch_dist checkpoints directly under DIR/3b-lb,
DIR/3b-mla-lmoe, DIR/3b-gqa-lmoe, DIR/3b-double-lb, etc. Each contains
.metadata. These rows are labeled model-init.

## Held-out activation measurements

    export sub=/ritom/scratch/cscs/ahuang/megatron-subspaces
    cd /ritom/scratch/cscs/ahuang/spellbook
    export cap=$(mktemp -d "$PWD/latent-capture.XXXXXX")
    uv run python "$sub/tools/checkpoint/submit_latent_capture.py" --out "$cap" --sizes 3b --submit

Omit --submit for render-only. Each model uses one node. Logs are in
$cap/logs. Once all four .pt files exist, run

    cd "$sub"
    bash tools/checkpoint/run_latent_ladder.sh --sizes 3b --activations "$cap"

For all ten models use --sizes 0.6b 3b 8.7b in both commands.
Only submit once per output directory while the jobs are running.

The capture uses a limited Uncheatable Eval run, unsuitable for reporting
benchmark scores. It samples rank zero's first 32,768 input positions rounded
up to a complete forward. It excludes padding when the adapter supplies a
padding mask. A token digest and count must agree across variants within a size.
Only uncentered write second moments, counts, digest and checkpoint path are
saved. Capture assumes batch one and unsharded projections.

For each write matrix of token activations X and orthonormal read basis Q,
write-energy is ||XQ||² / ||X||² (Frobenius). The isotropic reference is
rank(Q) / model_width. The statistic describes the raw latent up-projection,
before residual addition. LatentMoE excludes the parallel shared expert and
subsequent post-normalization. Latent Blocks include the inner shared expert.
This is a descriptive alignment measure. It cannot establish that a later
block uses these directions causally.
