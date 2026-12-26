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

## Directional intervention sweep

From the Spellbook checkout, set sub to the absolute path of the analysis checkout.
The following command runs only the two scales missing from the original 3B study.

    sweep=$(mktemp -d "$PWD/interventions.XXXXXX")
    uv run python "$sub/tools/checkpoint/submit_latent_capture.py" --intervene --sweep \
        --sizes 0.6b 8.7b --rank 64 --max-active 3 --out "$sweep" --submit
    cat "$sweep/jobs.tsv"

Omit --submit to render only. Each model and size gets one highprio job with
all four depths and five sequential evaluations per depth. The example runs
six jobs. Use --rank both for both ranks in the same six jobs. This doubles
the number of evaluations per job from 20 to 40 at these two sizes. Each
evaluation loads its own checkpoint. Wall time requests are 12h for one rank
and 24h for two. Jobs are chained using Slurm afterany dependencies.
Once the previous jobs have stopped, repeat the same command with --resume
and the same output directory to skip conditions with a score and four audits.
The jobs.tsv columns are job ID, model and number of evaluations submitted.
The concurrency cap applies per invocation. Each run uses 32 documents per task,
seed 11 and a per-token perturbation capped at 10% of the up-projection norm.
At each token all four perturbations use the same length, reduced if any of
the four projected components is shorter than the cap. The final layer supplies
the far control. It is only two layers ahead for the last 0.6B intervention.

Use --rank normalized in a fresh directory for ranks 32, 64 and 96 at 0.6B,
3B and 8.7B respectively. The 3B conditions are identical in both sweeps.
Depths are 2/3/4/5, 3/5/7/9 and 4/7/10/13. Use --layer instead of --sweep
for one depth, optionally with --models lb for one model.

After all jobs finish, run

    python3 "$sub/tools/checkpoint/report_latent_intervention.py" "$sweep"

Each depth gets its own matched clean reference. Reported BPB is from a limited
sample and should be compared only within the corresponding intervention suite.

## Paired bootstrap for Uncheatable Eval

From the Spellbook checkout on Clariden, run the full evaluation on the nine
main checkpoints. Omit `--submit` to render only. Use a private directory
because sample logs include document text. This does not use the limited
intervention runs. Each job requests one node in highprio with highprio QoS.

```bash
cd /ritom/scratch/cscs/ahuang/spellbook
sub=/ritom/scratch/cscs/ahuang/megatron-subspaces
out=$(mktemp -d "$sub/bpb.XXXXXX")
echo "$out"
uv run python "$sub/tools/checkpoint/submit_latent_capture.py" \
  --bootstrap --sizes 0.6b 3b 8.7b --out "$out" --submit
```

After completion, use NumPy on the CPU. For one scale, supply the same
`--sizes 3b` selection to both commands.

```bash
uv run --with numpy python "$sub/tools/checkpoint/bootstrap_bpb.py" "$out" > "$out/paired.csv" &&
awk -F, 'NR==1 || $2=="overall"' "$out/paired.csv"
```

Each of 10,000 draws samples documents with replacement independently within
each subset, using the same indices for all models. The statistic is baseline
BPB minus LB BPB, computed from total bits divided by total bytes within a
subset and averaged equally across the 15 subsets. Positive values favor LB.
The 95% percentile intervals are pointwise and conditional on these checkpoints
and domains. They do not measure training variability. Check the reconstructed
scores against the paper before quoting intervals from new evaluations.

## LB-GQA write experiments

From Spellbook, use the analysis checkout for both the scripts and the model.
The four single-node highprio jobs cover 0.6B, 3B, 8.7B and the 3B width-824
control. The first clean pass per checkpoint captures write moments and
boundary gains. Subsequent passes measure matched interventions at four
depths. This uses 32 documents per task and does not rerun full UE.

    sub=/ritom/scratch/cscs/ahuang/megatron-subspaces
    out=$(mktemp -d "$sub/lb-gqa-writes.XXXXXX")
    echo "$out"
    bash "$sub/tools/checkpoint/run_lb_gqa_writes.sh" submit "$out"

Use render instead of submit to inspect the scripts. Once jobs have stopped,
use resume with the same directory to retry incomplete conditions. After
completion, run the following from Spellbook.

    bash "$sub/tools/checkpoint/run_lb_gqa_writes.sh" report "$out"

The report checks the perturbation audits and writes interventions.log.
One additional highprio allocation reads the checkpoints and clean captures,
then saves alignment.svg, pairs.csv and summary.csv in alignment.*. The
capture-only CSV leaves the full benchmark BPB field empty.
