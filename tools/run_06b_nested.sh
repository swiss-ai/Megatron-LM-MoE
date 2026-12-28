#!/usr/bin/env bash
# Generate standalone configs so queued jobs never depend on a mutable mode variable.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
framework=_research/launch/framework
dest=$framework/sizes/scaling-ladder-v3
case "${1:-all}" in
    all) modes=(plain norm projected update) ;;
    plain|norm|projected|update) modes=("$1") ;;
    *) echo "Usage: bash tools/run_06b_nested.sh [all|plain|norm|projected|update] [--submit]" >&2; exit 2 ;;
esac
if (( $# > 2 )) || [[ $# -eq 2 && $2 != --submit ]]; then
    echo "Use --submit as the second argument" >&2
    exit 2
fi
export KDA_WARMUP=0 KDA_FUSED=0 PRELAUNCH_GATE=false
export CONTAINER="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}"
export WANDB_ENTITY=saesara WANDB_PROJECT=shared-latent RUN_TAG=megachonk
export SBATCH_PARTITION=highprio SBATCH_QOS=highprio NODES=8 SBATCH_NODES=8
export MBS=2 GBS=512 TP=1 EP=4 TRAIN_SAMPLES=4463104
export LR=3.22781e-3 MLR=1.60820e-2 GAINS_LR=3.22781e-3
export LR_DECAY_SAMPLES=4463104 LR_WARMUP_SAMPLES=44544
render() {
    sed "s/@MODE@/$1/g" tools/0.6b-mla-nested.sh
}
for mode in "${modes[@]}"; do
    size=0.6b-mla-nested-$mode
    render "$mode" | bash -n
    if [[ -e "$dest/$size.sh" ]] && ! render "$mode" | cmp -s - "$dest/$size.sh"; then
        echo "Existing size file differs: $dest/$size.sh" >&2
        exit 1
    fi
    echo "8 nodes | $size | md_decoupling | saesara/shared-latent"
done
if [[ ${2:-} != --submit ]]; then
    echo "Preview only. Append --submit after the mode selection to launch."
    exit 0
fi
[[ -f "$framework/submit.sh" && -d "$dest" ]] || {
    echo "Missing training framework or size directory under $framework" >&2
    exit 1
}
for mode in "${modes[@]}"; do
    file=$dest/0.6b-mla-nested-$mode.sh
    [[ -e "$file" ]] || (set -C; render "$mode" > "$file")
done
for mode in "${modes[@]}"; do
    bash "$framework/submit.sh" --size "scaling-ladder-v3/0.6b-mla-nested-$mode" --recipe md_decoupling
done
