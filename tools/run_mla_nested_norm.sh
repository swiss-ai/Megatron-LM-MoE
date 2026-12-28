#!/usr/bin/env bash
# Preview by default. Pass 3b, 8.7b or all followed by --submit to launch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
framework=_research/launch/framework
dest=$framework/sizes/scaling-ladder-v3
case "${1:-all}" in
    all) sizes=(3b 8.7b) ;;
    3b|8.7b) sizes=("$1") ;;
    *) echo "Usage: bash tools/run_mla_nested_norm.sh [3b|8.7b|all] [--submit]" >&2; exit 2 ;;
esac
if (( $# > 2 )) || [[ $# -eq 2 && $2 != --submit ]]; then
    echo "Use --submit as the second argument" >&2
    exit 2
fi

export KDA_WARMUP=0 KDA_FUSED=0 PRELAUNCH_GATE=false
export CONTAINER="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}"
export WANDB_ENTITY=saesara WANDB_PROJECT=shared-latent RUN_TAG=megachonk
export SBATCH_PARTITION=highprio SBATCH_QOS=highprio
# Use each rung's original schedule even in a shell with old experiment overrides.
unset MBS GBS TP EP TRAIN_SAMPLES LR_DECAY_SAMPLES LR_WARMUP_SAMPLES LR_DECAY_STYLE
unset LR MIN_LR MLR GAINS_LR
for size in "${sizes[@]}"; do
    file=$size-mla-nested-norm.sh
    bash -n "tools/$file"
    if [[ -e "$dest/$file" ]] && ! cmp -s "tools/$file" "$dest/$file"; then
        echo "Existing size file differs: $dest/$file" >&2
        exit 1
    fi
    (
        source "tools/$file"
        printf '%s | %s nodes | GBS %s | %s steps | %s/%s\n' \
            "$size" "$DEFAULT_NODES" "$GBS" "$((TRAIN_SAMPLES / GBS))" "$WANDB_ENTITY" "$WANDB_PROJECT"
    )
done
if [[ ${2:-} != --submit ]]; then
    echo "Preview only. Append --submit after the size selection to launch."
    exit 0
fi
[[ -f "$framework/submit.sh" && -d "$dest" ]] || {
    echo "Missing training framework or size directory under $framework" >&2
    exit 1
}
for size in "${sizes[@]}"; do
    file=$size-mla-nested-norm.sh
    [[ -e "$dest/$file" ]] || (set -C; cat "tools/$file" > "$dest/$file")
done
for size in "${sizes[@]}"; do
    (
        name=$size-mla-nested-norm
        source "$dest/$name.sh"
        export NODES="$DEFAULT_NODES" SBATCH_NODES="$DEFAULT_NODES"
        export MBS GBS TP EP TRAIN_SAMPLES LR_DECAY_SAMPLES LR_WARMUP_SAMPLES LR_DECAY_STYLE
        export LR MIN_LR MLR GAINS_LR
        bash "$framework/submit.sh" --size "scaling-ladder-v3/$name" --recipe md_decoupling
    )
done
