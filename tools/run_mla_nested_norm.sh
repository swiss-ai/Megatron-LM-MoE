#!/usr/bin/env bash
# Preview by default. Example: bash tools/run_mla_nested_norm.sh all --outer-sqrt-l --submit
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
framework=_research/launch/framework
dest=$framework/sizes/scaling-ladder-v3
case "${1:-all}" in
    all) sizes=(3b 8.7b) ;;
    3b|8.7b) sizes=("$1") ;;
    *) echo "Usage: bash tools/run_mla_nested_norm.sh [3b|8.7b|all] [--outer-sqrt-l] [--submit]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
variant=mla-nested-norm
if [[ ${1:-} == --outer-sqrt-l ]]; then
    variant=mla-nested-norm-outer-sqrt-l
    shift
fi
if (( $# > 1 )) || [[ $# -eq 1 && $1 != --submit ]]; then
    echo "Use [--outer-sqrt-l] [--submit] after the size" >&2
    exit 2
fi

# Render standalone size files so Slurm sees the same settings at submission and start.
render() {
    local template=tools/$1-mla-nested-norm.sh
    if [[ $variant == mla-nested-norm ]]; then
        cat "$template"
    else
        sed -e '/^    --nested-moe-residual norm$/a\    --residual-scale-placement outer-sqrt-l' \
            -e 's/-nested-norm"$/-nested-norm-outer-sqrt-l"/' "$template"
    fi
}

export KDA_WARMUP=0 KDA_FUSED=0 PRELAUNCH_GATE=false
export CONTAINER="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}"
export WANDB_ENTITY=saesara WANDB_PROJECT=shared-latent RUN_TAG=megachonk
export SBATCH_PARTITION=highprio SBATCH_QOS=highprio
# Use each rung's original schedule even in a shell with old experiment overrides.
unset MBS GBS TP EP TRAIN_SAMPLES LR_DECAY_SAMPLES LR_WARMUP_SAMPLES LR_DECAY_STYLE
unset LR MIN_LR MLR GAINS_LR
for size in "${sizes[@]}"; do
    file=$size-$variant.sh
    render "$size" | bash -n
    if [[ -e "$dest/$file" ]] && ! render "$size" | cmp -s - "$dest/$file"; then
        echo "Existing size file differs: $dest/$file" >&2
        exit 1
    fi
    (
        source <(render "$size")
        if [[ $variant == mla-nested-norm-outer-sqrt-l ]]; then
            [[ ${EXTRA_NETWORK_ARGS[*]} == *"--nested-moe-residual norm --residual-scale-placement outer-sqrt-l"* &&
               $ARCH_KNOB_STR == *-nested-norm-outer-sqrt-l ]] || exit 1
        fi
        printf '%s | %s nodes | GBS %s | %s steps | %s/%s\n' \
            "$size-$variant" "$DEFAULT_NODES" "$GBS" "$((TRAIN_SAMPLES / GBS))" "$WANDB_ENTITY" "$WANDB_PROJECT"
    )
done
if [[ ${1:-} != --submit ]]; then
    echo "Preview only. Append --submit after the size selection to launch."
    exit 0
fi
[[ -f "$framework/submit.sh" && -d "$dest" ]] || {
    echo "Missing training framework or size directory under $framework" >&2
    exit 1
}
for size in "${sizes[@]}"; do
    file=$size-$variant.sh
    [[ -e "$dest/$file" ]] || (set -C; render "$size" > "$dest/$file")
done
for size in "${sizes[@]}"; do
    (
        name=$size-$variant
        source "$dest/$name.sh"
        export NODES="$DEFAULT_NODES" SBATCH_NODES="$DEFAULT_NODES"
        export MBS GBS TP EP TRAIN_SAMPLES LR_DECAY_SAMPLES LR_WARMUP_SAMPLES LR_DECAY_STYLE
        export LR MIN_LR MLR GAINS_LR
        bash "$framework/submit.sh" --size "scaling-ladder-v3/$name" --recipe md_decoupling
    )
done
