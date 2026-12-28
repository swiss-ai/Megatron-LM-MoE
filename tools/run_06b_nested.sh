#!/usr/bin/env bash
# Generate standalone configs so queued jobs never depend on a mutable mode variable.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
framework=_research/launch/framework
dest=$framework/sizes/scaling-ladder-v3
case "${1:-all}" in
    all) modes=(plain norm projected update) ;;
    scaling) modes=(unscaled norm-outer) ;;
    plain|norm|projected|update|unscaled|norm-outer|norm-outer-sqrt-l) modes=("$1") ;;
    *) echo "Usage: bash tools/run_06b_nested.sh [all|plain|norm|projected|update|scaling|unscaled|norm-outer|norm-outer-sqrt-l] [--submit]" >&2; exit 2 ;;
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
size_name() {
    if [[ $1 == unscaled ]]; then echo 0.6b-mla-unscaled; else echo "0.6b-mla-nested-$1"; fi
}
render() {
    local template=tools/0.6b-mla-nested.sh flags suffix
    # common.sh enables --residual-output-scaling. Keep its initialization in both controls.
    case "$1" in
        unscaled) flags="--residual-scale-placement none"; suffix=unscaled ;;
        norm-outer|norm-outer-sqrt-l)
            flags="--nested-moe-residual norm --residual-scale-placement ${1#norm-}"
            suffix=nested-$1 ;;
        *) sed "s/@MODE@/$1/g" "$template"; return ;;
    esac
    sed -e '/^NESTED_MODE=/d' \
        -e "s/^    --nested-moe-residual .*/    $flags/" \
        -e "s/-nested-[$]NESTED_MODE/-$suffix/" "$template"
}
for mode in "${modes[@]}"; do
    size=$(size_name "$mode")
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
    file=$dest/$(size_name "$mode").sh
    [[ -e "$file" ]] || (set -C; render "$mode" > "$file")
done
for mode in "${modes[@]}"; do
    bash "$framework/submit.sh" --size "scaling-ladder-v3/$(size_name "$mode")" --recipe md_decoupling
done
