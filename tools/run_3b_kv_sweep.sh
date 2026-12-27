#!/usr/bin/env bash
# Run from the training checkout. Default to a preview. Select 1kv, 4kv or all.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
framework=_research/launch/framework
dest=$framework/sizes/scaling-ladder-v3
case "${1:-all}" in
    all) groups=(1 4) ;;
    1kv|4kv) groups=("${1%kv}") ;;
    *) echo "Usage: bash tools/run_3b_kv_sweep.sh [all|1kv|4kv] [--submit]" >&2; exit 2 ;;
esac
if (( $# > 2 )) || [[ $# -eq 2 && $2 != --submit ]]; then
    echo "Use --submit as the second argument" >&2
    exit 2
fi
export KDA_WARMUP=0 KDA_FUSED=0 PRELAUNCH_GATE=false
export CONTAINER="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}"
export WANDB_ENTITY=saesara WANDB_PROJECT=shared-latent RUN_TAG=megachonk
export SBATCH_PARTITION=highprio SBATCH_QOS=highprio

sizes=()
for g in "${groups[@]}"; do
    for arch in gqa shared-latent-gqa; do
        size=3b-$arch-${g}kv
        sizes+=("$size")
        bash -n "tools/$size.sh"
        if [[ -e "$dest/$size.sh" ]] && ! cmp -s "tools/$size.sh" "$dest/$size.sh"; then
            echo "Existing size file differs: $dest/$size.sh" >&2
            exit 1
        fi
        echo "bash $framework/submit.sh --size scaling-ladder-v3/$size --recipe md_decoupling"
    done
done
if [[ ${2:-} != --submit ]]; then
    echo "Preview only. Append --submit after the group selection to launch."
    exit 0
fi
[[ -f "$framework/submit.sh" && -d "$dest" ]] || {
    echo "Missing training framework or size directory under $framework" >&2
    exit 1
}
for size in "${sizes[@]}"; do
    [[ -e "$dest/$size.sh" ]] || cp -- "tools/$size.sh" "$dest/"
done
for size in "${sizes[@]}"; do
    bash "$framework/submit.sh" --size "scaling-ladder-v3/$size" --recipe md_decoupling
done
