#!/usr/bin/env bash
# Example: bash tools/run_v4_gated.sh 0.6b both --submit
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
framework=_research/launch/framework
dest=$framework/sizes/scaling-ladder-v4
usage() {
    echo "Usage: bash tools/run_v4_gated.sh [all|0.6b|3b|8.7b] [both|gated|nested] [--submit]" >&2
    exit 2
}
case "${1:-all}" in
    all) sizes=(0.6b 3b 8.7b) ;;
    0.6b|3b|8.7b) sizes=("$1") ;;
    *) usage ;;
esac
case "${2:-both}" in
    both) modes=(gated nested) ;;
    gated|nested) modes=("$2") ;;
    *) usage ;;
esac
if (( $# > 3 )) || [[ $# == 3 && $3 != --submit ]]; then usage; fi

export KDA_WARMUP=0 KDA_FUSED=0 PRELAUNCH_GATE=false
export CONTAINER="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}"
export WANDB_ENTITY=saesara WANDB_PROJECT=shared-latent RUN_TAG=megachonk
export SBATCH_PARTITION=highprio SBATCH_QOS=highprio

nodes_for_size() {
    if [[ $1 == 8.7b ]]; then echo 24; else echo 8; fi
}

render() {
    local outer=""
    if [[ $2 == nested ]]; then outer=--nested-residual-gate; fi
    sed -e "s/@SIZE@/$1/g" -e "s/@MODE@/$2/g" -e "s/@OUTER@/$outer/" \
        -e "s/@NODES@/$(nodes_for_size "$1")/g" \
        -e '/^[[:space:]]*$/s/.*//' tools/v4-gqa.sh.in
}

jobs=()
for size in "${sizes[@]}"; do
    for mode in "${modes[@]}"; do
        name=$size-gqa-$mode
        jobs+=("$name")
        render "$size" "$mode" | bash -n
        # Accept previously generated 8-node files only if the default is the sole difference.
        if [[ -e "$dest/$name.sh" ]] && ! cmp -s <(render "$size" "$mode") \
            <(sed "s/^DEFAULT_NODES=8$/DEFAULT_NODES=$(nodes_for_size "$size")/" "$dest/$name.sh"); then
            echo "Existing size file differs: $dest/$name.sh" >&2
            exit 1
        fi
        (
            source <(render "$size" "$mode")
            (( GBS % (DEFAULT_NODES * 4 * MBS) == 0 && TRAIN_SAMPLES % GBS == 0 ))
            printf '%s | %s nodes | GBS %s | %s steps | %s/%s\n' \
                "$name" "$DEFAULT_NODES" "$GBS" "$((TRAIN_SAMPLES / GBS))" "$WANDB_ENTITY" "$WANDB_PROJECT"
        )
    done
done
if [[ ${3:-} != --submit ]]; then
    echo "Preview only. Use a size and mode followed by --submit to launch."
    exit 0
fi
[[ -f "$framework/submit.sh" ]] || { echo "Missing $framework/submit.sh" >&2; exit 1; }
mkdir -p "$dest"
for name in "${jobs[@]}"; do
    file=$dest/$name.sh
    if [[ ! -e "$file" ]]; then
        (set -C; render "${name%%-*}" "${name##*-}" > "$file")
    elif [[ $name == 8.7b-* ]] && grep -qx DEFAULT_NODES=8 "$file"; then
        sed -i 's/^DEFAULT_NODES=8$/DEFAULT_NODES=24/' "$file"
    fi
done
for name in "${jobs[@]}"; do
    nodes=$(nodes_for_size "${name%%-*}")
    NODES=$nodes SBATCH_NODES=$nodes bash "$framework/submit.sh" --size "scaling-ladder-v4/$name" --recipe md_decoupling
done
