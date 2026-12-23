#!/usr/bin/env bash
# Run from a login node. No modification of the training checkout or checkpoint.
set -euo pipefail
tool=$(realpath "$(dirname "$0")/latent_subspaces.py")
root=${CKPT_ROOT:-/ritom/scratch/cscs/ahuang/megatron-apertus-moe/_research/results/ckpts/scaling-ladder-v3}
flags=()
if [[ ${1:-} == --compare-3b ]]; then
    flags+=(--compare-3b)
    shift
    if (($# == 0)); then
        shopt -s nullglob
        for variant in gqa mla shared-latent shared-latent-paired; do
            dirs=("$root"/3b-"$variant"-muonmd-*-megachonk/iter_0017345)
            if ((${#dirs[@]} != 1)) || [[ ! -f "${dirs[0]}/.metadata" ]]; then
                echo "Expected one complete 3b-$variant step 17345 under $root, found: ${dirs[*]:-none}" >&2
                exit 1
            fi
            set -- "$@" "${dirs[0]}"
        done
    fi
elif (($# == 0)); then
    shopt -s nullglob
    for variant in shared-latent shared-latent-paired; do
        dirs=("$root"/3b-"$variant"-muonmd-*-megachonk)
        if ((${#dirs[@]} != 1)); then
            echo "Expected one 3b-$variant run under $root, found ${#dirs[@]}. Pass explicit paths instead." >&2
            exit 1
        fi
        set -- "$@" "${dirs[0]}"
    done
fi
paths=()
for path in "$@"; do
    paths+=("$(realpath -e "$path")")
done
out=$(mktemp -d "$PWD/latent-subspaces.XXXXXX")
echo "Output: $out/pairs.csv"
srun --account=infra01 --partition=highprio --qos=highprio \
    --nodes=1 --ntasks=1 --cpus-per-task=8 --time=00:30:00 \
    --network=disable_rdzv_get \
    --environment="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}" \
    python3 -u "$tool" --out "$out/pairs.csv" --summary "$out/summary.csv" \
    --top "${TOP:-64}" "${flags[@]}" "${paths[@]}" | tee "$out/summary.txt"
