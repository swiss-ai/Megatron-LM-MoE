#!/usr/bin/env bash
set -euo pipefail
tool=$(realpath "$(dirname "$0")/latent_ladder.py")
out=$(mktemp -d "${OUT_ROOT:-$PWD}/latent-ladder.XXXXXX")
echo "Output: $out"
srun --account=infra01 --partition=highprio --qos=highprio \
    --nodes=1 --ntasks=1 --cpus-per-task=8 --time=03:00:00 \
    --network=disable_rdzv_get \
    --environment="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}" \
    python3 -u "$tool" --out "$out" "$@" | tee "$out/run.log"
test -f "$out/COMPLETE" && echo "Results: $out/summary.csv"
