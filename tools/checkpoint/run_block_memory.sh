#!/usr/bin/env bash
# One GPU for the complete sweep. Run from a shared filesystem.
set -euo pipefail
tool=$(realpath "$(dirname "$0")/block_memory.py")
out=$(mktemp -d "${OUT_ROOT:-$PWD}/block-memory.XXXXXX")
echo "Output: $out"
srun --account=infra01 --partition=highprio --qos=highprio \
    --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --time=00:30:00 \
    --network=disable_rdzv_get \
    --environment="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}" \
    python3 -u "$tool" --out "$out/results.csv" "$@" | tee "$out/run.log"
if [[ -f "$out/results.csv" ]]; then
    echo "Results: $out/results.csv"
fi
