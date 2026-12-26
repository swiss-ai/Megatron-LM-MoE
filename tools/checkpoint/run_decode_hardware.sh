#!/usr/bin/env bash
set -euo pipefail
action=${1:-sweep}
if (($#)); then shift; fi
case "$action" in
    sweep|profile|plan) ;;
    *) echo "usage: $0 [sweep|profile|plan] [options]" >&2; exit 2 ;;
esac
tool=$(realpath "$(dirname "$0")/decode_hardware.py")
out=$(mktemp -d "${OUT_ROOT:-$PWD}/decode-$action.XXXXXX")
echo "Output: $out"
srun --account=infra01 --partition=highprio --qos=highprio \
    --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --time="${TIME_LIMIT:-00:45:00}" \
    --network=disable_rdzv_get \
    --environment="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}" \
    python3 -u "$tool" "$action" --out "$out" --ncu "${NCU:-ncu}" "$@" 2>&1 | tee "$out/run.log"
if [[ -f "$out/$action.csv" ]]; then
    echo "Results: $out/$action.csv"
fi
