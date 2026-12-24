#!/usr/bin/env bash
# Run from Spellbook. Each submission selects exactly two 3B models.
set -euo pipefail
tools=$(dirname "$(realpath "$0")")
mode=${1:?experts, norms, or report}
out=${2:?output directory}
shift 2
case "$mode" in
    experts|norms)
        uv run python "$tools/submit_latent_capture.py" --ablations "$mode" --out "$out" --submit "$@"
        ;;
    report)
        result=$(mktemp -d "$out/alignment.XXXXXX")
        echo "Results: $result/summary.csv"
        srun --account=infra01 --partition=highprio --qos=highprio \
            --nodes=1 --ntasks=1 --cpus-per-task=8 --time=00:30:00 \
            --network=disable_rdzv_get \
            --environment="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}" \
            python3 -u "$tools/report_lb_ablations.py" "$(realpath "$out")" \
            --out "$(realpath "$result")" "$@" | tee "$result/report.log"
        ;;
    *) echo "Expected experts, norms, or report" >&2; exit 2 ;;
esac
