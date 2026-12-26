#!/usr/bin/env bash
# Run inside Spellbook. No training jobs and no full UE reruns.
set -euo pipefail
tools=$(dirname "$(realpath "$0")")
mode=${1:?render, submit, resume, or report}
out=${2:?output directory}
case "$mode" in
    render|submit|resume)
        flags=()
        if [[ "$mode" != render ]]; then flags+=(--submit); fi
        if [[ "$mode" == resume ]]; then flags+=(--resume); fi
        uv run python "$tools/submit_latent_capture.py" --lb-gqa all \
            --intervene --sweep --rank both --sizes 0.6b 3b 8.7b \
            --max-active 4 --out "$out" "${flags[@]}"
        ;;
    report)
        test -f "$out/grouped.json"
        python3 "$tools/report_latent_intervention.py" "$out" | tee "$out/interventions.log"
        bash "$tools/run_lb_ablations.sh" report "$out" --lb-gqa all --captures-only
        ;;
    *) echo "Expected render, submit, resume, or report" >&2; exit 2 ;;
esac
