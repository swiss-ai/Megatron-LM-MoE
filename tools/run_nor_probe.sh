#!/usr/bin/env bash
# Run both checkpoints sequentially on one GPU. No optimizer or checkpoint writes.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=$PWD
root=${CKPT_ROOT:-$repo/_research/results/ckpts/scaling-ladder-v4}
data=${PROBE_DATA:-/ritom/datacache/cscs/swissai/infra01/mixtures/apertus-v2-megachonk-r2-daisy-ablation/heldout/natural-heldout-1m}
step=${STEP:-8717}
[[ $step =~ ^[1-9][0-9]*$ ]] || exit 2
printf -v iter 'iter_%07d' "$step"
shopt -s nullglob
paths=()
for mode in gated nested; do
    runs=("$root"/0.6b-gqa-"$mode"-muonmd-*-megachonk)
    if (( ${#runs[@]} != 1 )) || [[ ! -f "${runs[0]}/$iter/.metadata" ]]; then
        echo "Expected one 0.6b-gqa-$mode run with $iter/.metadata under $root. Found: ${runs[*]}" >&2
        exit 1
    fi
    paths+=("${runs[0]}")
done
out=$(mktemp -d "$repo/nor-probe.$step.XXXXXX")
echo "Output: $out"
srun --account=infra01 --partition=highprio --qos=highprio --nodes=1 --ntasks=1 \
    --gpus-per-task=1 --time=01:00:00 --network=disable_rdzv_get \
    --environment="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}" \
    bash -euc '
    cd "$1"
    export PYTHONPATH="$1:$1/_research/packages${PYTHONPATH:+:$PYTHONPATH}"
    export WANDB_MODE=disabled
    for mode in gated nested; do
        ckpt=$8
        if [[ $mode == nested ]]; then ckpt=$9; fi
        echo "Probing $mode $ckpt"
        python3 -m torch.distributed.run --standalone --nproc-per-node=1 tools/probe_nor.py \
            "$mode" "$2" "$3" "$4" "$5" "$6" "$7" \
            --load "$ckpt" --ckpt-step "$4" --ckpt-format torch_dist --use-checkpoint-args \
            --no-load-optim --no-load-rng --exit-on-missing-checkpoint \
            --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$1/_research/data/apertus-mul-200k-tokenizer" \
            --make-vocab-size-divisible-by 128 --micro-batch-size 1 --global-batch-size 1 \
            --bf16 --no-gradient-accumulation-fusion --no-rope-fusion --enable-experimental \
            --moe-router-dtype fp32 --moe-token-dispatcher-type allgather \
            --transformer-impl transformer_engine --attention-backend auto
    done
    ' bash "$repo" "$out" "$data" "$step" "${WINDOWS:-32}" "${LENGTH:-1024}" "${BYPASS:-0}" "${paths[@]}" \
    2>&1 | tee "$out/probe.log"
python3 tools/report_nor.py "$out"
