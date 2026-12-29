#!/usr/bin/env bash
# Run all requested checkpoints sequentially on one GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=$PWD
root=${CKPT_ROOT:-$repo/_research/results/ckpts/scaling-ladder-v4}
v3=${V3_ROOT:-$repo/_research/results/ckpts/scaling-ladder-v3}
data=${PROBE_DATA:-/ritom/datacache/cscs/swissai/infra01/mixtures/apertus-v2-megachonk-r2-daisy-ablation/heldout/natural-heldout-1m}
diagnostic=${DIAGNOSTIC:-paths}
case "$diagnostic" in
    paths|matched|retention|gates|all) ;;
    *) echo "Use DIAGNOSTIC=paths, matched, retention, gates or all" >&2; exit 2 ;;
esac
out=$(mktemp -d "$repo/nor-$diagnostic.XXXXXX")
echo "Output: $out"
if (( $# == 0 )); then set -- gated nested nor7; fi
shopt -s nullglob
jobs=()
read -ra steps <<< "${STEPS:-8717}"
for mode in "$@"; do
    code=$repo
    dir=$root
    prefix=0.6b-gqa-$mode
    case "$mode" in
        gated|nested|noentry|noouternorms|nor7|global|localglobal) ;;
        gqa|mla|lb|lb-gqa)
            dir=$v3
            prefix=0.6b-${mode/lb/shared-latent}
            code=${LB_REPO:-$out/lb-code}
            if [[ -z ${LB_REPO:-} && ! -d $code ]]; then
                mkdir "$code"
                # Use the evaluation branch that also supports grouped queries inside LB.
                ref=${LB_REF:-origin/analysis/latent-subspaces}
                if ! git rev-parse --verify --quiet "$ref^{commit}" >/dev/null; then
                    echo "Missing $ref. Run git fetch origin analysis/latent-subspaces or set LB_REF." >&2
                    exit 1
                fi
                git rev-parse "$ref" > "$out/lb-commit.txt"
                git archive "$ref" | tar -x -C "$code"
            fi
            [[ -f $code/gpt_builders.py ]] || exit 1
            if [[ $mode == lb-gqa ]] && ! grep -q 'shared_latent_block_num_query_groups:' \
                "$code/megatron/core/transformer/transformer_config.py"; then
                echo "LB-GQA requires grouped queries. Unset LB_REPO and set LB_REF=origin/analysis/latent-subspaces." >&2
                exit 1
            fi ;;
        *) echo "Unknown mode $mode" >&2; exit 2 ;;
    esac
    case "${ONLY_SKIP:-0}-$mode" in
        0-*|1-global|1-nor7|1-localglobal) ;;
        *) echo "ONLY_SKIP requires global, nor7 or localglobal" >&2; exit 2 ;;
    esac
    runs=("$dir"/"$prefix"-muonmd-*-megachonk)
    for step in "${steps[@]}"; do
        [[ $step =~ ^[1-9][0-9]*$ ]] || exit 2
        printf -v iter 'iter_%07d' "$step"
        if (( ${#runs[@]} != 1 )) || [[ ! -f ${runs[0]}/$iter/.metadata ]]; then
            echo "Need one $prefix run with $iter/.metadata under $dir. Found ${runs[*]}" >&2
            exit 1
        fi
        jobs+=("$mode" "$step" "${runs[0]}" "$code")
    done
done
(( ${#jobs[@]} > 0 ))
srun --account=infra01 --partition=highprio --qos=highprio --nodes=1 --ntasks=1 \
    --gpus-per-task=1 --time="${TIME_LIMIT:-02:00:00}" --network=disable_rdzv_get \
    --environment="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}" \
    bash -euc '
    repo=$1 out=$2 data=$3 count=$4 length=$5 skip=$6
    export DIAGNOSTIC=$7
    shift 7
    export WANDB_MODE=disabled
    while (( $# )); do
        mode=$1 step=$2 ckpt=$3 code=$4
        shift 4
        cd "$code"
        extra=()
        case "$mode" in
            mla|lb|lb-gqa) extra+=(--rope-type rope) ;;
        esac
        if [[ $mode == lb || $mode == lb-gqa ]]; then
            w=1088
            if [[ $mode == lb-gqa ]]; then
                w=1344
                extra+=(--shared-latent-block-num-query-groups 1)
            fi
            extra+=(--shared-latent-block --shared-latent-block-norm-position latent
                --shared-latent-block-subtract-input none
                --shared-latent-block-shared-expert-widths 0 "$w" "$w" "$w" "$w" "$w" "$w")
        fi
        echo "Probing $mode $ckpt $step"
        PYTHONPATH="$code:$repo/_research/packages${PYTHONPATH:+:$PYTHONPATH}" \
        python3 -m torch.distributed.run --standalone --nproc-per-node=1 "$repo/tools/probe_nor_paths.py" \
            "$mode" "$out" "$data" "$step" "$count" "$length" "$skip" \
            --load "$ckpt" --ckpt-step "$step" --ckpt-format torch_dist --use-checkpoint-args \
            --no-load-optim --no-load-rng --exit-on-missing-checkpoint \
            --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$repo/_research/data/apertus-mul-200k-tokenizer" \
            --make-vocab-size-divisible-by 128 --micro-batch-size 1 --global-batch-size 1 \
            --bf16 --no-gradient-accumulation-fusion --no-rope-fusion --enable-experimental \
            --moe-router-dtype fp32 --moe-token-dispatcher-type allgather \
            --transformer-impl transformer_engine --attention-backend auto "${extra[@]}"
    done
    ' bash "$repo" "$out" "$data" "${WINDOWS:-32}" "${LENGTH:-1024}" "${ONLY_SKIP:-0}" "$diagnostic" "${jobs[@]}" \
    2>&1 | tee "$out/probe.log"
if [[ $diagnostic == paths ]]; then
    python3 tools/report_nor_paths.py "$out" | tee "$out/report.txt"
else
    python3 tools/report_nor_diagnostics.py "$out" | tee "$out/report.txt"
fi
