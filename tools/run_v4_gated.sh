#!/usr/bin/env bash
# Example: bash tools/run_v4_gated.sh 0.6b both --submit
# Dense 40-layer comparison: all includes plain, both selects only the two outer residual variants.
# Matched 4,000-step depth sweep: bash tools/run_v4_gated.sh depth all --submit
# KEEL only at both depths: bash tools/run_v4_gated.sh depth keel --submit
# Separate gated controls with peak matrix LR 1e-3: bash tools/run_v4_gated.sh depth gatedmlr001 --submit
# Ungated controls: bash tools/run_v4_gated.sh 0.6b additive --submit
# Plain no-entry NOR with DenseFormer aggregation: bash tools/run_v4_gated.sh 0.6b denseplainnoentry --submit
# Within one block only: bash tools/run_v4_gated.sh 0.6b localplainnoentry --submit
# Per-layer outer gates with output RMSNorm only: bash tools/run_v4_gated.sh large noentry --submit
# Scale the per-layer gated skip without outer RMSNorms: bash tools/run_v4_gated.sh large noouternorms --submit
# One output-normalized skip over the full decoder: bash tools/run_v4_gated.sh all global --submit
# NOR span ablations: bash tools/run_v4_gated.sh 0.6b spans --submit
# Group-local depth mixing and grouped no-entry control (8 nodes each):
# bash tools/run_v4_gated.sh 0.6b depth142 --submit
# Six new placements, excluding nested and noattnnorm: bash tools/run_v4_gated.sh 0.6b norms --submit
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
framework=_research/launch/framework
dest=$framework/sizes/scaling-ladder-v4
norm_modes=(noentry noexit noouternorms noentryattn noexitattn noallthree)
alignment_modes=(norhalf norlearned norfull norcorrected)
usage() {
    echo "       bash tools/run_v4_gated.sh [all|0.6b|3b|8.7b] bench [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh [depth|dense40x4k|dense80x4k] gatedmlr001 [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh [depth|dense40x4k|dense80x4k] [all|plain|gated|noentry|noouternorms|keel] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b keel [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b norpostgate [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 3b norlearned [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b [alignment|${alignment_modes[*]}] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b [mixed|innergated|outergated] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 8.7b [midnorchannel|midnor] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b [noentrynoscale|norfixed|noentryequal] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh dense40 [all|both|plain|noentry|localplainnoentry] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b [plain|plainnoentry|localplainnoentry|denseplainnoentry|additive] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b [parallel|parallelgated|parallelnested] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh [large|3b|8.7b] [noentry|noouternorms] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b [globalablation|global7|localglobal|sigmoidglobal] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b [fused1222|equal1222|sigmoid1222|dense1222|depth142|dense142|noentry142] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b norms [--submit]  # or one of: ${norm_modes[*]}" >&2
    echo "Usage: bash tools/run_v4_gated.sh [all|0.6b|3b|8.7b] [both|gated|nested|global] [--submit]" >&2
    echo "       bash tools/run_v4_gated.sh 0.6b [spans|sublayer|paired|nor142|nor7|stacked|noattnnorm] [--submit]" >&2
    exit 2
}
case "${1:-all}" in
    depth) sizes=(dense40x4k dense80x4k) ;;
    dense40x[24]k|dense80x[24]k) sizes=("$1") ;;
    dense40) sizes=(dense40) ;;
    all) sizes=(0.6b 3b 8.7b) ;;
    large)
        [[ ${2:-} == noentry || ${2:-} == noouternorms ]] || usage
        sizes=(3b 8.7b) ;;
    0.6b|3b|8.7b) sizes=("$1") ;;
    *) usage ;;
esac
mode=${2:-both}
case "${1:-}" in
    depth|dense40x[24]k|dense80x[24]k) mode=depth:${2:-all} ;;
esac
if [[ ${1:-} == dense40 ]]; then mode=dense40:$mode; fi
bench=""
case "$mode" in
    bench)
        modes=(plain gated gatedfast noentrynoscale norfast)
        bench="bench$(date -u +%s)$$"
        echo "Benchmark ID $bench" ;;
    depth:all) modes=(plain gated noentry noouternorms keel) ;;
    depth:gatedmlr001)
        [[ $1 == depth || $1 == dense40x4k || $1 == dense80x4k ]] || usage
        modes=(gatedmlr001) ;;
    depth:plain|depth:gated|depth:noentry|depth:noouternorms|depth:keel) modes=("$2") ;;
    depth:*) usage ;;
    midnor|midnorchannel) [[ $1 == 8.7b ]] || usage; modes=("$2") ;;
    dense40:all) modes=(plain noentry localplainnoentry) ;;
    dense40:both) modes=(noentry localplainnoentry) ;;
    dense40:plain|dense40:noentry|dense40:localplainnoentry) modes=("$2") ;;
    dense40:*) usage ;;
    both) modes=(gated nested) ;;
    gated|nested|global) modes=("$2") ;;
    alignment|norhalf|norlearned|norfull|norcorrected)
        [[ $1 == 0.6b || ( $1 == 3b && $2 == norlearned ) ]] || usage
        if [[ $2 == alignment ]]; then modes=("${alignment_modes[@]}"); else modes=("$2"); fi ;;
    noentrynoscale|norfixed|noentryequal|norpostgate|keel)
        [[ $1 == 0.6b ]] || usage
        modes=("$2") ;;
    plain|plainnoentry|localplainnoentry|denseplainnoentry|additive)
        [[ $1 == 0.6b ]] || usage
        if [[ $2 == additive ]]; then modes=(plain plainnoentry); else modes=("$2"); fi ;;
    mixed|innergated|outergated)
        [[ $1 == 0.6b ]] || usage
        if [[ $2 == mixed ]]; then modes=(innergated outergated); else modes=("$2"); fi ;;
    parallel|parallelgated|parallelnested)
        [[ $1 == 0.6b ]] || usage
        if [[ $2 == parallel ]]; then modes=(parallelgated parallelnested); else modes=("$2"); fi ;;
    noentry|noouternorms)
        [[ $1 != all ]] || usage
        modes=("$2") ;;
    globalablation|global7|localglobal|sigmoidglobal)
        [[ $1 == 0.6b ]] || usage
        if [[ $2 == globalablation ]]; then
            modes=(global localglobal sigmoidglobal)
        elif [[ $2 == global7 ]]; then
            modes=(global)
        else
            modes=("$2")
        fi ;;
    fused1222|equal1222|sigmoid1222|dense1222|depth142|dense142|noentry142)
        [[ $1 == 0.6b ]] || usage
        if [[ $2 == depth142 ]]; then modes=(dense142 noentry142); else modes=("$2"); fi ;;
    spans|sublayer|paired|nor142|nor7|stacked|noattnnorm)
        [[ $1 == 0.6b ]] || usage
        if [[ $2 == spans ]]; then modes=(sublayer paired); else modes=("$2"); fi ;;
    norms)
        [[ $1 == 0.6b ]] || usage
        modes=("${norm_modes[@]}") ;;
    *)
        [[ $1 == 0.6b ]] || usage
        modes=()
        for mode in "${norm_modes[@]}"; do
            if [[ $mode == "$2" ]]; then modes=("$mode"); fi
        done
        (( ${#modes[@]} == 1 )) || usage ;;
esac
if (( $# > 3 )) || [[ $# == 3 && $3 != --submit ]]; then usage; fi

export KDA_WARMUP=0 KDA_FUSED=0 PRELAUNCH_GATE=false
export CONTAINER="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}"
export WANDB_ENTITY=saesara WANDB_PROJECT=shared-latent RUN_TAG=megachonk
export SBATCH_PARTITION=highprio SBATCH_QOS=highprio

nodes_for_job() {
    if [[ -n $bench ]]; then
        case "$1" in
            0.6b) echo 8 ;;
            3b) echo 16 ;;
            8.7b) echo 24 ;;
        esac
        return
    fi
    if [[ $1 == dense* ]]; then echo 4; return; fi
    # Match gated (8 nodes) and noentry (4 nodes), respectively.
    case "$2" in plain) echo 8; return ;; esac
    case "$2" in parallelgated|parallelnested) echo 8; return ;; esac
    case "$2" in localglobal|sigmoidglobal) echo 8; return ;; esac
    case "$2" in fused1222|equal1222|sigmoid1222|dense1222|dense142|noentry142) echo 8; return ;; esac
    if [[ $1 == 0.6b && $2 != gated && $2 != nested && $2 != global ]]; then echo 4; return; fi
    case "$1" in
        3b) echo 16 ;;
        8.7b) echo 24 ;;
        *) echo 8 ;;
    esac
}

render() {
    # Keep previously generated MoE size files byte-identical.
    local -a variant=(-e '/^# @DENSE40@/,/^# @END@/d' -e '/^# @MOE@/d' -e '/^# @END@/d')
    if [[ $1 == dense* ]]; then
        variant=(-e '/^# @MOE@/,/^# @END@/d' -e '/^# @DENSE40@/d' -e '/^# @END@/d')
        # Preserve the original dense40 schedule and checkpoint namespace.
        local layers=40 samples=4463104 dense_mlr=1.60820e-2
        if [[ $2 == gatedmlr001 ]]; then dense_mlr=1e-3; fi
        if [[ $1 == *x[24]k ]]; then
            local budget=${1##*x}
            samples=$((${budget%k} * 1000 * 512))
            if [[ $1 == dense80x* ]]; then layers=80; fi
        fi
        variant+=(-e "s/@DENSE_LAYERS@/$layers/g" -e "s/@DENSE_SAMPLES@/$samples/g"
                  -e "s/@DENSE_MLR@/$dense_mlr/g")
    fi
    local outer=""
    local norm="--sandwich-norm"
    local gates="--residual-gate --residual-gate-temperature 0.3"
    case "$2" in
        # Native KEEL uses a unit carry in layer 1 and 2 * NUM_LAYERS thereafter.
        keel) norm="--keel"; gates="" ;;
        plain) gates="" ;;
        gatedfast) gates+=" --fast-residual-gate" ;;
        norfast)
            gates+=" --fast-residual-gate"
            outer="--nested-residual-gate --nor-skip-entry-norm --nor-skip-entry-scale" ;;
        # Name the gates retained. Both controls use the noentry layout.
        innergated) outer="--nested-residual-gate --nor-skip-entry-norm --nor-additive-outer" ;;
        outergated) outer="--nested-residual-gate --nor-skip-entry-norm --nor-additive-inner" ;;
        plainnoentry|localplainnoentry|denseplainnoentry)
            outer="--nested-residual-gate --nor-skip-entry-norm --nor-additive-merges"
            if [[ $2 == localplainnoentry ]]; then
                outer+=" --nor-local-weighted-average"
                # Mix raw states in the deep dense run. Keep the original 7-layer control intact.
                if [[ $1 == dense40 ]]; then outer+=" --nor-skip-exit-norm"; fi
            fi
            if [[ $2 == denseplainnoentry ]]; then outer+=" --nor-depth-weighted-average"; fi ;;
        midnor|midnorchannel)
            outer="--nested-residual-gate --nor-skip-entry-norm --nor-skip-exit-norm --nor-skip-entry-scale"
            outer+=" --nor-zero-start --nor-start-iteration 14120 --nor-fork-from /ritom/scratch/cscs/ahuang/megatron-apertus-moe/_research/results/ckpts/scaling-ladder-v4/8.7b-gqa-gated-muonmd-lr2.94665e-3-mlr1.46812e-2-v4-gqa-gated-12h3kv-latent768-e256-top8-megachonk/iter_0014000"
            if [[ $2 == midnorchannel ]]; then outer+=" --nor-zero-start-per-channel"; fi ;;
        nested) outer=--nested-residual-gate ;;
        parallelgated) outer=--moe-read-before-attention ;;
        parallelnested) outer="--nested-residual-gate --moe-read-before-attention" ;;
        noattnnorm) outer="--nested-residual-gate --nor-skip-attn-norm" ;;
        norhalf|norlearned|norfull|norcorrected)
            outer="--nested-residual-gate --nor-skip-entry-norm --nor-alignment ${2#nor}" ;;
        noentry|noentrynoscale|norfixed|noentryequal)
            outer="--nested-residual-gate --nor-skip-entry-norm"
            if [[ $2 == noentryequal ]]; then outer+=" --nor-equal-init"; fi
            if [[ $2 == noentrynoscale || $2 == norfixed ]]; then outer+=" --nor-skip-entry-scale"; fi
            if [[ $2 == norfixed ]]; then outer+=" --nor-fixed-outer-gate"; fi ;;
        noexit) outer="--nested-residual-gate --nor-skip-exit-norm" ;;
        norpostgate) outer="--nested-residual-gate --nor-skip-entry-norm --nor-post-gate-norm" ;;
        noouternorms) outer="--nested-residual-gate --nor-skip-entry-norm --nor-skip-exit-norm" ;;
        noentryattn) outer="--nested-residual-gate --nor-skip-entry-norm --nor-skip-attn-norm" ;;
        noexitattn) outer="--nested-residual-gate --nor-skip-exit-norm --nor-skip-attn-norm" ;;
        noallthree) outer="--nested-residual-gate --nor-skip-entry-norm --nor-skip-exit-norm --nor-skip-attn-norm" ;;
        sublayer) outer="--nested-residual-gate --nested-residual-span 1" ;;
        paired) outer="--nested-residual-gate --nested-residual-span 4" ;;
        nor142) outer="--nested-residual-gate --nested-residual-span 8" ;;
        noentry142) outer="--nested-residual-gate --nested-residual-span 8 --nor-skip-entry-norm" ;;
        dense142) outer="--nested-residual-gate --nested-residual-span 8 --nor-skip-entry-norm --nor-dense-history" ;;
        global) outer='--nested-residual-gate --nested-residual-span $((2 * NUM_LAYERS)) --nor-skip-entry-norm' ;;
        localglobal) outer="--nested-residual-gate --nor-skip-entry-norm --nor-global-skip" ;;
        sigmoidglobal|fused1222|equal1222|sigmoid1222|dense1222) outer="--nested-residual-gate --nested-residual-span 4 --nor-skip-entry-norm --nor-dense-history"
            if [[ $2 != dense1222 ]]; then outer+=" --nor-sigmoid-history"; fi
            if [[ $2 == sigmoidglobal ]]; then outer+=" --nor-global-skip"; fi
            if [[ $2 == fused1222 ]]; then outer+=" --nor-fuse-pairs"; fi
            if [[ $2 == equal1222 ]]; then outer+=" --nor-equal-split"; fi ;;
        nor7) outer="--nested-residual-gate --nested-residual-span 14" ;;
        stacked) outer="--nested-residual-gate --nested-residual-span 4 --nested-residual-stack" ;;
    esac
    sed "${variant[@]}" -e "s/@SIZE@/$1/g" -e "s/@MODE@/$2/g" -e "s|@OUTER@|$outer|" -e "s/@GATES@/$gates/" \
        -e "s/@NORM@/$norm/" \
        -e "s/@NODES@/$(nodes_for_job "$1" "$2")/g" \
        -e '/^[[:space:]]*$/s/.*//' tools/v4-gqa.sh.in
    if [[ -n $bench ]]; then
        cat <<EOF

# Keep the original LR schedule. Time only the first 120 updates after startup.
TRAIN_SAMPLES=\$((120 * GBS))
SAVE_INTERVAL=1000000
DEFAULT_TIME=02:00:00
EXIT_DURATION_MINS=115
ARCH_KNOB_STR="v4-$bench-$2"
EXTRA_NETWORK_ARGS+=(--nor-benchmark $bench/$1/$2)
EOF
    fi
}

jobs=()
for size in "${sizes[@]}"; do
    for mode in "${modes[@]}"; do
        name=$size-gqa-${bench:+$bench-}$mode
        jobs+=("$name")
        render "$size" "$mode" | bash -n
        # Accept older generated defaults only if node count is the sole difference.
        if [[ -e "$dest/$name.sh" ]] && ! cmp -s <(render "$size" "$mode") \
            <(sed "s/^DEFAULT_NODES=8$/DEFAULT_NODES=$(nodes_for_job "$size" "$mode")/" "$dest/$name.sh"); then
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
    nodes=$(nodes_for_job "${name%%-*}" "${name##*-}")
    if [[ ! -e "$file" ]]; then
        (set -C; render "${name%%-*}" "${name##*-}" > "$file")
    elif [[ $nodes != 8 ]] && grep -qx DEFAULT_NODES=8 "$file"; then
        sed -i "s/^DEFAULT_NODES=8$/DEFAULT_NODES=$nodes/" "$file"
    fi
done
for name in "${jobs[@]}"; do
    nodes=$(nodes_for_job "${name%%-*}" "${name##*-}")
    NODES=$nodes SBATCH_NODES=$nodes bash "$framework/submit.sh" --size "scaling-ladder-v4/$name" --recipe md_decoupling
done
