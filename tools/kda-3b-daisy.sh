# shellcheck shell=bash
DEFAULT_NODES=16
DEFAULT_TIME=72:00:00
EXIT_DURATION_MINS=4305
NUM_LAYERS=12
HIDDEN=1024
FFN_HIDDEN=5184
NUM_HEADS=8
NUM_KV_HEADS=4
MLA_ARGS=()
SEQ_LEN=8192
MBS=2
GBS=640
EP=4
TP=1
PP=1
CP=1
FP8=0
USE_CUDA_GRAPH=0
RECOMPUTE_MODULES=""
MOE_DISPATCHER=alltoall
MOE_EP_COMM_OVERLAP=0
MOE_FP8_DISPATCH=0
CHECK_GRAD_NORM=1
NSYS_PROFILER=false
APERTUS_TRACK=chonk

DAISY_ROOT=${DAISY_ROOT:-/ritom/datacache/cscs/swissai/infra01/mixtures/apertus-v2-megachonk-r2-daisy-ablation}
DAISY_MODE=${DAISY_MODE:-smoke}
DATA_ROOT="$DAISY_ROOT/daisy-candidates-400b"
DATA_SOURCES=.
mult=4
refresh=40
label_start=400
scorer_start=500
period=4
SAVE_INTERVAL=1000
case "$DAISY_MODE" in
    baseline) DATA_ROOT="$DAISY_ROOT/daisy-baseline-100b"; mult=1 ;;
    uniform|learn) ;;
    smoke)
        DEFAULT_NODES=1
        GBS=16
        refresh=4
        label_start=1
        scorer_start=3
        period=1
        SAVE_INTERVAL=4
        EXIT_DURATION_MINS=55
        ;;
    *) echo "Invalid DAISY_MODE $DAISY_MODE" >&2; exit 1 ;;
esac
ARCH_KNOB_STR="kda31-daisy-$DAISY_MODE"
TRAIN_SAMPLES=$((100000000000 / SEQ_LEN / GBS * GBS))
LR_WARMUP_SAMPLES=$((TRAIN_SAMPLES / 100 / GBS * GBS))
if [[ "$DAISY_MODE" == smoke ]]; then
    TRAIN_SAMPLES=$((GBS * 8))
    LR_WARMUP_SAMPLES=$GBS
fi
LR_DECAY_SAMPLES=$TRAIN_SAMPLES
LR_DECAY_STYLE=WSD
LR_WSD_DECAY_STYLE=minus_sqrt
LR_WSD_DECAY_SAMPLES=$((TRAIN_SAMPLES - LR_WARMUP_SAMPLES))
LR=3.03e-3
MIN_LR=1e-4
MLR=1.51e-2
GAINS_LR=$LR

MOE_ARGS=(
    --num-experts 256 --moe-router-topk 8
    --moe-ffn-hidden-size 576 --moe-shared-expert-intermediate-size 576
    --moe-latent-size 512 --moe-layer-freq "([0]*1+[1]*11)"
    --expert-tensor-parallel-size 1
)
EXTRA_NETWORK_ARGS=(
    --experimental-attention-variant kda
    --linear-attention-safe-output-gate --attention-output-gate
    --linear-attention-freq "([1,1,1,0]*3)" --no-rope-freq 1
    --linear-conv-kernel-dim 4
    --linear-key-head-dim 128 --linear-value-head-dim 128
    --linear-num-key-heads 8 --linear-num-value-heads 8
    --sssglu --sandwich-norm --enable-experimental
    --goldfish-loss --goldfish-k 50 --goldfish-h 50
    --dataloader-inter-document-masking
    --daisy-tranche "$DATA_ROOT" --daisy-select-mult "$mult"
    --daisy-eval "hq=$DAISY_ROOT/heldout/hq-heldout-1m,natural=$DAISY_ROOT/heldout/natural-heldout-1m"
    --daisy-log-expert-z-loss
    --daisy-refresh "$refresh" --daisy-metrics-every "$refresh"
)
if [[ "$DAISY_MODE" == learn || "$DAISY_MODE" == smoke ]]; then
    EXTRA_NETWORK_ARGS+=(
        --daisy-learn --daisy-target-dir "$DAISY_ROOT/targets/hq-target-4m"
        --daisy-precond md_vjp --daisy-ridge-decay 0.995
        --daisy-label-start "$label_start" --daisy-scorer-start "$scorer_start"
        --daisy-label-every "$period" --daisy-update-every "$period"
    )
fi
