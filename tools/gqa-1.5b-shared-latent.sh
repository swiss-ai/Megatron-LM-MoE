# shellcheck shell=bash

NUM_LAYERS=10
HIDDEN=768
FFN_HIDDEN=4032
NUM_HEADS=6
NUM_KV_HEADS=3
SEQ_LEN=8192
MLA_ARGS=()

MBS=${MBS:-2}
GBS=${GBS:-512}
EP=${EP:-4}
CP=1
FP8=0

TRAIN_SAMPLES=${TRAIN_SAMPLES:-7553024}
LR_DECAY_SAMPLES=${LR_DECAY_SAMPLES:-7553024}
LR_WARMUP_SAMPLES=${LR_WARMUP_SAMPLES:-75264}  # 1%, rounded down to a full batch.
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}

LR=${LR:-2.83e-3}
MIN_LR=${MIN_LR:-5.145454545e-5}
MLR=${MLR:-1.41e-2}
GAINS_LR=${GAINS_LR:-2.83e-3}

APERTUS_TRACK=chonk
DATA_ROOT=${DATA_ROOT:-/ritom/datacache/cscs/swissai/infra01/mixtures/apertus-v2-megachonk-20260908/tranche_00/}
DATA_SOURCES=${DATA_SOURCES:-"."}

LATENT_DIM=384
MOE_ARGS=(
    --num-experts 256
    --moe-router-topk 8
    --moe-ffn-hidden-size 448
    --moe-shared-expert-intermediate-size 1744
    --moe-latent-size "$LATENT_DIM"
    --moe-layer-freq "([0]*1+[1]*9)"
    --expert-tensor-parallel-size 1
)

MOE_FP8_DISPATCH=${MOE_FP8_DISPATCH:-0}
CHECK_GRAD_NORM=${CHECK_GRAD_NORM:-1}
KDA_FUSED=0
NSYS_PROFILER=false

EXTRA_NETWORK_ARGS=(
    --kv-channels 128
    --qk-layernorm
    --shared-latent-block
    --shared-latent-block-norm-position sandwich
    # One dense layer, six 1744-wide shared experts, three 1760-wide shared experts.
    --shared-latent-block-shared-expert-widths 0 1744 1744 1760 1744 1744 1760 1744 1744 1760
    --sssglu
    --sandwich-norm
    --goldfish-loss
    --goldfish-k 50
    --goldfish-h 50
    --enable-experimental
    --moe-permute-fusion
    --moe-router-violation-metrics mbs seq ep
    --moe-router-bias-metrics
    --distributed-timeout-minutes "${DIST_TIMEOUT_MIN:-20}"
)

ARCH_KNOB_STR="gqa6h3kv-shared-latent384-e256-top8"

DEFAULT_NODES=8
DEFAULT_TIME=72:00:00
EXIT_DURATION_MINS=${EXIT_DURATION_MINS:-4305}
