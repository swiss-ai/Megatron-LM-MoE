# shellcheck shell=bash
# Install as _research/launch/framework/sizes/megachonk/kda-5b-offline-kd.sh.

NUM_LAYERS=14
HIDDEN=1280
FFN_HIDDEN=6336
NUM_HEADS=10
NUM_KV_HEADS=5
MLA_ARGS=()
SEQ_LEN=8192

MBS=${MBS:-2}
GBS=${GBS:-768}
EP=${EP:-4}
CP=1
FP8=0

TRAIN_SAMPLES=${TRAIN_SAMPLES:-120849408}
LR_DECAY_SAMPLES=${LR_DECAY_SAMPLES:-120849408}
LR_WARMUP_SAMPLES=${LR_WARMUP_SAMPLES:-1208064}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
LR=${LR:-2.28040e-3}
MIN_LR=${MIN_LR:-4.14619e-5}
MLR=${MLR:-1.13663e-2}
GAINS_LR=${GAINS_LR:-2.28040e-3}

APERTUS_TRACK=chonk
DATA_ROOT=${DATA_ROOT:-/ritom/datacache/cscs/swissai/infra01/mixtures/apertus-5b-750b-8k/tranche_00}
DATA_SOURCES=${DATA_SOURCES:-"."}

MOE_ARGS=(
    --num-experts 256
    --moe-router-topk 8
    --moe-ffn-hidden-size 704
    --moe-shared-expert-intermediate-size 704
    --moe-latent-size 640
    --moe-layer-freq "([0]*1+[1]*13)"
    --expert-tensor-parallel-size 1
)

MOE_FP8_DISPATCH=${MOE_FP8_DISPATCH:-0}
CHECK_GRAD_NORM=${CHECK_GRAD_NORM:-1}
KDA_FUSED=${KDA_FUSED:-1}
NSYS_PROFILER=false

EXTRA_NETWORK_ARGS=(
    --experimental-attention-variant kda
    --linear-attention-safe-output-gate
    --attention-output-gate
    --linear-attention-freq "([1,1,1,0]*3+[1,0])"
    --no-rope-freq 1
    --linear-conv-kernel-dim 4
    --linear-key-head-dim 128
    --linear-value-head-dim 128
    --linear-num-key-heads 10
    --linear-num-value-heads 10
    --log-muon-gains
    --log-muon-sparsity
    --log-muon-per-layer
    --muon-sparsity-thresholds 1e-8 1e-12
    --muon-log-interval 50
    --sssglu
    --sandwich-norm
    --goldfish-loss
    --goldfish-k 50
    --goldfish-h 50
    --dataloader-inter-document-masking
    --enable-experimental
    --moe-permute-fusion
    --moe-router-violation-metrics mbs seq ep
    --moe-router-bias-metrics
    --distributed-timeout-minutes "${DIST_TIMEOUT_MIN:-20}"
    # The teacher used TP2 with vocabulary alignment 128, giving 200192 logits.
    --make-vocab-size-divisible-by 256
    --calculate-per-token-loss
    --offline-kd-manifest "${OFFLINE_KD_MANIFEST:?Set OFFLINE_KD_MANIFEST to the verified replay catalog}"
    --offline-kd-samples "${OFFLINE_KD_SAMPLES:-29296674}"
    --offline-kd-weight "${OFFLINE_KD_WEIGHT:-1.0}"
)

ARCH_KNOB_STR="latmoe-e256-top8-kda31-gqa-offline-kd"
DEFAULT_NODES=48
DEFAULT_TIME=12:00:00
EXIT_DURATION_MINS=${EXIT_DURATION_MINS:-705}
