# shellcheck shell=bash
# Layer 1 retains MLA (448 content + 64 rotary). Layers 2-12 cache 440
# learned content + 64 rotary + 8 BF16 inverse key RMS values = 512 scalars.
# Relative to LB-DR the extra 512*504 - 8*8*(64+128) = 245760 weights
# per block are offset exactly by removing 160 shared SwiGLU units.
# TP=1 keeps the learned KV projection unsharded.

NUM_LAYERS=12
HIDDEN=1024
FFN_HIDDEN=5184
NUM_HEADS=8
NUM_KV_HEADS=$NUM_HEADS  # MLA owns the dense attention layout.
SEQ_LEN=8192

MBS=${MBS:-2}
GBS=${GBS:-640}
TP=${TP:-1}
EP=${EP:-4}
CP=1
FP8=0

TRAIN_SAMPLES=${TRAIN_SAMPLES:-11100800}
LR_DECAY_SAMPLES=${LR_DECAY_SAMPLES:-$TRAIN_SAMPLES}
LR_WARMUP_SAMPLES=${LR_WARMUP_SAMPLES:-110720}  # 1%, rounded down to a full batch.
# Start square-root decay immediately after warmup.
LR_DECAY_STYLE=${LR_DECAY_STYLE:-WSD}
LR_WSD_DECAY_STYLE=minus_sqrt
LR_WSD_DECAY_SAMPLES=$((LR_DECAY_SAMPLES - LR_WARMUP_SAMPLES))
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}

LR=${LR:-3.03851e-3}
MIN_LR=1e-4
MLR=${MLR:-1.51389e-2}
GAINS_LR=${GAINS_LR:-$LR}

APERTUS_TRACK=chonk
DATA_ROOT=${DATA_ROOT:-/ritom/datacache/cscs/swissai/infra01/mixtures/apertus-v2-megachonk-20260908/tranche_00/}
DATA_SOURCES=${DATA_SOURCES:-"."}

LATENT_DIM=512
# MLA caches the compressed KV and a separate 64-wide RoPE key.
MLA_ARGS=(
    --q-lora-rank "$LATENT_DIM"
    --kv-lora-rank 448
    --qk-head-dim 64
    --qk-pos-emb-head-dim 64
    --v-head-dim 128
    --rope-type rope
)

MOE_ARGS=(
    --num-experts 256
    --moe-router-topk 8
    --moe-ffn-hidden-size 576
    --moe-shared-expert-intermediate-size 2096
    --moe-latent-size "$LATENT_DIM"
    --moe-layer-freq "([0]*1+[1]*11)"
    --expert-tensor-parallel-size 1
)

MOE_FP8_DISPATCH=${MOE_FP8_DISPATCH:-0}
CHECK_GRAD_NORM=${CHECK_GRAD_NORM:-1}
KDA_FUSED=0
USE_CUDA_GRAPH=0  # marin_exact retains margins with a Python-side cursor.
NSYS_PROFILER=false

EXTRA_NETWORK_ARGS=(
    --no-rope-fusion
    --qk-layernorm
    --shared-latent-block
    --shared-latent-block-decoupled-rope
    --shared-latent-block-learned-kv
    --shared-latent-block-kv-width 504
    --shared-latent-block-norm-position latent
    --shared-latent-block-subtract-input none
    --shared-latent-block-shared-expert-widths 0 2112 2096 2096 2112 2096 2096 2112 2096 2096 2112 2096
    --swiglu
    --sandwich-norm
    --goldfish-loss
    --goldfish-k 50
    --goldfish-h 50
    --enable-experimental
    --moe-permute-fusion
    --moe-router-quantile-balancing-method marin_exact
    --moe-router-quantile-balancing-marin-exact-store cpu
    --moe-router-violation-metrics mbs seq ep
    --moe-router-bias-metrics
    --distributed-timeout-minutes "${DIST_TIMEOUT_MIN:-20}"
)

ARCH_KNOB_STR="ladder4to1-lb-inner-mla-kv504-8h-latent512-e256-top8"

DEFAULT_NODES=16
DEFAULT_TIME=72:00:00
EXIT_DURATION_MINS=${EXIT_DURATION_MINS:-4305}

# Prepend cache setup to the training shell that srun starts inside the container.
# The launcher builds that shell command after sourcing this size file.
srun() {
    local -a launch_args=("$@")
    local last=$((${#launch_args[@]} - 1))
    if ((last >= 2)) && [[ "${launch_args[last-2]}" == bash &&
        "${launch_args[last-1]}" == -c &&
        "${launch_args[last]}" == 'export APERTUS_PHASE_CONTAINER_STARTED='* ]]; then
        launch_args[last]='
cache_root="/tmp/megatron-jit-${UID}/${SLURM_JOB_ID}/${SLURM_NODEID}"
export TRITON_CACHE_DIR="$cache_root/triton"
export TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" || exit 1
if [ "${SLURM_LOCALID:-0}" = 0 ]; then
    printf "Compiler caches on %s: %s %s\n" \
        "$(hostname)" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
    df -PT "$cache_root"
fi
'"${launch_args[last]}"
    fi
    command srun "${launch_args[@]}"
}
