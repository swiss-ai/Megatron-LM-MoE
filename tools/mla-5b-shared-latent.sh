# shellcheck shell=bash
# 5B MLA-derived shared-latent block with MoE.

NUM_LAYERS=14
HIDDEN=1280
FFN_HIDDEN=6336
NUM_HEADS=10
NUM_KV_HEADS=10  # MLA owns the attention layout.
SEQ_LEN=8192

MBS=${MBS:-2}
GBS=${GBS:-768}
EP=${EP:-4}
CP=1
FP8=0

# 129.94B tokens at sequence length 8192, about 157.5 tokens per active parameter.
TRAIN_SAMPLES=${TRAIN_SAMPLES:-15862272}
LR_DECAY_SAMPLES=${LR_DECAY_SAMPLES:-$TRAIN_SAMPLES}
LR_WARMUP_SAMPLES=${LR_WARMUP_SAMPLES:-158208}  # 1%, rounded down to a full batch.
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}

# Ladder anchor: 1.5B, 14,752 steps at GBS 512.
LR=${LR:-3.18635e-3}
MIN_LR=${MIN_LR:-1e-4}
MLR=${MLR:-1.58755e-2}
GAINS_LR=${GAINS_LR:-$LR}

APERTUS_TRACK=chonk
DATA_ROOT=${DATA_ROOT:-/ritom/datacache/cscs/swissai/infra01/mixtures/apertus-v2-megachonk-20260908/tranche_00/}
DATA_SOURCES=${DATA_SOURCES:-"."}

LATENT_DIM=640
MLA_ARGS=(
    --q-lora-rank "$LATENT_DIM"
    --kv-lora-rank "$LATENT_DIM"
    --qk-head-dim 128
    --qk-pos-emb-head-dim 64
    --v-head-dim 128
    --rope-type rope
)
MOE_ARGS=(
    --num-experts 256
    --moe-router-topk 8
    --moe-ffn-hidden-size 704
    --moe-shared-expert-intermediate-size 2592
    --moe-latent-size "$LATENT_DIM"
    --moe-layer-freq "([0]*1+[1]*13)"
    --expert-tensor-parallel-size 1
)

MOE_FP8_DISPATCH=${MOE_FP8_DISPATCH:-0}
CHECK_GRAD_NORM=${CHECK_GRAD_NORM:-1}
KDA_FUSED=0
NSYS_PROFILER=false

EXTRA_NETWORK_ARGS=(
    --no-rope-fusion
    --shared-latent-block
    --shared-latent-block-norm-position sandwich
    --shared-latent-block-subtract-input none
    # One dense layer, four 2592-wide shared experts, nine 2608-wide shared experts.
    --shared-latent-block-shared-expert-widths 0 2608 2608 2592 2608 2608 2592 2608 2608 2592 2608 2608 2592 2608
    --qk-layernorm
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

ARCH_KNOB_STR="mla-qk192-v128-shared-latent640-e256-top8"

DEFAULT_NODES=24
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
