#!/bin/bash
#SBATCH --account=infra01
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=460000
#SBATCH --partition=preemptable
#SBATCH --time=24:00:00
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --output=/capstor/scratch/cscs/fsimin/apertus_daisy/logs/%x-%j.out
#
# DAiSY on Megatron-LM-MoE: dense ~1.5B KDA-hybrid model (megachonk architecture without MoE), Muon, apertus-v2
# datastore sample. One run = one RUN name; submit with
#   RUN=ad1p5b-daisy-l16 LAMBDA=16 LEARN=1 sbatch --job-name=ad1p5b-daisy-l16 daisy/launch/train.sbatch
#   RUN=ad1p5b-uniform   LAMBDA=1  LEARN=0 sbatch --job-name=ad1p5b-uniform   daisy/launch/train.sbatch
#   RUN=ad1p5b-uniform-hq LAMBDA=1 LEARN=0 INCLUDE=hq sbatch --job-name=ad1p5b-uniform-hq daisy/launch/train.sbatch
# INCLUDE=hq: the stream holds only the HQ pool's documents (PREP/include_hq.npz, build_pool.py include), the
# HQ-only uniform baseline; everything else as in the run it is compared with.
# The first job of a run snapshots the checkout's committed HEAD into EXP/code (refuses a dirty checkout);
# every later job of the run (AUTO_REQUEUE chain, resubmits) trains from that snapshot and resumes from EXP/ckpts.
# DRY_RUN=1 bash daisy/launch/train.sbatch prints the Megatron argv.
# Partition: preemptable (user, 2026-11-26): 24 h jobs outside normal's 350-node cap, killed for highprio jobs after
# a 240 s grace. --no-requeue: a preempted job ENDS and the chain's pre-submitted successor (afterany) resumes from the
# last checkpoint (a requeued job would rerun this script and submit a second successor). --exit-signal-handler saves
# a checkpoint when the preemption SIGTERM arrives; otherwise at most SAVE_INTERVAL steps are lost.
set -euo pipefail

: "${RUN:?set RUN}"
WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
STORE=${STORE:-/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy}   # code, envs, tokenizer, run code snapshots (never purged); WORK: run outputs
CHECKOUT=${CHECKOUT:-$STORE/Megatron-LM-MoE}
EXP=$WORK/exps/$RUN
PREP=${PREP:-$WORK/prep}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-$STORE/tokenizers/apertus-mul-200k}
LAMBDA=${LAMBDA:-1}
LEARN=${LEARN:-0}
PRECOND=${PRECOND:-muon_vjp}

## Model: dense, megachonk's architecture (3 KDA : 1 global attention, NoPE, SSSGLU, sandwich norm, QK norm). ##
NUM_LAYERS=${NUM_LAYERS:-25}
HIDDEN=${HIDDEN:-2048}
FFN_HIDDEN=${FFN_HIDDEN:-5632}
NUM_HEADS=$((HIDDEN / 128))
NUM_KV_HEADS=${NUM_KV_HEADS:-4}
SEQ_LEN=${SEQ_LEN:-8192}
INIT_STD=$(awk "BEGIN{printf \"%.7f\", 1/sqrt(${HIDDEN})}")
NLIN=$(( (NUM_LAYERS - 1) / 4 ))              # [1,1,1,0] * NLIN + [0]: globals every 4th layer and the last
[ $((NLIN * 4 + 1)) -eq "$NUM_LAYERS" ] || { echo "NUM_LAYERS must be 4k+1"; exit 1; }

## Batch and budget. ##
MBS=${MBS:-1}                                   # MBS 2 (16k tokens) runs out of memory once the label gates are on
GBS=${GBS:-128}                                 # 128 x 8192 = 1.05M tokens per step
TRAIN_TOKENS=${TRAIN_TOKENS:-50000000000}          # 50B tokens (user, 2026-11-26) = 47,683 steps
TRAIN_ITERS=${TRAIN_ITERS:-$(( TRAIN_TOKENS / (GBS * SEQ_LEN) ))}
WARMUP_ITERS=${WARMUP_ITERS:-2000}
LR=${LR:-5e-4}
MIN_LR=${MIN_LR:-$(awk "BEGIN{printf \"%.4e\", ${LR}/55}")}   # megachonk's max/min ratio
SAVE_INTERVAL=${SAVE_INTERVAL:-800}             # a multiple of the DAiSY refresh (200): resumes refresh at once
SAVE_RETAIN_INTERVAL=${SAVE_RETAIN_INTERVAL:-4000}   # checkpoints kept for good (others deleted once superseded)
EXIT_DURATION_MINS=${EXIT_DURATION_MINS:-1415}

## Muon on the matrices (RMS-matched to AdamW: spectral scale x 0.2), Adam on embeddings / output / norms. ##
MUON_SCALE_MODE=${MUON_SCALE_MODE:-spectral}
MUON_EXTRA_SCALE=${MUON_EXTRA_SCALE:-0.2}
OPTIMIZER=${OPTIMIZER:-dist_muon}

CONTAINER_ENV=${CONTAINER_ENV:-$CHECKOUT/daisy/launch/alps-pytorch2512-a139.toml}
mkdir -p "$EXP" "$EXP/ckpts" "$WORK/logs"

## Code snapshot (first job of the run). ##
CODE=$EXP/code
if [ ! -f "$CODE/pretrain_gpt_daisy.py" ]; then
    if [ -n "$(git -C "$CHECKOUT" status --porcelain --untracked-files=no)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
        echo "ERROR: $CHECKOUT has uncommitted changes; commit + sync first"; exit 1
    fi
    rm -rf "$CODE.tmp" && git clone -q --no-hardlinks "$CHECKOUT" "$CODE.tmp" \
        && git -C "$CODE.tmp" checkout -q "$(git -C "$CHECKOUT" rev-parse HEAD)" && mv "$CODE.tmp" "$CODE"
    git -C "$CODE" log -1 --format='{"commit": "%H", "date": "%ci"}' > "$EXP/code.json"
fi
echo "CODE: $CODE @ $(git -C "$CODE" rev-parse --short HEAD)"

DAISY_ARGS=(
    --daisy-pool-manifest "$PREP/manifest.json"
    --daisy-phi-stats "$PREP/phi_stats.npz"
    --daisy-exclude "$PREP/exclude.npz"
    --daisy-select-mult "$LAMBDA"
    --daisy-eval "hq=$PREP/heldout/hq,nat=$PREP/heldout/nat"
    --daisy-out-dir "$EXP/daisy"
    --daisy-open-chunks "${OPEN_CHUNKS:-16}"
)
case "${INCLUDE:-}" in
    "") ;;
    hq) DAISY_ARGS+=(--daisy-include "$PREP/include_hq.npz") ;;
    *)  echo "ERROR: INCLUDE=$INCLUDE (only hq)"; exit 1 ;;
esac
if [ "$LEARN" = 1 ]; then
    TASKS=$(ls "$PREP/targets/hq" | tr '\n' ',' | sed 's/,$//')
    DAISY_ARGS+=(--daisy-learn --daisy-target-dir "$PREP/targets/hq" --daisy-targets "$TASKS" --daisy-precond "$PRECOND")
fi

MEGATRON_ARGS=(
    --transformer-impl transformer_engine --main-grads-dtype fp32
    --num-layers "$NUM_LAYERS" --hidden-size "$HIDDEN" --ffn-hidden-size "$FFN_HIDDEN"
    --num-attention-heads "$NUM_HEADS" --group-query-attention --num-query-groups "$NUM_KV_HEADS"
    --max-position-embeddings "$SEQ_LEN" --position-embedding-type rope --rotary-base 10000
    --make-vocab-size-divisible-by 128 --normalization RMSNorm --qk-layernorm --untie-embeddings-and-output-weights
    --attention-backend auto --seq-length "$SEQ_LEN" --scale-embeddings-by-sqrt-hidden --residual-output-scaling
    --experimental-attention-variant kda --linear-attention-safe-output-gate --attention-output-gate
    --linear-attention-freq "([1,1,1,0]*${NLIN}+[0])" --no-rope-freq 1 --linear-conv-kernel-dim 4
    --linear-key-head-dim 128 --linear-value-head-dim 128
    --linear-num-key-heads "$NUM_HEADS" --linear-num-value-heads "$NUM_HEADS"
    --sssglu --sandwich-norm --enable-experimental
    --micro-batch-size "$MBS" --global-batch-size "$GBS" --train-iters "$TRAIN_ITERS"
    --exit-duration-in-mins "$EXIT_DURATION_MINS" --log-interval 10 --eval-iters 0 --eval-interval 1000000000
    --optimizer "$OPTIMIZER" --dataloader-type external --dataloader-inter-document-masking
    --mask-loss-token-ids 10 11 --manual-gc --manual-gc-interval 25 --log-memory-interval 500
    --cross-entropy-loss-fusion --disable-bias-linear --no-create-attention-mask-in-dataloader
    --goldfish-loss --goldfish-k 50 --goldfish-h 50 --distributed-timeout-minutes 30
    --no-check-for-nan-in-loss-and-grad --check-grad-norm --check-grad-norm-threshold 5.0
    --attention-dropout 0.0 --hidden-dropout 0.0 --weight-decay 0.0 --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1.0
    --muon-momentum 0.95 --muon-use-nesterov --muon-scale-mode "$MUON_SCALE_MODE"
    --muon-extra-scale-factor "$MUON_EXTRA_SCALE" --muon-scalar-optimizer adam
    --lr "$LR" --min-lr "$MIN_LR" --lr-decay-style linear --lr-warmup-iters "$WARMUP_ITERS"
    --lr-decay-iters "$TRAIN_ITERS"
    --seed 42 --init-method-std "$INIT_STD" --bf16
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
    --log-throughput --log-progress --tensorboard-dir "$EXP/tb" --tensorboard-log-interval 10
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_MODEL"
    --save "$EXP/ckpts" --load "$EXP/ckpts" --save-interval "$SAVE_INTERVAL" --ckpt-format torch_dist
    --save-retain-interval "$SAVE_RETAIN_INTERVAL" --exit-signal-handler
    "${DAISY_ARGS[@]}"
)
[ "$OPTIMIZER" = dist_muon ] && MEGATRON_ARGS+=(--overlap-grad-reduce)
MEGATRON_ARGS+=(${EXTRA_ARGS:-})

if [ -n "${DRY_RUN:-}" ]; then printf '%s\n' "${MEGATRON_ARGS[@]}"; exit 0; fi

## Auto-requeue: the successor is queued before training (afterany), cancelled when the budget is reached. ##
done_iters() { tr -dc '0-9' < "$EXP/ckpts/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0; }
NEXT=""
if [ "${AUTO_REQUEUE:-1}" = 1 ] && [ "$(done_iters)" -lt "$TRAIN_ITERS" ] && [ "${REQUEUE_COUNT:-0}" -lt "${MAX_REQUEUES:-60}" ]; then
    NEXT=$(sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" --job-name="$SLURM_JOB_NAME" \
        --nodes="$SLURM_NNODES" --partition="$SLURM_JOB_PARTITION" --no-requeue --exclusive \
        --export=ALL,REQUEUE_COUNT=$(( ${REQUEUE_COUNT:-0} + 1 )),MASTER_PORT=$(( 20000 + RANDOM % 20000 )) \
        "$CODE/daisy/launch/train.sbatch") || NEXT=""
    echo "auto-requeue: successor ${NEXT:-none}"
fi

export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_CPP_LOG_LEVEL=WARNING OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=${MASTER_PORT:-25678}
export KDA_LEVERS="KDA_USE_GATE_IN_KERNEL=1 KDA_FUSED_GATE=1 KDA_QK_L2NORM_IN_KERNEL=1 KDA_CONV1D_CUDA=1 KDA_FUSED_LOW_RANK_GATHER=1 KDA_ALOG_PER_CHANNEL=1"
export JIT=$WORK/jitcache
export PKG=$STORE/packages
# Inside the container the image's own python must win: sbatch exports the login PATH, whose miniforge python (from
# the mounted /users) would otherwise be picked up (seen in the first smoke test: python 3.13, no TE / pybind11).
CPATH_FIX="export PATH=/usr/local/bin:/usr/bin:/bin:\$PATH PYTHONNOUSERSITE=1; unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONHOME"
IN_CONTAINER="
$CPATH_FIX
export RANK=\$SLURM_PROCID WORLD_SIZE=\$SLURM_NTASKS LOCAL_RANK=\$SLURM_LOCALID
export TMPDIR=/tmp/\$USER-\$SLURM_JOB_ID; mkdir -p \$TMPDIR
export TRITON_CACHE_DIR=$JIT/triton/job-\$SLURM_JOB_ID/node-\$SLURM_NODEID TORCHINDUCTOR_CACHE_DIR=$JIT/inductor/job-\$SLURM_JOB_ID/node-\$SLURM_NODEID
export PYTHONPATH=$CODE:$PKG
export $KDA_LEVERS
cd $CODE && python3 pretrain_gpt_daisy.py ${MEGATRON_ARGS[*]@Q}"

## Python packages the image may lack (pyarrow for the datastore, omegaconf for Megatron), once, into PKG. ##
srun --nodes=1 --ntasks=1 --overlap --network=disable_rdzv_get --environment="$CONTAINER_ENV" bash -c "
  $CPATH_FIX
  python3 -c 'import sys, torch, transformer_engine, emerging_optimizers; print(\"[pkg]\", sys.executable, sys.version.split()[0], \"torch\", torch.__version__, \"te\", transformer_engine.__version__)' || exit 2
  export PYTHONPATH=$PKG
  python3 -c 'import pyarrow, omegaconf' 2>/dev/null && exit 0
  mkdir $PKG.lock 2>/dev/null || { sleep 60; exit 0; }
  pip install --quiet --no-deps --target=$PKG pyarrow omegaconf antlr4-python3-runtime==4.9.3; rc=\$?; rmdir $PKG.lock; exit \$rc" \
  || { echo "ERROR: could not install pyarrow/omegaconf into $PKG"; exit 1; }

echo "RUN $RUN lambda=$LAMBDA learn=$LEARN iters=$TRAIN_ITERS nodes=$SLURM_NNODES start $(date) include=${INCLUDE:-all}"
RC=0
srun -lu --mpi=pmix --network=disable_rdzv_get --environment="$CONTAINER_ENV" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --wait 120 bash -c "$IN_CONTAINER" || RC=$?
echo "END $(date) rc=$RC"
rm -rf "$JIT/triton/job-$SLURM_JOB_ID" "$JIT/inductor/job-$SLURM_JOB_ID"
if [ -n "$NEXT" ] && [ "$(done_iters)" -ge "$TRAIN_ITERS" ]; then scancel "$NEXT" || true; fi
exit $RC
