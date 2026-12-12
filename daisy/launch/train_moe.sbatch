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
# DAiSY on Megatron-LM-MoE, MoE model: the Megachonk scaling-ladder rung kda-9.3b-moe-256e-latent-kda31-nope (swiss-ai/
# pretrain apertus-2/pretraining/scaling-ladder, ~1.2B active incl. embeddings, 9.3B total) with its md_decoupling
# recipe and batch (user, 2026-12-03), on the megachonk-200B datastore sample (PREP=$WORK/prep_mc). One run = one RUN:
#   RUN=am9b-uniform  LAMBDA=1  LEARN=0 sbatch --job-name=am9b-uniform  daisy/launch/train_moe.sbatch
#   RUN=am9b-daisy-l4 LAMBDA=4  LEARN=1 sbatch --job-name=am9b-daisy-l4 daisy/launch/train_moe.sbatch
# Differences from the rung, all identical across the three runs: DAiSY's external document stream instead of the
# Megatron blend (same packing with inter-document masking), 50B tokens (6,812 steps of 896 x 8192; LR schedule over
# them, warmup 1% as the rung), 8 nodes (DP 32, EP 4) instead of 112, no activation recompute (the label gates need
# the original forward; recompute does not change the math), no extra logging flags.
# DAiSY's step-based settings are the dense runs' (GBS 128) scaled by tokens per step (x7): refresh R 200 -> 28,
# label start 2,000 -> 280, scorer start 2,500 -> 350, refit every 4 steps (one labelled step), ridge forgetting
# 0.999 per labelled step -> 0.993 (same memory in tokens), labels every 4 steps (the same 25% of steps).
# Label geometry: md_vjp (daisy/precond.py). Routed experts are not gated (user decision): labels come from the
# attention / KDA, latent-projection, shared-expert and dense-layer linears.
# 2026-12-04 (user: "run two more daisy runs (lambda=4 and 16) but WITH experts and routers gradients counted"):
# GATE_MOE=1 adds --daisy-gate-moe (labels also from the routers and the routed experts, daisy/gates.py). It is on
# for run names containing "daisy-er" (am3b-daisy-er-l4 / -l16), so a resubmission cannot drop it; GATE_MOE=0|1
# overrides. Everything else is identical to am3b-daisy-l4 / -l16.
# The first job of a run snapshots the checkout's committed HEAD into STORE/runs/RUN/code; later jobs resume from
# EXP/ckpts (scratch).
# DRY_RUN=1 bash daisy/launch/train_moe.sbatch prints the Megatron argv. Partition / requeue chain as train.sbatch.
set -euo pipefail

: "${RUN:?set RUN}"
WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
STORE=${STORE:-/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy}   # code, envs, tokenizer, run code snapshots (never purged); WORK: run outputs
CHECKOUT=${CHECKOUT:-$STORE/Megatron-LM-MoE}
EXP=$WORK/exps/$RUN
PREP=${PREP:-$WORK/prep_mc}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-$STORE/tokenizers/apertus-mul-200k}
LAMBDA=${LAMBDA:-1}
LEARN=${LEARN:-0}
PRECOND=${PRECOND:-md_vjp}
case "$RUN" in *daisy-er*) GATE_MOE=${GATE_MOE:-1} ;; *) GATE_MOE=${GATE_MOE:-0} ;; esac
# 2026-12-12 (user: target = HQ web + HQ math + HQ code): TARGET=mix uses build_pool.py targets_mix (PREP/targets/mix:
# 9 web, 3 code, 1 math tasks, by mfwedu, mFineMath and Stackifiers), its exclusion exclude_mix.npz (exclude.npz + the
# new target and held-out documents + their exact copies) and adds the held-out set mix=PREP/heldout/$MIX_HELDOUT
# (default mix_uniform_unread: the new held-out documents am3b-uniform's stream never read, daisy/tools/
# stream_coverage.py, so am3b-uniform stays a clean baseline on it). hq / nat held-out sets are kept (excluded by both).
# On for run names containing "-mix-" (am3b-daisy-mix-l4 / -l16), so a resubmission cannot drop it; TARGET=hq|mix overrides.
case "$RUN" in *-mix-*) TARGET=${TARGET:-mix} ;; *) TARGET=${TARGET:-hq} ;; esac
MIX_HELDOUT=${MIX_HELDOUT:-mix_uniform_unread}
case "$TARGET" in
  hq)  EXCLUDE=$PREP/exclude.npz;     EVAL_SETS="hq=$PREP/heldout/hq,nat=$PREP/heldout/nat" ;;
  mix) EXCLUDE=$PREP/exclude_mix.npz; EVAL_SETS="hq=$PREP/heldout/hq,nat=$PREP/heldout/nat,mix=$PREP/heldout/$MIX_HELDOUT" ;;
  *)   echo "TARGET=$TARGET (hq | mix)"; exit 1 ;;
esac

## Model: a rung of the Megachonk KDA ladder (swiss-ai/pretrain, branch megachonk, launch/framework/sizes/megachonk/):
## 256 latent experts top-8, 1 shared expert, first layer dense, 3 KDA : 1 global attention, NoPE. MODEL=9b | 3b. ##
MODEL=${MODEL:-9b}
SEQ_LEN=${SEQ_LEN:-8192}
EP=${EP:-4}
case "$MODEL" in
  9b) # kda-9.3b-moe-256e-latent-kda31-nope: 17 layers x 1536, ~1.2B active incl. embeddings, 9.3B total
      NUM_LAYERS=${NUM_LAYERS:-17}; HIDDEN=1536; FFN_HIDDEN=8064; NUM_HEADS=12; NUM_KV_HEADS=6; INIT_STD=0.0255155
      MOE_FFN=896; MOE_SHARED=896; MOE_LATENT=768; MBS=${MBS:-1}; GBS=${GBS:-896}
      LR=${LR:-3.28e-3}; MLR=${MLR:-1.63e-2}; GAINS_LR=${GAINS_LR:-3.28e-3}; MIN_LR=${MIN_LR:-5.963636364e-5}
      # DAiSY: the dense runs' (GBS 128) step settings x 128/896
      R=${R:-28}; LABEL_START=${LABEL_START:-280}; SCORER_START=${SCORER_START:-350}; RIDGE_DECAY=${RIDGE_DECAY:-0.993}
      NLIN=$(( (NUM_LAYERS - 1) / 4 )); LIN_FREQ="([1,1,1,0]*${NLIN}+[0])"     # globals every 4th and the last
      [ $((NLIN * 4 + 1)) -eq "$NUM_LAYERS" ] || { echo "9b: NUM_LAYERS must be 4k+1"; exit 1; } ;;
  3b) # kda-3b-moe-256e-latent-kda31-nope: 12 layers x 1024, ~583M active incl. embeddings (410M of them), ~3B total.
      # LRs: the ladder's transfer rule LR0 sqrt(k) / T^0.25 from the 1.5B anchor (LR0 2.83e-3, MLR0 1.41e-2,
      # GBS0 512, iters0 29,504) at our horizon: k = 640/512, T = 9,536/29,504 -> x1.483 (the rung's own
      # 3.03e-3 / 1.51e-2 are this rule at its 184B-token horizon, 35,105 steps).
      NUM_LAYERS=${NUM_LAYERS:-12}; HIDDEN=1024; FFN_HIDDEN=5184; NUM_HEADS=8; NUM_KV_HEADS=4; INIT_STD=0.03125
      MOE_FFN=576; MOE_SHARED=576; MOE_LATENT=512; MBS=${MBS:-2}; GBS=${GBS:-640}
      LR=${LR:-4.20e-3}; MLR=${MLR:-2.09e-2}; GAINS_LR=${GAINS_LR:-4.20e-3}; MIN_LR=${MIN_LR:-7.636363636e-5}
      # DAiSY: the dense runs' (GBS 128) step settings x 128/640
      R=${R:-40}; LABEL_START=${LABEL_START:-400}; SCORER_START=${SCORER_START:-500}; RIDGE_DECAY=${RIDGE_DECAY:-0.995}
      NLIN=$(( NUM_LAYERS / 4 )); LIN_FREQ="([1,1,1,0]*${NLIN})"                  # globals every 4th (last too)
      [ $((NLIN * 4)) -eq "$NUM_LAYERS" ] || { echo "3b: NUM_LAYERS must be 4k"; exit 1; } ;;
  *)  echo "MODEL=$MODEL (9b | 3b)"; exit 1 ;;
esac

## Batch and budget: the rung's GBS, 50B tokens. ##
# (9b: MBS 2, the rung's, runs out of memory without activation recompute -> MBS 1; GBS is the rung's)
TRAIN_TOKENS=${TRAIN_TOKENS:-50000000000}
TRAIN_ITERS=${TRAIN_ITERS:-$(( TRAIN_TOKENS / (GBS * SEQ_LEN) ))}     # 6,812
WARMUP_ITERS=${WARMUP_ITERS:-$(( TRAIN_ITERS / 100 ))}                # 1% as the rungs
SAVE_INTERVAL=${SAVE_INTERVAL:-$(( 4 * R ))}       # 4 x the DAiSY refresh: resumes refresh at once (~0.8B tokens)
SAVE_RETAIN_INTERVAL=${SAVE_RETAIN_INTERVAL:-$(( 20 * R ))}  # kept for evaluation (~4.1B tokens, as the dense 4,000)
EXIT_DURATION_MINS=${EXIT_DURATION_MINS:-1415}

## DAiSY settings (see header). ##
LABEL_EVERY=${LABEL_EVERY:-4}; UPDATE_EVERY=${UPDATE_EVERY:-4}      # labels on 25% of steps; refit per labelled step

CONTAINER_ENV=${CONTAINER_ENV:-$CHECKOUT/daisy/launch/alps-pytorch2512-a139.toml}
mkdir -p "$EXP" "$EXP/ckpts" "$WORK/logs"

## Code snapshot (first job of the run). ##
CODE=$STORE/runs/$RUN/code                         # snapshot on store (scratch purges files unread for 30 days)
mkdir -p "$STORE/runs/$RUN"
if [ -z "${DRY_RUN:-}" ] && [ ! -f "$CODE/pretrain_gpt_daisy.py" ]; then
    if [ -n "$(git -C "$CHECKOUT" status --porcelain --untracked-files=no)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
        echo "ERROR: $CHECKOUT has uncommitted changes; commit + sync first"; exit 1
    fi
    rm -rf "$CODE.tmp" && git clone -q --no-hardlinks "$CHECKOUT" "$CODE.tmp" \
        && git -C "$CODE.tmp" checkout -q "$(git -C "$CHECKOUT" rev-parse HEAD)" && mv "$CODE.tmp" "$CODE"
    git -C "$CODE" log -1 --format='{"commit": "%H", "date": "%ci"}' > "$EXP/code.json"
    cp "$EXP/code.json" "$STORE/runs/$RUN/code.json"
fi
[ -n "${DRY_RUN:-}" ] && CODE=$CHECKOUT
echo "CODE: $CODE @ $(git -C "$CODE" rev-parse --short HEAD)"

DAISY_ARGS=(
    --daisy-pool-manifest "$PREP/manifest.json"
    --daisy-phi-stats "$PREP/phi_stats.npz"
    --daisy-exclude "$EXCLUDE"
    --daisy-select-mult "$LAMBDA"
    --daisy-eval "$EVAL_SETS"
    --daisy-out-dir "$EXP/daisy"
    --daisy-open-chunks "${OPEN_CHUNKS:-16}"
    --daisy-refresh "$R" --daisy-label-start "$LABEL_START" --daisy-scorer-start "$SCORER_START"
    --daisy-label-every "$LABEL_EVERY" --daisy-update-every "$UPDATE_EVERY" --daisy-ridge-decay "$RIDGE_DECAY"
    --daisy-metrics-every "$R"
)
if [ "$LEARN" = 1 ]; then
    TASKS=$(ls "$PREP/targets/$TARGET" | tr '\n' ',' | sed 's/,$//')
    DAISY_ARGS+=(--daisy-learn --daisy-target-dir "$PREP/targets/$TARGET" --daisy-targets "$TASKS" --daisy-precond "$PRECOND")
    if [ "$GATE_MOE" = 1 ]; then DAISY_ARGS+=(--daisy-gate-moe); fi
fi

MEGATRON_ARGS=(
    --transformer-impl transformer_engine --main-grads-dtype fp32
    --num-layers "$NUM_LAYERS" --hidden-size "$HIDDEN" --ffn-hidden-size "$FFN_HIDDEN"
    --num-attention-heads "$NUM_HEADS" --group-query-attention --num-query-groups "$NUM_KV_HEADS"
    --max-position-embeddings "$SEQ_LEN" --position-embedding-type rope --rotary-base 10000
    --make-vocab-size-divisible-by 128 --normalization RMSNorm --qk-layernorm --untie-embeddings-and-output-weights
    --attention-backend auto --seq-length "$SEQ_LEN" --scale-embeddings-by-sqrt-hidden --residual-output-scaling
    --experimental-attention-variant kda --linear-attention-safe-output-gate --attention-output-gate
    --linear-attention-freq "$LIN_FREQ" --no-rope-freq 1 --linear-conv-kernel-dim 4
    --linear-key-head-dim 128 --linear-value-head-dim 128
    --linear-num-key-heads "$NUM_HEADS" --linear-num-value-heads "$NUM_HEADS"
    --sssglu --sandwich-norm --enable-experimental
    # MoE (the rung's MOE_ARGS without the logging-only flags)
    --num-experts 256 --moe-router-topk 8 --moe-ffn-hidden-size "$MOE_FFN"
    --moe-shared-expert-intermediate-size "$MOE_SHARED" --moe-latent-size "$MOE_LATENT" --moe-layer-freq "([0]*1+[1]*$((NUM_LAYERS - 1)))" --expert-tensor-parallel-size 1
    --moe-router-score-function sigmoid --moe-router-topk-scaling-factor 2.5 --moe-router-dtype fp32
    --moe-router-load-balancing-type quantile_balancing --moe-aux-loss-coeff 0.0
    --moe-grouped-gemm --moe-permute-fusion --moe-token-dispatcher-type alltoall
    # training
    --micro-batch-size "$MBS" --global-batch-size "$GBS" --train-iters "$TRAIN_ITERS"
    --exit-duration-in-mins "$EXIT_DURATION_MINS" --log-interval 5 --eval-iters 0 --eval-interval 1000000000
    --optimizer md_decoupling --dataloader-type external --dataloader-inter-document-masking
    --manual-gc --manual-gc-interval 25 --log-memory-interval 100
    --cross-entropy-loss-fusion --disable-bias-linear --no-create-attention-mask-in-dataloader
    --goldfish-loss --goldfish-k 50 --goldfish-h 50 --distributed-timeout-minutes 30
    --no-check-for-nan-in-loss-and-grad --check-grad-norm --check-grad-norm-threshold 5.0
    --attention-dropout 0.0 --hidden-dropout 0.0 --weight-decay 0.0 --adam-beta1 0.9 --adam-beta2 0.95
    # md_decoupling (the rung's OPTIMIZER_ARGS without the logging-only flags)
    --matrix-lr "$MLR" --gains-lr "$GAINS_LR" --min-lr-mode absolute --use-orthogonal-updates
    --muon-coefficient-type polar_express --muon-scale-mode shape_up --muon-router-scale-mode none
    --muon-momentum 0.95 --muon-use-nesterov
    --hypersphere-mode row --hypersphere-embedding-mode row --hypersphere-router-mode row
    --hypersphere-radius-mode fan_in --md-router-use-orthogonal-updates True
    --hypersphere-gains-mode rowcol --hypersphere-gains-mode-router rowcol --hypersphere-gains-mode-embedding none
    --gain-parametrization softplus --use-layer-wise-distributed-optimizer --overlap-grad-reduce
    --lr "$LR" --min-lr "$MIN_LR" --lr-decay-style linear --lr-warmup-iters "$WARMUP_ITERS"
    --lr-decay-iters "$TRAIN_ITERS"
    --seed 42 --init-method-std "$INIT_STD" --bf16
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
    --expert-model-parallel-size "$EP"
    --log-throughput --log-progress --tensorboard-dir "$EXP/tb" --tensorboard-log-interval 5
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_MODEL"
    --save "$EXP/ckpts" --load "$EXP/ckpts" --save-interval "$SAVE_INTERVAL" --ckpt-format torch_dist
    --save-retain-interval "$SAVE_RETAIN_INTERVAL" --exit-signal-handler
    "${DAISY_ARGS[@]}"
)
MEGATRON_ARGS+=(${EXTRA_ARGS:-})

if [ -n "${DRY_RUN:-}" ]; then printf '%s\n' "${MEGATRON_ARGS[@]}"; exit 0; fi

## Auto-requeue: the successor is queued before training (afterany), cancelled when the budget is reached. ##
done_iters() { tr -dc '0-9' < "$EXP/ckpts/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0; }
NEXT=""
if [ "${AUTO_REQUEUE:-1}" = 1 ] && [ "$(done_iters)" -lt "$TRAIN_ITERS" ] && [ "${REQUEUE_COUNT:-0}" -lt "${MAX_REQUEUES:-60}" ]; then
    NEXT=$(sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" --job-name="$SLURM_JOB_NAME" \
        --nodes="$SLURM_NNODES" --partition="$SLURM_JOB_PARTITION" --no-requeue --exclusive \
        --export=ALL,REQUEUE_COUNT=$(( ${REQUEUE_COUNT:-0} + 1 )),MASTER_PORT=$(( 20000 + RANDOM % 20000 )) \
        "$CODE/daisy/launch/train_moe.sbatch") || NEXT=""
    echo "auto-requeue: successor ${NEXT:-none}"
fi

export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_CPP_LOG_LEVEL=WARNING OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=${MASTER_PORT:-25678}
export KDA_LEVERS="KDA_USE_GATE_IN_KERNEL=1 KDA_FUSED_GATE=1 KDA_QK_L2NORM_IN_KERNEL=1 KDA_CONV1D_CUDA=1 KDA_FUSED_LOW_RANK_GATHER=1 KDA_ALOG_PER_CHANNEL=1"
export JIT=$WORK/jitcache
export PKG=$STORE/packages
CPATH_FIX="export PATH=/usr/local/bin:/usr/bin:/bin:\$PATH PYTHONNOUSERSITE=1; unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONHOME"
IN_CONTAINER="
$CPATH_FIX
ulimit -c 0                                      # no core dumps: the working directory is the code snapshot on store
export RANK=\$SLURM_PROCID WORLD_SIZE=\$SLURM_NTASKS LOCAL_RANK=\$SLURM_LOCALID
export TMPDIR=/tmp/\$USER-\$SLURM_JOB_ID; mkdir -p \$TMPDIR
export TRITON_CACHE_DIR=$JIT/triton/job-\$SLURM_JOB_ID/node-\$SLURM_NODEID TORCHINDUCTOR_CACHE_DIR=$JIT/inductor/job-\$SLURM_JOB_ID/node-\$SLURM_NODEID
export PYTHONPATH=$CODE:$PKG
export $KDA_LEVERS
cd $CODE && python3 pretrain_gpt_daisy.py ${MEGATRON_ARGS[*]@Q}"

srun --nodes=1 --ntasks=1 --overlap --network=disable_rdzv_get --environment="$CONTAINER_ENV" bash -c "
  $CPATH_FIX
  python3 -c 'import sys, torch, transformer_engine, emerging_optimizers; print(\"[pkg]\", sys.executable, sys.version.split()[0], \"torch\", torch.__version__, \"te\", transformer_engine.__version__)' || exit 2
  export PYTHONPATH=$PKG
  python3 -c 'import pyarrow, omegaconf' 2>/dev/null && exit 0
  mkdir $PKG.lock 2>/dev/null || { sleep 60; exit 0; }
  pip install --quiet --no-deps --target=$PKG pyarrow omegaconf antlr4-python3-runtime==4.9.3; rc=\$?; rmdir $PKG.lock; exit \$rc" \
  || { echo "ERROR: could not install pyarrow/omegaconf into $PKG"; exit 1; }

echo "RUN $RUN model=$MODEL lambda=$LAMBDA learn=$LEARN gate_moe=$GATE_MOE target=$TARGET iters=$TRAIN_ITERS mbs=$MBS gbs=$GBS nodes=$SLURM_NNODES start $(date)"
RC=0
srun -lu --mpi=pmix --network=disable_rdzv_get --environment="$CONTAINER_ENV" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --wait 120 bash -c "$IN_CONTAINER" || RC=$?
echo "END $(date) rc=$RC"
rm -rf "$JIT/triton/job-$SLURM_JOB_ID" "$JIT/inductor/job-$SLURM_JOB_ID"
if [ -n "$NEXT" ] && [ "$(done_iters)" -ge "$TRAIN_ITERS" ]; then scancel "$NEXT" || true; fi
exit $RC
