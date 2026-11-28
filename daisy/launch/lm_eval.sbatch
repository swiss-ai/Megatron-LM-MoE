#!/bin/bash
#SBATCH --account=infra01
#SBATCH --partition=debug
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --output=/capstor/scratch/cscs/fsimin/apertus_daisy/logs/%x-%j.out
#
# Zero-shot lm-evaluation-harness accuracy of DAiSY-on-Megatron checkpoints (daisy/tools/lm_eval_megatron.py), one
# checkpoint per GPU, 4 lanes in parallel (lane i takes evals i, i+4, ...):
#   EVALS="ad1p5b-uniform@47683 ad1p5b-daisy-l4@20000" sbatch --job-name=lmeval-ad1p5b daisy/launch/lm_eval.sbatch
# RUN@STEP loads WORK/exps/RUN/ckpts/iter_STEP (a retained checkpoint) with the run's pinned code (EXP/code) and its
# own training argv (the snapshot's train.sbatch with DRY_RUN=1) -> WORK/exps/lm_eval/RUN_ckSTEP.{json,log}.
# An eval whose JSON already holds every task is skipped (REDO=1 redoes it). LIMIT=N caps the examples per task (smoke
# tests; output RUN_ckSTEP_limN.json). TASKS overrides the 8 tasks (DataJev's set: companion/eval/lm_eval_run.py).
# lm_eval 0.4.13 (DataJev's version) is installed once into a venv made inside the training container (system site
# packages = the image's torch / TE / transformers; pip adds only what is missing); benchmark data are read offline
# from DataJev's HF cache, made with datasets 4.8.5 (pinned here for the same cache layout). Triton kernels are cached
# per lane in JIT/triton/lmeval-gpu<i>, shared by later eval jobs.
set -eo pipefail

: "${EVALS:?set EVALS (RUN@STEP ...)}"
WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
CHECKOUT=${CHECKOUT:-$WORK/Megatron-LM-MoE}
TASKS=${TASKS:-arc_easy,arc_challenge,piqa,sciq,hellaswag,winogrande,openbookqa,lambada_openai}
LIMIT=${LIMIT:-0}
CONTAINER_ENV=${CONTAINER_ENV:-$CHECKOUT/daisy/launch/alps-pytorch2512-a139.toml}
OUT=$WORK/exps/lm_eval
VENV=$WORK/venvs/lmeval
PKG=$WORK/packages
JIT=$WORK/jitcache
HF=/capstor/scratch/cscs/fsimin/datajev/hf_cache
SCRIPT=$CHECKOUT/daisy/tools/lm_eval_megatron.py
mkdir -p "$OUT" "$WORK/venvs"
echo "lm_eval job $SLURM_JOB_ID on $(hostname): checkout $(git -C "$CHECKOUT" rev-parse --short HEAD), tasks $TASKS, limit $LIMIT"

# Each eval's argv: the run's training arguments (snapshot train.sbatch, DRY_RUN) + checkpoint / eval overrides.
complete() { [ -s "$1" ] || return 1; for t in ${TASKS//,/ }; do grep -q "\"$t\"" "$1" || return 1; done; }
LANES=("" "" "" "")
i=0
for e in $EVALS; do
    r=${e%@*}; s=${e#*@}
    o=${r}_ck${s}; [ "$LIMIT" != 0 ] && o=${o}_lim${LIMIT}
    EXP=$WORK/exps/$r
    if [ -z "${REDO:-}" ] && complete "$OUT/$o.json"; then echo "skip $o: $OUT/$o.json has every task"; continue; fi
    [ -d "$EXP/ckpts/iter_$(printf %07d "$s")" ] || { echo "ERROR: no checkpoint $EXP/ckpts/iter_$(printf %07d "$s")"; exit 1; }
    RUN=$r LAMBDA=1 LEARN=0 DRY_RUN=1 bash "$EXP/code/daisy/launch/train.sbatch" | grep -v '^CODE: ' > "$OUT/$o.argv"
    printf '%s\n' --ckpt-step "$s" --no-load-optim --no-load-rng --lmeval-out "$OUT/$o.json" --lmeval-tasks "$TASKS" \
        --lmeval-limit "$LIMIT" --lmeval-run "$r" >> "$OUT/$o.argv"
    LANES[$((i % 4))]+="$o:$r "
    i=$((i + 1))
done
[ "$i" -gt 0 ] || { echo "nothing to evaluate"; exit 0; }

CPATH_FIX="export PATH=/usr/local/bin:/usr/bin:/bin:\$PATH PYTHONNOUSERSITE=1; unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONHOME"
export WORK CHECKOUT OUT VENV PKG JIT HF SCRIPT CPATH_FIX
export LANE0="${LANES[0]}" LANE1="${LANES[1]}" LANE2="${LANES[2]}" LANE3="${LANES[3]}"
RC=0
srun --nodes=1 --ntasks=1 --network=disable_rdzv_get --environment="$CONTAINER_ENV" --cpus-per-task="$SLURM_CPUS_PER_TASK" bash -c '
  set -eo pipefail
  eval "$CPATH_FIX"
  ## lm_eval venv (once): the image python with its site packages, pip from the image installs into the venv. ##
  if ! "$VENV/bin/python" -c "import lm_eval" 2>/dev/null; then
    if mkdir "$VENV.lock" 2>/dev/null; then
      rm -rf "$VENV"
      python3 -m venv --without-pip --system-site-packages "$VENV"
      "$VENV/bin/python" -m pip install --quiet lm_eval==0.4.13 datasets==4.8.5 evaluate==0.4.6 || { rmdir "$VENV.lock"; exit 3; }
      rmdir "$VENV.lock"
    else
      echo "another job is making $VENV"; exit 4
    fi
  fi
  export PYTHONPATH=$PKG
  "$VENV/bin/python" -c "import sys, torch, transformer_engine, transformers, datasets, lm_eval; print(\"[env]\", sys.version.split()[0], \"torch\", torch.__version__, \"te\", transformer_engine.__version__, \"transformers\", transformers.__version__, \"datasets\", datasets.__version__, \"lm_eval\", lm_eval.__version__)"

  export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=16 WANDB_MODE=disabled TORCH_CPP_LOG_LEVEL=WARNING
  export KDA_USE_GATE_IN_KERNEL=1 KDA_FUSED_GATE=1 KDA_QK_L2NORM_IN_KERNEL=1 KDA_CONV1D_CUDA=1 KDA_FUSED_LOW_RANK_GATHER=1 KDA_ALOG_PER_CHANNEL=1
  export HF_HOME=$HF HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
  lane() {                                    # lane GPU "o:run o:run ..." -> one eval after another on that GPU
    local g=$1; shift
    for item in $1; do
      local o=${item%%:*} r=${item#*:}
      local tmp=/tmp/$USER-$SLURM_JOB_ID/$o; mkdir -p $tmp
      mapfile -t A < "$OUT/$o.argv"
      echo "[lane $g] $o start $(date +%T)"
      ( cd "$WORK/exps/$r/code" && \
        CUDA_VISIBLE_DEVICES=$g RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29500 + g)) \
        TMPDIR=$tmp TRITON_CACHE_DIR=$JIT/triton/lmeval-gpu$g TORCHINDUCTOR_CACHE_DIR=$JIT/inductor/lmeval-gpu$g \
        PYTHONPATH=$WORK/exps/$r/code:$PKG \
        "$VENV/bin/python" "$SCRIPT" "${A[@]}" --tensorboard-dir $tmp/tb --save $tmp/save ) > "$OUT/$o.log" 2>&1 \
        && echo "[lane $g] $o done $(date +%T)" \
        || { echo "[lane $g] $o FAILED rc=$? (log $OUT/$o.log)"; touch /tmp/$USER-$SLURM_JOB_ID/FAILED; }
    done
  }
  lane 0 "$LANE0" & lane 1 "$LANE1" & lane 2 "$LANE2" & lane 3 "$LANE3" &
  wait
  for item in $LANE0 $LANE1 $LANE2 $LANE3; do o=${item%%:*}; echo "== $o"; grep "\[lm_eval\]" "$OUT/$o.log" | grep -v self-check || tail -25 "$OUT/$o.log"; done
  [ ! -e /tmp/$USER-$SLURM_JOB_ID/FAILED ]
' || RC=$?
echo "END $(date) rc=$RC"
exit $RC
