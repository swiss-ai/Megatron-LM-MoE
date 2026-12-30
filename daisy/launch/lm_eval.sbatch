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
# An eval whose JSON already holds every task is skipped (REDO=1 redoes it); one that a killed job left partial resumes
# after its last finished task. LIMIT=N caps the examples per task (smoke tests; output RUN_ckSTEP[_TAG]_limN.json).
# HARNESS picks the task definitions (each in its own venv made once inside the training container: system site
# packages = the image's torch / TE / transformers, pip adds only what is missing):
#   upstream (default)  lm_eval 0.4.13 (DataJev's version); TASKS default = DataJev's 8 English tasks
#                       (companion/eval/lm_eval_run.py); data read offline from DataJev's HF cache (datasets 4.8.5)
#   swissai             the swiss-ai lm-evaluation-harness fork at SWISSAI_COMMIT (the Apertus team's task configs,
#                       swissai_eval groups); TAG default ml, TASKS default = the members of its "multilingual" group:
#                       include_base_44, global_mmlu (Lite, 15 languages), xcopa, xnli, xwinograd, pawsx, m_arc
#                       (okapi ARC, 31 languages), m_hellaswag (okapi HellaSwag, 31 languages; 1,000 examples per
#                       language, @1000, since it alone is ~80% of the tokens); data downloaded into WORK/hf_cache
#                       (the HF token of ~/.cache/huggingface for the gated sets), datasets 4.0.0 (the fork's pin)
#   mathcode            (2026-12-01) lm_eval 0.4.13 with the math extra (sympy, antlr4 4.11, math_verify), own venv;
#                       generation tasks with greedy decoding (Megatron dynamic inference engine) and each task's own
#                       shots: gsm8k (5-shot), the 7 minerva_math subtasks (Hendrycks MATH test set, 5,000 problems,
#                       4-shot Minerva prompt; exact_match and math_verify), humaneval (0-shot, pass@1), mbpp
#                       (3-shot, pass@1); TAG default mc; generated code runs under the harness' code_eval
#                       (HF_ALLOW_CODE_EVAL=1); data and the code_eval metric downloaded into WORK/hf_cache_gen;
#                       the first 20 samples per (sub)task go to RUN_ckSTEP_mc.samples.jsonl; generation self-check
# TAG names the output (RUN_ckSTEP_TAG.json); TASKS entries may be TASK@N (N examples per subtask).
# Triton kernels are cached per lane in JIT/triton/lmeval-gpu<i>, shared by later eval jobs.
# 2026-12-03, MoE runs (am*: daisy/launch/train_moe.sbatch, the Megachonk ladder rungs): the argv comes from the run's
# snapshot train_moe.sbatch with MODEL from the name (am3b-* or *3b*: 3b, other am*: 9b) and TRAIN_ENV (extra launcher
# variables, smoke tests: TRAIN_ENV="NUM_LAYERS=5"), plus expert parallelism 1 (one GPU: the torch_dist checkpoint,
# saved with EP 4, is resharded on load). The pinned code is EXP/code (dense runs) or STORE/runs/RUN/code (runs
# launched from the store checkout, whose snapshot lives on store).
set -eo pipefail

: "${EVALS:?set EVALS (RUN@STEP ...)}"
WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
STORE=${STORE:-/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy}   # code, envs, tokenizer, run code snapshots (never purged); WORK: run outputs
CHECKOUT=${CHECKOUT:-$STORE/Megatron-LM-MoE}
HARNESS=${HARNESS:-upstream}
SWISSAI_COMMIT=${SWISSAI_COMMIT:-c50e15cb4c44bad7de070b381d3df8d61e204843}   # swiss-ai/lm-evaluation-harness main, 2026-11-27
case "$HARNESS" in
  upstream) TASKS=${TASKS:-arc_easy,arc_challenge,piqa,sciq,hellaswag,winogrande,openbookqa,lambada_openai}; TAG=${TAG:-} ;;
  swissai)  TASKS=${TASKS:-include_base_44,global_mmlu,xcopa,xnli,xwinograd,pawsx,m_arc,m_hellaswag@1000}; TAG=${TAG:-ml} ;;
  mathcode) MINERVA=$(printf 'minerva_math_%s,' algebra counting_and_prob geometry intermediate_algebra num_theory prealgebra precalc)
            TASKS=${TASKS:-gsm8k,${MINERVA}humaneval,mbpp}; TAG=${TAG:-mc}
            GEN_ARGS=(--lmeval-fewshot -1 --lmeval-unsafe-code --lmeval-samples 20 --lmeval-gen-check) ;;
  *) echo "HARNESS must be upstream, swissai or mathcode"; exit 1 ;;
esac
LIMIT=${LIMIT:-0}
CONTAINER_ENV=${CONTAINER_ENV:-$CHECKOUT/daisy/launch/alps-pytorch2512-a139.toml}
OUT=$WORK/exps/lm_eval
VENV=$STORE/venvs/lmeval; [ "$HARNESS" = swissai ] && VENV=$STORE/venvs/lmeval-swissai
[ "$HARNESS" = mathcode ] && VENV=$STORE/venvs/lmeval-gen
HARNESS_DIR=$STORE/lm-evaluation-harness-swissai
PKG=$STORE/packages
JIT=$WORK/jitcache
HF=/capstor/scratch/cscs/fsimin/datajev/hf_cache
SCRIPT=$CHECKOUT/daisy/tools/lm_eval_megatron.py
mkdir -p "$OUT" "$STORE/venvs"
if [ "$HARNESS" = swissai ]; then
    [ -d "$HARNESS_DIR/.git" ] || git clone -q https://github.com/swiss-ai/lm-evaluation-harness.git "$HARNESS_DIR"
    [ "$(git -C "$HARNESS_DIR" rev-parse HEAD)" = "$SWISSAI_COMMIT" ] || { git -C "$HARNESS_DIR" fetch -q origin \
        && git -C "$HARNESS_DIR" checkout -q "$SWISSAI_COMMIT"; }
    LMEVAL_HARNESS="swiss-ai/lm-evaluation-harness@$(git -C "$HARNESS_DIR" rev-parse --short=9 HEAD)"
elif [ "$HARNESS" = mathcode ]; then
    LMEVAL_HARNESS="lm_eval[math]==0.4.13"
else
    LMEVAL_HARNESS="lm_eval==0.4.13"
fi
echo "lm_eval job $SLURM_JOB_ID on $(hostname): checkout $(git -C "$CHECKOUT" rev-parse --short HEAD), $LMEVAL_HARNESS, tasks $TASKS, limit $LIMIT"

# Each eval's argv: the run's training arguments (snapshot train.sbatch, DRY_RUN) + checkpoint / eval overrides.
complete() { [ -s "$1" ] || return 1; for t in ${TASKS//,/ }; do grep -q "\"${t%@*}\"" "$1" || return 1; done; }
code_of() { local c=$WORK/exps/$1/code; [ -d "$c" ] || c=$STORE/runs/$1/code; echo "$c"; }   # the run's pinned code
LANES=("" "" "" "")
i=0
for e in $EVALS; do
    r=${e%@*}; s=${e#*@}
    o=${r}_ck${s}; [ -n "$TAG" ] && o=${o}_${TAG}; [ "$LIMIT" != 0 ] && o=${o}_lim${LIMIT}
    EXP=$WORK/exps/$r
    if [ -z "${REDO:-}" ] && complete "$OUT/$o.json"; then echo "skip $o: $OUT/$o.json has every task"; continue; fi
    [ -d "$EXP/ckpts/iter_$(printf %07d "$s")" ] || { echo "ERROR: no checkpoint $EXP/ckpts/iter_$(printf %07d "$s")"; exit 1; }
    C=$(code_of "$r")
    [ -f "$C/pretrain_gpt_daisy.py" ] || { echo "ERROR: no pinned code for $r ($C)"; exit 1; }
    case $r in
      am*) L=train_moe.sbatch; M=9b; case $r in am3b-*|*3b*) M=3b ;; esac; MOE=(--expert-model-parallel-size 1) ;;
      *)   L=train.sbatch; M=""; MOE=() ;;
    esac
    env RUN=$r LAMBDA=1 LEARN=0 DRY_RUN=1 ${M:+MODEL=$M} ${TRAIN_ENV:-} bash "$C/daisy/launch/$L" | grep -v '^CODE: ' \
        > "$OUT/$o.argv"
    printf '%s\n' --ckpt-step "$s" --no-load-optim --no-load-rng --lmeval-out "$OUT/$o.json" --lmeval-tasks "$TASKS" \
        --lmeval-limit "$LIMIT" --lmeval-run "$r" "${MOE[@]}" "${GEN_ARGS[@]}" >> "$OUT/$o.argv"
    echo "$o: $(git -C "$C" rev-parse --short HEAD) $L ${M:+MODEL=$M} ${TRAIN_ENV:-}"
    LANES[$((i % 4))]+="$o:$r "
    i=$((i + 1))
done
[ "$i" -gt 0 ] || { echo "nothing to evaluate"; exit 0; }

CPATH_FIX="export PATH=/usr/local/bin:/usr/bin:/bin:\$PATH PYTHONNOUSERSITE=1; unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONHOME"
export WORK STORE CHECKOUT OUT VENV PKG JIT HF SCRIPT CPATH_FIX HARNESS HARNESS_DIR LMEVAL_HARNESS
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
      if [ "$HARNESS" = swissai ]; then
        "$VENV/bin/python" -m pip install --quiet -e "$HARNESS_DIR" || { rmdir "$VENV.lock"; exit 3; }
      elif [ "$HARNESS" = mathcode ]; then
        "$VENV/bin/python" -m pip install --quiet "lm_eval[math]==0.4.13" datasets==4.8.5 evaluate==0.4.6 \
          || { rmdir "$VENV.lock"; exit 3; }
      else
        "$VENV/bin/python" -m pip install --quiet lm_eval==0.4.13 datasets==4.8.5 evaluate==0.4.6 || { rmdir "$VENV.lock"; exit 3; }
      fi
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
  if [ "$HARNESS" = swissai ]; then
    export HF_HOME=$WORK/hf_cache HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_DATASETS_TRUST_REMOTE_CODE=1
  elif [ "$HARNESS" = mathcode ]; then
    export HF_HOME=$WORK/hf_cache_gen HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_ALLOW_CODE_EVAL=1
    # PKG holds antlr4 4.9.3 (pinned by omegaconf, for training); minerva_math needs 4.11 (the sympy LaTeX parser),
    # which is in the venv: the venv packages go before PKG (nothing on the eval path imports omegaconf)
    VSITE=$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()[\"purelib\"])")
    export PKG=$VSITE:$PKG
    PYTHONPATH=$PKG "$VENV/bin/python" -c "import sympy, math_verify; from importlib.metadata import version as v; print(\"[env] sympy\", sympy.__version__, \"antlr4\", v(\"antlr4-python3-runtime\"), \"math_verify\", v(\"math_verify\"))"
  else
    export HF_HOME=$HF HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
  fi
  lane() {                                    # lane GPU "o:run o:run ..." -> one eval after another on that GPU
    local g=$1; shift
    for item in $1; do
      local o=${item%%:*} r=${item#*:}
      local tmp=/tmp/$USER-$SLURM_JOB_ID/$o; mkdir -p $tmp
      local c=$WORK/exps/$r/code; [ -d "$c" ] || c=$STORE/runs/$r/code      # = code_of above
      mapfile -t A < "$OUT/$o.argv"
      echo "[lane $g] $o start $(date +%T)"
      ( cd "$c" && \
        CUDA_VISIBLE_DEVICES=$g RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29500 + g)) \
        TMPDIR=$tmp TRITON_CACHE_DIR=$JIT/triton/lmeval-gpu$g TORCHINDUCTOR_CACHE_DIR=$JIT/inductor/lmeval-gpu$g \
        PYTHONPATH=$c:$PKG \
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
