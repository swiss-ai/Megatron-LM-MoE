#!/bin/bash
# GPU smoke test of DAiSY on Megatron (one node, debug partition), run INSIDE an allocation:
#   sbatch -p debug -N1 --ntasks-per-node=4 --gpus-per-node=4 --cpus-per-task=72 --mem=460000 -t 01:20:00 \
#          -J ad-smoke -o $WORK/logs/%x-%j.out daisy/launch/smoke.sh
# Small model, mini prep (PREP=$WORK/prep_smoke). Three launches of daisy/launch/train.sbatch with bash:
#   A  continuous, 40 steps, lambda 4, labels from step 10, scorer from 16, refresh 10, gate self-check
#   B1 the same run stopped at step 20 (checkpoint), B2 resumed to step 40
#   C  the real model size (25 x 2048, seq 8192, MBS 2), lambda 16 with labels: memory and step time (GBS 8 = 4 GPUs)
# Compare A vs B (lm loss of steps 21-40 and the DAiSY metrics) afterwards.
set -uo pipefail
WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
export WORK PREP=${PREP:-$WORK/prep_smoke} AUTO_REQUEUE=0 ALLOW_DIRTY=${ALLOW_DIRTY:-0}
export NUM_LAYERS=5 HIDDEN=1024 FFN_HIDDEN=2816 NUM_KV_HEADS=2 SEQ_LEN=4096 MBS=1 GBS=8 TRAIN_ITERS=40
export WARMUP_ITERS=10 SAVE_INTERVAL=20 LAMBDA=4 LEARN=1 EXIT_DURATION_MINS=60
COMMON="--daisy-label-start 10 --daisy-scorer-start 16 --daisy-refresh 10 --daisy-update-every 2 --daisy-label-every 2 --daisy-metrics-every 10 --daisy-open-chunks 4 --daisy-target-tokens 8192"
TAG=${TAG:-smoke}
CODE_SRC=${CODE_SRC:-${STORE:-/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy}/Megatron-LM-MoE}
run() {   # name extra
    echo "######## $1 $(date)"
    local log=$WORK/logs/smoke-${SLURM_JOB_ID:-x}-$1-$(date +%H%M%S).log
    RUN=$1 EXTRA_ARGS="$COMMON $2" bash "$CODE_SRC/daisy/launch/train.sbatch" > "$log" 2>&1
    echo "full log: $log"
    grep -E "^RUN |^END |\[pkg\]|Traceback|Error|check_gates|iteration +[0-9]+/" "$log" | grep -vE "UserWarning|frame #" | tail -n 60
}
rm -rf "$WORK/exps/ad-$TAG-A" "$WORK/exps/ad-$TAG-B"
run "ad-$TAG-A" "--daisy-check-gates"
run "ad-$TAG-B" "--exit-interval 20"
run "ad-$TAG-B" ""
rm -rf "$WORK/exps/ad-$TAG-C"
NUM_LAYERS=25 HIDDEN=2048 FFN_HIDDEN=5632 NUM_KV_HEADS=4 SEQ_LEN=8192 MBS=2 GBS=8 TRAIN_ITERS=40 LAMBDA=16 \
  SAVE_INTERVAL=1000 run "ad-$TAG-C" "--log-memory-interval 10"
echo "######## done $(date)"
