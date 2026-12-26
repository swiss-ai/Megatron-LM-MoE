#!/bin/bash
# GPU smoke test of DAiSY on the MoE rung (daisy/launch/train_moe.sbatch), one node (DP 4 = EP 4), run inside an
# allocation, e.g. as a command file of the debug worker (daisy/launch/worker.sh) or:
#   sbatch -p debug -N1 --ntasks-per-node=4 --gpus-per-node=4 --cpus-per-task=72 --mem=460000 -t 01:30:00 \
#          -J am-smoke -o $WORK/logs/%x-%j.out daisy/launch/smoke_moe.sh
# Mini prep (PREP=$WORK/prep_mc_smoke). PARTS (default "A U C"):
#   A  5 layers, lambda 4, labels from step 4, refresh 4, scorer from 6, gate self-check + md_decoupling step check
#   U  uniform 5 layers: continuous to 16 (U1) vs stopped at 8 and resumed to 16 (U2): item hashes and losses equal
#   D  the 3B rung (MODEL=3b, 12 layers, MBS 2), lambda 16 with labels + self-checks: memory and step time
#   C  the real rung (17 layers, MBS $C_MBS, default 2), lambda 16 with labels: memory and step time
#      (MBS 2 runs out of memory on one node: 2026-12-03, NCCL "Failed to CUDA calloc" after step 1)
#   E  as D with the routers and routed experts gated (GATE_MOE=1, --daisy-gate-moe) + self-checks; run it on 2 nodes
#      (DP 8, EP 4: expert data-parallel 2, so the expert reductions are exercised)
#   F  as E without --daisy-gate-moe (step-time and memory reference on the same nodes)
#   G  as E with --daisy-check-gates-ranks instead (2026-12-04): every rank labels its own distinct documents; each
#      (rank, document) gate label against an explicit single-source backward, no EP summation; run it on 2 nodes
#   H  as G without --daisy-gate-moe: the same per-rank check on the dense-only labels (control for the check)
set -uo pipefail
WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
export WORK PREP=${PREP:-$WORK/prep_mc_smoke} AUTO_REQUEUE=0 ALLOW_DIRTY=${ALLOW_DIRTY:-0}
export NUM_LAYERS=5 MBS=2 GBS=16 TRAIN_ITERS=16 WARMUP_ITERS=4 SAVE_INTERVAL=8 SAVE_RETAIN_INTERVAL=1000
export EXIT_DURATION_MINS=60 R=4 LABEL_START=4 SCORER_START=6 LABEL_EVERY=2 UPDATE_EVERY=2
COMMON="--daisy-open-chunks 4 --daisy-target-tokens 16384 --daisy-log-keys --log-interval 1"
TAG=${TAG:-smoke}
PARTS=${PARTS:-"A U C"}
CODE_SRC=${CODE_SRC:-${STORE:-/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy}/Megatron-LM-MoE}
run() {   # name extra
    echo "######## $1 $(date)"
    local log=$WORK/logs/msmoke-${SLURM_JOB_ID:-x}-$1-$(date +%H%M%S).log
    RUN=$1 EXTRA_ARGS="$COMMON $2" bash "$CODE_SRC/daisy/launch/train_moe.sbatch" > "$log" 2>&1
    echo "full log: $log"
    grep -E "^RUN |^END |\[pkg\]|Traceback|Error|error|check_gates|md step|iteration +[0-9]+/|max allocated|out of memory|gate-moe" "$log" \
        | grep -vE "UserWarning|frame #|warnings.warn" | tail -n 60
}
for part in $PARTS; do
    case $part in
    A) rm -rf "$WORK/exps/am-$TAG-A"
       LAMBDA=4 LEARN=1 run "am-$TAG-A" "--daisy-check-gates" ;;
    U) rm -rf "$WORK/exps/am-$TAG-U1" "$WORK/exps/am-$TAG-U2"
       LAMBDA=1 LEARN=0 run "am-$TAG-U1" ""
       LAMBDA=1 LEARN=0 run "am-$TAG-U2" "--exit-interval 8"
       LAMBDA=1 LEARN=0 run "am-$TAG-U2" "" ;;
    D) rm -rf "$WORK/exps/am-$TAG-D"                  # the 3B rung at full size, its MBS 2, labels + self-checks
       MODEL=3b NUM_LAYERS=12 TRAIN_ITERS=12 LAMBDA=16 LEARN=1 SAVE_INTERVAL=1000 \
           run "am-$TAG-D" "--log-memory-interval 2 --daisy-check-gates" ;;
    E) rm -rf "$WORK/exps/am-$TAG-E"
       MODEL=3b NUM_LAYERS=12 TRAIN_ITERS=12 LAMBDA=16 LEARN=1 GATE_MOE=1 SAVE_INTERVAL=1000 \
           run "am-$TAG-E" "--log-memory-interval 2 --daisy-check-gates" ;;
    F) rm -rf "$WORK/exps/am-$TAG-F"
       MODEL=3b NUM_LAYERS=12 TRAIN_ITERS=12 LAMBDA=16 LEARN=1 GATE_MOE=0 SAVE_INTERVAL=1000 \
           run "am-$TAG-F" "--log-memory-interval 2" ;;
    G) rm -rf "$WORK/exps/am-$TAG-G"
       MODEL=3b NUM_LAYERS=12 TRAIN_ITERS=6 LAMBDA=16 LEARN=1 GATE_MOE=1 SAVE_INTERVAL=1000 \
           run "am-$TAG-G" "--daisy-check-gates-ranks" ;;
    H) rm -rf "$WORK/exps/am-$TAG-H"
       MODEL=3b NUM_LAYERS=12 TRAIN_ITERS=6 LAMBDA=16 LEARN=1 GATE_MOE=0 SAVE_INTERVAL=1000 \
           run "am-$TAG-H" "--daisy-check-gates-ranks" ;;
    C) rm -rf "$WORK/exps/am-$TAG-C"
       NUM_LAYERS=17 TRAIN_ITERS=12 LAMBDA=16 LEARN=1 SAVE_INTERVAL=1000 MBS=${C_MBS:-$MBS} \
           run "am-$TAG-C" "--log-memory-interval 2" ;;
    esac
done
echo "######## done $(date)"
