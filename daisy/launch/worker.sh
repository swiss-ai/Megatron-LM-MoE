#!/bin/bash
# Debug worker: holds one allocation and runs the command files dropped into a queue directory, one at a time, so
# that a fix can be retried without waiting in the queue again.
#   sbatch -p debug -N1 --ntasks-per-node=4 --gpus-per-node=4 --cpus-per-task=72 --mem=460000 -t 01:30:00 \
#          -J ad-worker -o $WORK/logs/%x-%j.out daisy/launch/worker.sh
# Then (login node): write $WORK/jobq/<NN-name>.sh; it runs with bash on the batch host (srun works inside), its full
# output goes to $WORK/jobq/<NN-name>.log and the file is renamed to .done. `touch $WORK/jobq/STOP` ends the worker.
WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
Q=${Q:-$WORK/jobq}
mkdir -p "$Q"
rm -f "$Q/STOP"
end=$((SECONDS + ${WORKER_SECONDS:-5100}))
echo "worker $SLURM_JOB_ID on $(hostname) until +${WORKER_SECONDS:-5100}s, queue $Q"
while [ $SECONDS -lt $end ] && [ ! -f "$Q/STOP" ]; do
    for f in $(ls "$Q"/*.sh 2>/dev/null | sort); do
        b=${f%.sh}
        mv "$f" "$b.running"
        echo "[worker] $(date +%T) start $(basename "$b")"
        ( cd "$WORK" && bash "$b.running" ) > "$b.log" 2>&1
        rc=$?
        echo "[worker rc=$rc $(date +%T)]" >> "$b.log"
        mv "$b.running" "$b.done"
        echo "[worker] $(date +%T) end $(basename "$b") rc=$rc"
    done
    sleep 5
done
echo "worker done $(date)"
