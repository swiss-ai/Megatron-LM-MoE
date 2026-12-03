#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=ad-archive-finals
#SBATCH --partition=xfer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=06:00:00
#SBATCH --output=/capstor/scratch/cscs/fsimin/apertus_daisy/logs/%x-%j.out
#
# Archive the FINAL checkpoint of finished DAiSY-on-Megatron runs from scratch (purged after 30 days unread) to store
# (never purged; user 2026-12-03: "Finals only"): per run the Megatron checkpoint iter_<final>, its DAiSY state
# (stream / selector / scorer), latest_checkpointed_iteration.txt, the DAiSY metrics and code.json.
#   RUNS="ad1p5b-uniform ad1p5b-daisy-l4 ad1p5b-daisy-l16" sbatch daisy/launch/archive_finals.sbatch
# rsync resumes on resubmission; the checksum pass (VERIFY=1) rereads both sides and fails the job on any difference.
# A store copy counts only after "VERIFY OK" (DataJev's archive saw short store files with no rsync error, 2026-11-12;
# on store I/O errors resubmit with --exclude=<that xfer node>).
set -uo pipefail
WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
STORE=${STORE:-/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy}
DST=$STORE/ckpts
RUNS=${RUNS:?set RUNS}
VERIFY=${VERIFY:-1}
mkdir -p "$DST"
echo "archive $(date '+%F %T') on $(hostname): $RUNS -> $DST"
files() {   # relative paths (under exps/<run>) of what is archived for run $1
    local it; it=$(tr -dc '0-9' < "$WORK/exps/$1/ckpts/latest_checkpointed_iteration.txt")
    local d; d=$(printf 'iter_%07d' "$it")
    echo "ckpts/$d ckpts/daisy_state/$d ckpts/latest_checkpointed_iteration.txt daisy/metrics.jsonl code.json"
}
failed=""
for r in $RUNS; do
    cd "$WORK/exps/$r" || { echo "$r: no run directory"; failed="$failed $r"; continue; }
    F=$(files "$r")
    for f in $F; do [ -e "$f" ] || { echo "$r: missing $f"; failed="$failed $r"; continue 2; }; done
    echo "$r: $(du -sch $F | tail -1 | cut -f1) ($F)"
    rsync -aR $F "$DST/$r/" || { echo "$r: COPY FAILED (rsync exit $?)"; failed="$failed $r"; }
done
[ -z "$failed" ] || { echo "COPY FAILED for:$failed"; exit 1; }
if [ "$VERIFY" = 1 ]; then
    bad=0
    for r in $RUNS; do
        cd "$WORK/exps/$r"
        d=$(rsync -aR -c -n -i $(files "$r") "$DST/$r/" | grep -v '^\.d' || true)
        [ -z "$d" ] || { echo "VERIFY DIFF $r:"; echo "$d" | head -5; bad=1; }
    done
    [ $bad = 0 ] && echo "VERIFY OK: checksums match for all $(echo $RUNS | wc -w) runs ($(date '+%F %T'))" \
        || { echo "VERIFY FAILED"; exit 1; }
fi
du -sh "$DST"/*
