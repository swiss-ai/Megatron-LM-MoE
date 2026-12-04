#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    echo "Usage: bash tools/prepare_offline_kd.sh WORK_DIR TEACHER_LOG_DIR" >&2
    exit 2
fi
export KD_REPO
KD_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export KD_DUMPS=${KD_DUMPS:-/ritom/datacache/cscs/swissai/infra01/topk-logits}
export KD_ENVIRONMENT=${CONTAINER:-"$HOME/.edf/apertus-2-cuda-alps7-dev3.toml"}
mkdir -p "$1"
export KD_WORK
KD_WORK=$(cd "$1" && pwd)

if [[ ! -f "$KD_WORK/manifest.jsonl" ]]; then
    mapfile -d '' -t logs < <(find "$2" -type f -name '*megachonk*.out' -print0)
    if (( ${#logs[@]} == 0 )); then
        echo "No Megachonk .out logs in $2" >&2
        exit 1
    fi
    python3 "$KD_REPO/tools/replay_topk_corpus.py" manifest \
        "$KD_DUMPS" "$KD_WORK/manifest.jsonl" "$KD_WORK/unresolved.tsv" "${logs[@]}"
fi
[[ -s "$KD_WORK/manifest.jsonl" ]] || { echo "No resolved dump steps" >&2; exit 1; }

shards=${KD_PREPARE_SHARDS:-128}
concurrency=${KD_PREPARE_CONCURRENCY:-4}
if [[ ! $shards =~ ^[1-9][0-9]*$ || ! $concurrency =~ ^[1-9][0-9]*$ ]]; then
    echo "KD_PREPARE_SHARDS and KD_PREPARE_CONCURRENCY must be positive integers." >&2
    exit 2
fi

sbatch --account=infra01 --partition=highprio --qos=highprio \
    --job-name=kd-prepare --nodes=1 --ntasks=1 --cpus-per-task=4 \
    --time=04:00:00 --array="0-$((shards - 1))%$concurrency" \
    --output="$KD_WORK/prepare-%A_%a.log" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
srun --network=disable_rdzv_get --environment="$KD_ENVIRONMENT" \
    env PYTHONPATH="$KD_REPO${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python3 "$KD_REPO/tools/replay_topk_corpus.py" verify \
    "$KD_DUMPS" "$KD_WORK/manifest.jsonl" --sidecars "$KD_WORK/sidecars" \
    --shards "$SLURM_ARRAY_TASK_COUNT" --shard "$SLURM_ARRAY_TASK_ID" --pad-id 3 \
    --fast --workers "$SLURM_CPUS_PER_TASK"
BASH
