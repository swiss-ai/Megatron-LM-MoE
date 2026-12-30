#!/usr/bin/env bash
# bash tools/nanogpt/run.sh --submit   # Clariden, two 4-GPU nodes
# bash tools/nanogpt/run.sh --native   # upstream environment, one 8-GPU node
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${NANO_ROOT:-"$PWD/_research/results/nanogpt"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
case "${1:-}" in
    --submit|--native) ;;
    *) echo "Usage: bash $0 --submit | --native" >&2; exit 2 ;;
esac
rev=$(awk -F'"' '/^REV = /{print $2}' "$here/prepare.py")
repo="$root/upstream"
if [[ ! -d $repo/.git ]]; then git init -q "$repo"; fi
if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$repo" fetch --depth=1 https://github.com/KellerJordan/modded-nanogpt.git "$rev"
fi
export PAIR_DIR=$(mktemp -d "$root/pair.XXXXXXXX")
export DATA_PATH="$root" TRAIN_SEED="${TRAIN_SEED:-42}" TIKTOKEN_CACHE_DIR="$root/tiktoken"
unset NUM_SCHEDULED_ITERATIONS
flags=()
if [[ $1 == --submit ]]; then flags+=(--portable); fi
python3 "$here/prepare.py" "$repo" "$PAIR_DIR" "${flags[@]}"
echo "Logs: $PAIR_DIR"
if [[ $1 == --submit ]]; then
    export CONTAINER="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}"
    sbatch --account=infra01 --partition=highprio --qos=highprio --nodes=2 \
        --ntasks-per-node=1 --gpus-per-node=4 --time=01:30:00 --job-name=nano-nor \
        --output="$PAIR_DIR/slurm-%j.log" "$here/pair.sh"
else
    bash "$here/pair.sh" --native
fi
