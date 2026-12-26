#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export REPO_DIR="$PWD" WORKDIR="$PWD"
export DAISY_MODE=${1:-smoke}
shift || true
case "$DAISY_MODE" in
    smoke) resources=(--nodes 1 --time 01:00:00) ;;
    learn|baseline|uniform) resources=(--nodes 16) ;;
    *) echo "Usage: bash daisy/launch/run_3b.sh [smoke|learn|uniform|baseline] [submit options]" >&2; exit 2 ;;
esac
export RUN_TAG="daisy-3b-$DAISY_MODE${DAISY_SUFFIX:+-$DAISY_SUFFIX}"
export CONTAINER="${CONTAINER:-$HOME/.edf/apertus-2-cuda-alps7-dev3.toml}"
export WANDB_ENTITY="${WANDB_ENTITY:-apertus}" WANDB_PROJECT="${WANDB_PROJECT:-daisy-3b}"
export SBATCH_PARTITION=highprio SBATCH_QOS=highprio PRELAUNCH_GATE=false
export KDA_WARMUP=0 KDA_FUSED=1
framework=_research/launch/framework
size=megachonk/kda-3b-daisy
dest="$framework/sizes/$size.sh"
if [[ ! -f "$dest" ]]; then
    cp -n tools/kda-3b-daisy.sh "$dest"
elif [[ ! -L "$dest" && "$(git hash-object --no-filters "$dest")" == 4788dfdddf918f8fc225ce4023c9823c9a3a5085 ]]; then
    # Upgrade only the unmodified size installed by the previous smoke launcher.
    cp tools/kda-3b-daisy.sh "$dest"
fi
if ! cmp -s tools/kda-3b-daisy.sh "$dest"; then
    echo "Existing $dest differs from tools/kda-3b-daisy.sh. Reconcile before launching." >&2
    exit 1
fi
exec bash "$framework/submit.sh" --size "$size" --recipe md_decoupling "${resources[@]}" "$@"
