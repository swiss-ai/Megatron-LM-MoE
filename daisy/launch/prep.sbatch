#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=daisy-prep
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=/capstor/scratch/cscs/fsimin/apertus_daisy/logs/%x_%j.out
#
# Data preparation for DAiSY on the apertus-v2 datastore sample (daisy/tools/build_pool.py), CPU only.
#   STAGES="manifest scan merge phistats targets" sbatch --nodes=4 daisy/launch/prep.sbatch
# megachonk-200B datastore (no quality view: scan scores every document with the FineWeb2-HQ++ heads, on the GPUs):
#   OUT=$WORK/prep_mc EXTRA="--root /capstor/store/cscs/swissai/infra01/datasets/datastore-apertus-sample-megachonk-200B" \
#   STAGES="manifest checkscore" sbatch -p debug daisy/launch/prep.sbatch
# scan runs SCAN_PER_NODE processes per node (chunks split over all of them); other stages run once.
# Body before srun: shell builtins only (no compute on the batch host beyond srun).
export STAGES=${STAGES:-"manifest scan merge phistats targets"}
export WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
export STORE=${STORE:-/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy}   # code, envs, tokenizer, run code snapshots (never purged); WORK: run outputs
export CODE=${CODE:-$STORE/Megatron-LM-MoE}
export OUT=${OUT:-$WORK/prep}
export SCAN_PER_NODE=${SCAN_PER_NODE:-64}
export EXTRA=${EXTRA:-}
ENV=$STORE/env/ngc_pt_jan.toml
export PYENV=container
for st in $STAGES; do
  echo "=== stage $st $(date)"
  if [ "$st" = scan ]; then
    srun --environment=$ENV --ntasks-per-node=$SCAN_PER_NODE --cpus-per-task=4 --mem=0 bash -c '
      source $STORE/env/container_env.sh >/dev/null
      cd "$CODE" && OMP_NUM_THREADS=2 python daisy/tools/build_pool.py scan --out "$OUT" --task $SLURM_PROCID --ntasks $SLURM_NTASKS $EXTRA' \
      > $WORK/logs/prep_scan_${SLURM_JOB_ID}.log 2>&1 || { echo "scan failed (see logs/prep_scan_${SLURM_JOB_ID}.log)"; exit 1; }
    tail -3 $WORK/logs/prep_scan_${SLURM_JOB_ID}.log
  else
    srun --environment=$ENV --nodes=1 --ntasks=1 bash -c '
      source $STORE/env/container_env.sh
      cd "$CODE" && python daisy/tools/build_pool.py '"$st"' --out "$OUT" $EXTRA' || { echo "stage $st failed"; exit 1; }
  fi
done
echo "=== done $(date)"
