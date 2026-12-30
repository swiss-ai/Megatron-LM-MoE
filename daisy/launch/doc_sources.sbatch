#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=daisy-docsrc
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:20:00
#SBATCH --output=/capstor/scratch/cscs/fsimin/apertus_daisy/logs/%x_%j.out
#
# Provenance (root view source_* columns) and decoded starts of the target and held-out documents, CPU only
# (daisy/tools/doc_sources.py -> PREP/doc_sources.jsonl):   sbatch daisy/launch/doc_sources.sbatch
export WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
export STORE=${STORE:-/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy}   # code, envs, tokenizer, run code snapshots (never purged); WORK: run outputs
export CODE=${CODE:-$STORE/Megatron-LM-MoE}
export PREP=${PREP:-$WORK/prep}
export PYENV=container
srun --environment=$STORE/env/ngc_pt_jan.toml --nodes=1 --ntasks=1 bash -c '
  source $STORE/env/container_env.sh
  cd "$CODE" && python daisy/tools/doc_sources.py --prep "$PREP" --out "$PREP/doc_sources.jsonl"'
RC=$?
echo "END $(date) rc=$RC"
exit $RC
