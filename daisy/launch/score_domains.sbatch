#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=daisy-score-domains
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=/capstor/scratch/cscs/fsimin/apertus_daisy/logs/%x-%j.out
#
# Domain quality scores for the three-domain target (daisy/tools/score_domains.py).
#   probe:  STAGES="setup fetch peek codecheck codebench" sbatch -p debug daisy/launch/score_domains.sbatch
#   score:  STAGES="math code merge" sbatch --nodes=N --time=... daisy/launch/score_domains.sbatch
# setup: transformers 5.5.4 (Stackifiers' tested version) into $TF5, put first on PYTHONPATH by every stage; the
# container's numpy/torch stay in use (removed from $TF5 if pip pulled them in).
# math/code run PER_NODE processes per node (one GPU each); other stages run once.
# Body before srun: shell builtins only.
export STAGES=${STAGES:-"setup fetch peek codecheck codebench"}
export WORK=${WORK:-/capstor/scratch/cscs/fsimin/apertus_daisy}
export STORE=${STORE:-/capstor/store/cscs/swissai/infra01/users/fsimin/apertus_daisy}
export CODE=${CODE:-$STORE/Megatron-LM-MoE}
export OUT=${OUT:-$WORK/prep_mc}
export PER_NODE=${PER_NODE:-4}
export EXTRA=${EXTRA:-}
export TF5=$STORE/packages_tf5
export HF_HOME=$WORK/hf_cache_domain HF_TOKEN_PATH=$HOME/.cache/huggingface/token TOKENIZERS_PARALLELISM=true
ENV=$STORE/env/ngc_pt_jan.toml
export PYENV=container
for st in $STAGES; do
  echo "=== stage $st $(date)"
  case $st in
    setup)
      srun --environment=$ENV --nodes=1 --ntasks=1 bash -c '
        source $STORE/env/container_env.sh >/dev/null
        if [ ! -f $TF5/.done-5.5.4 ]; then
          python -m pip install --no-cache-dir --target $TF5 "transformers==5.5.4" || exit 1
          rm -rf $TF5/numpy $TF5/numpy-*.dist-info $TF5/numpy.libs $TF5/torch $TF5/torch-*.dist-info
          touch $TF5/.done-5.5.4
        fi
        PYTHONPATH=$TF5 python -c "import transformers, tokenizers, huggingface_hub, numpy, torch; print(\"transformers\", transformers.__version__, \"tokenizers\", tokenizers.__version__, \"hub\", huggingface_hub.__version__, \"numpy\", numpy.__version__, numpy.__file__, \"torch\", torch.__version__)"' \
        || { echo "setup failed"; exit 1; } ;;
    math|code)
      # --ntasks explicit: srun otherwise inherits SLURM_NTASKS (= nodes, from the header's ntasks-per-node=1) and
      # ran only 4 tasks on a 4-node allocation (job 4155634)
      srun --environment=$ENV --nodes=$SLURM_NNODES --ntasks=$((SLURM_NNODES * PER_NODE)) --ntasks-per-node=$PER_NODE --gpus-per-task=1 --cpus-per-task=$((288 / PER_NODE)) --mem=0 bash -c '
        source $STORE/env/container_env.sh >/dev/null; export PYTHONPATH=$TF5 RAYON_NUM_THREADS=32 OMP_NUM_THREADS=8
        cd "$CODE" && python daisy/tools/score_domains.py '"$st"' --out "$OUT" $EXTRA' \
        > $WORK/logs/score_${st}_${SLURM_JOB_ID}.log 2>&1 || { echo "$st failed (logs/score_${st}_${SLURM_JOB_ID}.log)"; tail -20 $WORK/logs/score_${st}_${SLURM_JOB_ID}.log; exit 1; }
      tail -4 $WORK/logs/score_${st}_${SLURM_JOB_ID}.log ;;
    *)
      srun --environment=$ENV --nodes=1 --ntasks=1 bash -c '
        source $STORE/env/container_env.sh >/dev/null; export PYTHONPATH=$TF5
        cd "$CODE" && python daisy/tools/score_domains.py '"$st"' --out "$OUT" $EXTRA' || { echo "stage $st failed"; exit 1; } ;;
  esac
done
echo "=== done $(date)"
