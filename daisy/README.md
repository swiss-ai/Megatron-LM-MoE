# DAiSY on Megatron-LM-MoE

DAiSY (online data selection by adaptive utility estimation) inside Apertus' Megatron training, without editing
Megatron's code: `pretrain_gpt_daisy.py` (repository root) wraps `train_step` and `save_checkpoint` and feeds an
external data iterator.

## Method in this code

| step | where | what |
|---|---|---|
| candidate window | `daisy/stream.py` `SelectingStream.plan` | items (documents, or pieces of at most `seq` tokens) in stream order until they hold lambda x MBS x (seq+1) tokens |
| selection | same | top `w^T [phi; 1]` fill the micro-batch, the last one is cut; random subset before the scorer starts (step 2,500) |
| labels | `daisy/gates.py` | every linear layer of the decoder gets a gate: per-token `g_t^T M a_t` in the training backward, summed per document (exact under THD document masking), rescaled to the gradient of the document's mean token loss |
| reference `M` | `daisy/precond.py` | every R = 200 steps: the target gradient (the mean token loss over the whole target set; until 2026-12-13 a mean over 16 groups of 64 documents, each read on 3 rows) through the optimizer's geometry; for Muon the VJP of Megatron's own `orthogonalize` at the current momentum |
| scorer | `daisy/ridge.py` | ridge from standardized mmBERT phi to the Gaussianized ranks of each labelled step (labels every L = 4 steps), forgetting 0.999 per labelled step, refit every U = 10 steps on rank 0 and broadcast |
| held-out | `daisy/targets.py` | mean token loss of the HQ and natural held-out sets (per category) every R steps |

## Data

`daisy/pool.py` reads the apertus-v2 datastore sample in place
(`/capstor/store/cscs/swissai/infra01/datasets/datastore-apertus-sample-200B/<dataset>/{tokens@preliminary-mul-200k,mmbert@v1,quality@v1}`).
One-time preparation (`daisy/tools/build_pool.py`, launcher `daisy/launch/prep.sbatch`):

```
manifest   datasets, files, row groups                         -> prep/manifest.json
scan       per document: length, token hash, mfwedu, mdclm      -> prep/scan/, then merge -> prep/docs/<ds>.npz
phistats   mmBERT mean / std over a document-uniform sample     -> prep/phi_stats.npz
targets    HQ = mfwedu_score >= 3.0 (FineWeb2-HQ++ classifier): the target set targets/hq_set (1,024 documents), held-out HQ and natural
           sets; exclude.npz = every chosen document and every exact copy (token hash) anywhere in the pool
include    the HQ pool minus exclude.npz as training documents  -> prep/include_hq.npz (HQ-only baseline)
```

## Runs

```
RUN=<name> LAMBDA=16 LEARN=1 sbatch --job-name=<name> daisy/launch/train.sbatch    # DAiSY
RUN=<name> LAMBDA=1  LEARN=0 sbatch --job-name=<name> daisy/launch/train.sbatch    # uniform, same stream
RUN=<name> LAMBDA=1  LEARN=0 INCLUDE=hq sbatch --job-name=<name> daisy/launch/train.sbatch   # uniform, HQ pool only
```

Each run snapshots the committed checkout into `exps/<run>/code`; the job chain (`AUTO_REQUEUE`) resumes from
`exps/<run>/ckpts` with the DAiSY state (`ckpts/daisy_state/iter_*`). Metrics: `exps/<run>/daisy/metrics.jsonl`
(`refresh`: target and held-out losses; `metrics`: trained tokens per dataset, stream and scorer statistics).

Tests: `python -m pytest -q daisy/tests/test_daisy_cpu.py` (CPU); `daisy/tests/check_pool_real.py` (datastore);
`daisy/launch/smoke.sh` (one GPU node: gates vs explicit per-document gradients, Muon VJP vs finite differences,
stop/resume exactness).
