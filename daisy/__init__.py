"""DAiSY (online data selection by adaptive utility estimation) on Megatron-LM-MoE.

The package plugs DAiSY into Megatron's pretraining loop without editing Megatron itself
(entry point: pretrain_gpt_daisy.py at the repository root):

  daisy/pool.py        the apertus-v2 datastore sample as a candidate pool (tokens + mmBERT phi, read from parquet)
  daisy/stream.py      per-rank document stream, candidate windows, top-score selection, packing into Megatron batches
  daisy/ridge.py       the running ridge scorer (Gaussianized-rank labels, forgetting, closed-form refits)
  daisy/gates.py       label gates on the decoder's linear layers: per-document utility labels from the training backward
  daisy/precond.py     the optimizer geometry of the target direction (Muon: VJP of the orthogonalization map)
  daisy/targets.py     target rows, target gradient refresh, held-out losses
  daisy/controller.py  ties it together around Megatron's train_step; checkpointed state; metrics
"""
