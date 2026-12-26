# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pretrain GPT with DAiSY online data selection (daisy/).

Megatron's own pretrain_gpt.py with three changes, made from outside Megatron's code:
  * data: an external data iterator over the apertus-v2 datastore sample (daisy/stream.py: candidate windows of
    lambda x the micro-batch, top scores of the ridge on mmBERT phi), instead of the .bin/.idx blend;
  * forward step: records each micro-batch's documents and, on label steps, opens the label gates (daisy/gates.py);
  * train_step and save_checkpoint are wrapped: target refresh / held-out losses before the step, labels -> ridge ->
    selector after it (daisy/controller.py), and DAiSY's state saved next to every Megatron checkpoint.
Without --daisy-learn and with --daisy-select-mult 1 the run is uniform training over the same stream.
"""

import os
from functools import partial

import torch

import pretrain_gpt as pg
from megatron.core.enums import ModelType
from megatron.training import get_args, pretrain, print_rank_0
from megatron.training import training as mtraining
from model_provider import model_provider
from gpt_builders import gpt_builder

from daisy.controller import DaisyController, get_controller, set_controller


def add_daisy_args(parser):
    g = parser.add_argument_group(title="daisy")
    source = g.add_mutually_exclusive_group(required=True)
    source.add_argument("--daisy-tranche", help="Numbered Megatron shards with optional mmBERT sidecars")
    source.add_argument("--daisy-pool-manifest", type=str, help="daisy/tools/build_pool.py manifest JSON")
    g.add_argument("--daisy-phi-stats", type=str, help="phi mean/std npz (build_pool.py phistats)")
    g.add_argument("--daisy-exclude", type=str, default="", help="npz of excluded global rows per dataset")
    g.add_argument("--daisy-include", type=str, default="",
                   help="npz of the only global rows per dataset the stream may use ('' = all; HQ-only baseline: "
                        "build_pool.py include -> include_hq.npz)")
    g.add_argument("--daisy-datasets", type=str, default="", help="comma list; '' = every dataset of the manifest")
    g.add_argument("--daisy-open-chunks", type=int, default=16)
    g.add_argument("--daisy-prefetch-chunks", type=int, default=4)
    g.add_argument("--daisy-item-cap", type=int, default=0, help="max tokens per item (0 = --seq-length)")
    g.add_argument("--daisy-stream-seed", type=int, default=1234)
    g.add_argument("--daisy-select-mult", type=float, default=1.0, help="lambda: candidate window / micro-batch")
    g.add_argument("--daisy-learn", action="store_true", help="labels + ridge scorer (DAiSY)")
    g.add_argument("--daisy-target-dir", type=str, default="")
    g.add_argument("--daisy-targets", type=str, default="", help="comma list of task directories in target dir")
    g.add_argument("--daisy-target-tokens", type=int, default=32768, help="target tokens per task")
    g.add_argument("--daisy-precond", type=str, default="muon_vjp", choices=["muon_vjp", "md_vjp", "identity"])
    g.add_argument("--daisy-label-start", type=int, default=2000)
    g.add_argument("--daisy-label-every", type=int, default=4)
    g.add_argument("--daisy-scorer-start", type=int, default=2500)
    g.add_argument("--daisy-update-every", type=int, default=10)
    g.add_argument("--daisy-refresh", type=int, default=200)
    g.add_argument("--daisy-ridge-reg", type=float, default=0.01)
    g.add_argument("--daisy-ridge-decay", type=float, default=0.999)
    g.add_argument("--daisy-eval", type=str, default="",
                   help="held-out sets name=dir,...: every subdirectory with train.bin is a group")
    g.add_argument("--daisy-eval-max-doc-tokens", type=int, default=2048)
    g.add_argument("--daisy-log-expert-z-loss", action="store_true",
                   help="Sample router z-loss by selected expert on DAiSY metrics steps.")
    g.add_argument("--daisy-metrics-every", type=int, default=200)
    g.add_argument("--daisy-dump-labels", action="store_true")
    g.add_argument("--daisy-log-keys", action="store_true", help="log a per-step hash of every rank's trained items")
    g.add_argument("--daisy-check-gates", action="store_true", help="self-check of gates and Muon VJP at the first label step")
    g.add_argument("--daisy-check-gates-ranks", action="store_true",
                   help="per-rank check at the first label step: each rank labels its own distinct documents; every "
                        "(rank, document) gate label against an explicit single-source backward (no EP summation)")
    g.add_argument("--daisy-gate-moe", action="store_true",
                   help="also gate the MoE routers and routed experts (daisy/gates.py); default: only the linears")
    g.add_argument("--daisy-out-dir", type=str, default="", help="metrics.jsonl etc. ('' = <save>/daisy)")
    return parser


def daisy_datasets_provider(train_val_test_num_samples, vp_stage=None):
    import numpy as np
    from megatron.core import parallel_state as ps
    from daisy.pool import Pool
    from daisy.resize import ResizedStream, checkpoint_stream_count
    from daisy.stream import DocStream, SelectingStream

    args = get_args()
    assert args.dataloader_type == "external", "DAiSY needs --dataloader-type external"
    assert args.dataloader_inter_document_masking, "DAiSY needs --dataloader-inter-document-masking"
    assert args.tensor_model_parallel_size == 1 and args.pipeline_model_parallel_size == 1, "TP = PP = 1 only"
    assert args.context_parallel_size == 1, "CP = 1 only"
    if args.daisy_learn:
        assert args.recompute_granularity is None, "label gates need the original forward (no activation recompute)"
    if not args.daisy_out_dir:
        args.daisy_out_dir = os.path.join(args.save, "daisy")
    cap = args.daisy_item_cap or args.seq_length
    names = [d for d in args.daisy_datasets.split(",") if d] or None
    dp_rank, dp_world = ps.get_data_parallel_rank(), ps.get_data_parallel_world_size()
    streams = dp_world
    if args.daisy_tranche:
        if args.iteration > 0 and args.load:
            streams = checkpoint_stream_count(args.load, args.iteration)
        if args.exit_on_tranche_end:
            raise ValueError("Use --train-samples for the cycling DAiSY stream")
        from daisy.tranche import TranchePool
        if names or args.daisy_phi_stats or args.daisy_include or args.daisy_exclude:
            raise ValueError("Parquet filters and phi stats cannot be used with --daisy-tranche")
        pool = TranchePool(args.daisy_tranche, cap=cap, embeddings=args.daisy_learn)
        if len(pool.chunks) < streams or args.daisy_open_chunks < 1:
            raise ValueError("DAiSY needs at least one open chunk per logical stream")
    else:
        if not args.daisy_phi_stats:
            raise ValueError("--daisy-pool-manifest requires --daisy-phi-stats")
        pool = Pool(args.daisy_pool_manifest, args.daisy_phi_stats, cap=cap, datasets=names)
    exclude = {}
    if args.daisy_exclude:
        ex = np.load(args.daisy_exclude)
        for di, n in enumerate(pool.names):
            if n in ex.files:
                exclude[di] = np.sort(ex[n].astype(np.int64))
    include = None
    if args.daisy_include:
        inc = np.load(args.daisy_include)
        include = {di: np.sort(inc[n].astype(np.int64)) for di, n in enumerate(pool.names) if n in inc.files}
    goldfish = None
    if args.goldfish_loss:
        from megatron.core.datasets.goldfish import GOLDFISH_TOKEN_ID
        from megatron.training import get_tokenizer
        meta = getattr(args, "tokenizer_extra_metadata", None)
        goldfish = {"k": args.goldfish_k, "h": args.goldfish_h, "token_id": GOLDFISH_TOKEN_ID,
                    "exemption_ids": tuple(meta.special_tokens.full_ids) if meta is not None else None,
                    "vocab_size": int(get_tokenizer().vocab_size)}

    def make_stream(rank, world):
        docs = DocStream(pool, rank, world, seed=args.daisy_stream_seed, open_chunks=args.daisy_open_chunks,
                         exclude=exclude, prefetch=args.daisy_prefetch_chunks, include=include)
        if include is not None:
            print_rank_0(f"[daisy] include {args.daisy_include}: {sum(len(v) for v in include.values())} documents in "
                         f"{len(include)} datasets; the stream reads {len(docs.chunk_ids)} of {len(pool.chunks)} chunks")
        return SelectingStream(docs, args.micro_batch_size, args.seq_length, args.daisy_select_mult,
                               args.daisy_stream_seed, rank, mask_token_ids=args.mask_loss_token_ids or (),
                               goldfish=goldfish)

    if streams == dp_world:
        stream = make_stream(dp_rank, dp_world)
    else:
        if args.rampup_batch_size or args.global_batch_size % args.micro_batch_size:
            raise ValueError("DAiSY resize requires fixed GBS divisible by MBS")
        stream = ResizedStream(make_stream, streams, dp_world, dp_rank,
                               args.global_batch_size // args.micro_batch_size)
        print_rank_0(f"[daisy] mapping {streams} saved streams onto {dp_world} DP ranks, "
                     f"{stream.per_rank} microbatches per rank")
    ctl = DaisyController(args, stream, len(pool.names), pool.names)
    set_controller(ctl)
    if args.iteration > 0 and args.load:
        ctl.load(args.load, args.iteration)
        print_rank_0(f"[daisy] resumed stream / scorer state at iteration {args.iteration}")
    print_rank_0(f"[daisy] pool: {len(pool.names)} datasets, {len(pool.chunks)} chunks; lambda={args.daisy_select_mult} "
                 f"learn={args.daisy_learn}; excluded rows: {sum(len(v) for v in exclude.values())}")
    return stream, None, None


class _Tap:
    """Iterator wrapper: remembers the raw micro-batch dict (with the daisy_* fields Megatron's reader drops)."""

    def __init__(self, it):
        self.it, self.last = it, None

    def __iter__(self):
        return self

    def __next__(self):
        self.last = next(self.it)
        return self.last


def forward_step(data_iterator, model, return_schedule_plan=False):
    assert not return_schedule_plan
    ctl = get_controller()
    tap = _Tap(data_iterator)
    tokens, labels, loss_mask, attention_mask, position_ids, padding_mask, psp = pg.get_batch(tap, None)
    ctl.on_microbatch(tap.last, loss_mask)
    try:
        output_tensor = model(tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask,
                              padding_mask=padding_mask, packed_seq_params=psp)
    finally:
        ctl.after_forward()
    return output_tensor, partial(pg.loss_func, loss_mask, model=model)


_orig_train_step = mtraining.train_step
_orig_save_checkpoint = mtraining.save_checkpoint


def train_step(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler, config,
               forward_backward_func, iteration=None):
    from megatron.core.num_microbatches_calculator import get_num_microbatches
    ctl = get_controller()
    if not ctl.ready:
        ctl.setup(model, optimizer)
    ctl.before_step(iteration, lambda it: pg.get_batch(it, None))
    out = _orig_train_step(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler, config,
                           forward_backward_func, iteration=iteration)
    nmb = get_num_microbatches()
    if len(ctl.micro) > nmb:                     # a rerun of the step: keep the final attempt's micro-batches
        ctl.micro = ctl.micro[-nmb:]
    ctl.after_step(iteration, nmb)
    return out


def save_checkpoint(iteration, *a, **kw):
    out = _orig_save_checkpoint(iteration, *a, **kw)
    ctl = get_controller()
    if ctl is not None:
        ctl.save(get_args().save, iteration)
    return out


def main():
    mtraining.train_step = train_step
    mtraining.save_checkpoint = save_checkpoint
    daisy_datasets_provider.is_distributed = True
    pretrain(
        daisy_datasets_provider,
        partial(model_provider, gpt_builder),
        ModelType.encoder_or_decoder,
        forward_step,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
        extra_args_provider=add_daisy_args,
        get_embedding_ranks=pg.get_embedding_ranks,
    )


if __name__ == "__main__":
    main()
