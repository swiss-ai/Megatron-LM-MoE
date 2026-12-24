# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain and SFT GPT."""

# Capture the true program start time BEFORE any heavy imports.
import time
_PROGRAM_START_TIME = time.time()

import json

# Suppress warnings on all ranks but rank 0.
import os
import warnings
rank = int(os.environ.get('RANK', 0))
if rank != 0:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

from functools import partial
from typing import List, Optional, Tuple

import torch

from gpt_builders import gpt_builder
from megatron.core import parallel_state
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.dataset_loss_groups import (
    DATASET_LOSS_GROUPS_REPORT_KEY,
    get_parsed_dataset_loss_groups,
    pack_dataset_group_losses,
)
from megatron.core.doc_aware_cp import get_doc_aware_batch_on_this_cp_rank
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig, MockGPTDataset
from megatron.core.enums import ModelType
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.models.gpt import GPTModel
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.utils import (
    flatten_batch_for_packed_sequences,
    get_attr_wrapped_model,
    get_thd_batch_on_this_cp_rank,
    pad_thd_batch_for_cp,
    get_batch_on_this_hybrid_cp_rank,
    StragglerDetector,
)
from megatron.training import (
    get_args,
    get_timers,
    get_tokenizer,
    inprocess_restart,
    pretrain,
    print_rank_0,
    set_startup_timestamps,
)
from megatron.training.datasets.sft_dataset import SFTDataset
from megatron.training.datasets.apertus_sft_dataset import ApertusSFTDataset
from megatron.core.transformer.multi_token_prediction import mtp_on_this_rank, get_mtp_ranks
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.datasets.fim_dataset import GPTFIMDataset, GPTFIMDatasetConfig
from megatron.training.utils import (
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
    get_blend_and_blend_per_split,
    is_first_or_last_pipeline_stage,
)
from model_provider import model_provider

try:
    from megatron.post_training.arguments import add_modelopt_args
    from megatron.post_training.loss_func import loss_func as loss_func_modelopt

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

stimer = StragglerDetector()


def get_batch(data_iterator, vp_stage: Optional[int] = None):
    """Generate a batch.

    Returns tokens, labels, loss weights, attention mask, position IDs, physical
    padding mask, packed sequence parameters, and optional assistant-target mask.

    Packed sequence support (``--sft``, ``--ap-sft``, or ``--dataloader-inter-document-masking``):
        When any is set, the dataset emits THD-format batches where multiple
        sequences (SFT) or documents (inter-document masking) are concatenated into
        a single flat token tensor. The batch includes ``cu_seqlens`` (cumulative
        sequence lengths, shape ``[1, S+1]``) and ``max_seqlen`` (shape ``[1]``) that
        describe the individual sequence/document boundaries -- computed by the
        dataset itself (see GPTDatasetConfig.inter_document_masking in
        megatron/core/datasets/gpt_dataset.py), not recovered downstream here.

        This function validates and squeezes those fields:
          - ``cu_seqlens``:  asserted to have shape ``[1, S+1]`` (micro-batch
            size must be 1 for packing after flatten_batch_for_packed_sequences),
            then squeezed to ``[S+1]``.
          - ``max_seqlen``:  asserted to be 1-D; kept as a tensor and passed
            to ``get_thd_batch_on_this_cp_rank`` which performs the final
            scalar conversion internally.

        Pipeline stage handling:
          - First/last PP stages: fetch the full batch (tokens + labels) and
            route through ``get_thd_batch_on_this_cp_rank`` to produce a
            ``PackedSeqParams`` object that carries ``cu_seqlens`` and
            ``max_seqlen`` to the attention kernel.
          - Middle PP stages also fetch BFD metadata (with ``--ap-sft``, the
            padding mask itself) so their MoE routers can mask padding.
          - With context parallelism, every document is first padded to the
            divisibility the per-document zigzag partition needs.
          - MTP ranks (``mtp_on_this_rank``) also receive the full batch,
            regardless of pipeline stage.
    """
    args = get_args()
    config = core_transformer_config_from_args(args)
    has_cu_seqlens = args.sft or args.ap_sft or args.dataloader_inter_document_masking
    is_mtp = mtp_on_this_rank(config, ignore_virtual=False, vp_stage=vp_stage)
    is_first_last = is_first_or_last_pipeline_stage(vp_stage)

    is_packed_sequence = has_cu_seqlens
    has_bfd_padding = args.pretraining_packing_strategy == "bfd"
    if not is_first_last and not is_packed_sequence and not is_mtp and not has_bfd_padding:
        return None, None, None, None, None, None, None, None, None

    track_dataset_id = False
    if getattr(args, 'log_dataset_loss_groups', None) and torch.is_grad_enabled():
        track_dataset_id = (
            args.pipeline_model_parallel_size == 1
            or parallel_state.is_pipeline_last_stage(
                ignore_virtual=(vp_stage is None), vp_stage=vp_stage
            )
        )

    # get batches based on the TP rank you are on
    batch = get_batch_on_this_tp_rank(
        data_iterator,
        mtp_on_this_rank=is_mtp,
        track_dataset_id=track_dataset_id,
    )
    dataset_id = batch.pop('dataset_id', None)
    if dataset_id is not None and batch.get('loss_mask') is not None:
        if dataset_id.dim() == 1 and batch['loss_mask'].dim() == 2:
            dataset_id = dataset_id.unsqueeze(1).expand_as(batch['loss_mask']).contiguous()
        batch['dataset_id'] = dataset_id
    batch = flatten_batch_for_packed_sequences(batch)

    cu_seqlens = batch.pop('cu_seqlens', None)
    cu_seqlens_padded = batch.pop('cu_seqlens_padded', None)
    max_seqlen = batch.pop('max_seqlen', None)
    local_cp_size = batch.pop('local_cp_size', None)
    if local_cp_size is not None:
        local_cp_size = int(local_cp_size.item())

    if cu_seqlens is not None:
        assert (
            cu_seqlens.dim() == 2 and cu_seqlens.shape[0] == 1
        ), "cu_seqlens must be (1, N) after flatten_batch_for_packed_sequences"
        cu_seqlens = cu_seqlens[0]
        assert max_seqlen.dim() == 1
        cp_size = parallel_state.get_context_parallel_world_size()
        if (args.ap_sft or args.sft) and cp_size > 1:
            # Both SFT datasets align each conversation for fixed context parallelism.
            cu_seqlens_padded = cu_seqlens
        if args.cp_doc_aware and cp_size > 1:
            # Short documents whole on one CP rank, long ones split (megatron/core/doc_aware_cp.py).
            batch, packed_seq_params = get_doc_aware_batch_on_this_cp_rank(
                batch,
                cu_seqlens,
                cp_size,
                parallel_state.get_context_parallel_rank(),
                sp_size=args.tensor_model_parallel_size if args.sequence_parallel else 1,
                local_multiple=16 if args.fp8 else 1,
                max_local_len=args.cp_doc_aware_max_local_len,
                max_padding=args.cp_doc_aware_max_padding,
            )
            return _batch_outputs(batch, packed_seq_params)
        if args.dataloader_inter_document_masking and cp_size > 1:
            batch, cu_seqlens, max_seqlen = pad_thd_batch_for_cp(
                batch,
                cu_seqlens,
                cp_size,
                sp_size=args.tensor_model_parallel_size if args.sequence_parallel else 1,
                local_multiple=16 if args.fp8 else 1,
            )
            cu_seqlens_padded = cu_seqlens

    # For middle pipeline stages with packed sequences, only cu_seqlens and
    # max_seqlen plus any MoE padding mask are needed; skip the full batch.
    # Without CP this is main's path; with CP the stages need the padded layout below.
    if (
        not is_first_last
        and is_packed_sequence
        and parallel_state.get_context_parallel_world_size() == 1
    ):
        return _batch_outputs({'padding_mask': batch.get('padding_mask')}, PackedSeqParams(
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=int(max_seqlen[0].item()),
            max_seqlen_kv=int(max_seqlen[0].item()),
            qkv_format='thd',
        ))

    if cu_seqlens is None and local_cp_size is None:
        # slice batch along sequence dimension for context parallelism
        batch = get_batch_on_this_cp_rank(batch)  # The implementation of this function is in MCore
        packed_seq_params = None
    elif local_cp_size is None:  # Packed THD format
        batch, packed_seq_params = get_thd_batch_on_this_cp_rank(batch, cu_seqlens, cu_seqlens_padded, max_seqlen)
    else: # Hybrid CP format
        batch, packed_seq_params = get_batch_on_this_hybrid_cp_rank(batch, local_cp_size)

    return _batch_outputs(batch, packed_seq_params)


def _batch_outputs(batch, packed_seq_params):
    """Order a processed batch as get_batch returns it."""
    return (
        batch.get('tokens'), batch.get('labels'), batch.get('loss_mask'),
        batch.get('attention_mask'), batch.get('position_ids'), batch.get('padding_mask'),
        packed_seq_params, batch.get('assistant_mask'), batch.get('dataset_id'),
    )


# define spiky loss as a loss that's 10x the max loss observed
SPIKY_LOSS_FACTOR = 10


def loss_func(
    loss_mask: torch.Tensor, output_tensor: torch.Tensor, model: Optional[GPTModel] = None,
    assistant_mask: Optional[torch.Tensor] = None, dataset_id: Optional[torch.Tensor] = None,
):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses
        model (GPTModel, optional): The model (can be wrapped)
        assistant_mask: Output-target membership, independent of training weights.
        dataset_id: Optional per-token training dataset index for group loss logging.

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across
            the data parallel ranks
    """
    args = get_args()

    if has_nvidia_modelopt and getattr(args, 'modelopt_enabled', False):  # [ModelOpt]
        loss, num_tokens, report = loss_func_modelopt(loss_mask, output_tensor, model=model)
    else:
        loss_mask = loss_mask.view(-1).float()
        output_z_loss = None
        if getattr(args, "output_z_loss_coeff", 0.0) and output_tensor.ndim == 3:
            output_tensor, output_z_loss = output_tensor.unbind(dim=-1)
        losses = output_tensor.reshape(-1).float()
        weighted_losses = losses * loss_mask
        lm_loss = torch.sum(weighted_losses)
        loss = lm_loss

        if args.ap_sft:
            num_tokens = (loss_mask > 0).sum().detach().to(torch.int)
        else:
            num_tokens = loss_mask.sum().clone().detach().to(torch.int)
        report = {'lm loss': torch.stack((lm_loss.detach(), num_tokens))}
        if output_z_loss is not None:
            penalty = torch.sum(output_z_loss.reshape(-1).float() * loss_mask)
            loss = lm_loss + penalty
            report['output z loss'] = torch.stack((penalty.detach(), num_tokens))
        if args.context_parallel_size > 1 and not args.calculate_per_token_loss:
            # Normalize by the microbatch's token count over all CP ranks: packed
            # documents and padding do not split the valid tokens evenly. The data
            # parallel reduction averages gradients over CP ranks, hence the rescale.
            torch.distributed.all_reduce(num_tokens, group=parallel_state.get_context_parallel_group())
            loss = loss * args.context_parallel_size
        if assistant_mask is not None:
            with torch.no_grad():
                assistant_mask = assistant_mask.view(-1).bool()
                assistant_sum = torch.where(assistant_mask, losses.detach(), 0).sum()
                assistant_count = assistant_mask.sum()
                report['assistant_loss'] = torch.stack([assistant_sum, assistant_count])
        if (
            getattr(args, 'log_dataset_loss_groups', None)
            and dataset_id is not None
            and torch.is_grad_enabled()
        ):
            dataset_loss_groups = get_parsed_dataset_loss_groups(args)
            if dataset_loss_groups:
                report[DATASET_LOSS_GROUPS_REPORT_KEY] = pack_dataset_group_losses(
                    weighted_losses,
                    lm_loss.detach(),
                    num_tokens,
                    dataset_id,
                    dataset_loss_groups,
                    calculate_per_token_loss=args.calculate_per_token_loss,
                    cp_size=args.context_parallel_size,
                )

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=True,
        )
    # Check for spiky loss
    if args.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=False,
        )

    return loss, num_tokens, report


def forward_step(data_iterator, model: GPTModel, return_schedule_plan: bool = False):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (GPTModel): The GPT Model
        return_schedule_plan (bool): Whether to return the schedule plan instead of the output tensor
    """
    args = get_args()
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    global stimer
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        (
            tokens, labels, loss_mask, attention_mask, position_ids, padding_mask,
            packed_seq_params, assistant_mask, dataset_id,
        ) = get_batch(data_iterator, vp_stage)
    timers('batch-generator').stop()

    with stimer:
        if args.use_legacy_models:
            output_tensor = model(tokens, position_ids, attention_mask, labels=labels)
        else:
            if return_schedule_plan:
                assert args.overlap_moe_expert_parallel_comm, \
                    "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
                schedule_plan = model.build_schedule_plan(
                    tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask,
                    padding_mask=padding_mask,
                    packed_seq_params=packed_seq_params,
                )
                return schedule_plan, partial(
                    loss_func, loss_mask, model=model, assistant_mask=assistant_mask,
                    dataset_id=dataset_id,
                )
            else:
                output_tensor = model(
                    tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask,
                    padding_mask=padding_mask, packed_seq_params=packed_seq_params
                )

    # [ModelOpt]: model is needed to access ModelOpt distillation losses
    return output_tensor, partial(
        loss_func, loss_mask, model=model, assistant_mask=assistant_mask, dataset_id=dataset_id
    )


def is_dataset_built_on_rank(vp_stage=None, is_packed_sequence=False):
    args = get_args()
    config = core_transformer_config_from_args(args)
    if parallel_state.get_tensor_model_parallel_rank() != 0:
        return False
    elif is_packed_sequence or args.pretraining_packing_strategy == "bfd":
        # All PP stages run MoE routers and therefore need BFD's compact
        # valid-token count. Only TP rank zero builds the local dataset.
        return True
    return (
        is_first_or_last_pipeline_stage(vp_stage)
        or mtp_on_this_rank(config, ignore_virtual=False, vp_stage=vp_stage)
    )


def core_gpt_dataset_config_from_args(args):
    # Use the same tokenizer instance from which set_global_variables extracted
    # tokenizer_extra_metadata; rebuilding here can diverge for stateful/custom tokenizers.
    tokenizer = get_tokenizer()

    # Sometimes --data-path is too long, instead we parse it from a file.
    blend: Optional[Tuple[List[str], Optional[List[float]]]]
    blend_per_split: Optional[List[Optional[Tuple[List[str], Optional[List[float]]]]]]
    blend, blend_per_split = get_blend_and_blend_per_split(args)

    sequences_per_dataset = None
    if args.per_dataset_sequences_path is not None:
        with open(args.per_dataset_sequences_path, "r") as f:
            sequences_per_dataset = json.load(f)

    data_args = {
        "random_seed": args.seed,
        "sequence_length": args.seq_length,
        "blend": blend,
        "blend_per_split": blend_per_split,
        "split": args.split,
        "multiple_validation_sets": args.multiple_validation_sets,
        "full_validation": args.full_validation,
        "num_dataset_builder_threads": args.num_dataset_builder_threads,
        "path_to_cache": args.data_cache_path,
        "mmap_bin_files": args.mmap_bin_files,
        "tokenizer": tokenizer,
        "reset_position_ids": args.reset_position_ids,
        "reset_attention_mask": args.reset_attention_mask,
        "eod_mask_loss": args.eod_mask_loss,
        "loss_mask_token_ids": tuple(args.mask_loss_token_ids) if args.mask_loss_token_ids else None,
        "create_attention_mask": args.create_attention_mask_in_dataloader,
        "object_storage_cache_path": args.object_storage_cache_path,
        "mid_level_dataset_surplus": args.mid_level_dataset_surplus,
        "allow_ambiguous_pad_tokens": args.allow_ambiguous_pad_tokens,
        "fast_cache_load": args.dataloader_fast_cache_load,
        "sequences_per_dataset": sequences_per_dataset,
        "defer_npy_index_mmap": args.dataloader_defer_npy_index_mmap,
        "context_parallel_size": args.context_parallel_size,
        "data_parallel_size": args.data_parallel_size,
        "sequence_parallel_size": args.tensor_model_parallel_size*args.sequence_parallel,
        "hybrid_context_parallel": args.hybrid_context_parallel,
        "pretraining_packing_strategy": args.pretraining_packing_strategy,
        "max_docs_per_bin": args.max_docs_per_bin,
        "sft_pack_samples": args.ap_sft_pack_samples,
        "sft_packing_strategy": args.ap_sft_packing_strategy,
        "max_docs_per_bin_sft": args.max_docs_per_bin_sft,
        "sft_loss_mask": args.ap_sft_loss_mask,
        "sft_report_assistant_loss": args.ap_sft_report_assistant_loss,
        "inter_document_masking": args.dataloader_inter_document_masking,
        "goldfish_loss": args.goldfish_loss,
        "goldfish_k": args.goldfish_k,
        "goldfish_h": args.goldfish_h,
        # Special-token ids extracted from the tokenizer in set_global_variables; the
        # dataset derives the Goldfish exemption set from them.
        "tokenizer_extra_metadata": getattr(args, "tokenizer_extra_metadata", None),
    }
    assert not (args.goldfish_loss and args.sft), (
        "--goldfish-loss is not supported with --sft: SFTDataset builds its own loss "
        "mask and would silently skip goldfish dropping."
    )

    # add FIM args to the config
    if args.fim_data:
        extra_tokens = {
            "prefix": args.fim_prefix_token,
            "middle": args.fim_middle_token,
            "suffix": args.fim_suffix_token,
            "pad": args.fim_pad_token,
            "eod": args.fim_eod_token,
        }
        data_args.update(
            {
                "fim_rate": args.fim_rate,
                "fim_spm_rate": args.fim_spm_rate,
                "fim_extra_tokens": extra_tokens,
                "fim_split_sample": args.fim_split_sample,
                "fim_fragment_rate": args.fim_fragment_rate,
                "fim_no_prefix": args.fim_no_prefix,
            }
        )
        return GPTFIMDatasetConfig(**data_args)

    return GPTDatasetConfig(**data_args)


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train test and validation datasets.

    Args:
        train_val_test_num_samples : A list containing the number of samples in train test and validation.
    """
    args = get_args()

    config = core_gpt_dataset_config_from_args(args)

    if args.exit_on_tranche_end or args.ap_sft_epochs is not None:
        train_blend = config.blend or (
            config.blend_per_split[0] if config.blend_per_split else None
        )
        if train_blend is None or train_blend[1] is not None:
            option = '--exit-on-tranche-end' if args.exit_on_tranche_end else '--ap-sft-epochs'
            raise ValueError(f'{option} requires an unweighted training data blend')

    if args.ap_sft_epochs is not None:
        # Build only the requested splits instead of empty blends.
        if config.blend:
            config.split_matrix = [
                None if size == 0 else interval
                for size, interval in zip(train_val_test_num_samples, config.split_matrix)
            ]
        else:
            config.blend_per_split = [
                None if size == 0 else blend
                for size, blend in zip(train_val_test_num_samples, config.blend_per_split)
            ]

    is_packed_sequence = False
    if args.ap_sft:
        dataset_type = ApertusSFTDataset
        is_packed_sequence = True
    elif args.sft:
        dataset_type = SFTDataset
        is_packed_sequence = True  # SFT always uses packed sequence
    else:
        if args.mock_data:
            dataset_type = MockGPTDataset
        elif args.fim_data:
            dataset_type = GPTFIMDataset
        else:
            dataset_type = GPTDataset
        is_packed_sequence = args.dataloader_inter_document_masking

    print_rank_0("> building train, validation, and test datasets for GPT ...")

    is_dataset_built = partial(is_dataset_built_on_rank, vp_stage=vp_stage, is_packed_sequence=is_packed_sequence)
    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type, train_val_test_num_samples, is_dataset_built, config
    ).build()

    print_rank_0("> finished creating GPT datasets ...")

    return train_ds, valid_ds, test_ds


def get_embedding_ranks(pp_ranks: List[int]):
    """Get the embedding ranks."""
    embedding_ranks = [pp_ranks[0]]
    if len(pp_ranks) > 1:
        args = get_args()
        if not args.untie_embeddings_and_output_weights:
            embedding_ranks.append(pp_ranks[-1])
        config = core_transformer_config_from_args(args)
        mtp_ranks = get_mtp_ranks(pp_ranks, config)
        embedding_ranks.extend(mtp_ranks)
    embedding_ranks = list(set(embedding_ranks))
    embedding_ranks = sorted(embedding_ranks)
    return embedding_ranks


if __name__ == "__main__":
    # Timestamp right after entering __main__ block (after all imports/library setup)
    _MAIN_ENTRY_TIME = time.time()

    # Register startup timestamps for timing report in pretrain()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_MAIN_ENTRY_TIME)

    # Temporary for transition to core datasets
    train_valid_test_datasets_provider.is_distributed = True

    # Optionally enable inprocess restart on pretrain
    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    pretrain(
        train_valid_test_datasets_provider,
        partial(model_provider, gpt_builder),
        ModelType.encoder_or_decoder,
        forward_step,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
        extra_args_provider=add_modelopt_args if has_nvidia_modelopt else None,
        store=store,
        get_embedding_ranks=get_embedding_ranks,
    )
