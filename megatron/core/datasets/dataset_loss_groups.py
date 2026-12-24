# Copyright (c) 2026, ETH Zurich / Swiss AI Initiative.

"""Custom dataset-group training loss tracking (raw sum and gradient-normalized).

Tracks language-model cross-entropy loss per user-defined dataset group versus
the full global batch during training (excluding auxiliary terms such as
output z-loss, MoE router auxiliary/z-loss, and MTP loss).
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

DATASET_LOSS_GROUPS_REPORT_KEY = "__dataset_loss_groups__"


def _parse_index_spec(spec: str) -> List[int]:
    """Parse comma-separated non-negative indices and inclusive ranges (e.g. '0,2-4')."""
    if not spec:
        raise ValueError("dataset index list cannot be empty")
    indices: List[int] = []
    seen = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"empty dataset index entry in '{spec}'")
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                raise ValueError(
                    f"invalid dataset index range '{part}' "
                    "(expected 'start-end' of non-negative ints)"
                )
            start, end = int(bounds[0]), int(bounds[1])
            if start > end:
                raise ValueError(f"invalid dataset index range '{part}': start > end")
            values = range(start, end + 1)
        else:
            if not part.isdigit():
                raise ValueError(f"invalid dataset index '{part}' (expected non-negative integer)")
            values = (int(part),)
        for idx in values:
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
    return indices


def _compress_id_ranges(ids: Sequence[int]) -> List[Tuple[int, int]]:
    """Compress integer IDs into sorted, disjoint inclusive ``(lo, hi)`` ranges."""
    sorted_ids = sorted(set(ids))
    ranges: List[Tuple[int, int]] = []
    lo = hi = sorted_ids[0]
    for idx in sorted_ids[1:]:
        if idx == hi + 1:
            hi = idx
        else:
            ranges.append((lo, hi))
            lo = hi = idx
    ranges.append((lo, hi))
    return ranges


def parse_dataset_loss_groups(
    specs: Sequence[str], num_datasets: Optional[int] = None
) -> List[Tuple[str, Tuple[int, ...]]]:
    """Parse and validate '--log-dataset-loss-groups' entries.

    Each entry has the form ``name=id1,id2,...`` where IDs are 0-based dataset
    indices in the training blend (inclusive ranges like ``0-3`` are allowed).
    """
    if isinstance(specs, str):
        raise ValueError(
            "--log-dataset-loss-groups expects a sequence of 'name=ids' strings, not a bare string"
        )
    if not specs:
        raise ValueError("--log-dataset-loss-groups requires at least one 'name=ids' specification")

    groups: List[Tuple[str, Tuple[int, ...]]] = []
    seen_names = set()
    for raw_spec in specs:
        if "=" not in raw_spec:
            raise ValueError(
                f"invalid --log-dataset-loss-groups entry '{raw_spec}': "
                f"expected 'name=id1,id2,...' (e.g. 'pretrain=0,1' or 'sft=2-4')"
            )
        name, idx_spec = raw_spec.split("=", 1)
        name = name.strip()
        if not name or any(ch.isspace() for ch in name) or "/" in name:
            raise ValueError(
                f"invalid dataset loss group name '{name}': "
                "must be non-empty without whitespace or '/'"
            )
        if name == "full":
            raise ValueError("dataset loss group name 'full' is reserved")
        if name in seen_names:
            raise ValueError(f"duplicate dataset loss group name '{name}'")
        seen_names.add(name)

        indices = _parse_index_spec(idx_spec.strip())
        if num_datasets is not None:
            for idx in indices:
                if idx < 0 or idx >= num_datasets:
                    raise ValueError(
                        f"dataset index {idx} in group '{name}' is out of range for "
                        f"{num_datasets} training dataset(s)"
                    )
        groups.append((name, tuple(indices)))
    return groups


def get_parsed_dataset_loss_groups(args) -> Optional[List[Tuple[str, Tuple[int, ...]]]]:
    """Return cached parsed dataset loss groups from args, or None if disabled."""
    parsed = getattr(args, "parsed_dataset_loss_groups", None)
    if parsed is not None:
        return parsed
    raw = getattr(args, "log_dataset_loss_groups", None)
    if not raw:
        return None
    parsed = parse_dataset_loss_groups(raw)
    args.parsed_dataset_loss_groups = parsed
    return parsed


def pack_dataset_group_losses(
    weighted_losses: torch.Tensor,
    loss_local: torch.Tensor,
    num_tokens: torch.Tensor,
    dataset_id: torch.Tensor,
    groups: Sequence[Tuple[str, Tuple[int, ...]]],
    calculate_per_token_loss: bool,
    cp_size: int = 1,
) -> torch.Tensor:
    """Pack per-microbatch raw and gradient-normalized LM loss stats per dataset group.

    Uses only pure device-side scalar ops (no pageable H2D copies, no boolean
    indexing) so it is safe under CUDA graph capture and adds no stream syncs.

    Args:
        weighted_losses: 1-D float tensor of ``losses * loss_mask`` on this CP shard.
        loss_local: Scalar sum of ``weighted_losses`` BEFORE any non-PTL CP rescaling.
        num_tokens: Token count tensor. When ``calculate_per_token_loss`` is True, this
            must be the local CP shard's count; when False, it must be the full
            microbatch's count across all CP ranks (i.e. post CP all-reduce).
        dataset_id: Per-token integer tensor of training dataset IDs aligned with
            ``weighted_losses``.
        groups: Sequence of ``(group_name, (dataset_idx, ...))``.
        calculate_per_token_loss: Whether per-token loss normalization is active.
        cp_size: Context parallel world size.

    Returns:
        1-D detached float32 tensor of length ``2 * (len(groups) + 1) + 1`` ordered as:
        ``[raw_all, *raw_groups, grad_num_all, *grad_num_groups, grad_denom]``.
    """
    weighted_losses = weighted_losses.detach().view(-1).float()
    flat_dataset_id = dataset_id.reshape(-1)
    assert weighted_losses.numel() == flat_dataset_id.numel(), (
        f"dataset_id length ({flat_dataset_id.numel()}) does not match "
        f"loss length ({weighted_losses.numel()})"
    )

    raw_all = loss_local.detach().float().reshape(())
    raw_groups = []
    for _, ids in groups:
        ranges = _compress_id_ranges(ids)
        mask = None
        for lo, hi in ranges:
            part = (
                (flat_dataset_id == lo)
                if lo == hi
                else ((flat_dataset_id >= lo) & (flat_dataset_id <= hi))
            )
            mask = part if mask is None else (mask | part)
        raw_groups.append(torch.where(mask, weighted_losses, 0.0).sum())

    if calculate_per_token_loss:
        grad_num_all = raw_all
        grad_num_groups = raw_groups
        grad_denom = num_tokens.detach().float().reshape(())
    else:
        mb_denom = num_tokens.detach().clamp(min=1).float().reshape(())
        grad_num_all = raw_all / mb_denom
        grad_num_groups = [g / mb_denom for g in raw_groups]
        grad_denom = torch.full(
            (), 1.0 / max(1, cp_size), dtype=torch.float32, device=weighted_losses.device
        )

    return torch.stack([raw_all, *raw_groups, grad_num_all, *grad_num_groups, grad_denom])


def _safe_share(num: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    """Compute ``num / denom`` safely for all positive values while propagating NaN."""
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    ratio = torch.where(denom > 0, num / safe_denom, torch.zeros_like(denom))
    return torch.where(torch.isnan(denom) | torch.isnan(num), denom + num, ratio)


def reduce_dataset_group_losses(
    packed_microbatches: Sequence[torch.Tensor],
    groups: Sequence[Tuple[str, Tuple[int, ...]]],
    dp_cp_group=None,
) -> Dict[str, torch.Tensor]:
    """Sum packed microbatch stats across microbatches and DPxCP ranks, then unpack metrics."""
    packed = torch.vstack([t.view(-1) for t in packed_microbatches]).sum(dim=0)
    if dp_cp_group is not None:
        torch.distributed.all_reduce(packed, group=dp_cp_group)

    num_groups = len(groups)
    raw_all = packed[0]
    raw_groups = packed[1 : num_groups + 1]
    grad_num_all = packed[num_groups + 1]
    grad_num_groups = packed[num_groups + 2 : 2 * num_groups + 2]
    grad_denom = packed[2 * num_groups + 2].clamp_min(1.0)

    grad_all = grad_num_all / grad_denom
    grad_groups = grad_num_groups / grad_denom

    metrics: Dict[str, torch.Tensor] = {
        "dataset-loss/full/raw-sum": raw_all,
        "dataset-loss/full/grad-loss": grad_all,
    }
    for i, (name, _) in enumerate(groups):
        metrics[f"dataset-loss/{name}/raw-sum"] = raw_groups[i]
        metrics[f"dataset-loss/{name}/raw-share"] = _safe_share(raw_groups[i], raw_all)
        metrics[f"dataset-loss/{name}/grad-loss"] = grad_groups[i]
        metrics[f"dataset-loss/{name}/grad-share"] = _safe_share(grad_groups[i], grad_all)
    return metrics


def format_dataset_loss_interval_shares(
    total_loss_dict: Dict[str, torch.Tensor]
) -> Dict[str, float]:
    """Compute exact interval raw-share and grad-share ratios from accumulated totals.

    Used by stdout logging over ``log_interval > 1`` so printed shares equal the
    ratio of interval sums rather than the unweighted mean of per-step ratios.
    """
    if "dataset-loss/full/raw-sum" not in total_loss_dict:
        return {}
    full_raw = total_loss_dict["dataset-loss/full/raw-sum"].item()
    full_grad = total_loss_dict["dataset-loss/full/grad-loss"].item()
    shares: Dict[str, float] = {}
    for key in total_loss_dict:
        if not key.startswith("dataset-loss/"):
            continue
        if key.endswith("/raw-share"):
            num = total_loss_dict[key[: -len("raw-share")] + "raw-sum"].item()
            if math.isnan(full_raw) or math.isnan(num):
                shares[key] = float("nan")
            else:
                shares[key] = num / full_raw if full_raw > 0.0 else 0.0
        elif key.endswith("/grad-share"):
            num = total_loss_dict[key[: -len("grad-share")] + "grad-loss"].item()
            if math.isnan(full_grad) or math.isnan(num):
                shares[key] = float("nan")
            else:
                shares[key] = num / full_grad if full_grad > 0.0 else 0.0
    return shares
