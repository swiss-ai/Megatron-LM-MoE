"""Experiment diagnostic: per-rank MoE routing counts, written when MOE_ROUTE_DUMP_DIR is set.

Each rank appends one JSON line per MoE layer call to <dir>/rank<rank>.jsonl, for the first
MOE_ROUTE_DUMP_CALLS calls of each layer (default 16). "route" lines count this rank's token
routes per expert, split into real and padding tokens; "received" lines hold the tokens each
local expert received after dispatch. Every record synchronizes the GPU.
"""

import json
import os

import torch

from megatron.core import parallel_state

_DIR = os.environ.get("MOE_ROUTE_DUMP_DIR")
_MAX_CALLS = int(os.environ.get("MOE_ROUTE_DUMP_CALLS", "16"))
_calls = {}


def enabled() -> bool:
    return bool(_DIR)


def _write(kind, layer, record):
    key = (kind, layer)
    call = _calls.get(key, 0)
    if call >= _MAX_CALLS:
        return
    _calls[key] = call + 1
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    record.update(
        kind=kind,
        layer=layer,
        call=call,
        rank=rank,
        ep_rank=parallel_state.get_expert_model_parallel_rank(),
        ep_size=parallel_state.get_expert_model_parallel_world_size(),
    )
    os.makedirs(_DIR, exist_ok=True)
    with open(os.path.join(_DIR, f"rank{rank}.jsonl"), "a") as handle:
        handle.write(json.dumps(record) + "\n")


@torch.no_grad()
def record_routes(layer, routing_map, padding_mask):
    """routing_map: multihot [tokens, experts]; padding_mask: batch-first [b, s] or None."""
    assert routing_map.dtype == torch.bool, "route dump expects a multihot routing map"
    routes = routing_map.reshape(routing_map.shape[0], -1)
    if padding_mask is None:
        padding = torch.zeros(routes.shape[0], dtype=torch.bool, device=routes.device)
    else:
        padding = padding_mask.transpose(0, 1).reshape(-1).to(routes.device)
    _write(
        "route",
        layer,
        {
            "real_tokens": int((~padding).sum()),
            "padding_tokens": int(padding.sum()),
            "real": routes[~padding].sum(0).tolist(),
            "padding": routes[padding].sum(0).tolist(),
        },
    )


@torch.no_grad()
def record_received(layer, tokens_per_expert, dispatched_tokens):
    _write(
        "received",
        layer,
        {
            "tokens_per_expert": torch.as_tensor(tokens_per_expert).reshape(-1).tolist(),
            "dispatched_rows": int(dispatched_tokens),
        },
    )
