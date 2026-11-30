"""--moe-dispatch-exclude-padding: padding leaves the DeepEP dispatch, real tokens are unchanged."""

import os
from functools import partialmethod

import pytest
import torch

from megatron.core.transformer.moe import fused_a2a
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.moe.test_token_dispatcher import (
    MoEModelTestContainer,
    is_deep_ep_available,
)

TOPK = 4


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"moe_token_dispatcher_type": "alltoall"}, "flex dispatcher"),
        ({"moe_router_load_balancing_type": "sinkhorn", "moe_aux_loss_coeff": 0.0}, "sinkhorn"),
        ({"mtp_num_layers": 1}, "multi-token prediction"),
    ],
)
def test_flag_rejects_unsupported_settings(overrides, message):
    settings = dict(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        num_moe_experts=8,
        moe_router_topk=2,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="deepep",
        moe_dispatch_exclude_padding=True,
    )
    with pytest.raises(ValueError, match=message):
        TransformerConfig(**{**settings, **overrides})


def _run(layer, hidden, padding_mask, grad):
    received = []
    forward = layer.experts.forward

    def counting_forward(tokens, tokens_per_expert, *args, **kwargs):
        received.append(int(torch.as_tensor(tokens_per_expert).sum()))
        return forward(tokens, tokens_per_expert, *args, **kwargs)

    layer.experts.forward = counting_forward
    hidden = hidden.clone().requires_grad_()
    output, _ = layer(hidden, padding_mask=padding_mask)
    (output * grad).sum().backward()
    layer.experts.forward = forward
    total = torch.tensor(sum(received), device="cuda")
    torch.distributed.all_reduce(total)
    return output.detach(), hidden.grad, {n: p.grad for n, p in layer.named_parameters()}, total


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not is_deep_ep_available(), reason="DeepEP is not available")
@pytest.mark.internal
@pytest.mark.timeout(300)
class TestDispatchExcludePadding:
    def setup_method(self, method):
        if os.environ.get("UCCL_EP_TRANSPORT") == "cxi":
            Utils.reinitialize_distributed()
        self.buffer_patch = pytest.MonkeyPatch()
        self.buffer_patch.setattr(
            fused_a2a.Buffer,
            "__init__",
            partialmethod(fused_a2a.Buffer.__init__, explicitly_destroy=True),
        )

    def teardown_method(self, method):
        try:
            if fused_a2a._buffer is not None:
                torch.cuda.synchronize()
                torch.distributed.barrier()
                fused_a2a._buffer.destroy()
                fused_a2a._buffer = None
        finally:
            try:
                Utils.destroy_model_parallel()
            finally:
                self.buffer_patch.undo()

    @pytest.mark.parametrize("ep_size", [8, 4])
    def test_real_tokens_match_and_padding_is_not_dispatched(self, ep_size):
        container = MoEModelTestContainer(
            tp_size=1,
            ep_size=ep_size,
            pp_size=1,
            num_moe_experts=16,
            moe_router_topk=TOPK,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="deepep",
            moe_grouped_gemm=False,
            hidden_size=1024,
            test_dtype=torch.bfloat16,
        )
        reference = container.moe_layer
        excluding = container.new_moe_layer(moe_dispatch_exclude_padding=True)
        excluding.load_state_dict(reference.state_dict())

        rank = torch.distributed.get_rank()
        seq, batch, hidden_size = 128, 2, reference.config.hidden_size
        generator = torch.Generator(device="cuda").manual_seed(1000 + rank)
        hidden = torch.randn(
            seq, batch, hidden_size, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        # Rank 0 holds only padding; the others are mostly padding, as in an empty SFT pack.
        lengths = [0, 0] if rank == 0 else [40 + rank, 100 - rank]
        positions = torch.arange(seq, device="cuda")
        padding_mask = torch.stack([positions >= n for n in lengths])  # [b, s]
        real = ~padding_mask.transpose(0, 1)  # [s, b]
        grad = torch.randn(
            hidden.shape, device="cuda", dtype=hidden.dtype, generator=generator
        ) * real.unsqueeze(-1)

        out_ref, dx_ref, grads_ref, received_ref = _run(reference, hidden, padding_mask, grad)
        out_exc, dx_exc, grads_exc, received_exc = _run(excluding, hidden, padding_mask, grad)

        real_tokens = torch.tensor(int(real.sum()), device="cuda")
        all_tokens = torch.tensor(real.numel(), device="cuda")
        torch.distributed.all_reduce(real_tokens)
        torch.distributed.all_reduce(all_tokens)
        assert received_ref == TOPK * all_tokens
        assert received_exc == TOPK * real_tokens

        # Without padding rows, expert GEMMs and the combine may pick other kernels or sum in
        # another order; allow bfloat16 rounding of the summed terms, not logic differences.
        torch.testing.assert_close(out_exc[real], out_ref[real], atol=2e-3, rtol=1.6e-2)
        assert torch.count_nonzero(out_exc[~real]) == 0
        torch.testing.assert_close(dx_exc, dx_ref, atol=1e-2, rtol=2e-2)
        for name, grad_ref in grads_ref.items():
            if grad_ref is None:
                assert grads_exc[name] is None, name
                continue
            torch.testing.assert_close(grads_exc[name], grad_ref, atol=1e-2, rtol=2e-2, msg=name)
