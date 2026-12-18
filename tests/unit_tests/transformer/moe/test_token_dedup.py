# Copyright (c) 2026, Zyphra Technologies Inc. All rights reserved.
"""Tests for the MoE token-to-destination dedup plan and kernels."""

import dataclasses

import pytest
import torch

from megatron.core.transformer.moe.token_dedup import (
    build_wire_recv_index,
    expand_token_dedup_received,
    pack_token_dedup_payload,
    permute_token_dedup_expert_output,
    reduce_token_dedup_expert_output,
    restore_token_dedup_output,
)
from megatron.core.transformer.moe.token_dispatcher import (
    MoEDeduplicatingAlltoAllTokenDispatcher,
    _compact_mask_indices,
    _token_destination_hit_map,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.moe.test_token_dispatcher import MoEModelTestContainer


def test_destination_hit_map_deduplicates_same_rank_experts():
    # Two experts per EP rank: {0, 1} -> rank 0 and {2, 3} -> rank 1.
    indices = torch.tensor(
        [
            [0, 1],  # one wire row to rank 0
            [0, 2],  # one wire row to each rank
            [3, 2],  # one wire row to rank 1
            [1, 1],  # repeated expert is still one wire row
        ],
        dtype=torch.long,
    )

    destinations, hits = _token_destination_hit_map(indices, num_local_experts=2, ep_size=2)

    assert torch.equal(destinations, torch.tensor([[0, 0], [0, 1], [1, 1], [0, 0]]))
    assert torch.equal(hits, torch.tensor([[True, True, False, True], [False, True, True, False]]))
    # Eight token/expert assignments become five token/destination wire rows.
    assert hits.sum().item() == 5


def test_destination_major_compaction_needs_no_sort():
    mask = torch.tensor([[True, False, True, False], [False, True, True, False]])

    compact = _compact_mask_indices(mask, count=4)

    # Flattened destination-major positions: rank0 tokens 0/2, rank1 tokens 1/2.
    assert torch.equal(compact, torch.tensor([0, 2, 5, 6]))


def test_compaction_handles_empty_mask():
    mask = torch.zeros((2, 0), dtype=torch.bool)
    compact = _compact_mask_indices(mask, count=0)
    assert compact.dtype == torch.long
    assert compact.numel() == 0


def test_packed_metadata_uses_same_wire_rows_and_preserves_gradients():
    hidden = torch.arange(12, dtype=torch.float32).view(3, 4).requires_grad_()
    probs = torch.tensor([[0.25, 0.75], [0.4, 0.6], [0.125, 0.875]], requires_grad=True)
    wire_tokens = torch.tensor([0, 2, 0])
    wire_experts = torch.tensor([[1, -1], [0, 2], [-1, 3]])
    token_wire_rows = torch.tensor([[0, 2], [-1, -1], [1, -1]])
    slot_wire_rows = torch.tensor([[0, 2], [-1, -1], [1, 1]])

    packed = pack_token_dedup_payload(
        hidden, probs, wire_tokens, wire_experts, token_wire_rows, slot_wire_rows
    )

    assert packed.shape == (3, 8)
    assert torch.equal(packed[:, :4], hidden.detach().index_select(0, wire_tokens))
    assert torch.equal(packed[:, 4:6].long(), wire_experts)
    assert torch.equal(packed[:, 6:8], torch.tensor([[0.25, 0.0], [0.125, 0.875], [0.0, 0.75]]))

    packed.sum().backward()
    assert torch.equal(
        hidden.grad,
        torch.tensor([[2.0, 2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
    )
    assert torch.equal(probs.grad, torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]))


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_empty_payload_stays_in_autograd_graph(device):
    """A rank with no tokens must still produce a payload that backward reaches.

    Otherwise that rank skips the dispatch all-to-all backward its peers run, and they hang.
    """
    hidden = torch.empty((0, 4), device=device, requires_grad=True)
    probs = torch.empty((0, 2), device=device, requires_grad=True)
    routes = torch.empty((0, 2), dtype=torch.long, device=device)
    wire_tokens = torch.empty(0, dtype=torch.long, device=device)

    packed = pack_token_dedup_payload(hidden, probs, wire_tokens, routes, routes, routes)

    assert packed.shape == (0, 8)
    assert packed.grad_fn is not None
    packed.sum().backward()
    assert hidden.grad.shape == (0, 4)
    assert probs.grad.shape == (0, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_pack_kernel_reads_feature_strided_hidden_states():
    """The Triton pack must honor the feature stride, matching the torch fallback."""
    wide = torch.arange(3 * 16, dtype=torch.float32).view(3, 16)
    hidden = wide[:, ::2]  # feature stride 2
    probs = torch.tensor([[0.25, 0.75], [0.4, 0.6], [0.125, 0.875]])
    wire_tokens = torch.tensor([0, 2, 1, 0])
    wire_experts = torch.tensor([[1, -1], [0, 2], [1, 0], [-1, 3]])
    token_wire_rows = torch.tensor([[0, 3], [2, -1], [1, -1]])
    slot_wire_rows = torch.tensor([[0, 3], [2, 2], [1, 1]])
    args = (wire_tokens, wire_experts, token_wire_rows, slot_wire_rows)

    expected = pack_token_dedup_payload(hidden, probs, *args)
    hidden_cuda = wide.cuda()[:, ::2]  # slice on the device: .cuda() would compact it
    assert hidden_cuda.stride(1) == 2
    packed = pack_token_dedup_payload(hidden_cuda, probs.cuda(), *(t.cuda() for t in args))

    torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)


def test_wire_recv_index_is_expert_major():
    """Expert-major rows: experts ascending, wire rows ascending within each expert."""
    received_experts = torch.tensor([[1, -1], [0, 1], [2, 0], [-1, 1]])
    num_assignments = int((received_experts >= 0).sum())

    wire_to_expert_rows, expert_wire_rows = build_wire_recv_index(received_experts, num_assignments)

    expected_wire_rows, expected_map = [], torch.full_like(received_experts, -1)
    for expert in range(int(received_experts.max()) + 1):
        for row, slot in (received_experts == expert).nonzero().tolist():
            expected_map[row, slot] = len(expected_wire_rows)
            expected_wire_rows.append(row)
    assert expert_wire_rows.tolist() == expected_wire_rows
    assert torch.equal(wire_to_expert_rows, expected_map)


def test_received_expansion_and_wire_permutation_preserve_gradients():
    received = torch.arange(12, dtype=torch.float32).view(3, 4).requires_grad_()
    wire_rows = torch.tensor([0, 2, 1, 0])
    wire_to_expert_rows = torch.tensor([[0, 3], [2, -1], [1, -1]])

    expanded = expand_token_dedup_received(received, wire_rows, wire_to_expert_rows)
    expanded.sum().backward()
    assert torch.equal(
        received.grad,
        torch.tensor([[2.0, 2.0, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]),
    )

    expert_output = torch.arange(16, dtype=torch.float32).view(4, 4)
    expert_output.requires_grad_()
    wire_to_expert_row = torch.tensor([0, 3, 2, 1])
    expert_row_to_wire_rank = torch.tensor([0, 3, 2, 1])
    wire_output = permute_token_dedup_expert_output(
        expert_output, wire_to_expert_row, expert_row_to_wire_rank
    )
    row_weights = torch.arange(1, 5, dtype=torch.float32).unsqueeze(1)
    (wire_output * row_weights).sum().backward()
    assert torch.equal(expert_output.grad[:, 0], torch.tensor([1.0, 4.0, 3.0, 2.0]))


def test_reduce_and_restore_sum_expert_rows():
    expert_output = torch.arange(8, dtype=torch.float32).view(4, 2).requires_grad_()
    # Wire 0 holds two experts of token 0; wires 1 and 2 hold token 1's experts.
    wire_to_expert_rows = torch.tensor([[0, 1], [2, -1], [-1, 3]])
    expert_wire_rows = torch.tensor([0, 0, 1, 2])
    token_wire_rows = torch.tensor([[0, -1], [1, 2]])
    wire_tokens = torch.tensor([0, 1, 1])

    partials = reduce_token_dedup_expert_output(
        expert_output, expert_wire_rows, wire_to_expert_rows
    )
    output = restore_token_dedup_output(partials, token_wire_rows, wire_tokens)
    e = expert_output.detach()
    assert torch.equal(output, torch.stack((e[0] + e[1], e[2] + e[3])))

    grad = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    output.backward(grad)
    assert torch.equal(expert_output.grad, grad[[0, 0, 1, 1]])


# ---------------------------------------------------------------------------
# GPU: the deduplicating dispatcher inside a MoELayer (needs torch.distributed + EP > 1).
# ---------------------------------------------------------------------------


class _DedupContainer(MoEModelTestContainer):
    """MoEModelTestContainer whose MoE layer uses the deduplicating alltoall dispatcher."""

    def __init__(self, *args, moe_expert_placement=None, moe_router_dtype="fp32", **kwargs):
        super().__init__(*args, **kwargs)
        self.config = dataclasses.replace(
            self.config,
            moe_token_dedup=True,
            moe_expert_placement=moe_expert_placement,
            moe_router_dtype=moe_router_dtype,
        )
        self.moe_layer = self.new_moe_layer()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestTokenDedupDispatcher:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.timeout(120)
    @pytest.mark.parametrize("ep_size", [2, 8])
    @pytest.mark.parametrize("placement", [None, [3, 1, 0, 2, 7, 5, 4, 6]])
    def test_dropless_roundtrip(self, ep_size, placement):
        """Dispatch -> expand -> combine -> restore must reproduce the input (and grad)."""
        if Utils.world_size % ep_size != 0:
            pytest.skip(f"needs a world size divisible by EP={ep_size}")
        container = _DedupContainer(
            tp_size=1,
            ep_size=ep_size,
            pp_size=1,
            num_moe_experts=8,
            moe_token_dispatcher_type="alltoall",
            moe_expert_placement=(
                {"default": placement, "layers": {}} if placement is not None else None
            ),
        )
        dispatcher = container.moe_layer.token_dispatcher
        assert isinstance(dispatcher, MoEDeduplicatingAlltoAllTokenDispatcher)
        assert dispatcher.expert_order_is_identity is (placement is None)
        container.dispatcher_dropless_test()

    @pytest.mark.internal
    @pytest.mark.timeout(120)
    @pytest.mark.parametrize("ep_size,topk", [(2, 2), (8, 2), (8, 6)])
    def test_matches_stock_dispatcher(self, ep_size, topk):
        """Full MoELayer fwd+bwd: dedup and the stock alltoall dispatcher agree on identical weights.

        Only the summation order of a token's expert outputs differs, so the comparison is at
        fp32 rounding level; TF32 matmuls are disabled for the comparison because their
        reduced-precision accumulation is order-sensitive at the 1e-3 level, and the router
        runs in fp64 because its fp32 gate goes through TE's general GEMM, whose rounding
        amplifies last-bit differences in the probability gradient into the weight gradient.
        """
        if Utils.world_size % ep_size != 0:
            pytest.skip(f"needs a world size divisible by EP={ep_size}")
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_precision = torch.get_float32_matmul_precision()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        try:
            self._matches_stock_dispatcher(ep_size, topk)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.set_float32_matmul_precision(prev_precision)

    def _matches_stock_dispatcher(self, ep_size, topk):
        container = _DedupContainer(
            tp_size=1,
            ep_size=ep_size,
            pp_size=1,
            num_moe_experts=32,
            moe_router_topk=topk,
            moe_router_dtype="fp64",
        )
        dedup_layer = container.moe_layer
        stock_layer = container.new_moe_layer(moe_token_dedup=False)
        stock_layer.load_state_dict(dedup_layer.state_dict())
        assert isinstance(dedup_layer.token_dispatcher, MoEDeduplicatingAlltoAllTokenDispatcher)
        assert not isinstance(stock_layer.token_dispatcher, MoEDeduplicatingAlltoAllTokenDispatcher)

        torch.manual_seed(7 + torch.distributed.get_rank())
        x = torch.randn((16, 4, container.config.hidden_size), device="cuda")

        def run(layer):
            inp = x.clone().detach().requires_grad_(True)
            out, bias = layer(inp)
            assert bias is None
            out.sum().backward()
            grads = [p.grad.detach().clone() for p in layer.experts.parameters()]
            grads.append(layer.router.weight.grad.detach().clone())
            return out.detach(), inp.grad.detach(), grads

        out_ref, dx_ref, dw_ref = run(stock_layer)
        out_ded, dx_ded, dw_ded = run(dedup_layer)
        torch.testing.assert_close(out_ded, out_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dx_ded, dx_ref, rtol=1e-4, atol=1e-4)
        assert len(dw_ref) == len(dw_ded) > 0
        for g_ref, g_ded in zip(dw_ref, dw_ded):
            torch.testing.assert_close(g_ded, g_ref, rtol=1e-4, atol=1e-4)

    @pytest.mark.internal
    @pytest.mark.timeout(120)
    def test_empty_source_rank_backward_matches_stock_dispatcher(self):
        """One EP rank routes no tokens; fwd+bwd must finish on every rank and match stock.

        The empty rank still has to run the dispatch all-to-all backward with its peers;
        a payload disconnected from autograd would leave the peers waiting (timeout).
        """
        if Utils.world_size % 2 != 0:
            pytest.skip("needs a world size divisible by EP=2")
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            container = _DedupContainer(
                tp_size=1,
                ep_size=2,
                pp_size=1,
                num_moe_experts=8,
                moe_router_topk=2,
                moe_router_dtype="fp64",
            )
            dedup_layer = container.moe_layer
            stock_layer = container.new_moe_layer(moe_token_dedup=False)
            stock_layer.load_state_dict(dedup_layer.state_dict())

            rank = torch.distributed.get_rank()
            torch.manual_seed(11 + rank)
            num_tokens = 0 if rank % 2 == 1 else 16
            x = torch.randn((num_tokens, 2, container.config.hidden_size), device="cuda")

            def run(layer):
                inp = x.clone().detach().requires_grad_(True)
                out, _ = layer(inp)
                out.sum().backward()
                grads = [p.grad.detach().clone() for p in layer.experts.parameters()]
                return out.detach(), inp.grad.detach(), grads

            out_ref, dx_ref, dw_ref = run(stock_layer)
            out_ded, dx_ded, dw_ded = run(dedup_layer)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        assert out_ded.shape == (num_tokens, 2, container.config.hidden_size)
        torch.testing.assert_close(out_ded, out_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dx_ded, dx_ref, rtol=1e-4, atol=1e-4)
        for g_ref, g_ded in zip(dw_ref, dw_ded):
            torch.testing.assert_close(g_ded, g_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("fp16_kwargs", [{"fp16": True}, {"params_dtype": torch.float16}])
def test_token_dedup_rejects_fp16(fp16_kwargs):
    """Probabilities ride the fp16 payload, so their gradients would overflow to inf."""
    with pytest.raises(ValueError, match="moe_token_dedup does not support fp16"):
        TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_token_dispatcher_type="alltoall",
            moe_token_dedup=True,
            **fp16_kwargs,
        )
