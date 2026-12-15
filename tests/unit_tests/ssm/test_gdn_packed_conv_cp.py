# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Context-parallel parity of the graph-safe packed causal convolution of the GDN-family layers.

Every rank holds a globally contiguous shard of the packed buffer (the layout of the FLA graph
CP context). The convolution borrows the previous rank's last ``kernel_size - 1`` tokens as the
causal history of its first local sequence and returns their gradient to that rank; the
reference is the same convolution over the whole pack on one rank.
"""

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.packed_seq_params import packed_seq_idx_on_device
from megatron.core.ssm.gated_delta_net.common import (
    _graph_cp_meta,
    build_graph_cp_context,
    causal_conv1d_packed_masked,
    fla_cp_supports_graph_context,
)
from tests.unit_tests.test_utilities import Utils

TOTAL_TOKENS = 128
MAX_NUM_SEQS = 8
CHANNELS = 64
WIDTH = 4

# Global boundaries before the zero-length tail padding. The shard boundary lies at 64 with two
# ranks and at 32 / 64 / 96 with four.
PACKINGS = {
    # A long sequence runs across a shard boundary (its full history is on the previous rank);
    # the pack holds an empty sequence in the middle.
    "crossing": [0, 24, 24, 90, 110, 128],
    # A sequence starts two tokens before a shard boundary: only part of the history is valid.
    "partial-history": [0, 40, 62, 100, 128],
    # A boundary, and an empty sequence, exactly on the shard boundary, followed by a one-token
    # sequence: the first local tokens of that rank belong to two different sequences.
    "on-split": [0, 30, 64, 64, 65, 100, 128],
}


def _padded_global_boundaries(boundaries):
    """``boundaries`` padded with zero-length tail sequences to ``MAX_NUM_SEQS + 1`` entries."""
    assert boundaries[-1] == TOTAL_TOKENS and len(boundaries) <= MAX_NUM_SEQS + 1
    return boundaries + [TOTAL_TOKENS] * (MAX_NUM_SEQS + 1 - len(boundaries))


def _local_boundaries(cu_global, start, end):
    """Local boundaries of the sequences overlapping ``[start, end)``: empty ones dropped, tail
    padded with the local token count -- the layout of the FLA graph CP context."""
    clamped = [min(max(bound, start), end) - start for bound in cu_global]
    compact = [clamped[0]] + [cur for prev, cur in zip(clamped, clamped[1:]) if cur != prev]
    return compact + [end - start] * (len(cu_global) - len(compact))


def _pre_num_conv_tokens(cu_global, start):
    """Tokens of the first sequence overlapping ``start`` that earlier ranks hold."""
    first = sum(1 for bound in cu_global[1:] if bound <= start)
    return max(0, start - cu_global[first])


def _inputs(dtype, device):
    """The same global pack, filters and upstream gradient on every rank."""
    torch.manual_seed(1234)
    x = torch.randn(1, TOTAL_TOKENS, CHANNELS, device=device, dtype=dtype)
    weight = torch.randn(CHANNELS, WIDTH, device=device, dtype=dtype)
    bias = torch.randn(CHANNELS, device=device, dtype=dtype)
    grad_out = torch.randn_like(x)
    return x, weight, bias, grad_out


def _leaves(*tensors):
    return [t.detach().clone().requires_grad_(True) for t in tensors]


def _skip_unless_divides(cp_size):
    if Utils.world_size < cp_size or Utils.world_size % cp_size != 0:
        pytest.skip(
            f"requires a WORLD_SIZE that is a multiple of {cp_size}, got {Utils.world_size}"
        )


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize("packing", list(PACKINGS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_packed_conv_cp_matches_global_pack(cp_size, packing, dtype):
    """Each shard reproduces its slice of the global convolution and of its gradients.

    The forward frame of a shard is exactly the global frame around its tokens, so the output is
    bit-identical. The input gradient of a rank's last ``WIDTH - 1`` tokens adds the part the
    next rank computes to the local part (one fp32 rounding of a different association, at most
    one bf16 ulp), and the parameter gradients are per-rank partial sums reduced across the
    group, so these take a tolerance; in bf16 each partial is rounded before the reduction.
    """
    _skip_unless_divides(cp_size)
    Utils.initialize_model_parallel(context_parallel_size=cp_size)
    try:
        cp_group = parallel_state.get_context_parallel_group()
        cp_rank = dist.get_rank(cp_group)
        device = torch.device("cuda", torch.cuda.current_device())
        local_tokens = TOTAL_TOKENS // cp_size
        start, end = cp_rank * local_tokens, (cp_rank + 1) * local_tokens
        cu_global = _padded_global_boundaries(PACKINGS[packing])
        cu_global_dev = torch.tensor(cu_global, dtype=torch.int32, device=device)
        x, weight, bias, grad_out = _inputs(dtype, device)

        x_ref, weight_ref, bias_ref = _leaves(x, weight, bias)
        out_ref = causal_conv1d_packed_masked(
            x_ref,
            weight_ref,
            bias_ref,
            "silu",
            packed_seq_idx_on_device(cu_global_dev, TOTAL_TOKENS),
        )
        out_ref.backward(grad_out)

        local_cu = torch.tensor(
            _local_boundaries(cu_global, start, end), dtype=torch.int32, device=device
        )
        pre_num_conv_tokens = torch.tensor(
            [_pre_num_conv_tokens(cu_global, start)], dtype=torch.int32, device=device
        )
        if fla_cp_supports_graph_context():
            # The host-side expectations above are the contract of our device-side CP builder.
            context, built_pre_conv = build_graph_cp_context(
                cu_global_dev,
                cp_group,
                TOTAL_TOKENS,
                conv1d_kernel_size=WIDTH,
                max_num_seqs=MAX_NUM_SEQS,
            )
            assert torch.equal(context.cu_seqlens.to(torch.int32), local_cu)
            assert torch.equal(built_pre_conv.to(torch.int32), pre_num_conv_tokens)
        seq_idx = packed_seq_idx_on_device(local_cu, local_tokens)

        x_local, weight_local, bias_local = _leaves(x[:, start:end], weight, bias)
        out_local = causal_conv1d_packed_masked(
            x_local,
            weight_local,
            bias_local,
            "silu",
            seq_idx,
            cp_group=cp_group,
            pre_num_conv_tokens=pre_num_conv_tokens,
        )
        out_local.backward(grad_out[:, start:end])
        grad_weight = weight_local.grad.float()
        grad_bias = bias_local.grad.float()
        dist.all_reduce(grad_weight, group=cp_group)
        dist.all_reduce(grad_bias, group=cp_group)

        if dtype == torch.float32:
            grad_x_tol = dict(rtol=1e-5, atol=1e-5)
            param_tol = dict(rtol=1e-5, atol=1e-4)
        else:
            grad_x_tol = dict(rtol=1e-2, atol=1e-2)
            param_tol = dict(rtol=2e-2, atol=1e-1)
        torch.testing.assert_close(out_local, out_ref[:, start:end], rtol=0, atol=0)
        torch.testing.assert_close(x_local.grad, x_ref.grad[:, start:end], **grad_x_tol)
        torch.testing.assert_close(grad_weight, weight_ref.grad.float(), **param_tol)
        torch.testing.assert_close(grad_bias, bias_ref.grad.float(), **param_tol)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_packed_conv_cp_group_of_one_matches_plain_call():
    """A group of one rank takes the self-contained path and is bit-identical to no group."""
    Utils.initialize_model_parallel(context_parallel_size=1)
    try:
        cp_group = parallel_state.get_context_parallel_group()
        assert dist.get_world_size(cp_group) == 1
        device = torch.device("cuda", torch.cuda.current_device())
        cu_global_dev = torch.tensor(
            _padded_global_boundaries(PACKINGS["crossing"]), dtype=torch.int32, device=device
        )
        seq_idx = packed_seq_idx_on_device(cu_global_dev, TOTAL_TOKENS)
        x, weight, bias, grad_out = _inputs(torch.bfloat16, device)

        x_ref, weight_ref, bias_ref = _leaves(x, weight, bias)
        out_ref = causal_conv1d_packed_masked(x_ref, weight_ref, bias_ref, "silu", seq_idx)
        out_ref.backward(grad_out)

        x_cp, weight_cp, bias_cp = _leaves(x, weight, bias)
        out_cp = causal_conv1d_packed_masked(
            x_cp,
            weight_cp,
            bias_cp,
            "silu",
            seq_idx,
            cp_group=cp_group,
            pre_num_conv_tokens=torch.zeros(1, dtype=torch.int32, device=device),
        )
        out_cp.backward(grad_out)

        assert torch.equal(out_cp, out_ref)
        assert torch.equal(x_cp.grad, x_ref.grad)
        assert torch.equal(weight_cp.grad, weight_ref.grad)
        assert torch.equal(bias_cp.grad, bias_ref.grad)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_packed_conv_cp_requires_pre_num_conv_tokens():
    """With more than one rank the history length of the first local sequence is mandatory."""
    _skip_unless_divides(2)
    Utils.initialize_model_parallel(context_parallel_size=2)
    try:
        cp_group = parallel_state.get_context_parallel_group()
        device = torch.device("cuda", torch.cuda.current_device())
        x, weight, bias, _ = _inputs(torch.bfloat16, device)
        local_tokens = TOTAL_TOKENS // 2
        seq_idx = torch.zeros(1, local_tokens, dtype=torch.int32, device=device)
        with pytest.raises(ValueError, match="pre_num_conv_tokens"):
            causal_conv1d_packed_masked(
                x[:, :local_tokens], weight, bias, "silu", seq_idx, cp_group=cp_group
            )
    finally:
        Utils.destroy_model_parallel()


def _ref_cp_meta(cu_global, total_tokens, world_size, rank):
    part = total_tokens // world_size
    start, end = rank * part, (rank + 1) * part
    clamped = [min(max(b, start), end) - start for b in cu_global]
    compact = [clamped[0]] + [c for p, c in zip(clamped, clamped[1:]) if c != p]
    local_cu = compact + [clamped[-1]] * (len(cu_global) - len(compact))
    if cu_global[-1] <= start:
        pre_ranks = pre_conv = 0
    else:
        first = sum(1 for b in cu_global[1:] if b <= start)
        pre_conv = max(0, start - cu_global[first])
        pre_ranks = max(0, rank - cu_global[first] // part)
    if cu_global[-1] <= end:
        post_ranks = 0
    else:
        last = sum(1 for b in cu_global[1:] if b < end)
        post_ranks = max(0, (cu_global[last + 1] - 1) // part - rank)
    return local_cu, pre_ranks, post_ranks, pre_conv


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_graph_cp_meta_matches_reference_and_replays_in_cuda_graph(dtype, world_size):
    """Device-side contiguous CP metadata matches host reference across edge packings and replays."""
    device = torch.device("cuda", torch.cuda.current_device())
    cases = [
        _padded_global_boundaries(PACKINGS["crossing"]),
        _padded_global_boundaries(PACKINGS["partial-history"]),
        _padded_global_boundaries(PACKINGS["on-split"]),
        _padded_global_boundaries([0, 128]),
        # Partial-token packs where active tokens end before TOTAL_TOKENS (trailing ranks empty).
        [0, 30, 50, 50, 50, 50, 50, 50, 50],
        [0, 30, 90, 90, 90, 90, 90, 90, 90],
        # Completely empty pack (all zero-length slots).
        [0] * (MAX_NUM_SEQS + 1),
    ]
    for rank in range(world_size):
        cu_buf = torch.tensor(cases[0], dtype=dtype, device=device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                _graph_cp_meta(cu_buf, TOTAL_TOKENS, world_size, rank)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            cu_local, pre_ranks, post_ranks, pre_conv = _graph_cp_meta(
                cu_buf, TOTAL_TOKENS, world_size, rank
            )
        for cu_global in cases:
            cu_buf.copy_(torch.tensor(cu_global, dtype=dtype, device=device))
            graph.replay()
            torch.cuda.synchronize()
            exp_cu, exp_pre_r, exp_post_r, exp_pre_c = _ref_cp_meta(
                cu_global, TOTAL_TOKENS, world_size, rank
            )
            assert cu_local.dtype == dtype
            assert cu_local.tolist() == exp_cu
            assert int(pre_ranks.item()) == exp_pre_r
            assert int(post_ranks.item()) == exp_post_r
            assert int(pre_conv.item()) == exp_pre_c


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_graph_cp_meta_deterministic():
    """``_graph_cp_meta`` uses bijection scatter and stays valid under deterministic algorithms."""
    device = torch.device("cuda", torch.cuda.current_device())
    cu = torch.tensor(
        _padded_global_boundaries(PACKINGS["crossing"]), dtype=torch.int32, device=device
    )
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        for rank in range(2):
            cu_local, pre_r, post_r, pre_c = _graph_cp_meta(cu, TOTAL_TOKENS, 2, rank)
            exp_cu, exp_pre_r, exp_post_r, exp_pre_c = _ref_cp_meta(
                cu.tolist(), TOTAL_TOKENS, 2, rank
            )
            assert cu_local.tolist() == exp_cu
            assert int(pre_r.item()) == exp_pre_r
            assert int(post_r.item()) == exp_post_r
            assert int(pre_c.item()) == exp_pre_c
    finally:
        torch.use_deterministic_algorithms(prev)
