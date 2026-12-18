# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Packed MTP token/mask and differentiable boundary parity across prediction depths."""

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from megatron.core.context_parallel import sequence_roll
from megatron.core.context_parallel.sequence_roll import (
    exchange_neighbor_tokens,
    roll_contiguous,
    roll_contiguous_fields,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import multi_token_prediction
from megatron.core.transformer.multi_token_prediction import roll_tensor
from tests.unit_tests.process_group_test_utils import cleanup_process_groups
from tests.unit_tests.test_utilities import Utils


@pytest.mark.single_rank
def test_roll_tensor_fill_value_contract():
    """Nonzero fill is explicit and applies only to the contiguous layout."""
    tensor = torch.zeros(1, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="only with cp_layout='contiguous'"):
        roll_tensor(tensor, cp_layout="zigzag", fill_value=True)
    rolled, total = roll_tensor(tensor, cp_layout="contiguous", fill_value=True, return_sum=False)
    assert torch.equal(rolled, torch.tensor([[False, False, False, True]]))
    assert total is None


def _no_p2p(ops):
    raise AssertionError("Boundary exchanges must not use P2P on the CP group")


def _record_all_to_all(monkeypatch):
    """Record the group of each all-to-all and fail on any P2P launch."""
    calls = []
    original = dist.all_to_all_single

    def record(output, tensor, *args, group=None, **kwargs):
        calls.append(group)
        return original(output, tensor, *args, group=group, **kwargs)

    monkeypatch.setattr(dist, "all_to_all_single", record)
    monkeypatch.setattr(dist, "batch_isend_irecv", _no_p2p)
    return calls


def _p2p_exchange(tokens, group, directions, *, wrap=False):
    """The earlier batched P2P exchange, kept as an equivalence reference."""
    rank = group.rank() if group is not None else 0
    size = group.size() if group is not None else 1
    received, ops = [], []
    for token, direction in zip(tokens, directions):
        send_rank, recv_rank = rank + direction, rank - direction
        if wrap:
            send_rank, recv_rank = send_rank % size, recv_rank % size
        if 0 <= send_rank < size:
            ops.append(
                dist.P2POp(
                    dist.isend, token.contiguous(), dist.get_global_rank(group, send_rank), group
                )
            )
        recv = None
        if 0 <= recv_rank < size:
            recv = torch.empty_like(token, memory_format=torch.contiguous_format)
            ops.append(dist.P2POp(dist.irecv, recv, dist.get_global_rank(group, recv_rank), group))
        received.append(recv)
    for work in dist.batch_isend_irecv(ops) if ops else []:
        work.wait()
    return received


def _all_gather_exchange(tokens, group, directions, *, wrap=False):
    """An all-gather exchange (every rank gathers every token), kept as an equivalence reference."""
    rank, size = group.rank(), group.size()
    sources = []
    for direction in directions:
        source = rank - direction
        if wrap:
            source %= size
        sources.append(source if 0 <= source < size else None)
    payload = [
        token.detach().clone(memory_format=torch.contiguous_format).view(-1).view(torch.uint8)
        for token in tokens
    ]
    send = torch.cat(payload)
    gathered = send.new_empty(size * send.numel())
    dist.all_gather_into_tensor(gathered, send, group=group)
    gathered = gathered.view(size, send.numel())
    received, offset = [], 0
    for token, source, data in zip(tokens, sources, payload):
        recv = None
        if source is not None:
            recv = gathered[source, offset : offset + data.numel()].clone()
            recv = recv.view(token.dtype).view(token.shape)
        received.append(recv)
        offset += data.numel()
    return received


def _boundary_tokens(owner):
    """Boundary tokens unique to their owner, with mixed shapes, dtypes and strides."""
    hidden = torch.arange(6, device="cuda", dtype=torch.float32).view(2, 1, 3) + 10 * owner
    return (
        hidden,
        torch.arange(5, device="cuda") < owner,
        torch.tensor([owner, -owner], device="cuda"),
        hidden.to(torch.bfloat16).transpose(0, 2),
    )


def _zigzag_shard(tensor, lengths, cp_size, cp_rank):
    """Rank cp_rank's zigzag shard along dim 0: chunks r and 2 * cp - 1 - r of each sequence."""
    shards = []
    for sequence in tensor.split(lengths):
        chunks = sequence.chunk(2 * cp_size)
        shards += [chunks[cp_rank], chunks[2 * cp_size - 1 - cp_rank]]
    return torch.cat(shards)


def _reference_roll(tensor, params, dims=-1, fill_value=0):
    """Shift within each full-sequence segment independently of the distributed roll."""
    tensor = tensor.movedim(dims, 0)
    if params is None:
        starts, lengths = [0], [tensor.size(0)]
    else:
        physical = params.cu_seqlens_q_padded
        if physical is None:
            physical = params.cu_seqlens_q
        starts = physical.tolist()
        lengths = params.cu_seqlens_q.diff().tolist() + [tensor.size(0) - starts[-1]]
    result = torch.full_like(tensor, fill_value)
    for start, length in zip(starts, lengths):
        if length > 1:
            result[start : start + length - 1] = tensor[start + 1 : start + length]
    return result.movedim(0, dims)


@pytest.mark.parametrize(
    "cp_size,sp_size,dims",
    [(1, 1, 0), (1, 2, 1), (1, 4, -1), (2, 1, -1), (4, 1, 0), (2, 2, 1)],
    ids=["cp1-sp1", "cp1-sp2", "cp1-sp4", "cp2-sp1", "cp4-sp1", "cp2-sp2"],
)
@pytest.mark.parametrize("layout", ["dense", "packed", "padded", "trailing", "empty"])
def test_contiguous_roll_matches_whole_pack_and_gradients(
    cp_size, sp_size, dims, monkeypatch, layout
):
    if Utils.world_size % (cp_size * sp_size):
        pytest.skip(f"requires a world size divisible by CP{cp_size} x SP{sp_size}")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=sp_size,
        pipeline_model_parallel_size=1,
        context_parallel_size=cp_size,
    )
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        group, sp = groups.cp, groups.tp
        total, local = 96, 96 // cp_size
        physical = torch.tensor([0, 13, 13, 63, 96], device="cuda", dtype=torch.int32)
        real = torch.tensor([0, 11, 11, 56, 84], device="cuda", dtype=torch.int32)
        if layout == "packed":
            real = physical
        elif layout == "trailing":
            physical, real = physical[:2], real[:2]
        elif layout == "empty":
            physical, real = physical[:1], real[:1]
        packed = PackedSeqParams(cu_seqlens_q=real, cu_seqlens_q_padded=physical, qkv_format="thd")
        if layout == "dense":
            packed = None
        lane = groups.dp.rank()
        tokens = torch.arange(total, device="cuda").view(1, -1) + lane * total
        rows = slice(group.rank() * local, (group.rank() + 1) * local)
        value = tokens[:, rows]
        padding = value == 0
        calls = _record_all_to_all(monkeypatch)
        expected, expected_padding = tokens, tokens == 0
        for _ in range(3):
            value, absent, padding = roll_contiguous_fields(
                (value, None, padding), group, packed, fill_values=(0, 0, True)
            )
            assert absent is None
            expected = _reference_roll(expected, packed)
            expected_padding = _reference_roll(expected_padding, packed, fill_value=True)
            assert torch.equal(value, expected[:, rows])
            assert torch.equal(padding, expected_padding[:, rows])
        assert calls == ([group] * 3 if cp_size > 1 else [])
        local //= sp_size
        owner = group.rank() * sp_size + sp.rank()
        full = torch.arange(total * 6, device="cuda", dtype=torch.float32).view(total, 2, 3)
        full = (full + lane * full.numel()).movedim(0, dims).requires_grad_()
        hidden = full.detach().narrow(dims, owner * local, local).clone().requires_grad_()
        output, expected = hidden, full
        for _ in range(3):
            output = roll_contiguous(output, dims, group, packed, fill_value=7, sp_group=sp)
            expected = _reference_roll(expected, packed, dims, fill_value=7)
            torch.testing.assert_close(
                output, expected.narrow(dims, owner * local, local), atol=0, rtol=0
            )
        dout = torch.arange(full.numel(), device=full.device).view_as(full).float() + 1 + lane
        output.backward(dout.narrow(dims, owner * local, local))
        expected.backward(dout)
        torch.testing.assert_close(
            hidden.grad, full.grad.narrow(dims, owner * local, local), atol=0, rtol=0
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("wrap", [False, True], ids=["no-wrap", "wrap"])
@pytest.mark.parametrize("cp_size", [2, 4, 8, 16], ids=lambda cp: f"cp{cp}")
def test_exchange_neighbor_tokens_uses_one_all_to_all(cp_size, wrap, monkeypatch):
    """Each token arrives from the neighbor its direction names, via one CP all-to-all."""
    if Utils.world_size % cp_size:
        pytest.skip(f"requires a world size divisible by CP{cp_size}")
    Utils.initialize_model_parallel(context_parallel_size=cp_size)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().cp
        rank = group.rank()
        calls = _record_all_to_all(monkeypatch)
        directions = (-1, 1, 1, -1)
        received = exchange_neighbor_tokens(_boundary_tokens(rank), group, directions, wrap=wrap)
        assert len(calls) == 1 and calls[0] is group
        for index, (direction, actual) in enumerate(zip(directions, received)):
            source = (rank - direction) % cp_size if wrap else rank - direction
            if not 0 <= source < cp_size:
                assert actual is None
                continue
            expected = _boundary_tokens(source)[index]
            assert actual.dtype == expected.dtype and actual.is_contiguous()
            assert torch.equal(actual, expected)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("wrap", [False, True], ids=["no-wrap", "wrap"])
@pytest.mark.parametrize("cp_size", [2, 4, 8, 16], ids=lambda cp: f"cp{cp}")
def test_exchange_neighbor_tokens_matches_p2p_and_all_gather(cp_size, wrap):
    """The all-to-all returns exactly what the batched P2P and all-gather exchanges return."""
    if Utils.world_size % cp_size:
        pytest.skip(f"requires a world size divisible by CP{cp_size}")
    Utils.initialize_model_parallel(context_parallel_size=cp_size)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().cp
        tokens = _boundary_tokens(group.rank())
        for directions in [(-1,), (1,), (-1, 1), (1, -1), (-1, 1, 1, -1)]:
            used = tokens[: len(directions)]
            expected = exchange_neighbor_tokens(used, group, directions, wrap=wrap)
            for reference in (_p2p_exchange, _all_gather_exchange):
                actual = reference(used, group, directions, wrap=wrap)
                for want, got in zip(expected, actual):
                    assert (want is None) == (got is None), (reference.__name__, directions)
                    if want is not None:
                        assert want.dtype == got.dtype and want.shape == got.shape
                        assert torch.equal(want, got), (reference.__name__, directions)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("cp_size", [2, 4, 8, 16], ids=lambda cp: f"cp{cp}")
def test_rolls_match_p2p_and_all_gather_exchanges(cp_size, monkeypatch):
    """Zigzag (packed and unpacked) and contiguous rolls give the same values and input
    gradients whether boundaries go through P2P, an all-gather or the all-to-all."""
    if Utils.world_size % cp_size:
        pytest.skip(f"requires a world size divisible by CP{cp_size}")
    Utils.initialize_model_parallel(context_parallel_size=cp_size)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().cp
        rank = group.rank()
        lengths = [2 * cp_size * k for k in (3, 1, 2)]  # zigzag needs multiples of 2 * CP
        total = sum(lengths)
        cu_seqlens = torch.tensor(
            [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda"
        )
        packed = PackedSeqParams(
            cu_seqlens_q=cu_seqlens, cu_seqlens_kv=cu_seqlens, qkv_format="thd"
        )
        full = torch.arange(total * 6, device="cuda", dtype=torch.float32).view(total, 2, 3)

        def rolls(exchange):
            monkeypatch.setattr(sequence_roll, "exchange_neighbor_tokens", exchange)
            monkeypatch.setattr(multi_token_prediction, "exchange_neighbor_tokens", exchange)
            outputs = []
            for params, shard_lengths in ((packed, lengths), (None, [total])):
                x = _zigzag_shard(full, shard_lengths, cp_size, rank).requires_grad_()
                y, _ = roll_tensor(x, shifts=-1, dims=0, cp_group=group, packed_seq_params=params)
                y.backward(torch.arange(y.numel(), device="cuda").view_as(y).float() % 7 + 1)
                outputs += [y.detach(), x.grad]
            local = total // cp_size
            x = full[rank * local : (rank + 1) * local].clone().requires_grad_()
            y = roll_contiguous(x, 0, group, packed, fill_value=0)
            y.backward(torch.arange(y.numel(), device="cuda").view_as(y).float() % 5 + 1)
            return outputs + [y.detach(), x.grad]

        expected = rolls(exchange_neighbor_tokens)
        for reference in (_p2p_exchange, _all_gather_exchange):
            for want, got in zip(expected, rolls(reference)):
                torch.testing.assert_close(got, want, atol=0, rtol=0)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.single_rank
def test_dense_fields_do_not_build_a_boundary_mask():
    tokens = torch.arange(1, 9).view(1, -1)
    padding = torch.zeros_like(tokens, dtype=torch.bool)
    with patch("torch.arange", wraps=torch.arange) as arange:
        actual, absent, actual_padding = roll_contiguous_fields(
            (tokens, None, padding), None, fill_values=(0, 0, True)
        )
    assert absent is None
    torch.testing.assert_close(actual, torch.tensor([[2, 3, 4, 5, 6, 7, 8, 0]]))
    torch.testing.assert_close(actual_padding, torch.tensor([[False] * 7 + [True]]))
    arange.assert_not_called()
