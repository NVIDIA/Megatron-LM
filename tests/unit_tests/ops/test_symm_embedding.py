# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for generic symmetric-memory row-sharded embedding ops."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core.ops.embedding.symm_embedding import (
    HAVE_SYMM_MEM,
    HAVE_TRITON,
    SymmShardedEmbedding,
    _validate_nvlink_peer_handle,
    can_use_symm_embedding,
    symm_sharded_embedding,
)


def _init_dist_or_skip():
    if not torch.cuda.is_available() or not HAVE_TRITON or not HAVE_SYMM_MEM:
        pytest.skip("CUDA, Triton, and torch.distributed._symmetric_memory are required")
    if not dist.is_initialized():
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            pytest.skip("Requires distributed launch (torchrun with >= 2 ranks)")
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ["RANK"]))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    if dist.get_world_size() < 2:
        pytest.skip("Requires >= 2 ranks")
    return dist.group.WORLD


def _shard_vocab_rows(full_weight: torch.Tensor, group) -> tuple[torch.nn.Parameter, int]:
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    vocab, hidden = full_weight.shape
    v_local = (vocab + world_size - 1) // world_size
    padded = torch.zeros((v_local * world_size, hidden), dtype=full_weight.dtype, device="cuda")
    padded[:vocab].copy_(full_weight)
    shard = padded[rank * v_local : (rank + 1) * v_local].clone().contiguous()
    return torch.nn.Parameter(shard, requires_grad=True), v_local


def test_can_use_symm_embedding_validation(monkeypatch):
    """Prerequisites reject invalid shapes, dtypes, groups, or non-contiguous tensors."""
    if not (torch.cuda.is_available() and HAVE_TRITON and HAVE_SYMM_MEM):
        pytest.skip("CUDA, Triton, and torch.distributed._symmetric_memory are required")

    group2 = MagicMock()
    group1 = MagicMock()
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2 if group is group2 else 1)

    valid = torch.empty((16, 64), dtype=torch.bfloat16, device="cuda")
    assert can_use_symm_embedding(valid, group2)
    assert can_use_symm_embedding(valid, group2, total_vocab=30)
    assert not can_use_symm_embedding(valid, None)
    assert not can_use_symm_embedding(valid, group1)
    assert not can_use_symm_embedding(valid, group2, total_vocab=33)
    assert not can_use_symm_embedding(valid, group2, total_vocab=0)
    assert not can_use_symm_embedding(valid.cpu(), group2)
    assert not can_use_symm_embedding(valid.t(), group2)
    assert not can_use_symm_embedding(valid.view(1, 16, 64), group2)
    assert not can_use_symm_embedding(valid.to(torch.float64), group2)


def test_try_create_returns_none_on_cpu_without_querying_cuda_capture(monkeypatch):
    """Unsupported/CPU inputs return None before querying CUDA stream capture state."""

    def _fail_cuda_capture():
        raise RuntimeError("CUDA driver unavailable")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _fail_cuda_capture)
    cpu_weight = torch.zeros((8, 16), dtype=torch.bfloat16)
    assert SymmShardedEmbedding.try_create(cpu_weight, None) is None

    group2 = MagicMock()
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2 if group is group2 else 1)
    assert SymmShardedEmbedding.try_create(cpu_weight, group2) is None


def test_validate_nvlink_peer_handle_rejects_partial_or_null_peers():
    """Handles with NULL peer entries (cross-NVLink-domain) or undersized signal pads are rejected."""
    good = SimpleNamespace(
        buffer_ptrs_dev=0x1000,
        signal_pad_ptrs_dev=0x2000,
        signal_pad_size=16,
        buffer_ptrs=[0x3000, 0x4000, 0x5000, 0x6000],
        signal_pad_ptrs=[0x7000, 0x8000, 0x9000, 0xA000],
    )
    _validate_nvlink_peer_handle(good, world_size=4, min_sig_bytes=16, label="weight")

    # Cross-domain handle where buffer_ptrs_dev is non-null but a remote peer entry is 0.
    null_peer_buf = SimpleNamespace(**{**good.__dict__, "buffer_ptrs": [0x3000, 0, 0x5000, 0x6000]})
    with pytest.raises(RuntimeError, match="NVLink/MNNVL"):
        _validate_nvlink_peer_handle(null_peer_buf, world_size=4, min_sig_bytes=16, label="weight")

    null_peer_sig = SimpleNamespace(
        **{**good.__dict__, "signal_pad_ptrs": [0x7000, 0x8000, 0, 0xA000]}
    )
    with pytest.raises(RuntimeError, match="NVLink/MNNVL"):
        _validate_nvlink_peer_handle(null_peer_sig, world_size=4, min_sig_bytes=16, label="grad")

    short_peers = SimpleNamespace(**{**good.__dict__, "buffer_ptrs": [0x3000, 0x4000]})
    with pytest.raises(RuntimeError, match="NVLink/MNNVL"):
        _validate_nvlink_peer_handle(short_peers, world_size=4, min_sig_bytes=16, label="weight")

    small_pad = SimpleNamespace(**{**good.__dict__, "signal_pad_size": 8})
    with pytest.raises(RuntimeError, match="NVLink/MNNVL"):
        _validate_nvlink_peer_handle(small_pad, world_size=4, min_sig_bytes=16, label="weight")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("mean_reduce", [False, True])
def test_symm_sharded_embedding_autograd_matches_reference(dtype, mean_reduce):
    """Standalone autograd ``symm_sharded_embedding`` matches ``F.embedding`` on plain nn.Parameter."""
    group = _init_dist_or_skip()
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)

    vocab = 193 * world_size + 5
    hidden = 768
    seq_len = 128
    padding_idx = 7

    g_w = torch.Generator(device="cuda").manual_seed(2026)
    full_weight = torch.randn((vocab, hidden), dtype=dtype, device="cuda", generator=g_w)
    dist.broadcast(full_weight, src=0, group=group)

    weight_shard, v_local = _shard_vocab_rows(full_weight, group)
    table = SymmShardedEmbedding.try_create(weight_shard, group, total_vocab=vocab)
    if table is None:
        pytest.skip("Symmetric memory rendezvous unavailable on this topology")

    try:
        g_tok = torch.Generator(device="cuda").manual_seed(4040 + rank)
        ids = torch.randint(
            0, vocab, (2, seq_len), dtype=torch.int32, device="cuda", generator=g_tok
        )
        ids[0, :8] = 0
        ids[0, 8:16] = padding_idx
        ids[0, 16:24] = vocab - 1
        grad_out = torch.randn((2, seq_len, hidden), dtype=dtype, device="cuda", generator=g_tok)

        scale = (1.0 / world_size) if mean_reduce else 1.0
        out = symm_sharded_embedding(
            ids, weight_shard, table, padding_idx=padding_idx, grad_scale=scale
        )
        out.backward(grad_out)

        ref_out = F.embedding(ids.long(), full_weight, padding_idx=padding_idx)
        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)

        assert weight_shard.grad is not None
        assert weight_shard.grad.data_ptr() != table.symm_grad_buf.data_ptr()

        ref_weight = full_weight.detach().float().requires_grad_(True)
        F.embedding(ids.long(), ref_weight, padding_idx=padding_idx).backward(grad_out.float())
        ref_grad_full = ref_weight.grad
        dist.all_reduce(ref_grad_full, op=dist.ReduceOp.SUM, group=group)
        if mean_reduce:
            ref_grad_full.div_(world_size)

        ref_padded = torch.zeros((v_local * world_size, hidden), dtype=torch.float32, device="cuda")
        ref_padded[:vocab].copy_(ref_grad_full)
        ref_shard = ref_padded[rank * v_local : (rank + 1) * v_local].to(dtype)

        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3 if dtype == torch.float16 else 1e-4
        torch.testing.assert_close(weight_shard.grad, ref_shard, rtol=tol, atol=tol)
    finally:
        table.destroy()


def test_symm_sharded_embedding_accum_dst_and_empty_rank():
    """Accumulating multiple calls into an FP32 destination handles empty token batches cleanly."""
    group = _init_dist_or_skip()
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)

    vocab = 64 * world_size
    hidden = 512
    g_w = torch.Generator(device="cuda").manual_seed(314)
    full_weight = torch.randn((vocab, hidden), dtype=torch.bfloat16, device="cuda", generator=g_w)
    dist.broadcast(full_weight, src=0, group=group)

    weight_shard, v_local = _shard_vocab_rows(full_weight, group)
    table = SymmShardedEmbedding.try_create(weight_shard, group, total_vocab=vocab)
    if table is None:
        pytest.skip("Symmetric memory rendezvous unavailable on this topology")

    try:
        g_tok = torch.Generator(device="cuda").manual_seed(500 + rank)
        # Rank 0 exercises an empty second microbatch to ensure barriers still complete across ranks.
        ids_list = [
            torch.randint(0, vocab, (48,), dtype=torch.long, device="cuda", generator=g_tok),
            (
                torch.empty((0,), dtype=torch.long, device="cuda")
                if rank == 0
                else torch.randint(
                    0, vocab, (32,), dtype=torch.long, device="cuda", generator=g_tok
                )
            ),
        ]
        grads_list = [
            torch.randn((ids.numel(), hidden), dtype=torch.bfloat16, device="cuda", generator=g_tok)
            for ids in ids_list
        ]

        outs = [
            symm_sharded_embedding(ids, weight_shard, table, accumulate_grad=True)
            for ids in ids_list
        ]
        for out, grad in reversed(list(zip(outs, grads_list))):
            out.backward(grad)
        assert weight_shard.grad is None

        fp32_dst = torch.full((v_local, hidden), 1.5, dtype=torch.float32, device="cuda")
        table.flush_grad(dst=fp32_dst, scale=0.5, accumulate=True)
        # Second flush after clean state is a safe no-op returning None.
        assert table.flush_grad(dst=fp32_dst) is None

        ref_weight = full_weight.detach().float().requires_grad_(True)
        for ids, grad in zip(ids_list, grads_list):
            if ids.numel() > 0:
                F.embedding(ids, ref_weight).backward(grad.float())
        ref_grad = (
            torch.zeros_like(ref_weight) if ref_weight.grad is None else ref_weight.grad.clone()
        )
        dist.all_reduce(ref_grad, op=dist.ReduceOp.SUM, group=group)
        ref_shard = 1.5 + 0.5 * ref_grad[rank * v_local : (rank + 1) * v_local]

        torch.testing.assert_close(fp32_dst, ref_shard, rtol=1e-4, atol=1e-4)
    finally:
        table.destroy()


def test_symm_sharded_embedding_cuda_graph_replay():
    """Standalone ``symm_sharded_embedding`` captures and replays across weight updates."""
    group = _init_dist_or_skip()
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)

    vocab = 64 * world_size
    hidden = 512
    seq_len = 64
    g_w = torch.Generator(device="cuda").manual_seed(808)
    full_weight = torch.randn((vocab, hidden), dtype=torch.bfloat16, device="cuda", generator=g_w)
    dist.broadcast(full_weight, src=0, group=group)

    weight_shard, v_local = _shard_vocab_rows(full_weight, group)
    table = SymmShardedEmbedding.try_create(weight_shard, group, total_vocab=vocab)
    if table is None:
        pytest.skip("Symmetric memory rendezvous unavailable on this topology")

    try:
        g_tok = torch.Generator(device="cuda").manual_seed(900 + rank)
        static_ids = torch.randint(
            0, vocab, (seq_len,), dtype=torch.long, device="cuda", generator=g_tok
        )
        static_grad = torch.randn(
            (seq_len, hidden), dtype=torch.bfloat16, device="cuda", generator=g_tok
        )
        static_dst = torch.zeros((v_local, hidden), dtype=torch.float32, device="cuda")

        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            static_dst.zero_()
            out_warm = symm_sharded_embedding(static_ids, weight_shard, table, grad_dst=static_dst)
            out_warm.backward(static_grad)
            table.mark_weight_stale()
            del out_warm
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()

        static_out = torch.empty((seq_len, hidden), dtype=torch.bfloat16, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            static_dst.zero_()
            out_g = symm_sharded_embedding(static_ids, weight_shard, table, grad_dst=static_dst)
            static_out.copy_(out_g)
            out_g.backward(static_grad)
            table.mark_weight_stale()

        for step in range(3):
            with torch.no_grad():
                delta = float(step + 1) * 0.25
                weight_shard.add_(delta)
                full_weight.add_(delta)
                static_grad.mul_(0.5)
            graph.replay()
            torch.cuda.synchronize()

            ref_out = F.embedding(static_ids, full_weight)
            torch.testing.assert_close(static_out, ref_out, rtol=0, atol=0)
            ref_weight = full_weight.detach().float().requires_grad_(True)
            F.embedding(static_ids, ref_weight).backward(static_grad.float())
            ref_grad = ref_weight.grad
            dist.all_reduce(ref_grad, op=dist.ReduceOp.SUM, group=group)
            ref_shard = ref_grad[rank * v_local : (rank + 1) * v_local]
            torch.testing.assert_close(static_dst, ref_shard, rtol=1e-4, atol=1e-4)
    finally:
        table.destroy()
