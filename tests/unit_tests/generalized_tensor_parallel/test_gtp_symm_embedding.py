# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Distributed numerical and CUDA-graph tests for symmetric-memory GTPEmbeddingLookup."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    GTP_CONFIG,
    GTPEmbeddingLookup,
    GTPShardedParam,
    finalize_gtp_forward_counts,
    reset_gtp_state,
    update_gtp_config,
    wait_for_gtp_grad_reduction_on_current_stream,
)
from megatron.core.tensor_parallel.gtp_symm_embedding import (
    HAVE_SYMM_MEM,
    HAVE_TRITON,
    get_or_init_symm_embedding_state,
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


def _make_sharded_embedding_param(
    full_weight: torch.Tensor, group, *, enable_wgrad_accum: bool = False
) -> GTPShardedParam:
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    vocab, hidden = full_weight.shape
    v_local = (vocab + world_size - 1) // world_size
    padded = torch.zeros((v_local * world_size, hidden), dtype=full_weight.dtype, device="cuda")
    padded[:vocab].copy_(full_weight)
    shard = padded[rank * v_local : (rank + 1) * v_local].clone().contiguous()

    param = GTPShardedParam(shard, requires_grad=True)
    param.group = group
    param.pad_length = v_local * world_size - vocab
    param._wgrad_accum_enabled = enable_wgrad_accum
    param.main_grad = torch.zeros((v_local, hidden), dtype=torch.float32, device="cuda")
    return param


def test_symmetric_memory_embedding_default_off():
    assert ModelParallelConfig().symmetric_memory_embedding is False


@pytest.mark.parametrize("can_accum", [False, True])
@pytest.mark.parametrize("has_inflight_rs", [False, True])
def test_symm_embedding_defers_flush_when_gtp_rs_inflight(monkeypatch, can_accum, has_inflight_rs):
    """Inline symm-embedding flush defers to the fence when GTP wgrad RSes are in flight."""
    from types import SimpleNamespace

    from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
    from megatron.core.tensor_parallel import gtp_symm_embedding as symm_emb

    flushed = []
    fake_state = SimpleNamespace(grad_dirty=False)

    def _fake_backward(ids, grad_output):
        fake_state.grad_dirty = True

    fake_state.backward = _fake_backward

    monkeypatch.setattr(symm_emb, "_PENDING_SYMM_EMBED_GRADS", set())
    monkeypatch.setattr(symm_emb, "get_or_init_symm_embedding_state", lambda w: fake_state)
    monkeypatch.setattr(
        symm_emb,
        "flush_symm_embedding_grad",
        lambda w, *, calculate_per_token_loss, fire_grad_ready=True: flushed.append(w) or None,
    )
    monkeypatch.setattr(gtp, "has_inflight_wgrad_reduce_scatters", lambda: has_inflight_rs)

    window = SimpleNamespace(record_backward=lambda: None, ready_to_reduce=True)

    class _WeightStub:
        pass

    weight = _WeightStub()
    weight._can_accumulate_wgrad = lambda: can_accum
    weight._wgrad_accum_window = window
    weight._wgrad_accum_buf = None
    weight.main_grad = torch.zeros(4)

    symm_emb.symm_embedding_backward(
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, 4),
        weight,
        fake_state,
        calculate_per_token_loss=False,
    )

    if has_inflight_rs:
        assert flushed == []
        assert weight in symm_emb._PENDING_SYMM_EMBED_GRADS
    else:
        assert flushed == [weight]


def test_symm_embedding_capture_fence_flushes_deferred_grad_with_pending_rs(monkeypatch):
    """During CUDA-graph capture with a pending GTP RS, the GTP fence still flushes the
    deferred symmetric-memory embedding gradient into ``main_grad``."""
    from collections import defaultdict
    from types import SimpleNamespace

    from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
    from megatron.core.tensor_parallel import gtp_symm_embedding as symm_emb

    events = []

    class _FakeState:
        def __init__(self):
            self.grad_dirty = False
            self.world_size = 1
            self.accum = torch.zeros(4)

        def backward(self, ids, grad_output):
            self.accum.fill_(3.0)
            self.grad_dirty = True

        def flush_grad(self, dst=None, *, scale=1.0, accumulate=True, out_dtype=None):
            assert self.grad_dirty
            events.append("emb_flush")
            dst.add_(self.accum, alpha=scale)
            self.grad_dirty = False
            return dst

        def mark_weight_stale(self):
            events.append("emb_stale")

    fake_state = _FakeState()

    class _WeightStub:
        pass

    weight = _WeightStub()
    weight._can_accumulate_wgrad = lambda: False
    weight._wgrad_accum_window = SimpleNamespace(reset=lambda: events.append("window_reset"))
    weight._wgrad_accum_buf = None
    weight.main_grad = torch.zeros(4)
    weight._handle_megatron_grad_accum = lambda p: events.append("grad_ready")

    pending_rs = SimpleNamespace(_finalize_pending_wgrad_rs=lambda: events.append("gtp_rs_drain"))

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(wait_stream=lambda s: None)
    )
    monkeypatch.setattr(gtp, "_AG_STREAMS", {})
    monkeypatch.setattr(gtp, "_RS_STREAMS", {})
    monkeypatch.setattr(gtp, "wait_async_comms", lambda: None)
    monkeypatch.setattr(gtp, "_end_gather_iteration", lambda: events.append("end_gather"))
    monkeypatch.setattr(gtp, "_INFLIGHT_WGRAD_RS", defaultdict(list, {"chain": [pending_rs]}))
    monkeypatch.setattr(gtp, "_INFLIGHT_WGRAD_RS_AT_FENCE", [])
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", True)
    monkeypatch.setattr(symm_emb, "_SYMM_EMBED_STATES", {id(weight): fake_state})
    monkeypatch.setattr(symm_emb, "_PENDING_SYMM_EMBED_GRADS", set())

    symm_emb.symm_embedding_backward(
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, 4),
        weight,
        fake_state,
        calculate_per_token_loss=True,
    )
    # Flush was deferred because a GTP RS is in flight.
    torch.testing.assert_close(weight.main_grad, torch.zeros(4))
    assert weight in symm_emb._PENDING_SYMM_EMBED_GRADS

    gtp.wait_for_gtp_grad_reduction_on_current_stream()

    torch.testing.assert_close(weight.main_grad, torch.full((4,), 3.0))
    assert not symm_emb._PENDING_SYMM_EMBED_GRADS
    assert events.index("gtp_rs_drain") < events.index("emb_flush")
    assert "grad_ready" in events


@pytest.mark.parametrize("calculate_per_token_loss", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_symm_embedding_fwd_bwd_matches_reference(calculate_per_token_loss, dtype):
    group = _init_dist_or_skip()
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)

    reset_gtp_state()
    prev_ptl = GTP_CONFIG.calculate_per_token_loss
    update_gtp_config(calculate_per_token_loss=calculate_per_token_loss)
    try:
        # Use a vocab size not divisible by world_size to verify padding handling too.
        vocab = 257 * world_size + 3
        hidden = 1280
        seq_len = 256

        g_w = torch.Generator(device="cuda").manual_seed(1234)
        full_weight = torch.randn((vocab, hidden), dtype=dtype, device="cuda", generator=g_w)
        dist.broadcast(full_weight, src=0, group=group)

        g_tok = torch.Generator(device="cuda").manual_seed(5678 + rank)
        ids = torch.randint(
            0, vocab, (seq_len, 1), dtype=torch.long, device="cuda", generator=g_tok
        )
        # Inject repeated hot tokens across all ranks to stress concurrent remote atomics.
        ids[:16] = 0
        ids[16:32] = vocab - 1
        grad_out = torch.randn((seq_len, 1, hidden), dtype=dtype, device="cuda", generator=g_tok)

        param = _make_sharded_embedding_param(full_weight, group, enable_wgrad_accum=False)
        state = get_or_init_symm_embedding_state(param)
        if state is None:
            pytest.skip("Symmetric memory rendezvous unavailable on this topology")

        out = GTPEmbeddingLookup.apply(ids, param, True)
        out.backward(grad_out)

        # Exact forward match (bit-identical lookup in parameter dtype).
        ref_out = F.embedding(ids, full_weight)
        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)

        # Exact FP32 reference for gradient accumulation (our kernel accumulates directly in FP32
        # without intermediate BF16 rounding per rank).
        ref_weight = full_weight.detach().float().requires_grad_(True)
        F.embedding(ids, ref_weight).backward(grad_out.float())
        ref_grad_full = ref_weight.grad
        dist.all_reduce(ref_grad_full, op=dist.ReduceOp.SUM, group=group)
        if not calculate_per_token_loss:
            ref_grad_full.div_(world_size)

        v_local = param.shape[0]
        ref_padded = torch.zeros((v_local * world_size, hidden), dtype=torch.float32, device="cuda")
        ref_padded[:vocab].copy_(ref_grad_full)
        ref_shard = ref_padded[rank * v_local : (rank + 1) * v_local]

        torch.testing.assert_close(param.main_grad, ref_shard, rtol=1e-4, atol=1e-4)
    finally:
        update_gtp_config(calculate_per_token_loss=prev_ptl)
        reset_gtp_state()


def test_symm_embedding_mtp_multi_use_and_single_grad_ready():
    """Four forward+backward uses (main + 3 MTP depths) accumulate into FP32 symm_grad_buf and
    fire DDP's _grad_accum_hook exactly once when ready_to_reduce triggers."""
    group = _init_dist_or_skip()
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)

    reset_gtp_state()
    prev_ptl = GTP_CONFIG.calculate_per_token_loss
    update_gtp_config(calculate_per_token_loss=True)
    try:
        vocab = 128 * world_size
        hidden = 1024
        seq_len = 64

        g_w = torch.Generator(device="cuda").manual_seed(42)
        full_weight = torch.randn(
            (vocab, hidden), dtype=torch.bfloat16, device="cuda", generator=g_w
        )
        dist.broadcast(full_weight, src=0, group=group)

        param = _make_sharded_embedding_param(full_weight, group, enable_wgrad_accum=True)
        if get_or_init_symm_embedding_state(param) is None:
            pytest.skip("Symmetric memory rendezvous unavailable on this topology")

        hook_calls = 0

        def _grad_ready_hook():
            nonlocal hook_calls
            hook_calls += 1

        param._grad_accum_hook = _grad_ready_hook

        module = torch.nn.Module()
        module.register_parameter("weight", param)

        g_tok = torch.Generator(device="cuda").manual_seed(100 + rank)
        ids_list = [
            torch.randint(0, vocab, (seq_len,), dtype=torch.long, device="cuda", generator=g_tok)
            for _ in range(4)
        ]
        grads_list = [
            torch.randn((seq_len, hidden), dtype=torch.bfloat16, device="cuda", generator=g_tok)
            for _ in range(4)
        ]

        outs = []
        for ids in ids_list:
            param.record_wgrad_forward()
            outs.append(GTPEmbeddingLookup.apply(ids, param, True))

        finalize_gtp_forward_counts(module)

        for out, g in reversed(list(zip(outs, grads_list))):
            out.backward(g)

        wait_for_gtp_grad_reduction_on_current_stream()
        assert hook_calls == 1

        ref_weight = full_weight.detach().float().requires_grad_(True)
        for ids, g in zip(ids_list, grads_list):
            F.embedding(ids, ref_weight).backward(g.float())
        ref_grad = ref_weight.grad
        dist.all_reduce(ref_grad, op=dist.ReduceOp.SUM, group=group)
        v_local = param.shape[0]
        ref_shard = ref_grad[rank * v_local : (rank + 1) * v_local]

        torch.testing.assert_close(param.main_grad, ref_shard, rtol=1e-4, atol=1e-4)
    finally:
        update_gtp_config(calculate_per_token_loss=prev_ptl)
        reset_gtp_state()


@pytest.mark.parametrize("with_pending_rs", [False, True])
def test_symm_embedding_cuda_graph_capture_and_weight_update_replay(with_pending_rs):
    """Capturing forward + backward + fence in a CUDA graph replays accurately across weight
    updates with no stale shards or signal-pad drift (both inline and deferred-to-fence)."""
    from types import SimpleNamespace

    from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp

    group = _init_dist_or_skip()
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)

    reset_gtp_state()
    prev_ptl = GTP_CONFIG.calculate_per_token_loss
    update_gtp_config(calculate_per_token_loss=True)
    try:
        vocab = 64 * world_size
        hidden = 512
        seq_len = 64

        g_w = torch.Generator(device="cuda").manual_seed(999)
        full_weight = torch.randn(
            (vocab, hidden), dtype=torch.bfloat16, device="cuda", generator=g_w
        )
        dist.broadcast(full_weight, src=0, group=group)
        param = _make_sharded_embedding_param(full_weight, group, enable_wgrad_accum=False)
        if get_or_init_symm_embedding_state(param) is None:
            pytest.skip("Symmetric memory rendezvous unavailable on this topology")

        g_tok = torch.Generator(device="cuda").manual_seed(77 + rank)
        static_ids = torch.randint(
            0, vocab, (seq_len,), dtype=torch.long, device="cuda", generator=g_tok
        )
        static_grad = torch.randn(
            (seq_len, hidden), dtype=torch.bfloat16, device="cuda", generator=g_tok
        )

        drained_pending_rs = []

        def _queue_pending_rs():
            if with_pending_rs:
                gtp._INFLIGHT_WGRAD_RS["pending_symm_cg_test"].append(
                    SimpleNamespace(
                        _finalize_pending_wgrad_rs=lambda: drained_pending_rs.append(True)
                    )
                )

        # Warmup on the capture stream initializes symmetric windows and compiles Triton kernels
        # without leaving autograd leaf references pinned to the default stream.
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            param.main_grad.zero_()
            out_warm = GTPEmbeddingLookup.apply(static_ids, param, True)
            _queue_pending_rs()
            out_warm.backward(static_grad)
            wait_for_gtp_grad_reduction_on_current_stream()
            del out_warm
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()

        static_out = torch.empty((seq_len, hidden), dtype=torch.bfloat16, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            param.main_grad.zero_()
            out_g = GTPEmbeddingLookup.apply(static_ids, param, True)
            static_out.copy_(out_g)
            _queue_pending_rs()
            out_g.backward(static_grad)
            wait_for_gtp_grad_reduction_on_current_stream()

        if with_pending_rs:
            assert len(drained_pending_rs) == 2

        for step in range(3):
            # Simulate optimizer step mutating the sharded weights between graph replays.
            with torch.no_grad():
                delta = float(step + 1) * 0.25
                param.add_(delta)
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
            v_local = param.shape[0]
            ref_shard = ref_grad[rank * v_local : (rank + 1) * v_local]
            torch.testing.assert_close(param.main_grad, ref_shard, rtol=1e-4, atol=1e-4)
    finally:
        update_gtp_config(calculate_per_token_loss=prev_ptl)
        reset_gtp_state()
