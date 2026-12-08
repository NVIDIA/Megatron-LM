# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay, partition, allocator, and gradient gates for canonical GDP."""

import os

import pytest
import torch
import triton
import triton.language as tl

from megatron.core.ssm.ops.gdp.batch_invariant import (
    GDPCache,
    _ordered_row_sum,
    append,
    l2_norm,
    prefill,
    train,
)
from megatron.core.ssm.ops.gdp.batch_invariant_mixer import _causal_conv as causal_conv
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def device_and_seed(monkeypatch):
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    seeded()


def inputs(batch, tokens, heads=24):
    def normalized(shape):
        return torch.nn.functional.normalize(torch.randn(shape, device="cuda"), dim=-1).bfloat16()

    return (
        normalized((batch, tokens, heads, 128)),
        normalized((batch, tokens, 3, heads, 128)),
        torch.randn(batch, tokens, 3, heads, 64, device="cuda", dtype=torch.bfloat16),
        -torch.rand(batch, tokens, heads, device="cuda") * 0.1,
        torch.rand(batch, tokens, 3, heads, device="cuda"),
    )


def exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("block_size", [16, 32])
def test_recurrence_replays_and_batch_partitions(block_size):
    xs = inputs(8, 513)
    expected, expected_cache = prefill(*xs, block_size=block_size)
    actual, state = train(*xs, block_size=block_size)
    exact(actual, expected)
    exact(state, expected_cache.state)
    alone, alone_state = train(*(x[:1].contiguous() for x in xs), block_size=block_size)
    exact(alone, expected[:1])
    exact(alone_state, state[:1])
    differentiable = tuple(x.requires_grad_() for x in inputs(2, 129, heads=4))
    assert_replays_bit_exact(
        lambda *args: train(*args, block_size=block_size),
        differentiable,
        contention=True,
        what="canonical GDP forward and backward",
    )


@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("batch,tokens,seed", [(8, 4096, 17), (1, 8193, 41)])
def test_long_uneven_prefill_chunks(block_size, batch, tokens, seed):
    # Rare rounding ties in factor sums and RHS arithmetic escaped shorter
    # tests. Exercise partial blocks followed by a long, multi-block append.
    torch.manual_seed(seed)
    xs = inputs(batch, tokens)
    initial = torch.randn(batch, 24, 128, 64, device="cuda") * 0.1
    expected, reference = prefill(*xs, block_size=block_size, initial_state=initial)
    cache = GDPCache.allocate(batch, 24, 128, 64, block_size=block_size)
    cache.state.copy_(initial)
    parts = []
    start = 0
    for width in (1, 5, 17, 7, 128, 29, 200, tokens - 387):
        parts.append(append(*(x[:, start : start + width].contiguous() for x in xs), cache))
        start += width
    exact(torch.cat(parts, 1), expected)
    for actual, wanted in zip(cache.tensors(), reference.tensors()):
        exact(actual, wanted)


@pytest.mark.parametrize("block_size", [16, 32])
def test_allocator_owned_cache(block_size):
    xs = inputs(2, 67, heads=4)
    size = GDPCache.storage_size(4, 128, 64, block_size)
    # Nonzero base offset represents a layer in the engine's state slab.
    slab = torch.zeros(3, 4, size, device="cuda", dtype=torch.float32)
    cache = GDPCache.from_storage(slab[1], 4, 128, 64, block_size)
    slots = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    chunks = []
    start = 0
    for width in (1, 5, 7, 31, 23):
        chunks.append(
            append(*(x[:, start : start + width].contiguous() for x in xs), cache, slots=slots)
        )
        start += width
    expected, ref = prefill(*xs, block_size=block_size)
    exact(torch.cat(chunks, 1), expected)
    for a, b in zip(cache.tensors(), ref.tensors()):
        exact(a[slots], b)
    # The allocator can save/restore the raw slab without knowing GDP fields.
    saved = slab[1].clone()
    append(*(x[:, :1].contiguous() for x in xs), cache, slots=slots)
    slab[1].copy_(saved)
    for a, b in zip(cache.tensors(), ref.tensors()):
        exact(a[slots], b)
    assert not slab[0].count_nonzero() and not slab[2].count_nonzero()


def test_convolution_replay_and_gradients():
    from causal_conv1d import causal_conv1d_fn

    x = torch.randn(2, 129, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(128, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    assert_replays_bit_exact(causal_conv, (x, w, bias), contention=True, what="canonical conv4")
    with pytest.raises(ValueError, match="slot mapping are inference-only"):
        causal_conv(x, w, bias, slots=torch.tensor([1, 0], device="cuda", dtype=torch.int32))
    with pytest.raises(AssertionError, match="BF16 convolution weights"):
        causal_conv(x, w.float(), bias)
    actual = causal_conv(x, w, bias)
    with torch.no_grad():
        exact(actual, causal_conv(x, w, bias))
        training = causal_conv1d_fn(x.transpose(1, 2), w, bias, activation="silu")
        exact(actual, training.transpose(1, 2))
    go = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, (x, w, bias), go)
    ox, ow, ob = (z.detach().float().requires_grad_() for z in (x, w, bias))
    acc = ob[None, None, :].expand_as(ox)
    for tap in range(4):
        shifted = torch.nn.functional.pad(ox, (0, 0, 3 - tap, 0))[:, : x.shape[1]]
        acc = acc + shifted * ow[:, tap]
    reference = torch.nn.functional.silu(acc)
    expected = torch.autograd.grad(reference, (ox, ow, ob), go.float())
    for a, b in zip(grads, expected):
        torch.testing.assert_close(a.float(), b.to(a.dtype).float(), rtol=0.02, atol=0.02)
    history = torch.zeros(2, 128, 4, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        decoded = torch.cat(
            [
                causal_conv(x[:, j : j + 1].contiguous(), w, bias, state=history)
                for j in range(x.shape[1])
            ],
            1,
        )
    exact(actual, decoded)


@pytest.mark.parametrize("block_size", [16, 32])
def test_prefill_writes_allocator_storage(block_size):
    """Parallel prefill must preserve the complete caller-owned cache and decode tail."""
    xs = inputs(2, 23, heads=4)
    initial = torch.randn(2, 4, 128, 64, device="cuda")
    expected, expected_cache = prefill(*xs, initial_state=initial, block_size=block_size)
    storage = torch.zeros(
        8, GDPCache.storage_size(4, 128, 64, block_size), device="cuda", dtype=torch.float32
    )
    cache = GDPCache.from_storage(storage, 4, 128, 64, block_size)
    too_small = GDPCache.from_storage(storage[:1], 4, 128, 64, block_size)
    with pytest.raises(ValueError, match="exceed cache capacity"):
        prefill(
            *xs,
            cache=too_small,
            initial_state=torch.ones_like(too_small.state),
            block_size=block_size,
        )
    assert not storage.count_nonzero()
    sentinel = torch.randn_like(storage[2:])
    storage[2:].copy_(sentinel)
    actual, returned = prefill(*xs, cache=cache, initial_state=initial, block_size=block_size)
    exact(storage[2:], sentinel)
    assert returned is cache
    exact(actual, expected)
    for a, b in zip(cache.tensors(), expected_cache.tensors()):
        exact(a[:2], b)
    one = tuple(x[:, :1].contiguous() for x in xs)
    exact(append(*one, cache), append(*one, expected_cache))


@pytest.mark.parametrize("with_bias", [False, True])
def test_packed_convolution_gradients(with_bias):
    """Native convolution gradients must respect packed sequence boundaries."""
    x = torch.randn(1, 517, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(128, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    bias = (
        torch.randn(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        if with_bias
        else None
    )
    offsets = [0, 1, 9, 129, 256, 517]
    cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    seq_idx = torch.bucketize(
        torch.arange(x.shape[1], device=x.device), cu[1:], right=True, out_int32=True
    )[None]
    variables = (x, weight, bias) if with_bias else (x, weight)
    assert_replays_bit_exact(
        lambda *args: causal_conv(*args, seq_idx=seq_idx),
        variables,
        contention=True,
        what="packed shared conv4 gradients",
    )
    actual = causal_conv(*variables, seq_idx=seq_idx)
    grad_output = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, variables, grad_output)
    reference_variables = tuple(v.detach().double().requires_grad_() for v in variables)
    rx, rw = reference_variables[:2]
    outputs = []
    for start, end in zip(offsets, offsets[1:]):
        segment = rx[:, start:end]
        acc = (
            reference_variables[2][None, None, :].expand_as(segment)
            if with_bias
            else torch.zeros_like(segment)
        )
        for tap in range(4):
            shifted = torch.nn.functional.pad(segment, (0, 0, 3 - tap, 0))[:, : end - start]
            acc = acc + shifted * rw[:, tap]
        outputs.append(torch.nn.functional.silu(acc))
    reference = torch.cat(outputs, 1)
    expected = torch.autograd.grad(reference, reference_variables, grad_output.double())
    for value, target in zip(gradients, expected):
        torch.testing.assert_close(
            value.float(), target.to(value.dtype).float(), rtol=0.02, atol=0.02
        )


@pytest.mark.parametrize("updates,block_size", [(1, 32), (3, 16), (3, 32)])
def test_packed_prefix_snapshots_and_restore(updates, block_size):
    """Snapshots preserve partial blocks and remain valid when graph hit counts change."""
    from megatron.core.ssm.ops.gdp.batch_invariant import append_packed
    from tests.unit_tests.ssm.test_gdp_batch_invariant_recurrence import inputs as recurrence_inputs

    prefix = recurrence_inputs(2, 7, 2, 32, 32, updates)
    xs = recurrence_inputs(1, 84, 2, 32, 32, updates)
    future = recurrence_inputs(1, 1, 2, 32, 32, updates)
    cache = GDPCache.allocate(3, 2, 32, 32, block_size=block_size)
    slots = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    append(*(x[:1, :5].contiguous() for x in prefix), cache, slots=slots[:1])
    append(*(x[1:].contiguous() for x in prefix), cache, slots=slots[1:])
    original = cache.snapshot(torch.arange(3, device="cuda"))
    cu = torch.tensor([0, 35, 84], device="cuda", dtype=torch.int32)
    ends = [1, 13, 35, 36, 64, 84]
    positions = torch.tensor(ends, device="cuda", dtype=torch.int32)
    count = torch.zeros(1, device="cuda", dtype=torch.int32)
    storage = torch.full(
        (len(ends), GDPCache.storage_size(2, 32, 32, block_size)),
        9.0,
        device="cuda",
        dtype=torch.float32,
    )
    snapshots = GDPCache.from_storage(storage, 2, 32, 32, block_size)

    def forward():
        return append_packed(
            *xs,
            cache,
            cu,
            slots,
            snapshots=snapshots,
            snapshot_positions=positions,
            snapshot_count=count,
        )

    expected = forward().clone()
    cache.restore(torch.arange(3, device="cuda"), original)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward()
    cache.restore(torch.arange(3, device="cuda"), original)
    count.fill_(len(ends))
    graph.replay()
    exact(output, expected)
    for index, end in enumerate(ends):
        lane = 0 if end <= 35 else 1
        start, prefix_length = (0, 5) if lane == 0 else (35, 7)
        history = tuple(
            torch.cat([p[lane : lane + 1, :prefix_length], x[:, start:end]], 1).contiguous()
            for p, x in zip(prefix, xs)
        )
        _, reference = prefill(*history, block_size=block_size)
        for actual, target in zip(snapshots.tensors(), reference.tensors()):
            exact(actual[index : index + 1], target)
        restored = GDPCache.allocate(1, 2, 32, 32, block_size=block_size)
        restored.restore(
            torch.tensor([0], device="cuda"),
            snapshots.snapshot(torch.tensor([index], device="cuda")),
        )
        resumed = append(*future, restored)
        complete, _ = prefill(
            *(
                torch.cat([past, next_token], 1).contiguous()
                for past, next_token in zip(history, future)
            ),
            block_size=block_size,
        )
        exact(resumed, complete[:, -1:])
    cache.restore(torch.arange(3, device="cuda"), original)
    count.zero_()
    storage.fill_(9.0)
    graph.replay()
    exact(output, expected)
    exact(storage, torch.full_like(storage, 9.0))


def test_convolution_more_than_65535_rows():
    """The launch grid must support the token counts produced by batched long sequences."""
    x = torch.ones(2, 32769, 24, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.ones(24, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    output = causal_conv(x, weight)
    expected = torch.full_like(output, torch.nn.functional.silu(torch.tensor(4.0)).item())
    for token in range(3):
        expected[:, token].fill_(torch.nn.functional.silu(torch.tensor(float(token + 1))).item())
    exact(output, expected)
    dx, dw = torch.autograd.grad(output.sum(), (x, weight))
    assert torch.isfinite(dx).all() and torch.isfinite(dw).all()
    exact(dx[:1], dx[1:])


def test_packed_convolution_input_offsets_beyond_int32():
    """Packed input rows need 64-bit addresses even when token counts fit int32."""
    from megatron.core.ssm.ops.common.causal_conv1d_varlen import (
        causal_conv1d_varlen_carry_states,
        causal_conv1d_varlen_fn,
    )

    if torch.cuda.mem_get_info()[0] < 16 * 2**30:
        pytest.skip("Large-offset regression requires 16 GiB of free GPU memory")
    channels, width = 32768, 4
    tokens = 2**31 // channels + 8
    guard = 2**31
    # Keep the old wrapped address inside a zero-filled guard allocation: an
    # unfixed kernel produces wrong history rather than an illegal GPU access.
    storage = torch.zeros(guard + tokens * channels, device="cuda", dtype=torch.bfloat16)
    x = storage[guard:].view(1, tokens, channels)
    x[0, -width:] = torch.arange(1, width + 1, device="cuda", dtype=x.dtype)[:, None]
    state = torch.zeros(1, channels, width, device="cuda", dtype=x.dtype)
    cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    state = causal_conv1d_varlen_carry_states(x[0], cu, state)
    exact(state[0], x[0, -width:].T)

    weight = torch.zeros(channels, width, device="cuda", dtype=x.dtype)
    weight[:, -1] = 1
    output = causal_conv1d_varlen_fn(x[0], weight, None, cu)
    expected = torch.nn.functional.silu(x[0, -width:].float()).to(x.dtype)
    exact(output[-width:], expected)


def test_packed_convolution_more_than_65535_token_tiles():
    """Token tiles run on grid X; 524,288 eight-token tiles exceed grid Y's limit."""
    from megatron.core.ssm.ops.common.causal_conv1d_varlen import causal_conv1d_varlen_fn

    tokens, channels, width = 524288, 16, 4
    x = torch.randn(tokens, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, width, device="cuda", dtype=torch.bfloat16)
    tail = 1000
    cu = torch.tensor([0, tokens - tail, tokens], device="cuda", dtype=torch.int32)
    output = causal_conv1d_varlen_fn(x, weight, None, cu)
    # Each row depends only on its own sequence, so short launches are exact references.
    head = torch.tensor([0, tail], device="cuda", dtype=torch.int32)
    exact(output[:tail], causal_conv1d_varlen_fn(x[:tail].contiguous(), weight, None, head))
    exact(output[-tail:], causal_conv1d_varlen_fn(x[-tail:].contiguous(), weight, None, head))
    xf, wf = x.float(), weight.float()
    acc = torch.zeros_like(xf)
    for j in range(width):
        shift = width - 1 - j
        acc[shift:] += xf[: tokens - shift] * wf[:, j]
    starts = torch.zeros(tokens, dtype=torch.bool, device="cuda")
    starts[tokens - tail : tokens - tail + width - 1] = True
    mask = ~starts
    torch.testing.assert_close(
        output[mask].float(), torch.nn.functional.silu(acc)[mask], atol=2e-2, rtol=2e-2
    )


def test_convolution_rejects_wrapping_offsets():
    """The pinned convolution kernel addresses elements with 32-bit unsigned offsets."""
    channels = 32768
    weight = torch.zeros(channels, 4, device="cuda", dtype=torch.bfloat16)
    # Token 131,072 times 32,768 channels is 2**32 and would wrap to row zero.
    x = torch.zeros(1, 1, channels, device="cuda", dtype=torch.bfloat16).expand(1, 131073, -1)
    with pytest.raises(ValueError, match="at most 2\\*\\*32 elements"):
        causal_conv(x, weight)


def test_cache_offsets_beyond_int32():
    """Slot indexing must promote before multiplying a large cache row stride."""
    from tests.unit_tests.ssm.test_gdp_batch_invariant_recurrence import inputs as recurrence_inputs

    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        pytest.skip("Large-offset regression requires 12 GiB of free GPU memory")
    slot = 2**31 // (128 * 128)
    cache = GDPCache.allocate(slot + 1, 1, 128, 128)
    reference = GDPCache.allocate(1, 1, 128, 128)
    xs = recurrence_inputs(1, 7, 1, 128, 128, 3)
    indices = torch.tensor([slot], device="cuda", dtype=torch.int32)
    expected = append(*xs, reference)
    actual = append(*xs, cache, slots=indices)
    exact(actual, expected)
    for value, target in zip(cache.tensors(), reference.tensors()):
        exact(value[slot : slot + 1], target)


def test_no_grad_and_initial_state_only_gradient():
    """Inference dispatch must preserve outputs and an initial-state-only backward."""
    from tests.unit_tests.ssm.test_gdp_batch_invariant_recurrence import inputs as recurrence_inputs

    xs = tuple(x.requires_grad_() for x in recurrence_inputs(1, 23, 2, 32, 32, 3))
    initial = torch.randn(1, 2, 32, 32, device="cuda", requires_grad=True)
    expected, expected_state = train(*xs, initial_state=initial, block_size=32)
    detached = tuple(x.detach() for x in xs)
    actual, actual_state = train(*detached, initial_state=initial, block_size=32)
    exact(actual, expected)
    exact(actual_state, expected_state)
    go = torch.randn_like(actual)
    gs = torch.randn_like(actual_state)
    expected_gradient = torch.autograd.grad((expected, expected_state), initial, (go, gs))[0]
    actual_gradient = torch.autograd.grad((actual, actual_state), initial, (go, gs))[0]
    exact(actual_gradient, expected_gradient)
    with torch.no_grad():
        inference, inference_state = train(*xs, initial_state=initial, block_size=32)
    exact(inference, expected)
    exact(inference_state, expected_state)
    no_inputs_require_grad, state = train(*detached, initial_state=initial.detach(), block_size=32)
    exact(no_inputs_require_grad, expected)
    exact(state, expected_state)


@pytest.mark.parametrize("block_size", [16, 32])
def test_bucketed_packed_training_replays_and_graph(block_size):
    """Length buckets preserve per-sequence arithmetic, gradients, and graph replay."""
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.ssm.ops.gdp.batch_invariant_mixer import _packed_plan, _packed_train
    from megatron.core.transformer.cuda_graphs import tree_map

    cu = torch.tensor([0, 5, 5, 14, 79], device="cuda", dtype=torch.int32)
    params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, max_seqlen_q=65)
    xs = tuple(x.requires_grad_() for x in inputs(1, 97, heads=4))
    plan = _packed_plan(params, 97)
    # Empty sequence 1 has no token IDs. Trailing padding belongs to sequence 4.
    expected_ids = torch.tensor(
        [0] * 5 + [2] * 9 + [3] * 65 + [4] * 18, device="cuda", dtype=torch.int32
    )
    exact(plan.seq_idx, expected_ids[None])
    assert sum(batch * width for batch, width in plan.buckets) < 2 * 97

    def forward(*args):
        return _packed_train(args, _packed_plan(params, 97), block_size)

    actual = forward(*xs)
    expected = torch.cat(
        [
            train(*(x[:, start:end].contiguous() for x in xs), block_size=block_size)[0]
            for start, end in [(0, 5), (5, 14), (14, 79), (79, 97)]
        ],
        dim=1,
    )
    exact(actual, expected)
    dy = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, xs, dy)
    for a, e in zip(actual_grads, torch.autograd.grad(expected, xs, dy)):
        torch.testing.assert_close(a, e, rtol=0.02, atol=0.02)
    assert_replays_bit_exact(forward, xs, contention=True, what="bucketed packed GDP")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        graph_xs = tuple(x.detach().clone().requires_grad_() for x in xs)
        warmup = forward(*graph_xs)
        torch.autograd.grad(warmup, graph_xs, dy)
        del warmup
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=capture_stream):
        captured = forward(*graph_xs)
        captured_grads = torch.autograd.grad(captured, graph_xs, dy)
    graph.replay()
    torch.cuda.synchronize()
    exact(captured, actual)
    for a, e in zip(captured_grads, actual_grads):
        exact(a, e)
    mapped = tree_map(lambda x: x.clone() if torch.is_tensor(x) else x, params)
    assert mapped._gdp_packed_plan is None
    assert _packed_plan(mapped, 97).source is mapped.cu_seqlens_q
    assert _packed_plan(params, 97) is plan
    cu[1] = 4
    assert _packed_plan(params, 97) is not plan


def test_large_batch_head_grid_forward_and_backward():
    # A bucket of 1,024 one-token sequences with 64 local heads crosses grid Y.
    b, h = 1024, 64

    def vector(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).requires_grad_()

    xs = (
        vector(b, 1, h, 16),
        vector(b, 1, 1, h, 16),
        vector(b, 1, 1, h, 16),
        torch.rand(b, 1, h, device="cuda", requires_grad=True),
        torch.rand(b, 1, 1, h, device="cuda", requires_grad=True),
    )
    actual, _ = train(*xs)
    dy = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, xs, dy)
    for sl in (slice(0, 1), slice(-1, None)):
        single = tuple(x[sl].detach().requires_grad_() for x in xs)
        expected, _ = train(*single)
        exact(actual[sl], expected)
        for grad, ref in zip(grads, torch.autograd.grad(expected, single, dy[sl])):
            exact(grad[sl], ref)


@pytest.mark.parametrize("block_size", [16, 32])
def test_segmented_training_preserves_state_and_gradients(monkeypatch, block_size):
    from megatron.core.ssm.ops.gdp import batch_invariant as gdp

    xs = tuple(x.requires_grad_() for x in inputs(2, 113, heads=2))
    initial = torch.randn(2, 2, 128, 64, device="cuda", requires_grad=True)
    with torch.no_grad():
        full_output, full_cache = prefill(
            *xs, initial_state=initial.detach(), block_size=block_size
        )
    expected = train(*xs, initial_state=initial, block_size=block_size)
    dy = tuple(torch.randn_like(y) for y in expected)
    grads = torch.autograd.grad(expected, (*xs, initial), dy)
    monkeypatch.setattr(gdp, "_BOUNDARY_TAPE_BYTES", 1)
    actual = train(*xs, initial_state=initial, block_size=block_size)
    for out, ref in zip(actual, expected):
        exact(out, ref)
    for grad, ref in zip(torch.autograd.grad(actual, (*xs, initial), dy), grads):
        exact(grad, ref)
    with torch.no_grad():
        segmented_output, cache = prefill(
            *xs, initial_state=initial.detach(), block_size=block_size
        )
    exact(segmented_output, full_output)
    for field, reference in zip(cache.tensors(), full_cache.tensors()):
        exact(field, reference)


def test_uniform_packed_training_uses_dense_views():
    """Equal-length sequences need neither input gathers nor output restoration."""
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.ssm.ops.gdp.batch_invariant_mixer import _packed_plan, _packed_train

    cu = torch.tensor([0, 17, 17, 34], device="cuda", dtype=torch.int32)
    params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu)
    plan = _packed_plan(params, 34)
    assert plan.gather is plan.valid is plan.restore is None
    xs = tuple(x.requires_grad_() for x in inputs(1, 34, heads=4))
    actual = _packed_train(xs, plan, 16)
    dense = tuple(x.view(2, 17, *x.shape[2:]) for x in xs)
    expected = train(*dense, block_size=16)[0].reshape_as(actual)
    exact(actual, expected)
    dy = torch.randn_like(actual)
    for a, e in zip(torch.autograd.grad(actual, xs, dy), torch.autograd.grad(expected, xs, dy)):
        exact(a, e)


@triton.jit
def _ordered_sum_probe(X, Out, C: tl.constexpr, PREPARED: tl.constexpr):
    rows, cols = tl.arange(0, C), tl.arange(0, C)
    values = tl.load(X + rows[:, None] * C + cols[None, :])
    tl.store(Out + cols, _ordered_row_sum(values, PREPARED))


@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("prepared", [False, True])
def test_ordered_factor_sum_cancellation(block_size, prepared):
    """Pin adjacent logical row pairs across preparation and decode layouts."""
    # Adjacent pairs cancel to zero; a sequential sum leaves one, while
    # pairing the large terms first preserves the small terms instead.
    rows = torch.tensor([2.0**26, 1.0, -(2.0**26), 1.0], device="cuda", dtype=torch.float32)
    values = rows.repeat(block_size // 4)[:, None].expand(-1, block_size).contiguous()
    actual = torch.empty(block_size, device="cuda", dtype=torch.float32)
    _ordered_sum_probe[(1,)](
        values, actual, block_size, prepared, num_warps=1 if prepared else 4, enable_fp_fusion=False
    )
    exact(actual, torch.zeros_like(actual))


def test_l2_norm_replays_and_partitions():
    """Pinned L2 norm replays bit-exactly and is invariant to batch and head slicing."""
    x = torch.randn(2, 65, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    assert_replays_bit_exact(
        l2_norm, (x,), contention=True, what="canonical GDP l2_norm forward and backward"
    )

    out = l2_norm(x)
    exact(l2_norm(x[:1].contiguous()), out[:1])
    exact(l2_norm(x[:, :, :2].contiguous()), out[:, :, :2])

    dy = torch.randn_like(out)
    dx = torch.autograd.grad(out, x, dy)[0]
    x_ref = x.detach().float().requires_grad_()
    y_ref = x_ref * torch.rsqrt(x_ref.square().sum(dim=-1, keepdim=True) + 1e-6)
    dx_ref = torch.autograd.grad(y_ref, x_ref, dy.float())[0]
    torch.testing.assert_close(out.float(), y_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dx.float(), dx_ref, rtol=2e-2, atol=2e-2)
