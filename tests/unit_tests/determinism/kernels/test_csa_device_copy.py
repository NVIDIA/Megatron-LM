# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The copy kernel of MCORE_CSA2_COPY_KERNELS (megatron.core.ops.attention.csa.device_copy).

``copy_`` and ``clone`` must reproduce ``Tensor.copy_`` / ``Tensor.clone`` bit for bit (NaN
payloads, infinities, signed zeros; 8-, 4-, 2- and 1-byte words from the size and both addresses;
slices at the head, inside and at the tail of a buffer, as CSA2's shared-KV buffer is used),
leave every byte outside the destination untouched, fall back to ``Tensor.copy_`` for what the
kernel does not take, put a kernel node instead of a memcpy node into a captured CUDA graph, and
replay bit-exactly under contention and from a CUDA graph.
"""

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils import thd_utils
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

DTYPES = [torch.bfloat16, torch.float32, torch.float64, torch.int8, torch.int32, torch.bool]


def _kernels():
    pytest.importorskip("triton")
    from megatron.core.ops.attention.csa import device_copy

    return device_copy


def _source(shape, dtype):
    """Random values with NaN (two payloads), infinities and signed zeros in front."""
    if dtype == torch.bool:
        return torch.rand(shape, device="cuda") < 0.5
    if not dtype.is_floating_point:
        return torch.randint(-100, 100, shape, device="cuda").to(dtype)
    values = torch.randn(shape, device="cuda").to(dtype)
    flat = values.view(-1)
    special = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 0.0], device="cuda")
    count = min(flat.numel(), special.numel())
    flat[:count] = special[:count].to(dtype)
    if dtype in (torch.bfloat16, torch.float32) and flat.numel() > 5:
        # A NaN with another payload: copies must keep it.
        words = flat.view(torch.int16 if dtype == torch.bfloat16 else torch.int32)
        words[5] = 0x7F81 if dtype == torch.bfloat16 else 0x7F800001
    return values


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("numel", [1, 3, 7, 4096, 1_000_003])
@pytest.mark.parametrize("offset", [0, 1, 3])
def test_copy_matches_tensor_copy(dtype, numel, offset):
    """Into a slice of a larger buffer (odd offsets force 2- and 1-byte words): the copied bytes
    equal the source's and every other byte of the buffer is unchanged."""
    kernels = _kernels()
    seeded()
    src = _source((numel,), dtype)
    buffer = _source((numel + 9,), dtype)
    before = buffer.clone()
    kernels.copy_(buffer[offset : offset + numel], src)
    expected = before.clone()
    expected[offset : offset + numel].copy_(src)
    assert bytes_equal(buffer, expected)


@pytest.mark.parametrize("where", ["head", "tail"])
def test_shared_kv_buffer_head_and_tail(where):
    """CSA2's shared-KV buffer: [local rows; global rows] BF16 [*, 512], the local KV copied into
    the head (forward and backward) and the global KV into the tail (once per KV source)."""
    kernels = _kernels()
    seeded()
    local_rows, global_rows = 4224, 1024
    buffer = _source((local_rows + global_rows, 512), torch.bfloat16)
    rows = slice(0, local_rows) if where == "head" else slice(local_rows, None)
    src = _source((buffer[rows].shape[0], 512), torch.bfloat16)
    expected = buffer.clone()
    expected[rows].copy_(src)
    kernels.copy_(buffer[rows], src)
    assert bytes_equal(buffer, expected)


@pytest.mark.parametrize("shape", [(0,), (2, 0, 3), (), (5, 3)])
def test_clone_matches_tensor_clone(shape):
    kernels = _kernels()
    src = _source(shape, torch.int32) if shape else torch.tensor(7, device="cuda")
    out = kernels.clone(src)
    assert out.shape == src.shape and out.dtype == src.dtype and out.is_contiguous()
    assert out.data_ptr() != src.data_ptr() or src.numel() == 0
    assert bytes_equal(out, src.clone())


def test_fallbacks_keep_tensor_copy_semantics():
    """Non-contiguous, mixed-dtype, broadcasting and CPU copies take Tensor.copy_."""
    kernels = _kernels()
    seeded()
    src = _source((8, 6), torch.bfloat16)
    for dst, source in (
        (torch.empty(6, 8, device="cuda", dtype=torch.bfloat16).t(), src),  # strided dst
        (torch.empty(6, 8, device="cuda", dtype=torch.bfloat16), src.t()),  # strided src
        (torch.empty(8, 6, device="cuda", dtype=torch.float32), src),  # dtype conversion
        (torch.empty(8, 6, device="cuda", dtype=torch.bfloat16), src[:1]),  # broadcast
        (torch.empty(8, 6, dtype=torch.bfloat16), src),  # CPU destination
    ):
        assert not kernels.supported(dst, source)
        expected = dst.clone().copy_(source)
        kernels.copy_(dst, source)
        assert bytes_equal(dst, expected)


def _node_types(fn):
    """Node types of ``fn`` captured in one CUDA graph."""
    runtime = pytest.importorskip("cuda.bindings.runtime")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        fn()
    _, _, count = runtime.cudaGraphGetNodes(graph.raw_cuda_graph(), numNodes=0)
    _, nodes, _ = runtime.cudaGraphGetNodes(graph.raw_cuda_graph(), numNodes=count)
    types = [str(runtime.cudaGraphNodeGetType(node)[1]).split(".")[-1] for node in nodes]
    graph.instantiate()
    graph.replay()
    torch.cuda.synchronize()
    return types


def test_capture_holds_a_kernel_node_instead_of_a_memcpy_node():
    kernels = _kernels()
    src = _source((4224, 512), torch.bfloat16)
    buffer = torch.empty(4224 + 64, 512, device="cuda", dtype=torch.bfloat16)
    default = _node_types(lambda: buffer[:4224].copy_(src))
    fused = _node_types(lambda: kernels.copy_(buffer[:4224], src))
    assert any("Memcpy" in t for t in default), default
    assert not any("Memcpy" in t for t in fused) and any("Kernel" in t for t in fused), fused
    assert bytes_equal(buffer[:4224], src)


def test_replays_bit_exact_under_contention_and_from_a_graph():
    kernels = _kernels()
    seeded()
    src = _source((4224, 512), torch.bfloat16)

    def copy(source):
        out = torch.zeros(4224 + 64, 512, device="cuda", dtype=torch.bfloat16)
        kernels.copy_(out[64:], source)
        return out

    assert_replays_bit_exact(copy, (src,), backward=False, contention=True, what="copy kernel")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        copy(src)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = copy(src)
    for _ in range(3):
        captured.fill_(1)
        graph.replay()
        torch.cuda.synchronize()
        assert bytes_equal(captured, copy(src))


@pytest.mark.parametrize("on", [False, True])
def test_thd_utils_helpers_follow_the_switch(monkeypatch, on):
    """copy_into_, clone_metadata and lengths_with_padding_rows: the same bits off and on."""
    _kernels()
    monkeypatch.setattr(thd_utils, "COPY_KERNELS", on)
    seeded()
    src = _source((300, 64), torch.bfloat16)
    dst = torch.zeros(400, 64, device="cuda", dtype=torch.bfloat16)
    thd_utils.copy_into_(dst[50:350], src)
    assert bytes_equal(dst[50:350], src) and not dst[:50].any() and not dst[350:].any()
    prefix = torch.tensor([0, 113, 227], device="cuda", dtype=torch.int32)
    snapshot = thd_utils.clone_metadata(prefix)
    assert bytes_equal(snapshot, prefix) and snapshot.data_ptr() != prefix.data_ptr()
    lengths = torch.randint(0, 40, (257,), device="cuda", dtype=torch.int32)
    padding = torch.rand(257, device="cuda") < 0.2
    expected = lengths.clone().masked_fill_(padding, 1)
    got = thd_utils.lengths_with_padding_rows(lengths, padding)
    assert bytes_equal(got, expected) and got.data_ptr() != lengths.data_ptr()
    assert bytes_equal(thd_utils.lengths_with_padding_rows(lengths, None), lengths)
