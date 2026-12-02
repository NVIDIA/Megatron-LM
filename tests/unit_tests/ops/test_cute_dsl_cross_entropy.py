# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The CuTe DSL cross entropy against fp64 and the native fused cross entropy it replaces."""

import logging
import sys

import pytest
import torch
import torch.nn.functional as F

from megatron.core.models.backends import get_backend
from megatron.core.ops.loss import backends, cute_dsl_cross_entropy
from megatron.core.ops.loss.fused_cross_entropy import fused_vocab_parallel_cross_entropy
from tests.unit_tests.test_utilities import Utils

_LIBRARY = "cutlass.experimental.primitives"


def _needs_kernels():
    pytest.importorskip(_LIBRARY)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("needs an SM100+ GPU")


@pytest.fixture
def fresh_warnings(monkeypatch):
    """Each test sees the one-time fallback warnings again."""
    monkeypatch.setattr(cute_dsl_cross_entropy, "_warned_layouts", set())
    monkeypatch.setattr(cute_dsl_cross_entropy, "_engaged", False)
    cute_dsl_cross_entropy._kernels.cache_clear()
    yield
    cute_dsl_cross_entropy._kernels.cache_clear()


def test_cutlass_is_required_only_when_selected(monkeypatch):
    for module in ("cutlass", _LIBRARY):
        monkeypatch.setitem(sys.modules, module, None)  # any import attempt now fails
    assert backends.select_cross_entropy(True, "native") is backends._fused_ce
    with pytest.raises(ImportError, match="CuTe DSL vocab-parallel cross entropy requires"):
        backends.select_cross_entropy(True, "cute_dsl")


@pytest.mark.parametrize("backend", ["local", "transformer_engine", "inference_optimized"])
def test_provider_selects_cute_dsl_cross_entropy(backend):
    pytest.importorskip(_LIBRARY)
    provider = get_backend(
        backend, cross_entropy_loss_fusion=True, cross_entropy_fusion_impl="cute_dsl"
    )
    selected = provider.vocab_parallel_cross_entropy()
    assert selected is cute_dsl_cross_entropy.cute_dsl_cross_entropy


@pytest.mark.parametrize("vocab", [8, 1028, 8192 * 3, 262272])
def test_kernels_match_fp64(vocab):
    """Row max and target logit are exact; log-sum-exp and the gradient match fp64."""
    _needs_kernels()
    from megatron.core.ops.loss import cute_dsl_cross_entropy_kernels as kernels

    rows = 64
    generator = torch.Generator(device="cuda").manual_seed(vocab)
    x = torch.randn(rows, vocab, device="cuda", generator=generator) * 4
    t = torch.randint(0, vocab, (rows,), device="cuda", dtype=torch.int32, generator=generator)
    g = torch.rand(rows, device="cuda", generator=generator)
    original = x.clone()

    row_max, sum_exp, target_logit = kernels.fwd_stats(x, t)
    torch.testing.assert_close(x, original, atol=0, rtol=0)
    x64 = x.double()
    torch.testing.assert_close(row_max, x.max(-1)[0], atol=0, rtol=0)
    torch.testing.assert_close(target_logit, x.gather(1, t.long()[:, None])[:, 0], atol=0, rtol=0)
    lse = row_max.double() + sum_exp.double().log()
    torch.testing.assert_close(lse, torch.logsumexp(x64, -1), atol=1e-5, rtol=1e-6)

    expected = torch.softmax(x64, -1) * g.double()[:, None]
    expected[torch.arange(rows), t.long()] -= g.double()
    kernels.bwd_(x, lse.float(), g, t, g)
    torch.testing.assert_close(x.double(), expected, atol=1e-9, rtol=1e-4)


def test_kernels_take_no_rows():
    _needs_kernels()
    from megatron.core.ops.loss import cute_dsl_cross_entropy_kernels as kernels

    x = torch.empty(0, 1028, device="cuda")
    t = torch.empty(0, device="cuda", dtype=torch.int32)
    assert all(out.numel() == 0 for out in kernels.fwd_stats(x, t))
    kernels.bwd_(x, *(torch.empty(0, device="cuda") for _ in range(2)), t, x.new_empty(0))


@pytest.fixture(scope="module", params=[1, 2, 4], ids=["tp1", "tp2", "tp4"])
def ce_group(request):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    size = request.param
    if Utils.world_size < size or Utils.world_size % size:
        pytest.skip(f"needs a world size divisible by TP={size}")
    with Utils.interleaved_group(size) as group:
        yield group, Utils.rank % (Utils.world_size // size)


@pytest.mark.parametrize("vocab_shard", [1028, 32768])
@pytest.mark.parametrize("layout", ["contiguous", "transpose"])
def test_loss_and_gradients_match_native(ce_group, vocab_shard, layout):
    """Loss and logits gradient match the native fused path and an fp64 reference.

    ``transpose`` passes [b, s]-major labels and logits; the native path needs contiguous
    logits, so it gets a contiguous copy.
    """
    _needs_kernels()
    group, data_id = ce_group
    size, rank = group.size(), group.rank()
    generator = torch.Generator().manual_seed(1234 + data_id)
    full = (torch.randn(37, 3, vocab_shard * size, generator=generator) * 3).cuda()
    labels = torch.randint(vocab_shard * size, (37, 3), generator=generator).cuda()
    labels[0, 0], labels[0, 1] = 0, vocab_shard * size - 1
    labels[1::4] = -100
    # The [1, s] stride the loss transpose in compute_language_model_loss gives grad_output.
    upstream = torch.randn(3, 37, generator=generator).cuda().t()
    start, end = rank * vocab_shard, (rank + 1) * vocab_shard
    shard = full[..., start:end]

    def layout_of(tensor):
        if layout == "transpose":
            return tensor.transpose(0, 1).contiguous().transpose(0, 1)
        return tensor.clone()

    logits = layout_of(shard).requires_grad_(True)
    consumed = logits * 1  # the backward writes the gradient over its input
    loss = cute_dsl_cross_entropy.cute_dsl_cross_entropy(consumed, layout_of(labels), group)
    torch.testing.assert_close(consumed, shard, atol=0, rtol=0)
    gradient = torch.autograd.grad(loss, logits, upstream)[0]

    native_logits = shard.clone().requires_grad_(True)
    native = fused_vocab_parallel_cross_entropy(native_logits * 1, labels, group)
    native_grad = torch.autograd.grad(native, native_logits, upstream)[0]

    # The native convention: a label no rank owns (-100) has predicted logit 0 relative to
    # the row max, i.e. loss log-sum-exp minus max, and its gradient has no one-hot term.
    reference_logits = full.double().requires_grad_(True)
    owned = labels >= 0
    lse = torch.logsumexp(reference_logits, -1)
    target_logit = reference_logits.gather(-1, labels.clamp(min=0)[..., None])[..., 0]
    reference_grad = torch.autograd.grad(
        lse - target_logit * owned, reference_logits, upstream.double()
    )[0][..., start:end]
    with torch.no_grad():
        reference = lse - torch.where(owned, target_logit, reference_logits.amax(-1))

    assert loss.shape == labels.shape and loss.dtype == torch.float32
    assert gradient.dtype == torch.float32
    torch.testing.assert_close(loss.double(), reference, atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(loss, native, atol=1e-5, rtol=2e-6)
    torch.testing.assert_close(gradient.double(), reference_grad, atol=1e-9, rtol=1e-4)
    torch.testing.assert_close(gradient, native_grad, atol=1e-9, rtol=1e-4)


class _FakeTPGroup:
    """Single-rank stand-in for a tensor-parallel group so no distributed init is needed."""

    def rank(self):
        return 0

    def size(self):
        return 1


@pytest.fixture
def single_rank(monkeypatch):
    """With one rank, all-reduce is the identity; skip torch.distributed entirely."""
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None, group=None: None)
    return _FakeTPGroup()


@pytest.mark.parametrize(
    "make, reason",
    [
        (lambda x: x.bfloat16(), "torch.bfloat16, not torch.float32"),
        (lambda x: x[..., :1022].contiguous(), "not 16-byte aligned"),
    ],
    ids=["bf16", "unaligned"],
)
def test_unsupported_logits_fall_back_with_one_warning(
    fresh_warnings, single_rank, caplog, make, reason
):
    _needs_kernels()
    generator = torch.Generator().manual_seed(7)
    full = torch.randn(9, 2, 1028, generator=generator).cuda()
    labels = torch.randint(1022, (9, 2), generator=generator).cuda()
    with caplog.at_level(logging.WARNING, logger=cute_dsl_cross_entropy.__name__):
        losses = [
            cute_dsl_cross_entropy.cute_dsl_cross_entropy(make(full.clone()), labels, single_rank)
            for _ in range(2)
        ]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "--cross-entropy-fusion-impl cute_dsl" in warnings[0].getMessage()
    assert reason in warnings[0].getMessage()
    native = fused_vocab_parallel_cross_entropy(make(full.clone()), labels, single_rank)
    torch.testing.assert_close(losses[1], native, atol=0, rtol=0)


def test_kernel_path_logs_once(fresh_warnings, single_rank, caplog):
    """The first call on the kernels logs one WARNING naming the flag; later calls are quiet."""
    _needs_kernels()
    logits = torch.randn(5, 1, 1028, device="cuda")
    labels = torch.randint(1028, (5, 1), device="cuda")
    with caplog.at_level(logging.WARNING, logger=cute_dsl_cross_entropy.__name__):
        for _ in range(3):
            cute_dsl_cross_entropy.cute_dsl_cross_entropy(logits.clone(), labels, single_rank)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [
        "--cross-entropy-fusion-impl cute_dsl: the cross entropy runs on the single-pass "
        "CuTe DSL kernels."
    ]


def test_older_gpu_falls_back_with_one_warning(fresh_warnings, single_rank, caplog, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    logits = torch.randn(5, 1, 64, device="cuda")
    labels = torch.randint(64, (5, 1), device="cuda")
    native = fused_vocab_parallel_cross_entropy(logits.clone(), labels, single_rank)
    with caplog.at_level(logging.WARNING, logger=cute_dsl_cross_entropy.__name__):
        losses = [
            cute_dsl_cross_entropy.cute_dsl_cross_entropy(logits.clone(), labels, single_rank)
            for _ in range(2)
        ]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "needs an SM100 or newer GPU, found SM90" in warnings[0].getMessage()
    torch.testing.assert_close(losses[1], native, atol=0, rtol=0)


def test_cuda_graph_replay_matches_eager(ce_group):
    """Full-iteration CUDA graphs capture the loss; replays must match eager on new data."""
    _needs_kernels()
    target = backends.select_cross_entropy(True, "cute_dsl", cuda_graph_impl="full_iteration")
    group, data_id = ce_group
    size, rank = group.size(), group.rank()
    generator = torch.Generator().manual_seed(4321 + data_id)

    def sample():
        full = torch.randn(11, 3, 1028 * size, generator=generator)
        labels = torch.randint(1028 * size, (11, 3), generator=generator)
        labels[1::2] = -100
        return full[..., rank * 1028 : (rank + 1) * 1028].cuda(), labels.cuda()

    upstream = torch.randn(11, 3, generator=generator).cuda()

    def step(logits, labels):
        loss = target(logits * 1, labels, group)
        return loss, torch.autograd.grad(loss, logits, upstream)[0]

    logits, labels = sample()
    static_logits, static_labels = logits.requires_grad_(True), labels
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # compile the kernels and set up NCCL first
        for _ in range(2):
            step(static_logits, static_labels)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        static_loss, static_grad = step(static_logits, static_labels)
    for _ in range(2):
        logits, labels = sample()
        with torch.no_grad():
            static_logits.copy_(logits)
            static_labels.copy_(labels)
        graph.replay()
        expected_loss, expected_grad = step(logits.requires_grad_(True), labels)
        torch.testing.assert_close(static_loss, expected_loss)
        torch.testing.assert_close(static_grad, expected_grad)
