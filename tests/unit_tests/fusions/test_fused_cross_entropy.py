# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.ops.loss.fused_cross_entropy import fused_vocab_parallel_cross_entropy


class _FakeTPGroup:
    """Single-rank stand-in for a tensor-parallel group so no distributed init is needed."""

    def rank(self):
        return 0

    def size(self):
        return 1


@pytest.fixture
def single_rank_all_reduce(monkeypatch):
    """With one rank, all-reduce is the identity; skip torch.distributed entirely."""

    def fake_all_reduce(tensor, op=None, group=None):
        return tensor

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)


@pytest.fixture(autouse=True)
def _restore_rng_state():
    """Restore the global RNG after each test.

    The tests below seed the global generators. The CI bucket runs many test files in one
    process, so without this the fixed seed would leak into later, unseeded tests.
    """
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        yield


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_fused_cross_entropy_grad_matches_logits_dtype(single_rank_all_reduce, logits_dtype):
    """The backward must emit the gradient in the dtype the logits arrived in.

    A gradient of a different dtype makes autograd insert a full-size cast of the [s, b, v]
    gradient before the output layer's backward. This pins the dtype for fp32, bf16 and fp16
    logits so a regression to a hardcoded dtype fails for the two it would get wrong.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    logits = torch.randn(4, 2, 8, dtype=logits_dtype, device=device, requires_grad=True)
    target = torch.randint(0, 8, (4, 2), device=device)

    loss = fused_vocab_parallel_cross_entropy(logits, target, _FakeTPGroup())
    loss.sum().backward()

    assert logits.grad is not None
    assert logits.grad.dtype == logits_dtype
    assert logits.grad.shape == logits.shape


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_fused_cross_entropy_matches_torch_reference(single_rank_all_reduce, logits_dtype):
    """Loss and gradient agree with torch.nn.functional.cross_entropy on a single rank."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    logits = torch.randn(4, 2, 8, dtype=logits_dtype, device=device, requires_grad=True)
    target = torch.randint(0, 8, (4, 2), device=device)
    # Snapshot before the fused call: for fp32 logits the fused path's `.float()` is a no-op,
    # and its in-place subtract-max / exp would otherwise corrupt the reference input.
    ref_logits = logits.detach().clone().float().requires_grad_(True)

    loss = fused_vocab_parallel_cross_entropy(logits, target, _FakeTPGroup())
    loss.sum().backward()

    ref_loss = torch.nn.functional.cross_entropy(
        ref_logits.reshape(-1, 8), target.reshape(-1), reduction="none"
    ).reshape(4, 2)
    ref_loss.sum().backward()

    tols = (
        dict(rtol=1e-5, atol=1e-5) if logits_dtype == torch.float32 else dict(rtol=2e-2, atol=1e-2)
    )
    torch.testing.assert_close(loss.float(), ref_loss, **tols)
    torch.testing.assert_close(logits.grad.float(), ref_logits.grad, **tols)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("vocab_size", [127, 8195])
def test_fused_cross_entropy_large_vocab_and_argmax(
    single_rank_all_reduce, logits_dtype, vocab_size
):
    """Multi-tile vocab sizes, return_argmax (including ties), and out-of-bounds targets match PyTorch."""
    torch.manual_seed(42)
    logits = torch.randn(16, 2, vocab_size, dtype=logits_dtype, device="cuda")
    # Force an exact tie across tile boundaries on row 0 to verify lowest-index tie-breaking.
    if vocab_size > 4096:
        logits[0, 0, :] = -1.0
        logits[0, 0, 17] = 5.0
        logits[0, 0, 4113] = 5.0
    logits.requires_grad_(True)
    target = torch.randint(0, vocab_size, (16, 2), device="cuda")
    target[1, 0] = -100  # Out-of-bounds target must zero its gradient subtraction.

    ref_logits = logits.detach().clone().float().requires_grad_(True)
    ref_argmax = ref_logits.argmax(dim=-1)

    loss, argmax = fused_vocab_parallel_cross_entropy(
        logits, target, _FakeTPGroup(), return_argmax=True
    )
    grad_out = torch.randn_like(loss)
    loss.backward(grad_out)

    # Reference matching VocabParallelCrossEntropy semantics for out-of-bounds targets
    # (max_logits is detached in the log-sum-exp shift).
    log_probs = torch.log_softmax(ref_logits, dim=-1)
    in_bounds = (target >= 0) & (target < vocab_size)
    safe_target = torch.where(in_bounds, target, torch.zeros_like(target))
    gathered = log_probs.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
    max_logits = ref_logits.detach().max(dim=-1).values
    sum_exp = torch.exp(ref_logits - max_logits.unsqueeze(-1)).sum(dim=-1)
    ref_loss = torch.where(in_bounds, -gathered, torch.log(sum_exp))
    ref_loss.backward(grad_out)

    assert argmax is not None
    assert torch.equal(argmax, ref_argmax)
    tols = (
        dict(rtol=1e-4, atol=1e-4) if logits_dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    )
    torch.testing.assert_close(loss.float(), ref_loss, **tols)
    torch.testing.assert_close(logits.grad.float(), ref_logits.grad, **tols)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fused_cross_entropy_cuda_graph_capture_and_replay(single_rank_all_reduce):
    """Fused Triton cross entropy captures and replays cleanly inside a CUDA graph."""
    torch.manual_seed(7)
    static_src = torch.randn(32, 1, 5000, dtype=torch.float32, device="cuda")
    static_target = torch.randint(0, 5000, (32, 1), device="cuda")
    static_grad_out = torch.ones(32, 1, dtype=torch.float32, device="cuda")

    def run_once(src):
        logits = src.clone().requires_grad_(True)
        loss, argmax = fused_vocab_parallel_cross_entropy(
            logits, static_target, _FakeTPGroup(), return_argmax=True
        )
        loss.backward(static_grad_out)
        return loss, argmax, logits.grad

    eager_loss, eager_argmax, eager_grad = run_once(static_src)

    # Warmup before CUDA graph capture.
    for _ in range(2):
        run_once(static_src)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_loss, g_argmax, g_grad = run_once(static_src)
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(g_loss, eager_loss)
    assert torch.equal(g_argmax, eager_argmax)
    assert torch.equal(g_grad, eager_grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("vocab_size", [8, 5000])
def test_fused_cross_entropy_large_common_logit_offset(single_rank_all_reduce, vocab_size):
    """Shifting all logits by a large common constant preserves loss and gradients."""
    torch.manual_seed(11)
    # Row 0: uniform 1e8 (exact in FP32; previously wiped out log_sum in row_max + log_sum).
    # Row 1: integer logits in [-2, 2] shifted by 1e6 (ULP 0.0625, so base + 1e6 is exact).
    base = torch.zeros(2, 1, vocab_size, dtype=torch.float32, device="cuda")
    base[1] = torch.randint(-2, 3, (1, vocab_size), device="cuda").float()
    offsets = torch.tensor([[[1e8]], [[1e6]]], dtype=torch.float32, device="cuda")
    target = torch.randint(0, vocab_size, (2, 1), device="cuda")

    ref_logits = base.clone().requires_grad_(True)
    ref_loss = torch.nn.functional.cross_entropy(
        ref_logits.reshape(-1, vocab_size), target.reshape(-1), reduction="none"
    ).reshape(2, 1)
    ref_loss.sum().backward()

    shifted = (base + offsets).detach().requires_grad_(True)
    loss = fused_vocab_parallel_cross_entropy(shifted, target, _FakeTPGroup())
    loss.sum().backward()

    torch.testing.assert_close(loss, ref_loss, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(shifted.grad, ref_logits.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        shifted.grad.sum(dim=-1), torch.zeros(2, 1, device="cuda"), rtol=0, atol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fused_cross_entropy_all_neg_inf_first_tile(single_rank_all_reduce):
    """An all-(-inf) first vocabulary tile must not poison later finite tiles with NaN."""
    vocab_size = 8192  # Two BLOCK_V=4096 tiles.
    logits = torch.zeros(2, 1, vocab_size, dtype=torch.float32, device="cuda")
    logits[:, :, :4096] = float("-inf")
    logits[1, 0, 5000] = 2.0
    target = torch.tensor([[4096], [5000]], dtype=torch.long, device="cuda")

    ref_logits = logits.clone().requires_grad_(True)
    ref_loss = torch.nn.functional.cross_entropy(
        ref_logits.reshape(-1, vocab_size), target.reshape(-1), reduction="none"
    ).reshape(2, 1)
    ref_loss.sum().backward()

    logits.requires_grad_(True)
    loss, argmax = fused_vocab_parallel_cross_entropy(
        logits, target, _FakeTPGroup(), return_argmax=True
    )
    loss.sum().backward()

    assert torch.isfinite(loss).all()
    assert torch.isfinite(logits.grad).all()
    torch.testing.assert_close(loss, ref_loss, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(logits.grad, ref_logits.grad, rtol=1e-4, atol=1e-4)
    assert torch.equal(argmax, ref_logits.argmax(dim=-1))
