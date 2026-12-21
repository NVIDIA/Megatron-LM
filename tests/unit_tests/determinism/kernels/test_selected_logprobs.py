# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay local selected-token reductions and check them against a full vocabulary."""

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_selected_logprobs(dtype: torch.dtype) -> None:
    """Exercise a partial last tile, off-shard labels and an in-place gradient."""
    pytest.importorskip("triton")
    from megatron.core.ops.loss import selected_logprobs

    rows, width = 129, 18992
    logits = torch.randn(rows, 2 * width, dtype=dtype, device="cuda")
    logits[:, 0] = -torch.inf
    labels = torch.arange(rows, device="cuda") % 2 + width - 1
    go = torch.randn(rows, device="cuda")
    mask = labels >= width
    target = labels.masked_fill(mask, 0)
    shard = logits[:, :width].contiguous()
    reference = logits.float().requires_grad_()
    loss = reference.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
    (grad,) = torch.autograd.grad(loss, reference, go)
    other = logits[:, width:].float().logsumexp(-1)

    def run(x):
        local = selected_logprobs.local_logsumexp(x)
        selected_logprobs.selected_logprobs_backward(
            x, torch.logaddexp(local, other), target, mask, go, x
        )
        return local, x

    assert_replays_bit_exact(run, (shard,), backward=False, contention=True)
    local, result = run(shard.clone())
    torch.testing.assert_close(local, shard.float().logsumexp(-1))
    torch.testing.assert_close(result, grad[:, :width].to(dtype))


def test_zero_gradient_on_nonfinite_row() -> None:
    """A masked-out token must not introduce NaNs into the output projection's gradients."""
    pytest.importorskip("triton")
    from megatron.core.ops.loss import selected_logprobs

    x = torch.full((1, 4097), -torch.inf, device="cuda", dtype=torch.bfloat16)
    target = torch.zeros(1, device="cuda", dtype=torch.long)
    go = torch.zeros(1, device="cuda")
    lse = selected_logprobs.local_logsumexp(x)
    selected_logprobs.selected_logprobs_backward(x, lse, target, target.bool(), go, x)
    assert torch.equal(x, torch.zeros_like(x))
