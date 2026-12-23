# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the fused single-pass mHC kernels.

``fused_mhc_single_pass.py`` in ``megatron/bridge/models/deepseek/deepseek_v41/modeling`` runs
one hyper-connection sublayer in a few Triton kernels: the collapse of the residual streams
with their mixing coefficients, and the write-back of the sublayer output. Its backward sums
every gradient of the streams in one pass, the write-back's reaching it through a stash. Shapes
follow DeepSeek-V4.1: four streams, 4096 tokens, and a stream width that the kernels' launch
tiles divide.
"""

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.launch_on_gb200,
]

STREAMS, DIM, MIXES = 4, 1024, 24


def _sublayer(streams, pre_mix, weight, alpha_pre, alpha_post, alpha_res, bias, scale):
    """Collapse, a stand-in sublayer (a scaling), write-back; the outputs of a real sublayer."""
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import (
        fused_mhc_single_pass as kernels,
    )

    stash = kernels.ResidualGradStash()
    collapsed, pre, post, comb = kernels.SinglePassPreFunction.apply(
        streams,
        pre_mix,
        weight,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        STREAMS,
        1e-6,
        1e-6,
        1e-6,
        20,
        stash,
        None,
    )
    branch = (collapsed.float() * scale).to(collapsed.dtype)
    stash.active = True
    mixed = kernels.SinglePassBDAFunction.apply(comb, streams, post, branch, STREAMS, stash, None)
    return mixed, pre


def test_single_pass_sublayer_replay():
    """Streams, next collapse weights and the gradients of every input of one sublayer."""
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import (
        fused_mhc_single_pass as kernels,
    )

    seeded()
    tokens = CONTENTION_TOKENS
    width = STREAMS * DIM
    streams = torch.randn(1, tokens, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(MIXES, width, device="cuda") * width**-0.5
    if not kernels.single_pass_fast_supports(streams, STREAMS, weight):
        pytest.skip("the fused single-pass mHC kernels do not run on this device")
    inputs = {
        "streams": streams.requires_grad_(),
        "pre_mix": torch.rand(1, tokens, STREAMS, device="cuda").requires_grad_(),
        "weight": weight.requires_grad_(),
        "alpha_pre": torch.full((1,), 0.5, device="cuda").requires_grad_(),
        "alpha_post": torch.full((1,), 0.25, device="cuda").requires_grad_(),
        "alpha_res": torch.full((1,), 0.75, device="cuda").requires_grad_(),
        "bias": torch.randn(MIXES, device="cuda").requires_grad_(),
        "scale": torch.full((1,), 0.5, device="cuda").requires_grad_(),
    }
    _, grads = assert_replays_bit_exact(
        _sublayer,
        inputs,
        grad_outputs={
            "out[0]": torch.randn(1, tokens, width, device="cuda", dtype=torch.bfloat16),
            "out[1]": torch.randn(1, tokens, STREAMS, device="cuda"),
        },
        contention=True,
        what="fused single-pass mHC sublayer",
    )
    assert set(grads) == {f"in.{name}" for name in inputs}
