# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of Beam's attention output gate and router GEMM.

``modeling_beam.apply_output_gate`` (a ``jit_fuser`` function) gates the attention output with
``sigmoid(gate + bias)`` in FP32, with one bias per attention head; its backward reduces the bias
gradient over the tokens and the head width. ``modeling_beam.beam_router_gating_linear`` computes
the router logits with Torch GEMMs for an FP32 or FP64 router dtype and through Transformer
Engine's ``general_gemm`` for a lower one, with input, weight and bias gradients. Shapes follow
Beam-1.0-501B-A23B: hidden size 5120, 48 attention heads of width 128 and 256 routed experts.
"""

import pytest
import torch

from megatron.bridge.models.beam.modeling_beam import model as modeling_beam
from megatron.core.transformer.moe import moe_utils
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HIDDEN, HEADS, HEAD_DIM, EXPERTS = 5120, 48, 128, 256


def _randn(*shape: int, scale: float = 1.0, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return (torch.randn(*shape, device="cuda") * scale).to(dtype).requires_grad_()


@pytest.mark.parametrize("with_bias", [False, True], ids=("no_bias", "per_head_bias"))
def test_output_gate_replay(with_bias):
    seeded()
    width = HEADS * HEAD_DIM
    x = _randn(CONTENTION_TOKENS, 1, width)
    gate = _randn(CONTENTION_TOKENS, 1, width)
    bias = _randn(HEADS) if with_bias else None
    _, grads = assert_replays_bit_exact(
        modeling_beam.apply_output_gate,
        (x, gate, bias),
        grad_outputs={
            "out": torch.randn(CONTENTION_TOKENS, 1, width, device="cuda").to(torch.bfloat16)
        },
        contention=True,
        what=f"Beam attention output gate with_bias={with_bias}",
    )
    assert len(grads) == 2 + int(with_bias)


@pytest.mark.parametrize("with_bias", [False, True], ids=("no_bias", "bias"))
@pytest.mark.parametrize(
    "router_dtype,weight_dtype",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
    ids=(
        "fp32_router_fp32_weight",
        "fp32_router_bf16_weight",
        "bf16_router_bf16_weight",
        "bf16_router_fp32_weight",
    ),
)
def test_router_gating_linear_replay(router_dtype, weight_dtype, with_bias):
    if router_dtype is torch.bfloat16 and moe_utils.te_general_gemm is None:
        pytest.skip("Transformer Engine's general_gemm is not available")
    seeded()
    inp = _randn(CONTENTION_TOKENS, 1, HIDDEN)
    weight = _randn(EXPERTS, HIDDEN, scale=0.02, dtype=weight_dtype)
    bias = _randn(EXPERTS, scale=0.02, dtype=weight_dtype) if with_bias else None

    def gating(inp, weight, bias):
        return modeling_beam.beam_router_gating_linear(inp, weight, bias, router_dtype)

    out, grads = assert_replays_bit_exact(
        gating,
        (inp, weight, bias),
        grad_outputs={
            "out": torch.randn(CONTENTION_TOKENS, 1, EXPERTS, device="cuda").to(router_dtype)
        },
        contention=True,
        what=f"Beam router GEMM router_dtype={router_dtype} weight_dtype={weight_dtype} bias={with_bias}",
    )
    assert out["out"].dtype == router_dtype
    assert len(grads) == 2 + int(with_bias)
