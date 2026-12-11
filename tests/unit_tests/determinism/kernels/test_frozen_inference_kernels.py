# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact single-pass frozen-encoder RoPE and SwiGLU kernels under contention."""

import pytest
import torch

from megatron.core.fusions import fused_frozen_inference as fusion
from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and fusion.HAVE_TRITON), reason="needs CUDA and Triton"
)

REPLAYS = 4


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_frozen_rope_replays(dtype):
    generator = torch.Generator().manual_seed(4099)
    tokens, heads, dim = 4099, 16, 128
    # The frozen attention split returns the query as a per-head strided view of the QKV
    # projection, so the kernel reads it through token and head strides.
    mixed = (torch.randn(tokens, 1, heads, 3 * dim, generator=generator) * 4).to("cuda", dtype)
    freqs = (torch.randn(tokens, 1, 1, dim, generator=generator) * 50).cuda()

    def run(mixed, freqs):
        with torch.no_grad():
            return _apply_rotary_pos_emb_bshd(
                mixed[..., dim : 2 * dim],
                freqs,
                rotary_interleaved=True,
                frozen_inference_fusion=True,
            )

    fused = fusion.fused_frozen_inference_statistics()["rope"]
    outputs, _ = assert_replays_bit_exact(
        run,
        (mixed, freqs),
        replays=REPLAYS,
        backward=False,
        contention=True,
        what=f"frozen interleaved RoPE[dtype={dtype}]",
    )
    # Every replay ran the fused kernel rather than the unfused reference.
    assert fusion.fused_frozen_inference_statistics()["rope"] == fused + REPLAYS
    assert outputs["out"].shape == (tokens, 1, heads, dim) and outputs["out"].dtype == dtype


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_frozen_swiglu_replays(dtype):
    generator = torch.Generator().manual_seed(1793)
    # 2 * 1793 columns leave a partial 1024-wide tile in each half.
    x = (torch.randn(37, 3, 2 * 1793, generator=generator) * 4).to("cuda", dtype)

    def run(x):
        with torch.no_grad():
            return fusion.fused_swiglu(x)

    fused = fusion.fused_frozen_inference_statistics()["swiglu"]
    outputs, _ = assert_replays_bit_exact(
        run,
        (x,),
        replays=REPLAYS,
        backward=False,
        contention=True,
        what=f"frozen SwiGLU[dtype={dtype}]",
    )
    assert fusion.fused_frozen_inference_statistics()["swiglu"] == fused + REPLAYS
    assert outputs["out"].shape == (37, 3, 1793) and outputs["out"].dtype == dtype
