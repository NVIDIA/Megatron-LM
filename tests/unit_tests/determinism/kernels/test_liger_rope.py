# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay paired rotary embedding and its Q/K gradients under contention."""

import pytest
import torch

from megatron.core.ops.attention.rope.backends import select_paired_rope
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Liger kernels need CUDA")
def test_liger_rope_replay():
    pytest.importorskip("liger_kernel.ops.rope")
    op = select_paired_rope(True)
    qkv = torch.randn(128, 2, 12, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    freqs = torch.randn(128, 1, 1, 16, device="cuda").repeat(1, 1, 1, 2)
    assert_replays_bit_exact(
        lambda x: op(x[:, :, :8], x[:, :, 8:10], freqs, 1.0),
        (qkv,),
        grad_outputs={
            "out[0]": torch.randn_like(qkv[:, :, :8]),
            "out[1]": torch.randn_like(qkv[:, :, 8:10]),
        },
        contention=True,
        what="Liger paired RoPE",
    )
