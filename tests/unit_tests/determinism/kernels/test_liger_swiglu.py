# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay the released dense SwiGLU activation and its input gradient."""

import pytest
import torch

from megatron.core.ops.activation.backends import select_dense_swiglu
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Liger kernels need CUDA")
def test_liger_swiglu_replay():
    pytest.importorskip("liger_kernel.megatron")
    op = select_dense_swiglu("liger")
    x = torch.randn(128, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    assert_replays_bit_exact(
        op,
        (x,),
        grad_outputs={"out": torch.randn_like(x[..., :128])},
        contention=True,
        what="Liger SwiGLU",
    )
