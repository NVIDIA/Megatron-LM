# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay grouped LoRA GEMM outputs and input/weight gradients bit-exactly."""

import pytest
import torch

from megatron.core.transformer.peft.shared_outer import PackedPerExpertLinear
from tests.unit_tests.determinism.kernels.harness import assert_module_replays_bit_exact, seeded


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_packed_expert_linear_replays(dtype):
    seeded()
    layer = PackedPerExpertLinear(
        4,
        64,
        128,
        init_method=torch.nn.init.normal_,
        device=torch.device("cuda"),
        dtype=dtype,
        pg_collection=None,
    )
    x = torch.randn(512, 64, device="cuda", dtype=dtype, requires_grad=True)
    assert_module_replays_bit_exact(
        layer, (x, [128, 0, 256, 128]), contention=True, what="shared-outer expert projection"
    )
