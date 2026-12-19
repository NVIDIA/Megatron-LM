# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact CuTe DSL RMSNorm forward and backward under contention."""

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="needs an SM100+ GPU",
)


@pytest.mark.parametrize("width", [10240, 3072])
@pytest.mark.parametrize("sm_margin", [0, 40])
def test_rmsnorm_cute_dsl_replays(width, sm_margin):
    pytest.importorskip("cutlass.experimental.primitives")
    from megatron.core.extensions import rmsnorm_cute_dsl_kernels as kernels

    generator = torch.Generator().manual_seed(width + sm_margin)
    x = torch.randn(4096, width, generator=generator).cuda().bfloat16()
    w = (torch.rand(width, generator=generator) + 0.5).cuda().bfloat16()
    dz = torch.randn(4096, width, generator=generator).cuda().bfloat16()

    def run(x, w, dz):
        y, rstd = kernels.rmsnorm_fwd(x, w, 1e-5, sm_margin, False)
        dx, dw = kernels.rmsnorm_bwd(dz, x, rstd, w, sm_margin, False)
        return y, rstd, dx, dw

    assert_replays_bit_exact(
        run,
        (x, w, dz),
        backward=False,
        replays=4,
        contention=True,
        what=f"CuTe DSL RMSNorm[N={width},sm_margin={sm_margin}]",
    )
