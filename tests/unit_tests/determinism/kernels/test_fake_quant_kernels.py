# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay determinism tests for the MXFP4 MoE expert fake-quant Triton kernel."""

from unittest.mock import patch

import pytest
import torch

from megatron.core.quantization import fake_quant
from megatron.core.quantization.fake_quant import fake_quant_mxfp4
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
    pytest.mark.single_rank,
]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(2048, 256), (8, 256, 512)], ids=["2d", "3d"])
@pytest.mark.parametrize("in_place", [False, True], ids=["out_of_place", "in_place"])
def test_fake_quant_mxfp4_triton_replays(dtype, shape, in_place):
    """Repeated GPU launches of fake_quant_mxfp4 produce byte-identical outputs."""
    if not fake_quant.HAVE_TRITON:
        pytest.skip("requires Triton")
    seeded()
    x = torch.randn(shape, device="cuda", dtype=dtype)
    # Include signed zeros and exact E2M1 half-way ties to check bit-pattern stability.
    x.view(-1)[::37] = -0.0
    x.view(-1)[1::37] = 0.0
    x.view(-1)[2::37] = 0.25

    def run(inp):
        if in_place:
            return fake_quant_mxfp4(inp, out=inp)
        return fake_quant_mxfp4(inp)

    with patch.object(
        fake_quant, "_fake_quant_mxfp4_torch", wraps=fake_quant._fake_quant_mxfp4_torch
    ) as fallback_fn:
        outputs, _ = assert_replays_bit_exact(
            run,
            (x,),
            replays=4,
            backward=False,
            contention=True,
            what=f"fake_quant_mxfp4[{dtype=}, {shape=}, {in_place=}]",
        )
        # On CUDA with Triton available, every replay must run _fake_quant_mxfp4_kernel,
        # never falling back to the PyTorch reference implementation.
        assert fallback_fn.call_count == 0

    # Out-of-place and in-place results must be byte-identical as well.
    if in_place:
        ref = fake_quant_mxfp4(x.clone())
        assert bytes_equal(outputs["out"], ref)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_convert_main_param_to_model_param_fused_replays(out_dtype):
    """Fused FP32 -> QDQ BF16/FP16 master-to-model conversion replays bit-exactly."""
    from megatron.core.quantization.fake_quant import (
        MOE_EXPERT_FAKE_QUANT_ATTR,
        convert_main_param_to_model_param,
    )

    if not fake_quant.HAVE_TRITON:
        pytest.skip("requires Triton")
    seeded()
    master = torch.randn(1024, 256, device="cuda", dtype=torch.float32)
    master[:, 0] = 6.0
    master[:, 1] = 0.2501  # probes FP32-first rounding (0.5 vs 0.0 under BF16-first)
    param = torch.nn.Parameter(torch.empty_like(master, dtype=out_dtype))
    setattr(param, MOE_EXPERT_FAKE_QUANT_ATTR, "mxfp4")

    def run(src):
        dst = torch.empty(src.shape, device=src.device, dtype=out_dtype)
        return convert_main_param_to_model_param(src, dst, param=param)

    outputs, _ = assert_replays_bit_exact(
        run,
        (master,),
        replays=4,
        backward=False,
        contention=True,
        what=f"convert_main_param_to_model_param[fp32->{out_dtype}]",
    )
    assert bytes_equal(outputs["out"], fake_quant_mxfp4(master).to(out_dtype))
    assert outputs["out"][0, 1].item() == 0.5
