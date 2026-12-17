# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of an MXFP8 TE linear layer whose GEMMs read cached swizzled weight scales.

With ``MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE`` on, each replay starts a step (first microbatch), so
it refreshes the cache (TE's scale swizzle into a staging buffer and a copy into the persistent
buffers) before the forward GEMM, and the forward and dgrad GEMMs read the swizzled buffers.
Replays under side-stream contention must match bit for bit, outputs, input gradients and the
FP32 main gradient alike. ``tests/unit_tests/extension/test_mxfp8_weight_swizzle_cache.py``
compares the same layers with the switch off and on.
"""

import importlib

import pytest
import torch

from megatron.core.enums import Fp8Recipe
from megatron.core.extensions import mxfp8_weight_swizzle_cache as swizzle_cache
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fp8_utils import get_fp8_context, is_mxfp8tensor
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import init_method_normal
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_module_replays_bit_exact,
    seeded,
)
from tests.unit_tests.test_utilities import Utils

_IS_BLACKWELL = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10

pytestmark = [
    pytest.mark.internal,
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(
        not (_IS_BLACKWELL and HAVE_TE and swizzle_cache.HAVE_TE_MXFP8_SWIZZLE),
        reason="needs a Blackwell GPU and Transformer Engine with MXFP8 tensors",
    ),
]

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear


@pytest.fixture(autouse=True)
def model_parallel(monkeypatch):
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    monkeypatch.setattr(swizzle_cache, "MXFP8_WEIGHT_SWIZZLE_CACHE", True)
    for name in swizzle_cache._TE_MODULES:
        module = importlib.import_module(name)
        # Records the current function, so that teardown removes the wrapper the switch installs.
        monkeypatch.setattr(module, "quantize_weight", module.quantize_weight)
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    yield
    Utils.destroy_model_parallel()


def test_te_linear_with_cached_swizzled_weight_scales_replays():
    """DSv4.1's wq_b shape (narrow K: 40 row-wise scale columns) at 4096 tokens."""
    seeded()
    config = TransformerConfig(
        num_layers=1,
        hidden_size=1280,
        num_attention_heads=8,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        fp8="e4m3",
        fp8_recipe=Fp8Recipe.mxfp8,
        fp8_param=True,
        gradient_accumulation_fusion=True,
    )
    with get_fp8_context(config, 0, is_init=True):
        linear = TEColumnParallelLinear(
            1280,
            4096,
            config=config,
            init_method=init_method_normal(0.02),
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
    weight = linear.weight
    assert is_mxfp8tensor(weight)
    weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
    weight.grad_added_to_main_grad = False

    class Step(torch.nn.Module):
        """One step of one microbatch: refresh the cached scales, then forward."""

        def __init__(self):
            super().__init__()
            self.linear = linear

        def forward(self, x):
            self.linear.is_first_microbatch = True
            with get_fp8_context(config):
                return self.linear(x)[0]

    x = torch.randn(
        CONTENTION_TOKENS // 2, 2, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    assert_module_replays_bit_exact(
        Step(),
        (x,),
        replays=3,
        contention=True,
        what="TEColumnParallelLinear with cached swizzled MXFP8 weight scales",
    )
    cache = getattr(weight, swizzle_cache.CACHE_ATTR)
    assert cache.operand is not None and cache.operand._with_gemm_swizzled_scales
