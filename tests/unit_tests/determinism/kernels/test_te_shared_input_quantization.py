# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of two MXFP8 TE linears sharing one input quantization.

With ``te_shared_input_quantization.enable`` (``MCORE_DSV4_SHARED_INPUT_QUANT``), DSv4's wq_a
quantizes its input x into rows 128.. of buffers sized for [halo; x], and wkv, which reads the
128 halo rows followed by x's memory, quantizes only the halo rows (TE's quantize kernel) and
interleaves the two blocks' column-wise scale tiles (``torch.cat``). Replays under side-stream
contention must match bit for bit: both outputs, the input gradient and both FP32 main_grads.
``tests/unit_tests/extension/test_te_shared_input_quantization.py`` compares against the layers
quantizing separately.
"""

import importlib

import pytest
import torch

from megatron.core.enums import Fp8Recipe
from megatron.core.extensions import te_shared_input_quantization as shared_quant
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fp8_utils import get_fp8_context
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
        not (_IS_BLACKWELL and HAVE_TE and shared_quant.HAVE_TE_MXFP8),
        reason="needs a Blackwell GPU and Transformer Engine with MXFP8 tensors",
    ),
]

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TELinear

HEAD = 128


@pytest.fixture(autouse=True)
def model_parallel(monkeypatch):
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    linear_module = importlib.import_module(shared_quant._TE_LINEAR_MODULE)
    # Records the current function, so that teardown removes the wrapper enable() installs.
    monkeypatch.setattr(linear_module, "_linear_forward_impl", linear_module._linear_forward_impl)
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    yield
    shared_quant._state.armed = None
    Utils.destroy_model_parallel()


def test_shared_input_quantization_replays():
    """DSv4.1's projections at the proxy's per-rank rows (narrower hidden): wq_a [4096 + 128]
    rows behind the halo, 1024 -> 1280; wkv 1024 -> 512 over the whole buffer."""
    seeded()
    config = TransformerConfig(
        num_layers=1,
        hidden_size=1024,
        num_attention_heads=8,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        fp8="e4m3",
        fp8_recipe=Fp8Recipe.mxfp8,
        fp8_param=True,
        gradient_accumulation_fusion=True,
    )
    init_method = init_method_normal(0.02)
    with get_fp8_context(config, 0, is_init=True):
        wq_a = TELinear(
            1024,
            1280,
            parallel_mode="duplicated",
            config=config,
            init_method=init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            is_expert=False,
            tp_group=None,
        ).cuda()
        wkv = TEColumnParallelLinear(
            1024,
            512,
            config=config,
            init_method=init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
    for module in (wq_a, wkv):
        module.weight.main_grad = torch.zeros(
            module.weight.shape, dtype=torch.float32, device="cuda"
        )
        module.weight.grad_added_to_main_grad = False
    assert shared_quant.enable(wq_a, wkv, lambda x: HEAD)
    shares = []
    first = shared_quant._quantize_first

    def counting(shared, quantizer, x):
        out = first(shared, quantizer, x)
        shares.append(out is not None)
        return out

    class Projections(torch.nn.Module):
        """wq_a on rows HEAD.. of the buffer, wkv on the buffer; one output holding both (the
        harness backpropagates through the first output)."""

        def __init__(self):
            super().__init__()
            self.wq_a, self.wkv = wq_a, wkv

        def forward(self, buffer):
            for module in (self.wq_a, self.wkv):
                module.is_first_microbatch = True
            rows = buffer.shape[0] - HEAD
            with get_fp8_context(config):
                q, _ = self.wq_a(buffer[HEAD:].view(rows, 1, 1024))
                kv, _ = self.wkv(buffer)
            return torch.cat((q.reshape(-1), kv.reshape(-1)))

    buffer = torch.randn(
        CONTENTION_TOKENS + HEAD, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    shared_quant._quantize_first = counting
    try:
        assert_module_replays_bit_exact(
            Projections(),
            (buffer,),
            replays=3,
            contention=True,
            what="TE linears sharing one MXFP8 input quantization",
        )
    finally:
        shared_quant._quantize_first = first
    assert shares and all(shares), "every replay shares the quantization"
