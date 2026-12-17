# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of a TE linear layer whose wgrad GEMM runs on a side stream next to its dgrad.

With ``te_wgrad_overlap.enable`` (what ``MCORE_DSV4_WQB_WGRAD_OVERLAP`` does to DSv4's wq_b),
the layer's backward forks a side stream before the dgrad GEMM, runs the wgrad GEMM (fused FP32
``main_grad`` accumulation) there, and joins right after. Replays under side-stream contention
must match bit for bit: output, input gradient and ``main_grad``.
``tests/unit_tests/extension/test_te_wgrad_overlap.py`` compares the layer before and after
``enable``, eagerly and in a CUDA graph.
"""

import importlib

import pytest
import torch

from megatron.core.enums import Fp8Recipe
from megatron.core.extensions import te_wgrad_overlap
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

pytestmark = [
    pytest.mark.internal,
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and HAVE_TE), reason="needs a GPU and Transformer Engine"
    ),
]

if HAVE_TE:
    import transformer_engine.pytorch as te

    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear

    _MXFP8 = bool(te.is_mxfp8_available())
else:
    _MXFP8 = False


@pytest.fixture(autouse=True)
def model_parallel(monkeypatch):
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    linear_module = importlib.import_module(te_wgrad_overlap._TE_LINEAR_MODULE)
    # Records the current function, so that teardown removes the wrapper enable() installs.
    monkeypatch.setattr(linear_module, "general_gemm", linear_module.general_gemm)
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    yield
    Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "precision",
    ["bf16", pytest.param("mxfp8", marks=pytest.mark.skipif(not _MXFP8, reason="needs SM10x"))],
)
def test_te_linear_with_wgrad_on_side_stream_replays(precision):
    """DSv4.1's wq_b (1280 input features, K-heavy dgrad) at 4096 tokens."""
    seeded()
    kwargs = {}
    if precision == "mxfp8":
        kwargs = dict(fp8="e4m3", fp8_recipe=Fp8Recipe.mxfp8, fp8_param=True)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=1280,
        num_attention_heads=8,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=True,
        **kwargs,
    )
    with get_fp8_context(config, 0, is_init=True):
        linear = TEColumnParallelLinear(
            1280,
            8192,
            config=config,
            init_method=init_method_normal(0.02),
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
    weight = linear.weight
    weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
    weight.grad_added_to_main_grad = False
    assert te_wgrad_overlap.enable(linear)

    class Step(torch.nn.Module):
        """One microbatch that starts a step (its wgrad overwrites main_grad)."""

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
        what=f"{precision} TEColumnParallelLinear with its wgrad on a side stream",
    )
    assert te_wgrad_overlap._current_scope() is None
