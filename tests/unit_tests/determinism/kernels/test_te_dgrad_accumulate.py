# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of a TE linear layer whose dgrad GEMM accumulates into its input's other
gradients (``te_dgrad_accumulate``, which ``MCORE_DSV4_WQA_DGRAD_ACCUMULATE`` applies to DSv4's
Q down-projection, wq_a).

The input x is read by the routed Linear (DSv4.1's wq_a shape: 5120 -> 1280 features at 4096
tokens) and by a KV projection over [halo rows; x]; ``route_input_gradient`` hands the KV
projection's gradient (a row view of its dgrad) to wq_a's dgrad GEMM, which accumulates into it
(cuBLASLt beta = 1). Replays under side-stream contention must match bit for bit: outputs, the
input and halo gradients and both FP32 ``main_grad``s.
``tests/unit_tests/extension/test_te_dgrad_accumulate.py`` compares it with autograd's add,
eagerly and in a CUDA graph.
"""

import importlib

import pytest
import torch

from megatron.core.enums import Fp8Recipe
from megatron.core.extensions import te_dgrad_accumulate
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

    from megatron.core.extensions.transformer_engine import TELinear

    _MXFP8 = bool(te.is_mxfp8_available())
else:
    _MXFP8 = False


@pytest.fixture(autouse=True)
def model_parallel(monkeypatch):
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    linear_module = importlib.import_module(te_dgrad_accumulate._TE_LINEAR_MODULE)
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
def test_te_linear_dgrad_accumulating_into_other_gradients_replays(precision):
    """DSv4.1's wq_a (5120 -> 1280 features) and wkv (5120 -> 512 over 128 halo + 4096 rows)."""
    seeded()
    kwargs = {}
    if precision == "mxfp8":
        kwargs = dict(fp8="e4m3", fp8_recipe=Fp8Recipe.mxfp8, fp8_param=True)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=5120,
        num_attention_heads=8,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=True,
        **kwargs,
    )

    def linear(out_features):
        with get_fp8_context(config, 0, is_init=True):
            module = TELinear(
                5120,
                out_features,
                parallel_mode="duplicated",
                config=config,
                init_method=init_method_normal(0.02),
                bias=False,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                is_expert=False,
                tp_group=None,
            ).cuda()
        module.weight.main_grad = torch.zeros(
            module.weight.shape, dtype=torch.float32, device="cuda"
        )
        module.weight.grad_added_to_main_grad = False
        return module

    wq_a, wkv = linear(1280), linear(512)
    assert te_dgrad_accumulate.enable(wq_a)

    class Step(torch.nn.Module):
        """One microbatch that starts a step; one output: <q, gq> + <kv, gkv>, so that the
        upstream gradients are gq and gkv."""

        def __init__(self):
            super().__init__()
            self.wq_a, self.wkv = wq_a, wkv
            generator = torch.Generator(device="cuda").manual_seed(5)
            self.gq = torch.randn(
                CONTENTION_TOKENS, 1, 1280, device="cuda", generator=generator
            ).to(torch.bfloat16)
            self.gkv = torch.randn(
                CONTENTION_TOKENS + 128, 1, 512, device="cuda", generator=generator
            ).to(torch.bfloat16)

        def forward(self, x, halo_rows):
            self.wq_a.is_first_microbatch = self.wkv.is_first_microbatch = True
            with get_fp8_context(config):
                q, _ = self.wq_a(x)
                others, q = te_dgrad_accumulate.route_input_gradient(x, q)
                kv, _ = self.wkv(torch.cat((halo_rows, others)))
            return (q * self.gq).float().sum() + (kv * self.gkv).float().sum()

    x = torch.randn(CONTENTION_TOKENS, 1, 5120, device="cuda", dtype=torch.bfloat16)
    halo_rows = torch.randn(128, 1, 5120, device="cuda", dtype=torch.bfloat16)
    before = te_dgrad_accumulate.STATS["accumulated"]
    assert_module_replays_bit_exact(
        Step(),
        (x.requires_grad_(), halo_rows.requires_grad_()),
        replays=3,
        contention=True,
        what=f"{precision} TELinear accumulating its dgrad into the KV projection's",
    )
    assert te_dgrad_accumulate.STATS["accumulated"] - before == 3
    assert te_dgrad_accumulate._current_fold() is None
