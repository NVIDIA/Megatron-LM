# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_fused_mhc.py
# Source license: Apache-2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""mHC dispatch and CPU fallback. test_ernie55_mhc_mtp covers the FP64 math."""

import dataclasses
import math
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.ernie.modeling_ernie55 import fused_dispatch, fused_mhc
from megatron.bridge.models.ernie.modeling_ernie55.hyper_connection import (
    Ernie55HyperConnectionModule,
    ernie55_h_post_bda,
    ernie55_h_post_bda_dispatch,
    ernie55_sinkhorn,
    use_ernie55_hyper_connections,
)
from megatron.core.transformer.hyper_connection import HyperConnectionModule
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.bridge.ernie.ernie55_test_utils import assert_lazy_triton_import

pytestmark = pytest.mark.unit

HIDDEN = 32
STREAMS = 4
ITERATIONS = 20


@dataclasses.dataclass
class _MhcConfig(TransformerConfig):
    """Megatron-Core's config plus the one ERNIE field the hyper-connection module reads."""

    ernie_fused_mhc: bool = False


def _module(*, fused: bool, seed: int = 0, channels=HIDDEN, iterations=ITERATIONS):
    config = _MhcConfig(
        num_layers=1,
        hidden_size=channels,
        num_attention_heads=4,
        enable_mhc_connections=True,
        mhc_num_residual_streams=STREAMS,
        mhc_sinkhorn_iterations=iterations,
        use_cpu_initialization=True,
        ernie_fused_mhc=fused,
    )
    module = HyperConnectionModule(config, layer_number=1)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        weight = module.mapping_proj.weight
        weight.copy_(torch.randn(weight.shape, generator=generator) / math.sqrt(weight.shape[1]))
        module.bias.copy_(torch.randn(module.bias.shape, generator=generator))
        for alpha in (module.alpha_pre, module.alpha_post, module.alpha_res):
            alpha.copy_(0.6 + 0.3 * torch.rand(1, generator=generator))
    use_ernie55_hyper_connections(module)
    return module


@pytest.mark.parametrize("fused", [False, True])
def test_operation_slots_follow_the_flag(fused):
    eager_slot = ernie55_h_post_bda_dispatch if fused else ernie55_h_post_bda
    converted = _module(fused=fused)
    assert type(converted) is Ernie55HyperConnectionModule
    assert converted._ernie_fused_mhc is fused
    assert converted._h_post_bda_op is eager_slot
    assert converted._sinkhorn_op is ernie55_sinkhorn
    assert converted._proj_rms_compute_h_op is None
    direct = Ernie55HyperConnectionModule(converted.config, layer_number=1)
    assert direct._ernie_fused_mhc is fused
    assert direct._h_post_bda_op is eager_slot


def test_fused_mhc_imports_triton_lazily():
    assert_lazy_triton_import(fused_mhc.__file__)


def _cuda_like(dtype=torch.float32):
    """A stand-in with the attributes the eligibility check reads, for checks past the device test on CPU."""
    return SimpleNamespace(is_cuda=True, dtype=dtype, device=torch.device("cuda", 0))


@pytest.mark.parametrize(
    "streams, n, operands, expected",
    [
        (torch.zeros(2, 8), 4, {}, "not on a CUDA device"),
        (_cuda_like(torch.float16), 4, {}, "stream dtype"),
        (_cuda_like(), 3, {}, "3 residual streams"),
        (_cuda_like(), 16, {}, "16 residual streams"),
        (_cuda_like(), 4, {"bias": torch.zeros(8)}, "layer output bias"),
        (_cuda_like(), 4, {"fp32_operands": (_cuda_like(torch.bfloat16),)}, "must be fp32"),
        (_cuda_like(), 4, {"fp32_operands": (torch.zeros(1),)}, "must be fp32"),
        (_cuda_like(), 4, {"layer_output": _cuda_like(torch.int32)}, "layer output dtype"),
    ],
    ids=["cpu", "fp16-streams", "n3", "n16", "bias", "bf16-param", "cpu-param", "int-output"],
)
def test_eligibility_rejects_what_the_kernels_do_not_take(streams, n, operands, expected):
    reason = fused_mhc.fused_mhc_unsupported_reason(streams, n, **operands)
    assert reason is not None and expected in reason
    assert not fused_mhc.fused_mhc_supports(streams, n, **operands)


def test_eligibility_needs_triton(monkeypatch):
    monkeypatch.setattr(fused_dispatch, "triton_available", lambda: False)
    assert fused_mhc.fused_mhc_unsupported_reason(_cuda_like(), 4) == "Triton does not import"
    monkeypatch.setattr(fused_dispatch, "triton_available", lambda: True)
    assert (
        fused_mhc.fused_mhc_unsupported_reason(
            _cuda_like(torch.bfloat16), 4, layer_output=_cuda_like()
        )
        is None
    )


@pytest.mark.parametrize(
    "stream_dtype", [torch.float32, torch.bfloat16], ids=["fp32-streams", "bf16-streams"]
)
def test_flag_on_cpu_runs_the_eager_operations_bitwise(monkeypatch, stream_dtype):
    """On CPU the flag changes nothing: outputs and every gradient are equal, and no fused launch is counted."""
    from tests.unit_tests.bridge.ernie.ernie55_test_utils import isolate_fused_dispatch

    dispatch = isolate_fused_dispatch(monkeypatch)
    results = []
    for fused in (False, True):
        module = _module(fused=fused, seed=3)
        generator = torch.Generator().manual_seed(4)
        x = (
            (torch.randn(6, 2, STREAMS * HIDDEN, generator=generator) * 3)
            .to(stream_dtype)
            .requires_grad_(True)
        )
        y = torch.randn(6, 2, HIDDEN, generator=generator).to(torch.bfloat16).requires_grad_(True)
        # The three operations the flag routes: the mappings, the aggregate and the residual-update slot.
        h_pre, h_post, h_res = module.compute_mappings(x)
        aggregated = module.aggregate(x, h_pre)
        out = module._h_post_bda_op(h_res, x.view(6, 2, STREAMS, HIDDEN), h_post, y, None)
        cotangent = torch.randn(out.shape, generator=generator).to(out.dtype)
        loss = (out.float() * cotangent.float()).sum() + (aggregated * 0.5).sum()
        loss.backward()
        grads = [x.grad, y.grad] + [p.grad for p in module.parameters()]
        results.append([aggregated.detach(), out.detach(), *grads])
    for eager, fused in zip(*results, strict=True):
        assert torch.equal(eager, fused)
    assert not any(key.startswith("mhc_") for key in dispatch.FUSED_OP_CALLS)
