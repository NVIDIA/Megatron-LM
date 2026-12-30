# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_fused_situ_prob.py
# Source license: Apache-2.0.

"""CPU fallback, class conversion and dispatch guards for routed SiTU-GLU."""

from __future__ import annotations

import functools
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from megatron.bridge.models.ernie.ernie55_config import Ernie55TransformerConfig
from megatron.bridge.models.ernie.modeling_ernie55 import (
    Ernie55GroupedMLP,
    fused_situ_prob,
    install_ernie55_fused_ops,
)
from megatron.bridge.models.ernie.modeling_ernie55 import moe as moe_module
from megatron.bridge.models.ernie.modeling_ernie55 import use_ernie55_fused_situ_prob
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules, SequentialMLP, TEGroupedMLP
from tests.unit_tests.bridge.ernie.ernie55_test_utils import (
    SINGLE_PROCESS_SKIP,
    assert_lazy_triton_import,
    isolate_fused_dispatch,
)
from tests.unit_tests.bridge.ernie.test_ernie55_moe import HIDDEN
from tests.unit_tests.bridge.ernie.test_ernie55_moe import _config as moe_config
from tests.unit_tests.bridge.ernie.test_ernie55_moe import _randomize_

pytestmark = [pytest.mark.unit, SINGLE_PROCESS_SKIP]

LOCAL_EXPERTS = 4
MOE_FFN = 24
SITU = dict(
    ernie_fused_ops=True,
    activation_func_tanh_clamp_scale=4.0,
    activation_func_tanh_clamp_scale_linear=25.0,
)


@pytest.fixture
def dispatch(monkeypatch):
    """The ``fused_dispatch`` module with a clean dispatch state (restored after the test)."""
    return isolate_fused_dispatch(monkeypatch)


def _config(**overrides):
    fields = dict(
        params_dtype=torch.bfloat16,
        ffn_hidden_size=32,
        num_moe_experts=LOCAL_EXPERTS,
        moe_router_topk=2,
        moe_ffn_hidden_size=MOE_FFN,
        moe_grouped_gemm=True,
        **SITU,
    )
    return moe_config(**(fields | overrides))


def test_kernel_module_imports_without_triton():
    """``fused_situ_prob`` imports only PyTorch; with Triton blocked it loads, and only its kernels need Triton."""
    assert_lazy_triton_import(fused_situ_prob.__file__)


def test_unfit_reasons(dispatch, monkeypatch):
    """The fused kernel takes exactly the SiTU-GLU kernel's calls with fp32 probabilities, one per row."""
    reason = dispatch.situ_glu_prob_unfit_reason
    install_ernie55_fused_ops(SimpleNamespace(**SITU))
    x = torch.randn(6, 16).to(torch.bfloat16)
    probs = torch.rand(6, 1)
    assert "CUDA" in reason(x, probs, 4.0, 25.0)  # a CPU tensor
    monkeypatch.setattr(dispatch, "fused_kernels_support", lambda tensor: True)
    assert reason(x, probs, 4.0, 25.0) is None
    assert reason(x, probs.reshape(6), 4.0, 25.0) is None
    assert reason(x.reshape(2, 3, 16), probs, 4.0, 25.0) is None
    assert "scales" in reason(x, probs, 2.0, 25.0)
    assert "scales" in reason(x, probs, 4.0, None)
    assert "glu_linear_offset" in reason(x, probs, 4.0, 25.0, 0.5)
    assert "even" in reason(torch.randn(6, 15).to(torch.bfloat16), probs, 4.0, 25.0)
    assert "contiguous" in reason(torch.randn(16, 6).to(torch.bfloat16).t(), probs, 4.0, 25.0)
    assert "bfloat16" in reason(x, probs.to(torch.bfloat16), 4.0, 25.0)
    assert "not contiguous" in reason(x, torch.rand(6, 2)[:, :1], 4.0, 25.0)
    assert "one value per row" in reason(x, torch.rand(5, 1), 4.0, 25.0)
    # A model built later with these scales and ernie_fused_ops=False turns the SiTU-GLU kernel off, and this one too.
    install_ernie55_fused_ops(SimpleNamespace(**{**SITU, "ernie_fused_ops": False}))
    assert "scales" in reason(x, probs, 4.0, 25.0)


class _GroupedLinear(torch.nn.Module):
    """Split the rows by expert so the real TEGroupedMLP forward can run on CPU."""

    def __init__(self, num_gemms, input_size, output_size, *, config, init_method, bias, **kwargs):
        super().__init__()
        assert not bias
        self.num_gemms = num_gemms
        for index in range(num_gemms):
            weight = torch.nn.Parameter(
                torch.empty(output_size, input_size, dtype=config.params_dtype)
            )
            init_method(weight)
            self.register_parameter(f"weight{index}", weight)

    def forward(self, x, tokens_per_expert):
        return (
            torch.cat(
                [
                    F.linear(chunk, getattr(self, f"weight{i}"))
                    for i, chunk in enumerate(x.split(tokens_per_expert))
                ]
            ),
            None,
        )


_GROUPED_EXPERTS = functools.partial(
    TEGroupedMLP,
    submodules=GroupedMLPSubmodules(linear_fc1=_GroupedLinear, linear_fc2=_GroupedLinear),
)


def _grouped_mlp(config: Ernie55TransformerConfig, *, seed: int) -> TEGroupedMLP:
    experts = _GROUPED_EXPERTS(
        LOCAL_EXPERTS, config, pg_collection=SimpleNamespace(ep=None, expt_tp=None)
    )
    _randomize_(experts, seed)
    return experts


def _expert_inputs(seed: int, rows: int = 37):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(rows, HIDDEN, generator=generator).to(torch.bfloat16)
    tokens_per_expert = torch.tensor([9, 0, 17, rows - 26])
    probs = 3 * torch.rand(rows, generator=generator)
    out_grad = torch.randn(rows, HIDDEN, generator=generator).to(torch.bfloat16)
    return hidden, tokens_per_expert, probs, out_grad


def _run_experts(forward, experts, inputs) -> dict[str, torch.Tensor]:
    hidden, tokens_per_expert, probs, out_grad = inputs
    experts.zero_grad(set_to_none=True)
    hidden = hidden.clone().requires_grad_(True)
    probs = probs.clone().requires_grad_(True)
    output, bias = forward(experts, hidden, tokens_per_expert, probs)
    assert bias is None
    output.backward(out_grad)
    result = {"output": output.detach(), "d hidden": hidden.grad, "d probs": probs.grad}
    result.update({f"d {name}": param.grad for name, param in experts.named_parameters()})
    return result


def test_grouped_mlp_unfused_fallback_is_megatron_cores_forward(dispatch):
    config = _config(ernie_fused_situ_prob=True)
    install_ernie55_fused_ops(config)
    experts = _grouped_mlp(config, seed=3)
    inputs = _expert_inputs(seed=4)
    expected = _run_experts(TEGroupedMLP.forward, experts, inputs)
    assert use_ernie55_fused_situ_prob(SimpleNamespace(experts=experts))
    assert type(experts) is Ernie55GroupedMLP
    actual = _run_experts(Ernie55GroupedMLP.forward, experts, inputs)
    assert all(value is not None for value in expected.values())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not dispatch.FUSED_OP_CALLS


def test_input_probabilities_delegate_to_core(dispatch, monkeypatch):
    config = _config(ernie_fused_situ_prob=True)
    experts = _grouped_mlp(config, seed=7)
    use_ernie55_fused_situ_prob(SimpleNamespace(experts=experts))
    hidden, counts, probs, _ = _expert_inputs(seed=8)
    monkeypatch.setattr(config, "moe_apply_probs_on_input", True)
    with patch.object(TEGroupedMLP, "_unfused_forward", autospec=True) as forward:
        assert experts._unfused_forward(hidden, counts, probs) is forward.return_value
        forward.assert_called_once_with(experts, hidden, counts, probs)


def test_conversion(dispatch):
    config = _config(ernie_fused_situ_prob=True)
    experts = _grouped_mlp(config, seed=9)
    state = {name: value.clone() for name, value in experts.state_dict().items()}
    layer = SimpleNamespace(experts=experts)
    assert use_ernie55_fused_situ_prob(layer) and type(experts) is Ernie55GroupedMLP
    assert use_ernie55_fused_situ_prob(layer) and type(experts) is Ernie55GroupedMLP  # idempotent
    after = experts.state_dict()
    assert after.keys() == state.keys() and all(
        torch.equal(after[name], state[name]) for name in state
    )

    # Other experts keep their class and the unfused activation.
    sequential = SequentialMLP.__new__(SequentialMLP)
    torch.nn.Module.__init__(sequential)
    assert not use_ernie55_fused_situ_prob(SimpleNamespace(experts=sequential))
    assert type(sequential) is SequentialMLP

    # A TEGroupedMLP subclass this function does not know is an error.
    other = _grouped_mlp(config, seed=9)
    other.__class__ = type("OtherGroupedMLP", (TEGroupedMLP,), {})
    with pytest.raises(TypeError, match="OtherGroupedMLP"):
        use_ernie55_fused_situ_prob(SimpleNamespace(experts=other))


def test_conversion_refuses_an_unknown_megatron_core_forward(monkeypatch):
    experts = _grouped_mlp(_config(ernie_fused_situ_prob=True), seed=10)
    monkeypatch.setattr(moe_module, "te_grouped_mlp_forward_fingerprint", lambda: "0" * 64)
    with pytest.raises(RuntimeError, match="TEGroupedMLP._unfused_forward is not a version"):
        use_ernie55_fused_situ_prob(SimpleNamespace(experts=experts))
    assert type(experts) is TEGroupedMLP


@pytest.mark.parametrize(
    "overrides,message",
    [
        (dict(ernie_fused_ops=False), "set ernie_fused_ops=True"),
        (
            dict(
                activation_func_tanh_clamp_scale=None, activation_func_tanh_clamp_scale_linear=None
            ),
            "SiTU-GLU",
        ),
        (dict(bias_activation_fusion=True), "bias_activation_fusion must be False"),
    ],
)
def test_flag_envelope(overrides, message):
    with pytest.raises(
        ValueError, match=rf"^ERNIE 5\.5 MoE: ernie_fused_situ_prob=True .*{message}"
    ):
        _config(ernie_fused_situ_prob=True, **overrides)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("use_te_activation_func", True, "use_te_activation_func"),
        ("moe_mlp_glu_interleave_size", 8, "moe_mlp_glu_interleave_size"),
        ("moe_apply_probs_on_input", True, "moe_apply_probs_on_input"),
    ],
)
def test_flag_envelope_covers_fields_changed_after_finalize(field, value, message):
    """Fields that Megatron-Core's own construction checks would reject together with SiTU-GLU first."""
    from megatron.bridge.models.ernie.modeling_ernie55 import validate_ernie55_moe_config

    config = _config(ernie_fused_situ_prob=True)
    assert hasattr(config, field)
    setattr(config, field, value)
    with pytest.raises(
        ValueError, match=rf"^ERNIE 5\.5 MoE: ernie_fused_situ_prob=True .*{message}"
    ):
        validate_ernie55_moe_config(config)
