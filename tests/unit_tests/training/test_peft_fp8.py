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

# Ported from NVIDIA-NeMo/Megatron-Bridge (Apache-2.0):
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/
# 1087066bf78ebd0e771f9ec7031f35a0a296b9e0/tests/unit_tests/peft/test_grouped_adapter_fp8.py

"""Numerical coverage for public TE modules with externally owned LoRA weights."""

from copy import deepcopy
from inspect import signature
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.peft import expert_adapters as peft_utils
from megatron.core.transformer.peft.expert_adapters import GroupedExpertLinearAdapter
from megatron.core.utils import is_te_min_version
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 requires CUDA")


@pytest.fixture(autouse=True, scope="module")
def model_parallel():
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    try:
        yield
    finally:
        Utils.destroy_model_parallel()


def _recipe(name):
    from transformer_engine.common import recipe

    if name == "mxfp8":
        if torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("MXFP8 requires Blackwell")
        return recipe.MXFP8BlockScaling()
    if name == "current":
        return recipe.Float8CurrentScaling()
    result = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID, amax_history_len=16)
    if name in ("high_precision", "dequantized"):
        if name == "high_precision" and not is_te_min_version("2.19.0"):
            pytest.skip("TE < 2.19 does not support delayed scaling with original-input backward")
        if not hasattr(result, "backward_override"):
            pytest.skip("TE version does not support backward precision overrides")
        result.backward_override = name
    return result


def _adapter(zero_init, dim=32):
    adapter = GroupedExpertLinearAdapter(
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        in_features=32,
        out_features=64,
        dim=dim,
        alpha=dim * 1.5,
        num_local_experts=3,
        base_linear_name="decoder.layers.0.mlp.experts.linear_fc2",
        activation="swish",
        input_is_parallel=True,
        model_parallel_config=ModelParallelConfig(params_dtype=torch.bfloat16),
        params_device=torch.device("cuda"),
        params_dtype=torch.bfloat16,
    )
    with torch.no_grad():
        adapter.linear_in.weight.normal_(std=0.1)
        if not zero_init:
            adapter.linear_out.weight.normal_(std=0.1)
        for expert, scale in enumerate((0.5, 1.0, 2.0)):
            adapter.linear_in.weight[expert].mul_(scale)
            adapter.linear_out.weight[expert].mul_(scale)
    return adapter


def _reference(x, weight_in, weight_out, splits):
    outputs = []
    for expert, tokens in enumerate(x.split(splits)):
        hidden = torch.nn.functional.silu(torch.nn.functional.linear(tokens, weight_in[expert]))
        outputs.append(torch.nn.functional.linear(hidden * 1.5, weight_out[expert]))
    return torch.cat(outputs)


def test_mxfp8_rank16_uses_unquantized_fallback(monkeypatch):
    """Check MXFP8 shape selection and fallback math even on pre-Blackwell GPUs."""
    from transformer_engine.common.recipe import MXFP8BlockScaling

    adapter = _adapter(zero_init=False, dim=16)
    reference = _adapter(zero_init=False, dim=16)
    reference.load_state_dict(adapter.state_dict())
    x = torch.randn(13, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    monkeypatch.setattr(adapter, "_is_te_fp8_enabled", lambda: True)
    monkeypatch.setattr(
        peft_utils.TEFP8GlobalStateManager, "get_fp8_recipe", lambda: MXFP8BlockScaling()
    )
    # No quantizer is mocked: unsupported widths must never reach TE at all.
    with patch.object(adapter, "_get_te_grouped_linear_helper") as te_helper:
        assert not adapter._can_use_te_grouped_linear_fp8(x)
        assert _adapter(zero_init=False, dim=32)._can_use_te_grouped_linear_fp8(x)
        actual = adapter(x, [5, 0, 8])
        expected = _reference(
            ref_x, reference.linear_in.weight, reference.linear_out.weight, [5, 0, 8]
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        te_helper.assert_not_called()
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)
    for parameter, ref_parameter in zip(adapter.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=0, atol=0)


def _assert_fp8_close(actual, expected):
    assert torch.isfinite(actual).all()
    # FP8 rounding accumulates across two projections and the activation. A
    # normalized error also catches wrong scaling or gradients going to a new
    # parameter without letting elementwise tolerances hide small gradients.
    error = torch.linalg.vector_norm(actual.float() - expected.float())
    scale = torch.linalg.vector_norm(expected.float())
    # A cold delayed-scaling expert starts with scale=1 and can exceed 12%
    # gradient error across two projections. The separate TE-owned-parameter
    # reference below checks the FP8 calculation itself with tight tolerances.
    assert error <= 0.20 * scale + 1e-6, (error.item(), scale.item())


class _TEReference(torch.nn.Module):
    """Same adapter math with ordinary TE-owned, per-expert leaf parameters."""

    def __init__(self, adapter, te):
        super().__init__()
        kwargs = (
            {"use_grouped_tensor": False}
            if "use_grouped_tensor" in signature(te.GroupedLinear).parameters
            else {}
        )
        self.linear_in = te.GroupedLinear(
            3, 32, 32, bias=False, device="cuda", params_dtype=torch.bfloat16, **kwargs
        )
        self.linear_out = te.GroupedLinear(
            3, 32, 64, bias=False, device="cuda", params_dtype=torch.bfloat16, **kwargs
        )
        with torch.no_grad():
            for expert in range(3):
                getattr(self.linear_in, f"weight{expert}").copy_(adapter.linear_in.weight[expert])
                getattr(self.linear_out, f"weight{expert}").copy_(adapter.linear_out.weight[expert])

    def forward(self, x, splits, alignment):
        padded_splits = [(n + alignment - 1) // alignment * alignment for n in splits]
        chunks = [
            torch.nn.functional.pad(chunk, (0, 0, 0, padded - n))
            for chunk, n, padded in zip(x.split(splits), splits, padded_splits)
        ]
        sizes = padded_splits
        hidden = torch.nn.functional.silu(self.linear_in(torch.cat(chunks), sizes)) * 1.5
        output = self.linear_out(hidden, sizes)
        return torch.cat([chunk[:n] for chunk, n in zip(output.split(padded_splits), splits)])


@pytest.mark.parametrize(
    "recipe_name", ["delayed", "current", "mxfp8", "high_precision", "dequantized"]
)
@pytest.mark.parametrize("input_requires_grad", [False, True])
@pytest.mark.parametrize("zero_init", [False, True])
def test_fp8_adapter_math_routing_and_optimizer(
    recipe_name, input_requires_grad, zero_init, monkeypatch
):
    """Compare outputs, input/A/B gradients and optimizer updates with FP32 math."""
    te = pytest.importorskip("transformer_engine.pytorch")
    if not peft_utils.HAVE_TE_PYTORCH_GROUPED_LINEAR:
        pytest.skip("TE grouped linear unavailable")
    # The adapter keeps host splits even if other layers opt into grouped tensors.
    monkeypatch.setenv("NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM", "1")
    recipe = _recipe(recipe_name)
    torch.manual_seed(173)
    adapter = _adapter(zero_init)
    te_reference = _TEReference(adapter, te)
    alignment = 128 if recipe_name == "mxfp8" else 16
    parameter_ids = {name: id(p) for name, p in adapter.named_parameters()}
    optimizer = torch.optim.SGD(adapter.parameters(), lr=0.25)
    with torch.no_grad(), te.autocast(enabled=True, recipe=recipe):
        warmup = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
        adapter(warmup, [0, 16, 0])
        te_reference(warmup, [0, 16, 0], alignment)

    # Different active experts and an empty expert in each forward. Keep two
    # forward graphs alive together to catch stale parameter bindings in TE.
    routing_steps = [([5, 0, 19], [0, 11, 7]), ([13, 9, 0], [3, 0, 17])]
    with (
        patch.object(
            adapter,
            "_forward_per_expert",
            side_effect=AssertionError("Must exercise FP8 grouped linear"),
        ),
        patch.object(
            adapter,
            "_can_use_grouped_mm",
            side_effect=AssertionError("Must exercise FP8 grouped linear"),
        ),
    ):
        for routing in routing_steps:
            optimizer.zero_grad(set_to_none=True)
            te_reference.zero_grad(set_to_none=True)
            ref_in = adapter.linear_in.weight.detach().float().requires_grad_()
            ref_out = adapter.linear_out.weight.detach().float().requires_grad_()
            losses, te_losses, ref_losses, inputs = [], [], [], []
            for splits in routing:
                x = torch.randn(sum(splits), 32, device="cuda", dtype=torch.bfloat16)
                x.requires_grad_(input_requires_grad)
                ref_x = x.detach().float().requires_grad_(input_requires_grad)
                te_x = x.detach().clone().requires_grad_(input_requires_grad)
                with te.autocast(enabled=True, recipe=recipe):
                    output = adapter(x, splits)
                    te_output = te_reference(te_x, splits, alignment)
                torch.testing.assert_close(output, te_output, rtol=0, atol=0)
                expected = _reference(ref_x, ref_in, ref_out, splits)
                _assert_fp8_close(output, expected)
                dy = torch.randn_like(expected) / sum(splits)
                losses.append((output.float() * dy).sum())
                te_losses.append((te_output.float() * dy).sum())
                ref_losses.append((expected * dy).sum())
                inputs.append((x, te_x, ref_x))
            (sum(losses) + sum(te_losses)).backward()
            sum(ref_losses).backward()
            for x, te_x, ref_x in inputs:
                if input_requires_grad:
                    torch.testing.assert_close(x.grad, te_x.grad, rtol=0, atol=0)
                    _assert_fp8_close(x.grad, ref_x.grad)
                else:
                    assert x.grad is None
            for weight, te_layer, ref_weight in (
                (adapter.linear_in.weight, te_reference.linear_in, ref_in),
                (adapter.linear_out.weight, te_reference.linear_out, ref_out),
            ):
                assert weight.grad is not None
                for expert in range(3):
                    # Packed autograd accumulation may round once at a different
                    # point than accumulation into individual BF16 parameters.
                    torch.testing.assert_close(
                        weight.grad[expert],
                        getattr(te_layer, f"weight{expert}").grad,
                        rtol=1e-2,
                        atol=1e-4,
                    )
                    _assert_fp8_close(weight.grad[expert], ref_weight.grad[expert])
            before = {name: p.detach().clone() for name, p in adapter.named_parameters()}
            optimizer.step()
            for name, p in adapter.named_parameters():
                torch.testing.assert_close(p, before[name].add(p.grad, alpha=-0.25), rtol=0, atol=0)
            # Compare identical weights next step even if BF16 gradient
            # accumulation rounded differently. Keep the reference's TE state.
            with torch.no_grad():
                for expert in range(3):
                    getattr(te_reference.linear_in, f"weight{expert}").copy_(
                        adapter.linear_in.weight[expert]
                    )
                    getattr(te_reference.linear_out, f"weight{expert}").copy_(
                        adapter.linear_out.weight[expert]
                    )

        assert {name: id(p) for name, p in adapter.named_parameters()} == parameter_ids
        assert set(adapter.state_dict()) == {
            "linear_in.weight",
            "linear_out.weight",
            "_extra_state",
        }
        assert len(adapter._te_grouped_linear_helpers) == 2
        for helper in adapter._te_grouped_linear_helpers.values():
            assert all(p.grad is None for p in helper.parameters())

        adapter.eval()
        with torch.no_grad(), te.autocast(enabled=True, recipe=recipe):
            x = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
            output = adapter(x, [0, 16, 0])
            expected = _reference(
                x.float(),
                adapter.linear_in.weight.float(),
                adapter.linear_out.weight.float(),
                [0, 16, 0],
            )
            _assert_fp8_close(output, expected)


@pytest.mark.parametrize("recipe_name", ["delayed", "current", "mxfp8"])
def test_fp8_adapter_zero_tokens_and_recompute(recipe_name):
    """Empty batches keep gradient edges; recomputation still uses packed weights."""
    te = pytest.importorskip("transformer_engine.pytorch")
    from torch.utils.checkpoint import checkpoint

    recipe = _recipe(recipe_name)
    torch.manual_seed(194)
    adapter = _adapter(False)
    x = torch.randn(23, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def forward(inp):
        with te.autocast(enabled=True, recipe=recipe):
            return adapter(inp, [7, 0, 16])

    output = checkpoint(forward, x, use_reentrant=True)
    ref_x = x.detach().float().requires_grad_()
    ref_in = adapter.linear_in.weight.detach().float().requires_grad_()
    ref_out = adapter.linear_out.weight.detach().float().requires_grad_()
    expected = _reference(ref_x, ref_in, ref_out, [7, 0, 16])
    _assert_fp8_close(output, expected)
    output.float().square().mean().backward()
    expected.square().mean().backward()
    _assert_fp8_close(x.grad, ref_x.grad)
    _assert_fp8_close(adapter.linear_in.weight.grad, ref_in.grad)
    _assert_fp8_close(adapter.linear_out.weight.grad, ref_out.grad)
    assert torch.count_nonzero(adapter.linear_in.weight.grad[1]) == 0
    assert torch.count_nonzero(adapter.linear_out.weight.grad[1]) == 0

    adapter.zero_grad(set_to_none=True)
    empty = torch.empty(0, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with te.autocast(enabled=True, recipe=recipe):
        result = adapter(empty, [0, 0, 0])
    assert result.shape == (0, 64)
    result.sum().backward()
    # The existing empty-batch path anchors adapter weights; it need not
    # materialize a gradient for an input containing no elements.
    for p in adapter.parameters():
        assert p.grad is not None
        assert torch.count_nonzero(p.grad) == 0


def test_fp8_adapter_device_dtype_changes_clear_helpers():
    te = pytest.importorskip("transformer_engine.pytorch")
    adapter = _adapter(False)
    recipe = _recipe("delayed")
    with torch.no_grad(), te.autocast(enabled=True, recipe=recipe):
        adapter(torch.randn(16, 32, device="cuda", dtype=torch.bfloat16), [0, 16, 0])
    assert len(adapter._te_grouped_linear_helpers) == 2
    adapter.cpu()
    assert not adapter._te_grouped_linear_helpers
    assert all(p.device.type == "cpu" for p in adapter.parameters())
    adapter.to(device="cuda", dtype=torch.float16)
    x = torch.randn(16, 32, device="cuda", dtype=torch.float16, requires_grad=True)
    with te.autocast(enabled=True, recipe=recipe):
        output = adapter(x, [16, 0, 0])
    ref_x = x.detach().float().requires_grad_()
    ref_in = adapter.linear_in.weight.detach().float().requires_grad_()
    ref_out = adapter.linear_out.weight.detach().float().requires_grad_()
    expected = _reference(ref_x, ref_in, ref_out, [16, 0, 0])
    output.float().square().mean().backward()
    expected.square().mean().backward()
    _assert_fp8_close(output, expected)
    _assert_fp8_close(x.grad, ref_x.grad)
    _assert_fp8_close(adapter.linear_in.weight.grad, ref_in.grad)
    _assert_fp8_close(adapter.linear_out.weight.grad, ref_out.grad)


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_fp8_adapter_te_checkpoint_restores_delayed_scales(use_reentrant):
    """TE recompute inside outer autocast must replay the original quantization."""
    te = pytest.importorskip("transformer_engine.pytorch")
    torch.manual_seed(631)
    adapter = _adapter(False)
    initial = {name: p.detach().clone() for name, p in adapter.named_parameters()}
    inputs = torch.randn(23, 32, device="cuda", dtype=torch.bfloat16)
    grad_output = torch.randn(23, 64, device="cuda", dtype=torch.bfloat16)

    def run(recompute):
        peft_utils.TEFP8GlobalStateManager.reset()
        candidate = _adapter(False)
        candidate.load_state_dict({**initial, "_extra_state": {}})
        x = inputs.detach().clone().requires_grad_()
        forwards = []

        def scales():
            return [
                helper.fp8_meta["scaling_fwd"].scale.clone()
                for helper in candidate._te_grouped_linear_helpers.values()
            ]

        def forward(inp):
            output = candidate(inp, [7, 0, 16])
            forwards.append((output.detach().clone(), scales()))
            return output

        with te.autocast(enabled=True, recipe=_recipe("delayed")):
            if recompute:
                output = te.checkpoint(forward, x, use_reentrant=use_reentrant)
            else:
                output = forward(x)
        latest_scales = scales()
        assert any(not torch.equal(old, new) for old, new in zip(forwards[0][1], latest_scales))
        output.backward(grad_output)
        if recompute:
            assert len(forwards) == 2
            torch.testing.assert_close(forwards[0][0], forwards[1][0], rtol=0, atol=0)
        for latest, restored in zip(latest_scales, scales()):
            torch.testing.assert_close(latest, restored, rtol=0, atol=0)
        return output.detach(), x.grad, *(p.grad for p in candidate.parameters())

    try:
        expected = run(False)
        actual = run(True)
        for reference, result in zip(expected, actual):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
    finally:
        peft_utils.TEFP8GlobalStateManager.reset()


@pytest.mark.parametrize("kind", ["experts", "fused"])
def test_delayed_scaling_checkpoint_resumes_exactly(kind, monkeypatch):
    """The next output and adapter update match uninterrupted delayed-FP8 training."""
    te = pytest.importorskip("transformer_engine.pytorch")
    # This test creates its own checkpoint in memory; trust only that payload.
    monkeypatch.setenv("NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE", "1")
    from megatron.training.checkpointing import apply_peft_adapter_filter_to_state_dict
    from megatron.training.peft.utils import checkpoint_kwargs
    from tests.unit_tests.training.test_peft_backends import make_fused_layer

    groups = ProcessGroupCollection.use_mpu_process_groups()

    def build():
        return _adapter(False) if kind == "experts" else make_fused_layer(groups)

    def step(model, inputs):
        model.zero_grad(set_to_none=True)
        with te.autocast(enabled=True, recipe=_recipe("delayed")):
            output = model(inputs, [7, 0, 16]) if kind == "experts" else model(inputs)[0]
        output.float().square().mean().backward()
        torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.01).step()
        return output.detach().clone()

    torch.manual_seed(713)
    model = build()
    initial_state = deepcopy(model.state_dict())
    shape = (23, 32) if kind == "experts" else (32, 1, 64)
    first, second = [
        torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(2)
    ]
    try:
        step(model, first)
        config = SimpleNamespace(
            model=SimpleNamespace(peft=True, transformer=SimpleNamespace(fp8="hybrid"))
        )
        select = checkpoint_kwargs(model, config)["adapter_key_filter"]
        checkpoint = deepcopy(
            apply_peft_adapter_filter_to_state_dict({"model": model.state_dict()}, select)["model"]
        )
        expected = step(model, second)
        expected_parameters = {n: p.detach().clone() for n, p in model.named_parameters()}
        peft_utils.TEFP8GlobalStateManager.reset()
        resumed = build()
        resumed.load_state_dict(initial_state)
        loaded = resumed.load_state_dict(checkpoint, strict=False)
        assert not loaded.unexpected_keys
        actual = step(resumed, second.detach().clone().requires_grad_())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for name, parameter in resumed.named_parameters():
            torch.testing.assert_close(parameter, expected_parameters[name], rtol=0, atol=0)
    finally:
        peft_utils.TEFP8GlobalStateManager.reset()
