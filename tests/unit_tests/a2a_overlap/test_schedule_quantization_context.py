# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from megatron.core.enums import Fp8Recipe
from megatron.core.models.common.model_chunk_schedule_plan import (
    LayerScheduleGroup,
    TransformerLayerSchedulePlan,
)
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionLayer
from megatron.core.transformer.transformer_layer import TransformerLayer


def _schedule_plan(layer):
    plan = TransformerLayerSchedulePlan.__new__(TransformerLayerSchedulePlan)
    plan.layer = layer
    return plan


@pytest.mark.parametrize("layer_cls", [TransformerLayer, MultiTokenPredictionLayer])
def test_schedule_uses_layer_quantization_context(layer_cls):
    expected_context = nullcontext()
    layer = Mock(spec=layer_cls)
    layer.get_inner_quantization_context.return_value = expected_context

    context = _schedule_plan(layer).get_low_precision_context()

    assert context is expected_context
    layer.get_inner_quantization_context.assert_called_once_with()


def test_hybrid_schedule_runs_without_a_transformer_context_hook():
    """Hybrid callables manage quantization within each schedule slot."""
    plan = _schedule_plan(LayerScheduleGroup((SimpleNamespace(),), [], {}, False, None))
    plan.recompute_segment = None
    visited = []
    for name in (
        "pre_dispatch_computation",
        "moe_dispatch",
        "mlp",
        "moe_combine",
        "mtp_post_process",
    ):
        setattr(
            plan,
            name,
            SimpleNamespace(forward=lambda value, name=name: visited.append(name) or value),
        )

    value = torch.ones(1)
    output, _ = TransformerLayerSchedulePlan.run(plan, None, f_input=value)

    assert output is value
    assert visited == [
        "pre_dispatch_computation",
        "moe_dispatch",
        "mlp",
        "moe_combine",
        "mtp_post_process",
    ]


def test_transformer_layer_uses_fp4_context():
    config = SimpleNamespace(fp8=None, fp8_recipe=Fp8Recipe.delayed, fp4="e2m1", custom_recipe=None)
    layer = TransformerLayer.__new__(TransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.config = config
    layer.layer_number = 3
    expected_context = nullcontext()

    with patch(
        "megatron.core.fp4_utils.get_fp4_context", return_value=expected_context
    ) as get_fp4_context:
        context = layer.get_inner_quantization_context()

    assert context is expected_context
    get_fp4_context.assert_called_once_with(config, 2, False)


def test_transformer_layer_uses_fp8_context():
    config = SimpleNamespace(
        fp8="e4m3", fp8_recipe=Fp8Recipe.tensorwise, fp4=None, custom_recipe=None
    )
    layer = TransformerLayer.__new__(TransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.config = config
    layer.layer_number = 3
    expected_context = nullcontext()

    with patch(
        "megatron.core.fp8_utils.get_fp8_context", return_value=expected_context
    ) as get_fp8_context:
        context = layer.get_inner_quantization_context()

    assert context is expected_context
    get_fp8_context.assert_called_once_with(config, 2, False)


def test_mtp_layer_uses_global_fp8_context():
    config = SimpleNamespace(
        fp8="e4m3", fp8_recipe=Fp8Recipe.tensorwise, fp4=None, custom_recipe=None
    )
    layer = MultiTokenPredictionLayer.__new__(MultiTokenPredictionLayer)
    torch.nn.Module.__init__(layer)
    layer.config = config
    layer.layer_number = 1
    expected_context = nullcontext()

    with patch(
        "megatron.core.fp8_utils.get_fp8_context", return_value=expected_context
    ) as get_fp8_context:
        context = layer.get_inner_quantization_context()

    assert context is expected_context
    # MTP layer numbers are depth-local, so the global context (layer -1) is used.
    get_fp8_context.assert_called_once_with(config, -1, False)


def test_mtp_layer_uses_fp4_context():
    config = SimpleNamespace(fp8=None, fp8_recipe=Fp8Recipe.delayed, fp4="e2m1", custom_recipe=None)
    layer = MultiTokenPredictionLayer.__new__(MultiTokenPredictionLayer)
    torch.nn.Module.__init__(layer)
    layer.config = config
    expected_context = nullcontext()

    with patch(
        "megatron.core.fp4_utils.get_fp4_context", return_value=expected_context
    ) as get_fp4_context:
        context = layer.get_inner_quantization_context()

    assert context is expected_context
    # MTP layer numbers are depth-local, so the global context (layer -1) is used.
    get_fp4_context.assert_called_once_with(config, -1, False)
