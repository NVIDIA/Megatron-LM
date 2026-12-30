# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_chunked_head_dispatch.py
# Source license: Apache-2.0.
# SPDX-License-Identifier: Apache-2.0

"""Bridge dispatch of the main training head through HybridModel.forward's output processor."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from megatron.bridge.models.ernie.modeling_ernie55.chunked_head import process_main_training_loss
from megatron.bridge.models.ernie.modeling_ernie55.model import Ernie55HybridModel
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.tensor_observation import capture_tensor_observations

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "case",
    [
        "chunked",
        "explicit",
        "eval",
        "no_grad",
        "no_labels",
        "muP",
        "fused_linear",
        "observe",
        "inference",
        "no_head",
    ],
)
def test_only_chunked_training_installs_a_processor(monkeypatch, case):
    model = Ernie55HybridModel.__new__(Ernie55HybridModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        use_mup=case == "muP",
        cross_entropy_loss_fusion=case == "fused_linear",
        cross_entropy_fusion_impl="linear",
    )
    model.output_layer = SimpleNamespace(
        chunked_training_loss=None if case == "no_head" else Mock()
    )
    model.train(case != "eval")
    monkeypatch.setattr(InferenceMode, "is_active", lambda: case == "inference")
    native_forward = Mock()
    monkeypatch.setattr(HybridModel, "forward", native_forward)
    context = (
        capture_tensor_observations(Mock(), frozenset({"output_logits"}))
        if case == "observe"
        else nullcontext()
    )
    explicit = Mock()
    overrides = (
        {"output_processor": explicit, "output_processor_context": 123}
        if case == "explicit"
        else {}
    )
    labels = None if case == "no_labels" else torch.tensor([[2]])
    with torch.set_grad_enabled(case != "no_grad"), context:
        # input ids, positions, mask, decoder_input, labels, inference_context and gather are all positional.
        model.forward(None, None, None, None, labels, None, True, **overrides)
    assert native_forward.call_count == 1
    assert native_forward.call_args.args[-3] is labels
    assert native_forward.call_args.args[-1] is True
    if case == "chunked":
        assert native_forward.call_args.kwargs["output_processor"] is process_main_training_loss
    else:
        assert native_forward.call_args.kwargs == overrides


@pytest.mark.parametrize("decline", [True, False])
def test_main_processor_honors_chunk_result_and_dense_fallback(decline):
    hidden = torch.tensor([[[1.0, 2.0]], [[3.0, -1.0]]], requires_grad=True)
    weight = torch.tensor([[1.0, -2.0], [4.0, 1.0], [2.0, 3.0]], requires_grad=True)
    labels = torch.tensor([[1, 2]])

    def per_token_loss(targets, logits):
        return F.cross_entropy(logits.squeeze(1), targets.flatten(), reduction="none").reshape_as(
            targets
        )

    reference = per_token_loss(labels, hidden @ weight.T)
    output = Mock(return_value=(hidden @ weight.T, None))
    chunk = None if decline else (reference, None)
    output.chunked_training_loss.return_value = chunk
    losses = process_main_training_loss(
        hidden_states=hidden,
        output_layer=output,
        output_weight=weight,
        labels=labels,
        runtime_gather_output=True,
        compute_language_model_loss=per_token_loss,
        scale_logits=lambda logits: logits,
    )
    output.chunked_training_loss.assert_called_once_with(hidden, labels, weight)
    if decline:
        output.assert_called_once_with(hidden, weight=weight, runtime_gather_output=True)
        torch.testing.assert_close(losses, reference, rtol=0, atol=0)
        for grad, ref_grad in zip(
            torch.autograd.grad(losses.sum(), (hidden, weight)),
            torch.autograd.grad(reference.sum(), (hidden, weight)),
            strict=True,
        ):
            torch.testing.assert_close(grad, ref_grad, rtol=0, atol=0)
    else:
        output.assert_not_called()
        assert losses is reference
