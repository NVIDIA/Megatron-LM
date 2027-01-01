# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""CPU regression tests for the Thinker output processor contract."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from megatron.bridge.models.qwen.qwen3_omni.modeling.model import Qwen3OmniThinker
from megatron.bridge.models.qwen.qwen3_omni.modeling.thinker import (
    _VISUAL,
    ThinkerLanguageModel,
    ThinkerMoELayer,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.transformer_layer import MoETransformerLayer


class TestThinkerOutput(unittest.TestCase):
    def setUp(self):
        self.model = ThinkerLanguageModel.__new__(ThinkerLanguageModel)
        torch.nn.Module.__init__(self.model)
        self.model.config = SimpleNamespace(
            num_layers=6,
            hidden_size=4,
            context_parallel_size=1,
            sequence_parallel=False,
            recompute_granularity=None,
        )
        self.ids = torch.zeros((2, 3), dtype=torch.long)
        self.pos = torch.zeros((3, 2, 3), dtype=torch.long)
        self.mask = torch.tensor([[0, 1, 0], [1, 0, 0]], dtype=torch.bool)
        self.rows = torch.arange(8.0).view(2, 4).requires_grad_()
        self.media = dict(visual_pos_masks=self.mask, deepstack_visual_embeds=(self.rows,))

    def test_packed_context_and_gradient(self):
        layer = ThinkerMoELayer.__new__(ThinkerMoELayer)
        torch.nn.Module.__init__(layer)
        layer.layer_number = 2
        x = torch.arange(24.0).view(3, 2, 4).requires_grad_()
        metadata = object()
        context = torch.tensor([1.0, 2.0, 3.0, 4.0])

        def processor(*, hidden_states, context):
            return (hidden_states * context).sum(-1)

        def run(*args, **kwargs):
            self.assertIs(kwargs["packed_seq_params"], metadata)
            self.assertIs(kwargs["output_processor_context"], context)
            y, _ = layer.forward_interface(x, None)
            return kwargs["output_processor"](hidden_states=y, context=context)

        with (
            patch.object(HybridModel, "forward", run),
            patch.object(MoETransformerLayer, "forward_interface", lambda _, x, aux: (x, aux)),
        ):
            actual = self.model(
                self.ids,
                self.pos,
                **self.media,
                packed_seq_params=metadata,
                output_processor=processor,
                output_processor_context=context,
            )
        ref = x.detach().transpose(0, 1).clone()
        ref[self.mask] += self.rows.detach()
        torch.testing.assert_close(actual, (ref.transpose(0, 1) * context).sum(-1))
        actual.sum().backward()
        torch.testing.assert_close(x.grad, context.expand_as(x))
        torch.testing.assert_close(self.rows.grad, context.expand_as(self.rows))
        self.assertIsNone(_VISUAL.get())

    def test_nested_forward_restores_visual_state(self):
        def nested(*args, **kwargs):
            if kwargs["output_processor"] is None:
                self.assertIsNone(_VISUAL.get())
                raise RuntimeError("inner forward")
            outer = _VISUAL.get()
            self.assertIsNotNone(outer)
            with self.assertRaisesRegex(RuntimeError, "inner forward"):
                self.model(self.ids, self.pos)
            self.assertIs(_VISUAL.get(), outer)
            raise RuntimeError("outer forward")

        with patch.object(HybridModel, "forward", nested):
            with self.assertRaisesRegex(RuntimeError, "outer forward"):
                self.model(self.ids, self.pos, **self.media, output_processor=nested)
        self.assertIsNone(_VISUAL.get())

    def test_context_requires_processor(self):
        with self.assertRaisesRegex(ValueError, "requires output_processor"):
            self.model(self.ids, self.pos, output_processor_context=object())

    def test_public_forward(self):
        model = Qwen3OmniThinker.__new__(Qwen3OmniThinker)
        torch.nn.Module.__init__(model)
        model.config = self.model.config
        context = object()
        params = inspect.signature(model.forward).parameters
        for name in ("output_processor", "output_processor_context"):
            self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertIsNone(params[name].default)

        def processor(*, context, hidden_states):
            return context, hidden_states

        def run(*args, **kwargs):
            self.assertIs(kwargs["output_processor"], processor)
            return processor(
                context=kwargs["output_processor_context"], hidden_states=kwargs["decoder_input"]
            )

        x = torch.arange(24.0).view(2, 3, 4)
        with (
            patch.object(model, "compose", return_value=(x, None, None)),
            patch.object(HybridModel, "forward", run),
        ):
            for inputs in ({}, {"decoder_input": x.transpose(0, 1)}):
                actual_context, hidden = model(
                    self.ids,
                    self.pos,
                    **inputs,
                    output_processor=processor,
                    output_processor_context=context,
                )
                self.assertIs(actual_context, context)
                torch.testing.assert_close(hidden, x.transpose(0, 1))
