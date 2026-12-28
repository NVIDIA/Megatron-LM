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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/tests/unit_tests/models/diffusion_gemma/test_diffusion_gemma_attention.py
# Source license: Apache-2.0.

"""Regress the global-window bug exposed by the encoder auxiliary objective."""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.gemma.modeling_gemma4.model import Gemma4TEDotProductAttention
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.transformer.enums import AttnMaskType

pytestmark = pytest.mark.unit


def test_bidirectional_global_layers_do_not_acquire_a_sliding_window(monkeypatch):
    # The constructor's window/mask decisions need no GPU kernels or process groups.
    monkeypatch.setattr(
        TEDotProductAttention, "__init__", lambda self, **kwargs: torch.nn.Module.__init__(self)
    )
    config = SimpleNamespace(
        window_size=4,
        interleaved_attn_pattern=["sliding_attention", "full_attention"],
        text_config=SimpleNamespace(use_bidirectional_attention="vision"),
        global_image_bidirectional_attention=True,
    )
    local = Gemma4TEDotProductAttention(
        config=config, layer_number=1, attn_mask_type=AttnMaskType.causal, attention_type="self"
    )
    global_layer = Gemma4TEDotProductAttention(
        config=config, layer_number=2, attn_mask_type=AttnMaskType.causal, attention_type="self"
    )
    assert local._image_bidirectional_attention and global_layer._image_bidirectional_attention
    assert local._left_window == 4
    assert global_layer._left_window is None


def _attention_layers(monkeypatch, *, vision=True, per_layer_type=True):
    monkeypatch.setattr(
        TEDotProductAttention, "__init__", lambda self, **kwargs: torch.nn.Module.__init__(self)
    )
    calls = []
    monkeypatch.setattr(
        TEDotProductAttention,
        "forward",
        lambda self, query, key, value, attention_mask, attn_mask_type, **kwargs: calls.append(
            (attention_mask, attn_mask_type)
        ),
    )
    config = SimpleNamespace(
        window_size=4,
        interleaved_attn_pattern=["sliding_attention", "full_attention"],
        text_config=SimpleNamespace(use_bidirectional_attention="vision" if vision else None),
        global_image_bidirectional_attention=True,
        per_layer_type_attention_mask=per_layer_type,
    )
    layers = [
        Gemma4TEDotProductAttention(
            config=config,
            layer_number=number,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
        )
        for number in (1, 2)
    ]
    return layers, calls


def test_per_layer_type_mask_is_selected_by_layer_type_and_applied_as_given(monkeypatch):
    (local, global_layer), calls = _attention_layers(monkeypatch)
    qkv = [torch.zeros(6, 1, 1, 2)] * 3
    mask = torch.zeros(1, 2, 6, 6, dtype=torch.bool)
    # A far key that only the sliding channel blocks; no window or causal term is added.
    mask[:, 0, 5, 0] = True
    local(*qkv, mask, AttnMaskType.causal)
    global_layer(*qkv, mask, AttnMaskType.causal)
    (local_mask, local_type), (global_mask, global_type) = calls
    assert local_type == global_type == AttnMaskType.arbitrary
    assert torch.equal(local_mask, mask[:, 0:1]) and torch.equal(global_mask, mask[:, 1:2])


def test_per_layer_type_mask_is_refused_where_te_applies_its_own_window(monkeypatch):
    (local, _), _ = _attention_layers(monkeypatch, vision=False)
    with pytest.raises(ValueError, match="without a TE sliding window"):
        local(
            *[torch.zeros(2, 1, 1, 2)] * 3,
            torch.zeros(1, 2, 2, 2, dtype=torch.bool),
            AttnMaskType.causal,
        )


def test_without_the_flag_a_two_channel_mask_keeps_gemma4s_per_pattern_meaning(monkeypatch):
    # Gemma 4 vision-language models stack [image-bidirectional layers, causal layers] masks; with
    # global image bidirectionality both layers take the first, and the sliding one adds its window.
    (local, global_layer), calls = _attention_layers(monkeypatch, per_layer_type=False)
    qkv = [torch.zeros(6, 1, 1, 2)] * 3
    mask = torch.zeros(1, 2, 6, 6, dtype=torch.bool)
    mask[:, 1] = True
    local(*qkv, mask, AttnMaskType.causal)
    global_layer(*qkv, mask, AttnMaskType.causal)
    (local_mask, _), (global_mask, _) = calls
    window = torch.arange(6)[None, :] <= torch.arange(6)[:, None] - 4
    assert torch.equal(local_mask, window[None, None])
    assert torch.equal(global_mask, mask[:, 0:1])
