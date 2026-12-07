# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2026 Reflection AI. All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/beam/test_beam_fp8_import.py
# Source license: Apache-2.0.

"""Beam import of compressed-tensors FP8_DYNAMIC checkpoints (per-output-channel weight scales)."""

import pytest
import torch

from megatron.bridge.models.beam.beam_bridge import BeamBridge

pytestmark = pytest.mark.unit

FP8 = torch.float8_e4m3fn


@pytest.fixture
def fp8_state():
    state = {}
    reference = {}
    for name, scale in (
        ("model.layers.0.self_attn.q_proj.weight", 2.0),
        ("model.layers.0.mlp.experts.0.gate_proj.weight", 0.5),
    ):
        # The first row's products expose premature BF16 rounding.
        state[name] = torch.tensor([[1.5, -2.5, 0.5], [-4.0, 0.0, 8.0]], dtype=FP8)
        state[name + "_scale"] = torch.tensor([[1.0078125], [scale]], dtype=torch.bfloat16)
        reference[name] = torch.tensor(
            [[1.51171875, -2.51953125, 0.50390625], [-4 * scale, 0.0, 8 * scale]]
        )
    state["model.layers.0.mlp.gate.weight"] = torch.ones(2, 3, dtype=torch.bfloat16)
    return state, reference


def test_str_param_dequantizes_with_channel_scale(fp8_state):
    state, reference = fp8_state
    name = "model.layers.0.self_attn.q_proj.weight"
    out = BeamBridge().maybe_modify_loaded_hf_weight(name, state)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, reference[name], rtol=0, atol=0)
    assert out.shape == (2, 3)


def test_dict_param_dequantizes_each_component(fp8_state):
    state, reference = fp8_state
    hf_param = {
        "gate": "model.layers.0.mlp.experts.0.gate_proj.weight",
        "q": "model.layers.0.self_attn.q_proj.weight",
    }
    out = BeamBridge().maybe_modify_loaded_hf_weight(hf_param, state)
    assert set(out) == {"gate", "q"}
    for key, name in hf_param.items():
        torch.testing.assert_close(out[key], reference[name], rtol=0, atol=0)


def test_bf16_tensors_pass_through_untouched(fp8_state):
    state, _ = fp8_state
    name = "model.layers.0.mlp.gate.weight"
    out = BeamBridge().maybe_modify_loaded_hf_weight(name, state)
    assert out is state[name]


def test_fp8_weight_without_scale_is_rejected(fp8_state):
    state, _ = fp8_state
    name = "model.layers.0.self_attn.q_proj.weight"
    del state[name + "_scale"]
    with pytest.raises(ValueError, match="weight_scale"):
        BeamBridge().maybe_modify_loaded_hf_weight(name, state)


def test_fp8_scale_with_wrong_layout_is_rejected(fp8_state):
    state, _ = fp8_state
    name = "model.layers.0.self_attn.q_proj.weight"
    state[name + "_scale"] = torch.ones(
        1, 3, dtype=torch.bfloat16
    )  # per-input-channel: not FP8_DYNAMIC
    with pytest.raises(ValueError, match="per-output-channel"):
        BeamBridge().maybe_modify_loaded_hf_weight(name, state)


def test_import_param_names_declare_weight_scale_companions():
    available = {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.weight_scale",
        "model.layers.0.self_attn.k_proj.weight",
    }
    names = BeamBridge.get_hf_import_param_names(
        {
            "q": "model.layers.0.self_attn.q_proj.weight",
            "k": "model.layers.0.self_attn.k_proj.weight",
        },
        available,
    )
    assert "model.layers.0.self_attn.q_proj.weight_scale" in names
    assert not any(n.endswith("k_proj.weight_scale") for n in names)
    # Without a key set the declaration stays the plain mapping names.
    assert BeamBridge.get_hf_import_param_names("model.layers.0.self_attn.q_proj.weight") == (
        "model.layers.0.self_attn.q_proj.weight",
    )


@pytest.mark.parametrize("skip_scales", [True, False])
def test_strict_export_from_an_fp8_source_skips_its_weight_scales(
    tmp_path, monkeypatch, skip_scales
):
    """Exports write the dequantized weights, so strict saving must not wait for the source scales."""
    from safetensors.torch import load_file, save_file

    from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource

    # The saver writes from rank 0 only; run it as one process under a distributed launch too.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    source = tmp_path / "source"
    source.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.ones(2, 3).to(FP8),
            "model.layers.0.self_attn.q_proj.weight_scale": torch.ones(2, 1, dtype=torch.bfloat16),
            "model.norm.weight": torch.ones(3, dtype=torch.bfloat16),
        },
        source / "model.safetensors",
    )
    exported = {
        "model.layers.0.self_attn.q_proj.weight": torch.ones(2, 3, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(3, dtype=torch.bfloat16),
    }
    out = tmp_path / "out"

    def save():
        SafeTensorsStateSource(source).save_generator(
            iter(exported.items()),
            out,
            strict=True,
            ignored_source_key_suffixes=(
                BeamBridge.DEQUANTIZED_SOURCE_KEY_SUFFIXES if skip_scales else None
            ),
        )

    if not skip_scales:
        with pytest.raises(RuntimeError, match="were not written"):
            save()
        return
    save()
    saved = load_file(out / "model.safetensors")
    assert set(saved) == set(exported)
    assert all(torch.equal(saved[name], tensor) for name, tensor in exported.items())
