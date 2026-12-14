# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict plain export of model-specific source encoding companions."""

from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import PretrainedConfig

from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models.beam.beam_bridge import BeamBridge
from megatron.bridge.models.inkling.inkling2.inkling2_bridge import Inkling2Bridge


@pytest.mark.parametrize("weight_dtype", ["megatron", torch.bfloat16])
@pytest.mark.parametrize("source_format", ["beam-fp8", "inkling-mxfp8", "inkling-nvfp4"])
@pytest.mark.parametrize("omit_learned_scale", [False, True], ids=["complete", "missing-learned"])
def test_preserved_export_omits_only_source_encoding_companions(
    tmp_path, monkeypatch, source_format, omit_learned_scale, weight_dtype
):
    """Actual strict saving drops codec metadata but still requires learned floating scales."""
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    fp8 = torch.float8_e4m3fn
    beam = source_format == "beam-fp8"
    model_bridge = BeamBridge() if beam else Inkling2Bridge()
    name = (
        "model.layers.0.self_attn.q_proj.weight"
        if beam
        else "model.llm.layers.0.mlp.experts.w13_weight"
    )
    learned_weight = name.replace("layers.0.", "layers.1.")
    learned_scale = learned_weight + "_scale"
    # A scale alongside a floating expert/projection is learned state, not disposable metadata.
    shape = (2, 32) if beam else (1, 2, 32)
    source_tensors = {
        learned_weight: torch.ones(shape, dtype=torch.bfloat16),
        learned_scale: torch.tensor([0.123456789], dtype=torch.float32),
    }
    if source_format == "inkling-nvfp4":
        source_tensors.update(
            {
                name: torch.ones(1, 2, 16, dtype=torch.uint8),
                name + "_scale": torch.ones(1, 2, 2).to(fp8),
                name + "_amax": torch.ones(1),
                name + "_outer_scale_denominator": torch.ones(()),
            }
        )
    else:
        source_tensors[name] = torch.ones(shape).to(fp8)
        source_tensors[name + "_scale"] = torch.ones(
            ((2, 1) if beam else (1, 2, 1)), dtype=torch.bfloat16 if beam else torch.uint8
        )
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_file = source_dir / "model.safetensors"
    save_file(source_tensors, source_file)
    source_bytes = source_file.read_bytes()
    pretrained = SimpleNamespace(
        state=SimpleNamespace(source=SafeTensorsStateSource(source_dir)), config=PretrainedConfig()
    )
    expected = {
        name: torch.full(shape, 0.25, dtype=torch.bfloat16),
        learned_weight: source_tensors[learned_weight],
        learned_scale: source_tensors[learned_scale],
    }
    exported = dict(expected)
    if omit_learned_scale:
        del exported[learned_scale]
    bridge = object.__new__(AutoBridge)
    bridge.hf_pretrained = pretrained
    model = torch.nn.Linear(2, 2, bias=False)
    model.config = SimpleNamespace(mtp_num_layers=1)
    output = tmp_path / "output"

    with (
        patch.object(
            AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=model_bridge
        ),
        patch.object(
            model_bridge, "stream_weights_megatron_to_hf", return_value=iter(exported.items())
        ),
    ):
        if omit_learned_scale:
            with pytest.raises(
                RuntimeError, match="tensors from the original checkpoint were not written"
            ):
                bridge.save_hf_weights([model], output, weight_dtype=weight_dtype, strict=True)
        else:
            bridge.save_hf_weights([model], output, weight_dtype=weight_dtype, strict=True)
            actual = load_file(output / "model.safetensors")
            assert set(actual) == set(expected)
            for key, tensor in expected.items():
                assert actual[key].dtype == tensor.dtype
                torch.testing.assert_close(actual[key], tensor, rtol=0, atol=0)
    assert source_file.read_bytes() == source_bytes
