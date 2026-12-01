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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/test_auto_bridge.py
# Source license: Apache-2.0.

"""Source checkpoint keys that a strict plain Hugging Face export leaves out."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import pytest
import torch

from megatron.bridge.models.conversion.auto_bridge import AutoBridge
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource


def _ignored_source_key_suffixes(tmp_path, *, weight_dtype, model_bridge_cls=Mock):
    """Run ``save_hf_weights`` with a stubbed bridge and model; return the suffixes strict saving ignores."""

    class _PreTrained(PreTrainedCausalLM):
        def __init__(self):
            pass  # Skip loading a checkpoint.

    hf_pretrained = _PreTrained()
    # The model keeps its MTP head, so the export ignores no MTP source keys.
    hf_pretrained.config = SimpleNamespace(num_hidden_layers=47)
    model_instance = SimpleNamespace(config=SimpleNamespace(mtp_num_layers=1))

    source = Mock(spec=SafeTensorsStateSource)
    source.has_glob.return_value = False
    captured = {}

    def _save_generator(generator, path, **kwargs):
        captured.update(kwargs)
        return set()

    source.save_generator.side_effect = _save_generator
    model_bridge = model_bridge_cls()
    model_bridge.stream_weights_megatron_to_hf.return_value = iter([])
    bridge = object.__new__(AutoBridge)
    bridge.hf_pretrained = hf_pretrained
    # save_hf_weights asks ModelOpt whether the model holds quantizers; this one holds none.
    modelopt_utils = SimpleNamespace(is_quantized=lambda module: False)
    with (
        patch.object(
            type(hf_pretrained),
            "state",
            new_callable=PropertyMock,
            return_value=SimpleNamespace(source=source),
        ),
        patch.object(
            AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=model_bridge
        ),
        patch.object(AutoBridge, "_get_model_instance", return_value=model_instance),
        patch.dict(sys.modules, {"modelopt.torch.quantization.utils": modelopt_utils}),
    ):
        bridge.save_hf_weights([Mock()], tmp_path, show_progress=False, weight_dtype=weight_dtype)
    return captured["ignored_source_key_suffixes"]


def test_plain_export_ignores_scale_inv_by_default(tmp_path):
    assert MegatronModelBridge.PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES == ("_scale_inv",)
    assert _ignored_source_key_suffixes(tmp_path, weight_dtype=None) is None
    assert _ignored_source_key_suffixes(tmp_path, weight_dtype=torch.bfloat16) == ("_scale_inv",)


@pytest.mark.parametrize(
    ("weight_dtype", "expected"), [(None, None), (torch.bfloat16, ("_scale_inv", "_amax"))]
)
def test_plain_export_ignores_the_bridge_suffixes(tmp_path, weight_dtype, expected):
    """A bridge that quantizes back on its default export names the scales a plain export leaves out."""

    class _RequantizingBridge(Mock):
        PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES = ("_scale_inv", "_amax")

    suffixes = _ignored_source_key_suffixes(
        tmp_path, weight_dtype=weight_dtype, model_bridge_cls=_RequantizingBridge
    )

    assert suffixes == expected


def test_plain_export_rejects_empty_suffixes(tmp_path):
    class _MisconfiguredBridge(Mock):
        PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES = ("",)

    with pytest.raises(ValueError, match="PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES"):
        _ignored_source_key_suffixes(
            tmp_path, weight_dtype=torch.bfloat16, model_bridge_cls=_MisconfiguredBridge
        )


class _Bf16Fp32Bridge(Mock):
    """A bridge whose exported metadata can state BF16 and FP32 tensors only."""

    PLAIN_EXPORT_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)


def test_plain_export_writes_any_dtype_by_default(tmp_path):
    assert MegatronModelBridge.PLAIN_EXPORT_WEIGHT_DTYPES is None
    assert _ignored_source_key_suffixes(tmp_path, weight_dtype=torch.float16) == ("_scale_inv",)


def test_plain_export_rejects_a_dtype_the_bridge_cannot_write(tmp_path):
    suffixes = _ignored_source_key_suffixes(
        tmp_path, weight_dtype=torch.bfloat16, model_bridge_cls=_Bf16Fp32Bridge
    )
    assert suffixes == ("_scale_inv",)
    with pytest.raises(ValueError, match="exports plain weights only in"):
        _ignored_source_key_suffixes(
            tmp_path, weight_dtype=torch.float16, model_bridge_cls=_Bf16Fp32Bridge
        )


def test_save_hf_pretrained_rejects_the_dtype_before_writing_anything(tmp_path):
    bridge = object.__new__(AutoBridge)
    with (
        patch.object(
            AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=_Bf16Fp32Bridge()
        ),
        patch.object(AutoBridge, "_save_hf_artifacts") as save_artifacts,
        patch.object(AutoBridge, "save_hf_weights") as save_weights,
        pytest.raises(ValueError, match="exports plain weights only in"),
    ):
        bridge.save_hf_pretrained([Mock()], tmp_path / "out", weight_dtype=torch.float16)

    save_artifacts.assert_not_called()
    save_weights.assert_not_called()
    assert not (tmp_path / "out").exists()
