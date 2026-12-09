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

"""AutoBridge passes safetensors_writer_threads down to the shard writer of the export."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import pytest

from megatron.bridge.models.conversion.auto_bridge import AutoBridge
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource


def _save_generator_kwargs(tmp_path, **save_kwargs):
    """Run ``save_hf_weights`` with a stubbed bridge and model; return what save_generator got."""

    class _PreTrained(PreTrainedCausalLM):
        def __init__(self):
            pass  # Skip loading a checkpoint.

    hf_pretrained = _PreTrained()
    hf_pretrained.config = SimpleNamespace(num_hidden_layers=2)
    model_instance = SimpleNamespace(config=SimpleNamespace(mtp_num_layers=None))

    source = Mock(spec=SafeTensorsStateSource)
    source.has_glob.return_value = False
    captured = {}

    def _save_generator(generator, path, **kwargs):
        captured.update(kwargs)
        return set()

    source.save_generator.side_effect = _save_generator
    model_bridge = Mock()
    model_bridge.stream_weights_megatron_to_hf.return_value = iter([])
    bridge = object.__new__(AutoBridge)
    bridge.hf_pretrained = hf_pretrained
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
        bridge.save_hf_weights([Mock()], tmp_path, show_progress=False, **save_kwargs)
    return captured


def test_save_hf_weights_writes_on_one_thread_by_default(tmp_path):
    assert _save_generator_kwargs(tmp_path)["writer_threads"] == 1


def test_save_hf_weights_passes_its_writer_threads(tmp_path):
    kwargs = _save_generator_kwargs(tmp_path, safetensors_writer_threads=4)

    assert kwargs["writer_threads"] == 4


@pytest.mark.parametrize(
    ("save_kwargs", "message"),
    [
        ({"safetensors_writer_threads": 0}, "at least 1"),
        ({"safetensors_writer_threads": 2, "distributed_save": True}, "distributed_save"),
    ],
)
def test_save_hf_weights_rejects_writer_threads(tmp_path, save_kwargs, message):
    with pytest.raises(ValueError, match=message):
        _save_generator_kwargs(tmp_path, **save_kwargs)


def test_export_ckpt_passes_its_writer_threads(tmp_path):
    bridge = object.__new__(AutoBridge)
    with (
        patch.object(AutoBridge, "load_megatron_model", return_value=[Mock()]),
        patch.object(AutoBridge, "save_hf_pretrained") as save_hf_pretrained,
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_backend", return_value="nccl"),
    ):
        bridge.export_ckpt(tmp_path / "megatron", tmp_path / "hf", safetensors_writer_threads=8)

    assert save_hf_pretrained.call_args.kwargs["safetensors_writer_threads"] == 8


def test_save_hf_pretrained_passes_its_writer_threads(tmp_path):
    bridge = object.__new__(AutoBridge)
    with (
        patch.object(AutoBridge, "_save_hf_artifacts", return_value=None),
        patch.object(AutoBridge, "save_hf_weights") as save_hf_weights,
    ):
        bridge.save_hf_pretrained([Mock()], tmp_path, safetensors_writer_threads=3)

    assert save_hf_weights.call_args.kwargs["safetensors_writer_threads"] == 3
