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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/57a7082a072ab79f6ac58906426e64d309cdb42b/tests/unit_tests/models/test_modelopt_kv.py
# Source license: Apache-2.0.

"""KV-cache scales in ModelOpt quantized HF export: online streams and saved checkpoints."""

import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

mtq = pytest.importorskip("modelopt.torch.quantization")
weight_export = pytest.importorskip("modelopt.torch.export.quantized_weight_export")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Collectives run over the NCCL test world."
)

from modelopt.torch.quantization.config import QuantizerAttributeConfig
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from megatron.bridge.conversion import modelopt_utils
from megatron.bridge.conversion.model_bridge import WeightConversionTask
from megatron.bridge.conversion.param_mapping import QKVMapping
from megatron.bridge.models import AutoBridge
from megatron.core.utils import unwrap_model
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


@pytest.fixture(scope="class")
def model_parallel() -> Iterator[None]:
    # The exporter's collectives span the test world, as in a distributed export.
    Utils.initialize_model_parallel(1, 1)
    yield
    Utils.destroy_model_parallel()


@pytest.fixture
def identity_quant_backend() -> Iterator[str]:
    from modelopt.torch.quantization.nn.modules.tensor_quantizer import (
        register_quant_backend,
        unregister_quant_backend,
    )

    name = "bridge_kv_identity_test"
    register_quant_backend(name, lambda inputs, _quantizer: inputs)
    try:
        yield name
    finally:
        unregister_quant_backend(name)


def _model_and_task(kv_format="FP8", query=False):
    model = torch.nn.Module()
    model.self_attention = torch.nn.Module()
    attention = torch.nn.Module()
    model.self_attention.core_attention = attention
    for axis, value in (("q", 224.0), ("k", 112.0), ("v", 56.0)):
        config = {"num_bits": (4, 3), "axis": None}
        if kv_format == "NVFP4" and axis != "q":
            config.update(
                num_bits=(2, 1), block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)}
            )
        if axis == "q" and query == "constant":
            # The FP8 query cast of ModelOpt KV-cache recipes: scale 1, no calibrated range.
            config.update(use_constant_amax=True)
        quantizer = mtq.nn.TensorQuantizer(QuantizerAttributeConfig(**config))
        if not quantizer._use_constant_amax:
            quantizer.amax = value
        if axis == "q" and not query:
            quantizer.disable()
        setattr(attention, f"{axis}_bmm_quantizer", quantizer)
    linear = torch.nn.Linear(4, 8, bias=False)
    linear.tensor_model_parallel = True
    linear.partition_dim = 0
    linear.config = SimpleNamespace(
        num_attention_heads=2, num_query_groups=1, kv_channels=2, hidden_size=4
    )
    model.self_attention.linear_qkv = linear
    mapping = QKVMapping(
        "decoder.layers.0.self_attention.linear_qkv.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
    )
    task = WeightConversionTask(
        param_name="self_attention.linear_qkv.weight",
        global_param_name=mapping.megatron_param,
        mapping=mapping,
        megatron_module=linear,
        param_weight=linear.weight,
    )
    return model, attention, task


@pytest.mark.usefixtures("model_parallel")
class TestKVExportPlan:
    """Plans attach KV-cache scales to the QKV task that owns the attention."""

    @pytest.mark.parametrize("kv_format", ["FP8", "NVFP4"])
    @pytest.mark.parametrize("query", [False, True, "constant"])
    @pytest.mark.parametrize("rename_query", [False, True])
    def test_kv_only_plan_captures_fresh_unclamped_scales_exactly_once(
        self, kv_format, query, rename_query
    ):
        model, attention, task = _model_and_task(kv_format, query)
        plan = modelopt_utils.build_modelopt_export_plan([task], model=[model])
        assert not plan.quantized_params
        assert plan.quantization_config["kv_cache_scheme"] is not None

        def stream():
            prepared = modelopt_utils.prepare_modelopt_export_tasks(plan)[0]
            return [
                item
                for hf_name in task.mapping.hf_param.values()
                for item in prepared.export_hook(
                    hf_name.replace(".q_proj.", ".query_proj.") if rename_query else hf_name,
                    task.param_weight,
                )
            ]

        first = stream()
        assert len(first) == 6
        assert len({name for name, _ in first}) == len(first)
        first = dict(first)
        prefix = "model.layers.0.self_attn"
        assert first[f"{prefix}.q_scale"].item() == (0.5 if query is True else 1.0)
        assert first[f"{prefix}.k_scale"].item() == 0.25
        assert first[f"{prefix}.v_scale"].item() == 0.125

        attention.k_bmm_quantizer.amax = 224.0
        second = dict(stream())
        assert second[f"{prefix}.k_scale"].item() == 0.5
        assert first[f"{prefix}.k_scale"].item() == 0.25

    @pytest.mark.parametrize("kv_format", ["FP8", "NVFP4"])
    @pytest.mark.parametrize("query", [False, True, "constant"])
    @pytest.mark.parametrize("clamp", [True, False])
    @pytest.mark.parametrize("on_kv_projections", [False, True])
    def test_checkpoint_plan_writes_kv_scales_like_modelopt_exporters(
        self, kv_format, query, clamp, on_kv_projections
    ):
        from modelopt.torch.export.quant_utils import get_kv_cache_scaling_factor

        model, attention, task = _model_and_task(kv_format, query)
        plan = modelopt_utils._checkpoint_export_plan(
            modelopt_utils.build_modelopt_export_plan(
                [task], model=[model], kv_scales_on_kv_projections=on_kv_projections
            ),
            clamp,
        )
        prepared = modelopt_utils.prepare_modelopt_export_tasks(plan)[0]
        outputs = dict(
            item
            for hf_name in task.mapping.hf_param.values()
            for item in prepared.export_hook(hf_name, task.param_weight)
        )

        prefix = "model.layers.0.self_attn"
        # FP8 K/V scales are raised to at least one unless unclamped; a Q scale is written only for
        # a calibrated query, since a constant-amax query's scale 1 is what deployment assumes
        # without one.
        k_scale, v_scale = get_kv_cache_scaling_factor(attention, clamp_fp8_scales=clamp)
        # Named after k_proj / v_proj for deployments that load them only so; Q stays.
        kv_prefix = {
            axis: f"{prefix}.{axis}_proj" if on_kv_projections else prefix for axis in "kv"
        }
        expected = {
            f"{kv_prefix['k']}.k_scale": k_scale.item(),
            f"{kv_prefix['v']}.v_scale": v_scale.item(),
        }
        if query is True:
            expected[f"{prefix}.q_scale"] = 0.5
        scales = {
            name: tensor.item() for name, tensor in outputs.items() if name.endswith("_scale")
        }
        assert scales == expected

    def test_checkpoint_plan_accepts_nvfp4_kv_read_as_fp8(self):
        """ModelOpt's ``fp8_upcast`` only changes fake-quant numerics, not export."""

        def checkpoint_scales():
            plan = modelopt_utils._checkpoint_export_plan(
                modelopt_utils.build_modelopt_export_plan([task], model=[model])
            )
            prepared = modelopt_utils.prepare_modelopt_export_tasks(plan)[0]
            return {
                name: tensor.item()
                for hf_name in task.mapping.hf_param.values()
                for name, tensor in prepared.export_hook(hf_name, task.param_weight)
                if name.endswith("_scale")
            }

        model, attention, task = _model_and_task("NVFP4")
        expected = checkpoint_scales()
        for axis in ("k", "v"):
            quantizer = getattr(attention, f"{axis}_bmm_quantizer")
            quantizer.block_sizes = {**quantizer.block_sizes, "fp8_upcast": True}

        assert checkpoint_scales() == expected

    @pytest.mark.parametrize("custom_mapping", [False, True])
    def test_quantized_qkv_plan_reuses_weight_and_kv_companions(self, custom_mapping):
        model, attention, task = _model_and_task(query=True)
        linear = model.self_attention.linear_qkv
        mtq.quantize(
            linear, deepcopy(mtq.FP8_DEFAULT_CFG), lambda candidate: candidate(torch.ones(2, 4))
        )
        with torch.no_grad():
            linear.weight.copy_(torch.arange(1, 9, dtype=torch.float32).unsqueeze(1).expand(8, 4))
        linear.weight_quantizer.axis = 0
        linear.weight_quantizer.reset_amax()
        linear.weight_quantizer.amax = linear.weight.abs().amax(dim=1, keepdim=True)
        if custom_mapping:

            class ReversedQKVMapping(QKVMapping):
                def megatron_to_hf(self, megatron_weights, megatron_module):
                    converted = super().megatron_to_hf(megatron_weights, megatron_module)
                    return {name: weight.flip(0) for name, weight in converted.items()}

            task = replace(
                task,
                mapping=ReversedQKVMapping(task.global_param_name, *task.mapping.hf_param.values()),
            )
        task = replace(task, megatron_module=linear, param_weight=linear.weight)
        plan = modelopt_utils.build_modelopt_export_plan([task], model=[model])
        assert task.global_param_name in plan.quantized_params
        assert (task.global_param_name in plan.traced_rows) == custom_mapping
        prefix = "model.layers.0.self_attn"

        def stream():
            prepared = modelopt_utils.prepare_modelopt_export_tasks(plan)[0]
            converted = task.mapping.megatron_to_hf(task.param_weight, linear)
            outputs = [
                item
                for name, tensor in converted.items()
                for item in prepared.export_hook(name, tensor)
            ]
            assert len(outputs) == len({name for name, _ in outputs})
            return dict(outputs)

        first = stream()
        expected = {f"{prefix}.{axis}_scale" for axis in ("q", "k", "v")}
        expected.update(
            f"{prefix}.{projection}.{suffix}"
            for projection in ("q_proj", "k_proj", "v_proj")
            for suffix in ("weight", "weight_scale", "input_scale")
        )
        assert set(first) == expected
        for name, weight in task.mapping.megatron_to_hf(linear.weight, linear).items():
            scale = first[f"{name.removesuffix('.weight')}.weight_scale"]
            torch.testing.assert_close(
                scale.reshape(-1), weight.abs().amax(dim=1) / 448, rtol=0, atol=0
            )
        attention.k_bmm_quantizer.amax = 224.0
        second = stream()
        assert set(second) == expected
        assert first[f"{prefix}.k_scale"].item() == 0.25
        assert second[f"{prefix}.k_scale"].item() == 0.5
        for name in expected - {f"{prefix}.k_scale"}:
            torch.testing.assert_close(second[name].float(), first[name].float(), rtol=0, atol=0)

    @pytest.mark.parametrize("kv_format", ["FP8", "NVFP4"])
    @pytest.mark.parametrize("calibrated_kv", [False, True])
    @pytest.mark.parametrize("keep_amax", [False, True])
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_kv_export_supports_constant_scales(self, kv_format, calibrated_kv, keep_amax, device):
        model, attention, task = _model_and_task(kv_format, query=True)
        constant_axes = ("q",) if calibrated_kv else ("q", "k", "v")
        for axis in constant_axes:
            quantizer = getattr(attention, f"{axis}_bmm_quantizer")
            quantizer.set_from_attribute_config({"use_constant_amax": True})
            if not keep_amax:
                del quantizer._amax
        model.to(device)
        task = replace(task, param_weight=model.self_attention.linear_qkv.weight)

        plan = modelopt_utils.build_modelopt_export_plan([task], model=[model])
        prepared = modelopt_utils.prepare_modelopt_export_tasks(plan)[0]
        exported = dict(prepared.export_hook(task.mapping.hf_param["q"], task.param_weight))
        for axis, expected in (
            ("q", 1.0),
            ("k", 0.25 if calibrated_kv else 1.0),
            ("v", 0.125 if calibrated_kv else 1.0),
        ):
            scale = exported[f"model.layers.0.self_attn.{axis}_scale"]
            assert scale.device == task.param_weight.device
            assert scale.item() == expected
        assert all(
            hasattr(getattr(attention, f"{axis}_bmm_quantizer"), "_amax") == keep_amax
            for axis in constant_axes
        )

    def test_kv_plan_rejects_structural_change_before_streaming(self):
        model, attention, task = _model_and_task()
        plan = modelopt_utils.build_modelopt_export_plan([task], model=[model])
        attention.k_bmm_quantizer.disable()
        with pytest.raises(RuntimeError, match="export plan validation failed"):
            modelopt_utils.prepare_modelopt_export_tasks(plan)

    def test_kv_plan_rejects_newly_enabled_quantizers(self):
        model, attention, task = _model_and_task()
        attention.k_bmm_quantizer.disable()
        attention.v_bmm_quantizer.disable()
        mtq.quantize(
            model.self_attention.linear_qkv,
            deepcopy(mtq.FP8_DEFAULT_CFG),
            lambda candidate: candidate(torch.ones(2, 4)),
        )
        plan = modelopt_utils.build_modelopt_export_plan([task], model=[model])
        attention.k_bmm_quantizer.enable()
        attention.v_bmm_quantizer.enable()
        with pytest.raises(RuntimeError, match="export plan validation failed"):
            modelopt_utils.prepare_modelopt_export_tasks(plan)

    @pytest.mark.parametrize("kv_format", ["FP8", "NVFP4"])
    @pytest.mark.parametrize("axis", ["q", "k", "v"])
    @pytest.mark.parametrize("transform", ["rotation", "pre-quant scaling"])
    @pytest.mark.parametrize("disabled", [False, True])
    @pytest.mark.parametrize("reuse_plan", [False, True])
    def test_kv_export_rejects_unrepresented_transforms(
        self, kv_format, axis, transform, disabled, reuse_plan
    ):
        model, attention, task = _model_and_task(kv_format, query=True)
        if disabled:
            for name in ("q", "k", "v"):
                getattr(attention, f"{name}_bmm_quantizer").disable()
            # Keep weight-only export eligible when all attention quantizers are disabled.
            mtq.quantize(
                model.self_attention.linear_qkv,
                deepcopy(mtq.FP8_DEFAULT_CFG),
                lambda candidate: candidate(torch.ones(2, 4)),
            )
        plan = (
            modelopt_utils.build_modelopt_export_plan([task], model=[model]) if reuse_plan else None
        )
        quantizer = getattr(attention, f"{axis}_bmm_quantizer")
        if transform == "rotation":
            quantizer.set_from_attribute_config({"rotate": True})
        else:
            quantizer.pre_quant_scale = torch.tensor(0.5)
        assert quantizer.is_enabled != disabled
        with pytest.raises(
            RuntimeError, match=f"{axis.upper()} export does not support {transform}"
        ):
            if reuse_plan:
                modelopt_utils.prepare_modelopt_export_tasks(plan)
            else:
                modelopt_utils.build_modelopt_export_plan([task], model=[model])

    @pytest.mark.parametrize("reuse_plan", [False, True])
    def test_rotated_nvfp4_kv_recipe_is_rejected(self, reuse_plan):
        model, attention, task = _model_and_task("NVFP4")
        plan = (
            modelopt_utils.build_modelopt_export_plan([task], model=[model]) if reuse_plan else None
        )
        mtq.set_quantizer_by_cfg(model, deepcopy(mtq.NVFP4_KV_ROTATE_CFG["quant_cfg"]))
        assert not attention.q_bmm_quantizer.is_enabled
        assert attention.q_bmm_quantizer.rotate_is_enabled
        assert attention.k_bmm_quantizer.rotate_is_enabled
        with pytest.raises(RuntimeError, match="Q export does not support rotation"):
            if reuse_plan:
                modelopt_utils.prepare_modelopt_export_tasks(plan)
            else:
                modelopt_utils.build_modelopt_export_plan([task], model=[model])

    @pytest.mark.parametrize("axis", ["k", "v"])
    @pytest.mark.parametrize("reuse_plan", [False, True])
    @pytest.mark.parametrize(
        ("kv_format", "attributes"),
        [
            ("FP8", {"axis": -1}),
            ("FP8", {"type": "dynamic"}),
            ("FP8", {"block_sizes": {-1: 16, "type": "dynamic"}}),
            ("NVFP4", {"type": "dynamic"}),
            ("NVFP4", {"block_sizes": {-1: 32, "type": "dynamic", "scale_bits": (4, 3)}}),
            ("NVFP4", {"block_sizes": {-1: 16, "type": "static", "scale_bits": (4, 3)}}),
            ("NVFP4", {"block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (8, 0)}}),
            (
                "NVFP4",
                {
                    "block_sizes": {
                        -1: 16,
                        "type": "dynamic",
                        "scale_bits": (4, 3),
                        "four_over_six": True,
                    }
                },
            ),
        ],
    )
    def test_kv_export_rejects_unrepresented_layouts(self, kv_format, attributes, axis, reuse_plan):
        model, attention, task = _model_and_task(kv_format)
        plan = (
            modelopt_utils.build_modelopt_export_plan([task], model=[model]) if reuse_plan else None
        )
        getattr(attention, f"{axis}_bmm_quantizer").set_from_attribute_config(deepcopy(attributes))
        with pytest.raises(RuntimeError, match=f"{axis.upper()} export requires static symmetric"):
            if reuse_plan:
                modelopt_utils.prepare_modelopt_export_tasks(plan)
            else:
                modelopt_utils.build_modelopt_export_plan([task], model=[model])

    @pytest.mark.parametrize("kv_format", ["FP8", "NVFP4"])
    @pytest.mark.parametrize("axis", ["q", "k", "v"])
    @pytest.mark.parametrize("reuse_plan", [False, True])
    def test_kv_export_rejects_unrepresented_backend(
        self, kv_format, axis, reuse_plan, identity_quant_backend
    ):
        model, attention, task = _model_and_task(kv_format, query=True)
        plan = (
            modelopt_utils.build_modelopt_export_plan([task], model=[model]) if reuse_plan else None
        )
        quantizer = getattr(attention, f"{axis}_bmm_quantizer")
        quantizer.set_from_attribute_config({"backend": identity_quant_backend})
        inputs = torch.tensor([1.1, 2.3, 3.7, 4.9])
        torch.testing.assert_close(quantizer(inputs), inputs, rtol=0, atol=0)
        with pytest.raises(
            RuntimeError, match=f"{axis.upper()} export does not support custom quantization"
        ):
            if reuse_plan:
                modelopt_utils.prepare_modelopt_export_tasks(plan)
            else:
                modelopt_utils.build_modelopt_export_plan([task], model=[model])

    @pytest.mark.parametrize("kv_format", ["FP8", "NVFP4"])
    def test_disabled_query_backend_remains_compatible(self, kv_format, identity_quant_backend):
        model, attention, task = _model_and_task(kv_format)
        attention.q_bmm_quantizer.set_from_attribute_config({"backend": identity_quant_backend})
        plan = modelopt_utils.build_modelopt_export_plan([task], model=[model])
        modelopt_utils.prepare_modelopt_export_tasks(plan)

    @pytest.mark.parametrize("bad_scale", [0.0, float("nan"), float("inf")])
    def test_live_invalid_kv_scales_fail_instead_of_using_native_defaults(
        self, monkeypatch, bad_scale
    ):
        model, attention, task = _model_and_task()
        plan = modelopt_utils.build_modelopt_export_plan([task], model=[model])
        monkeypatch.setattr(
            weight_export,
            "capture_kv_cache_export_state",
            lambda *_args, **_kwargs: SimpleNamespace(
                k_scale=torch.tensor(bad_scale), v_scale=torch.tensor(1.0)
            ),
        )
        with pytest.raises(RuntimeError, match="finite and positive"):
            modelopt_utils.prepare_modelopt_export_tasks(plan)

    @pytest.mark.parametrize("axis", ["q", "k", "v"])
    def test_kv_tp_scales_use_query_max_and_require_matching_kv(self, monkeypatch, axis):
        model, _attention, task = _model_and_task(query=True)
        plan = modelopt_utils.build_modelopt_export_plan([task], model=[model])
        hook = modelopt_utils.prepare_modelopt_export_tasks(plan)[0].export_hook

        def gather(value):
            peer = value.clone()
            peer[("q", "k", "v").index(axis)] *= 2
            return [value, peer]

        monkeypatch.setattr(task.mapping, "gather_from_tp_ranks", gather)
        if axis == "q":
            exported = dict(hook(task.mapping.hf_param["q"], task.param_weight))
            assert exported["model.layers.0.self_attn.q_scale"].item() == 1.0
            assert exported["model.layers.0.self_attn.k_scale"].item() == 0.25
            assert exported["model.layers.0.self_attn.v_scale"].item() == 0.125
        else:
            with pytest.raises(ValueError, match="scales across TP"):
                list(hook(task.mapping.hf_param["q"], task.param_weight))

    def test_kv_capture_failure_reaches_every_rank(self, monkeypatch):
        model, _attention, task = _model_and_task()
        plan = modelopt_utils.build_modelopt_export_plan([task], model=[model])

        def fail(*_args, **_kwargs):
            raise ValueError("owner capture failed")

        # Only the last rank fails; the others must raise its error instead of entering the export.
        if torch.distributed.get_rank() == torch.distributed.get_world_size() - 1:
            monkeypatch.setattr(weight_export, "capture_kv_cache_export_state", fail)
        with pytest.raises(RuntimeError, match="owner capture failed"):
            modelopt_utils.prepare_modelopt_export_tasks(plan)

    def test_checkpoint_export_accepts_kv_cache_quantizers(self):
        model = torch.nn.Module()
        model.projection = torch.nn.Linear(16, 16)
        mtq.quantize(
            model.projection,
            deepcopy(mtq.FP8_DEFAULT_CFG),
            lambda candidate: candidate(torch.ones(2, 16)),
        )
        model.attention = torch.nn.Module()
        model.attention.k_bmm_quantizer = mtq.nn.TensorQuantizer()
        # KV-cache quantizers are exported as k_scale / v_scale.
        modelopt_utils.check_exportable_quantizers([model])

        model.projection.output_quantizer.enable()
        with pytest.raises(RuntimeError, match=r"\['projection\.output_quantizer'\]"):
            modelopt_utils.check_exportable_quantizers([model])


_FP8 = {"num_bits": (4, 3), "axis": None}
_FP8_WITH_KV_CACHE = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*weight_quantizer", "cfg": _FP8},
        {"quantizer_name": "*input_quantizer", "cfg": _FP8},
        {"quantizer_name": "*[kv]_bmm_quantizer", "cfg": _FP8},
        {"quantizer_name": "*output_layer*", "enable": False},
        {"quantizer_name": "*lm_head*", "enable": False},
        {"quantizer_name": "*embed_tokens*", "enable": False},
    ],
    "algorithm": "max",
}


def _pin_activation_ranges(model: torch.nn.Module) -> None:
    """Pin input and KV-cache ranges by layer, so both exports describe the same quantized model."""
    from modelopt.torch.quantization.nn import TensorQuantizer

    for name, quantizer in model.named_modules():
        if not (isinstance(quantizer, TensorQuantizer) and quantizer.is_enabled):
            continue
        layer = int(re.search(r"layers\.(\d+)\.", name).group(1))
        if name.endswith("input_quantizer"):
            amax = 4.0 + layer
        elif name.endswith(("k_bmm_quantizer", "v_bmm_quantizer")):
            # FP8 KV-cache scales are amax / 448, raised to at least one.
            amax = 448.0 * (2.0 + layer + (name.endswith("v_bmm_quantizer")))
        else:
            continue
        quantizer.amax = torch.tensor(amax, device="cuda")


def _load(path) -> tuple[dict[str, torch.Tensor], dict]:
    weights = {}
    for shard in sorted(path.glob("*.safetensors")):
        weights.update(load_file(shard))
    return weights, json.loads((path / "config.json").read_text())


# ModelOpt's HF-side export of the toy, run alone: its exporter would treat the test world's ranks
# as holders of one distributed model.
_HF_SIDE_EXPORT = """
import sys
from copy import deepcopy

import modelopt.torch.quantization as mtq
import torch
from modelopt.torch.export import export_hf_checkpoint
from transformers import LlamaForCausalLM

from tests.unit_tests.bridge.test_modelopt_kv import _FP8_WITH_KV_CACHE, _pin_activation_ranges

model = LlamaForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16).cuda()
mtq.quantize(model, deepcopy(_FP8_WITH_KV_CACHE))
_pin_activation_ranges(model)
export_hf_checkpoint(model, export_dir=sys.argv[2])
"""


@pytest.fixture(scope="class")
def llama_with_hf_side_export(tmp_path_dist_ckpt) -> Iterator[tuple[Path, Path]]:
    """A tiny Llama checkpoint, and ModelOpt's HF-side export of it with an FP8 KV cache."""
    Utils.initialize_distributed()
    with TempNamedDir(tmp_path_dist_ckpt / "modelopt_kv_export") as root:
        hf_path, baseline = root / "hf", root / "baseline"
        if torch.distributed.get_rank() == 0:
            config = LlamaConfig(
                architectures=["LlamaForCausalLM"],
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
                vocab_size=128,
            )
            torch.manual_seed(1234)
            LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(hf_path)
            # The export saves the source tokenizer next to the weights.
            vocab = {f"token{i}": i for i in range(config.vocab_size)}
            PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="token0")), unk_token="token0"
            ).save_pretrained(hf_path)
            env = {
                name: value
                for name, value in os.environ.items()
                if name not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
                and not name.startswith(("TORCHELASTIC_", "GROUP_", "ROLE_", "LOCAL_WORLD"))
            }
            subprocess.run(
                [sys.executable, "-c", _HF_SIDE_EXPORT, str(hf_path), str(baseline)],
                cwd=Path(__file__).parents[3],
                env=env,
                check=True,
                timeout=600,
            )
        torch.distributed.barrier()
        yield hf_path, baseline


class TestKVCacheCheckpointExport:
    """A quantized KV cache is saved as ModelOpt's HF-side export of the same model saves it."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("tp", [1, 2])
    def test_kv_scales_match_modelopt_hf_export(self, llama_with_hf_side_export, tmp_path, tp):
        if torch.distributed.get_world_size() % tp:
            pytest.skip(f"TP={tp} needs a world size divisible by {tp}")
        Utils.initialize_model_parallel(tp, 1)
        hf_path, baseline = llama_with_hf_side_export

        bridge = AutoBridge.from_hf_pretrained(hf_path)
        model_config = bridge.get_model_config()
        model_config.transformer.tensor_model_parallel_size = tp
        models = bridge.get_model(model_config, wrap_with_ddp=False)
        for chunk in models:
            chunk = unwrap_model(chunk)
            # Without a forward loop, "max" calibrates the weights only.
            mtq.quantize(chunk, deepcopy(_FP8_WITH_KV_CACHE))
            _pin_activation_ranges(chunk)
        # Only rank 0 writes, so every rank reads its own export.
        bridge.save_hf_pretrained_modelopt(models, tmp_path / "megatron", show_progress=False)
        if torch.distributed.get_rank() != 0:
            return
        weights, hf_config = _load(tmp_path / "megatron")
        expected, expected_config = _load(baseline)

        quantization = hf_config["quantization_config"]
        assert quantization["kv_cache_scheme"] == {"dynamic": False, "num_bits": 8, "type": "float"}
        assert (
            quantization["kv_cache_scheme"]
            == expected_config["quantization_config"]["kv_cache_scheme"]
        )
        kv_scales = {
            name: tensor
            for name, tensor in weights.items()
            if name.endswith((".k_scale", ".v_scale"))
        }
        # ModelOpt's HF-side exporter attaches the scales to k_proj / v_proj; vLLM reads both names.
        expected_kv_scales = {
            re.sub(r"\.([kv])_proj\.\1_scale$", r".\1_scale", name): tensor
            for name, tensor in expected.items()
            if name.endswith(("k_scale", "v_scale"))
        }
        assert sorted(kv_scales) == sorted(expected_kv_scales)
        assert len(kv_scales) == 4  # K and V of both layers
        # The query isn't quantized.
        assert not any(name.endswith(".q_scale") for name in weights)
        for name, tensor in kv_scales.items():
            # ModelOpt's exporter stores the scales with shape (1,).
            expected_scale = expected_kv_scales[name].reshape(tensor.shape)
            torch.testing.assert_close(tensor, expected_scale, rtol=0, atol=0)
        assert kv_scales["model.layers.1.self_attn.v_scale"].item() == 4.0
