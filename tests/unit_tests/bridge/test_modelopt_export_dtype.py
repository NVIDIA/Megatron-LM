# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dtypes of unquantized tensors saved alongside packed ModelOpt weights."""

from copy import deepcopy

import pytest
import torch
from safetensors.torch import load_file

from megatron.bridge.conversion import modelopt_utils
from megatron.bridge.conversion.model_bridge import (
    HFWeightTuple,
    MegatronModelBridge,
    WeightConversionTask,
)
from megatron.bridge.conversion.param_mapping import ColumnParallelMapping, ReplicatedMapping

mtq = pytest.importorskip("modelopt.torch.quantization")
pytest.importorskip("modelopt.torch.export.quantized_weight_export")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("weight_dtype", "expected_dtype", "expected_value"),
    [
        pytest.param("source", torch.float32, 1.000244140625, id="default"),
        pytest.param(torch.bfloat16, torch.bfloat16, 1.0, id="explicit-bf16"),
        pytest.param(torch.float16, torch.float16, 1.0, id="explicit-fp16"),
    ],
)
def test_modelopt_saves_unquantized_tensor_at_export_dtype(
    tmp_path, monkeypatch, weight_dtype, expected_dtype, expected_value
):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    model = torch.nn.Module()
    linear = torch.nn.Linear(4, 4, bias=False)
    torch.nn.init.constant_(linear.weight, 0.25)
    model.projection = mtq.quantize(
        linear, deepcopy(mtq.FP8_DEFAULT_CFG), lambda module: module(torch.ones(1, 4))
    )
    model.register_buffer("state", torch.ones(1, dtype=torch.bfloat16))

    weight_name = "model.projection.weight"
    state_name = "model.state"
    plan = modelopt_utils.build_modelopt_export_plan(
        [
            WeightConversionTask(
                param_name="weight",
                global_param_name="projection.weight",
                mapping=ColumnParallelMapping("projection.weight", weight_name),
                megatron_module=model.projection,
                param_weight=model.projection.weight,
            ),
            WeightConversionTask(
                param_name="state",
                global_param_name="state",
                mapping=ReplicatedMapping("state", state_name),
                megatron_module=model,
                param_weight=model.state,
                weight_dtype=weight_dtype,
            ),
        ],
        model=[model],
    )

    # A model's HF conversion can produce an FP32 value from a BF16 source.
    converted = {weight_name: model.projection.weight, state_name: model.state.float() + 2**-12}
    exported = []
    for task in modelopt_utils.prepare_modelopt_export_tasks(plan):
        name = task.mapping.hf_param
        cast = MegatronModelBridge._cast_export_weight_dtype(
            {name: converted[name]}, task.weight_dtype
        )
        exported.extend(
            HFWeightTuple(name, cast[name]).iter_finalized(cpu=True, export_hook=task.export_hook)
        )

    modelopt_utils.save_safetensors_shards(iter(exported), tmp_path, max_shard_size=1 << 20)
    stored = load_file(tmp_path / "model.safetensors")

    assert stored[state_name].dtype == expected_dtype
    assert stored[state_name].item() == expected_value
    assert stored[weight_name].dtype == torch.float8_e4m3fn
    assert "model.projection.weight_scale" in stored
