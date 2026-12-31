# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit source defaults reach ordinary and ModelOpt export callers."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.bridge.conversion import modelopt_utils
from megatron.bridge.conversion.model_bridge import WeightConversionTask
from megatron.bridge.conversion.param_mapping import ReplicatedMapping


@pytest.mark.parametrize("weight_dtype", ["source", "megatron", torch.float32])
def test_modelopt_plan_skips_source_codec_before_packing(monkeypatch, weight_dtype):
    """The source-policy task gets a concrete dtype before ModelOpt packs logical weights."""
    weight_export = pytest.importorskip("modelopt.torch.export.quantized_weight_export")
    from modelopt.torch.quantization.config import QuantizerAttributeConfig
    from modelopt.torch.quantization.nn import TensorQuantizer

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    model = torch.nn.Linear(32, 2, bias=False, dtype=torch.bfloat16)
    model.weight_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=(2, 1), block_sizes={-1: 32, "type": "dynamic", "scale_bits": (8, 0)}
        )
    )
    mapping = ReplicatedMapping("weight", "model.projection.weight")
    mapping.set_process_groups_from_pg_collection(
        SimpleNamespace(pp=SimpleNamespace(size=lambda: 1, rank=lambda: 0))
    )
    task = WeightConversionTask(
        param_name="weight",
        global_param_name="weight",
        mapping=mapping,
        megatron_module=model,
        param_weight=model.weight,
        weight_dtype=weight_dtype,
    )
    spec = weight_export.get_quantized_weight_export_spec(model)
    # Only metadata capture is substituted; plan construction and HF configuration are real.
    monkeypatch.setattr(
        modelopt_utils,
        "_capture_source_spec",
        lambda _: modelopt_utils._SourceState(
            spec, tuple(model.weight.shape), weight_dtype=model.weight.dtype
        ),
    )

    plan = modelopt_utils.build_modelopt_export_plan([task], model=[model])

    prepared = plan.conversion_tasks[0]
    assert prepared.weight_dtype == (torch.bfloat16 if weight_dtype == "source" else weight_dtype)
    assert prepared.skip_requantize
    assert plan.quantized_params == frozenset({"weight"})
    assert plan.quantization_config["quant_algo"] == "W4A16_MXFP4"
    assert plan.quantization_config["config_groups"]["group_0"]["weights"]["num_bits"] == 4


@pytest.mark.parametrize(
    ("export_weight_dtype", "expected"),
    [(None, "source"), ("source", "source"), ("megatron", "megatron"), ("float32", torch.float32)],
)
def test_conversion_cli_passes_export_dtype_policy(
    tmp_path, monkeypatch, export_weight_dtype, expected
):
    import megatron.bridge.decorators

    directory = Path(__file__).resolve().parents[3] / "examples/bridge/conversion"
    arguments_spec = importlib.util.spec_from_file_location(
        "bridge_conversion_arguments_test", directory / "arguments.py"
    )
    arguments = importlib.util.module_from_spec(arguments_spec)
    arguments_spec.loader.exec_module(arguments)
    command = [
        "export",
        "--device",
        "gpu",
        "--hf-model",
        "reference",
        "--megatron-path",
        str(tmp_path),
        "--hf-path",
        str(tmp_path / "output"),
    ]
    if export_weight_dtype is not None:
        command.extend(["--export-weight-dtype", export_weight_dtype])
    launcher = arguments.build_parser(include_execution=True)
    parsed = launcher.parse_args(command)
    worker = arguments.build_parser(include_execution=False).parse_args(
        arguments.conversion_worker_args(parsed)
    )
    if export_weight_dtype in ("source", "megatron"):
        # Export policies are not valid dtypes for constructing the native model.
        with pytest.raises(SystemExit):
            launcher.parse_args([*command, "--torch-dtype", export_weight_dtype])
    # Import the real CLI without its launcher wrapper: this is a single-process caller test.
    monkeypatch.setattr(megatron.bridge.decorators, "torchrun_main", lambda function: function)
    utils_spec = importlib.util.spec_from_file_location("utils", directory / "utils.py")
    utils = importlib.util.module_from_spec(utils_spec)
    monkeypatch.setitem(sys.modules, "utils", utils)
    utils_spec.loader.exec_module(utils)
    backend_spec = importlib.util.spec_from_file_location(
        "bridge_conversion_gpu_backend_test", directory / "gpu_backend.py"
    )
    backend = importlib.util.module_from_spec(backend_spec)
    backend_spec.loader.exec_module(backend)
    model_config = SimpleNamespace(
        transformer=object(), pipeline_model_parallel_layout=None, finalize=lambda: None
    )
    bridge = Mock(hf_pretrained=SimpleNamespace(config=None))
    bridge.get_model_config.return_value = model_config
    monkeypatch.setattr(backend.AutoBridge, "from_hf_pretrained", lambda *args, **kwargs: bridge)
    monkeypatch.setattr(
        backend.AutoBridge,
        "from_auto_config",
        lambda *args, **kwargs: SimpleNamespace(hf_pretrained=object()),
    )
    for name in (
        "_ensure_distributed_initialized",
        "_prepare_distributed_output",
        "_configure_model_config",
        "_maybe_restore_pipeline_layout",
    ):
        monkeypatch.setattr(backend, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "is_safe_repo", lambda **kwargs: False)
    monkeypatch.setattr(backend, "resolve_hf_model_revision", lambda *args, **kwargs: "reference")

    backend.export_checkpoint(
        hf_model="reference",
        hf_revision=None,
        megatron_path=str(tmp_path),
        hf_path=str(tmp_path / "output"),
        tp=1,
        pp=1,
        ep=1,
        etp=1,
        torch_dtype="bfloat16",
        trust_remote_code=False,
        strict=True,
        show_progress=False,
        distributed_save=False,
        save_every_n_ranks=1,
        distributed_timeout_minutes=None,
        export_weight_dtype=worker.export_weight_dtype,
        overwrite=False,
    )

    assert bridge.save_hf_pretrained.call_args.kwargs["weight_dtype"] == expected
