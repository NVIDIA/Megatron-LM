# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HF export metadata and errors describe the requested conversion."""

import copy
import json
import os
import traceback
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
import torch
from transformers import PretrainedConfig

from megatron.bridge.conversion import auto_bridge
from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import DeepSeekV4Bridge


@pytest.mark.parametrize(
    ("source_dtype", "native_dtype", "policy", "expected_dtype", "expected_expert"),
    [
        (torch.bfloat16, torch.float32, "megatron", "float32", "fp32"),
        (torch.float32, torch.bfloat16, "megatron", "bfloat16", "bf16"),
        (torch.bfloat16, torch.float32, torch.float16, "float16", "fp16"),
        (torch.bfloat16, None, "megatron", "bfloat16", "bf16"),
    ],
)
def test_saved_config_uses_export_dtype_without_mutating_reference(
    tmp_path, monkeypatch, source_dtype, native_dtype, policy, expected_dtype, expected_expert
):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    config = PretrainedConfig(
        dtype=source_dtype, expert_dtype="bf16", quantization_config={"quant_method": "fp8"}
    )
    config.text_config = {
        "dtype": str(source_dtype).removeprefix("torch."),
        "expert_dtype": "bf16",
        "quantization_config": {"quant_method": "fp8"},
    }
    original = copy.deepcopy(config.to_dict())
    output = tmp_path / f"export-{os.getpid()}"
    bridge = object.__new__(AutoBridge)
    bridge.hf_pretrained = config
    bridge.hf_model_id = None
    bridge.trust_remote_code = False
    native = SimpleNamespace(config=SimpleNamespace(params_dtype=native_dtype))
    with (
        patch.object(
            AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=DeepSeekV4Bridge()
        ),
        patch.object(AutoBridge, "_get_model_instance", return_value=native),
    ):
        bridge._save_hf_artifacts(output, None, model=[native], weight_dtype=policy)

    saved = json.loads((output / "config.json").read_text())
    for scope in (saved, saved["text_config"]):
        assert scope["dtype"] == expected_dtype
        assert scope["expert_dtype"] == expected_expert
        assert "quantization_config" not in scope
    assert config.to_dict() == original


def test_local_export_error_keeps_original_exception_and_traceback(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    def fail_artifact_write():
        raise OSError("Disk is full")

    try:
        fail_artifact_write()
    except OSError as error:
        original = error

    with pytest.raises(OSError, match="Disk is full") as caught:
        auto_bridge._raise_hf_export_errors(original, "HF artifact export failed")

    assert caught.value is original
    assert "fail_artifact_write" in {
        frame.name for frame in traceback.extract_tb(caught.value.__traceback__)
    }


def test_local_export_error_keeps_its_original_exception_chain(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    def read_reference():
        raise FileNotFoundError("Missing reference configuration")

    def write_artifacts():
        try:
            read_reference()
        except FileNotFoundError as error:
            raise ValueError("Invalid reference") from error

    try:
        write_artifacts()
    except ValueError as error:
        original = error
    cause = original.__cause__
    original_context = original.__context__

    with pytest.raises(ValueError, match="Invalid reference") as caught:
        auto_bridge._raise_hf_export_errors(original, "HF artifact export failed")

    assert caught.value is original
    assert caught.value.__cause__ is cause
    assert caught.value.__context__ is original_context
    assert isinstance(cause, FileNotFoundError)
    assert "write_artifacts" in {
        frame.name for frame in traceback.extract_tb(caught.value.__traceback__)
    }
    assert "read_reference" in {frame.name for frame in traceback.extract_tb(cause.__traceback__)}


def test_peer_export_error_uses_synchronized_summary(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    def peer_error(message, group, context):
        assert message is None
        raise RuntimeError(f"{context}: OSError: Disk is full")

    monkeypatch.setattr(auto_bridge, "_raise_distributed_errors", peer_error)
    with pytest.raises(RuntimeError, match="HF artifact export failed: OSError: Disk is full"):
        auto_bridge._raise_hf_export_errors(None, "HF artifact export failed")


@pytest.mark.parametrize("policy", ["megatron", torch.bfloat16])
def test_fp8_export_policy_conflict_is_reported_before_task_build(policy):
    bridge = object.__new__(AutoBridge)
    bridge.export_weight_dtype = "fp8"
    with patch.object(bridge, "_validate_fp8_export_config") as validate:
        with pytest.raises(ValueError, match="export_weight_dtype='fp8'"):
            bridge.export_hf_weights([], weight_dtype=policy)
    validate.assert_not_called()
