# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec

MULTIMODAL_EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "multimodal"
sys.path.insert(0, str(MULTIMODAL_EXAMPLE_DIR))

import layer_specs  # noqa: E402


def test_hybrid_layer_spec_builds_moe_layer(monkeypatch):
    # The autospec rejects arguments that the real function does not accept.
    get_moe_module_spec = create_autospec(layer_specs.get_moe_module_spec)
    monkeypatch.setattr(layer_specs, "get_moe_module_spec", get_moe_module_spec)
    # Transformer Engine classes are None when it is not installed.
    monkeypatch.setattr(layer_specs, "not_none", lambda x: x or MagicMock())

    config = SimpleNamespace(num_moe_experts=8, moe_grouped_gemm=True)
    spec = layer_specs.get_hybrid_layer_spec_te(config)

    get_moe_module_spec.assert_called_once_with(use_te=True, num_experts=8, moe_grouped_gemm=True)
    assert spec.submodules.moe_layer.submodules.mlp is get_moe_module_spec.return_value
