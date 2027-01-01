# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

MULTIMODAL_EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "multimodal"
sys.path.insert(0, str(MULTIMODAL_EXAMPLE_DIR))

import layer_specs  # noqa: E402


@pytest.mark.parametrize(
    "config", [None, SimpleNamespace(num_moe_experts=None, moe_grouped_gemm=False)]
)
def test_non_moe_hybrid_layer_spec_has_no_moe_layer(monkeypatch, config):
    # Transformer Engine classes are None when it is not installed.
    monkeypatch.setattr(layer_specs, "not_none", lambda x: x or MagicMock())

    spec = layer_specs.get_hybrid_layer_spec_te(config)

    assert spec.submodules.moe_layer is None
    assert spec.submodules.mlp_layer is not None
