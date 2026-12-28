# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest

yaml = pytest.importorskip("yaml")

from megatron.training.yaml_arguments import load_yaml


def test_load_yaml_substitutes_environment_variables(tmp_path, monkeypatch):
    monkeypatch.setenv("MEGATRON_TEST_YAML_VALUE", "from-env")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("value: ${MEGATRON_TEST_YAML_VALUE}\n", encoding="utf-8")

    config = load_yaml(str(config_path))

    assert config.value == "from-env"


def test_load_yaml_rejects_missing_environment_variable(tmp_path, monkeypatch):
    monkeypatch.delenv("MEGATRON_TEST_YAML_MISSING", raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("value: ${MEGATRON_TEST_YAML_MISSING}\n", encoding="utf-8")

    with pytest.raises(AssertionError, match="MEGATRON_TEST_YAML_MISSING"):
        load_yaml(str(config_path))


def test_safe_load_keeps_omega_conf_interpolations(monkeypatch):
    monkeypatch.delenv("MEGATRON_TEST_LR", raising=False)
    assert yaml.safe_load("value: ${oc.env:MEGATRON_TEST_LR}\n") == {
        "value": "${oc.env:MEGATRON_TEST_LR}"
    }
