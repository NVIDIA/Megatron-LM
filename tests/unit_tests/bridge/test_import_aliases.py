# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Legacy imports must retain canonical class identity and module state."""

import importlib
import pickle
import sys
from unittest.mock import patch

import pytest

import megatron.bridge
from megatron.bridge import _import_aliases
from megatron.training.config.instantiate_utils import instantiate


@pytest.mark.parametrize(
    ("legacy", "canonical"),
    [
        (
            "models.nemotron_omni.nemotron_omni_bridge",
            "models.nemotron.nemotron_omni.nemotron_omni_bridge",
        ),
        (
            "models.nemotron_3.super_vl_builder",
            "models.nemotron.nemotron_3_5_super_vl.super_vl_builder",
        ),
        ("models.glm5next.modeling_glm53flash.model", "models.glm.glm53flash.modeling.model"),
        ("models.gemma_vl.gemma4_vl_bridge", "models.gemma.gemma_vl.gemma4_vl_bridge"),
        ("models.qwen_vl.qwen35_vl_bridge", "models.qwen.qwen_vl.qwen35_vl_bridge"),
        ("models.conversion.param_mapping", "conversion.param_mapping"),
        ("models.transformer_config", "models.common.transformer_config"),
        ("recipes.llama", "models.llama.recipes.h100.llama"),
        ("recipes.utils.optimizer_utils", "utils.recipe_utils"),
    ],
)
def test_legacy_import_shares_module_and_metadata(legacy, canonical):
    canonical_name = f"megatron.bridge.{canonical}"
    new = importlib.import_module(canonical_name)
    metadata = (new.__name__, new.__package__, new.__spec__, new.__loader__)
    old = importlib.import_module(f"megatron.bridge.{legacy}")
    assert old is new
    assert (new.__name__, new.__package__, new.__spec__, new.__loader__) == metadata
    assert new.__spec__.name == canonical_name


def test_from_imports_follow_renamed_and_split_children(monkeypatch):
    for parent, child in (
        ("models.glm.glm53flash", "modeling_glm53flash"),
        ("models.nemotron.nemotron_3", "modeling_super_vl"),
        ("models.nemotron.nemotron_3", "super_vl_builder"),
        ("models.common.recipes", "optimizer_utils"),
    ):
        package = importlib.import_module(f"megatron.bridge.{parent}")
        monkeypatch.delattr(package, child, raising=False)

    from megatron.bridge.models.glm5next import modeling_glm53flash
    from megatron.bridge.models.nemotron_3 import modeling_super_vl, super_vl_builder
    from megatron.bridge.recipes.utils import optimizer_utils

    assert modeling_glm53flash is importlib.import_module(
        "megatron.bridge.models.glm.glm53flash.modeling"
    )
    assert modeling_super_vl is importlib.import_module(
        "megatron.bridge.models.nemotron.nemotron_3_5_super_vl.modeling.modeling_super_vl"
    )
    assert super_vl_builder is importlib.import_module(
        "megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_builder"
    )
    assert optimizer_utils is importlib.import_module("megatron.bridge.utils.recipe_utils")


def test_patch_through_legacy_path_changes_canonical_module():
    from megatron.bridge.models.nemotron.nemotron_omni import nemotron_omni_bridge

    original = nemotron_omni_bridge.NemotronOmniBridge
    with patch(
        "megatron.bridge.models.nemotron_omni.nemotron_omni_bridge.NemotronOmniBridge"
    ) as value:
        assert nemotron_omni_bridge.NemotronOmniBridge is value
    assert nemotron_omni_bridge.NemotronOmniBridge is original


def test_legacy_config_targets_and_pickled_classes_keep_identity():
    from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_config import (
        NemotronOmniModelConfig,
    )

    target = "megatron.bridge.models.nemotron_omni.nemotron_omni_config.NemotronOmniModelConfig"
    assert instantiate({"_target_": target, "_call_": False}) is NemotronOmniModelConfig
    serialized_class = (
        b"cmegatron.bridge.models.nemotron_omni.nemotron_omni_config\n"
        b"NemotronOmniModelConfig\n."
    )
    assert pickle.loads(serialized_class) is NemotronOmniModelConfig


def test_existing_family_exports_keep_class_identity():
    from megatron.bridge.models.bailing import BailingMoeV2Bridge
    from megatron.bridge.models.bailing.bailing_moe_v2 import BailingMoeV2Bridge as canonical

    assert BailingMoeV2Bridge is canonical


@pytest.fixture
def lazy_alias(monkeypatch, tmp_path):
    """Provide a module absent from Bridge's eager model registration imports."""
    old = "megatron.bridge._alias_test_legacy"
    new = "megatron.bridge._alias_test_canonical"
    source = tmp_path / "_alias_test_canonical.py"
    source.write_text("token = object()\n")
    monkeypatch.setattr(megatron.bridge, "__path__", [*megatron.bridge.__path__, str(tmp_path)])
    monkeypatch.setitem(_import_aliases._ALIASES, "_alias_test_legacy", "_alias_test_canonical")
    yield old, new, source
    for name in (old, new):
        sys.modules.pop(name, None)
        vars(megatron.bridge).pop(name.rpartition(".")[2], None)


@pytest.mark.parametrize("legacy_first", [True, False])
def test_lazy_alias_executes_module_once_in_either_import_order(lazy_alias, legacy_first):
    old, new, _ = lazy_alias
    assert old not in sys.modules and new not in sys.modules
    first, second = (old, new) if legacy_first else (new, old)
    module = importlib.import_module(first)
    token = module.token
    assert importlib.import_module(second) is module
    assert module.token is token
    assert module.__spec__.name == module.__name__ == new


def test_alias_preserves_optional_dependency_errors(lazy_alias):
    old, new, source = lazy_alias
    source.write_text("import bridge_test_missing_dependency\n")
    with pytest.raises(ModuleNotFoundError) as error:
        importlib.import_module(old)
    assert error.value.name == "bridge_test_missing_dependency"
    assert old not in sys.modules and new not in sys.modules


def test_installation_is_idempotent():
    before = tuple(sys.meta_path)
    _import_aliases.install_import_aliases()
    assert tuple(sys.meta_path) == before
