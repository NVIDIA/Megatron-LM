# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

import copy
import logging
from dataclasses import dataclass, field

import pytest

from megatron.training.config.container import ConfigContainerBase


@pytest.fixture(autouse=True)
def _disable_allowlist():
    """Temporarily disable allowlist to fully test utils logic with local test targets."""
    from megatron.training.config.instantiate_utils import target_allowlist

    target_allowlist.disable()
    yield
    target_allowlist.enable()


# Test dataclasses for testing
@dataclass
class SimpleDataclass:
    """Simple dataclass for testing."""

    name: str = "test"
    value: int = 42


@dataclass
class DataclassWithInitFalse:
    """Dataclass with init=False field for testing backward compatibility."""

    name: str = "test"
    value: int = 42
    computed_field: str = field(init=False, default="computed")

    def __post_init__(self):
        self.computed_field = f"computed_{self.name}"


@dataclass
class NestedDataclassWithInitFalse:
    """Nested dataclass with init=False field."""

    inner: DataclassWithInitFalse = None
    metadata: dict = field(default_factory=dict)
    cached_result: list = field(init=False, default_factory=list)


def _dump_and_load(value):
    """Return ``value`` as the run-config YAML writer stores it and the reader parses it."""
    import yaml

    from megatron.training.config.yaml_utils import safe_yaml_representers

    with safe_yaml_representers():
        return yaml.safe_load(yaml.safe_dump(value))


class TestBackwardCompatibility:
    """Test suite for backward compatibility functions."""

    def test_generic_serialization_exclusions(self):
        from megatron.training.config.utils import serialize_dataclass

        config = NestedDataclassWithInitFalse(
            inner=DataclassWithInitFalse(),
            metadata={"items": (DataclassWithInitFalse(name="nested"),)},
        )
        result = serialize_dataclass(
            config, skip_fields=frozenset({"computed_field", "cached_result"})
        )
        assert "cached_result" not in result
        assert "computed_field" not in result["inner"]
        assert "computed_field" not in result["metadata"]["items"][0]
        assert result["metadata"]["items"][0]["name"] == "nested"
        assert config.inner.computed_field == "computed_test"

    def test_get_init_false_fields_with_init_false(self):
        """Test _get_init_false_fields correctly identifies init=False fields."""
        from megatron.training.config.utils import _get_init_false_fields

        result = _get_init_false_fields(DataclassWithInitFalse)
        assert "computed_field" in result
        assert "name" not in result
        assert "value" not in result

    def test_get_init_false_fields_no_init_false(self):
        """Test _get_init_false_fields returns empty set for normal dataclass."""
        from megatron.training.config.utils import _get_init_false_fields

        result = _get_init_false_fields(SimpleDataclass)
        assert result == frozenset()

    def test_get_init_false_fields_non_dataclass(self):
        """Test _get_init_false_fields returns empty set for non-dataclass."""
        from megatron.training.config.utils import _get_init_false_fields

        result = _get_init_false_fields(str)
        assert result == frozenset()

    def test_resolve_target_class_valid(self):
        """Test _resolve_target_class resolves valid class path."""
        from megatron.training.config.utils import _resolve_target_class

        result = _resolve_target_class("megatron.training.config.container.ConfigContainerBase")
        assert result is ConfigContainerBase

    def test_resolve_target_class_invalid(self):
        """Test _resolve_target_class returns None for invalid path."""
        from megatron.training.config.utils import _resolve_target_class

        result = _resolve_target_class("nonexistent.module.ClassName")
        assert result is None

    def test_resolve_target_class_malformed(self):
        """Test _resolve_target_class handles malformed paths gracefully."""
        from megatron.training.config.utils import _resolve_target_class

        result = _resolve_target_class("no_dots")
        assert result is None

    def test_sanitize_dataclass_config_removes_init_false_fields(self):
        """Test sanitize_dataclass_config removes init=False fields."""
        from megatron.training.config.utils import sanitize_dataclass_config

        config = {
            "_target_": "tests.unit_tests.training.config.test_utils.DataclassWithInitFalse",
            "name": "test_name",
            "value": 123,
            "computed_field": "should_be_removed",
        }

        result = sanitize_dataclass_config(config)

        assert "name" in result
        assert "value" in result
        assert "_target_" in result
        assert "computed_field" not in result

    def test_sanitize_dataclass_config_preserves_normal_fields(self):
        """Test sanitize_dataclass_config preserves fields without init=False."""
        from megatron.training.config.utils import sanitize_dataclass_config

        config = {
            "_target_": "tests.unit_tests.training.config.test_utils.SimpleDataclass",
            "name": "preserved",
            "value": 999,
        }

        result = sanitize_dataclass_config(config)

        assert result["name"] == "preserved"
        assert result["value"] == 999
        assert result["_target_"] == config["_target_"]

    def test_sanitize_dataclass_config_handles_nested_configs(self):
        """Test sanitize_dataclass_config recursively processes nested configs."""
        from megatron.training.config.utils import sanitize_dataclass_config

        config = {
            "_target_": "tests.unit_tests.training.config.test_utils.NestedDataclassWithInitFalse",
            "inner": {
                "_target_": "tests.unit_tests.training.config.test_utils.DataclassWithInitFalse",
                "name": "inner_test",
                "value": 42,
                "computed_field": "nested_computed_should_be_removed",
            },
            "metadata": {"key": "value"},
            "cached_result": ["should", "be", "removed"],
        }

        result = sanitize_dataclass_config(config)

        # Top-level init=False field removed
        assert "cached_result" not in result
        # Nested init=False field removed
        assert "computed_field" not in result["inner"]
        # Normal fields preserved
        assert result["inner"]["name"] == "inner_test"
        assert result["metadata"] == {"key": "value"}

    def test_sanitize_dataclass_config_handles_lists_of_configs(self):
        """Test sanitize_dataclass_config processes lists containing configs."""
        from megatron.training.config.utils import sanitize_dataclass_config

        config = {
            "_target_": "some.module.ListContainer",
            "items": [
                {
                    "_target_": "tests.unit_tests.training.config.test_utils.DataclassWithInitFalse",
                    "name": "item1",
                    "computed_field": "remove_me",
                },
                {
                    "_target_": "tests.unit_tests.training.config.test_utils.DataclassWithInitFalse",
                    "name": "item2",
                    "computed_field": "remove_me_too",
                },
            ],
        }

        result = sanitize_dataclass_config(config)

        assert "computed_field" not in result["items"][0]
        assert "computed_field" not in result["items"][1]
        assert result["items"][0]["name"] == "item1"
        assert result["items"][1]["name"] == "item2"

    def test_sanitize_dataclass_config_no_target(self):
        """Test sanitize_dataclass_config handles dicts without _target_."""
        from megatron.training.config.utils import sanitize_dataclass_config

        config = {"key": "value", "number": 42}
        result = sanitize_dataclass_config(config)

        assert result == config

    def test_sanitize_dataclass_config_non_dict_input(self):
        """Test sanitize_dataclass_config handles non-dict input."""
        from megatron.training.config.utils import sanitize_dataclass_config

        assert sanitize_dataclass_config("string") == "string"
        assert sanitize_dataclass_config(42) == 42
        assert sanitize_dataclass_config(None) is None

    def test_sanitize_dataclass_config_unresolvable_target(self):
        """Test sanitize_dataclass_config handles unresolvable _target_."""
        from megatron.training.config.utils import sanitize_dataclass_config

        config = {"_target_": "nonexistent.module.Class", "field1": "value1", "field2": "value2"}

        result = sanitize_dataclass_config(config)

        # All fields preserved when target can't be resolved
        assert result == config

    def test_sanitize_dataclass_config_sanitizes_model(self):
        """Test sanitize_dataclass_config sanitizes model section with init=False fields."""
        from megatron.training.config.utils import sanitize_dataclass_config

        run_config = {
            "model": {
                "_target_": "tests.unit_tests.training.config.test_utils.DataclassWithInitFalse",
                "name": "model_name",
                "value": 100,
                "computed_field": "should_be_removed",
            },
            "training": {"lr": 0.001},
            "tokenizer": {"type": "sentencepiece"},
        }

        result = sanitize_dataclass_config(run_config)

        assert "computed_field" not in result["model"]
        assert result["model"]["name"] == "model_name"
        assert result["training"] == {"lr": 0.001}
        assert result["tokenizer"] == {"type": "sentencepiece"}

    def test_sanitize_dataclass_config_sanitizes_all_sections(self):
        """Test sanitize_dataclass_config sanitizes all sections, not just model."""
        from megatron.training.config.utils import sanitize_dataclass_config

        run_config = {
            "model": {
                "_target_": "tests.unit_tests.training.config.test_utils.DataclassWithInitFalse",
                "name": "model_name",
                "computed_field": "should_be_removed_from_model",
            },
            "training": {
                "_target_": "tests.unit_tests.training.config.test_utils.DataclassWithInitFalse",
                "name": "training_config",
                "computed_field": "should_be_removed_from_training",
            },
            "data": {
                "_target_": "tests.unit_tests.training.config.test_utils.DataclassWithInitFalse",
                "name": "data_config",
                "computed_field": "should_be_removed_from_data",
            },
        }

        result = sanitize_dataclass_config(run_config)

        # All sections should have init=False fields removed
        assert "computed_field" not in result["model"]
        assert "computed_field" not in result["training"]
        assert "computed_field" not in result["data"]

        # Regular fields should be preserved
        assert result["model"]["name"] == "model_name"
        assert result["training"]["name"] == "training_config"
        assert result["data"]["name"] == "data_config"


class TestHuggingFaceConfigTargets:
    """Test sanitize_dataclass_config with the ``Cls.from_dict`` targets of Hugging Face configs."""

    def test_class_target_is_still_sanitized(self):
        """Test a class target still loses its init=False fields next to a Hugging Face config."""
        transformers = pytest.importorskip("transformers")
        from megatron.training.config.utils import sanitize_dataclass_config

        config = _dump_and_load(
            {
                "_target_": "tests.unit_tests.training.config.test_utils.NestedDataclassWithInitFalse",
                "metadata": {"text_config": transformers.LlamaConfig(num_hidden_layers=2)},
                "cached_result": ["should", "be", "removed"],
            }
        )

        result = sanitize_dataclass_config(copy.deepcopy(config))

        assert "cached_result" not in result
        assert result["metadata"] == config["metadata"]

    @pytest.mark.parametrize(
        ("config_name", "kwargs"),
        [("LlamaConfig", {"num_hidden_layers": 2}), ("GenerationConfig", {"max_new_tokens": 8})],
        ids=["LlamaConfig", "GenerationConfig"],
    )
    def test_hf_from_dict_target_is_left_unchanged(self, config_name, kwargs, caplog):
        """Test a Hugging Face ``Cls.from_dict`` target passes through without a warning."""
        transformers = pytest.importorskip("transformers")
        from megatron.training.config.instantiate_utils import target_allowlist
        from megatron.training.config.utils import sanitize_dataclass_config

        config = _dump_and_load({"text_config": getattr(transformers, config_name)(**kwargs)})
        assert config["text_config"]["_target_"].endswith(f".{config_name}.from_dict")

        # The default allowlist admits ``transformers.`` targets.
        target_allowlist.enable()
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            result = sanitize_dataclass_config(copy.deepcopy(config))

        assert result == config
        assert not caplog.records

    @pytest.mark.parametrize(
        ("target", "message"),
        [
            # ``tests.`` is not in the default allowlist, so the class is not resolved.
            (
                "tests.unit_tests.training.config.test_utils.DataclassWithInitFalse",
                "is not in the allowlist",
            ),
            (
                "megatron.training.config.utils.NoSuchConfig.from_dict",
                "has no attribute 'NoSuchConfig'",
            ),
        ],
        ids=["disallowed", "unresolvable"],
    )
    def test_disallowed_or_unresolvable_target_still_warns(self, target, message, caplog):
        """Test disallowed and unresolvable targets still warn and leave the dict unchanged."""
        from megatron.training.config.instantiate_utils import target_allowlist
        from megatron.training.config.utils import sanitize_dataclass_config

        target_allowlist.enable()
        config = {"_target_": target, "name": "kept", "computed_field": "kept too"}

        with caplog.at_level(logging.WARNING):
            result = sanitize_dataclass_config(copy.deepcopy(config))

        assert result == config
        assert message in caplog.text
