# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Standalone ModelOpt checkpoint lifecycle and failure handling."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.bridge.conversion import checkpoint
from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.models.gpt import GPTModelConfig


def _config(**kwargs):
    return GPTModelConfig(
        transformer=TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=2), **kwargs
    )


@pytest.fixture
def modelopt_plugin(monkeypatch):
    """Replace only the optional plugin boundary for lifecycle tests."""
    names = [
        "modelopt",
        "modelopt.torch",
        "modelopt.torch.opt",
        "modelopt.torch.opt.plugins",
        "modelopt.torch.opt.plugins.mcore_dist_checkpointing",
    ]
    modules = {name: ModuleType(name) for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(modules[parent], child, module)
    modules["modelopt.torch.opt"].ModeloptStateManager = SimpleNamespace(
        is_converted=lambda model: getattr(model, "converted", False)
    )
    plugin = modules[names[-1]]
    plugin.save_sharded_modelopt_state = Mock()
    plugin.restore_sharded_modelopt_state = Mock()
    return plugin


@pytest.mark.parametrize("modes,expected", [([("quantize", {})], True), ([("kd_loss", {})], False)])
def test_modelopt_state_selects_reconstruction_config(tmp_path, monkeypatch, modes, expected):
    (tmp_path / "modelopt_state").mkdir()
    monkeypatch.setattr(checkpoint, "resolve_checkpoint_path", lambda path: tmp_path)
    monkeypatch.setattr(checkpoint, "read_run_config", lambda path: {"model": _config().as_dict()})
    monkeypatch.setattr(
        checkpoint.dist_checkpointing,
        "load_common_state_dict",
        lambda path: {"modelopt_state_dict": modes},
    )
    config, _ = checkpoint.load_model_config(tmp_path)
    assert config.restore_modelopt_state is expected


def test_missing_required_modelopt_state_fails_early(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "resolve_checkpoint_path", lambda path: tmp_path)
    monkeypatch.setattr(
        checkpoint,
        "read_run_config",
        lambda path: {"model": _config(restore_modelopt_state=True).as_dict()},
    )
    with pytest.raises(FileNotFoundError, match="ModelOpt reconstruction state is missing"):
        checkpoint.load_model_config(tmp_path)


@pytest.mark.parametrize("fail_restore", [False, True])
def test_restore_precedes_template_and_preserves_hooks(
    tmp_path, monkeypatch, modelopt_plugin, fail_restore
):
    config = _config(restore_modelopt_state=True)
    events = []
    config.pre_wrap_hooks = [lambda models: events.append("user_hook") or models]
    original_hooks = list(config.pre_wrap_hooks)
    monkeypatch.setattr(checkpoint, "resolve_checkpoint_path", lambda path: tmp_path)
    monkeypatch.setattr(checkpoint, "load_model_config", lambda path: (config, None))
    monkeypatch.setattr(checkpoint.dist_checkpointing, "load_common_state_dict", lambda path: {})
    metadata = {"singleton_local_shards": True}
    monkeypatch.setattr(
        checkpoint.dist_checkpointing, "load_content_metadata", lambda **kwargs: metadata
    )
    group = object()
    monkeypatch.setattr(
        checkpoint.parallel_state, "get_data_parallel_group", lambda **kwargs: group
    )

    def restore(models, path, *, metadata):
        assert path == tmp_path
        assert metadata == {"singleton_local_shards": True, "dp_cp_group": group}
        events.append("restore")
        if fail_restore:
            raise RuntimeError("restore failed")
        models[0].register_buffer("quantizer_range", torch.tensor(3.0))

    modelopt_plugin.restore_sharded_modelopt_state.side_effect = restore

    class Builder:
        def get_model(self, config, **kwargs):
            models = [torch.nn.Module()]
            for hook in config.pre_wrap_hooks:
                models = hook(models)
            events.append("wrap")
            return models

    def template(models, metadata):
        assert models[0].quantizer_range.item() == 3.0
        events.append("template")
        return {"model": models[0].state_dict()}

    monkeypatch.setattr(checkpoint, "_model_state_dict", template)
    monkeypatch.setattr(checkpoint.dist_checkpointing, "load", lambda template, path: template)
    if fail_restore:
        with pytest.raises(RuntimeError, match="restore failed"):
            checkpoint.load_megatron_model(Builder(), tmp_path)
        assert events == ["restore"]
    else:
        checkpoint.load_megatron_model(Builder(), tmp_path)
        assert events == ["restore", "user_hook", "wrap", "template"]
    assert config.pre_wrap_hooks == original_hooks


@pytest.mark.parametrize("converted,fail_save", [(False, False), (True, False), (True, True)])
def test_tracker_requires_modelopt_state_save(
    tmp_path, monkeypatch, modelopt_plugin, fail_save, converted
):
    config = BridgeHybridModelConfig(transformer=_config().transformer)
    config.builder = "megatron.training.models.hybrid.HybridModelBuilder"
    model = torch.nn.Module()
    model.converted = converted
    # AutoBridge attaches the builder config to the outer wrapper.
    wrapper = SimpleNamespace(model_config=config)
    monkeypatch.setattr(checkpoint, "unwrap_model", lambda models: [model])
    monkeypatch.setattr(checkpoint.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(checkpoint.parallel_state, "is_initialized", lambda: True)
    monkeypatch.setattr(checkpoint.dist, "barrier", lambda: None)
    monkeypatch.setattr(checkpoint, "_rank_zero_action", lambda action: action())
    monkeypatch.setattr(checkpoint, "_model_state_dict", lambda models: {})
    monkeypatch.setattr(checkpoint.dist_checkpointing, "save", lambda *args: None)
    saved_config = []
    monkeypatch.setattr(
        checkpoint.InferenceConfigContainer,
        "to_yaml",
        lambda self, path: saved_config.append(self.model),
    )
    tracker = tmp_path / "latest_checkpointed_iteration.txt"

    def save(models, directory):
        assert not tracker.exists()
        assert models == [model]
        assert directory == tmp_path / "iter_0000000"
        if fail_save:
            raise RuntimeError("ModelOpt save failed")

    modelopt_plugin.save_sharded_modelopt_state.side_effect = save
    if fail_save and converted:
        with pytest.raises(RuntimeError, match="ModelOpt save failed"):
            checkpoint.save_megatron_model([wrapper], tmp_path)
        assert not tracker.exists()
    else:
        checkpoint.save_megatron_model([wrapper], tmp_path)
        assert tracker.read_text() == "0"
    restored_config = BridgeHybridModelConfig.from_dict(saved_config[0].as_dict())
    assert restored_config.builder == config.builder
    assert restored_config.restore_modelopt_state is converted
    assert not config.restore_modelopt_state


def test_modelopt_virtual_chunks_rejected_before_save(tmp_path, modelopt_plugin):
    model = torch.nn.Module()
    model.model_config = _config()
    model.converted = True
    with pytest.raises(ValueError, match="virtual pipeline chunks"):
        checkpoint.save_megatron_model([model, model], tmp_path)
    assert not (tmp_path / "iter_0000000").exists()
