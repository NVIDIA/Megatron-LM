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
from megatron.training.models.transforms import ModelTransformConfig


def _config(**kwargs):
    return GPTModelConfig(
        transformer=TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=2), **kwargs
    )


@pytest.fixture
def modelopt_checkpointing(monkeypatch):
    """Replace optional ModelOpt detection and the Core checkpoint API boundary."""
    names = ["modelopt", "modelopt.torch", "modelopt.torch.opt"]
    modules = {name: ModuleType(name) for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(modules[parent], child, module)
    modules["modelopt.torch.opt"].ModeloptStateManager = SimpleNamespace(
        is_converted=lambda model: getattr(model, "converted", False)
    )
    core = ModuleType("megatron.core.post_training.modelopt.checkpointing")
    monkeypatch.setitem(sys.modules, core.__name__, core)
    core.save_sharded_modelopt_state = Mock()
    core.restore_sharded_modelopt_state = Mock()
    core.forget_modelopt_checkpoint_layout = Mock()
    return core


@pytest.mark.parametrize("modes,expected", [([("quantize", {})], True), ([("kd_loss", {})], False)])
def test_modelopt_state_selects_reconstruction_config(
    tmp_path, monkeypatch, modelopt_checkpointing, modes, expected
):
    sidecar = tmp_path / "modelopt_state"
    sidecar.mkdir()
    saved = _config(
        restore_modelopt_state=not expected, extra_checkpoint_metadata={"hf_model_id": "org/model"}
    ).as_dict()
    monkeypatch.setattr(checkpoint, "resolve_checkpoint_path", lambda path: tmp_path)
    monkeypatch.setattr(checkpoint, "read_run_config", lambda path: {"model": saved})
    read_state = Mock(return_value={"modelopt_state_dict": modes})
    monkeypatch.setattr(checkpoint.dist_checkpointing, "load_common_state_dict", read_state)

    assert checkpoint.get_hf_model_id_from_checkpoint(tmp_path) == "org/model"
    read_state.assert_not_called()

    class StopBeforeBuild(Exception):
        pass

    bridge = Mock()
    bridge.get_model.side_effect = StopBeforeBuild
    with pytest.raises(StopBeforeBuild):
        checkpoint.load_megatron_model(bridge, tmp_path)
    read_state.assert_called_once_with(str(sidecar))
    assert bridge.get_model.call_args.args[0].restore_modelopt_state is expected


def test_missing_required_modelopt_state_fails_only_on_reconstruction(tmp_path, monkeypatch):
    saved = _config(
        restore_modelopt_state=True, extra_checkpoint_metadata={"hf_model_id": "org/model"}
    ).as_dict()
    monkeypatch.setattr(checkpoint, "resolve_checkpoint_path", lambda path: tmp_path)
    monkeypatch.setattr(checkpoint, "read_run_config", lambda path: {"model": saved})

    assert checkpoint.get_hf_model_id_from_checkpoint(tmp_path) == "org/model"
    bridge = Mock()
    with pytest.raises(FileNotFoundError, match="ModelOpt reconstruction state is missing"):
        checkpoint.load_megatron_model(bridge, tmp_path)
    bridge.get_model.assert_not_called()


@pytest.mark.parametrize("failure", [None, "restore", "template", "load", "apply"])
def test_restore_precedes_template_and_preserves_hooks(
    tmp_path, monkeypatch, modelopt_checkpointing, failure
):
    config = _config(restore_modelopt_state=True)
    events = []
    config.pre_wrap_hooks = [lambda models: events.append("user_hook") or models]
    original_hooks = list(config.pre_wrap_hooks)
    monkeypatch.setattr(checkpoint, "resolve_checkpoint_path", lambda path: tmp_path)
    monkeypatch.setattr(checkpoint, "load_model_config", lambda path: (config, None))
    sidecar = tmp_path / "modelopt_state"
    sidecar.mkdir()
    monkeypatch.setattr(
        checkpoint.dist_checkpointing,
        "load_common_state_dict",
        lambda path: {"modelopt_state_dict": [("quantize", {})]} if path == str(sidecar) else {},
    )
    metadata = {"singleton_local_shards": True}
    monkeypatch.setattr(
        checkpoint.dist_checkpointing, "load_content_metadata", lambda **kwargs: metadata
    )
    model = torch.nn.Module()

    def restore(models, path):
        assert path == tmp_path
        assert models == [model]
        events.append("restore")
        if failure == "restore":
            raise RuntimeError("restore failed")
        model.register_buffer("quantizer_range", torch.tensor(3.0))
        model.checkpoint_layout = "saved layout"

    def forget(models):
        assert models == [model]
        events.append("forget")
        del model.checkpoint_layout

    modelopt_checkpointing.forget_modelopt_checkpoint_layout.side_effect = forget
    modelopt_checkpointing.restore_sharded_modelopt_state.side_effect = restore

    class Builder:
        def get_model(self, config, **kwargs):
            models = [model]
            for hook in config.pre_wrap_hooks:
                models = hook(models)
            events.append("wrap")
            return models

    def template(models, content_metadata):
        assert content_metadata == metadata
        assert models[0].quantizer_range.item() == 3.0
        assert model.checkpoint_layout == "saved layout"
        events.append("template")
        if failure == "template":
            raise RuntimeError("template failed")
        return {"model": models[0].state_dict()}

    def load(template, path):
        assert model.checkpoint_layout == "saved layout"
        events.append("load")
        if failure == "load":
            raise RuntimeError("load failed")
        # A mismatched state exercises strict application failure after DCP returns.
        if failure == "apply":
            return {"model": {}}
        return {"model": {"quantizer_range": torch.tensor(7.0)}}

    monkeypatch.setattr(checkpoint, "_model_state_dict", template)
    monkeypatch.setattr(checkpoint.dist_checkpointing, "load", load)
    if failure:
        match = "Missing key" if failure == "apply" else f"{failure} failed"
        with pytest.raises(RuntimeError, match=match):
            checkpoint.load_megatron_model(Builder(), tmp_path)
    else:
        checkpoint.load_megatron_model(Builder(), tmp_path)
        assert model.quantizer_range.item() == 7.0
    if failure == "restore":
        assert events == ["restore"]
        modelopt_checkpointing.forget_modelopt_checkpoint_layout.assert_not_called()
    else:
        assert events[:4] == ["restore", "user_hook", "wrap", "template"]
        assert events[-1] == "forget"
        assert not hasattr(model, "checkpoint_layout")
        modelopt_checkpointing.forget_modelopt_checkpoint_layout.assert_called_once_with([model])
    assert config.pre_wrap_hooks == original_hooks


@pytest.mark.parametrize("converted,fail_save", [(False, False), (True, False), (True, True)])
def test_tracker_requires_modelopt_state_save(
    tmp_path, monkeypatch, modelopt_checkpointing, fail_save, converted
):
    config = BridgeHybridModelConfig(transformer=_config().transformer)
    config.builder = (
        "megatron.bridge.models.common.hybrid.hybrid_builder.BridgeHybridModelBuilder"
        if converted
        else "megatron.training.models.hybrid.HybridModelBuilder"
    )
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

    modelopt_checkpointing.save_sharded_modelopt_state.side_effect = save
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


@pytest.mark.parametrize(
    "initial_transformations,expected_default_te_spec",
    [
        (None, True),
        (ModelTransformConfig(default_te_spec=False), False),
        (ModelTransformConfig(default_te_spec=True), True),
    ],
)
def test_modelopt_training_hybrid_builder_preserves_transformations(
    tmp_path, monkeypatch, modelopt_checkpointing, initial_transformations, expected_default_te_spec
):
    config = BridgeHybridModelConfig(
        transformer=_config().transformer, transformations=initial_transformations
    )
    config.builder = "megatron.training.models.hybrid.HybridModelBuilder"
    model = torch.nn.Module()
    model.converted = True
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

    checkpoint.save_megatron_model([wrapper], tmp_path)

    restored_config = BridgeHybridModelConfig.from_dict(saved_config[0].as_dict())
    assert restored_config.restore_modelopt_state is True
    assert restored_config.transformations is not None
    assert restored_config.transformations.default_te_spec is expected_default_te_spec
    # Caller's config must not be mutated.
    assert config.transformations is initial_transformations
    assert not config.restore_modelopt_state
    modelopt_checkpointing.save_sharded_modelopt_state.assert_called_once()


def test_modelopt_training_hybrid_builder_legacy_restore_rejected_before_save(
    tmp_path, modelopt_checkpointing
):
    config = BridgeHybridModelConfig(
        transformer=_config().transformer, restore_modelopt_state=True, transformations=None
    )
    config.builder = "megatron.training.models.hybrid.HybridModelBuilder"
    model = torch.nn.Module()
    model.model_config = config
    model.converted = True
    with pytest.raises(
        NotImplementedError, match="megatron.training.models.hybrid.HybridModelBuilder"
    ):
        checkpoint.save_megatron_model([model], tmp_path)
    assert not list(tmp_path.iterdir())
    modelopt_checkpointing.save_sharded_modelopt_state.assert_not_called()


def test_modelopt_virtual_chunks_rejected_before_save(tmp_path, modelopt_checkpointing):
    model = torch.nn.Module()
    model.model_config = _config()
    model.converted = True
    with pytest.raises(ValueError, match="virtual pipeline chunks"):
        checkpoint.save_megatron_model([model, model], tmp_path)
    assert not (tmp_path / "iter_0000000").exists()
