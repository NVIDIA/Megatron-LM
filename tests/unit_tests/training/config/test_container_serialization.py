# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""``to_dict`` / ``to_yaml`` with section overrides: the detached dict a checkpoint save persists."""

import copy

import pytest
import yaml

from megatron.training.config import (
    AlgorithmConfigContainer,
    CheckpointConfig,
    InferenceConfigContainer,
    InferenceSetupConfig,
    LogitsLoadConfig,
    LogitsSaveConfig,
    OfflineDistillationConfig,
    PretrainConfigContainer,
    RLConfig,
    RootConfigContainer,
)
from megatron.training.config.instantiate_utils import InstantiationMode
from megatron.training.config.mixed_precision import MixedPrecisionConfig, bf16_mixed
from megatron.training.config.utils import serialize_dataclass


def _container():
    return InferenceConfigContainer(
        model=None,
        checkpoint=CheckpointConfig(save="/run/save", ckpt_format="torch_dist"),
        inference=InferenceSetupConfig(),
    )


@pytest.mark.parametrize("precision", ["recipe", "fp8", "fp4"])
def test_mixed_precision_survives_container_round_trip(run_config, precision):
    if precision == "recipe":
        run_config.mixed_precision = "bf16_mixed"
    else:
        config = bf16_mixed()
        setattr(config, precision, "e4m3" if precision == "fp8" else "e2m1")
        setattr(config, f"{precision}_param_gather", True)
        config.loss_scale = 128.0
        run_config.mixed_precision = config

    saved = run_config.to_dict()
    if precision != "recipe":
        assert "fp8_param" not in saved["mixed_precision"]
        assert "fp4_param" not in saved["mixed_precision"]
    restored = PretrainConfigContainer.from_dict(saved)

    assert restored.mixed_precision == run_config.mixed_precision
    assert restored.to_dict() == saved
    if precision != "recipe":
        assert isinstance(restored.mixed_precision, MixedPrecisionConfig)
        assert restored.mixed_precision is not run_config.mixed_precision
        assert getattr(restored.mixed_precision, f"{precision}_param") is True
        setattr(restored.mixed_precision, f"{precision}_param", False)
        assert getattr(restored.mixed_precision, f"{precision}_param_gather") is False
        assert getattr(run_config.mixed_precision, f"{precision}_param_gather") is True


@pytest.mark.parametrize("saving", [False, True])
def test_offline_distillation_survives_a_training_run_round_trip(run_config, saving):
    offline_distillation = OfflineDistillationConfig(
        teacher_save=LogitsSaveConfig(directory="/out", top_k=32) if saving else None,
        student_load=None if saving else LogitsLoadConfig(directory="/in", loss_alpha=0.5),
    )
    run_config.train.freeze_all_layers = saving
    root = RootConfigContainer(
        training=run_config,
        algorithm=AlgorithmConfigContainer(offline_distillation=offline_distillation),
    )
    restored = RootConfigContainer.from_dict(root.to_dict())
    restored.algorithm.offline_distillation.validate()
    assert restored.algorithm.offline_distillation == offline_distillation
    assert restored.training.train.freeze_all_layers is saving


def test_forward_step_survives_container_round_trip(run_config, tmp_path):
    step = "megatron.training.forward_steps.llm_step:forward_step"
    run_config.forward_step = step
    saved = run_config.to_dict()
    assert saved["forward_step"] == step
    assert PretrainConfigContainer.from_dict(saved).forward_step == step
    path = tmp_path / "run_config.yaml"
    run_config.to_yaml(str(path))
    assert PretrainConfigContainer.from_yaml(str(path)).forward_step == step
    # Configs saved before the field existed load without a step.
    del saved["forward_step"]
    assert PretrainConfigContainer.from_dict(saved).forward_step is None


@pytest.mark.parametrize("mode", list(InstantiationMode))
@pytest.mark.parametrize("configured", [False, True])
def test_a_flat_document_with_the_retired_algorithm_sections_loads(run_config, mode, configured):
    """A training container saved flat, while it carried `rl`, `distillation` and
    `offline_distillation`, loads in both modes: the sections, unset or configured, are dropped
    (they are the algorithm container's now)."""
    saved = run_config.to_dict()
    saved["rl"] = serialize_dataclass(RLConfig(perform_rl_step=configured))
    saved["distillation"] = None
    saved["offline_distillation"] = None
    if configured:
        saved["offline_distillation"] = serialize_dataclass(
            OfflineDistillationConfig(student_load=LogitsLoadConfig(directory="/in"))
        )
    restored = PretrainConfigContainer.from_dict(saved, mode=mode)
    assert restored.to_dict() == run_config.to_dict()


def test_no_override_is_the_plain_serialization():
    cfg = _container()
    assert cfg.to_dict() == cfg.to_dict(**{})
    assert cfg.to_dict()["checkpoint"]["save"] == "/run/save"
    assert cfg.to_dict()["_target_"].endswith(".InferenceConfigContainer")


def test_an_override_replaces_the_fields_of_its_section_only():
    cfg = _container()
    plain = cfg.to_dict()
    overrides = {"save": "/converted/torch", "ckpt_format": "torch", "verify_integrity": False}
    kept = copy.deepcopy(overrides)

    result = cfg.to_dict(checkpoint=overrides)

    assert result["checkpoint"]["save"] == "/converted/torch"
    assert result["checkpoint"]["ckpt_format"] == "torch"
    assert result["checkpoint"]["_target_"] == plain["checkpoint"]["_target_"]
    assert {k: v for k, v in result["checkpoint"].items() if k not in overrides} == {
        k: v for k, v in plain["checkpoint"].items() if k not in overrides
    }
    assert {k: v for k, v in result.items() if k != "checkpoint"} == {
        k: v for k, v in plain.items() if k != "checkpoint"
    }
    # Neither the live config nor the caller's mapping is written.
    assert cfg.checkpoint.save == "/run/save" and cfg.checkpoint.ckpt_format == "torch_dist"
    assert overrides == kept
    assert cfg.to_dict() == plain


def test_to_yaml_carries_the_overrides(tmp_path):
    cfg = _container()
    path = tmp_path / "run_config.yaml"
    cfg.to_yaml(str(path), checkpoint={"save": "/converted/torch", "ckpt_format": "torch"})
    with open(path) as f:
        loaded = yaml.safe_load(f)
    assert loaded["checkpoint"]["save"] == "/converted/torch"
    assert loaded["checkpoint"]["ckpt_format"] == "torch"
    assert loaded["checkpoint"]["_target_"] == cfg.to_dict()["checkpoint"]["_target_"]
    assert cfg.checkpoint.save == "/run/save"


def test_unknown_sections_fields_and_non_mappings_are_rejected():
    cfg = _container()
    with pytest.raises(ValueError, match="no section named"):
        cfg.to_dict(optimizer={"lr": 1.0})
    with pytest.raises(ValueError, match="no field named"):
        cfg.to_dict(checkpoint={"not_a_field": 1})
    with pytest.raises(TypeError, match="must map field names"):
        cfg.to_dict(checkpoint="torch")
    with pytest.raises(TypeError, match="not a dataclass"):
        cfg.to_dict(model={"vocab_size": 1})
