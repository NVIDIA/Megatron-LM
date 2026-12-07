# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Native V3 recipes must normalize corpus inputs without a CLI namespace."""

import copy
import json

import pytest

from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.training.config import LogitsLoadConfig, LogitsSaveConfig, OfflineDistillationConfig
from megatron.training.datasets.sft_dataset import SFTDatasetConfig
from megatron.training.distillation.native_config import (
    prepare_native_config,
    validate_native_config,
)


@pytest.fixture
def native_cfg(run_config):
    cfg = run_config
    cfg.train.global_batch_size = 8
    cfg.train.micro_batch_size = 1
    cfg.train.train_iters = 32
    cfg.model.transformer.max_seq_length_per_sample = 16
    cfg.model.transformer.hidden_dropout = 0
    cfg.model.transformer.attention_dropout = 0
    cfg.data.dataset = GPTDatasetConfig(
        sequence_length=16,
        random_seed=1234,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        blend=(["/datasets/source"], None),
        split="99,1,0",
    )
    cfg.checkpoint.save = "/progress"
    cfg.checkpoint.save_interval = 2
    cfg.checkpoint.async_save = True
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.validation.eval_iters = 0
    return cfg


def test_native_corpus_teacher_preparation_keeps_root_and_is_idempotent(native_cfg):
    cfg = native_cfg
    cfg.train.freeze_all_layers = True
    cfg.offline_distillation = OfflineDistillationConfig(
        teacher_save=LogitsSaveConfig(directory="/corpus", corpus_source="web")
    )
    before = copy.deepcopy(cfg.to_dict())
    validate_native_config(cfg)
    assert cfg.to_dict() == before
    prepare_native_config(cfg)
    assert cfg.offline_distillation.teacher_save.directory == "/corpus"
    assert cfg.offline_distillation.teacher_save.inputs
    assert cfg.data.dataset.split == "100,0,0"
    assert cfg.train.train_iters == (1 << 40) // 8
    prepared = copy.deepcopy(cfg.to_dict())
    prepare_native_config(cfg)
    assert cfg.to_dict() == prepared


def test_native_blend_student_does_not_need_dataset_or_directory(native_cfg, tmp_path):
    cfg = native_cfg
    blend = tmp_path / "blend.json"
    blend.write_text(json.dumps({"corpus": "/corpus", "sources": {"web": 1}}))
    cfg.data.dataset = None
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(corpus_blend=str(blend))
    )
    before = copy.deepcopy(cfg.to_dict())
    validate_native_config(cfg)
    assert cfg.to_dict() == before
    prepare_native_config(cfg)
    assert cfg.offline_distillation.student_load.inputs
    assert cfg.offline_distillation.student_load.directory == "/corpus"
    prepared = copy.deepcopy(cfg.to_dict())
    prepare_native_config(cfg)
    assert cfg.to_dict() == prepared


@pytest.mark.parametrize(
    "width,capacity,cp,message",
    [(None, 16, 1, "positive"), (32, 16, 1, "capacity"), (14, 16, 2, "divisible")],
)
def test_native_dataset_free_student_validates_execution_width(
    native_cfg, width, capacity, cp, message
):
    cfg = native_cfg
    cfg.data.dataset = None
    cfg.model.seq_length = capacity
    cfg.model.transformer.max_seq_length_per_sample = width
    cfg.model.transformer.context_parallel_size = cp
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="/replay", inputs=True)
    )
    with pytest.raises(ValueError, match=message):
        validate_native_config(cfg)


@pytest.mark.parametrize(
    "section,field,value,message",
    [
        ("train", "freeze_all_layers", False, "frozen|freeze_all_layers"),
        ("train", "train_samples", 64, "omit train_samples"),
        ("validation", "eval_iters", 1, "eval_iters=0"),
        ("train", "exit_interval", 3, "multiple of save_interval"),
        ("transformer", "hidden_dropout", 0.1, "hidden_dropout"),
        ("transformer", "recompute_granularity", "full", "recomputation"),
        ("transformer", "dynamic_context_parallel", True, "dynamic CP"),
    ],
)
def test_native_corpus_teacher_rejects_unsafe_modes(native_cfg, section, field, value, message):
    cfg = native_cfg
    cfg.train.freeze_all_layers = True
    cfg.offline_distillation = OfflineDistillationConfig(
        teacher_save=LogitsSaveConfig(directory="/corpus", corpus_source="web")
    )
    owner = cfg.model.transformer if section == "transformer" else getattr(cfg, section)
    setattr(owner, field, value)
    with pytest.raises(ValueError, match=message):
        validate_native_config(cfg)


@pytest.mark.parametrize("blend", [(["/a", "/b"], None), (["/a"], [1.0])])
def test_native_corpus_rejects_weighted_or_multiple_sources(native_cfg, blend):
    cfg = native_cfg
    cfg.train.freeze_all_layers = True
    cfg.data.dataset.blend = blend
    cfg.offline_distillation = OfflineDistillationConfig(
        teacher_save=LogitsSaveConfig(directory="/corpus", corpus_source="web")
    )
    with pytest.raises(ValueError, match="one unweighted"):
        validate_native_config(cfg)


def test_native_v2_does_not_apply_v3_constraints(native_cfg):
    cfg = native_cfg
    cfg.model.transformer.hidden_dropout = 0.1
    cfg.offline_distillation = OfflineDistillationConfig(
        teacher_save=LogitsSaveConfig(directory="/v2")
    )
    before = copy.deepcopy(cfg.to_dict())
    validate_native_config(cfg)
    prepare_native_config(cfg)
    assert cfg.to_dict() == before


@pytest.mark.parametrize("dataset_class", [GPTDatasetConfig, SFTDatasetConfig])
def test_native_v3_validation_width_is_independent(native_cfg, monkeypatch, dataset_class):
    from megatron.training import global_vars

    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    cfg = native_cfg
    cfg.data.dataset = dataset_class(
        sequence_length=8,
        random_seed=1234,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        create_attention_mask=False,
        blend=(["/datasets/validation"], None),
        split="0,100,0",
    )
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="/replay", inputs=True)
    )
    before = copy.deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    cfg.finalize()
    assert cfg.model.transformer.max_seq_length_per_sample == 16
    assert cfg.data.dataset.sequence_length == 8
    if dataset_class is SFTDatasetConfig:
        assert cfg.data.dataset.packed_sequence_length == 8


def test_prepare_native_config_handles_missing_dataset(native_cfg):
    cfg = native_cfg
    cfg.train.freeze_all_layers = True
    cfg.data.dataset = None
    cfg.offline_distillation = OfflineDistillationConfig(
        teacher_save=LogitsSaveConfig(directory="/corpus", corpus_source="web")
    )
    prepare_native_config(cfg)
    assert cfg.offline_distillation.teacher_save.inputs
    with pytest.raises(ValueError, match="data.dataset"):
        validate_native_config(cfg)
