# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared recipe helpers compose with native validation, finalization and consumers."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.common.recipes.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
    distributed_fused_adam_with_cosine_annealing_samples,
    distributed_muon_with_cosine_annealing,
)
from megatron.core._rank_utils import safe_get_world_size
from megatron.core.datasets.gpt_dataset import GPTDataset, MockGPTDataset
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.transformer import TransformerConfig
from megatron.training.config import PretrainConfigContainer, TokenizerConfig
from megatron.training.datasets.utils import get_blend_and_blend_per_split
from megatron.training.models import GPTModelConfig, HybridModelConfig
from megatron.training.utils import get_blend_and_blend_per_split as get_cli_blends


def make_recipe(model_type=GPTModelConfig):
    cfg = _pretrain_common()
    cfg.model = model_type(
        transformer=TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4),
        vocab_size=128,
        seq_length=256,
    )
    cfg.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128)
    cfg.data.dataset.sequence_length = 64
    return cfg


@pytest.mark.parametrize(
    "model_type,real_data", [(GPTModelConfig, False), (HybridModelConfig, True)]
)
def test_recipe_edits_survive_validation_serialization_and_finalization(
    model_type, real_data, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    template = _pretrain_common()
    with pytest.raises(ValueError, match="Training requires a model config"):
        template.validate()
    cfg = make_recipe(model_type)
    other = make_recipe(model_type)
    # Recipe edits happen before runtime finalization, not in construction hooks.
    cfg.model.transformer.bf16 = True
    cfg.model.transformer.params_dtype = torch.bfloat16
    cfg.optimizer.overlap_param_gather = False
    cfg.optimizer.weight_decay = 0.2
    cfg.data.dataset.sequence_length = 32
    if real_data:
        cfg.data.dataset.blend = (["/data/train"], None)
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert other.data.dataset.sequence_length == 64
    assert not other.model.transformer.bf16

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert restored.data.dataset_type is (GPTDataset if real_data else MockGPTDataset)
    assert restored.data.dataset.tokenizer is None  # Runtime, not recipes, binds the tokenizer.
    assert restored.model.seq_length == 256  # Position capacity is not data length.
    assert restored.model.transformer.max_seq_length_per_sample == 32
    assert restored.data.dataset.sequence_length == 32
    assert restored.optimizer.params_dtype == torch.bfloat16
    assert restored.optimizer.bf16
    assert not restored.ddp.overlap_param_gather
    assert restored.ddp.use_distributed_optimizer
    assert restored.scheduler.start_weight_decay == 0.2
    assert restored.scheduler.end_weight_decay == 0.2

    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("mode", ["adam-iters", "adam-samples", "muon-iters"])
def test_recipe_scheduler_reaches_warmup_peak_and_decay_floor(mode):
    cfg = make_recipe()
    # CI runs these config-only checks on every rank; keep the batch valid for that layout.
    world_size = safe_get_world_size()
    kwargs = dict(weight_decay=0.17, max_lr=1e-3)
    if mode == "adam-samples":
        cfg.optimizer, cfg.scheduler = distributed_fused_adam_with_cosine_annealing_samples(
            lr_warmup_samples=40 * world_size, **kwargs
        )
        cfg.train.train_iters = None
        cfg.train.train_samples = 400 * world_size
    elif mode == "muon-iters":
        # The factory's default warmup must leave room for the resolved decay horizon.
        cfg.optimizer, cfg.scheduler = distributed_muon_with_cosine_annealing(**kwargs)
        cfg.train.train_iters = 10000
    else:
        cfg.optimizer, cfg.scheduler = distributed_fused_adam_with_cosine_annealing(
            lr_warmup_iters=10, lr_decay_iters=None, **kwargs
        )
        cfg.train.train_iters = 100
    cfg.train.global_batch_size = 4 * world_size
    cfg.finalize()
    if mode == "muon-iters":
        assert cfg.optimizer.optimizer == "muon"
        assert cfg.optimizer.use_layer_wise_distributed_optimizer
    scheduler_cfg = cfg.scheduler
    # Exercise the real scheduler with CPU parameters; this is not optimizer-kernel testing.
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=cfg.optimizer.lr)
    scheduler = OptimizerParamScheduler(
        optimizer=optimizer,
        init_lr=scheduler_cfg.lr_warmup_init,
        max_lr=cfg.optimizer.lr,
        min_lr=cfg.optimizer.min_lr,
        lr_warmup_steps=scheduler_cfg.lr_warmup_steps,
        lr_decay_steps=scheduler_cfg.lr_decay_steps,
        lr_decay_style=scheduler_cfg.lr_decay_style,
        start_wd=scheduler_cfg.start_weight_decay,
        end_wd=scheduler_cfg.end_weight_decay,
        wd_incr_steps=scheduler_cfg.wd_incr_steps,
        wd_incr_style=scheduler_cfg.weight_decay_incr_style,
        use_checkpoint_opt_param_scheduler=False,
        override_opt_param_scheduler=True,
    )
    scheduler.step((8000 if mode == "muon-iters" else 40) * world_size)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
    scheduler.step((32000 if mode == "muon-iters" else 360) * world_size)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0 if mode == "muon-iters" else 1e-4)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.17)


@pytest.mark.parametrize(
    "decay_iters,anneal_iters,expected_decay_steps,expected_anneal_steps",
    [
        pytest.param(None, None, 40000, 40000, id="implicit-training-horizon"),
        pytest.param(8000, None, 32000, 32000, id="explicit-decay-horizon"),
        pytest.param(None, 1000, 40000, 4000, id="explicit-annealing-duration"),
    ],
)
def test_wsd_recipe_builds_scheduler_and_reaches_min_lr(
    decay_iters, anneal_iters, expected_decay_steps, expected_anneal_steps, monkeypatch
):
    from megatron.training import training

    cfg = make_recipe()
    cfg.optimizer, cfg.scheduler = distributed_fused_adam_with_cosine_annealing(
        lr_decay_style="WSD", lr_decay_iters=decay_iters
    )
    if anneal_iters is not None:
        cfg.scheduler.lr_wsd_decay_iters = anneal_iters
    # Set the training horizon after creating the recipe; resolve it only at finalization.
    cfg.train.train_iters = 10000
    world_size = safe_get_world_size()
    cfg.train.global_batch_size = 4 * world_size
    cfg.finalize()
    monkeypatch.setattr(training, "get_run_config", lambda: cfg)
    monkeypatch.setattr(training, "get_args", lambda: SimpleNamespace())
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=cfg.optimizer.lr)
    scheduler = training.get_optimizer_param_scheduler(optimizer)
    assert scheduler.lr_decay_steps == expected_decay_steps * world_size
    assert scheduler.wsd_decay_steps == expected_anneal_steps * world_size
    scheduler.step(8000 * world_size)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(cfg.optimizer.lr)
    scheduler.step((expected_decay_steps - 8000) * world_size)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(cfg.optimizer.min_lr)


@pytest.mark.parametrize("source", ["inline", "file", "per-split"])
def test_recipe_and_cli_share_data_path_parsing(source, tmp_path):
    kwargs = {}
    if source == "inline":
        kwargs = {"data_paths": ["3", "a", "1", "b"], "train_data_paths": ["ignored"]}
    elif source == "file":
        path = tmp_path / "blend.txt"
        path.write_text("3 a 1 b")
        kwargs = {"data_args_path": str(path)}
    else:
        path = tmp_path / "splits.json"
        path.write_text(json.dumps({"train": "3 a 1 b", "valid": ["c"], "test": None}))
        kwargs = {"per_split_data_args_path": str(path)}
    blend, per_split = get_blend_and_blend_per_split(**kwargs)
    expected = (["a", "b"], [3.0, 1.0])
    if source == "per-split":
        assert blend is None
        assert per_split == [expected, (["c"], None), None]
    else:
        assert blend == expected and per_split is None
    args = SimpleNamespace(
        data_path=kwargs.get("data_paths"),
        data_args_path=kwargs.get("data_args_path"),
        train_data_path=kwargs.get("train_data_paths"),
        valid_data_path=None,
        test_data_path=None,
        per_split_data_args_path=kwargs.get("per_split_data_args_path"),
    )
    assert get_cli_blends(args) == (blend, per_split)


def test_no_data_paths_and_conflicting_sources():
    assert get_blend_and_blend_per_split() == (None, None)
    with pytest.raises(AssertionError):
        get_blend_and_blend_per_split(data_paths=["a"], data_args_path="does-not-exist")
