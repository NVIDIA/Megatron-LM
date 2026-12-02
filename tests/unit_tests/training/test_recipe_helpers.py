# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared recipe helpers compose with native validation, finalization and consumers."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron.core.datasets.gpt_dataset import GPTDataset, MockGPTDataset
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.transformer import TransformerConfig
from megatron.training.config import DataConfig, PretrainConfigContainer, TokenizerConfig
from megatron.training.datasets.sft_dataset import SFTDataset, SFTDatasetConfig
from megatron.training.models import GPTModelConfig, HybridModelConfig
from megatron.training.recipes.common import _pretrain_common, _sft_common
from megatron.training.recipes.utils.dataset_utils import get_blend_fields_from_data_paths
from megatron.training.recipes.utils.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
    distributed_fused_adam_with_cosine_annealing_samples,
    distributed_muon_with_cosine_annealing,
)
from megatron.training.utils import get_blend_and_blend_per_split


def make_recipe(model_type=GPTModelConfig, sft=False):
    model = model_type(
        transformer=TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4),
        vocab_size=128,
        seq_length=256,
    )
    tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128)
    if sft:
        data = DataConfig(
            dataset=SFTDatasetConfig(
                random_seed=5678,
                sequence_length=64,
                blend=(["/data/messages.jsonl"], None),
                split="9999,8,2",
                reset_attention_mask=False,
                reset_position_ids=False,
                eod_mask_loss=False,
                create_attention_mask=False,
            )
        )
        cfg = _sft_common(model, data=data, tokenizer=tokenizer)
        assert cfg.data is data  # Later edits to the caller's config must affect the recipe.
        return cfg
    return _pretrain_common(model, seq_length=64, tokenizer=tokenizer)


@pytest.mark.parametrize(
    "model_type,real_data,sft",
    [
        (GPTModelConfig, False, False),
        (HybridModelConfig, True, False),
        (GPTModelConfig, True, True),
    ],
)
def test_recipe_edits_survive_validation_serialization_and_finalization(
    model_type, real_data, sft, tmp_path
):
    cfg = make_recipe(model_type, sft)
    other = make_recipe(model_type, sft)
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
    expected_dataset = SFTDataset if sft else (GPTDataset if real_data else MockGPTDataset)
    assert restored.data.dataset_type is expected_dataset
    if sft:
        assert restored.data.dataset.packed_sequence_length == 32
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

    run_dir = tmp_path / "not-created"
    _pretrain_common(cfg.model, output_dir=run_dir)
    assert not run_dir.exists()


@pytest.mark.parametrize("mode", ["adam-iters", "adam-samples", "muon-iters"])
def test_recipe_scheduler_reaches_warmup_peak_and_decay_floor(mode):
    cfg = make_recipe()
    kwargs = dict(weight_decay=0.17, max_lr=1e-3)
    if mode == "adam-samples":
        cfg.optimizer, cfg.scheduler = distributed_fused_adam_with_cosine_annealing_samples(
            lr_warmup_samples=40, **kwargs
        )
        cfg.train.train_iters = None
        cfg.train.train_samples = 400
    elif mode == "muon-iters":
        # The factory's default warmup must leave room for the resolved decay horizon.
        cfg.optimizer, cfg.scheduler = distributed_muon_with_cosine_annealing(**kwargs)
        cfg.train.train_iters = 10000
    else:
        cfg.optimizer, cfg.scheduler = distributed_fused_adam_with_cosine_annealing(
            lr_warmup_iters=10, lr_decay_iters=None, **kwargs
        )
        cfg.train.train_iters = 100
    cfg.train.global_batch_size = 4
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
    scheduler.step(8000 if mode == "muon-iters" else 40)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
    scheduler.step(32000 if mode == "muon-iters" else 360)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0 if mode == "muon-iters" else 1e-4)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.17)


@pytest.mark.parametrize("source", ["inline", "file", "per-split"])
def test_recipe_and_cli_share_data_path_parsing(source, tmp_path):
    kwargs = {}
    if source == "inline":
        kwargs = {"data_paths": ["3", "a", "1", "b"], "train_data_path": ["ignored"]}
    elif source == "file":
        path = tmp_path / "blend.txt"
        path.write_text("3 a 1 b")
        kwargs = {"data_args_path": str(path)}
    else:
        path = tmp_path / "splits.json"
        path.write_text(json.dumps({"train": "3 a 1 b", "valid": ["c"], "test": None}))
        kwargs = {"per_split_data_args_path": str(path)}
    blend, per_split, split = get_blend_fields_from_data_paths(**kwargs)
    expected = (["a", "b"], [3.0, 1.0])
    if source == "per-split":
        assert blend is None and split is None
        assert per_split == [expected, (["c"], None), None]
    else:
        assert blend == expected and per_split is None
        assert split == "9999,8,2"
    args = SimpleNamespace(
        data_path=kwargs.get("data_paths"),
        data_args_path=kwargs.get("data_args_path"),
        train_data_path=kwargs.get("train_data_path"),
        valid_data_path=None,
        test_data_path=None,
        per_split_data_args_path=kwargs.get("per_split_data_args_path"),
    )
    assert get_blend_and_blend_per_split(args) == (blend, per_split)


def test_mock_recipe_does_not_read_paths_and_conflicting_sources_are_rejected():
    assert get_blend_fields_from_data_paths(mock=True, data_args_path="does-not-exist") == (
        None,
        None,
        "1,1,1",
    )
    assert get_blend_fields_from_data_paths() == (None, None, "1,1,1")
    with pytest.raises(AssertionError):
        get_blend_fields_from_data_paths(data_paths=["a"], data_args_path="does-not-exist")
