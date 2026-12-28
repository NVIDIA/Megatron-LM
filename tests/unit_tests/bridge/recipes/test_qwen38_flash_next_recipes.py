# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Qwen3.8-Flash-Next recipe builds, serializes and finalizes as native MLM config, offline."""

from copy import deepcopy

import pytest
from transformers import PretrainedConfig

from megatron.bridge.conversion.checkpoint import get_hf_source_from_model_config
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import Qwen4ExpModelConfig
from megatron.bridge.models.qwen.qwen4_exp.recipes.gb200 import qwen38_flash_next
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.optimizer.optimizer_config import resolve_layer_wise_distributed_optimizer
from megatron.training.config import PretrainConfigContainer, container
from tests.unit_tests.bridge.qwen.test_qwen4_exp_bridge import _text_config_dict

HF_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "de4b8e4d43b917e7706784d8bb445c9af86a3540"
RECIPE = "qwen38_flash_next_text_frozen_ngram_pretrain_32gpu_gb200_bf16_muon_config"
WORLD_SIZE = 32
TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"


def _qwen38_flash_next_hf_config():
    """Qwen/Qwen3.8-Flash-Next's Hugging Face config as the text-only conversion reads it.

    The language model's 48 layers use the architecture values of the Qwen4-Exp conversion
    tests; the vision tower is left out, since the text-only recipe never reads it.
    """
    text = PretrainedConfig(**_text_config_dict(num_layers=48))
    text.model_type = "qwen4_exp_text"
    return PretrainedConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=text,
        tie_word_embeddings=False,
    )


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the Hugging Face config locally and record each read's path and options."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("revision"), kwargs.get("trust_remote_code")))
        return _qwen38_flash_next_hf_config()

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the 32 GPUs the recipe is written for, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: WORLD_SIZE)


def _recipe(**kwargs):
    return getattr(qwen38_flash_next, RECIPE)(**kwargs)


def test_recipe_validates_serializes_and_finalizes(launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _recipe()
    # The text-only conversion config of the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is Qwen4ExpModelConfig
    assert cfg.model.hf_model_text_only
    assert cfg.forward_step == TEXT_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert _recipe().to_dict() == before

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.get_data_parallel_size() == 16
    model = restored.model.transformer
    assert model.max_seq_length_per_sample == restored.data.dataset.sequence_length == 4096
    assert restored.model.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


def test_recipe_reads_the_pinned_text_only_config(hf_config_reads):
    cfg = _recipe()
    # Like Bridge, the config is read once, at the pinned revision, without remote code.
    assert hf_config_reads == [(HF_ID, REVISION, False)]
    assert get_hf_source_from_model_config(cfg.model) == (HF_ID, REVISION)
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID


def test_local_snapshot_supplies_config_and_tokenizer(hf_config_reads, tmp_path):
    cfg = _recipe(hf_path=str(tmp_path))
    assert hf_config_reads == [(str(tmp_path), REVISION, False)]
    assert cfg.tokenizer.tokenizer_model == str(tmp_path)


def test_muon_runs_layer_wise_like_bridge_dist_muon(launch_size):
    # Bridge's recipe names "dist_muon" and turns use_distributed_optimizer off; Megatron Core
    # resolves that to Muon distributed layer-wise. Natively, Muon without the distributed
    # optimizer would run replicated, so the recipe selects the layer-wise path itself.
    assert resolve_layer_wise_distributed_optimizer("dist_muon", False, False) == ("muon", True)
    assert resolve_layer_wise_distributed_optimizer("muon", False, False) == ("muon", False)
    cfg = _recipe()
    assert cfg.optimizer.uses_layer_wise_distributed_optimizer()
    cfg.finalize()
    assert cfg.optimizer.uses_layer_wise_distributed_optimizer()
    # The DDP buffers follow the layer-wise optimizer's layout.
    assert cfg.ddp.use_distributed_optimizer


def test_shorter_and_longer_runs_keep_the_decay_horizon(launch_size):
    for train_iters in (10, 100):
        cfg = _recipe()
        cfg.train.train_iters = train_iters
        cfg.finalize()
        assert (cfg.scheduler.lr_decay_iters, cfg.scheduler.lr_warmup_iters) == (30, 5)


@pytest.mark.parametrize("rank", [0, 1])
def test_runner_dry_run_validates_recipe(rank, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    run_recipe.main(["--recipe", f"{qwen38_flash_next.__name__}:{RECIPE}", "--dry-run"])
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


def test_runner_trains_with_the_text_step():
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import llm_step

    cfg = _recipe()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is llm_step.forward_step
