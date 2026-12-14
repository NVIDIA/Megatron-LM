# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Beam pretraining and SFT recipes build, serialize and finalize as native MLM configs,
offline."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import BeamConfig

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.models.beam.beam_config import BeamModelConfig
from megatron.bridge.models.beam.recipes.gb200 import beam as gb200_beam
from megatron.bridge.models.beam.recipes.h200 import beam as h200_beam
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training import vocab_utils
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length

HF_ID = "reflection/Beam-1.0-501B-A23B"
HF_REVISION = "06641076793dad51b8907f7eb2a14f4e08fd3ec8"  # pragma: allowlist secret
TULU3_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"  # pragma: allowlist secret
# The config.json of that revision, byte for byte.
HF_CONFIG = Path(__file__).parents[1] / "beam" / "fixtures" / "config.json"
TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"

GB200 = (gb200_beam, "beam_pretrain_64gpu_gb200_bf16_config", 64)
H200 = (h200_beam, "beam_pretrain_128gpu_h200_bf16_config", 128)
RECIPES = [pytest.param(*GB200, id="gb200"), pytest.param(*H200, id="h200")]
GB200_SFT = (gb200_beam, "beam_sft_64gpu_gb200_bf16_config", 64)
H200_SFT = (h200_beam, "beam_sft_128gpu_h200_bf16_config", 128)
SFT_RECIPES = [pytest.param(*GB200_SFT, id="gb200-sft"), pytest.param(*H200_SFT, id="h200-sft")]
ALL_RECIPES = [*RECIPES, *SFT_RECIPES]


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the pinned Hugging Face config locally and record each read's path and revision."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("revision")))
        return BeamConfig.from_dict(json.loads(HF_CONFIG.read_text()))

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the launch size a recipe is written for, not this test's ranks."""

    def set_size(world_size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)

    return set_size


@pytest.mark.parametrize("module,name,world_size", RECIPES)
def test_recipe_validates_serializes_and_finalizes(
    module, name, world_size, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = getattr(module, name)
    cfg = recipe()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is BeamModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.model.transformer.max_seq_length_per_sample == 4096
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("module,name,world_size", SFT_RECIPES)
def test_sft_recipe_validates_serializes_and_finalizes(
    module, name, world_size, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = getattr(module, name)
    cfg = recipe()
    assert type(cfg.model) is BeamModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    # Offline packing: fixed 8192-token rows that carry sequence boundaries.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig)
    assert restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == 8192
    transformer = restored.model.transformer
    assert transformer.max_seq_length_per_sample == 8192
    # Each conversation is padded to the sequence-parallel TP size, as Bridge's recipe pads it.
    specs = restored.data.dataset.offline_packing_specs
    assert specs.pad_seq_to_mult == transformer.tensor_model_parallel_size == 8
    # The bf16_mixed preset resolves at finalize.
    assert transformer.bf16 and restored.optimizer.bf16
    assert transformer.params_dtype is torch.bfloat16
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("module,name,world_size", SFT_RECIPES)
def test_sft_recipe_trains_on_the_whole_pinned_tulu3_slice(module, name, world_size):
    """As in Bridge: Tulu 3's first 10,000 rows at a pinned revision, none held out."""
    dataset = getattr(module, name)().data.dataset
    source = dataset.hf_dataset
    assert (source.dataset_name, source.split) == ("tulu3", "train[:10000]")
    assert source.load_kwargs == {"revision": TULU3_REVISION}
    assert dataset.hf_validation_proportion is None
    assert not dataset.do_validation and not dataset.do_test


@pytest.mark.parametrize("module,name,world_size", SFT_RECIPES)
def test_offline_packed_sft_recipe_feeds_one_pack_per_micro_batch(
    module, name, world_size, launch_size
):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1; Bridge rejects anything else at config time."""
    launch_size(world_size)
    cfg = getattr(module, name)()
    cfg.finalize()
    assert cfg.data.dataset.enable_offline_packing
    assert cfg.train.micro_batch_size == 1


@pytest.mark.parametrize(
    "module,name,world_size,vocab_size",
    [
        pytest.param(*GB200, None, id="gb200"),
        pytest.param(*H200, None, id="h200"),
        pytest.param(*GB200_SFT, 151936, id="gb200-sft"),
        pytest.param(*H200_SFT, 151936, id="h200-sft"),
    ],
)
def test_recipe_reads_the_pinned_hub_config(module, name, world_size, vocab_size, hf_config_reads):
    cfg = getattr(module, name)()
    # Like Bridge, the model config comes from the pinned revision of the released checkpoint.
    assert hf_config_reads == [(HF_ID, HF_REVISION)]
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID
    assert cfg.model.vocab_size == vocab_size


@pytest.mark.parametrize(
    "module,name,world_size,rows",
    [
        pytest.param(*GB200, 152064, id="gb200"),
        pytest.param(*H200, 151808, id="h200"),
        pytest.param(*GB200_SFT, 151936, id="gb200-sft"),
        pytest.param(*H200_SFT, 151936, id="h200-sft"),
    ],
)
def test_vocabulary_is_the_tokenizers_as_in_bridge(
    module, name, world_size, rows, launch_size, monkeypatch
):
    """As in Bridge: pretraining sizes the vocabulary from the tokenizer's 151,681 tokens, padded
    for TP; SFT keeps the checkpoint's 151,936 rows so that its weights load."""
    monkeypatch.setattr(
        vocab_utils, "build_tokenizer", lambda config: SimpleNamespace(vocab_size=151681)
    )
    launch_size(world_size)
    cfg = getattr(module, name)()
    cfg.finalize()
    tp = cfg.model.transformer.tensor_model_parallel_size
    vocab_utils.build_tokenizer_and_pad_vocab_size(
        cfg.tokenizer, cfg.model.make_vocab_size_divisible_by, tp
    )
    resolve_tokenizer_vocab_size(cfg)
    assert (cfg.model.vocab_size, cfg.model.should_pad_vocab) == (rows, False)


@pytest.mark.parametrize(
    "module,name,world_size,fused_adam_masters",
    [
        pytest.param(*GB200, False, id="gb200"),
        pytest.param(*H200, True, id="h200"),
        pytest.param(*GB200_SFT, False, id="gb200-sft"),
        pytest.param(*H200_SFT, False, id="h200-sft"),
    ],
)
def test_optimizer_master_weights(module, name, world_size, fused_adam_masters, launch_size):
    """With FP8 off, the precision-aware optimizer's FP32 master weights live in TE FusedAdam.

    That is Bridge's path with mixed_precision.fp8_recipe=delayed; Bridge's default recipe keeps
    them in the distributed optimizer instead. Recipes without the precision-aware optimizer
    keep them in the distributed optimizer in both frameworks.
    """
    launch_size(world_size)
    cfg = getattr(module, name)()
    cfg.finalize()
    assert cfg.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8 == fused_adam_masters


@pytest.mark.parametrize("module,name,world_size", ALL_RECIPES)
def test_runner_dry_run_validates_recipe(module, name, world_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    run_recipe.main(["--recipe", f"{module.__name__}:{name}", "--dry-run"])
    assert "Recipe config (not finalized)" in capsys.readouterr().out


@pytest.mark.parametrize("module,name,world_size", ALL_RECIPES)
def test_runner_trains_with_the_text_step(module, name, world_size):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import llm_step

    cfg = getattr(module, name)()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is llm_step.forward_step
