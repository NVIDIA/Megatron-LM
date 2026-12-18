# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5-VL recipes build, serialize and finalize as native MLM configs, offline."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from transformers import Qwen3_5Config, Qwen3_5MoeConfig

from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.builders.mock_vlm_sft import MockVLMSFTDatasetConfig
from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
from megatron.bridge.models.qwen.qwen35.modeling.model_config import prepare_qwen35_pipeline_config
from megatron.bridge.models.qwen.qwen35.qwen35_vl_config import Qwen35VLModelConfig
from megatron.bridge.models.qwen.qwen35.recipes.gb200 import qwen35_vl as gb200_recipes
from megatron.bridge.models.qwen.qwen35.recipes.gb300 import qwen35_vl as gb300_recipes
from megatron.bridge.models.qwen.qwen35.recipes.h100 import qwen35_vl as h100_recipes
from megatron.core._rank_utils import safe_get_rank
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.forward_steps.vlm_step import forward_step as vlm_step

# config.json of each checkpoint the recipes read. The recipes pin no revision, as Bridge's do; each
# fixture was copied at the revision in its file name.
HF_CONFIGS = {
    "Qwen/Qwen3.5-0.8B": "qwen35_0_8b_2fc06364_config.json",
    "Qwen/Qwen3.5-2B": "qwen35_2b_15852e8c_config.json",
    "Qwen/Qwen3.5-4B": "qwen35_4b_851bf6e8_config.json",
    "Qwen/Qwen3.5-9B": "qwen35_9b_c2022362_config.json",
    "Qwen/Qwen3.5-27B": "qwen35_27b_81a287ca_config.json",
    "Qwen/Qwen3.5-35B-A3B": "qwen35_35b_a3b_2508b243_config.json",
    "Qwen/Qwen3.5-122B-A10B": "qwen35_122b_a10b_dc4d3484_config.json",
    "Qwen/Qwen3.5-397B-A17B": "qwen35_397b_a17b_84726181_config.json",
}
# Embedding rows of every Qwen3.5 checkpoint.
CHECKPOINT_VOCAB = 248320

# (recipe module, recipe name, GPUs it is written for, checkpoint it reads)
RECIPES = [
    (h100_recipes, "qwen35_vl_9b_pretrain_4gpu_h100_bf16_mock_config", 4, "Qwen/Qwen3.5-9B"),
    (h100_recipes, "qwen35_vl_27b_pretrain_16gpu_h100_bf16_mock_config", 16, "Qwen/Qwen3.5-27B"),
    (
        h100_recipes,
        "qwen35_vl_35b_a3b_pretrain_8gpu_h100_bf16_mock_config",
        8,
        "Qwen/Qwen3.5-35B-A3B",
    ),
    (h100_recipes, "qwen35_vl_35b_a3b_pretrain_config", 16, "Qwen/Qwen3.5-35B-A3B"),
    (
        h100_recipes,
        "qwen35_vl_122b_a10b_pretrain_128gpu_h100_bf16_mock_config",
        128,
        "Qwen/Qwen3.5-122B-A10B",
    ),
    (h100_recipes, "qwen35_vl_800m_sft_1gpu_h100_bf16_config", 1, "Qwen/Qwen3.5-0.8B"),
    (h100_recipes, "qwen35_vl_2b_sft_1gpu_h100_bf16_config", 1, "Qwen/Qwen3.5-2B"),
    (h100_recipes, "qwen35_vl_4b_sft_2gpu_h100_bf16_config", 2, "Qwen/Qwen3.5-4B"),
    (h100_recipes, "qwen35_vl_9b_sft_4gpu_h100_bf16_config", 4, "Qwen/Qwen3.5-9B"),
    (h100_recipes, "qwen35_vl_27b_sft_16gpu_h100_bf16_config", 16, "Qwen/Qwen3.5-27B"),
    (h100_recipes, "qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config", 16, "Qwen/Qwen3.5-35B-A3B"),
    (h100_recipes, "qwen35_vl_122b_a10b_sft_48gpu_h100_bf16_config", 48, "Qwen/Qwen3.5-122B-A10B"),
    (
        h100_recipes,
        "qwen35_vl_397b_a17b_sft_128gpu_h100_bf16_config",
        128,
        "Qwen/Qwen3.5-397B-A17B",
    ),
    (gb200_recipes, "qwen35_vl_27b_pretrain_16gpu_gb200_bf16_mock_config", 16, "Qwen/Qwen3.5-27B"),
    (
        gb200_recipes,
        "qwen35_vl_35b_a3b_sft_8gpu_gb200_bf16_functional_config",
        8,
        "Qwen/Qwen3.5-35B-A3B",
    ),
    (gb300_recipes, "qwen35_vl_397b_a17b_pretrain_config", 64, "Qwen/Qwen3.5-397B-A17B"),
    (
        gb300_recipes,
        "qwen35_vl_35b_a3b_pretrain_16gpu_gb300_bf16_config",
        16,
        "Qwen/Qwen3.5-35B-A3B",
    ),
    (
        gb300_recipes,
        "qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_library_config",
        8,
        "Qwen/Qwen3.5-35B-A3B",
    ),
]
RECIPE_PARAMS = [
    pytest.param(module, name, size, hf, id=name) for module, name, size, hf in RECIPES
]
SFT_PARAMS = [param for param in RECIPE_PARAMS if "_sft_" in param.id]
PRETRAIN_PARAMS = [param for param in RECIPE_PARAMS if "_pretrain_" in param.id]
# Hybrid positions per pipeline stage (two per HF block), for the recipes that split the model.
PIPELINE_STAGES = {
    "qwen35_vl_27b_pretrain_16gpu_h100_bf16_mock_config": [32] * 4,
    "qwen35_vl_35b_a3b_pretrain_8gpu_h100_bf16_mock_config": [40, 40],
    # The first stage also holds the vision encoder.
    "qwen35_vl_35b_a3b_pretrain_config": [32, 48],
    "qwen35_vl_122b_a10b_pretrain_128gpu_h100_bf16_mock_config": [12] * 8,
    "qwen35_vl_27b_sft_16gpu_h100_bf16_config": [32] * 4,
    "qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config": [34, 46],
    "qwen35_vl_122b_a10b_sft_48gpu_h100_bf16_config": [16] * 6,
    "qwen35_vl_397b_a17b_sft_128gpu_h100_bf16_config": [30] * 4,
}


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the checkpoints' Hugging Face configs locally and record which ones a recipe reads."""
    reads = []

    def load_config(path, *args, **kwargs):
        assert kwargs.get("revision") is None, f"{path} read at revision {kwargs['revision']}"
        assert not kwargs.get("trust_remote_code")
        reads.append(str(path))
        config_dict = json.loads(
            (Path(__file__).parent / "fixtures" / HF_CONFIGS[str(path)]).read_text()
        )
        config_class = (
            Qwen3_5MoeConfig if "Moe" in config_dict["architectures"][0] else Qwen3_5Config
        )
        config = config_class.from_dict(config_dict)
        config._name_or_path = str(path)
        return config

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


def _finalized(module, name, size, monkeypatch):
    monkeypatch.setattr(container, "safe_get_world_size", lambda: size)
    restored = PretrainConfigContainer.from_dict(getattr(module, name)().to_dict())
    restored.finalize()
    return restored


@pytest.mark.parametrize("module,name,size,hf_id", RECIPE_PARAMS)
def test_recipe_validates_serializes_and_finalizes(
    module, name, size, hf_id, hf_config_reads, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(container, "safe_get_world_size", lambda: size)
    cfg = getattr(module, name)()
    assert set(hf_config_reads) == {hf_id}
    assert type(cfg.model) is Qwen35VLModelConfig
    # The recipe runner trains with the VLM step, which reads its own batch on every rank.
    from examples.bridge.recipes.run_recipe import _resolve_forward_step

    assert _resolve_forward_step(cfg.forward_step) is vlm_step
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert getattr(module, name)().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert type(restored.model) is Qwen35VLModelConfig
    assert restored.model.seq_length == restored.data.dataset.seq_length == 4096
    train = restored.train
    assert (
        train.global_batch_size % (train.micro_batch_size * restored.get_data_parallel_size()) == 0
    )
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("module,name,size,hf_id", RECIPE_PARAMS)
def test_recipes_follow_35b_fusions(module, name, size, hf_id, monkeypatch):
    transformer = _finalized(module, name, size, monkeypatch).model.transformer
    assert transformer.gdn_pre_gated_delta_rule_fusion
    assert transformer.cross_entropy_loss_fusion
    assert transformer.cross_entropy_fusion_impl == "te"
    if transformer.num_moe_experts:
        assert transformer.moe_grouped_gemm
        assert transformer.moe_token_dispatcher_type == "flex"
        if module is h100_recipes:
            assert transformer.moe_flex_dispatcher_backend == "hybridep"
            assert transformer.moe_permute_fusion_into_hybridep
            assert transformer.moe_router_fusion == ("_sft_" in name)
        else:
            assert transformer.moe_flex_dispatcher_backend == "ncclep"
            assert transformer.moe_router_fusion


@pytest.mark.parametrize("module,name,size,hf_id", SFT_PARAMS)
def test_sft_recipes_fine_tune_on_cord_v2_with_the_checkpoint_vocabulary(
    module, name, size, hf_id, monkeypatch
):
    cfg = _finalized(module, name, size, monkeypatch)
    dataset = cfg.data.dataset
    assert isinstance(dataset, DirectHFSFTDatasetConfig)
    assert dataset.source.dataset_name == "cord_v2"
    assert isinstance(dataset.preprocessing, ChatSFTPreprocessingConfig)
    assert dataset.hf_processor_path == hf_id
    # Native loaders take fixed-width rows; in-batch packing would be rejected at dataset build.
    dataset.check_native_packing()
    assert cfg.data.dataloader.dataloader_type in dataset.allowed_dataloader_types
    # The null tokenizer's 32000 tokens must not resize the model: the pretrained checkpoint has
    # the full Qwen3.5 vocabulary.
    cfg.tokenizer.padded_vocab_size = 32000
    resolve_tokenizer_vocab_size(cfg)
    assert cfg.tokenizer.tokenizer_type == "NullTokenizer"
    assert cfg.model.vocab_size == CHECKPOINT_VOCAB and not cfg.model.should_pad_vocab


@pytest.mark.parametrize(
    "name,size,micro_batch_size,accumulation_steps",
    [
        ("qwen35_vl_800m_sft_1gpu_h100_bf16_config", 1, 2, 16),
        ("qwen35_vl_4b_sft_2gpu_h100_bf16_config", 2, 1, 32),
    ],
)
def test_small_h100_sft_recipes_use_micro_batches_that_fit(
    name, size, micro_batch_size, accumulation_steps, monkeypatch
):
    # Bridge's micro-batch 4 runs out of memory on these GPUs with full-width 4,096-token batches.
    # Gradient accumulation keeps Bridge's global batch.
    cfg = _finalized(h100_recipes, name, size, monkeypatch)
    train = cfg.train
    assert train.micro_batch_size == micro_batch_size
    assert train.global_batch_size == 32
    data_parallel_size = cfg.get_data_parallel_size()
    assert train.global_batch_size // (micro_batch_size * data_parallel_size) == accumulation_steps


@pytest.mark.parametrize("module,name,size,hf_id", PRETRAIN_PARAMS)
def test_pretrain_recipes_train_on_fixed_width_mock_data(module, name, size, hf_id, monkeypatch):
    cfg = _finalized(module, name, size, monkeypatch)
    dataset = cfg.data.dataset
    assert isinstance(dataset, MockVLMSFTDatasetConfig)
    assert dataset.hf_processor_path == cfg.tokenizer.tokenizer_model == hf_id
    assert dataset.pad_to_max_length
    # Mock-data recipes size the vocabulary from the tokenizer at startup, as Bridge's do; the
    # full-pretraining recipes keep the checkpoint's.
    tokenizer_rows = (
        CHECKPOINT_VOCAB + 512
    )  # Any tokenizer-resolved size other than the checkpoint's.
    cfg.tokenizer.padded_vocab_size = tokenizer_rows
    resolve_tokenizer_vocab_size(cfg)
    expected = tokenizer_rows if name.endswith("_mock_config") else CHECKPOINT_VOCAB
    assert cfg.model.vocab_size == expected


@pytest.mark.parametrize("module,name,size,hf_id", RECIPE_PARAMS)
def test_pipeline_stages_hold_whole_qwen35_blocks(module, name, size, hf_id, monkeypatch):
    # The model builder partitions the Hybrid positions this way and rejects stages that split an
    # HF block, so every recipe must build.
    model = _finalized(module, name, size, monkeypatch).model
    pattern = prepare_qwen35_pipeline_config(model).hybrid_layer_pattern.split("/")[0]
    expected = PIPELINE_STAGES.get(name, [model.transformer.num_layers])
    assert [len(stage) for stage in pattern.split("|")] == expected


def test_gb200_pretraining_keeps_the_h100_objective(monkeypatch):
    # Bridge's GB200 recipe changes the execution layout and run settings only.
    h100 = _finalized(
        h100_recipes, "qwen35_vl_27b_pretrain_16gpu_h100_bf16_mock_config", 16, monkeypatch
    )
    gb200 = _finalized(
        gb200_recipes, "qwen35_vl_27b_pretrain_16gpu_gb200_bf16_mock_config", 16, monkeypatch
    )
    for section in ("optimizer", "scheduler", "data", "tokenizer", "rng"):
        assert gb200.to_dict()[section] == h100.to_dict()[section], section
    for field in ("freeze_language_model", "freeze_vision_model", "freeze_vision_projection"):
        assert getattr(gb200.model, field) == getattr(h100.model, field)


def test_gb200_functional_sft_keeps_the_h100_objective(monkeypatch):
    h100 = _finalized(h100_recipes, "qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config", 16, monkeypatch)
    gb200 = _finalized(
        gb200_recipes, "qwen35_vl_35b_a3b_sft_8gpu_gb200_bf16_functional_config", 8, monkeypatch
    )
    for section in ("optimizer", "scheduler", "tokenizer"):
        assert gb200.to_dict()[section] == h100.to_dict()[section], section
    assert gb200.rng.seed == h100.rng.seed
    assert gb200.data.dataset.source == h100.data.dataset.source
    # Bounded functional runs: no validation and no checkpoints.
    assert not gb200.data.dataset.do_validation
    assert not gb200.validation.eval_interval and not gb200.validation.eval_iters
    assert gb200.checkpoint.save is None and gb200.checkpoint.load is None


def test_mxfp8_recipe_changes_only_precision_and_kernels(monkeypatch):
    bf16 = _finalized(
        gb300_recipes, "qwen35_vl_35b_a3b_pretrain_16gpu_gb300_bf16_config", 16, monkeypatch
    )
    mxfp8 = _finalized(
        gb300_recipes, "qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_library_config", 8, monkeypatch
    )
    assert mxfp8.model.transformer.fp8 and not bf16.model.transformer.fp8
    for section in ("train", "scheduler", "data", "tokenizer"):
        assert mxfp8.to_dict()[section] == bf16.to_dict()[section], section


@pytest.mark.parametrize(
    "recipe",
    [
        "h100.qwen35_vl:qwen35_vl_800m_sft_1gpu_h100_bf16_config",
        "gb200.qwen35_vl:qwen35_vl_27b_pretrain_16gpu_gb200_bf16_mock_config",
        "gb300.qwen35_vl:qwen35_vl_35b_a3b_pretrain_16gpu_gb300_bf16_config",
    ],
)
def test_run_recipe_dry_run(recipe, capsys):
    from examples.bridge.recipes import run_recipe

    run_recipe.main(
        [
            "--recipe",
            f"megatron.bridge.models.qwen.qwen35.recipes.{recipe}",
            "--dry-run",
            "train.train_iters=50",
        ]
    )
    if safe_get_rank() == 0:
        output = capsys.readouterr().out
        assert "Qwen35VLModelConfig" in output
        assert "'train_iters': 50" in output
