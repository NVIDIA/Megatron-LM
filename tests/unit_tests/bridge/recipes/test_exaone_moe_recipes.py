# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The K-EXAONE 2.0 recipes build, serialize and finalize as native MLM configs, offline."""

from copy import deepcopy

import pytest
import torch
from transformers import ExaoneMoeConfig

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.models.exaone.exaone_moe.exaone_moe_config import ExaoneMoeModelConfig
from megatron.bridge.models.exaone.exaone_moe.recipes.h100 import exaone_moe
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.config.utils import apply_config_overrides
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.peft import LoRAConfig
from megatron.training.peft.utils import selected_components

HF_ID = "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B"
RECIPE = "exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config"
SFT_RECIPE = "exaone_moe_2_0_750b_a37_sft_512gpu_h100_bf16_config"
PEFT_RECIPE = "exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config"
RECIPES = [RECIPE, SFT_RECIPE, PEFT_RECIPE]
FINE_TUNING_RECIPES = [SFT_RECIPE, PEFT_RECIPE]
SFT_SEQUENCE_LENGTH = 2048
WORLD_SIZE = 512
WORLD_SIZES = {RECIPE: WORLD_SIZE, SFT_RECIPE: WORLD_SIZE, PEFT_RECIPE: 128}
# LoRA trains adapters on a frozen base checkpoint, which the launch names.
BASE_CHECKPOINT = "/checkpoints/k-exaone-2.0"
LAUNCH_OVERRIDES = {PEFT_RECIPE: [f"checkpoint.pretrained_checkpoint={BASE_CHECKPOINT}"]}
TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"
NUM_LAYERS = 78
# Bridge's balanced split of the 78 decoder layers and the 4 MTP steps, by pipeline size.
PIPELINE_LAYOUTS = {
    16: [["embedding"] + ["decoder"] * 6]
    + [["decoder"] * 5] * 14
    + [["decoder"] * 2 + ["mtp"] * 4 + ["loss"]],
    8: [["embedding"] + ["decoder"] * 11]
    + [["decoder"] * 10] * 6
    + [["decoder"] * 7 + ["mtp"] * 4 + ["loss"]],
}
# Full attention on layer 0 and on every fourth layer from layer 5; the other layers attend over
# 128-token windows, except layer 1 with a 4096-token window.
FULL_ATTENTION_LAYERS = [0, *range(5, NUM_LAYERS, 4)]
CLAMPED_LAYERS = range(62, NUM_LAYERS)


def _k_exaone_2_0_hf_config() -> ExaoneMoeConfig:
    """The Hugging Face config of LGAI-EXAONE/K-EXAONE-2.0-750B-A37B at revision fec0c8dd25fd."""
    return ExaoneMoeConfig(
        architectures=["ExaoneMoeForCausalLM"],
        vocab_size=153600,
        hidden_size=6144,
        intermediate_size=18432,
        moe_intermediate_size=2048,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        initializer_range=0.02,
        attention_dropout=0.0,
        max_position_embeddings=262144,
        rope_parameters={"rope_theta": 1000000, "rope_type": "default"},
        layer_types=[
            "full_attention" if layer in FULL_ATTENTION_LAYERS else "sliding_attention"
            for layer in range(NUM_LAYERS)
        ],
        sliding_windows=[
            0 if layer in FULL_ATTENTION_LAYERS else 4096 if layer == 1 else 128
            for layer in range(NUM_LAYERS)
        ],
        mlp_layer_types=["dense" if layer < 2 else "sparse" for layer in range(NUM_LAYERS)],
        swiglu_limits=[7.0 if layer in CLAMPED_LAYERS else 0.0 for layer in range(NUM_LAYERS)],
        num_experts=256,
        num_experts_per_tok=8,
        num_shared_experts=1,
        n_group=1,
        topk_group=1,
        topk_method="noaux_tc",
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
        num_nextn_predict_layers=1,
        mtp_layer_types=["sliding_attention"],
        mtp_sliding_windows=[128],
        mtp_num_speculative_steps=4,
        mtp_loss_scaling_factor=0.05,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=53,
        pad_token_id=0,
        tokenizer_class="GPT2Tokenizer",
        dtype="bfloat16",
    )


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the Hugging Face config locally and record each read's path and options."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("trust_remote_code"), kwargs.get("revision")))
        return _k_exaone_2_0_hf_config()

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


def _launched_recipe(name: str) -> PretrainConfigContainer:
    """Build a recipe with the command-line overrides its launch passes, as the runner does."""
    cfg = getattr(exaone_moe, name)()
    apply_config_overrides(cfg, LAUNCH_OVERRIDES.get(name, []))
    return cfg


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the GPUs a recipe is written for (512 unless set), not this test's ranks."""

    def launch(world_size=WORLD_SIZE):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)

    launch()
    return launch


def test_recipe_validates_serializes_and_finalizes(launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = exaone_moe.exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is ExaoneMoeModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert exaone_moe.exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config().to_dict() == before

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.get_data_parallel_size() == 8
    model = restored.model.transformer
    assert model.max_seq_length_per_sample == restored.data.dataset.sequence_length == 4096
    assert restored.model.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


def test_recipe_reads_hub_config_and_tokenizer(hf_config_reads):
    cfg = exaone_moe.exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config()
    # Like Bridge, the recipe reads the repository's default revision without remote code.
    assert hf_config_reads == [(HF_ID, False, None)]
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID
    # As in Bridge, the tokenizer sizes the embedding.
    assert cfg.model.vocab_size is None


def test_finalized_recipe_keeps_the_per_layer_schedules(launch_size):
    cfg = exaone_moe.exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config()
    cfg.finalize()
    transformer = cfg.model.transformer
    assert transformer.moe_layer_freq == [0, 0] + [1] * (NUM_LAYERS - 2)
    assert [layer for layer, window in enumerate(transformer.sliding_windows) if not window] == (
        FULL_ATTENTION_LAYERS
    )
    assert transformer.sliding_windows[1] == 4096
    assert {transformer.sliding_windows[layer] for layer in range(2, NUM_LAYERS)} == {0, 128}
    assert [layer for layer, limit in enumerate(transformer.swiglu_limits) if limit] == list(
        CLAMPED_LAYERS
    )
    assert set(transformer.swiglu_limits[62:]) == {7.0}


@pytest.mark.parametrize("name", RECIPES)
def test_pipeline_layout_puts_mtp_and_loss_on_the_last_stage(name, launch_size):
    launch_size(WORLD_SIZES[name])
    cfg = _launched_recipe(name)
    cfg.finalize()
    transformer = cfg.model.transformer
    assert transformer.pipeline_model_parallel_layout.input_data == (
        PIPELINE_LAYOUTS[transformer.pipeline_model_parallel_size]
    )


@pytest.mark.parametrize("name", RECIPES)
@pytest.mark.parametrize("rank", [0, 1])
def test_runner_dry_run_validates_recipe(name, rank, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    launch_size(WORLD_SIZES[name])
    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    run_recipe.main(
        ["--recipe", f"{exaone_moe.__name__}:{name}", "--dry-run", *LAUNCH_OVERRIDES.get(name, [])]
    )
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


@pytest.mark.parametrize("name", RECIPES)
def test_runner_trains_with_the_text_step(name):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import llm_step

    cfg = getattr(exaone_moe, name)()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is llm_step.forward_step


def test_sft_recipe_validates_serializes_and_finalizes(launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = exaone_moe.exaone_moe_2_0_750b_a37_sft_512gpu_h100_bf16_config()
    assert type(cfg.model) is ExaoneMoeModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert exaone_moe.exaone_moe_2_0_750b_a37_sft_512gpu_h100_bf16_config().to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert restored.get_data_parallel_size() == 8
    # Offline packing: fixed-width rows of the recipe's sequence length that carry sequence
    # boundaries.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == SFT_SEQUENCE_LENGTH
    assert restored.model.transformer.max_seq_length_per_sample == SFT_SEQUENCE_LENGTH
    assert restored.model.seq_length == SFT_SEQUENCE_LENGTH
    # The bf16_mixed preset resolves at finalize.
    assert restored.model.transformer.bf16 and restored.optimizer.bf16
    assert restored.model.transformer.params_dtype is torch.bfloat16
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("name", FINE_TUNING_RECIPES)
def test_sft_recipe_keeps_the_checkpoint_vocabulary(name, hf_config_reads):
    cfg = getattr(exaone_moe, name)()
    assert hf_config_reads == [(HF_ID, False, None)]
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID
    # Unlike from-scratch pretraining, fine-tuning keeps the embedding size of the checkpoint it
    # loads.
    assert cfg.model.vocab_size == _k_exaone_2_0_hf_config().vocab_size


@pytest.mark.parametrize("name", FINE_TUNING_RECIPES)
def test_offline_packed_sft_recipe_feeds_one_pack_per_micro_batch(name, launch_size):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1; Bridge rejects anything else at config time."""
    launch_size(WORLD_SIZES[name])
    cfg = _launched_recipe(name)
    cfg.finalize()
    assert cfg.data.dataset.enable_offline_packing
    assert cfg.train.micro_batch_size == 1


def test_peft_recipe_validates_serializes_and_finalizes(launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    launch_size(WORLD_SIZES[PEFT_RECIPE])
    cfg = exaone_moe.exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config()
    assert type(cfg.model) is ExaoneMoeModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    built = deepcopy(cfg.to_dict())
    # Every call builds fresh config sections, adapter settings included.
    assert exaone_moe.exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config().to_dict() == built
    # The adapters train on a frozen base, which the launch has to name.
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    assert isinstance(restored.model.peft, LoRAConfig)
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.get_data_parallel_size() == 4
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == SFT_SEQUENCE_LENGTH
    assert restored.model.transformer.max_seq_length_per_sample == SFT_SEQUENCE_LENGTH
    assert restored.model.transformer.bf16 and restored.optimizer.bf16
    # Adapter checkpoints resume from where they are saved.
    assert restored.checkpoint.load == restored.checkpoint.save
    assert not restored.checkpoint.finetune
    assert not (tmp_path / "megatron_experiments").exists()


def test_peft_recipe_adapts_attention_in_every_decoder_layer_and_the_mtp_layer():
    """As in Bridge, the adapter targets match module names anywhere in the model, so the MTP
    layer's attention gets adapters too; MLPs, experts, the router and the heads stay frozen."""
    peft = exaone_moe.exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config().model.peft
    peft.validate()
    adapted = [
        f"{prefix}.self_attention.{projection}"
        for prefix in ("decoder.layers.0", "decoder.layers.77", "mtp.layers.0.mtp_model_layer")
        for projection in ("linear_qkv", "linear_proj")
    ]
    frozen = [
        "embedding.word_embeddings",
        "decoder.layers.0.mlp.linear_fc1",
        "decoder.layers.0.mlp.linear_fc2",
        "decoder.layers.2.mlp.router",
        "decoder.layers.2.mlp.experts.linear_fc1",
        "decoder.layers.2.mlp.experts.linear_fc2",
        "decoder.layers.2.mlp.shared_experts.linear_fc1",
        "decoder.layers.2.mlp.shared_experts.linear_fc2",
        "mtp.layers.0.eh_proj",
        "mtp.layers.0.mtp_model_layer.mlp.linear_fc1",
        "output_layer",
    ]
    for path in adapted:
        assert selected_components(peft, path)[0] == {path.rsplit(".", 1)[-1]}, path
    for path in frozen:
        assert selected_components(peft, path) == (set(), set()), path
