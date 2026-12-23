# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The K-EXAONE 2.0 LoRA recipe builds, serializes and finalizes as a native MLM config, offline."""

from copy import deepcopy

import pytest
from transformers import ExaoneMoeConfig

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.models.exaone.exaone_moe.exaone_moe_config import ExaoneMoeModelConfig
from megatron.bridge.models.exaone.exaone_moe.recipes.h100 import exaone_moe
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.peft import LoRAConfig
from megatron.training.peft.utils import selected_components

HF_ID = "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B"
PEFT_RECIPE = "exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config"
SFT_SEQUENCE_LENGTH = 2048
# LoRA trains adapters on a frozen base checkpoint, which the launch names.
BASE_CHECKPOINT = "/checkpoints/k-exaone-2.0"
TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"
NUM_LAYERS = 78
# Bridge's balanced split of the 78 decoder layers and the 4 MTP steps over eight stages.
PIPELINE_LAYOUT = (
    [["embedding"] + ["decoder"] * 11]
    + [["decoder"] * 10] * 6
    + [["decoder"] * 7 + ["mtp"] * 4 + ["loss"]]
)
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


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the 128 GPUs the recipe targets."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 128)


@pytest.fixture
def finalized_recipe(launch_size):
    cfg = exaone_moe.exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    cfg.finalize()
    return cfg


def test_finalized_recipe_keeps_the_per_layer_schedules(finalized_recipe):
    transformer = finalized_recipe.model.transformer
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


def test_pipeline_layout_puts_mtp_and_loss_on_the_last_stage(finalized_recipe):
    transformer = finalized_recipe.model.transformer
    assert transformer.pipeline_model_parallel_layout.input_data == PIPELINE_LAYOUT


@pytest.mark.parametrize("rank", [0, 1])
def test_runner_dry_run_validates_recipe(rank, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    run_recipe.main(
        [
            "--recipe",
            f"{exaone_moe.__name__}:{PEFT_RECIPE}",
            "--dry-run",
            f"checkpoint.pretrained_checkpoint={BASE_CHECKPOINT}",
        ]
    )
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


def test_runner_trains_with_the_text_step():
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import llm_step

    cfg = exaone_moe.exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is llm_step.forward_step


def test_peft_recipe_keeps_the_checkpoint_vocabulary(hf_config_reads):
    cfg = exaone_moe.exaone_moe_2_0_750b_a37_peft_128gpu_h100_bf16_config()
    assert hf_config_reads == [(HF_ID, False, None)]
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID
    assert cfg.model.vocab_size == _k_exaone_2_0_hf_config().vocab_size


def test_offline_packed_sft_recipe_feeds_one_pack_per_micro_batch(finalized_recipe):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1; Bridge rejects anything else at config time."""
    assert finalized_recipe.data.dataset.enable_offline_packing
    assert finalized_recipe.train.micro_batch_size == 1


def test_peft_recipe_validates_serializes_and_finalizes(launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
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
