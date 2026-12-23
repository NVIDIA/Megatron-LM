# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Muse Spark Open pretraining, SFT and LoRA recipes build, serialize and finalize as native MLM
configs, offline."""

import math
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.models.muse.muse_spark_open import (
    MuseSparkBridge,
    MuseSparkModel,
    MuseSparkModelConfig,
)
from megatron.bridge.models.muse.muse_spark_open.recipes.gb200 import muse_spark_open
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.peft import LoRAConfig
from megatron.training.peft.transform import apply_lora

HF_ID = "meta-models/Muse-Spark-Open-816B-A42B"
PROXY = "muse_spark_open_pretrain_16gpu_gb200_bf16_proxy_config"
# Recipe -> (GPUs, decoder blocks per pipeline stage).
RECIPES = {
    "muse_spark_open_pretrain_192gpu_gb200_bf16_config": (192, (9, 11, 11, 11, 11, 9)),
    "muse_spark_open_pretrain_256gpu_gb200_bf16_config": (256, (7, 8, 8, 8, 8, 8, 8, 7)),
    PROXY: (16, (6,)),
}
# SFT recipe -> (GPUs, decoder blocks per pipeline stage, packed row width).
SFT_RECIPES = {
    "muse_spark_open_sft_192gpu_gb200_bf16_config": (192, (21, 22, 19), 4096),
    "muse_spark_open_sft_256gpu_gb200_bf16_config": (256, (16, 16, 16, 14), 8192),
    "muse_spark_open_sft_192gpu_gb200_bf16_long_context_config": (
        192,
        (9, 11, 11, 11, 11, 9),
        32768,
    ),
    "muse_spark_open_sft_192gpu_gb200_bf16_coderforge_64k_config": (
        192,
        (9, 11, 11, 11, 11, 9),
        65536,
    ),
}
# Image-text SFT recipe -> (GPUs, decoder blocks per pipeline stage).
MULTIMODAL_RECIPES = {
    "muse_spark_open_sft_192gpu_gb200_bf16_multimodal_config": (192, (21, 22, 19))
}
# LoRA recipe -> (GPUs, data-parallel replicas).
PEFT_RECIPES = {
    "muse_spark_open_peft_64gpu_gb200_bf16_config": (64, 16),
    "muse_spark_open_peft_16gpu_gb200_bf16_multimodal_config": (16, 4),
}
# The LoRA recipes leave the frozen base to the launch command; native PEFT validates that it is set.
BASE_CHECKPOINT = "/checkpoints/muse-spark-open"
CORD_V2_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
VLM_FORWARD_STEP = "megatron.training.forward_steps.vlm_step:forward_step"
NUM_BLOCKS = 62
# Muse Spark Open's decoder alternates three sliding-window blocks with one full-attention block,
# starting with a sliding-window block; the full-attention blocks use no RoPE.
FULL_ATTENTION_BLOCKS = [block for block in range(NUM_BLOCKS) if block % 4 == 1]


def _muse_spark_open_hf_config():
    """The fields of the Hugging Face config that the conversion reads, at the release's sizes."""
    text_config = PretrainedConfig(
        num_hidden_layers=NUM_BLOCKS,
        hidden_size=8192,
        intermediate_size=16384,
        num_attention_heads=128,
        num_key_value_heads=16,
        head_dim=64,
        vocab_size=202048,
        max_position_embeddings=1048576,
        layer_types=[
            "full_attention" if block in FULL_ATTENTION_BLOCKS else "sliding_attention"
            for block in range(NUM_BLOCKS)
        ],
        layer_rope_theta=[
            0 if block in FULL_ATTENTION_BLOCKS else 500000.0 for block in range(NUM_BLOCKS)
        ],
        mlp_layer_types=["sparse"] * NUM_BLOCKS,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        sliding_window=2048,
        num_local_experts=256,
        num_experts_per_tok=8,
        num_shared_experts=0,
        moe_hidden_size=4096,
        moe_intermediate_size=4096,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        residual_gate_temperature=0.3,
        attention_bias=False,
        attention_dropout=0.0,
        qk_scale_factor=5.4730064863875,
        routed_scaling_factor=1.0,
        output_multiplier=0.17677669529663687,
        final_logit_softcapping=20.0,
        initializer_range=0.02,
        tie_word_embeddings=False,
    )
    return PretrainedConfig(
        architectures=["MuseSparkForConditionalGeneration"],
        text_config=text_config,
        image_token_id=200092,
        video_token_id=200091,
        audio_token_id=200038,
        tie_word_embeddings=False,
        dtype="bfloat16",
    )


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the Hugging Face config locally and record each read's path and options."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("trust_remote_code"), kwargs.get("revision")))
        return _muse_spark_open_hf_config()

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture(params=list(RECIPES))
def recipe(request, monkeypatch):
    """A recipe, finalized against the GPUs it is written for, not this test's ranks."""
    gpus, blocks = RECIPES[request.param]
    monkeypatch.setattr(container, "safe_get_world_size", lambda: gpus)
    build = getattr(muse_spark_open, request.param)
    return SimpleNamespace(name=request.param, build=build, gpus=gpus, blocks=blocks)


@pytest.fixture(params=list(SFT_RECIPES))
def sft_recipe(request, monkeypatch):
    """An SFT recipe, finalized against the GPUs it is written for, not this test's ranks."""
    gpus, blocks, width = SFT_RECIPES[request.param]
    monkeypatch.setattr(container, "safe_get_world_size", lambda: gpus)
    build = getattr(muse_spark_open, request.param)
    return SimpleNamespace(name=request.param, build=build, gpus=gpus, blocks=blocks, width=width)


@pytest.fixture(params=list(MULTIMODAL_RECIPES))
def multimodal_recipe(request, monkeypatch):
    """An image-text SFT recipe, finalized against the GPUs it is written for."""
    gpus, blocks = MULTIMODAL_RECIPES[request.param]
    monkeypatch.setattr(container, "safe_get_world_size", lambda: gpus)
    build = getattr(muse_spark_open, request.param)
    return SimpleNamespace(name=request.param, build=build, gpus=gpus, blocks=blocks)


@pytest.fixture(params=list(PEFT_RECIPES))
def peft_recipe(request, monkeypatch):
    """A LoRA recipe, finalized against the GPUs it is written for."""
    gpus, data_parallel = PEFT_RECIPES[request.param]
    monkeypatch.setattr(container, "safe_get_world_size", lambda: gpus)
    build = getattr(muse_spark_open, request.param)
    return SimpleNamespace(name=request.param, build=build, data_parallel=data_parallel)


@pytest.fixture(params=[*RECIPES, *SFT_RECIPES, *MULTIMODAL_RECIPES])
def every_recipe(request, monkeypatch):
    """Any pretraining or SFT recipe, finalized against the GPUs it is written for."""
    gpus = {**RECIPES, **SFT_RECIPES, **MULTIMODAL_RECIPES}[request.param][0]
    monkeypatch.setattr(container, "safe_get_world_size", lambda: gpus)
    return SimpleNamespace(name=request.param, build=getattr(muse_spark_open, request.param))


def _stage_blocks(pattern):
    """Muse Spark Open blocks (attention + MoE layer pairs) per pipeline stage."""
    return tuple(len(stage) // 2 for stage in pattern.split("|"))


def test_recipe_validates_serializes_and_finalizes(recipe, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = recipe.build()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is MuseSparkModelConfig
    assert cfg.forward_step == VLM_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert recipe.build().to_dict() == before

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.get_data_parallel_size() == recipe.gpus // len(recipe.blocks)
    model = restored.model.transformer
    assert model.max_seq_length_per_sample == restored.data.dataset.sequence_length == 4096
    assert restored.model.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


def test_recipe_reads_hub_config_and_tokenizer(recipe, hf_config_reads):
    cfg = recipe.build()
    # Like Bridge, the recipe reads the repository's default revision, without remote code.
    assert hf_config_reads == [(HF_ID, False, None)]
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID
    # The tokenizer, not the Hugging Face config, sizes the vocabulary at startup.
    assert cfg.model.vocab_size is None


def test_recipe_splits_its_decoder_blocks_over_the_stages(recipe):
    full = MuseSparkBridge().hf_config_to_model_config(_muse_spark_open_hf_config())
    cfg = recipe.build()
    cfg.finalize()
    model = cfg.model.transformer
    assert _stage_blocks(cfg.model.hybrid_layer_pattern) == recipe.blocks
    assert model.pipeline_model_parallel_size == len(recipe.blocks)
    layers = 2 * sum(recipe.blocks)
    assert model.num_layers == layers
    # The full model's attention schedule, or its first six blocks for the proxy.
    assert model.window_attn_skip_freq == full.transformer.window_attn_skip_freq[:layers]
    assert model.no_rope_freq == full.transformer.no_rope_freq[:layers]
    if recipe.name != PROXY:
        assert layers == full.transformer.num_layers


def test_proxy_keeps_the_first_six_blocks_at_full_width():
    full = MuseSparkBridge().hf_config_to_model_config(_muse_spark_open_hf_config())
    proxy = muse_spark_open.muse_spark_open_pretrain_16gpu_gb200_bf16_proxy_config().model
    assert proxy.hybrid_layer_pattern == full.hybrid_layer_pattern[:12] == "*E" * 6
    # Sliding-window attention with RoPE in blocks 0, 2, 3 and 4; full attention without RoPE in
    # blocks 1 and 5.
    assert proxy.transformer.window_attn_skip_freq == [1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0]
    assert proxy.transformer.no_rope_freq == [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    for field in (
        "hidden_size",
        "ffn_hidden_size",
        "num_attention_heads",
        "num_query_groups",
        "kv_channels",
        "window_size",
        "softmax_scale",
        "num_moe_experts",
        "moe_router_topk",
        "moe_latent_size",
        "moe_ffn_hidden_size",
    ):
        assert getattr(proxy.transformer, field) == getattr(full.transformer, field), field


def test_text_data_trains_the_language_model_only(recipe):
    cfg = recipe.build()
    assert not cfg.model.freeze_language_model
    assert cfg.model.freeze_vision_model
    assert cfg.model.freeze_audio_model
    assert cfg.model.freeze_vision_projection
    # The full multimodal model, so that an imported checkpoint loads into it.
    assert not cfg.model.hf_model_text_only


# Bridge's finalized values (b690617f9) for the architecture, convergence and execution settings.
# Where Bridge's runtime overrides a stored field, this has the value that takes effect: its
# scheduler's weight decay, no attention mask (its step drops the one its dataset builds), and a
# vocabulary that the tokenizer sizes at startup.
SHARED = {
    "train.train_iters": 100,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "train.manual_gc_interval": 10,
    "validation.eval_interval": 0,
    "validation.eval_iters": 0,
    "data.dataset.sequence_length": 4096,
    "data.dataset.random_seed": 1234,
    "data.dataset.split": "9999,8,2",
    "data.dataset.create_attention_mask": False,
    "data.dataset.reset_attention_mask": False,
    "data.dataset.reset_position_ids": False,
    "data.dataset.eod_mask_loss": False,
    "data.dataloader.num_workers": 8,
    "rng.seed": 1234,
    "optimizer.optimizer": "adam",
    "optimizer.weight_decay": 0.033,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-8,
    "optimizer.clip_grad": 1.0,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.use_precision_aware_optimizer": False,
    "optimizer.overlap_param_gather": False,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_decay_iters": 100,
    "scheduler.lr_warmup_iters": 40,
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.use_distributed_optimizer": True,
    "ddp.grad_reduce_in_fp32": False,
    "ddp.overlap_grad_reduce": False,
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": False,
    "ddp.check_for_nan_in_grad": True,
    "logger.log_interval": 1,
    "logger.log_throughput": True,
    "checkpoint.save_interval": 50,
    "checkpoint.load": None,
    "model.seq_length": 4096,
    "model.vocab_size": None,
    "model.share_embeddings_and_output_weights": False,
    "model.position_embedding_type": "rope",
    "model.rotary_base": 500000.0,
    "model.freeze_language_model": False,
    "model.freeze_vision_model": True,
    "model.freeze_audio_model": True,
    "model.freeze_vision_projection": True,
    "model.transformer.hidden_size": 8192,
    "model.transformer.num_moe_experts": 256,
    "model.transformer.moe_router_topk": 8,
    "model.transformer.window_size": (2047, 0),
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.tensor_model_parallel_size": 1,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.cp_comm_type": "a2a",
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.sequence_parallel": False,
    "model.transformer.transformer_impl": "transformer_engine",
    "model.transformer.attention_backend": AttnBackend.auto,
    "model.transformer.cross_entropy_fusion_impl": "native",
    "model.transformer.bias_activation_fusion": True,
    "model.transformer.gradient_accumulation_fusion": True,
    "model.transformer.apply_rope_fusion": True,
    "model.transformer.moe_router_fusion": True,
    "model.transformer.deallocate_pipeline_outputs": True,
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "hybridep",
    "model.transformer.moe_flex_dispatcher_num_sms": 32,
    "model.transformer.moe_permute_fusion_into_hybridep": True,
    "model.transformer.moe_shared_expert_overlap": False,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.moe_aux_loss_coeff": 0.0,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.fp8": None,
}
FULL_MODEL = {
    "train.global_batch_size": 1024,
    "optimizer.lr": 3e-5,
    "optimizer.min_lr": 3e-6,
    "model.transformer.num_layers": 124,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.expert_model_parallel_size": 32,
    "model.transformer.deterministic_mode": False,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.moe_router_aux_loss_fusion": True,
    "model.transformer.recompute_granularity": "full",
    "model.transformer.recompute_method": "uniform",
    "model.transformer.recompute_num_layers": 1,
}
EXPECTED = {
    "muse_spark_open_pretrain_192gpu_gb200_bf16_config": {
        **FULL_MODEL,
        "model.transformer.pipeline_model_parallel_size": 6,
        "model.hybrid_layer_pattern": "|".join("*E" * n for n in (9, 11, 11, 11, 11, 9)),
    },
    "muse_spark_open_pretrain_256gpu_gb200_bf16_config": {
        **FULL_MODEL,
        "model.transformer.pipeline_model_parallel_size": 8,
        "model.hybrid_layer_pattern": "|".join("*E" * n for n in (7, 8, 8, 8, 8, 8, 8, 7)),
    },
    PROXY: {
        "train.global_batch_size": 256,
        "optimizer.lr": 3e-4,
        "optimizer.min_lr": 3e-5,
        "model.hybrid_layer_pattern": "*E" * 6,
        "model.transformer.num_layers": 12,
        "model.transformer.window_attn_skip_freq": [1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0],
        "model.transformer.no_rope_freq": [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        "model.transformer.pipeline_model_parallel_size": 1,
        "model.transformer.expert_model_parallel_size": 16,
        "model.transformer.deterministic_mode": True,
        "model.transformer.cross_entropy_loss_fusion": False,
        "model.transformer.moe_router_aux_loss_fusion": False,
        "model.transformer.recompute_granularity": None,
    },
}


def _value(cfg, dotted):
    value = cfg
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


def test_finalized_recipe_matches_bridge(recipe):
    cfg = recipe.build()
    cfg.finalize()
    expected = {**SHARED, **EXPECTED[recipe.name]}
    actual = {key: _value(cfg, key) for key in expected}
    assert actual == expected
    assert not cfg.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8


def test_shorter_run_keeps_the_decay_horizon(recipe):
    cfg = recipe.build()
    cfg.train.train_iters = 50
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 100


@pytest.mark.parametrize("rank", [0, 1])
def test_runner_dry_run_validates_recipe(every_recipe, rank, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    run_recipe.main(["--recipe", f"{muse_spark_open.__name__}:{every_recipe.name}", "--dry-run"])
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


def test_runner_trains_with_the_vlm_step(every_recipe):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import vlm_step

    cfg = every_recipe.build()
    # As in Bridge: the model takes full sequences and partitions them for CP itself.
    assert run_recipe._resolve_forward_step(cfg.forward_step) is vlm_step.forward_step


def test_sft_recipe_validates_serializes_and_finalizes(sft_recipe, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = sft_recipe.build()
    assert type(cfg.model) is MuseSparkModelConfig
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert sft_recipe.build().to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    # Offline packing: rows of the recipe's sequence length that carry sequence boundaries.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig)
    assert restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == sft_recipe.width
    model = restored.model.transformer
    assert model.max_seq_length_per_sample == restored.model.seq_length == sft_recipe.width
    model_parallel = model.tensor_model_parallel_size * model.context_parallel_size
    assert restored.get_data_parallel_size() == sft_recipe.gpus // (
        model_parallel * len(sft_recipe.blocks)
    )
    # The bf16_mixed preset resolves at finalize.
    assert model.bf16 and restored.optimizer.bf16
    assert model.params_dtype is torch.bfloat16
    assert not (tmp_path / "megatron_experiments").exists()


def test_sft_recipe_trains_every_decoder_block(sft_recipe):
    full = MuseSparkBridge().hf_config_to_model_config(_muse_spark_open_hf_config())
    cfg = sft_recipe.build()
    cfg.finalize()
    assert _stage_blocks(cfg.model.hybrid_layer_pattern) == sft_recipe.blocks
    assert cfg.model.transformer.pipeline_model_parallel_size == len(sft_recipe.blocks)
    assert cfg.model.transformer.num_layers == full.transformer.num_layers == 2 * NUM_BLOCKS
    assert not cfg.model.freeze_language_model
    assert cfg.model.freeze_vision_model and cfg.model.freeze_audio_model
    assert cfg.model.freeze_vision_projection


def test_sft_packs_match_the_parallel_layout(sft_recipe):
    """Offline packs feed one pack per micro batch, and finalize aligns every packed sequence to a
    multiple of what context and sequence parallelism split: lcm(2 * CP, TP * CP)."""
    cfg = sft_recipe.build()
    cfg.finalize()
    model = cfg.model.transformer
    dataset = cfg.data.dataset
    tp, cp = model.tensor_model_parallel_size, model.context_parallel_size
    assert dataset.enable_offline_packing and cfg.train.micro_batch_size == 1
    cp_multiple = 2 * cp if cp > 1 else 1
    sp_multiple = tp * cp if model.sequence_parallel and tp > 1 else 1
    assert dataset.offline_packing_specs.pad_seq_to_mult % math.lcm(cp_multiple, sp_multiple) == 0
    assert (
        dataset.offline_packing_specs.packed_sequence_size == dataset.seq_length == sft_recipe.width
    )


def test_sft_with_context_parallelism_reduces_the_loss_per_token(sft_recipe):
    """Fine-tuning with context parallelism needs per-token loss and no averaging in the gradient
    collective; Bridge's launcher sets both."""
    cfg = sft_recipe.build()
    cfg.finalize()
    if cfg.model.transformer.context_parallel_size > 1:
        assert cfg.model.transformer.calculate_per_token_loss
        assert not cfg.ddp.average_in_collective


def test_tulu3_100k_sft_recipe_outlasts_the_first_packing_run():
    # On the first run rank 0 packs the 100K rows (about 12.5 minutes on 8 H100s) while the other
    # ranks wait at a collective, so the 10-minute default would abort it.
    cfg = muse_spark_open.muse_spark_open_sft_192gpu_gb200_bf16_config()
    assert cfg.dist.distributed_timeout_minutes == 60


def test_multimodal_recipe_validates_serializes_and_finalizes(
    multimodal_recipe, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cfg = multimodal_recipe.build()
    assert type(cfg.model) is MuseSparkModelConfig
    assert cfg.forward_step == VLM_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert multimodal_recipe.build().to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    assert isinstance(restored.data.dataset, DirectHFSFTDatasetConfig)
    assert restored.get_data_parallel_size() == 16
    assert restored.model.seq_length == restored.data.dataset.seq_length == 4096
    assert _stage_blocks(restored.model.hybrid_layer_pattern) == multimodal_recipe.blocks
    assert restored.model.transformer.num_layers == 2 * NUM_BLOCKS
    assert not (tmp_path / "megatron_experiments").exists()


def test_multimodal_recipe_trains_the_vision_tower_on_cord_v2(multimodal_recipe, hf_config_reads):
    cfg = multimodal_recipe.build()
    # Like Bridge, the recipe reads the repository's default revision, without remote code.
    assert hf_config_reads == [(HF_ID, False, None)]
    # The full multimodal model; image-text data never exercises the audio tower.
    assert not cfg.model.hf_model_text_only
    assert not cfg.model.freeze_language_model
    assert not cfg.model.freeze_vision_model
    assert not cfg.model.freeze_vision_projection
    assert cfg.model.freeze_audio_model
    dataset = cfg.data.dataset
    assert isinstance(dataset, DirectHFSFTDatasetConfig)
    assert dataset.source.dataset_name == "cord_v2"
    assert dataset.source.split == "train"
    assert dataset.source.load_kwargs == {"revision": CORD_V2_REVISION}
    assert dataset.hf_processor_path == HF_ID
    assert dataset.hf_processor_kwargs == {"max_image_tokens": 256}
    assert not dataset.do_validation
    assert not dataset.do_test
    assert cfg.data.dataloader.num_workers == 4
    assert cfg.tokenizer.tokenizer_type == "NullTokenizer"


# Bridge's finalized values (c935cf135) for the image-text recipe. Where Bridge's runtime overrides a
# stored field, this has the value that takes effect: its scheduler's weight decay.
MULTIMODAL_EXPECTED = {
    "train.train_iters": 100,
    "train.global_batch_size": 64,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "train.manual_gc_interval": 10,
    "validation.eval_interval": 0,
    "validation.eval_iters": 0,
    "rng.seed": 5678,
    "optimizer.lr": 5e-6,
    "optimizer.min_lr": 0.0,
    "optimizer.weight_decay": 0.033,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-8,
    "optimizer.clip_grad": 1.0,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.use_precision_aware_optimizer": False,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_decay_iters": 100,
    "scheduler.lr_warmup_iters": 10,
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.use_distributed_optimizer": True,
    "ddp.grad_reduce_in_fp32": True,
    "ddp.overlap_grad_reduce": False,
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": True,
    "ddp.data_parallel_sharding_strategy": "optim_grads_params",
    "ddp.check_for_nan_in_grad": True,
    "logger.log_interval": 1,
    "logger.log_throughput": True,
    "checkpoint.save_interval": 100,
    "checkpoint.load": None,
    "checkpoint.save_optim": False,
    "checkpoint.save_rng": False,
    "model.seq_length": 4096,
    "model.vocab_size": 202048,
    "model.share_embeddings_and_output_weights": False,
    "model.transformer.hidden_size": 8192,
    "model.transformer.num_moe_experts": 256,
    "model.transformer.moe_router_topk": 8,
    "model.transformer.window_size": (2047, 0),
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.tensor_model_parallel_size": 4,
    "model.transformer.pipeline_model_parallel_size": 3,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.expert_model_parallel_size": 64,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.cp_comm_type": "a2a",
    "model.transformer.sequence_parallel": True,
    "model.transformer.transformer_impl": "transformer_engine",
    "model.transformer.attention_backend": AttnBackend.auto,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "native",
    "model.transformer.bias_activation_fusion": True,
    "model.transformer.gradient_accumulation_fusion": True,
    "model.transformer.apply_rope_fusion": True,
    "model.transformer.moe_router_fusion": True,
    "model.transformer.deallocate_pipeline_outputs": True,
    "model.transformer.recompute_granularity": "full",
    "model.transformer.recompute_method": "uniform",
    "model.transformer.recompute_num_layers": 1,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "hybridep",
    "model.transformer.moe_flex_dispatcher_num_sms": 32,
    "model.transformer.moe_permute_fusion_into_hybridep": True,
    "model.transformer.moe_shared_expert_overlap": False,
    "model.transformer.deterministic_mode": False,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.fp8": None,
    "tokenizer.vocab_size": 32000,
}


def test_finalized_multimodal_recipe_matches_bridge(multimodal_recipe):
    cfg = multimodal_recipe.build()
    cfg.finalize()
    actual = {key: _value(cfg, key) for key in MULTIMODAL_EXPECTED}
    assert actual == MULTIMODAL_EXPECTED


def test_shorter_multimodal_run_keeps_the_decay_horizon(multimodal_recipe):
    cfg = multimodal_recipe.build()
    cfg.train.train_iters = 50
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 100


def test_peft_recipe_needs_its_frozen_base(peft_recipe):
    cfg = peft_recipe.build()
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    cfg.validate()


def test_peft_recipe_validates_serializes_and_finalizes(peft_recipe, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = peft_recipe.build()
    assert type(cfg.model) is MuseSparkModelConfig
    assert cfg.forward_step == VLM_FORWARD_STEP
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    # The adapter settings serialize with the model config.
    assert isinstance(restored.model.peft, LoRAConfig)
    assert restored.model.peft == cfg.model.peft
    restored.finalize()
    # One pipeline stage holds every decoder block of the frozen base.
    model = restored.model.transformer
    assert model.pipeline_model_parallel_size == 1
    assert model.num_layers == 2 * NUM_BLOCKS
    assert restored.get_data_parallel_size() == peft_recipe.data_parallel
    assert restored.model.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


def test_peft_adapts_no_perception_module(peft_recipe):
    """The towers name their projections differently from the decoder, so the recipe's targets
    match none of them and LoRA leaves them frozen."""
    cfg = peft_recipe.build()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    cfg.finalize()
    towers = MuseSparkModel.__new__(MuseSparkModel)
    nn.Module.__init__(towers)
    towers.model_config, towers.config = cfg.model, cfg.model.transformer
    with torch.device("meta"):
        towers._build_perception()
    with pytest.raises(ValueError, match="No modules matched LoRA targets"):
        apply_lora(towers, cfg.model.peft, pg_collection=None)
    assert not any(parameter.requires_grad for parameter in towers.parameters())


def test_text_peft_packs_match_the_parallel_layout(monkeypatch):
    """Offline packs feed one pack per micro batch, aligned to what sequence parallelism splits."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 64)
    cfg = muse_spark_open.muse_spark_open_peft_64gpu_gb200_bf16_config()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    cfg.finalize()
    dataset = cfg.data.dataset
    assert isinstance(dataset, GPTSFTDatasetConfig) and cfg.data.has_cu_seqlens()
    assert dataset.enable_offline_packing and cfg.train.micro_batch_size == 1
    tp = cfg.model.transformer.tensor_model_parallel_size
    assert cfg.model.transformer.sequence_parallel and tp > 1
    assert dataset.offline_packing_specs.pad_seq_to_mult % tp == 0
    assert dataset.offline_packing_specs.packed_sequence_size == dataset.seq_length == 4096


def test_shorter_peft_run_keeps_the_decay_horizon(peft_recipe):
    cfg = peft_recipe.build()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    horizon = cfg.train.train_iters
    cfg.train.train_iters = 50
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == horizon


def test_runner_applies_the_base_override_before_validating(peft_recipe, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import vlm_step

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    recipe = f"{muse_spark_open.__name__}:{peft_recipe.name}"
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        run_recipe.main(["--recipe", recipe, "--dry-run"])
    base = f"checkpoint.pretrained_checkpoint={BASE_CHECKPOINT}"
    run_recipe.main(["--recipe", recipe, "--dry-run", base])
    assert "Recipe config (not finalized)" in capsys.readouterr().out
    cfg = peft_recipe.build()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is vlm_step.forward_step


def test_tulu3_100k_sft_recipe_outlasts_the_first_packing_run():
    # On the first run rank 0 packs the 100K rows (about 12.5 minutes on 8 H100s) while the other
    # ranks wait at a collective, so the 10-minute default would abort it.
    cfg = muse_spark_open.muse_spark_open_sft_192gpu_gb200_bf16_config()
    assert cfg.dist.distributed_timeout_minutes == 60
