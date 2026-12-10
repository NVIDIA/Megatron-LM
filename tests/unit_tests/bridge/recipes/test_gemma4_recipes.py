# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Gemma 4 E4B recipe builds, serializes and finalizes as a native MLM config, offline."""

import os
from copy import deepcopy

import pytest
import torch
from transformers import Gemma4Config

from megatron.bridge.models.gemma.gemma4_config import Gemma4DenseModelConfig
from megatron.bridge.models.gemma.recipes.h100 import gemma4
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.transformer.enums import AttnBackend
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.vocab_utils import build_tokenizer_and_pad_vocab_size, model_vocab_size

HF_ID = "google/gemma-4-E4B-it"
RECIPE = "gemma4_e4b_pretrain_2gpu_h100_bf16_config"
TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"
CONVERSION_MODE = "GEMMA4_CONVERSION_MODE"
# The recipe's docstring trains on 8 GPUs: on 2, the unsharded optimizer state exceeds an H100.
WORLD_SIZE = 8


def _gemma4_e4b_hf_config():
    """The fields of google/gemma-4-E4B-it's Hugging Face config that the conversion reads."""
    text_config = dict(
        model_type="gemma4_text",
        vocab_size=262144,
        vocab_size_per_layer_input=262144,
        hidden_size=2560,
        hidden_size_per_layer_input=256,
        intermediate_size=10240,
        num_hidden_layers=42,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_global_key_value_heads=None,
        head_dim=256,
        global_head_dim=512,
        num_kv_shared_layers=18,
        attention_k_eq_v=False,
        use_double_wide_mlp=False,
        enable_moe_block=False,
        # Five sliding-window layers, then one global layer.
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 7,
        sliding_window=512,
        rope_parameters={
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
        max_position_embeddings=131072,
        rms_norm_eps=1e-6,
        final_logit_softcapping=30.0,
        hidden_activation="gelu_pytorch_tanh",
        tie_word_embeddings=True,
        dtype="bfloat16",
    )
    return Gemma4Config(
        architectures=["Gemma4ForConditionalGeneration"],
        text_config=text_config,
        tie_word_embeddings=True,
        dtype="bfloat16",
    )


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the Hugging Face config locally and record each read's path and options."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("trust_remote_code"), kwargs.get("revision")))
        return _gemma4_e4b_hf_config()

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    monkeypatch.delenv(CONVERSION_MODE, raising=False)
    return reads


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the 8 GPUs the recipe trains on, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: WORLD_SIZE)


def test_recipe_validates_serializes_and_finalizes(launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = gemma4.gemma4_e4b_pretrain_2gpu_h100_bf16_config()
    # The conversion bridge's text config for the checkpoint's language model, as in Bridge.
    assert type(cfg.model) is Gemma4DenseModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert gemma4.gemma4_e4b_pretrain_2gpu_h100_bf16_config().to_dict() == before

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.get_data_parallel_size() == 4
    assert restored.data.dataset.sequence_length == restored.model.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("mode", [None, "vl"])
def test_recipe_builds_the_text_model_and_restores_the_conversion_mode(
    mode, hf_config_reads, monkeypatch
):
    if mode is not None:
        monkeypatch.setenv(CONVERSION_MODE, mode)
    cfg = gemma4.gemma4_e4b_pretrain_2gpu_h100_bf16_config()
    # The dense language model, not the vision-language model the checkpoint describes.
    assert type(cfg.model) is Gemma4DenseModelConfig
    assert hf_config_reads == [(HF_ID, False, None)]
    assert cfg.model.extra_checkpoint_metadata == {"hf_model_id": HF_ID}
    assert os.environ.get(CONVERSION_MODE) == mode


def test_conversion_mode_is_restored_when_the_config_cannot_be_read(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("config unavailable")

    monkeypatch.setattr("megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", fail)
    monkeypatch.setenv(CONVERSION_MODE, "vl")
    with pytest.raises(OSError, match="config unavailable"):
        gemma4.gemma4_e4b_pretrain_2gpu_h100_bf16_config()
    assert os.environ[CONVERSION_MODE] == "vl"


# Bridge's finalized values (b690617f9) for the architecture, convergence and execution settings.
EXPECTED = {
    "train.train_iters": 1000,
    "train.global_batch_size": 8,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "train.manual_gc_interval": 100,
    "validation.eval_interval": 200,
    "validation.eval_iters": 10,
    "data.dataset.sequence_length": 4096,
    "data.dataset.random_seed": 1234,
    "data.dataset.split": "9999,8,2",
    "data.dataset.create_attention_mask": False,
    "data.dataset.reset_attention_mask": False,
    "data.dataset.reset_position_ids": False,
    "data.dataset.eod_mask_loss": False,
    "data.dataloader.num_workers": 2,
    "rng.seed": 1234,
    "optimizer.optimizer": "adam",
    "optimizer.lr": 3e-4,
    "optimizer.min_lr": 3e-5,
    "optimizer.weight_decay": 0.033,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-8,
    "optimizer.clip_grad": 1.0,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.use_precision_aware_optimizer": False,
    "optimizer.main_grads_dtype": torch.float32,
    "optimizer.main_params_dtype": torch.float32,
    "optimizer.exp_avg_dtype": torch.float32,
    "optimizer.exp_avg_sq_dtype": torch.float32,
    "optimizer.overlap_param_gather": True,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_decay_iters": 1000,
    "scheduler.lr_warmup_iters": 100,
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.use_distributed_optimizer": True,
    "ddp.grad_reduce_in_fp32": True,
    "ddp.overlap_grad_reduce": True,
    "ddp.overlap_param_gather": True,
    "ddp.average_in_collective": True,
    "ddp.check_for_nan_in_grad": True,
    "ddp.use_megatron_fsdp": False,
    "ddp.data_parallel_sharding_strategy": "no_shard",
    "model.seq_length": 4096,
    "model.vocab_size": 262144,
    "model.make_vocab_size_divisible_by": 128,
    "model.share_embeddings_and_output_weights": True,
    "model.position_embedding_type": "rope",
    "model.transformer.num_layers": 42,
    "model.transformer.hidden_size": 2560,
    "model.transformer.ffn_hidden_size": 10240,
    "model.transformer.num_attention_heads": 8,
    "model.transformer.num_query_groups": 2,
    "model.transformer.kv_channels": 256,
    "model.transformer.global_kv_channels": 512,
    "model.transformer.num_global_query_groups": 2,
    "model.transformer.num_kv_shared_layers": 18,
    "model.transformer.per_layer_embed_dim": 256,
    "model.transformer.per_layer_embed_vocab_size": 262144,
    "model.transformer.window_size": (511, 0),
    "model.transformer.sliding_window_rope_base": 10000.0,
    "model.transformer.full_attention_rope_base": 1000000.0,
    "model.transformer.full_attention_rope_partial_factor": 0.25,
    "model.transformer.final_logit_softcapping": 30.0,
    "model.transformer.attention_dropout": 0.0,
    "model.transformer.hidden_dropout": 0.0,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.tensor_model_parallel_size": 2,
    "model.transformer.pipeline_model_parallel_size": 1,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.sequence_parallel": True,
    "model.transformer.transformer_impl": "local",
    "model.transformer.attention_backend": AttnBackend.auto,
    "model.transformer.masked_softmax_fusion": False,
    "model.transformer.gradient_accumulation_fusion": False,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "native",
    "model.transformer.recompute_granularity": "selective",
    "model.transformer.recompute_modules": ["core_attn"],
    "model.transformer.fine_grained_activation_offloading": False,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.fp8": None,
}


def _value(cfg, dotted):
    value = cfg
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


def test_finalized_recipe_matches_bridge(launch_size):
    cfg = gemma4.gemma4_e4b_pretrain_2gpu_h100_bf16_config()
    cfg.finalize()
    actual = {key: _value(cfg, key) for key in EXPECTED}
    assert actual == EXPECTED
    assert not cfg.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8


def test_model_allocates_the_checkpoint_vocabulary(launch_size):
    cfg = gemma4.gemma4_e4b_pretrain_2gpu_h100_bf16_config()
    cfg.finalize()
    tp = cfg.model.transformer.tensor_model_parallel_size
    tokenizer = build_tokenizer_and_pad_vocab_size(
        cfg.tokenizer, cfg.model.make_vocab_size_divisible_by, tp
    )
    resolve_tokenizer_vocab_size(cfg)
    rows = model_vocab_size(
        cfg.model.vocab_size,
        should_pad_vocab=cfg.model.should_pad_vocab,
        make_vocab_size_divisible_by=cfg.model.make_vocab_size_divisible_by,
        tensor_model_parallel_size=tp,
    )
    # As in Bridge, the embedding keeps the checkpoint's 262,144 rows, and the mock data's
    # end-of-document token is the last of them.
    assert rows == 262144
    assert tokenizer.vocab_size == 262144
    assert tokenizer.eod == 262143


@pytest.mark.parametrize("rank", [0, 1])
def test_runner_dry_run_validates_recipe(rank, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    run_recipe.main(["--recipe", f"{gemma4.__name__}:{RECIPE}", "--dry-run"])
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


def test_runner_trains_with_the_text_step():
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import llm_step

    cfg = gemma4.gemma4_e4b_pretrain_2gpu_h100_bf16_config()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is llm_step.forward_step
