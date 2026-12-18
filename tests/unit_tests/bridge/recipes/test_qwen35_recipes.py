# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5 text recipes build, serialize and finalize as native MLM configs, offline."""

import inspect
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
from megatron.bridge.models.qwen.qwen35.modeling.hybrid import Qwen35HybridAttentionLayer
from megatron.bridge.models.qwen.qwen35.modeling.model_config import Qwen35HybridModelConfig
from megatron.bridge.models.qwen.qwen35.recipes.gb200 import qwen35
from megatron.bridge.models.qwen.qwen35.recipes.gb200.qwen35 import (
    qwen35_text_9b_pretrain_8gpu_gb200_bf16_config,
    qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config,
    qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config,
    qwen35_text_35b_a3b_sft_8gpu_gb200_bf16_dynamic_cp_config,
    qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_bf16_config,
    qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_config,
    qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_dynamic_cp_config,
)
from megatron.core._rank_utils import safe_get_rank
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.determinism import ARG_VALUES_REQUIRED_FOR_DETERMINISM

# Text configs of the pinned base checkpoints (config.json "text_config"), so the tests stay offline.
_COMMON_TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_output_gate": True,
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "initializer_range": 0.02,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144,
    "mlp_only_layers": [],
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "num_attention_heads": 16,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
    },
    "use_cache": True,
    "vocab_size": 248320,
}


def _qwen35_35b_a3b_text_config():
    return Qwen3_5MoeTextConfig(
        **_COMMON_TEXT_CONFIG,
        hidden_size=2048,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
        moe_intermediate_size=512,
        num_experts=256,
        num_experts_per_tok=8,
        num_hidden_layers=40,
        num_key_value_heads=2,
        router_aux_loss_coef=0.001,
        shared_expert_intermediate_size=512,
    )


_TEXT_CONFIGS = {
    ("Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404"): lambda: Qwen3_5TextConfig(
        **_COMMON_TEXT_CONFIG,
        hidden_size=4096,
        intermediate_size=12288,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
        num_hidden_layers=32,
        num_key_value_heads=4,
    ),
    ("Qwen/Qwen3.5-35B-A3B-Base", "0f0813072d2358973511097385626f21fcb6d422"): (
        _qwen35_35b_a3b_text_config
    ),
    # The 8-GPU SFT recipe reads the base config without a revision, as Bridge's does.
    ("Qwen/Qwen3.5-35B-A3B-Base", None): _qwen35_35b_a3b_text_config,
    # The instruct checkpoint the long-context SFT recipes start from has the same config.json.
    ("Qwen/Qwen3.5-35B-A3B", "59d61f3ce65a6d9863b86d2e96597125219dc754"): (
        _qwen35_35b_a3b_text_config
    ),
}

RECIPES = [
    pytest.param(qwen35_text_9b_pretrain_8gpu_gb200_bf16_config, id="9b"),
    pytest.param(
        qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config, id="9b-deterministic"
    ),
    pytest.param(qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config, id="35b-a3b"),
]

_SHARED = {
    "model.rotary_base": 10000000,
    "model.rotary_percent": 0.25,
    "model.seq_length": 4096,
    "model.transformer.mtp_num_layers": 1,
    "model.transformer.mtp_loss_scaling_factor": 0.1,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "data.dataset.sequence_length": 4096,
    "data.dataset.random_seed": 1234,
    "optimizer.lr": 3e-4,
    "optimizer.min_lr": 3e-5,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-8,
    "optimizer.clip_grad": 1.0,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_warmup_iters": 500,
    "scheduler.lr_decay_iters": 300000,
    # Bridge's constant scheduler endpoints, not its optimizer field (0.1), set the weight decay.
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "rng.seed": 1234,
    "tokenizer.tokenizer_type": "HuggingFaceTokenizer",
}
_DENSE_9B = {
    **_SHARED,
    "model.hybrid_layer_pattern": "G-G-G-*-" * 8 + "/*-",
    "model.transformer.num_layers": 64,
    "model.transformer.hidden_size": 4096,
    "model.transformer.ffn_hidden_size": 12288,
    "train.global_batch_size": 128,
    "ddp.grad_reduce_in_fp32": False,
    "tokenizer.tokenizer_model": "Qwen/Qwen3.5-9B-Base",
}
# Convergence settings of Bridge's GB200 Qwen3.5 text recipes after Bridge's runtime finalization.
CONVERGENCE = {
    "9b": _DENSE_9B,
    "9b-deterministic": _DENSE_9B,
    "35b-a3b": {
        **_SHARED,
        "model.hybrid_layer_pattern": "GEGEGE*E" * 10 + "/*E",
        "model.transformer.num_layers": 80,
        "model.transformer.hidden_size": 2048,
        "model.transformer.num_moe_experts": 256,
        "model.transformer.moe_ffn_hidden_size": 512,
        "model.transformer.moe_shared_expert_intermediate_size": 512,
        "model.transformer.moe_router_topk": 8,
        "model.transformer.moe_router_load_balancing_type": "global_aux_loss",
        "model.transformer.moe_aux_loss_coeff": 1e-3,
        "model.transformer.moe_router_dtype": "fp32",
        "model.transformer.moe_router_force_load_balancing": False,
        "model.transformer.expert_model_parallel_size": 8,
        "model.transformer.moe_flex_dispatcher_backend": "ncclep",
        "train.global_batch_size": 512,
        "train.micro_batch_size": 1,
        "ddp.grad_reduce_in_fp32": True,
        "tokenizer.tokenizer_model": "Qwen/Qwen3.5-35B-A3B-Base",
    },
}

# SFT recipe and the number of GPUs it is written for.
SFT_RECIPES = [
    pytest.param(
        qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_bf16_config, 16, id="sft-long-context-bf16"
    ),
    pytest.param(
        qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_config,
        16,
        id="sft-long-context-fp8mx",
    ),
    pytest.param(
        qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_dynamic_cp_config,
        16,
        id="sft-long-context-fp8mx-dynamic-cp",
    ),
    pytest.param(
        qwen35_text_35b_a3b_sft_8gpu_gb200_bf16_dynamic_cp_config, 8, id="sft-8gpu-dynamic-cp"
    ),
]
STATIC_LONG_CONTEXT_SFT_RECIPES = SFT_RECIPES[:2]
DYNAMIC_CP_SFT_RECIPES = SFT_RECIPES[2:]

_SFT_SHARED = {
    "model.hybrid_layer_pattern": "GEGEGE*E" * 10 + "/*E",
    # SFT keeps the checkpoint's vocabulary, as Bridge does.
    "model.vocab_size": 248320,
    "model.transformer.num_layers": 80,
    "model.transformer.hidden_size": 2048,
    "model.transformer.num_moe_experts": 256,
    "model.transformer.moe_router_topk": 8,
    "model.transformer.moe_aux_loss_coeff": 1e-3,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.mtp_num_layers": 1,
    "model.transformer.mtp_loss_scaling_factor": 0.1,
    "model.transformer.tensor_model_parallel_size": 1,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.calculate_per_token_loss": True,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_eps": 1e-8,
    "optimizer.clip_grad": 1.0,
    "scheduler.lr_decay_style": "cosine",
    # Bridge's constant scheduler endpoints, not its optimizer field (0.1), set the weight decay.
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "train.micro_batch_size": 1,
    "ddp.grad_reduce_in_fp32": True,
    "ddp.use_distributed_optimizer": True,
    "ddp.average_in_collective": False,
    "data.dataset.hf_dataset.dataset_name": "coderforge",
    "data.dataset.do_test": False,
    "tokenizer.tokenizer_type": "HuggingFaceTokenizer",
}
_SFT_LONG_CONTEXT = {
    **_SFT_SHARED,
    "model.seq_length": 131072,
    "model.transformer.context_parallel_size": 8,
    "model.transformer.expert_model_parallel_size": 16,
    "model.transformer.recompute_granularity": "selective",
    "model.transformer.recompute_modules": ["gdn_norm_out", "moe"],
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "ncclep",
    "model.transformer.gdn_kernel_backend": "transformer_engine",
    "model.transformer.cross_entropy_fusion_impl": "te",
    "model.transformer.max_seq_length_per_sample": 131072,
    "optimizer.lr": 2e-5,
    "optimizer.min_lr": 2e-6,
    "optimizer.adam_beta2": 0.95,
    "scheduler.lr_warmup_iters": 200,
    "scheduler.lr_decay_iters": 300000,
    "train.train_iters": 500,
    "train.global_batch_size": 32,
    "validation.eval_interval": 50,
    "rng.seed": 1234,
    "data.dataset.seq_length": 131072,
    "data.dataset.hf_dataset.load_kwargs": {"revision": "060fca96cf723b2ebab3181e9e59fafd273df3cb"},
    "data.dataset.hf_validation_proportion": 0.05,
    "data.dataset.do_validation": True,
    "data.dataset.seed": 1234,
    "data.dataset.enable_offline_packing": True,
    "data.dataset.offline_packing_specs.packed_sequence_size": 131072,
    "checkpoint.load_optim": False,
    "checkpoint.load_rng": False,
    "tokenizer.tokenizer_model": "Qwen/Qwen3.5-35B-A3B",
}
_SFT_MXFP8 = {
    "model.transformer.fp8": "e4m3",
    "model.transformer.fp8_recipe": "mxfp8",
    "model.transformer.moe_single_grouped_weight": True,
    "checkpoint.load_main_params_from_ckpt": True,
}
_SFT_DYNAMIC_CP = {
    "model.transformer.dynamic_context_parallel": True,
    "model.transformer.sequence_packing_scheduler": "default_dynamic_cp",
    "model.transformer.gdn_pre_gated_delta_rule_fusion": False,
    "data.dataset.enable_global_batch_packing": True,
    "data.dataset.fold_alignment_padding": True,
    "data.dataloader.dataloader_type": "single",
}
# Convergence settings of Bridge's GB200 Qwen3.5 SFT recipes after Bridge's runtime finalization.
SFT_CONVERGENCE = {
    "sft-long-context-bf16": {
        **_SFT_LONG_CONTEXT,
        "model.transformer.fp8": None,
        "model.transformer.gdn_pre_gated_delta_rule_fusion": True,
        "validation.eval_iters": 8,
        "data.dataset.enable_global_batch_packing": False,
        "data.dataset.offline_packing_specs.pad_seq_to_mult": 16,
    },
    "sft-long-context-fp8mx": {
        **_SFT_LONG_CONTEXT,
        **_SFT_MXFP8,
        "model.transformer.gdn_pre_gated_delta_rule_fusion": True,
        "validation.eval_iters": 8,
        "data.dataset.enable_global_batch_packing": False,
        "data.dataset.offline_packing_specs.pad_seq_to_mult": 16,
    },
    "sft-long-context-fp8mx-dynamic-cp": {
        **_SFT_LONG_CONTEXT,
        **_SFT_MXFP8,
        **_SFT_DYNAMIC_CP,
        "model.transformer.max_seqlen_per_dp_cp_rank": 16384,
        "model.transformer.pad_packed_seq_alignment": "max",
        "validation.eval_iters": 2,
        "data.dataset.global_batch_packing_pad_to_multiple_of": 32,
    },
    "sft-8gpu-dynamic-cp": {
        **_SFT_SHARED,
        **_SFT_DYNAMIC_CP,
        "model.seq_length": 32768,
        "model.transformer.context_parallel_size": 4,
        "model.transformer.expert_model_parallel_size": 8,
        "model.transformer.max_seqlen_per_dp_cp_rank": 8192,
        "model.transformer.recompute_granularity": "full",
        "model.transformer.recompute_method": "uniform",
        "model.transformer.recompute_num_layers": 1,
        "model.transformer.moe_token_dispatcher_type": "alltoall",
        "model.transformer.fp8": None,
        "optimizer.lr": 5e-6,
        "optimizer.min_lr": 0.0,
        "optimizer.adam_beta2": 0.98,
        "optimizer.use_precision_aware_optimizer": True,
        "optimizer.exp_avg_dtype": torch.bfloat16,
        "optimizer.exp_avg_sq_dtype": torch.bfloat16,
        "scheduler.lr_warmup_iters": 50,
        "scheduler.lr_decay_iters": 1000,
        "train.train_iters": 1000,
        "train.global_batch_size": 64,
        "validation.eval_iters": 0,
        "rng.seed": 5678,
        "data.dataset.seq_length": 32768,
        "data.dataset.hf_dataset.load_kwargs": None,
        "data.dataset.do_validation": False,
        "data.dataset.seed": 5678,
        "data.dataset.enable_offline_packing": False,
        "data.dataset.global_batch_packing_pad_to_multiple_of": 16,
        "tokenizer.tokenizer_model": "Qwen/Qwen3.5-35B-A3B-Base",
    },
}


@pytest.fixture(autouse=True)
def offline_hf_configs(monkeypatch):
    """Serve the pinned text configs at the recipes' Hugging Face loading boundary."""

    def from_pretrained(repo, revision=None, **kwargs):
        return SimpleNamespace(
            text_config=_TEXT_CONFIGS[(repo, revision)](), tie_word_embeddings=False
        )

    monkeypatch.setattr(qwen35, "AutoConfig", SimpleNamespace(from_pretrained=from_pretrained))


@pytest.fixture(autouse=True)
def launch_size(monkeypatch):
    """Finalize against the eight GPUs the recipes are written for, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 8)


def _get(config, dotted_path):
    for name in dotted_path.split("."):
        config = getattr(config, name)
    return config


def _finalized(recipe):
    restored = PretrainConfigContainer.from_dict(recipe().to_dict())
    restored.finalize()
    return restored


@pytest.mark.parametrize("recipe", RECIPES)
def test_recipe_validates_serializes_and_finalizes(recipe, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = recipe()
    assert type(cfg.model) is Qwen35HybridModelConfig
    # Training startup binds the padded tokenizer vocabulary, as Bridge sizes it from the tokenizer.
    assert cfg.model.vocab_size is None
    # Text pretraining: the recipe runner trains with the step that the recipe names.
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    model = restored.model
    main_pattern = model.hybrid_layer_pattern.split("/")[0]
    transformer = model.transformer
    assert transformer.num_layers == len(main_pattern)
    assert transformer.max_seq_length_per_sample == restored.data.dataset.sequence_length
    # Transformer Engine CUDA graphs need the TE RNG tracker; finalization turns it on.
    assert restored.rng.te_rng_tracker and transformer.use_te_rng_tracker
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.optimizer.params_dtype is torch.bfloat16
    assert restored.ddp.overlap_param_gather == restored.optimizer.overlap_param_gather
    assert restored.ddp.use_distributed_optimizer
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("recipe", RECIPES)
def test_recipe_uses_qwen35_layers_with_qk_norms(recipe):
    # The conversion's stack spec: Qwen3.5 layer classes and per-head Q/K norms in attention.
    model = _finalized(recipe).model
    spec = model.hybrid_stack_spec
    if not isinstance(spec, ModuleSpec):
        spec = spec(model) if inspect.signature(spec).parameters else spec()
    assert spec.submodules.gdn_layer.module is Qwen35HybridAttentionLayer
    assert spec.submodules.attention_layer.module is Qwen35HybridAttentionLayer
    attention = spec.submodules.attention_layer.submodules.self_attention.submodules
    assert attention.q_layernorm is not IdentityOp
    assert attention.k_layernorm is not IdentityOp


@pytest.mark.parametrize("recipe", RECIPES)
def test_recipe_keeps_bridge_convergence_settings(recipe, request):
    expected = CONVERGENCE[request.node.callspec.id]
    restored = _finalized(recipe)
    assert {path: _get(restored, path) for path in expected} == expected


def test_deterministic_recipe_meets_determinism_contract():
    base = _finalized(qwen35_text_9b_pretrain_8gpu_gb200_bf16_config)
    cfg = _finalized(qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config)
    transformer = cfg.model.transformer
    assert transformer.deterministic_mode
    for name, value in ARG_VALUES_REQUIRED_FOR_DETERMINISM.items():
        assert getattr(transformer, name) == value
    assert transformer.moe_router_aux_loss_fusion is False
    # The recipe uses the torch Gated DeltaNet backend, as Bridge's deterministic recipe does.
    assert transformer.gdn_kernel_backend == "torch"
    assert not transformer.gdn_pre_gated_delta_rule_fusion
    assert cfg.train.micro_batch_size == 1

    changed = {"deterministic_mode", "cross_entropy_loss_fusion", "gdn_kernel_backend"}
    base_fields = base.to_dict()["model"]["transformer"]
    deterministic_fields = cfg.to_dict()["model"]["transformer"]
    assert {key for key in base_fields if base_fields[key] != deterministic_fields[key]} == changed


@pytest.mark.parametrize(
    "recipe", [*RECIPES, *(pytest.param(p.values[0], id=p.id) for p in SFT_RECIPES)]
)
def test_run_recipe_dry_run(recipe, capsys):
    from examples.bridge.recipes import run_recipe

    run_recipe.main(
        [
            "--recipe",
            f"megatron.bridge.models.qwen.qwen35.recipes.gb200.qwen35:{recipe.__name__}",
            "--dry-run",
            "train.train_iters=50",
        ]
    )
    if safe_get_rank() == 0:
        output = capsys.readouterr().out
        assert "Qwen35HybridModelConfig" in output
        assert "'train_iters': 50" in output


def _flat_dict(config_dict, prefix=""):
    flat = {}
    for key, value in config_dict.items():
        if isinstance(value, dict):
            flat.update(_flat_dict(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


@pytest.mark.parametrize("recipe, world_size", SFT_RECIPES)
def test_sft_recipe_validates_serializes_and_finalizes(recipe, world_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)
    cfg = recipe()
    assert type(cfg.model) is Qwen35HybridModelConfig
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"
    assert isinstance(cfg.data.dataset, GPTSFTDatasetConfig)
    assert isinstance(cfg.data.dataset.preprocessing, ChatSFTPreprocessingConfig)
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert restored.get_data_parallel_size() == 2
    assert restored.optimizer.params_dtype is torch.bfloat16
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("recipe, world_size", SFT_RECIPES)
def test_sft_recipe_keeps_bridge_convergence_settings(recipe, world_size, request, monkeypatch):
    monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)
    expected = SFT_CONVERGENCE[request.node.callspec.id]
    restored = _finalized(recipe)
    assert {path: _get(restored, path) for path in expected} == expected


@pytest.mark.parametrize("recipe, world_size", STATIC_LONG_CONTEXT_SFT_RECIPES)
def test_long_context_sft_recipe_feeds_one_offline_pack_per_micro_batch(
    recipe, world_size, monkeypatch
):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1; Bridge rejects anything else at config time."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)
    restored = _finalized(recipe)
    assert restored.train.micro_batch_size == 1
    assert restored.data.has_cu_seqlens()
    # Fixed-width packed rows, for which NCCL EP sizes its dispatch buffers.
    assert get_training_data_sequence_length(restored) == 131072
    assert restored.data.dataset.dataset_kwargs == {"pad_to_max_length": True}


@pytest.mark.parametrize("recipe, world_size", DYNAMIC_CP_SFT_RECIPES)
def test_dynamic_cp_sft_recipe_feeds_core_packing_scheduler(recipe, world_size, monkeypatch):
    monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)
    restored = _finalized(recipe)
    transformer = restored.model.transformer
    # One unpacked sample per micro batch; Megatron Core's scheduler packs each step's samples.
    assert restored.data.yields_unpacked_samples()
    assert transformer.variable_seq_lengths
    assert restored.train.micro_batch_size == 1
    pool = restored.get_data_parallel_size() * transformer.context_parallel_size
    assert pool == world_size
    # The longest sample fits the whole pool, and every sample is padded for its zigzag split.
    assert pool * transformer.max_seqlen_per_dp_cp_rank >= restored.model.seq_length
    assert restored.data.dataset.global_batch_packing_pad_to_multiple_of == 2 * pool
    # A bin can run on the whole pool, which splits Gated DeltaNet's heads between its ranks.
    assert transformer.linear_num_key_heads % pool == 0
    assert transformer.linear_num_value_heads % pool == 0


def test_long_context_sft_recipe_rejects_unsupported_inputs():
    recipe = qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_bf16_config
    with pytest.raises(ValueError, match="divisible by 16"):
        recipe(131080)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        recipe(262144 + 16)
    with pytest.raises(ValueError, match="Qwen3.5 MoE text"):
        recipe(
            hf_path="Qwen/Qwen3.5-9B-Base", hf_revision="68c46c4b3498877f3ef123c856ecfde50c39f404"
        )


def test_dynamic_cp_mxfp8_sft_recipe_rejects_unaligned_per_rank_lengths():
    # 131104 passes the CP8 rule (a multiple of 16), but each rank's 16388 tokens are not a
    # multiple of the 32 that MXFP8 pads to; 131072 + 256 keeps them aligned.
    recipe = qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_dynamic_cp_config
    with pytest.raises(ValueError, match="divisible by 256"):
        recipe(131104)
    assert recipe(131072 + 256).model.transformer.max_seqlen_per_dp_cp_rank == 16416


@pytest.mark.parametrize(
    "recipe, base, changed",
    [
        pytest.param(
            qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_config,
            qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_bf16_config,
            {
                "mixed_precision",
                "checkpoint.load_main_params_from_ckpt",
                "model.transformer.use_transformer_engine_op_fuser",
                "model.transformer.moe_mlp_glu_interleave_size",
                "model.transformer.moe_single_grouped_weight",
            },
            id="fp8mx",
        ),
        pytest.param(
            qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_dynamic_cp_config,
            qwen35_text_35b_a3b_sft_long_context_16gpu_gb200_fp8mx_config,
            {
                "data.dataset.enable_global_batch_packing",
                "data.dataset.fold_alignment_padding",
                "data.dataloader.dataloader_type",
                "validation.eval_iters",
                "model.transformer.dynamic_context_parallel",
                "model.transformer.max_seqlen_per_dp_cp_rank",
                "model.transformer.pad_packed_seq_alignment",
                "model.transformer.gdn_pre_gated_delta_rule_fusion",
            },
            id="fp8mx-dynamic-cp",
        ),
    ],
)
def test_long_context_sft_variant_changes_only_its_settings(recipe, base, changed):
    base_fields = _flat_dict(base().to_dict())
    fields = _flat_dict(recipe().to_dict())
    differing = {
        key.split(".")[0] if key.startswith("mixed_precision.") else key
        for key in base_fields.keys() | fields.keys()
        if base_fields.get(key) != fields.get(key)
    }
    assert differing == changed
