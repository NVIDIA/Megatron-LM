# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5 text recipes build, serialize and finalize as native MLM configs, offline."""

import importlib.util
import inspect
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig

from megatron.bridge.models.qwen.modeling_qwen35.hybrid import Qwen35HybridAttentionLayer
from megatron.bridge.models.qwen.modeling_qwen35.model_config import Qwen35HybridModelConfig
from megatron.bridge.recipes import qwen35
from megatron.bridge.recipes.qwen35 import (
    qwen35_text_9b_pretrain_8gpu_gb200_bf16_config,
    qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config,
    qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config,
)
from megatron.core._rank_utils import safe_get_rank
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.training.config import PretrainConfigContainer, container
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
_TEXT_CONFIGS = {
    ("Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404"): lambda: Qwen3_5TextConfig(
        **_COMMON_TEXT_CONFIG,
        hidden_size=4096,
        intermediate_size=12288,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
        num_hidden_layers=32,
        num_key_value_heads=4,
    ),
    (
        "Qwen/Qwen3.5-35B-A3B-Base",
        "0f0813072d2358973511097385626f21fcb6d422",
    ): lambda: Qwen3_5MoeTextConfig(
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


@pytest.fixture(autouse=True)
def offline_hf_configs(monkeypatch):
    """Serve the pinned text configs at the recipes' Hugging Face loading boundary."""

    def from_pretrained(repo, revision=None, **kwargs):
        return SimpleNamespace(text_config=_TEXT_CONFIGS[(repo, revision)]())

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


@pytest.mark.parametrize("recipe", RECIPES)
def test_run_recipe_dry_run(recipe, capsys):
    script = Path(__file__).resolve().parents[4] / "scripts" / "run_recipe.py"
    spec = importlib.util.spec_from_file_location("run_recipe", script)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.main(
        [
            "--recipe",
            f"megatron.bridge.recipes.qwen35:{recipe.__name__}",
            "--forward-step",
            "megatron.training.forward_steps.llm_step:forward_step",
            "--dry-run",
            "train.train_iters=50",
        ]
    )
    if safe_get_rank() == 0:
        output = capsys.readouterr().out
        assert "Qwen35HybridModelConfig" in output
        assert "'train_iters': 50" in output
