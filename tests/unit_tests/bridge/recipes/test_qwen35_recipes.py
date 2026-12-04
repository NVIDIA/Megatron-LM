# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5 text recipes build, serialize and finalize as native MLM configs."""

import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from megatron.bridge.models.qwen.modeling_qwen35.hybrid import Qwen35HybridAttentionLayer
from megatron.bridge.recipes.qwen35 import (
    qwen35_text_9b_pretrain_8gpu_gb200_bf16_config,
    qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config,
    qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config,
)
from megatron.core._rank_utils import safe_get_rank
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.transformer.identity_op import IdentityOp
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.determinism import ARG_VALUES_REQUIRED_FOR_DETERMINISM
from megatron.training.models.hybrid import HybridModelConfig

RECIPES = [
    pytest.param(qwen35_text_9b_pretrain_8gpu_gb200_bf16_config, id="9b"),
    pytest.param(
        qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config, id="9b-deterministic"
    ),
    pytest.param(qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config, id="35b-a3b"),
]

_SHARED = {
    "model.vocab_size": 248320,
    "model.rotary_base": 10000000,
    "model.rotary_percent": 0.25,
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
}
_DENSE_9B = {
    **_SHARED,
    "model.hybrid_layer_pattern": "G-G-G-*-" * 8 + "/*-",
    "model.transformer.num_layers": 64,
    "model.transformer.hidden_size": 4096,
    "model.transformer.ffn_hidden_size": 12288,
    "train.global_batch_size": 128,
    "ddp.grad_reduce_in_fp32": False,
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
        "train.global_batch_size": 512,
        "ddp.grad_reduce_in_fp32": True,
    },
}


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
    # scripts/run_recipe.py selects the text forward step only for this exact model type.
    assert type(cfg.model) is HybridModelConfig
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
    assert transformer.linear_attention_freq == [int(symbol == "G") for symbol in main_pattern]
    assert transformer.moe_layer_freq == [int(symbol == "E") for symbol in main_pattern]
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
    spec = _finalized(recipe).model.hybrid_stack_spec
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
    # Megatron Core accepts deterministic Gated DeltaNet only with the torch backend.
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
            "--dry-run",
            "train.train_iters=50",
        ]
    )
    if safe_get_rank() == 0:
        output = capsys.readouterr().out
        assert "megatron.training.models.hybrid.HybridModelConfig" in output
        assert "'train_iters': 50" in output
