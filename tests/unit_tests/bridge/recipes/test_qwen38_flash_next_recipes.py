# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Qwen3.8-Flash-Next recipe builds, serializes and finalizes as native MLM config, offline."""

from copy import deepcopy

import pytest
import torch
from transformers import PretrainedConfig

from megatron.bridge.conversion.checkpoint import get_hf_source_from_model_config
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import Qwen4ExpModelConfig
from megatron.bridge.models.qwen.recipes.gb200 import qwen38_flash_next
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


# Bridge's finalized values (b690617f9) for the architecture, convergence and execution settings.
EXPECTED = {
    "train.train_iters": 30,
    "train.global_batch_size": 32,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "train.manual_gc_interval": 100,
    "validation.eval_interval": 31,
    "validation.eval_iters": 0,
    "data.dataset.sequence_length": 4096,
    "data.dataset.random_seed": 1234,
    "data.dataset.split": "100,0,0",
    "data.dataloader.num_workers": 2,
    "rng.seed": 1234,
    "optimizer.optimizer": "muon",
    "optimizer.lr": 1e-4,
    "optimizer.min_lr": 1e-4,
    "optimizer.weight_decay": 0.0,
    "optimizer.clip_grad": 1.0,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.use_distributed_optimizer": False,
    "optimizer.use_layer_wise_distributed_optimizer": True,
    "optimizer.layer_wise_param_layout": "compact",
    "optimizer.use_precision_aware_optimizer": False,
    "optimizer.overlap_param_gather": False,
    "optimizer.muon_momentum": 0.95,
    "optimizer.muon_nesterov": True,
    "optimizer.muon_scale_mode": "unit_rms_norm",
    "optimizer.muon_fp32_matmul_prec": "medium",
    "optimizer.muon_num_ns_steps": 5,
    "optimizer.muon_tp_mode": "duplicated",
    "optimizer.muon_expert_tp_mode": None,
    "optimizer.muon_extra_scale_factor": 0.2,
    "optimizer.muon_scalar_optimizer": "adam",
    "optimizer.muon_split_qkv": False,
    "optimizer.muon_coefficient_type": "quintic",
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.999,
    "optimizer.adam_eps": 1e-8,
    "optimizer.main_params_dtype": torch.float32,
    "optimizer.main_grads_dtype": torch.float32,
    "optimizer.exp_avg_dtype": torch.float32,
    "optimizer.exp_avg_sq_dtype": torch.float32,
    "scheduler.lr_decay_style": "constant",
    "scheduler.lr_decay_iters": 30,
    "scheduler.lr_warmup_iters": 5,
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.start_weight_decay": 0.0,
    "scheduler.end_weight_decay": 0.0,
    "scheduler.weight_decay_incr_style": "constant",
    "scheduler.override_opt_param_scheduler": True,
    "ddp.grad_reduce_in_fp32": True,
    "ddp.overlap_grad_reduce": False,
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": False,
    "ddp.check_for_nan_in_grad": True,
    "checkpoint.save": None,
    "checkpoint.load": None,
    "checkpoint.save_interval": 0,
    "checkpoint.finetune": True,
    "checkpoint.pretrained_checkpoint": None,
    "logger.log_interval": 1,
    "logger.log_throughput": True,
    "logger.log_throughput_to_tensorboard": True,
    "logger.tensorboard_dir": None,
    "logger.tensorboard_log_interval": 1,
    "tokenizer.tokenizer_type": "HuggingFaceTokenizer",
    "tokenizer.tokenizer_model": HF_ID,
    "model.seq_length": 4096,
    "model.vocab_size": 248320,
    "model.share_embeddings_and_output_weights": False,
    "model.hf_model_text_only": True,
    "model.transformer.num_layers": 48,
    "model.transformer.hidden_size": 2560,
    "model.transformer.num_moe_experts": 512,
    "model.transformer.moe_router_topk": 10,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.autocast_dtype": torch.bfloat16,
    "model.transformer.ple_layer_ids": [2],
    "model.transformer.ple_freeze_ngram_embeddings": True,
    "model.transformer.ple_embedding_sharding": "ep",
    "model.transformer.tensor_model_parallel_size": 2,
    "model.transformer.sequence_parallel": True,
    "model.transformer.expert_model_parallel_size": 32,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.pipeline_model_parallel_size": 1,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.gradient_accumulation_fusion": True,
    "model.transformer.bias_activation_fusion": True,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "hybridep",
    "model.transformer.moe_permute_fusion": True,
    "model.transformer.moe_permute_fusion_into_hybridep": True,
    "model.transformer.moe_router_fusion": True,
    "model.transformer.moe_shared_expert_overlap": False,
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.moe_router_load_balancing_type": "global_aux_loss",
    "model.transformer.moe_aux_loss_coeff": 0.0,
    "model.transformer.moe_router_force_load_balancing": False,
    "model.transformer.hidden_dropout": 0.0,
    "model.transformer.attention_dropout": 0.0,
    "model.transformer.calculate_per_token_loss": True,
    "model.transformer.cross_entropy_loss_fusion": False,
    "model.transformer.recompute_granularity": None,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.fp8": None,
}


def _value(cfg, dotted):
    value = cfg
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


def test_finalized_recipe_matches_bridge(launch_size):
    cfg = _recipe()
    cfg.finalize()
    actual = {key: _value(cfg, key) for key in EXPECTED}
    assert actual == EXPECTED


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
