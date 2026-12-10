# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Beam recipes build, serialize and finalize as native MLM configs, offline."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import BeamConfig

from megatron.bridge.models.beam.beam_config import BeamModelConfig
from megatron.bridge.models.beam.recipes.gb200 import beam as gb200_beam
from megatron.bridge.models.beam.recipes.h200 import beam as h200_beam
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.transformer.enums import CudaGraphModule
from megatron.training import vocab_utils
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container

HF_ID = "reflection/Beam-1.0-501B-A23B"
HF_REVISION = "06641076793dad51b8907f7eb2a14f4e08fd3ec8"  # pragma: allowlist secret
# The config.json of that revision, byte for byte.
HF_CONFIG = Path(__file__).parents[1] / "beam" / "fixtures" / "config.json"
TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"

GB200 = (gb200_beam, "beam_pretrain_64gpu_gb200_bf16_config", 64)
H200 = (h200_beam, "beam_pretrain_128gpu_h200_bf16_config", 128)
RECIPES = [pytest.param(*GB200, id="gb200"), pytest.param(*H200, id="h200")]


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


@pytest.mark.parametrize("module,name,world_size", RECIPES)
def test_recipe_reads_the_pinned_hub_config(module, name, world_size, hf_config_reads):
    cfg = getattr(module, name)()
    # Like Bridge, the model config comes from the pinned revision of the released checkpoint.
    assert hf_config_reads == [(HF_ID, HF_REVISION)]
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID
    assert cfg.model.vocab_size is None


@pytest.mark.parametrize(
    "module,name,world_size,rows",
    [pytest.param(*GB200, 152064, id="gb200"), pytest.param(*H200, 151808, id="h200")],
)
def test_vocabulary_is_the_tokenizers_as_in_bridge(
    module, name, world_size, rows, launch_size, monkeypatch
):
    """As in Bridge: the tokenizer's 151,681 tokens padded for TP, not the checkpoint's 151,936."""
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


# Bridge's finalized values (b690617f9) for the architecture, convergence and execution settings.
COMMON_EXPECTED = {
    "train.train_iters": 300000,
    "train.global_batch_size": 256,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "validation.eval_interval": 500,
    "validation.eval_iters": 32,
    "data.dataset.sequence_length": 4096,
    "data.dataset.random_seed": 1234,
    "data.dataset.split": "9999,8,2",
    "data.dataloader.num_workers": 8,
    "rng.seed": 1234,
    "optimizer.optimizer": "adam",
    "optimizer.lr": 1e-4,
    "optimizer.min_lr": 1e-5,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-8,
    "optimizer.clip_grad": 1.0,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.main_params_dtype": torch.float32,
    "optimizer.overlap_param_gather": True,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_decay_iters": 300000,
    "scheduler.lr_warmup_iters": 500,
    "scheduler.lr_warmup_init": 0.0,
    # Bridge's scheduler holds weight decay at 0.033 although its optimizer field says 0.1.
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.use_distributed_optimizer": True,
    "ddp.overlap_grad_reduce": True,
    "ddp.overlap_param_gather": True,
    "ddp.average_in_collective": True,
    "ddp.check_for_nan_in_grad": True,
    "ddp.data_parallel_sharding_strategy": "optim_grads_params",
    "rerun_state_machine.check_for_nan_in_loss": True,
    "model.seq_length": 4096,
    "model.share_embeddings_and_output_weights": False,
    "model.position_embedding_type": "rope",
    "model.rotary_base": 10000,
    "model.hybrid_layer_pattern": "*-" * 3 + "*E" * 49,
    "model.transformer.num_layers": 104,
    "model.transformer.hidden_size": 5120,
    "model.transformer.ffn_hidden_size": 20480,
    "model.transformer.num_attention_heads": 48,
    "model.transformer.num_query_groups": 8,
    "model.transformer.kv_channels": 128,
    "model.transformer.normalization": "RMSNorm",
    "model.transformer.layernorm_epsilon": 1e-6,
    "model.transformer.qk_layernorm": True,
    "model.transformer.window_size": (511, 0),
    "model.transformer.ssmax": True,
    "model.transformer.attention_output_gate": True,
    "model.transformer.attention_output_gate_bias": True,
    "model.transformer.post_self_attn_layernorm": True,
    "model.transformer.post_mlp_layernorm": True,
    "model.transformer.depth_scaled_residual": True,
    "model.transformer.final_logit_softcapping": 30.0,
    "model.transformer.hidden_dropout": 0.0,
    "model.transformer.attention_dropout": 0.0,
    "model.transformer.num_moe_experts": 256,
    "model.transformer.moe_ffn_hidden_size": 2560,
    "model.transformer.moe_router_topk": 8,
    "model.transformer.moe_router_num_groups": 8,
    "model.transformer.moe_router_group_topk": 4,
    "model.transformer.moe_router_topk_scaling_factor": 2.5,
    "model.transformer.moe_router_score_function": "sigmoid",
    "model.transformer.moe_router_enable_expert_bias": True,
    "model.transformer.moe_router_bias_update_rate": 0.0,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.moe_router_fp32_params": True,
    "model.transformer.moe_router_load_balancing_type": "none",
    "model.transformer.moe_aux_loss_coeff": 0.0,
    "model.transformer.moe_router_aux_loss_fusion": False,
    "model.transformer.moe_router_force_load_balancing": False,
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_permute_fusion": True,
    "model.transformer.bias_activation_fusion": False,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.pipeline_model_parallel_size": 1,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.cp_comm_type": "a2a",
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.sequence_parallel": True,
    "model.transformer.overlap_moe_expert_parallel_comm": False,
    "model.transformer.tp_comm_overlap": False,
    "model.transformer.gradient_accumulation_fusion": True,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "native",
    "model.transformer.cuda_graph_warmup_steps": 3,
    "model.transformer.fp8": None,
}

GB200_EXPECTED = {
    **COMMON_EXPECTED,
    "train.manual_gc_interval": 10,
    "rng.te_rng_tracker": True,
    "optimizer.use_precision_aware_optimizer": False,
    "optimizer.main_grads_dtype": torch.float32,
    "optimizer.exp_avg_dtype": torch.float32,
    "optimizer.exp_avg_sq_dtype": torch.float32,
    "ddp.grad_reduce_in_fp32": True,
    "ddp.check_for_large_grads": True,
    "ddp.bucket_size": 128 * 1024 * 1024,
    "model.transformer.tensor_model_parallel_size": 4,
    "model.transformer.expert_model_parallel_size": 64,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "hybridep",
    "model.transformer.moe_flex_dispatcher_num_sms": 32,
    "model.transformer.moe_hybridep_num_sms_preprocessing": 32,
    "model.transformer.recompute_granularity": "selective",
    "model.transformer.recompute_modules": ["moe_act"],
    "model.transformer.recompute_method": None,
    "model.transformer.recompute_num_layers": None,
    "model.transformer.cuda_graph_impl": "transformer_engine",
    "model.transformer.cuda_graph_modules": [CudaGraphModule.attn, CudaGraphModule.moe_router],
    "model.transformer.use_te_rng_tracker": True,
}

H200_EXPECTED = {
    **COMMON_EXPECTED,
    "train.manual_gc_interval": 100,
    "rng.te_rng_tracker": False,
    "optimizer.use_precision_aware_optimizer": True,
    "optimizer.main_grads_dtype": torch.bfloat16,
    "optimizer.exp_avg_dtype": torch.bfloat16,
    "optimizer.exp_avg_sq_dtype": torch.bfloat16,
    "ddp.check_for_large_grads": False,
    "ddp.bucket_size": None,
    "model.transformer.tensor_model_parallel_size": 2,
    "model.transformer.expert_model_parallel_size": 128,
    "model.transformer.moe_token_dispatcher_type": "alltoall",
    "model.transformer.recompute_granularity": "full",
    "model.transformer.recompute_method": "uniform",
    "model.transformer.recompute_num_layers": 1,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.use_te_rng_tracker": False,
}

# Bridge reduces the H200 recipe's gradients in BF16. On Megatron-LM main the precision-aware
# optimizer's gradient norm fails on Beam's mixed BF16/FP32 gradients (fix in #10375), so the
# native recipe reduces them in FP32.
H200_DIFFERENCES_FROM_BRIDGE = {"ddp.grad_reduce_in_fp32": True}


def _value(cfg, dotted):
    value = cfg
    for part in dotted.split("."):
        value = getattr(value, part)
    return tuple(value) if dotted.endswith("window_size") else value


@pytest.mark.parametrize(
    "module,name,world_size,expected,differences,data_parallel",
    [
        pytest.param(*GB200, GB200_EXPECTED, {}, 16, id="gb200"),
        pytest.param(*H200, H200_EXPECTED, H200_DIFFERENCES_FROM_BRIDGE, 64, id="h200"),
    ],
)
def test_finalized_recipe_matches_bridge(
    module, name, world_size, expected, differences, data_parallel, launch_size
):
    """Bridge's values, apart from the recorded differences."""
    launch_size(world_size)
    cfg = getattr(module, name)()
    cfg.finalize()
    assert {key: _value(cfg, key) for key in expected} == expected
    assert {key: _value(cfg, key) for key in differences} == differences
    assert cfg.get_data_parallel_size() == data_parallel


@pytest.mark.parametrize(
    "module,name,world_size,fused_adam_masters",
    [pytest.param(*GB200, False, id="gb200"), pytest.param(*H200, True, id="h200")],
)
def test_optimizer_master_weights(module, name, world_size, fused_adam_masters, launch_size):
    """With FP8 off, the precision-aware optimizer's FP32 master weights live in TE FusedAdam.

    That is Bridge's path with mixed_precision.fp8_recipe=delayed; Bridge's default recipe keeps
    them in the distributed optimizer instead.
    """
    launch_size(world_size)
    cfg = getattr(module, name)()
    cfg.finalize()
    assert cfg.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8 == fused_adam_masters


@pytest.mark.parametrize("module,name,world_size", RECIPES)
def test_runner_dry_run_validates_recipe(module, name, world_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    run_recipe.main(["--recipe", f"{module.__name__}:{name}", "--dry-run"])
    assert "Recipe config (not finalized)" in capsys.readouterr().out


@pytest.mark.parametrize("module,name,world_size", RECIPES)
def test_runner_trains_with_the_text_step(module, name, world_size):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import llm_step

    cfg = getattr(module, name)()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is llm_step.forward_step
