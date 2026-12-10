# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The K-EXAONE 2.0 recipe builds, serializes and finalizes as a native MLM config, offline."""

from copy import deepcopy

import pytest
import torch
from transformers import ExaoneMoeConfig

from megatron.bridge.models.exaone.exaone_moe.exaone_moe_config import ExaoneMoeModelConfig
from megatron.bridge.models.exaone.recipes.h100 import exaone_moe
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer, container

HF_ID = "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B"
RECIPE = "exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config"
WORLD_SIZE = 512
TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"
NUM_LAYERS = 78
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
    """Finalize against the 512 GPUs the recipe is written for, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: WORLD_SIZE)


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


# Bridge's finalized values (b690617f9) for the architecture, convergence and execution settings.
EXPECTED = {
    "train.train_iters": 300000,
    "train.global_batch_size": 32,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "train.manual_gc_interval": 100,
    "validation.eval_interval": 500,
    "validation.eval_iters": 32,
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
    "optimizer.lr": 3e-4,
    "optimizer.min_lr": 3e-5,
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
    "scheduler.lr_decay_iters": 300000,
    "scheduler.lr_warmup_iters": 500,
    "scheduler.lr_warmup_init": 0.0,
    # Bridge applies 0.033 at every step through its constant scheduler weight decay.
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.use_distributed_optimizer": True,
    "ddp.grad_reduce_in_fp32": True,
    "ddp.overlap_grad_reduce": True,
    "ddp.overlap_param_gather": True,
    "ddp.average_in_collective": True,
    "ddp.check_for_nan_in_grad": True,
    "ddp.data_parallel_sharding_strategy": "optim_grads_params",
    "model.seq_length": 4096,
    "model.make_vocab_size_divisible_by": 128,
    "model.share_embeddings_and_output_weights": False,
    "model.position_embedding_type": "rope",
    "model.rotary_base": 1000000,
    "model.transformer.num_layers": NUM_LAYERS,
    "model.transformer.hidden_size": 6144,
    "model.transformer.ffn_hidden_size": 18432,
    "model.transformer.num_attention_heads": 64,
    "model.transformer.num_query_groups": 8,
    "model.transformer.kv_channels": 128,
    "model.transformer.num_moe_experts": 256,
    "model.transformer.moe_router_topk": 8,
    "model.transformer.moe_ffn_hidden_size": 2048,
    "model.transformer.moe_shared_expert_intermediate_size": 2048,
    "model.transformer.moe_router_score_function": "sigmoid",
    "model.transformer.moe_router_topk_scaling_factor": 2.5,
    "model.transformer.moe_router_load_balancing_type": "none",
    "model.transformer.moe_aux_loss_coeff": 0.0,
    "model.transformer.moe_z_loss_coeff": 1e-3,
    "model.transformer.moe_router_enable_expert_bias": True,
    "model.transformer.moe_router_bias_update_rate": 1e-3,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.mtp_num_layers": 4,
    "model.transformer.mtp_use_repeated_layer": True,
    "model.transformer.mtp_loss_scaling_factor": 0.05,
    "model.transformer.mtp_layer_types": ["sliding_attention"],
    "model.transformer.mtp_sliding_windows": [128],
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.tensor_model_parallel_size": 4,
    "model.transformer.pipeline_model_parallel_size": 16,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.expert_model_parallel_size": 32,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.sequence_parallel": True,
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "deepep",
    "model.transformer.moe_flex_dispatcher_num_sms": 16,
    "model.transformer.moe_shared_expert_overlap": False,
    "model.transformer.moe_permute_fusion": True,
    "model.transformer.moe_router_fusion": False,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "te",
    "model.transformer.recompute_granularity": "full",
    "model.transformer.recompute_method": "uniform",
    "model.transformer.recompute_num_layers": 1,
    "model.transformer.attention_backend": AttnBackend.auto,
    "model.transformer.transformer_impl": "transformer_engine",
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.deallocate_pipeline_outputs": True,
    "model.transformer.overlap_p2p_comm": False,
    "model.transformer.batch_p2p_comm": True,
    "model.transformer.gradient_accumulation_fusion": False,
    "model.transformer.use_te_activation_func": False,
    "model.transformer.init_method_std": 0.02,
    "model.transformer.attention_dropout": 0.0,
    "model.transformer.hidden_dropout": 0.0,
    "model.transformer.fp8": None,
}


def _value(cfg, dotted):
    value = cfg
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


def test_finalized_recipe_matches_bridge(launch_size):
    cfg = exaone_moe.exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config()
    cfg.finalize()
    actual = {key: _value(cfg, key) for key in EXPECTED}
    assert actual == EXPECTED
    # The distributed optimizer keeps FP32 main parameters, gradients and Adam states.
    assert not cfg.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8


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


def test_pipeline_layout_puts_mtp_and_loss_on_the_last_stage(launch_size):
    cfg = exaone_moe.exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config()
    cfg.finalize()
    # Bridge's balanced split of the 78 decoder layers and the 4 MTP steps over 16 stages.
    assert cfg.model.transformer.pipeline_model_parallel_layout.input_data == (
        [["embedding"] + ["decoder"] * 6]
        + [["decoder"] * 5] * 14
        + [["decoder"] * 2 + ["mtp"] * 4 + ["loss"]]
    )


@pytest.mark.parametrize("rank", [0, 1])
def test_runner_dry_run_validates_recipe(rank, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    run_recipe.main(["--recipe", f"{exaone_moe.__name__}:{RECIPE}", "--dry-run"])
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


def test_runner_trains_with_the_text_step():
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import llm_step

    cfg = exaone_moe.exaone_moe_2_0_750b_a37_pretrain_512gpu_h100_bf16_config()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is llm_step.forward_step
