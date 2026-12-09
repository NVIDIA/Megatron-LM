# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Kimi K3 recipe builds, serializes and finalizes as a native MLM config, offline."""

from copy import deepcopy

import pytest
import torch
from transformers import PretrainedConfig

from megatron.bridge.models.kimi.kimi_k3.kimi_k3_config import KimiK3ModelConfig
from megatron.bridge.models.kimi.recipes.gb300 import kimi_k3
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer, container

HF_ID = "moonshotai/Kimi-K3"
RECIPE = "kimi_k3_pretrain_512gpu_gb300_bf16_config"
WORLD_SIZE = 512
TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"
# Kimi K3 places full (MLA) attention on every fourth block and on the last one; the other 69 of
# its 93 blocks use Kimi Delta Attention.
KDA_LAYERS = [layer for layer in range(1, 94) if layer % 4 and layer != 93]


def _kimi_k3_hf_config():
    """The fields of moonshotai/Kimi-K3's Hugging Face config that the conversion reads."""
    text_config = PretrainedConfig(
        architectures=["KimiLinearForCausalLM"],
        vocab_size=163840,
        hidden_size=7168,
        intermediate_size=33792,
        moe_intermediate_size=3072,
        routed_expert_hidden_size=3584,
        num_hidden_layers=93,
        num_attention_heads=96,
        num_key_value_heads=96,
        head_dim=74,
        hidden_act="situ",
        rms_norm_eps=1e-5,
        initializer_range=0.02,
        max_position_embeddings=1048576,
        rope_theta=10000.0,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        num_experts=896,
        num_experts_per_token=16,
        num_shared_experts=2,
        num_expert_group=1,
        topk_group=1,
        use_grouped_topk=True,
        moe_layer_freq=1,
        first_k_dense_replace=1,
        moe_router_activation_func="sigmoid",
        routed_scaling_factor=1.0,
        num_nextn_predict_layers=0,
        attn_res_block_size=12,
        linear_attn_config={
            "kda_layers": KDA_LAYERS,
            "full_attn_layers": [layer for layer in range(1, 94) if layer not in KDA_LAYERS],
            "head_dim": 128,
            "num_heads": 96,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
        },
        tie_word_embeddings=False,
        dtype="bfloat16",
    )
    return PretrainedConfig(
        architectures=["KimiK3ForConditionalGeneration"],
        text_config=text_config,
        tie_word_embeddings=False,
        dtype="bfloat16",
    )


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the Hugging Face config locally and record each read's path and options."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("trust_remote_code"), kwargs.get("revision")))
        return _kimi_k3_hf_config()

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    monkeypatch.delenv("KIMI_K3_HF_PATH", raising=False)
    return reads


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the 512 GPUs the recipe is written for, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: WORLD_SIZE)


def _stage_blocks(pattern):
    """Kimi K3 blocks (attention + feed-forward layer pairs) per pipeline stage."""
    return [len(stage) // 2 for stage in pattern.split("|")]


def test_recipe_validates_serializes_and_finalizes(launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = kimi_k3.kimi_k3_pretrain_512gpu_gb300_bf16_config()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is KimiK3ModelConfig
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert kimi_k3.kimi_k3_pretrain_512gpu_gb300_bf16_config().to_dict() == before

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.get_data_parallel_size() == 32
    model = restored.model.transformer
    assert model.max_seq_length_per_sample == restored.data.dataset.sequence_length == 8192
    assert restored.model.seq_length == 8192
    assert not (tmp_path / "megatron_experiments").exists()


def test_recipe_reads_hub_config_with_remote_code(hf_config_reads):
    cfg = kimi_k3.kimi_k3_pretrain_512gpu_gb300_bf16_config()
    # Like Bridge, the recipe reads the repository's default revision with its remote code.
    assert hf_config_reads == [(HF_ID, True, None)]
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID
    assert cfg.tokenizer.vocab_file is None
    assert cfg.tokenizer.trust_remote_code


def test_local_snapshot_supplies_config_and_tokenizer(hf_config_reads, tmp_path, monkeypatch):
    monkeypatch.setenv("KIMI_K3_HF_PATH", str(tmp_path))
    cfg = kimi_k3.kimi_k3_pretrain_512gpu_gb300_bf16_config()
    assert hf_config_reads == [(str(tmp_path), True, None)]
    assert cfg.tokenizer.tokenizer_model == str(tmp_path)
    assert cfg.tokenizer.vocab_file == str(tmp_path / "tiktoken.model")
    assert cfg.tokenizer.trust_remote_code


# Bridge's finalized values (d88be3081) for the architecture, convergence and execution settings.
EXPECTED = {
    "train.train_iters": 10000,
    "train.global_batch_size": 128,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "train.manual_gc_interval": 10,
    "validation.eval_interval": 500,
    "validation.eval_iters": 32,
    "data.dataset.sequence_length": 8192,
    "data.dataset.random_seed": 1234,
    "data.dataset.split": "9999,8,2",
    "data.dataset.create_attention_mask": False,
    "data.dataset.reset_attention_mask": False,
    "data.dataset.reset_position_ids": False,
    "data.dataset.eod_mask_loss": False,
    "data.dataloader.num_workers": 2,
    "rng.seed": 1234,
    "optimizer.optimizer": "adam",
    "optimizer.lr": 1e-5,
    "optimizer.min_lr": 0.0,
    "optimizer.weight_decay": 0.1,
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
    "scheduler.lr_decay_iters": 10000,
    "scheduler.lr_warmup_iters": 100,
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.start_weight_decay": 0.1,
    "scheduler.end_weight_decay": 0.1,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.use_distributed_optimizer": True,
    "ddp.grad_reduce_in_fp32": True,
    "ddp.overlap_grad_reduce": False,
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": False,
    "ddp.check_for_nan_in_grad": True,
    "dist.distributed_timeout_minutes": 60,
    "logger.log_interval": 1,
    "logger.log_memory_interval": 1,
    "logger.log_throughput": True,
    "logger.log_device_memory_used": True,
    "model.seq_length": 8192,
    "model.vocab_size": 163840,
    "model.should_pad_vocab": False,
    "model.share_embeddings_and_output_weights": False,
    "model.position_embedding_type": "none",
    "model.pipeline_block_counts": None,
    "model.transformer.num_layers": 186,
    "model.transformer.hidden_size": 7168,
    "model.transformer.num_moe_experts": 896,
    "model.transformer.moe_router_topk": 16,
    "model.transformer.moe_ffn_hidden_size": 3072,
    "model.transformer.moe_latent_size": 3584,
    "model.transformer.kimi_attn_res_block_size": 12,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.tensor_model_parallel_size": 4,
    "model.transformer.pipeline_model_parallel_size": 4,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.expert_model_parallel_size": 128,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.sequence_parallel": True,
    "model.transformer.variable_seq_lengths": True,
    "model.transformer.overlap_moe_expert_parallel_comm": False,
    "model.transformer.gradient_accumulation_fusion": True,
    "model.transformer.attention_backend": AttnBackend.fused,
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "hybridep",
    "model.transformer.moe_flex_dispatcher_num_sms": 32,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.moe_aux_loss_coeff": 0.0,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "native",
    "model.transformer.recompute_granularity": "full",
    "model.transformer.recompute_method": "uniform",
    "model.transformer.recompute_num_layers": 2,
    "model.transformer.deallocate_pipeline_outputs": False,
    "model.transformer.overlap_p2p_comm": False,
    "model.transformer.batch_p2p_comm": True,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.fp8": None,
}


def _value(cfg, dotted):
    value = cfg
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


def test_finalized_recipe_matches_bridge(launch_size):
    cfg = kimi_k3.kimi_k3_pretrain_512gpu_gb300_bf16_config()
    cfg.finalize()
    actual = {key: _value(cfg, key) for key in EXPECTED}
    assert actual == EXPECTED
    assert not cfg.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8


def test_finalize_splits_whole_blocks_over_pipeline_stages(launch_size):
    cfg = kimi_k3.kimi_k3_pretrain_512gpu_gb300_bf16_config()
    pattern = cfg.model.hybrid_layer_pattern
    assert "|" not in pattern and len(pattern) == 2 * 93
    cfg.finalize()
    # As in Bridge: complete blocks, balanced over the four stages, in order.
    assert _stage_blocks(cfg.model.hybrid_layer_pattern) == [24, 23, 23, 23]
    assert cfg.model.hybrid_layer_pattern.replace("|", "") == pattern

    chosen = kimi_k3.kimi_k3_pretrain_512gpu_gb300_bf16_config()
    chosen.model.pipeline_block_counts = (30, 21, 21, 21)
    chosen.finalize()
    assert _stage_blocks(chosen.model.hybrid_layer_pattern) == [30, 21, 21, 21]


def test_shorter_run_keeps_the_decay_horizon(launch_size):
    cfg = kimi_k3.kimi_k3_pretrain_512gpu_gb300_bf16_config()
    cfg.train.train_iters = 50
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 10000


@pytest.mark.parametrize("rank", [0, 1])
def test_runner_dry_run_validates_recipe(rank, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    # The module docstring's launch line names the text forward step explicitly.
    run_recipe.main(
        [
            "--recipe",
            f"{kimi_k3.__name__}:{RECIPE}",
            "--forward-step",
            TEXT_FORWARD_STEP,
            "--dry-run",
        ]
    )
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


def test_runner_selects_the_text_step():
    from examples.bridge.recipes import run_recipe

    cfg = kimi_k3.kimi_k3_pretrain_512gpu_gb300_bf16_config()
    assert run_recipe._default_forward_step(cfg.model) == TEXT_FORWARD_STEP
