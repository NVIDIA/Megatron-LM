# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Llama H100 pretraining, SFT and PEFT recipes build, serialize and finalize as native MLM
configs."""

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.models.llama.recipes.h100 import llama
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.models.gpt import GPTModelConfig
from megatron.training.peft import LoRAConfig

# Recipe name, launch size, sequence length, (TP, PP, VPP, CP), data-parallel size.
RECIPES = {
    "llama32_1b_pretrain_1gpu_h100_bf16_config": (1, 8192, (1, 1, None, 1), 1),
    "llama32_3b_pretrain_1gpu_h100_bf16_config": (1, 8192, (1, 1, None, 1), 1),
    "llama3_8b_pretrain_16gpu_h100_bf16_16k_config": (16, 16384, (4, 2, None, 2), 1),
    "llama3_8b_pretrain_32gpu_h100_bf16_64k_config": (32, 65536, (4, 2, None, 4), 1),
    "llama3_8b_pretrain_64gpu_h100_bf16_128k_config": (64, 131072, (4, 2, None, 8), 1),
    "llama3_8b_pretrain_2gpu_h100_fp8cs_config": (2, 8192, (1, 1, None, 2), 1),
    "llama3_70b_pretrain_32gpu_h100_bf16_config": (32, 8192, (4, 4, 5, 2), 1),
    "llama3_70b_pretrain_32gpu_h100_bf16_deterministic_config": (32, 8192, (4, 4, 5, 2), 1),
    "llama3_70b_pretrain_32gpu_h100_bf16_16k_config": (32, 16384, (8, 2, None, 2), 1),
    "llama3_70b_pretrain_256gpu_h100_bf16_64k_config": (256, 65536, (8, 4, None, 8), 1),
    "llama31_8b_pretrain_2gpu_h100_bf16_config": (2, 8192, (1, 1, None, 2), 1),
    "llama31_70b_pretrain_32gpu_h100_bf16_config": (32, 131072, (4, 4, 5, 2), 1),
    "llama31_405b_pretrain_256gpu_h100_bf16_config": (256, 131072, (8, 8, 2, 4), 1),
    "llama31_405b_pretrain_256gpu_h100_bf16_deterministic_config": (256, 131072, (8, 8, 2, 4), 1),
}
# SFT recipe name -> launch size, packed row width (the recipe's sequence length).
SFT_RECIPES = {
    "llama32_1b_sft_1gpu_h100_bf16_config": (1, 4096),
    "llama32_3b_sft_1gpu_h100_bf16_config": (1, 4096),
    "llama3_8b_sft_2gpu_h100_bf16_config": (2, 4096),
    "llama31_8b_sft_2gpu_h100_bf16_config": (2, 4096),
    "llama3_70b_sft_32gpu_h100_bf16_config": (32, 4096),
    "llama31_70b_sft_32gpu_h100_bf16_config": (32, 4096),
    "llama31_405b_sft_128gpu_h100_bf16_config": (128, 2048),
}
_ALL_PROJECTIONS = ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
# PEFT recipe name -> launch size, packed row width, (TP, PP, VPP), LoRA (targets, rank, alpha).
PEFT_RECIPES = {
    "llama32_1b_peft_1gpu_h100_bf16_config": (1, 4096, (1, 1, None), (_ALL_PROJECTIONS, 32, 32)),
    "llama32_3b_peft_1gpu_h100_bf16_config": (1, 4096, (1, 1, None), (_ALL_PROJECTIONS, 32, 32)),
    "llama3_8b_peft_1gpu_h100_bf16_config": (1, 4096, (1, 1, None), (_ALL_PROJECTIONS, 8, 16)),
    "llama31_8b_peft_1gpu_h100_bf16_config": (1, 4096, (1, 1, None), (_ALL_PROJECTIONS, 8, 16)),
    "llama3_70b_peft_8gpu_h100_bf16_config": (8, 4096, (8, 1, None), (_ALL_PROJECTIONS, 16, 32)),
    "llama31_70b_peft_8gpu_h100_bf16_config": (8, 4096, (8, 1, None), (_ALL_PROJECTIONS, 16, 32)),
    "llama31_405b_peft_32gpu_h100_bf16_config": (32, 2048, (4, 8, 8), (["linear_qkv"], 16, 32)),
}
# Architecture prefix -> (layers, hidden, FFN, heads, RoPE scaling factor or None, tied embeddings).
ARCHITECTURES = {
    "llama32_1b": (16, 2048, 8192, 32, 32.0, True),
    "llama32_3b": (28, 3072, 8192, 24, 32.0, True),
    "llama3_8b": (32, 4096, 14336, 32, None, False),
    "llama31_8b": (32, 4096, 14336, 32, 8.0, False),
    "llama3_70b": (80, 8192, 28672, 64, None, False),
    "llama31_70b": (80, 8192, 28672, 64, 8.0, False),
    "llama31_405b": (126, 16384, 53248, 128, 8.0, False),
}
# Recipes with Bridge's tensor-parallel communication overlap -> userbuffers preset size.
TP_OVERLAP = {
    "llama3_70b_pretrain_32gpu_h100_bf16_config": "h8192",
    "llama3_70b_pretrain_32gpu_h100_bf16_16k_config": "h8192",
    "llama3_70b_pretrain_256gpu_h100_bf16_64k_config": "h8192",
    "llama31_70b_pretrain_32gpu_h100_bf16_config": "h8192",
    "llama31_405b_pretrain_256gpu_h100_bf16_config": "h16384",
}
DETERMINISTIC = {
    "llama3_70b_pretrain_32gpu_h100_bf16_deterministic_config": "llama3_70b_pretrain_32gpu_h100_bf16_config",
    "llama31_405b_pretrain_256gpu_h100_bf16_deterministic_config": (
        "llama31_405b_pretrain_256gpu_h100_bf16_config"
    ),
}

# The checkpoints' Hugging Face configs (values from each repository's config.json), served at
# AutoBridge's config-loading boundary so the tests stay offline.
_LLAMA = dict(
    architectures=["LlamaForCausalLM"],
    attention_bias=False,
    attention_dropout=0.0,
    bos_token_id=128000,
    eos_token_id=128001,
    hidden_act="silu",
    initializer_range=0.02,
    num_key_value_heads=8,
    rms_norm_eps=1e-5,
    rope_theta=500000.0,
    torch_dtype="bfloat16",
    vocab_size=128256,
)
_LLAMA3_ROPE = dict(
    factor=8.0,
    high_freq_factor=4.0,
    low_freq_factor=1.0,
    original_max_position_embeddings=8192,
    rope_type="llama3",
)


def _llama(hidden, ffn, layers, heads, max_positions, rope_scaling, tied, **extra):
    return dict(
        _LLAMA,
        hidden_size=hidden,
        intermediate_size=ffn,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        max_position_embeddings=max_positions,
        rope_scaling=rope_scaling,
        tie_word_embeddings=tied,
        **extra,
    )


_LLAMA32_ROPE = dict(_LLAMA3_ROPE, factor=32.0)
HF_CONFIGS = {
    "meta-llama/Llama-3.2-1B": _llama(2048, 8192, 16, 32, 131072, _LLAMA32_ROPE, True, head_dim=64),
    "meta-llama/Llama-3.2-3B": _llama(
        3072, 8192, 28, 24, 131072, _LLAMA32_ROPE, True, head_dim=128
    ),
    "meta-llama/Meta-Llama-3-8B": _llama(4096, 14336, 32, 32, 8192, None, False),
    "meta-llama/Meta-Llama-3-70B": _llama(8192, 28672, 80, 64, 8192, None, False),
    "meta-llama/Meta-Llama-3.1-8B": _llama(4096, 14336, 32, 32, 131072, _LLAMA3_ROPE, False),
    "meta-llama/Meta-Llama-3.1-70B": _llama(8192, 28672, 80, 64, 131072, _LLAMA3_ROPE, False),
    "meta-llama/Meta-Llama-3.1-405B": _llama(16384, 53248, 126, 128, 131072, _LLAMA3_ROPE, False),
}


@pytest.fixture(autouse=True)
def offline_hf_configs(monkeypatch):
    """Keep the tests offline while exercising the real Bridge config conversion."""
    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry",
        lambda path, *args, **kwargs: LlamaConfig(**HF_CONFIGS[path]),
    )


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the launch size a recipe is written for, not this test's ranks."""

    def set_size(world_size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)

    return set_size


def build(name, launch_size, finalize=True):
    launch_size({**RECIPES, **SFT_RECIPES, **PEFT_RECIPES}[name][0])
    cfg = getattr(llama, name)()
    if finalize:
        cfg.finalize()
    return cfg


@pytest.mark.parametrize("name", RECIPES)
def test_recipe_validates_serializes_and_finalizes(name, launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = build(name, launch_size, finalize=False)
    assert isinstance(cfg.model, GPTModelConfig)
    before = deepcopy(cfg.to_dict())
    assert before["forward_step"] == "megatron.training.forward_steps.llm_step:forward_step"
    cfg.validate()
    assert cfg.to_dict() == before
    assert getattr(llama, name)().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert restored.model.transformer.activation_func is F.silu
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.model.transformer.max_seq_length_per_sample == RECIPES[name][1]
    assert restored.ddp.use_distributed_optimizer
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("name", RECIPES)
def test_recipe_keeps_bridge_architecture_and_layout(name, launch_size):
    """Architecture and parallel layout match Bridge's recipe and the converted Llama model."""
    cfg = build(name, launch_size)
    model = cfg.model.transformer
    prefix = next(p for p in sorted(ARCHITECTURES, key=len, reverse=True) if name.startswith(p))
    layers, hidden, ffn, heads, rope_factor, tied = ARCHITECTURES[prefix]
    assert (model.num_layers, model.hidden_size, model.ffn_hidden_size) == (layers, hidden, ffn)
    assert (model.num_attention_heads, model.num_query_groups) == (heads, 8)
    assert model.kv_channels == hidden // heads
    assert model.normalization == "RMSNorm" and model.layernorm_epsilon == 1e-5
    assert model.gated_linear_unit and model.activation_func is F.silu
    assert not model.add_bias_linear and (model.hidden_dropout, model.attention_dropout) == (0, 0)
    assert cfg.model.position_embedding_type == "rope" and cfg.model.rotary_base == 500000
    assert cfg.model.rope_scaling is (rope_factor is not None)
    if rope_factor is not None:
        assert cfg.model.rope_scaling_factor == rope_factor
    assert cfg.model.share_embeddings_and_output_weights is tied
    # Bridge's tokenizer-owned vocabulary: the 32000-token NullTokenizer sizes the model.
    assert cfg.model.vocab_size is None
    assert (cfg.tokenizer.tokenizer_type, cfg.tokenizer.vocab_size) == ("NullTokenizer", 32000)

    _, seq_length, (tp, pp, vpp, cp), data_parallel = RECIPES[name]
    assert (
        model.tensor_model_parallel_size,
        model.pipeline_model_parallel_size,
        model.virtual_pipeline_model_parallel_size,
        model.context_parallel_size,
    ) == (tp, pp, vpp, cp)
    assert model.sequence_parallel is (tp > 1)
    assert cfg.get_data_parallel_size() == data_parallel
    assert cfg.data.dataset.sequence_length == cfg.model.seq_length == seq_length
    if pp > 1:
        assert model.deallocate_pipeline_outputs
    is_405b = name.startswith("llama31_405b")
    assert model.account_for_embedding_in_pipeline_split is is_405b
    assert model.account_for_loss_in_pipeline_split is is_405b


@pytest.mark.parametrize("name", RECIPES)
def test_recipe_keeps_bridge_convergence_settings(name, launch_size):
    """Data, batch, optimizer, schedule, precision and fusions match Bridge's recipe."""
    cfg = build(name, launch_size)
    model = cfg.model.transformer
    fp8cs = name.endswith("fp8cs_config")
    assert (cfg.train.global_batch_size, cfg.train.micro_batch_size) == (768 if fp8cs else 512, 1)
    assert cfg.train.train_iters == 1168251
    assert (cfg.data.dataset.random_seed, cfg.rng.seed, cfg.data.dataset.split) == (
        1234,
        1234,
        "9999,8,2",
    )

    optimizer, scheduler = cfg.optimizer, cfg.scheduler
    assert (optimizer.optimizer, optimizer.lr, optimizer.min_lr) == (
        ("adam", 6e-4, 6e-6) if fp8cs else ("adam", 3e-4, 3e-5)
    )
    assert (optimizer.adam_beta1, optimizer.adam_beta2, optimizer.adam_eps) == (0.9, 0.95, 1e-8)
    assert optimizer.clip_grad == 1.0
    # Bridge's scheduler holds weight decay at 0.033 although its optimizer field says 0.1.
    assert scheduler.start_weight_decay == scheduler.end_weight_decay == 0.033
    assert scheduler.weight_decay_incr_style == "constant"
    assert (scheduler.lr_decay_style, scheduler.lr_warmup_iters, scheduler.lr_decay_iters) == (
        "cosine",
        2000,
        1168251,
    )

    assert model.bf16 and model.params_dtype is torch.bfloat16 and optimizer.bf16
    assert model.pipeline_dtype is torch.bfloat16
    assert optimizer.main_params_dtype is optimizer.main_grads_dtype is torch.float32
    assert optimizer.exp_avg_dtype is optimizer.exp_avg_sq_dtype is torch.float32
    assert cfg.ddp.grad_reduce_in_fp32 and cfg.ddp.average_in_collective
    assert cfg.ddp.data_parallel_sharding_strategy == "no_shard"

    assert model.gradient_accumulation_fusion and model.bias_activation_fusion
    assert model.bias_dropout_fusion and model.masked_softmax_fusion
    assert model.persist_layer_norm and model.apply_rope_fusion
    assert not model.attention_softmax_in_fp32
    assert model.cross_entropy_fusion_impl == "te"
    assert model.cross_entropy_loss_fusion is (name not in DETERMINISTIC)


@pytest.mark.parametrize("name", RECIPES)
def test_communication_overlap_matches_bridge_setup(name, launch_size):
    """TP overlap with Bridge's userbuffers presets; P2P and DP overlap as Bridge derives them."""
    cfg = build(name, launch_size)
    model = cfg.model.transformer
    preset = TP_OVERLAP.get(DETERMINISTIC.get(name, name))
    _, _, (_, pp, vpp, _), _ = RECIPES[name]
    if preset is None:
        assert not model.tp_comm_overlap and cfg.model.tp_comm_overlap_cfg is None
        assert cfg.ddp.overlap_grad_reduce and cfg.ddp.overlap_param_gather
        return
    # The deterministic variants keep the preset but turn tensor-parallel overlap off.
    assert model.tp_comm_overlap is (name not in DETERMINISTIC)
    ub = cfg.model.tp_comm_overlap_cfg
    assert set(ub) == {
        "qkv_dgrad",
        "qkv_wgrad",
        "fc1_dgrad",
        "fc1_wgrad",
        "qkv_fprop",
        "proj_dgrad",
        "fc1_fprop",
        "fc2_dgrad",
        "proj_fprop",
        "fc2_fprop",
    }
    assert ub["proj_fprop"] == {
        "method": "pipeline",
        "num_sm": 24,
        "cga_size": 2,
        "num_splits": 4,
        "set_sm_margin": True,
        "atomic_gemm": False,
        "fp8_buf": False,
    }
    assert ub["fc2_fprop"]["num_sm"] == (16 if preset == "h8192" else 8)
    assert ub["qkv_dgrad"]["num_sm"] == (4 if preset == "h8192" else 2)
    assert (model.overlap_p2p_comm, model.batch_p2p_comm) == (
        (True, False) if vpp else (False, pp > 1)
    )
    # Bridge's comm-overlap setup leaves data-parallel overlap off at data-parallel size 1.
    assert not cfg.ddp.overlap_grad_reduce and not cfg.ddp.overlap_param_gather


def test_userbuffers_presets_are_copied_per_recipe():
    cfg = llama.llama3_70b_pretrain_32gpu_h100_bf16_config()
    cfg.model.tp_comm_overlap_cfg["qkv_dgrad"]["num_sm"] = 99
    fresh = llama.llama3_70b_pretrain_32gpu_h100_bf16_config()
    assert fresh.model.tp_comm_overlap_cfg["qkv_dgrad"]["num_sm"] == 4


@pytest.mark.parametrize("name,base", DETERMINISTIC.items())
def test_deterministic_recipe_changes_only_determinism_settings(name, base):
    cfg = getattr(llama, name)()
    expected = getattr(llama, base)().to_dict()
    expected["model"]["transformer"].update(
        deterministic_mode=True, cross_entropy_loss_fusion=False, tp_comm_overlap=False
    )
    assert cfg.to_dict() == expected


def test_fp8cs_recipe_sets_bridge_fp8_current_scaling(launch_size):
    """Bridge's FP8 current-scaling 8B recipe: GBS 768, LR 6e-4 -> 6e-6, BF16 first/last layer."""
    cfg = build("llama3_8b_pretrain_2gpu_h100_fp8cs_config", launch_size)
    model = cfg.model.transformer
    assert (model.fp8, model.fp8_recipe) == ("hybrid", "tensorwise")
    assert model.first_last_layers_bf16
    assert (model.num_layers_at_start_in_bf16, model.num_layers_at_end_in_bf16) == (1, 1)
    assert cfg.ddp.fp8_param_gather and model.fp8_param  # Finalization copies the DDP setting.
    assert cfg.optimizer.fp8_recipe == "tensorwise"
    assert cfg.train.global_batch_size == 768
    assert (cfg.optimizer.lr, cfg.optimizer.min_lr) == (6e-4, 6e-6)


@pytest.mark.parametrize("name", [*RECIPES, *SFT_RECIPES, *PEFT_RECIPES])
def test_runner_dry_run_with_text_step(name, monkeypatch, capsys, tmp_path):
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    # LoRA recipes take their frozen base from the command line.
    base = [f"checkpoint.pretrained_checkpoint={tmp_path}"] if name in PEFT_RECIPES else []
    run_recipe.main(
        ["--recipe", f"megatron.bridge.models.llama.recipes.h100.llama:{name}", "--dry-run", *base]
    )
    assert "Recipe config (not finalized)" in capsys.readouterr().out


@pytest.mark.parametrize("name", SFT_RECIPES)
def test_sft_recipe_validates_serializes_and_finalizes(name, launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = build(name, launch_size, finalize=False)
    before = deepcopy(cfg.to_dict())
    assert before["forward_step"] == "megatron.training.forward_steps.llm_step:forward_step"
    cfg.validate()
    assert cfg.to_dict() == before
    assert getattr(llama, name)().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    width = SFT_RECIPES[name][1]
    # Offline packing: fixed-width rows of the recipe's sequence length that carry sequence boundaries.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == width
    assert restored.model.transformer.max_seq_length_per_sample == width
    # The bf16_mixed preset resolves at finalize.
    assert restored.model.transformer.bf16 and restored.optimizer.bf16
    assert restored.model.transformer.params_dtype is torch.bfloat16
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("name", SFT_RECIPES)
def test_offline_packed_sft_recipe_feeds_one_pack_per_micro_batch(name, launch_size):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1; Bridge rejects anything else at config time."""
    cfg = build(name, launch_size)
    assert cfg.data.dataset.enable_offline_packing
    assert cfg.train.micro_batch_size == 1


@pytest.mark.parametrize("name", PEFT_RECIPES)
def test_peft_recipe_needs_the_frozen_base(name, launch_size):
    """LoRA trains adapters on a base the user supplies; native PEFT rejects a run without it."""
    cfg = build(name, launch_size, finalize=False)
    assert cfg.checkpoint.pretrained_checkpoint is None
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()


@pytest.mark.parametrize("name", PEFT_RECIPES)
def test_peft_recipe_validates_serializes_and_finalizes(name, launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = build(name, launch_size, finalize=False)
    base = str(tmp_path / "base")
    cfg.checkpoint.pretrained_checkpoint = base
    before = deepcopy(cfg.to_dict())
    assert before["forward_step"] == "megatron.training.forward_steps.llm_step:forward_step"
    cfg.validate()
    assert cfg.to_dict() == before
    fresh = getattr(llama, name)()  # Every call builds fresh config sections.
    fresh.checkpoint.pretrained_checkpoint = base
    assert fresh.to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    # The saved run config restores the adapters: Bridge's targets, rank and alpha, with its
    # dropout-free, xavier/zero-initialized adapters in the base layer's dtype.
    peft = restored.model.peft
    assert isinstance(peft, LoRAConfig) and peft == cfg.model.peft
    width, (tp, pp, vpp), (targets, dim, alpha) = PEFT_RECIPES[name][1:]
    assert (peft.target_modules, peft.dim, peft.alpha) == (targets, dim, alpha)
    assert (peft.dropout, peft.lora_A_init_method, peft.lora_B_init_method) == (0, "xavier", "zero")
    assert peft.lora_dtype is None and not peft.sequence_parallel_input_regather
    assert restored.checkpoint.pretrained_checkpoint == base and not restored.checkpoint.finetune

    model = restored.model.transformer
    is_405b = name.startswith("llama31_405b")
    layout = (
        model.tensor_model_parallel_size,
        model.pipeline_model_parallel_size,
        model.virtual_pipeline_model_parallel_size,
    )
    assert layout == (tp, pp, vpp) and model.sequence_parallel is is_405b
    assert model.account_for_embedding_in_pipeline_split is is_405b
    assert model.account_for_loss_in_pipeline_split is is_405b
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == model.max_seq_length_per_sample == width
    # One offline pack per micro batch, as for the SFT recipes.
    assert restored.data.dataset.enable_offline_packing and restored.train.micro_batch_size == 1
    # Only the adapters train: Bridge's PEFT recipes use the replicated optimizer, and the
    # finalized DDP config follows it.
    assert not restored.optimizer.use_distributed_optimizer
    assert not restored.ddp.use_distributed_optimizer
    # bf16_mixed reduces gradients in FP32, as Bridge runs these recipes; only the 405B recipe
    # turns that off on the preset itself.
    assert restored.ddp.grad_reduce_in_fp32 is not is_405b
    assert not model.cross_entropy_loss_fusion
    assert not (tmp_path / "megatron_experiments").exists()
