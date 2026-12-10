# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DeepSeek-V4 recipes build, serialize and finalize as native MLM configs, offline."""

import functools
import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import DeepseekV4Config

from megatron.bridge.models.deepseek.deepseek_v4 import deepseek_v4_bridge
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_config import DeepSeekV4ModelConfig
from megatron.bridge.models.deepseek.recipes.gb200 import deepseek_v4 as gb200_recipes
from megatron.bridge.models.deepseek.recipes.gb300 import deepseek_v4 as gb300_recipes
from megatron.bridge.models.deepseek.recipes.h100 import deepseek_v4 as h100_recipes
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols, parse_hybrid_pattern
from megatron.core.optimizer.optimizer_config import resolve_layer_wise_distributed_optimizer
from megatron.core.quantization.quant_config import GlobMatcher, RecipeConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.vocab_utils import build_tokenizer_and_pad_vocab_size

FLASH_ID = "deepseek-ai/DeepSeek-V4-Flash"
PRO_ID = "deepseek-ai/DeepSeek-V4-Pro"
# The config.json each recipe reads; each fixture name carries the Hugging Face revision it was
# copied from.
HF_FIXTURES = {
    FLASH_ID: "deepseek_v4_flash_60d8d707_config.json",
    PRO_ID: "deepseek_v4_pro_b5968e91_config.json",
}

# (recipe name, GPUs it is written for, Hugging Face model it reads)
RECIPES = [
    ("deepseek_v4_flash_pretrain_32gpu_h100_bf16_config", 32, FLASH_ID),
    ("deepseek_v4_flash_pretrain_32gpu_h100_fp8mx_config", 32, FLASH_ID),
    ("deepseek_v4_flash_pretrain_32gpu_h100_bf16_muon_config", 32, FLASH_ID),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config", 64, FLASH_ID),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config", 64, FLASH_ID),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config", 64, FLASH_ID),
    ("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_muon_config", 64, FLASH_ID),
    ("deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config", 8, FLASH_ID),
    ("deepseek_v4_pro_pretrain_32gpu_gb300_bf16_config", 32, PRO_ID),
    ("deepseek_v4_pro_pretrain_32gpu_gb300_fp8mx_config", 32, PRO_ID),
]
RECIPE_PARAMS = [pytest.param(name, size, hf_id, id=name) for name, size, hf_id in RECIPES]
NULL_TOKENIZER_PARAMS = [param for param in RECIPE_PARAMS if "proxy" not in param.values[0]]
FP8MX = [name for name, _, _ in RECIPES if "fp8mx" in name]
MUON = [name for name, _, _ in RECIPES if "muon" in name]
# One recipe module per GPU, as in Bridge's recipes/deepseek/<gpu>/deepseek_v4.py.
RECIPE_MODULES = {"h100": h100_recipes, "gb200": gb200_recipes, "gb300": gb300_recipes}


def _recipe(name):
    """Return recipe ``name`` from the module of the GPU it is written for (``<n>gpu_<gpu>``)."""
    gpu = name.split("gpu_")[1].split("_")[0]
    return getattr(RECIPE_MODULES[gpu], name)


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the recipes' Hugging Face configs locally and record which ones a recipe reads."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append(str(path))
        # Like Bridge, the recipes read the repository's default revision. The config has no
        # auto_map, so it needs no remote code.
        assert kwargs.get("revision") is None and not kwargs.get("trust_remote_code")
        fixture = Path(__file__).parent / "fixtures" / HF_FIXTURES[str(path)]
        return DeepseekV4Config.from_dict(json.loads(fixture.read_text()))

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture(autouse=True)
def gpu(monkeypatch):
    """Answer the recipes', the converter's and finalization's GPU queries as a Hopper GPU, unless
    a test says otherwise.

    Fused DSA kernel packages belong to the training environment, not to a recipe, so the config
    check for them is skipped here.
    """
    monkeypatch.setattr(
        "megatron.core.transformer.transformer_config._validate_dsa_kernel_backend_dependencies",
        lambda backend: None,
    )

    def set_gpu(*, blackwell, fused_dsa_kernels=False):
        capability = (10, 0) if blackwell else (9, 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
        for module in (*RECIPE_MODULES.values(), deepseek_v4_bridge):
            monkeypatch.setattr(
                module, "deepseek_v4_supports_blackwell_fused_kernels", lambda: blackwell
            )
        monkeypatch.setattr(
            deepseek_v4_bridge, "deepseek_v4_supports_fused_dsa_kernels", lambda: fused_dsa_kernels
        )

    set_gpu(blackwell=False)
    return set_gpu


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the launch size a recipe is written for, not this test's ranks."""

    def set_size(world_size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)

    return set_size


def _comparable(value):
    """A serialized config with quantization recipes as mappings (RecipeConfig has no ``==``)."""
    if isinstance(value, RecipeConfig):
        return value.as_dict()
    if isinstance(value, dict):
        return {key: _comparable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_comparable(item) for item in value]
    return value


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS)
def test_recipe_validates_serializes_and_finalizes(
    name, world_size, hf_id, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = _recipe(name)
    cfg = recipe()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is DeepSeekV4ModelConfig
    # The recipe also names the step it trains with.
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"
    before = _comparable(deepcopy(cfg.to_dict()))
    cfg.validate()
    assert _comparable(cfg.to_dict()) == before
    assert _comparable(recipe().to_dict()) == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert _comparable(restored.to_dict()) == before
    restored.finalize()
    model = restored.model.transformer
    assert restored.data.dataset_type is MockGPTDataset
    assert model.max_seq_length_per_sample == restored.data.dataset.sequence_length == 4096
    assert restored.model.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


# Bridge's finalized values (965cea770) for the convergence and execution settings. Shared first,
# then what each optimizer, precision and topology adds.
_SHARED = {
    "train.micro_batch_size": 1,
    "train.train_iters": 1_000_000,
    "train.manual_gc_interval": 5,
    "validation.eval_interval": 2000,
    "validation.eval_iters": 32,
    "data.dataset.sequence_length": 4096,
    "data.dataset.random_seed": 1234,
    "data.dataset.split": "9999,8,2",
    "data.dataloader.num_workers": 8,
    "rng.seed": 1234,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.clip_grad": 1.0,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_decay_iters": 1_000_000,
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.grad_reduce_in_fp32": True,
    "ddp.overlap_grad_reduce": True,
    "model.seq_length": 4096,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.tensor_model_parallel_size": 1,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.sequence_parallel": False,
    "model.transformer.mtp_num_layers": 1,
    "model.transformer.mtp_loss_scaling_factor": 0.1,
    "model.transformer.moe_router_topk": 6,
    "model.transformer.moe_num_hash_layers": 3,
    "model.transformer.moe_aux_loss_coeff": 0.0,
    "model.transformer.moe_router_force_load_balancing": False,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_permute_fusion": True,
    "model.transformer.apply_rope_fusion": True,
    "model.transformer.attention_backend": AttnBackend.auto,
    "model.transformer.recompute_granularity": "selective",
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "te",
    "model.transformer.cuda_graph_impl": "none",
    "checkpoint.save_interval": 2000,
}
# _pretrain_common()'s Adam. Bridge's constant scheduler weight decay (0.033) overrides its
# optimizer field.
_ADAM = {
    "optimizer.optimizer": "adam",
    "optimizer.lr": 3e-4,
    "optimizer.min_lr": 3e-5,
    "optimizer.adam_eps": 1e-8,
    "optimizer.weight_decay": 0.033,
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.lr_warmup_iters": 500,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.use_precision_aware_optimizer": False,
    "ddp.overlap_param_gather": True,
    "ddp.average_in_collective": True,
    "ddp.data_parallel_sharding_strategy": "optim_grads_params",
    "ddp.bucket_size": 128 * 1024 * 1024,
}
_TUNED_ADAM = {
    **_ADAM,
    "optimizer.lr": 2.7e-4,
    "optimizer.min_lr": 2.7e-5,
    "optimizer.adam_eps": 1e-20,
    "optimizer.weight_decay": 0.1,
    "scheduler.start_weight_decay": 0.1,
    "scheduler.end_weight_decay": 0.1,
    "scheduler.lr_warmup_iters": 2000,
    "optimizer.use_precision_aware_optimizer": True,
    "optimizer.main_params_dtype": torch.float32,
    "optimizer.main_grads_dtype": torch.float32,
    "optimizer.exp_avg_dtype": torch.bfloat16,
    "optimizer.exp_avg_sq_dtype": torch.bfloat16,
}
_MUON = {
    "optimizer.optimizer": "muon",
    "optimizer.lr": 2.7e-4,
    "optimizer.min_lr": 2.7e-5,
    "optimizer.adam_eps": 1e-20,
    "optimizer.weight_decay": 0.1,
    "scheduler.start_weight_decay": 0.1,
    "scheduler.end_weight_decay": 0.1,
    "scheduler.lr_warmup_iters": 2000,
    "optimizer.use_distributed_optimizer": False,
    "optimizer.use_precision_aware_optimizer": False,
    "optimizer.muon_momentum": 0.95,
    "optimizer.muon_nesterov": True,
    "optimizer.muon_scale_mode": "unit_rms_norm",
    "optimizer.muon_fp32_matmul_prec": "highest",
    "optimizer.muon_coefficient_type": "quintic",
    "optimizer.muon_num_ns_steps": 5,
    "optimizer.muon_tp_mode": "blockwise",
    "optimizer.muon_extra_scale_factor": 0.2,
    "optimizer.muon_scalar_optimizer": "adam",
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": True,
    "ddp.data_parallel_sharding_strategy": "no_shard",
    "ddp.bucket_size": None,
}
_BF16 = {"model.transformer.fp8": None, "optimizer.fp8_recipe": None}
_MXFP8 = {
    "model.transformer.fp8": "e4m3",
    "model.transformer.fp8_recipe": "mxfp8",
    "optimizer.fp8_recipe": "mxfp8",
    "model.transformer.fp8_param": False,
    "ddp.reuse_grad_buf_for_mxfp8_param_ag": False,
    "model.transformer.moe_router_padding_for_quantization": True,
}
# Bridge's 32-GPU recipes (Flash "h100" and Pro GB300): PP4/EP8, all-to-all dispatch, unfused DSA.
_PP4_ALLTOALL = {
    "train.global_batch_size": 128,
    "model.transformer.pipeline_model_parallel_size": 4,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.expert_model_parallel_size": 8,
    "model.transformer.moe_token_dispatcher_type": "alltoall",
    "model.transformer.moe_router_fusion": False,
    "model.transformer.moe_shared_expert_overlap": True,
    "model.transformer.dsa_kernel_backend": "none",
    "model.transformer.dsa_indexer_loss_coeff": 0.0,
    "model.transformer.dsa_indexer_use_sparse_loss": False,
    "model.transformer.recompute_modules": ["moe_act", "mhc"],
    "model.transformer.fine_grained_activation_offloading": False,
    "model.transformer.offload_modules": None,
    "model.transformer.overlap_p2p_comm": False,
    "model.transformer.batch_p2p_comm": True,
}
# Bridge's 64-GPU GB200 recipes: PP8/EP8, HybridEP, fused DSA with the indexer loss, activation
# offload.
_PP8_HYBRIDEP = {
    "train.global_batch_size": 256,
    "model.transformer.pipeline_model_parallel_size": 8,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.expert_model_parallel_size": 8,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "hybridep",
    "model.transformer.moe_flex_dispatcher_num_sms": 16,
    "model.transformer.moe_router_fusion": True,
    "model.transformer.moe_shared_expert_overlap": True,
    "model.transformer.moe_pad_experts_for_cuda_graph_inference": True,
    "model.transformer.dsa_kernel_backend": "cudnn",
    "model.transformer.dsa_indexer_loss_coeff": 0.01,
    "model.transformer.dsa_indexer_use_sparse_loss": True,
    "model.transformer.recompute_modules": ["moe_act", "mla_up_proj"],
    "model.transformer.fine_grained_activation_offloading": True,
    "model.transformer.offload_modules": ["core_attn", "attn_proj"],
    "model.transformer.fine_grained_offloading_max_inflight_offloads": 2,
    "model.transformer.overlap_p2p_comm": False,
    "model.transformer.batch_p2p_comm": True,
}
_NO_INDEXER_LOSS = {
    "model.transformer.dsa_indexer_loss_coeff": 0.0,
    "model.transformer.dsa_indexer_use_sparse_loss": False,
}
EXPECTED = {
    "deepseek_v4_flash_pretrain_32gpu_h100_bf16_config": {**_ADAM, **_BF16, **_PP4_ALLTOALL},
    "deepseek_v4_flash_pretrain_32gpu_h100_fp8mx_config": {
        **_TUNED_ADAM,
        **_MXFP8,
        **_PP4_ALLTOALL,
    },
    "deepseek_v4_flash_pretrain_32gpu_h100_bf16_muon_config": {**_MUON, **_BF16, **_PP4_ALLTOALL},
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config": {**_ADAM, **_BF16, **_PP8_HYBRIDEP},
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config": {
        **_TUNED_ADAM,
        **_MXFP8,
        **_PP8_HYBRIDEP,
        **_NO_INDEXER_LOSS,
    },
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config": {
        **_TUNED_ADAM,
        **_MXFP8,
        **_PP8_HYBRIDEP,
        **_NO_INDEXER_LOSS,
        "model.transformer.pipeline_model_parallel_size": 4,
        "model.transformer.virtual_pipeline_model_parallel_size": 4,
        "model.transformer.expert_model_parallel_size": 16,
        "model.transformer.moe_flex_dispatcher_num_sms": 32,
        "model.transformer.moe_shared_expert_overlap": False,
        "model.transformer.moe_pad_experts_for_cuda_graph_inference": False,
        "model.transformer.moe_mlp_glu_interleave_size": 32,
        "model.transformer.use_transformer_engine_op_fuser": True,
        "model.transformer.recompute_modules": ["mhc", "mla_up_proj"],
        "model.transformer.fine_grained_activation_offloading": False,
        "model.transformer.offload_modules": None,
        "model.transformer.fine_grained_offloading_max_inflight_offloads": None,
        "model.transformer.cuda_graph_modules": [],
        "model.transformer.fp8_param": True,
        "ddp.reuse_grad_buf_for_mxfp8_param_ag": True,
        "ddp.average_in_collective": False,
        "model.transformer.overlap_p2p_comm": True,
        "model.transformer.batch_p2p_comm": False,
    },
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_muon_config": {**_MUON, **_BF16, **_PP8_HYBRIDEP},
    "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config": {
        **_TUNED_ADAM,
        **_BF16,
        **_PP8_HYBRIDEP,
        "train.global_batch_size": 256,
        "model.transformer.pipeline_model_parallel_size": 1,
        "model.transformer.expert_model_parallel_size": 8,
        "model.transformer.moe_flex_dispatcher_num_sms": 32,
        "model.transformer.moe_shared_expert_overlap": False,
        "model.transformer.moe_pad_experts_for_cuda_graph_inference": False,
        "model.transformer.recompute_modules": ["mhc", "mla_up_proj"],
        "model.transformer.fine_grained_activation_offloading": False,
        "model.transformer.offload_modules": None,
        "model.transformer.fine_grained_offloading_max_inflight_offloads": None,
        "model.transformer.cuda_graph_modules": [],
        "model.transformer.overlap_p2p_comm": False,
        "model.transformer.batch_p2p_comm": False,
        "ddp.average_in_collective": False,
    },
    "deepseek_v4_pro_pretrain_32gpu_gb300_bf16_config": {**_ADAM, **_BF16, **_PP4_ALLTOALL},
    "deepseek_v4_pro_pretrain_32gpu_gb300_fp8mx_config": {**_TUNED_ADAM, **_MXFP8, **_PP4_ALLTOALL},
}


def _get(cfg, dotted):
    return functools.reduce(getattr, dotted.split("."), cfg)


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS)
def test_recipe_keeps_bridge_settings(name, world_size, hf_id, launch_size):
    """Batch, data, optimizer, schedule, precision, routing and parallelism match Bridge."""
    launch_size(world_size)
    cfg = _recipe(name)()
    cfg.finalize()
    actual = {key: _get(cfg, key) for key in {**_SHARED, **EXPECTED[name]}}
    assert actual == {**_SHARED, **EXPECTED[name]}


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS)
def test_architecture_comes_from_the_hf_config(name, world_size, hf_id, hf_config_reads):
    cfg = _recipe(name)()
    assert hf_config_reads == [hf_id]
    assert cfg.model.extra_checkpoint_metadata == {"hf_model_id": hf_id}
    model = cfg.model.transformer
    if hf_id == PRO_ID:
        assert (model.hidden_size, model.num_attention_heads, model.num_moe_experts) == (
            7168,
            128,
            384,
        )
        assert model.moe_router_topk_scaling_factor == 2.5
    else:
        assert (model.hidden_size, model.num_attention_heads, model.num_moe_experts) == (
            4096,
            64,
            256,
        )
        assert model.moe_router_topk_scaling_factor == 1.5
    assert model.moe_router_score_function == "sqrtsoftplus"
    assert model.mtp_hybrid_override_pattern == "WE"
    # One entry per hybrid layer of the main decoder and the MTP depth (attention, then MoE).
    assert len(model.csa_compress_ratios) == model.num_layers + 2


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS)
def test_pipeline_segments_keep_attention_and_moe_pairs(name, world_size, hf_id, launch_size):
    launch_size(world_size)
    cfg = _recipe(name)()
    cfg.finalize()
    model = cfg.model.transformer
    main_pattern, _, mtp_pattern = cfg.model.hybrid_layer_pattern.partition(Symbols.MTP_SEPARATOR)
    assert mtp_pattern == "WE"
    assert parse_hybrid_pattern(cfg.model.hybrid_layer_pattern).mtp_num_depths == 1
    segments = main_pattern.split(Symbols.PIPE)
    stages = model.pipeline_model_parallel_size * (model.virtual_pipeline_model_parallel_size or 1)
    assert len(segments) == stages
    assert all(len(segment) % 2 == 0 and set(segment[1::2]) == {"E"} for segment in segments)
    blocks = sum(len(segment) for segment in segments) // 2
    # DeepSeek-V4-Flash has 43 blocks, Pro 61; the proxy keeps six.
    assert blocks == (6 if "proxy" in name else {FLASH_ID: 43, PRO_ID: 61}[hf_id])
    assert model.num_layers == 2 * blocks
    # Hash-routed MoE layers read token IDs, which only the embedding stage holds.
    assert len(segments[0]) // 2 >= model.moe_num_hash_layers
    if stages == 1:
        assert model.pipeline_model_parallel_layout is None
    else:
        layout = model.pipeline_model_parallel_layout.input_data
        assert layout[0][0] == "embedding" and layout[-1][-2:] == ["mtp", "loss"]
        assert [stage.count("decoder") for stage in layout] == [len(s) for s in segments]


def test_proxy_keeps_the_first_six_blocks_and_mtp(launch_size):
    launch_size(8)
    cfg = gb200_recipes.deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config()
    cfg.finalize()
    model = cfg.model.transformer
    assert cfg.model.hybrid_layer_pattern == "WEWECEHECEHE/WE"
    assert model.num_layers == 12
    assert model.csa_compress_ratios == [0, 0, 0, 0, 4, 0, 128, 0, 4, 0, 128, 0, 0, 0]
    # Hash routing looks experts up by token ID, so the proxy keeps the DeepSeek-V4 tokenizer and
    # vocabulary.
    assert (cfg.tokenizer.tokenizer_type, cfg.tokenizer.tokenizer_model) == (
        "HuggingFaceTokenizer",
        FLASH_ID,
    )
    assert cfg.model.vocab_size == 129280


@pytest.mark.parametrize("blackwell", [False, True], ids=["hopper", "blackwell"])
@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS)
def test_fused_kernels_follow_the_gpu(name, world_size, hf_id, blackwell, gpu):
    """As in Bridge, fused mHC is on only when built on Blackwell; recipes fix their DSA backend."""
    gpu(blackwell=blackwell, fused_dsa_kernels=blackwell)
    model = _recipe(name)().model.transformer
    assert model.use_fused_mhc is blackwell
    assert model.mhc_norm_eps_inside_sqrt is not blackwell  # Fused mHC adds eps outside the sqrt.
    assert model.dsa_kernel_backend == ("cudnn" if "gb200" in name else "none")


@pytest.mark.parametrize("name,world_size,hf_id", NULL_TOKENIZER_PARAMS)
def test_mock_vocabulary_is_the_model_vocabulary(name, world_size, hf_id, launch_size):
    """As in Bridge, a NullTokenizer the size of DeepSeek-V4's 129,280-token vocabulary is used."""
    launch_size(world_size)
    cfg = _recipe(name)()
    assert (cfg.tokenizer.tokenizer_type, cfg.tokenizer.vocab_size) == ("NullTokenizer", 129280)
    cfg.finalize()
    # What MLM does at startup: build the tokenizer, then bind its padded size if the model has
    # none.
    tokenizer = build_tokenizer_and_pad_vocab_size(
        cfg.tokenizer, cfg.model.make_vocab_size_divisible_by, 1
    )
    resolve_tokenizer_vocab_size(cfg)
    assert cfg.model.vocab_size == 129280 and tokenizer.eod == 129279


@pytest.mark.parametrize("name", FP8MX)
def test_mxfp8_recipes_evaluate_in_bf16(name):
    """As in Bridge, Transformer Engine linears train in MXFP8 and validate and evaluate in BF16."""
    recipe = _recipe(name)().model.transformer.quant_recipe
    assert [(type(m), m.pattern, m.config_key) for m in recipe.matchers] == [
        (GlobMatcher, "*", "mxfp8_evaluate_bf16")
    ]
    assert recipe.configs == {
        "mxfp8_evaluate_bf16": {
            "transformer_engine_config_type": "TEQuantizationParams",
            "training_recipe": {"fp8_quantization_recipe": "mxfp8"},
            "evaluation_recipe": {},
        }
    }


@pytest.mark.parametrize("name", MUON)
def test_muon_runs_without_the_layer_wise_optimizer(name, launch_size):
    """As in Bridge, Muon runs on each data-parallel rank, not as the layer-wise optimizer."""
    launch_size(64 if "gb200" in name else 32)
    cfg = _recipe(name)()
    cfg.finalize()
    optimizer = cfg.optimizer
    assert resolve_layer_wise_distributed_optimizer(
        optimizer.optimizer,
        optimizer.use_distributed_optimizer,
        optimizer.use_layer_wise_distributed_optimizer,
    ) == ("muon", False)
    assert not cfg.ddp.use_distributed_optimizer


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS)
def test_shorter_runs_keep_the_bridge_decay_horizon(name, world_size, hf_id, launch_size):
    """Bridge fixes a tuned recipe's decay horizon when built; base recipes follow train_iters."""
    launch_size(world_size)
    cfg = _recipe(name)()
    cfg.train.train_iters = 100
    cfg.scheduler.lr_warmup_iters = 10
    cfg.finalize()
    fixed = cfg.optimizer.lr == 2.7e-4  # The tuned Adam and Muon recipes.
    assert cfg.scheduler.lr_decay_iters == (1_000_000 if fixed else 100)


def test_each_gpu_module_exports_the_recipes_for_its_gpu():
    expected = {
        gpu: sorted(name for name, _, _ in RECIPES if f"gpu_{gpu}_" in name)
        for gpu in RECIPE_MODULES
    }
    assert {gpu: sorted(module.__all__) for gpu, module in RECIPE_MODULES.items()} == expected
