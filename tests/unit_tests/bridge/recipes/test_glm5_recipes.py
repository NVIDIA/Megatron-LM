# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GLM-5 and GLM-5.2 pretraining and SFT recipes build, serialize and finalize as native MLM
configs, offline."""

import functools
import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import GlmMoeDsaConfig

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.data.sources.hf import resolve_hf_dataset_source
from megatron.bridge.models.glm.glm5.glm5_config import GLM5ModelConfig
from megatron.bridge.models.glm.glm5.recipes.gb200 import glm5 as gb200_recipes
from megatron.bridge.models.glm.glm5.recipes.h100 import glm5 as h100_recipes
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols, parse_hybrid_pattern
from megatron.core.tokenizers.utils.build_tokenizer import vocab_size_with_padding
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.experimental_attention_variant.dsa import is_dsa_skip_topk_layer
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length

GLM52_ID = "zai-org/GLM-5.2"
GLM5_ID = "zai-org/GLM-5"
# Hugging Face model -> (revision the recipes pin, as Bridge's do; the config.json these tests serve
# for it). Each fixture is that revision's config.json, and its file name carries the revision.
HF_CONFIGS = {
    GLM52_ID: ("4d67f66cc64d3219133b767c253b2ad1425c6c88", "glm52_4d67f66c_config.json"),
    GLM5_ID: ("4e6698ba8e85059d749020e3c4d2123719f23926", "glm5_4e6698ba_config.json"),
}
# Tokens in the GLM-5 and GLM-5.2 tokenizer, which the full-model recipes size the vocabulary from.
GLM_TOKENIZER_VOCAB_SIZE = 154856

# (recipe name, GPUs it is written for, Hugging Face model it reads)
RECIPES = [
    ("glm52_pretrain_416gpu_h100_bf16_config", 416, GLM52_ID),
    ("glm52_pretrain_192gpu_gb200_bf16_config", 192, GLM52_ID),
    ("glm5_pretrain_192gpu_gb200_bf16_config", 192, GLM5_ID),
    ("glm52_proxy_pretrain_16gpu_gb200_bf16_config", 16, GLM52_ID),
]
RECIPE_PARAMS = [pytest.param(name, size, hf_id, id=name) for name, size, hf_id in RECIPES]
# (SFT recipe name, GPUs it is written for, Hugging Face model it reads, packed row width,
# learning-rate decay horizon)
SFT_RECIPES = [
    ("glm52_sft_416gpu_h100_bf16_config", 416, GLM52_ID, 2048, 100),
    ("glm52_sft_608gpu_h100_bf16_200k_config", 608, GLM52_ID, 200000, 20),
    ("glm52_sft_192gpu_gb200_bf16_config", 192, GLM52_ID, 8192, 100),
    ("glm5_sft_192gpu_gb200_bf16_config", 192, GLM5_ID, 8192, 100),
    ("glm52_sft_192gpu_gb200_bf16_128k_config", 192, GLM52_ID, 131072, 20),
    ("glm5_sft_192gpu_gb200_bf16_128k_config", 192, GLM5_ID, 131072, 20),
]
SFT_PARAMS = [pytest.param(name, size, hf_id, id=name) for name, size, hf_id, *_ in SFT_RECIPES]
SFT_WIDTHS = {name: width for name, _, _, width, _ in SFT_RECIPES}
# The SFT recipes that fine-tune on the Tulu 3 SFT mixture; the long-context ones read local JSONL.
TULU3_PARAMS = [param for param in SFT_PARAMS if SFT_WIDTHS[param.values[0]] <= 8192]
DECAY_HORIZONS = {
    **{name: 100 for name, _, _ in RECIPES},
    **{name: horizon for name, _, _, _, horizon in SFT_RECIPES},
}
# One recipe module per GPU, as in Bridge's recipes/glm/<gpu>/glm5.py.
RECIPE_MODULES = {"h100": h100_recipes, "gb200": gb200_recipes}
# Decoder layers per pipeline stage. The last stage also holds the MTP layer and the loss heads.
STAGES = {
    "glm52_pretrain_416gpu_h100_bf16_config": [6, 4] + [8] * 6 + [4] * 5,
    "glm52_pretrain_192gpu_gb200_bf16_config": [14, 16, 12, 12, 12, 12],
    "glm5_pretrain_192gpu_gb200_bf16_config": [14, 16, 12, 12, 12, 12],
    "glm52_proxy_pretrain_16gpu_gb200_bf16_config": [6, 2],
    "glm52_sft_416gpu_h100_bf16_config": [6, 4] + [8] * 6 + [4] * 5,
    "glm52_sft_608gpu_h100_bf16_200k_config": [6] + [4] * 18,
    "glm52_sft_192gpu_gb200_bf16_config": [14, 12, 12, 12, 12, 16],
    "glm5_sft_192gpu_gb200_bf16_config": [14, 12, 12, 12, 12, 16],
    "glm52_sft_192gpu_gb200_bf16_128k_config": [14, 16, 12, 12, 12, 12],
    "glm5_sft_192gpu_gb200_bf16_128k_config": [14, 16, 12, 12, 12, 12],
}


def _recipe(name):
    """Return recipe ``name`` from the module of the GPU it is written for (``<n>gpu_<gpu>``)."""
    gpu = name.split("gpu_")[1].split("_")[0]
    return getattr(RECIPE_MODULES[gpu], name)


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the recipes' Hugging Face configs locally and record which ones a recipe reads."""
    reads = []

    def load_config(path, *args, **kwargs):
        revision, fixture = HF_CONFIGS[str(path)]
        requested = kwargs.get("revision")
        assert requested == revision, f"{path} read at revision {requested}"
        # The config has no auto_map, so it needs no remote code.
        assert not kwargs.get("trust_remote_code")
        reads.append(str(path))
        config_dict = json.loads((Path(__file__).parent / "fixtures" / fixture).read_text())
        return GlmMoeDsaConfig.from_dict(config_dict)

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture(autouse=True)
def no_fused_dsa_package_check(monkeypatch):
    """Fused DSA kernel packages belong to the training environment, not to a recipe."""
    monkeypatch.setattr(
        "megatron.core.transformer.transformer_config._validate_dsa_kernel_backend_dependencies",
        lambda backend: None,
    )


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the launch size a recipe is written for, not this test's ranks."""

    def set_size(world_size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)

    return set_size


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS)
def test_recipe_validates_serializes_and_finalizes(
    name, world_size, hf_id, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = _recipe(name)
    cfg = recipe()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is GLM5ModelConfig
    # The recipe also names the step it trains with.
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    model = restored.model.transformer
    assert restored.data.dataset_type is MockGPTDataset
    assert model.max_seq_length_per_sample == restored.data.dataset.sequence_length == 4096
    assert restored.model.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


# Bridge's finalized values (d88be3081) for the convergence and execution settings. Shared first,
# then what each recipe adds.
_SHARED = {
    "train.micro_batch_size": 1,
    "train.train_iters": 100,
    "train.manual_gc_interval": 10,
    "validation.eval_interval": 0,
    "validation.eval_iters": 0,
    "data.dataset.sequence_length": 4096,
    "data.dataset.random_seed": 1234,
    "data.dataloader.num_workers": 8,
    "rng.seed": 1234,
    "optimizer.optimizer": "adam",
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-8,
    "optimizer.clip_grad": 1.0,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.use_precision_aware_optimizer": True,
    "optimizer.main_params_dtype": torch.float32,
    "optimizer.main_grads_dtype": torch.float32,
    "optimizer.exp_avg_dtype": torch.float32,
    "optimizer.exp_avg_sq_dtype": torch.float32,
    # Bridge's constant scheduler weight decay (0.033) overrides its optimizer field.
    "optimizer.weight_decay": 0.033,
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_decay_iters": 100,
    "scheduler.lr_warmup_init": 0.0,
    "ddp.grad_reduce_in_fp32": False,
    "ddp.overlap_grad_reduce": False,
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": False,
    "ddp.check_for_nan_in_grad": True,
    "logger.log_interval": 1,
    "checkpoint.load": None,
    "model.seq_length": 4096,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.fp8": None,
    "model.transformer.tensor_model_parallel_size": 1,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.sequence_parallel": False,
    "model.transformer.deallocate_pipeline_outputs": True,
    "model.transformer.overlap_p2p_comm": False,
    "model.transformer.batch_p2p_comm": True,
    "model.transformer.mtp_num_layers": 1,
    "model.transformer.mtp_loss_scaling_factor": 0.1,
    "model.transformer.dsa_indexer_loss_coeff": 0.001,
    "model.transformer.dsa_indexer_use_sparse_loss": True,
    "model.transformer.calculate_per_token_loss": True,
    "model.transformer.cross_entropy_loss_fusion": False,
    "model.transformer.cross_entropy_fusion_impl": "native",
    "model.transformer.gradient_accumulation_fusion": True,
    "model.transformer.moe_router_topk": 8,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.moe_router_force_load_balancing": False,
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_permute_fusion": True,
    "model.transformer.moe_shared_expert_overlap": False,
    "model.transformer.persist_layer_norm": True,
    "model.transformer.bias_dropout_fusion": True,
    "model.transformer.bias_activation_fusion": True,
    "model.transformer.apply_rope_fusion": False,
    "model.transformer.attention_backend": AttnBackend.flash,
    "model.transformer.recompute_granularity": "full",
    "model.transformer.recompute_method": "uniform",
    "model.transformer.recompute_num_layers": 1,
    "model.transformer.cuda_graph_impl": "none",
}
# The bounded full-model runs: _pretrain_common()'s Adam peak, 40 warmup iterations.
_FULL_MODEL = {
    "train.global_batch_size": 1024,
    "optimizer.lr": 3e-4,
    "optimizer.min_lr": 3e-5,
    "scheduler.lr_warmup_iters": 40,
    "checkpoint.save_interval": 50,
}
# GB200: all-to-all dispatch and the fused cuDNN DSA kernels.
_GB200 = {
    "model.transformer.pipeline_model_parallel_size": 6,
    "model.transformer.expert_model_parallel_size": 32,
    "model.transformer.dsa_kernel_backend": "cudnn",
    "model.transformer.moe_token_dispatcher_type": "alltoall",
    "model.transformer.moe_flex_dispatcher_backend": None,
    "dist.distributed_timeout_minutes": 10,
}
EXPECTED = {
    # H100: HybridEP and the TileLang DSA kernels, which compile at the first step, stage by stage.
    "glm52_pretrain_416gpu_h100_bf16_config": {
        **_FULL_MODEL,
        "model.transformer.pipeline_model_parallel_size": 13,
        "model.transformer.expert_model_parallel_size": 32,
        "model.transformer.dsa_kernel_backend": "tilelang",
        "model.transformer.moe_token_dispatcher_type": "flex",
        "model.transformer.moe_flex_dispatcher_backend": "hybridep",
        "dist.distributed_timeout_minutes": 240,
    },
    "glm52_pretrain_192gpu_gb200_bf16_config": {**_FULL_MODEL, **_GB200},
    "glm5_pretrain_192gpu_gb200_bf16_config": {**_FULL_MODEL, **_GB200},
    "glm52_proxy_pretrain_16gpu_gb200_bf16_config": {
        **_GB200,
        "train.global_batch_size": 128,
        "optimizer.lr": 3e-5,
        "optimizer.min_lr": 3e-6,
        "scheduler.lr_warmup_iters": 10,
        "checkpoint.save": None,
        "model.transformer.pipeline_model_parallel_size": 2,
        "model.transformer.expert_model_parallel_size": 8,
    },
}


def _get(cfg, dotted):
    return functools.reduce(getattr, dotted.split("."), cfg)


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS)
def test_recipe_keeps_bridge_settings(name, world_size, hf_id, launch_size):
    """Batch, data, optimizer, schedule, precision, kernels and parallelism match Bridge."""
    launch_size(world_size)
    cfg = _recipe(name)()
    cfg.finalize()
    expected = {**_SHARED, **EXPECTED[name]}
    assert {key: _get(cfg, key) for key in expected} == expected


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS + SFT_PARAMS)
def test_architecture_comes_from_the_pinned_hf_config(name, world_size, hf_id, hf_config_reads):
    cfg = _recipe(name)()
    assert hf_config_reads == [hf_id]
    revision = HF_CONFIGS[hf_id][0]
    assert cfg.model.extra_checkpoint_metadata == {
        "hf_model_id": hf_id,
        "hf_model_revision": revision,
    }
    model = cfg.model.transformer
    assert (model.hidden_size, model.num_attention_heads, model.num_moe_experts) == (6144, 64, 256)
    assert (model.q_lora_rank, model.kv_lora_rank) == (2048, 512)
    assert (model.dsa_indexer_n_heads, model.dsa_indexer_head_dim, model.dsa_indexer_topk) == (
        32,
        128,
        2048,
    )
    # GLM-5.2 computes DSA top-k indices in layers 0-2 and every fourth layer from layer 6 on, and
    # the layers in between reuse them. GLM-5 computes them in every layer.
    if hf_id == GLM52_ID:
        assert (model.dsa_indexer_topk_freq, model.dsa_indexer_skip_topk_offset) == (4, 3)
        assert model.rotary_base == 8_000_000
    else:
        assert (model.dsa_indexer_topk_freq, model.dsa_indexer_skip_topk_offset) == (1, 0)
        assert model.rotary_base == 1_000_000


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS + SFT_PARAMS)
def test_pipeline_stages_start_on_dsa_topk_layers(name, world_size, hf_id, launch_size):
    """Each stage keeps whole attention/MLP pairs and starts on a layer that computes its top-k."""
    launch_size(world_size)
    cfg = _recipe(name)()
    cfg.finalize()
    model = cfg.model.transformer
    main_pattern, _, mtp_pattern = cfg.model.hybrid_layer_pattern.partition(Symbols.MTP_SEPARATOR)
    assert mtp_pattern == "DE"
    assert parse_hybrid_pattern(cfg.model.hybrid_layer_pattern).mtp_num_depths == 1
    segments = main_pattern.split(Symbols.PIPE)
    assert [len(segment) // 2 for segment in segments] == STAGES[name]
    assert len(segments) == model.pipeline_model_parallel_size
    layers = sum(STAGES[name])
    assert model.num_layers == 2 * layers
    # Three dense layers, then MoE layers.
    assert "".join(segments) == "D-" * 3 + "DE" * (layers - 3)
    first_layer = 0
    for count in STAGES[name]:
        assert not is_dsa_skip_topk_layer(
            first_layer + 1, model.dsa_indexer_skip_topk_offset, model.dsa_indexer_topk_freq
        )
        first_layer += count


def test_proxy_keeps_the_first_eight_layers(launch_size):
    launch_size(16)
    cfg = gb200_recipes.glm52_proxy_pretrain_16gpu_gb200_bf16_config()
    cfg.finalize()
    model = cfg.model.transformer
    assert cfg.model.hybrid_layer_pattern == "D-D-D-DEDEDE|DEDE/DE"
    assert model.num_layers == 16
    computing_layers = [
        layer
        for layer in range(8)
        if not is_dsa_skip_topk_layer(
            layer + 1, model.dsa_indexer_skip_topk_offset, model.dsa_indexer_topk_freq
        )
    ]
    assert computing_layers == [0, 1, 2, 6]


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS + SFT_PARAMS)
def test_vocabulary_matches_the_checkpoint(name, world_size, hf_id, launch_size):
    """As in Bridge, the GLM tokenizer is read at startup. The full-model pretraining recipes size
    the vocabulary from it; the proxy and the SFT recipes keep the checkpoint's, whose weights they
    start from: 154,880 rows either way.
    """
    launch_size(world_size)
    cfg = _recipe(name)()
    assert (cfg.tokenizer.tokenizer_type, cfg.tokenizer.tokenizer_model) == (
        "HuggingFaceTokenizer",
        hf_id,
    )
    keeps_checkpoint_vocabulary = "proxy" in name or "_sft_" in name
    assert cfg.model.vocab_size == (154880 if keeps_checkpoint_vocabulary else None)
    cfg.finalize()
    # What MLM's startup does once it has built the tokenizer: pad its size and bind it to a model
    # that has none.
    cfg.tokenizer.padded_vocab_size = vocab_size_with_padding(
        GLM_TOKENIZER_VOCAB_SIZE,
        cfg.model.make_vocab_size_divisible_by,
        cfg.model.transformer.tensor_model_parallel_size,
        logging_enabled=False,
    )
    resolve_tokenizer_vocab_size(cfg)
    assert cfg.model.vocab_size == 154880


@pytest.mark.parametrize("name,world_size,hf_id", RECIPE_PARAMS + SFT_PARAMS)
def test_shorter_runs_keep_the_decay_horizon(name, world_size, hf_id, launch_size):
    """As in Bridge, the learning-rate decay horizon is fixed when the recipe is built."""
    launch_size(world_size)
    cfg = _recipe(name)()
    cfg.train.train_iters = 10
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == DECAY_HORIZONS[name]


@pytest.mark.parametrize("name,world_size,hf_id", SFT_PARAMS)
def test_sft_recipe_validates_serializes_and_finalizes(
    name, world_size, hf_id, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = _recipe(name)
    cfg = recipe()
    assert type(cfg.model) is GLM5ModelConfig
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    width = SFT_WIDTHS[name]
    # Offline packing: fixed-width rows of the recipe's sequence length that carry sequence boundaries.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == restored.model.seq_length == width
    model = restored.model.transformer
    assert model.max_seq_length_per_sample == width
    # The bf16_mixed preset resolves at finalize.
    assert model.bf16 and restored.optimizer.bf16
    assert model.params_dtype is torch.bfloat16 and model.pipeline_dtype is torch.bfloat16
    # Nothing is downloaded, packed or written before training starts.
    assert not (tmp_path / "megatron_experiments").exists()
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize("name,world_size,hf_id", SFT_PARAMS)
def test_offline_packed_sft_recipe_feeds_one_pack_per_micro_batch(
    name, world_size, hf_id, launch_size
):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1; Bridge rejects anything else at config time."""
    launch_size(world_size)
    cfg = _recipe(name)()
    cfg.finalize()
    assert cfg.data.dataset.enable_offline_packing
    assert cfg.train.micro_batch_size == 1


@pytest.mark.parametrize("name,world_size,hf_id", SFT_PARAMS)
def test_sft_packs_keep_the_context_parallel_alignment(name, world_size, hf_id, launch_size):
    """As in Bridge, each conversation is padded to a multiple of 2 x CP. Finalization derives the
    same multiple, so the packs are the ones Bridge builds."""
    launch_size(world_size)
    cfg = _recipe(name)()
    specs = cfg.data.dataset.offline_packing_specs
    pad_seq_to_mult = specs.pad_seq_to_mult
    cfg.finalize()
    context_parallel_size = cfg.model.transformer.context_parallel_size
    assert context_parallel_size > 1
    assert specs.pad_seq_to_mult == pad_seq_to_mult == 2 * context_parallel_size
    assert specs.packed_sequence_size % pad_seq_to_mult == 0
    if specs.max_single_sequence_length is not None:
        # A conversation at the length cap still fits its row after alignment padding.
        assert specs.max_single_sequence_length + pad_seq_to_mult <= specs.packed_sequence_size


@pytest.mark.parametrize("name,world_size,hf_id", TULU3_PARAMS)
def test_tulu3_recipes_read_the_pinned_dataset_revision(name, world_size, hf_id):
    """The 2K and 8K recipes fine-tune on the first 10,000 Tulu 3 conversations at the dataset
    revision Bridge pins."""
    source = resolve_hf_dataset_source(_recipe(name)().data.dataset.hf_dataset)
    assert source.path_or_dataset == "allenai/tulu-3-sft-mixture"
    assert source.split == "train[:10000]"
    assert source.load_kwargs == {"revision": "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"}


@pytest.mark.parametrize("name,world_size,hf_id", SFT_PARAMS)
def test_runner_dry_run_takes_a_pretrained_checkpoint(
    name, world_size, hf_id, monkeypatch, capsys, tmp_path
):
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    module = _recipe(name).__module__
    run_recipe.main(
        [
            "--recipe",
            f"{module}:{name}",
            "--dry-run",
            f"checkpoint.pretrained_checkpoint={tmp_path}",
        ]
    )
    output = capsys.readouterr().out
    assert "Recipe config (not finalized)" in output
    assert f"'pretrained_checkpoint': '{tmp_path}'" in output
