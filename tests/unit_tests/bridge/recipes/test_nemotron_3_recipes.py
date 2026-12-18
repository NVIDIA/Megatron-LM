# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Nemotron-3 and Nemotron-3.5 pretraining, SFT and LoRA recipes build, serialize and finalize as native MLM configs."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import NemotronHConfig

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.models.common.hybrid import BridgeHybridModelConfig
from megatron.bridge.models.nemotron.nemotron_3.recipes.gb200 import nemotron_3 as gb200
from megatron.bridge.models.nemotron.nemotron_3.recipes.h100 import nemotron_3 as h100
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.models.hybrid.hybrid_layer_allocation import parse_hybrid_pattern
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.peft import LoRAConfig

TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"

NANO_4B_ID = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
NANO_ID = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
LIGHTNING_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
SUPER_ID = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
ULTRA_ID = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"

# Hugging Face model -> (revision the recipe pins, the config.json these tests serve for it). The fixture
# file names carry the revision their config.json was copied from.
HF_CONFIGS = {
    NANO_4B_ID: (
        "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f",
        "nemotron_3_nano_4b_dfaf35de_config.json",
    ),
    NANO_ID: (None, "nemotron_3_nano_30b_a3b_bf77c317_config.json"),
    SUPER_ID: (None, "nemotron_3_super_120b_a12b_2dc98e2a_config.json"),
    ULTRA_ID: (None, "nemotron_3_ultra_550b_a55b_77df655d_config.json"),
}

# (recipe name, GPUs it is written for)
RECIPES = [
    ("nemotron_3_nano_4b_pretrain_8gpu_h100_bf16_config", 8),
    ("nemotron_3_nano_pretrain_8gpu_h100_bf16_config", 8),
    ("nemotron_3_5_lightning_pretrain_config", 8),
    ("nemotron_3_nano_pretrain_8gpu_gb200_bf16_config", 8),
    ("nemotron_3_nano_pretrain_8gpu_gb200_bf16_deterministic_config", 8),
    ("nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config", 8),
    ("nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_deterministic_config", 8),
    ("nemotron_3_super_pretrain_16gpu_h100_bf16_config", 16),
    ("nemotron_3_super_pretrain_64gpu_h100_bf16_config", 64),
    ("nemotron_3_super_pretrain_64gpu_gb200_bf16_config", 64),
    ("nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config", 256),
    ("nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config", 256),
]
RECIPE_PARAMS = [pytest.param(name, size, id=name) for name, size in RECIPES]


def recipe_function(name):
    """Return a recipe from its GPU's module; the Lightning base recipe is an H100 recipe."""
    return getattr(gb200 if "gb200" in name else h100, name)


# Main decoder pattern, MTP depths, and Mamba scan chunk of each architecture.
NANO_4B = ("M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-", 0, 256)
NANO = ("MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME", 0, 128)
LIGHTNING = (NANO[0], 2, 128)
SUPER = (
    "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME",
    2,
    128,
)
ULTRA = (
    "MEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*"
    "EMEMEM*EMEMEMEM*EMEMEMEME",
    2,
    128,
)
ARCHITECTURE = {
    "nemotron_3_nano_4b_pretrain_8gpu_h100_bf16_config": NANO_4B,
    "nemotron_3_nano_pretrain_8gpu_h100_bf16_config": NANO,
    "nemotron_3_5_lightning_pretrain_config": LIGHTNING,
    "nemotron_3_nano_pretrain_8gpu_gb200_bf16_config": NANO,
    "nemotron_3_nano_pretrain_8gpu_gb200_bf16_deterministic_config": NANO,
    "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config": LIGHTNING,
    "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_deterministic_config": LIGHTNING,
    "nemotron_3_super_pretrain_16gpu_h100_bf16_config": SUPER,
    "nemotron_3_super_pretrain_64gpu_h100_bf16_config": SUPER,
    "nemotron_3_super_pretrain_64gpu_gb200_bf16_config": SUPER,
    "nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config": ULTRA,
    "nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config": ULTRA,
}


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the recipes' Hugging Face configs locally and record which ones a recipe reads."""
    reads = []

    def load_config(path, *args, **kwargs):
        revision, fixture = HF_CONFIGS[str(path)]
        requested = kwargs.get("revision")
        assert requested == revision, f"{path} read at revision {requested}"
        reads.append(str(path))
        config_dict = json.loads((Path(__file__).parent / "fixtures" / fixture).read_text())
        return NemotronHConfig.from_dict(config_dict)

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


@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_recipe_validates_serializes_and_finalizes(
    name, world_size, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = recipe_function(name)
    cfg = recipe()
    # AutoBridge's Hybrid config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is BridgeHybridModelConfig
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    model = restored.model.transformer
    assert restored.data.dataset_type is MockGPTDataset
    assert model.max_seq_length_per_sample == restored.data.dataset.sequence_length
    assert restored.model.seq_length == restored.data.dataset.sequence_length

    main_pattern, mtp_depths, chunk_size = ARCHITECTURE[name]
    parsed = parse_hybrid_pattern(restored.model.hybrid_layer_pattern)
    assert parsed.main_pattern == main_pattern
    assert model.num_layers == len(main_pattern)
    assert parsed.mtp_num_depths == mtp_depths
    if mtp_depths:
        assert parsed.mtp_pattern == "*E"
        assert model.mtp_num_layers == mtp_depths and model.mtp_use_repeated_layer
        assert model.mtp_loss_scaling_factor == 0.3
    else:
        assert not model.mtp_num_layers
    assert restored.model.mamba_chunk_size == chunk_size
    assert not (tmp_path / "megatron_experiments").exists()


# Hugging Face config each recipe reads, as Bridge's recipe does, and whether the tokenizer sets the vocabulary.
SOURCE = {
    "nemotron_3_nano_4b_pretrain_8gpu_h100_bf16_config": (NANO_4B_ID, False),
    "nemotron_3_nano_pretrain_8gpu_h100_bf16_config": (NANO_ID, True),
    "nemotron_3_5_lightning_pretrain_config": (NANO_ID, True),
    "nemotron_3_nano_pretrain_8gpu_gb200_bf16_config": (NANO_ID, True),
    "nemotron_3_nano_pretrain_8gpu_gb200_bf16_deterministic_config": (NANO_ID, True),
    "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config": (NANO_ID, True),
    "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_deterministic_config": (NANO_ID, True),
    "nemotron_3_super_pretrain_16gpu_h100_bf16_config": (SUPER_ID, False),
    "nemotron_3_super_pretrain_64gpu_h100_bf16_config": (SUPER_ID, False),
    "nemotron_3_super_pretrain_64gpu_gb200_bf16_config": (SUPER_ID, False),
    "nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config": (ULTRA_ID, False),
    "nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config": (ULTRA_ID, False),
}


@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_recipe_model_comes_from_bridge_hf_config(name, world_size, hf_config_reads):
    cfg = recipe_function(name)()
    hf_model_id, tokenizer_sets_vocab = SOURCE[name]
    assert hf_config_reads == [hf_model_id]
    assert cfg.model.vocab_size == (None if tokenizer_sets_vocab else 131072)

    # Checkpoints record the model they train; Lightning is the Nano architecture with MTP.
    metadata = cfg.model.extra_checkpoint_metadata
    if "lightning" in name:
        assert metadata["hf_model_id"] == LIGHTNING_ID
        assert metadata["hf_model_revision"] == "b3caaabed0263651a17dc1f2d4ce97e794f76c44"
    else:
        assert metadata["hf_model_id"] == hf_model_id
        assert metadata.get("hf_model_revision") == HF_CONFIGS[hf_model_id][0]


@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_constant_weight_decay_matches_bridge_scheduler(name, world_size, launch_size):
    """Bridge applies its scheduler's constant weight decay, so MLM's optimizer value must equal it."""
    launch_size(world_size)
    cfg = recipe_function(name)()
    cfg.finalize()
    expected = 0.033 if "nano" in name or "lightning" in name else 0.1
    assert cfg.scheduler.weight_decay_incr_style == "constant"
    assert cfg.optimizer.weight_decay == expected
    assert cfg.scheduler.start_weight_decay == cfg.scheduler.end_weight_decay == expected


# Convergence settings from Bridge's recipes (98c436ee3): global/micro batch, train iterations,
# sequence length, (LR, min LR), (decay style, warmup, decay iterations), gradient reduction in
# FP32, precision-aware optimizer, initialization std.
CONVERGENCE = {
    "nemotron_3_nano_4b_pretrain_8gpu_h100_bf16_config": (
        (1024, 1),
        100,
        4096,
        (3e-4, 3e-5),
        ("cosine", 40, 100),
        False,
        True,
        0.02,
    ),
    "nemotron_3_nano_pretrain_8gpu_h100_bf16_config": (
        (1024, 1),
        39735,
        8192,
        (1.6e-3, 1.6e-5),
        ("cosine", 333, 39735),
        False,
        False,
        0.0173,
    ),
    "nemotron_3_5_lightning_pretrain_config": (
        (512, 1),
        39735,
        8192,
        (1.6e-3, 1.6e-5),
        ("cosine", 333, 39735),
        False,
        False,
        0.0173,
    ),
    "nemotron_3_nano_pretrain_8gpu_gb200_bf16_config": (
        (512, 2),
        39735,
        4096,
        (1.6e-3, 1.6e-5),
        ("cosine", 333, 39735),
        False,
        False,
        0.0173,
    ),
    "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config": (
        (512, 2),
        39735,
        8192,
        (1.6e-3, 1.6e-5),
        ("cosine", 333, 39735),
        False,
        False,
        0.0173,
    ),
    "nemotron_3_super_pretrain_16gpu_h100_bf16_config": (
        (1024, 1),
        100,
        8192,
        (4.5e-4, 4.5e-6),
        ("WSD", 40, 100),
        False,
        True,
        0.014,
    ),
    "nemotron_3_super_pretrain_64gpu_h100_bf16_config": (
        (1280, 1),
        100,
        4096,
        (4.5e-4, 4.5e-6),
        ("WSD", 40, 100),
        False,
        True,
        0.014,
    ),
    "nemotron_3_super_pretrain_64gpu_gb200_bf16_config": (
        (512, 1),
        39735,
        8192,
        (4.5e-4, 4.5e-6),
        ("WSD", 333, 39735),
        False,
        False,
        0.014,
    ),
    "nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config": (
        (256, 1),
        39735,
        8192,
        (2.5e-4, 2.5e-4),
        ("constant", 0, 39735),
        True,
        True,
        0.014,
    ),
}


@pytest.mark.parametrize("name", list(CONVERGENCE))
def test_recipe_keeps_bridge_convergence_settings(name, launch_size):
    """Data, batch, optimizer, schedule, precision and routing match Bridge's recipe."""
    launch_size(dict(RECIPES)[name])
    cfg = recipe_function(name)()
    cfg.finalize()
    batch, iters, seq_length, lrs, schedule, fp32_grad_reduce, precision_aware, init_std = (
        CONVERGENCE[name]
    )
    model, optimizer, scheduler = cfg.model.transformer, cfg.optimizer, cfg.scheduler
    assert (cfg.train.global_batch_size, cfg.train.micro_batch_size) == batch
    assert cfg.train.train_iters == iters
    assert cfg.data.dataset.sequence_length == seq_length
    assert (cfg.data.dataset.random_seed, cfg.rng.seed, cfg.data.dataset.split) == (
        1234,
        1234,
        "9999,8,2",
    )
    assert cfg.data.dataset.blend is None and cfg.data.dataset_type is MockGPTDataset
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"

    assert (optimizer.optimizer, optimizer.lr, optimizer.min_lr) == ("adam",) + lrs
    assert (optimizer.adam_beta1, optimizer.adam_beta2, optimizer.adam_eps) == (0.9, 0.95, 1e-8)
    assert optimizer.clip_grad == 1.0
    assert (
        scheduler.lr_decay_style,
        scheduler.lr_warmup_iters,
        scheduler.lr_decay_iters,
    ) == schedule
    assert scheduler.lr_warmup_init == 0.0
    if schedule[0] == "WSD":
        # Bridge anneals over the whole decay horizon with its default minus-sqrt shape.
        assert scheduler.lr_wsd_decay_iters == schedule[2]
        assert scheduler.lr_wsd_decay_style == "minus_sqrt"

    assert model.bf16 and model.params_dtype is torch.bfloat16 and optimizer.bf16
    assert not model.fp16 and model.fp8 is None
    assert cfg.ddp.grad_reduce_in_fp32 is fp32_grad_reduce
    assert optimizer.use_precision_aware_optimizer is precision_aware
    assert model.init_method_std == init_std

    if model.num_moe_experts is None:
        return
    topk, scaling = (6, 2.5) if "nano" in name or "lightning" in name else (22, 5.0)
    assert (model.moe_router_topk, model.moe_router_topk_scaling_factor) == (topk, scaling)
    assert (model.moe_router_num_groups, model.moe_router_group_topk) == (1, 1)
    assert model.moe_router_score_function == "sigmoid" and model.moe_router_enable_expert_bias
    assert (model.moe_router_load_balancing_type, model.moe_aux_loss_coeff) == (
        "seq_aux_loss",
        1e-4,
    )
    assert model.moe_router_dtype == "fp32" and not model.moe_router_force_load_balancing
    assert model.calculate_per_token_loss is ("super" in name or "ultra" in name)


@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_precision_aware_optimizer_keeps_master_weights_in_te(name, world_size, launch_size):
    """With FP8 and FP4 off, TE's FusedAdam holds the master weights exactly when the precision-aware optimizer is on.

    Bridge keeps them there only for Super's FP16 main params. For FP32 main params (Nano 4B, Ultra 256), Bridge's
    "tensorwise" fp8_recipe keeps them in the distributed optimizer, a path MLM no longer takes since #10043.
    """
    launch_size(world_size)
    cfg = recipe_function(name)()
    cfg.finalize()
    model, optimizer = cfg.model.transformer, cfg.optimizer
    assert model.fp8 is None and model.fp4 is None
    te_holds_master_weights = optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8
    assert te_holds_master_weights is optimizer.use_precision_aware_optimizer


def test_super_64gpu_h100_recipe_pads_experts_to_capacity(launch_size):
    """Bridge's 64-GPU Super recipe drops tokens beyond 1.1x expert capacity."""
    launch_size(64)
    cfg = h100.nemotron_3_super_pretrain_64gpu_h100_bf16_config()
    cfg.finalize()
    model = cfg.model.transformer
    assert model.moe_expert_capacity_factor == 1.10 and model.moe_pad_expert_input_to_capacity
    assert cfg.optimizer.main_grads_dtype is torch.bfloat16
    assert cfg.optimizer.main_params_dtype is torch.float16


def test_gb200_lightning_keeps_h100_convergence_contract():
    variant_cfg = gb200.nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config()
    base_cfg = h100.nemotron_3_5_lightning_pretrain_config()
    for section, fields in {
        "train": ["global_batch_size", "train_iters"],
        "optimizer": ["lr", "min_lr", "weight_decay", "adam_beta1", "adam_beta2", "clip_grad"],
        "scheduler": ["lr_decay_style", "lr_warmup_iters", "lr_decay_iters"],
    }.items():
        for field in fields:
            assert getattr(getattr(variant_cfg, section), field) == getattr(
                getattr(base_cfg, section), field
            ), f"{section}.{field}"
    assert variant_cfg.data.dataset.sequence_length == base_cfg.data.dataset.sequence_length
    assert variant_cfg.model.hybrid_layer_pattern == base_cfg.model.hybrid_layer_pattern
    model, base_model = variant_cfg.model.transformer, base_cfg.model.transformer
    for field in (
        "mtp_num_layers",
        "mtp_loss_scaling_factor",
        "moe_router_topk",
        "moe_aux_loss_coeff",
    ):
        assert getattr(model, field) == getattr(base_model, field), field


@pytest.mark.parametrize(
    "deterministic,base",
    [
        (
            "nemotron_3_nano_pretrain_8gpu_gb200_bf16_deterministic_config",
            "nemotron_3_nano_pretrain_8gpu_gb200_bf16_config",
        ),
        (
            "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_deterministic_config",
            "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config",
        ),
        (
            "nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config",
            "nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config",
        ),
    ],
)
def test_deterministic_recipe_changes_only_determinism_settings(deterministic, base):
    cfg = recipe_function(deterministic)()
    expected = recipe_function(base)().to_dict()
    expected["model"]["transformer"].update(
        deterministic_mode=True,
        cross_entropy_loss_fusion=False,
        moe_router_aux_loss_fusion=False,
        tp_comm_overlap=False,
    )
    assert cfg.to_dict() == expected


# SFT recipe -> (GPUs it is written for, Hugging Face config it reads, main decoder pattern with its
# pipeline-stage separators, MTP depths).
SFT_RECIPES = {
    "nemotron_3_nano_4b_sft_8gpu_h100_bf16_config": (8, NANO_4B_ID, NANO_4B[0], 0),
    "nemotron_3_nano_4b_sft_8gpu_h100_bf16_32k_config": (8, NANO_4B_ID, NANO_4B[0], 0),
    "nemotron_3_nano_sft_8gpu_h100_bf16_config": (8, NANO_ID, NANO[0], 0),
    "nemotron_3_5_lightning_sft_config": (8, NANO_ID, NANO[0], 2),
    "nemotron_3_5_lightning_sft_openmathinstruct2_packed_config": (8, NANO_ID, NANO[0], 2),
    "nemotron_3_super_sft_16gpu_h100_bf16_config": (16, SUPER_ID, SUPER[0], 2),
    "nemotron_3_super_sft_16gpu_h100_bf16_32k_config": (16, SUPER_ID, SUPER[0], 2),
    "nemotron_3_ultra_sft_384gpu_h100_bf16_openmathinstruct2_packed_config": (
        384,
        ULTRA_ID,
        "MEMEMEM*E|MEMEM*EME|MEMEM*EME|MEMEM*EME|MEM*EMEME|MEM*EMEME|MEM*EMEME|M*EMEMEME|"
        "M*EMEMEMEM|*EMEMEM*EM|EMEMEM*EMEM|EMEME",
        2,
    ),
    "nemotron_3_5_lightning_sft_8gpu_gb200_bf16_openmathinstruct2_packed_tp1_config": (
        8,
        NANO_ID,
        NANO[0],
        2,
    ),
    "nemotron_3_5_lightning_sft_8gpu_gb200_bf16_32k_config": (8, NANO_ID, NANO[0], 2),
    "nemotron_3_5_lightning_sft_8gpu_gb200_bf16_32k_deterministic_config": (8, NANO_ID, NANO[0], 2),
    "nemotron_3_super_sft_64gpu_gb200_bf16_config": (64, SUPER_ID, SUPER[0], 2),
}
SFT_PARAMS = [pytest.param(name, id=name) for name in SFT_RECIPES]

# LoRA recipe -> the same fields as SFT_RECIPES.
PEFT_RECIPES = {
    "nemotron_3_nano_4b_peft_8gpu_h100_bf16_config": (8, NANO_4B_ID, NANO_4B[0], 0),
    "nemotron_3_nano_peft_8gpu_h100_bf16_config": (8, NANO_ID, NANO[0], 0),
    "nemotron_3_5_lightning_peft_config": (8, NANO_ID, NANO[0], 2),
    "nemotron_3_super_peft_1gpu_h100_bf16_config": (1, SUPER_ID, SUPER[0], 2),
    "nemotron_3_super_peft_16gpu_h100_bf16_config": (16, SUPER_ID, SUPER[0], 2),
    "nemotron_3_ultra_peft_32gpu_h100_bf16_openmathinstruct2_packed_config": (
        32,
        ULTRA_ID,
        "MEMEMEM*EMEMEM*EMEMEMEM*EME|MEMEM*EMEMEM*EMEMEMEM*EMEME|"
        "MEM*EMEMEM*EMEMEMEM*EMEMEME|M*EMEMEM*EMEMEMEM*EMEMEMEME",
        2,
    ),
    "nemotron_3_super_peft_16gpu_gb200_bf16_config": (16, SUPER_ID, SUPER[0], 2),
}
PEFT_PARAMS = [pytest.param(name, id=name) for name in PEFT_RECIPES]
FINETUNE_RECIPES = {**SFT_RECIPES, **PEFT_RECIPES}
FINETUNE_PARAMS = [*SFT_PARAMS, *PEFT_PARAMS]
# The frozen base a LoRA run needs; building and checking a config does not read it.
PEFT_BASE = "/checkpoints/nemotron_3_base"


def build_sft(name, launch_size, finalize=True):
    launch_size(FINETUNE_RECIPES[name][0])
    cfg = recipe_function(name)()
    if cfg.model.peft is not None:
        cfg.checkpoint.pretrained_checkpoint = PEFT_BASE
    if finalize:
        cfg.finalize()
    return cfg


@pytest.mark.parametrize("name", SFT_PARAMS)
def test_sft_recipe_validates_serializes_and_finalizes(name, launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = recipe_function(name)
    cfg = build_sft(name, launch_size, finalize=False)
    assert type(cfg.model) is BridgeHybridModelConfig
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert recipe().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    model = restored.model.transformer
    # Offline packing: fixed-width rows that carry sequence boundaries.
    dataset = restored.data.dataset
    assert isinstance(dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    width = dataset.offline_packing_specs.packed_sequence_size
    assert get_training_data_sequence_length(restored) == width
    assert model.max_seq_length_per_sample == width
    assert dataset.seq_length <= width <= restored.model.seq_length

    _, _, main_pattern, mtp_depths = SFT_RECIPES[name]
    parsed = parse_hybrid_pattern(restored.model.hybrid_layer_pattern)
    assert parsed.main_pattern == main_pattern
    assert model.num_layers == len(main_pattern.replace("|", ""))
    assert parsed.mtp_num_depths == mtp_depths
    if mtp_depths:
        assert parsed.mtp_pattern == "*E"
        assert model.mtp_num_layers == mtp_depths and model.mtp_use_repeated_layer
        assert model.mtp_loss_scaling_factor == 0.3
    else:
        assert not model.mtp_num_layers
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("name", FINETUNE_PARAMS)
def test_sft_recipe_model_comes_from_bridge_hf_config(name, hf_config_reads):
    cfg = recipe_function(name)()
    hf_model_id = FINETUNE_RECIPES[name][1]
    assert hf_config_reads == [hf_model_id]
    # Fine-tuning keeps the checkpoint's vocabulary.
    assert cfg.model.vocab_size == 131072 and not cfg.model.should_pad_vocab
    metadata = cfg.model.extra_checkpoint_metadata
    if "lightning" in name:
        assert metadata["hf_model_id"] == LIGHTNING_ID
        assert metadata["hf_model_revision"] == "b3caaabed0263651a17dc1f2d4ce97e794f76c44"
        assert cfg.tokenizer.tokenizer_model == LIGHTNING_ID
    else:
        assert metadata["hf_model_id"] == hf_model_id
        # Bridge's default Super tokenizer is the shared Nemotron 3 tokenizer of the Nano repository.
        assert cfg.tokenizer.tokenizer_model == (
            NANO_ID if hf_model_id == SUPER_ID else hf_model_id
        )


# Convergence settings from Bridge's SFT recipes (c935cf135): (global batch, train iterations),
# dataset, packed row width, per-sequence padding multiple after finalize, (LR, min LR),
# (warmup, decay iterations), weight decay, Adam beta2, gradient reduction in FP32,
# precision-aware optimizer, (dataset seed, RNG seed).
SFT_CONVERGENCE = {
    "nemotron_3_nano_4b_sft_8gpu_h100_bf16_config": (
        (32, 100),
        "squad",
        2048,
        1,
        (5e-6, 0.0),
        (10, 100),
        0.033,
        0.95,
        True,
        False,
        (1234, 5678),
    ),
    "nemotron_3_nano_4b_sft_8gpu_h100_bf16_32k_config": (
        (8, 100),
        "squad",
        32768,
        4,
        (5e-6, 0.0),
        (10, 100),
        0.033,
        0.95,
        True,
        False,
        (1234, 5678),
    ),
    "nemotron_3_nano_sft_8gpu_h100_bf16_config": (
        (128, 1000),
        "squad",
        2048,
        1,
        (5e-6, 0.0),
        (50, 1000),
        0.1,
        0.95,
        True,
        False,
        (5678, 1234),
    ),
    "nemotron_3_5_lightning_sft_config": (
        (128, 1000),
        "squad",
        2048,
        1,
        (5e-6, 0.0),
        (50, 1000),
        0.1,
        0.95,
        True,
        False,
        (5678, 1234),
    ),
    "nemotron_3_5_lightning_sft_openmathinstruct2_packed_config": (
        (128, 100),
        "openmathinstruct2",
        4096,
        2,
        (5e-6, 0.0),
        (10, 100),
        0.1,
        0.95,
        False,
        False,
        (5678, 1234),
    ),
    # TP8 with sequence parallelism: #9966 raises the padding multiple to 8; Bridge keeps 1.
    "nemotron_3_super_sft_16gpu_h100_bf16_config": (
        (32, 100),
        "squad",
        2048,
        8,
        (5e-6, 0.0),
        (50, 100),
        0.1,
        0.95,
        False,
        True,
        (5678, 1234),
    ),
    # CP2: #9966 raises the padding multiple to 4; Bridge keeps 1.
    "nemotron_3_super_sft_16gpu_h100_bf16_32k_config": (
        (2, 100),
        "squad",
        2048,
        4,
        (5e-6, 0.0),
        (50, 100),
        0.1,
        0.95,
        False,
        True,
        (5678, 1234),
    ),
    # TP2 with sequence parallelism: #9966 raises the padding multiple to 2; Bridge keeps 1.
    "nemotron_3_ultra_sft_384gpu_h100_bf16_openmathinstruct2_packed_config": (
        (128, 1000),
        "openmathinstruct2",
        4096,
        2,
        (5e-6, 5e-7),
        (250, 1000),
        0.1,
        0.98,
        True,
        False,
        (5678, 5678),
    ),
    "nemotron_3_5_lightning_sft_8gpu_gb200_bf16_openmathinstruct2_packed_tp1_config": (
        (128, 100),
        "openmathinstruct2",
        4096,
        2,
        (5e-6, 0.0),
        (10, 100),
        0.1,
        0.95,
        False,
        False,
        (5678, 1234),
    ),
    "nemotron_3_5_lightning_sft_8gpu_gb200_bf16_32k_config": (
        (128, 1000),
        "squad",
        32768,
        4,
        (5e-6, 0.0),
        (50, 1000),
        0.1,
        0.95,
        True,
        False,
        (5678, 1234),
    ),
    "nemotron_3_super_sft_64gpu_gb200_bf16_config": (
        (32, 100),
        "squad",
        2048,
        8,
        (5e-6, 0.0),
        (50, 100),
        0.1,
        0.95,
        True,
        False,
        (5678, 1234),
    ),
}


# The same settings from Bridge's PEFT recipes (c935cf135).
PEFT_CONVERGENCE = {
    # Bridge's Nano 4B LoRA recipe aligns packed sequences to 4 tokens, its SFT recipe to 1.
    "nemotron_3_nano_4b_peft_8gpu_h100_bf16_config": (
        (32, 100),
        "squad",
        2048,
        4,
        (1e-4, 0.0),
        (10, 100),
        0.033,
        0.95,
        True,
        False,
        (1234, 5678),
    ),
    "nemotron_3_nano_peft_8gpu_h100_bf16_config": (
        (128, 1000),
        "squad",
        2048,
        1,
        (1e-4, 0.0),
        (50, 1000),
        0.1,
        0.95,
        True,
        False,
        (5678, 1234),
    ),
    "nemotron_3_5_lightning_peft_config": (
        (128, 1000),
        "squad",
        2048,
        1,
        (1e-4, 0.0),
        (50, 1000),
        0.1,
        0.95,
        True,
        False,
        (5678, 1234),
    ),
    "nemotron_3_super_peft_1gpu_h100_bf16_config": (
        (128, 1000),
        "squad",
        2048,
        1,
        (1e-4, 0.0),
        (50, 1000),
        0.1,
        0.95,
        True,
        False,
        (5678, 1234),
    ),
    # TP8 with sequence parallelism: the padding multiple rises to 8, as Bridge's launcher raises it.
    "nemotron_3_super_peft_16gpu_h100_bf16_config": (
        (16, 1000),
        "squad",
        2048,
        8,
        (1e-4, 0.0),
        (50, 1000),
        0.1,
        0.95,
        True,
        False,
        (5678, 1234),
    ),
    # TP2 with sequence parallelism: the padding multiple rises to 2, as Bridge's launcher raises it.
    "nemotron_3_ultra_peft_32gpu_h100_bf16_openmathinstruct2_packed_config": (
        (128, 1000),
        "openmathinstruct2",
        4096,
        2,
        (1e-4, 1e-5),
        (250, 1000),
        0.1,
        0.98,
        True,
        False,
        (5678, 5678),
    ),
    "nemotron_3_super_peft_16gpu_gb200_bf16_config": (
        (16, 1000),
        "squad",
        2048,
        8,
        (1e-4, 0.0),
        (50, 1000),
        0.1,
        0.95,
        True,
        False,
        (5678, 1234),
    ),
}


@pytest.mark.parametrize("name", [*SFT_CONVERGENCE, *PEFT_CONVERGENCE])
def test_sft_recipe_keeps_bridge_convergence_settings(name, launch_size):
    """Data, packing, batch, optimizer, schedule and precision match Bridge's SFT or PEFT recipe."""
    cfg = build_sft(name, launch_size)
    (
        (global_batch, iters),
        dataset_name,
        width,
        pad_multiple,
        lrs,
        (warmup, decay),
        weight_decay,
        beta2,
        fp32_grad_reduce,
        precision_aware,
        seeds,
    ) = {**SFT_CONVERGENCE, **PEFT_CONVERGENCE}[name]
    model, optimizer, scheduler = cfg.model.transformer, cfg.optimizer, cfg.scheduler
    dataset = cfg.data.dataset
    assert (cfg.train.global_batch_size, cfg.train.micro_batch_size) == (global_batch, 1)
    assert cfg.train.train_iters == iters
    assert dataset.hf_dataset.dataset_name == dataset_name
    assert dataset.enable_offline_packing
    assert dataset.offline_packing_specs.packed_sequence_size == width
    assert dataset.offline_packing_specs.pad_seq_to_mult == pad_multiple
    assert (dataset.seed, cfg.rng.seed) == seeds
    # _sft_common()'s full-width packed batches; #9966's builder pads to the pack width either way.
    assert dataset.dataset_kwargs == {"pad_to_max_length": True}
    if dataset_name == "squad":
        assert dataset.hf_validation_proportion == 0.1
        assert cfg.data.dataloader.num_workers == 1
    else:
        assert dataset.hf_validation_proportion == 0.05
        assert cfg.data.dataloader.num_workers == 2
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"

    assert (optimizer.optimizer, optimizer.lr, optimizer.min_lr) == ("adam",) + lrs
    assert (optimizer.adam_beta1, optimizer.adam_beta2, optimizer.adam_eps) == (0.9, beta2, 1e-8)
    assert optimizer.clip_grad == 1.0
    assert (scheduler.lr_decay_style, scheduler.lr_warmup_iters, scheduler.lr_decay_iters) == (
        "cosine",
        warmup,
        decay,
    )
    assert scheduler.lr_warmup_init == 0.0
    assert scheduler.weight_decay_incr_style == "constant"
    assert optimizer.weight_decay == weight_decay
    assert scheduler.start_weight_decay == scheduler.end_weight_decay == weight_decay

    assert model.bf16 and model.params_dtype is torch.bfloat16 and optimizer.bf16
    assert not model.fp16 and model.fp8 is None
    assert cfg.ddp.grad_reduce_in_fp32 is fp32_grad_reduce
    assert optimizer.use_precision_aware_optimizer is precision_aware
    if model.num_moe_experts is not None:
        assert model.calculate_per_token_loss


@pytest.mark.parametrize("name", FINETUNE_PARAMS)
def test_offline_packed_sft_recipe_feeds_one_pack_per_micro_batch(name, launch_size):
    """Core joins a micro batch's packed rows as if each row's boundaries reached the full width,
    so offline packs need micro_batch_size 1; Bridge rejects anything else at config time."""
    cfg = build_sft(name, launch_size)
    assert cfg.data.dataset.enable_offline_packing
    assert cfg.train.micro_batch_size == 1


def test_ultra_sft_recipe_splits_bridge_pipeline_stages(launch_size):
    """Bridge's 12 uneven stages: 9 decoder layers on stages 0-7, then 10, 10, 11 and 5."""
    cfg = build_sft(
        "nemotron_3_ultra_sft_384gpu_h100_bf16_openmathinstruct2_packed_config", launch_size
    )
    stages = parse_hybrid_pattern(cfg.model.hybrid_layer_pattern).main_pattern.split("|")
    assert [len(stage) for stage in stages] == [9] * 8 + [10, 10, 11, 5]
    assert "".join(stages) == ULTRA[0]
    assert cfg.model.transformer.pipeline_model_parallel_size == len(stages)


def test_super_32k_sft_recipe_keeps_bridge_2k_packs(launch_size):
    """Bridge's 32K Super recipe raises the model's sequence length and keeps _sft_common()'s 2048-token packs."""
    cfg = build_sft("nemotron_3_super_sft_16gpu_h100_bf16_32k_config", launch_size)
    model = cfg.model.transformer
    assert cfg.model.seq_length == 32768
    assert (
        cfg.data.dataset.seq_length
        == cfg.data.dataset.offline_packing_specs.packed_sequence_size
        == 2048
    )
    assert (model.pipeline_model_parallel_size, model.num_layers_in_last_pipeline_stage) == (8, 4)
    assert (model.context_parallel_size, model.expert_model_parallel_size) == (2, 2)
    assert model.calculate_per_token_loss and not cfg.ddp.average_in_collective


@pytest.mark.parametrize(
    "variant,base",
    [
        (
            "nemotron_3_5_lightning_sft_8gpu_gb200_bf16_openmathinstruct2_packed_tp1_config",
            "nemotron_3_5_lightning_sft_openmathinstruct2_packed_config",
        ),
        (
            "nemotron_3_5_lightning_sft_8gpu_gb200_bf16_32k_config",
            "nemotron_3_5_lightning_sft_config",
        ),
    ],
)
def test_gb200_lightning_sft_keeps_h100_convergence_contract(variant, base):
    variant_cfg, base_cfg = recipe_function(variant)(), recipe_function(base)()
    for section, fields in {
        "train": ["global_batch_size", "train_iters"],
        "optimizer": ["lr", "min_lr", "weight_decay", "adam_beta1", "adam_beta2", "clip_grad"],
        "scheduler": ["lr_decay_style", "lr_warmup_iters", "lr_decay_iters"],
    }.items():
        for field in fields:
            assert getattr(getattr(variant_cfg, section), field) == getattr(
                getattr(base_cfg, section), field
            ), f"{section}.{field}"
    assert variant_cfg.data.dataset.hf_dataset == base_cfg.data.dataset.hf_dataset
    assert variant_cfg.model.hybrid_layer_pattern == base_cfg.model.hybrid_layer_pattern
    model, base_model = variant_cfg.model.transformer, base_cfg.model.transformer
    for field in (
        "mtp_num_layers",
        "mtp_loss_scaling_factor",
        "moe_router_topk",
        "moe_aux_loss_coeff",
    ):
        assert getattr(model, field) == getattr(base_model, field), field


def test_deterministic_sft_recipe_changes_only_determinism_settings():
    cfg = gb200.nemotron_3_5_lightning_sft_8gpu_gb200_bf16_32k_deterministic_config()
    expected = gb200.nemotron_3_5_lightning_sft_8gpu_gb200_bf16_32k_config().to_dict()
    expected["model"]["transformer"].update(
        deterministic_mode=True, cross_entropy_loss_fusion=False, moe_router_aux_loss_fusion=False
    )
    assert cfg.to_dict() == expected


@pytest.mark.parametrize("name", PEFT_PARAMS)
def test_peft_recipe_trains_lora_on_a_frozen_base(name, launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = recipe_function(name)
    launch_size(PEFT_RECIPES[name][0])
    cfg = recipe()
    assert type(cfg.model) is BridgeHybridModelConfig
    assert isinstance(cfg.model.peft, LoRAConfig)
    # Native LoRA trains adapters on a frozen base, which the user points the recipe at.
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()
    cfg.checkpoint.pretrained_checkpoint = PEFT_BASE
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    fresh = recipe()  # Every call builds fresh config sections, LoRA settings included.
    fresh.checkpoint.pretrained_checkpoint = PEFT_BASE
    assert fresh.to_dict() == before

    # The adapter settings serialize with the model config.
    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    assert restored.model.peft == cfg.model.peft
    restored.finalize()
    model = restored.model.transformer
    dataset = restored.data.dataset
    assert isinstance(dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    width = dataset.offline_packing_specs.packed_sequence_size
    assert get_training_data_sequence_length(restored) == width
    assert model.max_seq_length_per_sample == width
    _, _, main_pattern, mtp_depths = PEFT_RECIPES[name]
    parsed = parse_hybrid_pattern(restored.model.hybrid_layer_pattern)
    assert parsed.main_pattern == main_pattern
    assert model.num_layers == len(main_pattern.replace("|", ""))
    assert parsed.mtp_num_depths == mtp_depths
    if mtp_depths:
        assert model.mtp_num_layers == mtp_depths and model.mtp_use_repeated_layer
    # Native LoRA loads the base with weights-only semantics and resumes only its own adapter
    # checkpoints; a first launch, with no adapter checkpoint yet, must start rather than exit.
    checkpoint = restored.checkpoint
    assert not checkpoint.finetune
    assert checkpoint.load is None or not checkpoint.exit_on_missing_checkpoint
    assert not (tmp_path / "megatron_experiments").exists()


ATTENTION_MAMBA_MOE_PROJECTIONS = [
    "linear_qkv",
    "linear_proj",
    "linear_fc1",
    "linear_fc2",
    "in_proj",
    "out_proj",
]
# LoRA settings of Bridge's PEFT recipes (c935cf135): targets, rank and alpha.
PEFT_LORA = {
    "nemotron_3_nano_4b_peft_8gpu_h100_bf16_config": (["linear_qkv", "linear_proj"], 8, 16),
    "nemotron_3_nano_peft_8gpu_h100_bf16_config": (ATTENTION_MAMBA_MOE_PROJECTIONS, 32, 32),
    "nemotron_3_5_lightning_peft_config": (ATTENTION_MAMBA_MOE_PROJECTIONS, 32, 32),
    "nemotron_3_super_peft_1gpu_h100_bf16_config": (ATTENTION_MAMBA_MOE_PROJECTIONS, 32, 32),
    "nemotron_3_super_peft_16gpu_h100_bf16_config": (ATTENTION_MAMBA_MOE_PROJECTIONS, 32, 32),
    "nemotron_3_ultra_peft_32gpu_h100_bf16_openmathinstruct2_packed_config": (
        ATTENTION_MAMBA_MOE_PROJECTIONS,
        32,
        32,
    ),
    "nemotron_3_super_peft_16gpu_gb200_bf16_config": (ATTENTION_MAMBA_MOE_PROJECTIONS, 32, 32),
}


@pytest.mark.parametrize("name", list(PEFT_LORA))
def test_peft_recipe_keeps_bridge_lora_settings(name):
    """Targets, rank and alpha are Bridge's; the other LoRA settings are Bridge's defaults."""
    lora = recipe_function(name)().model.peft
    targets, dim, alpha = PEFT_LORA[name]
    assert (lora.target_modules, lora.dim, lora.alpha) == (targets, dim, alpha)
    assert not lora.exclude_modules
    assert (lora.dropout, lora.dropout_position) == (0.0, "pre")
    assert (lora.lora_A_init_method, lora.lora_B_init_method) == ("xavier", "zero")
    assert lora.lora_dtype is None  # Adapters take the base layer's dtype.
    # The routed experts of a layer share one adapter per projection on each expert-parallel rank.
    assert lora.share_expert_adapters and not lora.experts_shared_outer_loras
    assert not (lora.normalize_moe_lora or lora.sequence_parallel_input_regather)
    assert not (lora.canonical_qkv_projections or lora.canonical_mlp_projections)
    assert not lora.a2a_experimental


def test_ultra_peft_recipe_splits_bridge_pipeline_stages_evenly(launch_size):
    """Bridge splits the 108 decoder layers evenly over its four pipeline stages."""
    cfg = build_sft(
        "nemotron_3_ultra_peft_32gpu_h100_bf16_openmathinstruct2_packed_config", launch_size
    )
    stages = parse_hybrid_pattern(cfg.model.hybrid_layer_pattern).main_pattern.split("|")
    assert [len(stage) for stage in stages] == [27] * 4
    assert "".join(stages) == ULTRA[0]
    assert cfg.model.transformer.pipeline_model_parallel_size == len(stages)


@pytest.mark.parametrize("name", [*(name for name, _ in RECIPES), *SFT_RECIPES, *PEFT_RECIPES])
def test_recipe_names_the_text_forward_step(name):
    assert recipe_function(name)().forward_step == TEXT_FORWARD_STEP


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("name", FINETUNE_PARAMS)
def test_runner_dry_run_validates_sft_recipe(name, rank, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    launch_size(FINETUNE_RECIPES[name][0])
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    # LoRA recipes need the frozen base, which a launch passes as an override.
    base = [f"checkpoint.pretrained_checkpoint={PEFT_BASE}"] if name in PEFT_RECIPES else []
    run_recipe.main(["--recipe", f"{recipe_function(name).__module__}:{name}", "--dry-run", *base])
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_runner_dry_run_validates_recipe(name, world_size, rank, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    launch_size(world_size)
    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    # The runner trains with the forward step that the recipe sets in cfg.forward_step.
    run_recipe.main(["--recipe", f"{recipe_function(name).__module__}:{name}", "--dry-run"])
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


def test_nano_4b_32k_sft_recipe_splits_sequences_over_tp2(launch_size):
    # TP1 runs out of memory on 80 GB H100s in both frameworks; TP2 with sequence parallelism fits.
    cfg = build_sft("nemotron_3_nano_4b_sft_8gpu_h100_bf16_32k_config", launch_size)
    transformer = cfg.model.transformer
    assert (transformer.tensor_model_parallel_size, transformer.context_parallel_size) == (2, 2)
    assert transformer.sequence_parallel
    assert cfg.data.dataset.offline_packing_specs.pad_seq_to_mult == 4
