# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Nemotron-3 and Nemotron-3.5 recipes build, serialize and finalize as native MLM configs."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import NemotronHConfig

from megatron.bridge.models.hybrid import BridgeHybridModelConfig
from megatron.bridge.recipes import nemotron_3
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.models.hybrid.hybrid_layer_allocation import parse_hybrid_pattern
from megatron.training.config import PretrainConfigContainer, container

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
    ("nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_fsdp_config", 8),
    ("nemotron_3_super_pretrain_16gpu_h100_bf16_config", 16),
    ("nemotron_3_super_pretrain_64gpu_h100_bf16_config", 64),
    ("nemotron_3_super_pretrain_64gpu_gb200_bf16_config", 64),
    ("nemotron_3_ultra_pretrain_24gpu_h100_bf16_config", 24),
    ("nemotron_3_ultra_pretrain_256gpu_h100_bf16_fsdp_config", 256),
    ("nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config", 256),
    ("nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config", 256),
]
RECIPE_PARAMS = [pytest.param(name, size, id=name) for name, size in RECIPES]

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
    "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_fsdp_config": LIGHTNING,
    "nemotron_3_super_pretrain_16gpu_h100_bf16_config": SUPER,
    "nemotron_3_super_pretrain_64gpu_h100_bf16_config": SUPER,
    "nemotron_3_super_pretrain_64gpu_gb200_bf16_config": SUPER,
    "nemotron_3_ultra_pretrain_24gpu_h100_bf16_config": ULTRA,
    "nemotron_3_ultra_pretrain_256gpu_h100_bf16_fsdp_config": ULTRA[:2] + (256,),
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
        "megatron.bridge.models.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the launch size a recipe is written for, not this test's ranks."""

    def set_size(world_size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: world_size)
        # Async fsdp_dtensor saves need nvidia-resiliency-ext when training, not to build configs.
        monkeypatch.setattr(
            "megatron.training.utils.has_nvrx_checkpointing_async_support", lambda: True
        )

    return set_size


@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_recipe_validates_serializes_and_finalizes(
    name, world_size, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    launch_size(world_size)
    recipe = getattr(nemotron_3, name)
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
    "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_fsdp_config": (NANO_ID, True),
    "nemotron_3_super_pretrain_16gpu_h100_bf16_config": (SUPER_ID, False),
    "nemotron_3_super_pretrain_64gpu_h100_bf16_config": (SUPER_ID, False),
    "nemotron_3_super_pretrain_64gpu_gb200_bf16_config": (SUPER_ID, False),
    "nemotron_3_ultra_pretrain_24gpu_h100_bf16_config": (ULTRA_ID, False),
    "nemotron_3_ultra_pretrain_256gpu_h100_bf16_fsdp_config": (ULTRA_ID, False),
    "nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config": (ULTRA_ID, False),
    "nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config": (ULTRA_ID, False),
}


@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_recipe_model_comes_from_bridge_hf_config(name, world_size, hf_config_reads):
    cfg = getattr(nemotron_3, name)()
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
    cfg = getattr(nemotron_3, name)()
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
    "nemotron_3_ultra_pretrain_24gpu_h100_bf16_config": (
        (3072, 1),
        39735,
        8192,
        (2.5e-4, 2.5e-4),
        ("constant", 0, 39735),
        True,
        False,
        0.014,
    ),
    "nemotron_3_ultra_pretrain_256gpu_h100_bf16_fsdp_config": (
        (512, 1),
        39735,
        8192,
        (2.5e-4, 2.5e-4),
        ("constant", 0, 39735),
        True,
        True,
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
    cfg = getattr(nemotron_3, name)()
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
    cfg = getattr(nemotron_3, name)()
    cfg.finalize()
    model, optimizer = cfg.model.transformer, cfg.optimizer
    assert model.fp8 is None and model.fp4 is None
    te_holds_master_weights = optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8
    assert te_holds_master_weights is optimizer.use_precision_aware_optimizer


def test_super_64gpu_h100_recipe_pads_experts_to_capacity(launch_size):
    """Bridge's 64-GPU Super recipe drops tokens beyond 1.1x expert capacity."""
    launch_size(64)
    cfg = nemotron_3.nemotron_3_super_pretrain_64gpu_h100_bf16_config()
    cfg.finalize()
    model = cfg.model.transformer
    assert model.moe_expert_capacity_factor == 1.10 and model.moe_pad_expert_input_to_capacity
    assert cfg.optimizer.main_grads_dtype is torch.bfloat16
    assert cfg.optimizer.main_params_dtype is torch.float16


@pytest.mark.parametrize(
    "variant,base",
    [
        (
            "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config",
            "nemotron_3_5_lightning_pretrain_config",
        ),
        (
            "nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_fsdp_config",
            "nemotron_3_5_lightning_pretrain_config",
        ),
    ],
)
def test_gb200_lightning_keeps_h100_convergence_contract(variant, base):
    variant_cfg, base_cfg = getattr(nemotron_3, variant)(), getattr(nemotron_3, base)()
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
    cfg = getattr(nemotron_3, deterministic)()
    expected = getattr(nemotron_3, base)().to_dict()
    expected["model"]["transformer"].update(
        deterministic_mode=True,
        cross_entropy_loss_fusion=False,
        moe_router_aux_loss_fusion=False,
        tp_comm_overlap=False,
    )
    assert cfg.to_dict() == expected


@pytest.mark.parametrize("name,world_size", RECIPE_PARAMS)
def test_runner_dry_run_validates_recipe(name, world_size, launch_size, capsys):
    from examples.bridge.recipes import run_recipe

    launch_size(world_size)
    # The module docstring's launch line names the text forward step explicitly.
    run_recipe.main(
        [
            "--recipe",
            f"megatron.bridge.recipes.nemotron_3:{name}",
            "--forward-step",
            TEXT_FORWARD_STEP,
            "--dry-run",
        ]
    )
    assert "Recipe config (not finalized)" in capsys.readouterr().out
