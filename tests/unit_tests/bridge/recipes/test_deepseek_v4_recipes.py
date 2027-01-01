# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Verify the DeepSeek-V4 proxy recipe offline."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import DeepseekV4Config

from megatron.bridge.models.deepseek.deepseek_v4 import deepseek_v4_bridge
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_config import DeepSeekV4ModelConfig
from megatron.bridge.models.deepseek.deepseek_v4.recipes.gb200 import deepseek_v4 as gb200_recipes
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols, parse_hybrid_pattern
from megatron.training.config import PretrainConfigContainer, container

FLASH_ID = "deepseek-ai/DeepSeek-V4-Flash"
HF_FIXTURE = Path(__file__).parent / "fixtures" / "deepseek_v4_flash_60d8d707_config.json"
RECIPE = gb200_recipes.deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the Hugging Face config locally and record the requested model."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append(str(path))
        # Like Bridge, the recipe reads the repository's default revision. The config has no
        # auto_map, so it needs no remote code.
        assert kwargs.get("revision") is None and not kwargs.get("trust_remote_code")
        return DeepseekV4Config.from_dict(json.loads(HF_FIXTURE.read_text()))

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture(autouse=True)
def gpu(monkeypatch):
    """Answer the recipe's, the converter's and finalization's GPU queries as a Hopper GPU, unless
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
        for module in (gb200_recipes, deepseek_v4_bridge):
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
    """Finalize the proxy for its eight-GPU launch."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 8)


def test_recipe_validates_serializes_and_finalizes(launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = RECIPE()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is DeepSeekV4ModelConfig
    # The recipe also names the step it trains with.
    assert cfg.forward_step == "megatron.training.forward_steps.llm_step:forward_step"
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert RECIPE().to_dict() == before  # Every call builds fresh config sections.

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.to_dict() == before
    restored.finalize()
    model = restored.model.transformer
    assert restored.data.dataset_type is MockGPTDataset
    assert model.max_seq_length_per_sample == restored.data.dataset.sequence_length == 4096
    assert restored.model.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


def test_architecture_comes_from_the_hf_config(hf_config_reads):
    cfg = RECIPE()
    assert hf_config_reads == [FLASH_ID]
    assert cfg.model.extra_checkpoint_metadata == {"hf_model_id": FLASH_ID}
    model = cfg.model.transformer
    assert (model.hidden_size, model.num_attention_heads, model.num_moe_experts) == (4096, 64, 256)
    assert model.moe_router_topk_scaling_factor == 1.5
    assert model.moe_router_score_function == "sqrtsoftplus"
    assert model.mtp_hybrid_override_pattern == "WE"
    # One entry per hybrid layer of the main decoder and the MTP depth (attention, then MoE).
    assert len(model.csa_compress_ratios) == model.num_layers + 2


def test_proxy_keeps_attention_and_moe_pairs(launch_size):
    cfg = RECIPE()
    cfg.finalize()
    model = cfg.model.transformer
    main_pattern, _, mtp_pattern = cfg.model.hybrid_layer_pattern.partition(Symbols.MTP_SEPARATOR)
    assert mtp_pattern == "WE"
    assert parse_hybrid_pattern(cfg.model.hybrid_layer_pattern).mtp_num_depths == 1
    assert main_pattern == "WEWECEHECEHE"
    assert model.num_layers == len(main_pattern)
    assert model.pipeline_model_parallel_size == 1
    assert model.pipeline_model_parallel_layout is None
    # Hash-routed MoE layers read token IDs on the embedding stage.
    assert len(main_pattern) // 2 >= model.moe_num_hash_layers


@pytest.mark.parametrize("blackwell", [False, True], ids=["hopper", "blackwell"])
def test_fused_kernels_follow_the_gpu(blackwell, gpu):
    """As in Bridge, fused mHC is on only when built on Blackwell; DSA always uses cuDNN."""
    gpu(blackwell=blackwell, fused_dsa_kernels=blackwell)
    model = RECIPE().model.transformer
    assert model.use_fused_mhc is blackwell
    assert model.mhc_norm_eps_inside_sqrt is not blackwell  # Fused mHC adds eps outside the sqrt.
    assert model.dsa_kernel_backend == "cudnn"


def test_shorter_runs_keep_the_bridge_decay_horizon(launch_size):
    cfg = RECIPE()
    cfg.train.train_iters = 100
    cfg.scheduler.lr_warmup_iters = 10
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 1_000_000


def test_module_exports_its_recipes():
    assert gb200_recipes.__all__ == [RECIPE.__name__]
