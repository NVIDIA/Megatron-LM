# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Verify Gemma 4 VL LoRA configuration and adapter selection offline."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import Gemma4Config, PretrainedConfig

from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_config import Gemma4VLModelConfig
from megatron.bridge.models.gemma.gemma_vl.recipes.h100 import gemma4_vl
from megatron.core.transformer.peft.utils import is_grouped_expert_linear
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.forward_steps.vlm_step import forward_step as vlm_step
from megatron.training.peft import LoRAConfig
from megatron.training.peft.utils import selected_components

HF_ID = "google/gemma-4-26B-A4B-it"
# The checkpoint's config.json. The recipe pins no revision, as Bridge's does; the fixture was
# copied at the revision in its file name.
HF_CONFIG = Path(__file__).parent / "fixtures" / "gemma4_26b_a4b_it_4d7ae498_config.json"
PEFT_RECIPE = "gemma4_vl_26b_peft_4gpu_h100_bf16_config"
PEFT_WORLD_SIZE = 4
BASE_CHECKPOINT = "/checkpoints/gemma-4-26B-A4B-it"


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the checkpoint's Hugging Face config locally and record each read's options."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("trust_remote_code"), kwargs.get("revision")))
        config = Gemma4Config.from_dict(json.loads(HF_CONFIG.read_text()))
        config._name_or_path = str(path)
        return config

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture
def peft_launch_size(monkeypatch):
    """Finalize against the 4 GPUs the LoRA recipe trains on, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: PEFT_WORLD_SIZE)


def _plain(value):
    """Return a config dict with its Hugging Face sub-configs as plain dicts.

    Gemma 4's text config refuses ``==``: its per-layer attributes raise when read for the whole
    model, as they do in Bridge.
    """
    if isinstance(value, PretrainedConfig):
        return value.to_dict()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_plain(item) for item in value)
    return value


def test_peft_recipe_needs_its_base_and_round_trips_its_adapters(
    peft_launch_size, hf_config_reads, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cfg = gemma4_vl.gemma4_vl_26b_peft_4gpu_h100_bf16_config()
    assert type(cfg.model) is Gemma4VLModelConfig
    assert hf_config_reads == [(HF_ID, False, None)]
    from examples.bridge.recipes.run_recipe import _resolve_forward_step

    assert _resolve_forward_step(cfg.forward_step) is vlm_step
    # The adapters train on a frozen base that the launch supplies.
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert _plain(cfg.to_dict()) == _plain(before)
    fresh = gemma4_vl.gemma4_vl_26b_peft_4gpu_h100_bf16_config()
    fresh.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    assert _plain(fresh.to_dict()) == _plain(before)

    # Checkpoints store the adapter settings with the model config, for resuming.
    cfg.to_yaml(str(tmp_path / "run_config.yaml"))
    restored = PretrainConfigContainer.from_yaml(str(tmp_path / "run_config.yaml"))
    assert _plain(restored.to_dict()) == _plain(before)
    assert isinstance(restored.model.peft, LoRAConfig) and restored.model.peft == cfg.model.peft
    restored.finalize()
    assert restored.get_data_parallel_size() == 2
    assert restored.model.seq_length == restored.data.dataset.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


# Megatron-Core module paths of one Gemma 4 decoder layer inside Gemma4VLModel.
LANGUAGE_MODEL_ADAPTED = [
    "language_model.decoder.layers.0.self_attention.linear_qkv",
    "language_model.decoder.layers.0.self_attention.linear_proj",
    "language_model.decoder.layers.0.mlp.shared_experts.linear_fc1",
    "language_model.decoder.layers.0.mlp.shared_experts.linear_fc2",
    "language_model.decoder.layers.0.mlp.experts.linear_fc1",
    "language_model.decoder.layers.0.mlp.experts.linear_fc2",
]
LANGUAGE_MODEL_FROZEN = [
    "language_model.embedding.word_embeddings",
    "language_model.decoder.layers.0.mlp.router",
    "language_model.output_layer",
]


def test_peft_recipe_adapts_only_the_language_model_projections(hf_config_reads):
    from transformers import AutoModel
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder

    cfg = gemma4_vl.gemma4_vl_26b_peft_4gpu_h100_bf16_config()
    lora = cfg.model.peft
    lora.validate()
    for path in LANGUAGE_MODEL_ADAPTED:
        assert selected_components(lora, path)[0], path
    for path in LANGUAGE_MODEL_FROZEN:
        assert not selected_components(lora, path)[0], path
    # The routed experts' grouped projections take one adapter pair shared by the experts of
    # each expert-parallel rank, as Bridge's LoRA does.
    experts = [path for path in LANGUAGE_MODEL_ADAPTED if is_grouped_expert_linear(path)]
    assert [path.rsplit(".", 2)[-2] for path in experts] == ["experts", "experts"]
    assert lora.share_expert_adapters and not lora.experts_shared_outer_loras

    # The model builds its vision tower and projection from Hugging Face modules: no adapters.
    transformer = cfg.model.transformer
    with torch.device("meta"):
        modules = {
            "vision_tower": AutoModel.from_config(transformer.vision_config),
            "embed_vision": Gemma4MultimodalEmbedder(
                transformer.vision_config, transformer.text_config
            ),
        }
    linears = [
        f"{prefix}.{name}"
        for prefix, module in modules.items()
        for name, child in module.named_modules()
        if isinstance(child, torch.nn.Linear)
    ]
    assert len(linears) > 100
    assert [path for path in linears if selected_components(lora, path)[0]] == []


def test_peft_recipe_keeps_its_lr_horizon_when_a_run_is_shortened(peft_launch_size):
    cfg = gemma4_vl.gemma4_vl_26b_peft_4gpu_h100_bf16_config()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    cfg.train.train_iters = 20
    cfg.finalize()
    # Bridge's cosine schedule decays over 50 iterations whatever the run's length.
    assert cfg.scheduler.lr_decay_iters == 50


def test_runner_dry_run_validates_peft_recipe_with_its_base(peft_launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    run_recipe.main(
        [
            "--recipe",
            f"{gemma4_vl.__name__}:{PEFT_RECIPE}",
            "--dry-run",
            f"checkpoint.pretrained_checkpoint={BASE_CHECKPOINT}",
        ]
    )
    output = capsys.readouterr().out
    assert "Recipe config (not finalized)" in output
    assert "LoRAConfig" in output and BASE_CHECKPOINT in output
