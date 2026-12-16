# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Nemotron-3 Nano Omni CORD-v2 SFT recipes build, serialize and finalize as native MLM configs."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import NemotronHConfig

from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
from megatron.bridge.models.nemotron.nemotron_omni import NemotronOmniModelConfig
from megatron.bridge.models.nemotron.nemotron_omni.recipes.h100 import nemotron_omni
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.forward_steps.vlm_step import forward_step as vlm_step

HF_ID = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
HF_REVISION = "24e67ea000b7c2837fc8f9488aa2008524fac8ba"
CORD_V2_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
# config.json of HF_ID at HF_REVISION.
HF_CONFIG_FIXTURE = "nemotron_3_nano_omni_30b_a3b_24e67ea0_config.json"
CHECKPOINT_VOCAB = 131072

# (recipe name, GPUs it is written for)
RECIPES = {
    "nemotron_omni_cord_v2_sft_4gpu_h100_bf16_config": 4,
    "nemotron_omni_cord_v2_sft_8gpu_h100_bf16_config": 8,
}
RECIPE_PARAMS = [pytest.param(name, size, id=name) for name, size in RECIPES.items()]


class _ConfigView(SimpleNamespace):
    """Attribute view of a config.json section, with the ``to_dict()`` the bridge calls."""

    def to_dict(self):
        return dict(vars(self))


def _release_config():
    """Build the release config without its repository code.

    The release's own config class wraps ``llm_config`` in its copy of ``NemotronHConfig`` and the
    vision and sound sections in small config classes; here they are Transformers' native
    ``NemotronHConfig`` and attribute views.
    """
    raw = json.loads((Path(__file__).parent / "fixtures" / HF_CONFIG_FIXTURE).read_text())
    sections = ("llm_config", "vision_config", "sound_config")
    config = _ConfigView(**{key: value for key, value in raw.items() if key not in sections})
    config.llm_config = NemotronHConfig.from_dict(raw["llm_config"])
    config.vision_config = _ConfigView(**raw["vision_config"])
    config.sound_config = _ConfigView(**raw["sound_config"])
    return config


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the release config locally and record how each recipe asks for it."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("revision"), kwargs.get("trust_remote_code")))
        return _release_config()

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


def _finalized(name, monkeypatch):
    monkeypatch.setattr(container, "safe_get_world_size", lambda: RECIPES[name])
    restored = PretrainConfigContainer.from_dict(getattr(nemotron_omni, name)().to_dict())
    restored.finalize()
    return restored


@pytest.mark.parametrize("name,size", RECIPE_PARAMS)
def test_recipe_validates_serializes_and_finalizes(
    name, size, hf_config_reads, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(container, "safe_get_world_size", lambda: size)
    cfg = getattr(nemotron_omni, name)()
    # Like Bridge, the recipe reads the pinned release config, which is repository code.
    assert hf_config_reads == [(HF_ID, HF_REVISION, True)]
    assert type(cfg.model) is NemotronOmniModelConfig
    # The recipe runner trains with the VLM step, which reads its own batch on every rank.
    from examples.bridge.recipes.run_recipe import _resolve_forward_step

    assert _resolve_forward_step(cfg.forward_step) is vlm_step
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    assert getattr(nemotron_omni, name)().to_dict() == before  # Fresh config sections per call.

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert type(restored.model) is NemotronOmniModelConfig
    assert restored.model.seq_length == restored.data.dataset.seq_length == 4096
    train = restored.train
    assert (
        train.global_batch_size % (train.micro_batch_size * restored.get_data_parallel_size()) == 0
    )
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("name,size", RECIPE_PARAMS)
def test_recipes_fine_tune_on_pinned_cord_v2_with_the_checkpoint_vocabulary(
    name, size, monkeypatch
):
    cfg = _finalized(name, monkeypatch)
    dataset = cfg.data.dataset
    assert isinstance(dataset, DirectHFSFTDatasetConfig)
    assert dataset.source.dataset_name == "cord_v2"
    assert dataset.source.load_kwargs == {"revision": CORD_V2_REVISION}
    assert isinstance(dataset.preprocessing, ChatSFTPreprocessingConfig)
    assert dataset.hf_processor_path == HF_ID
    assert dataset.hf_processor_kwargs == {"revision": HF_REVISION}
    assert dataset.trust_remote_code is True
    # Native loaders take fixed-width rows; in-batch packing would be rejected at dataset build.
    dataset.check_native_packing()
    assert not dataset.enable_in_batch_packing
    assert cfg.data.dataloader.dataloader_type in dataset.allowed_dataloader_types
    assert cfg.data.dataloader.num_workers == 2
    assert not cfg.data.dataloader.persistent_workers
    # The null tokenizer's 32000 tokens must not resize the model: the processor tokenizes, and the
    # pretrained checkpoint has the full vocabulary.
    cfg.tokenizer.padded_vocab_size = 32000
    resolve_tokenizer_vocab_size(cfg)
    assert cfg.tokenizer.tokenizer_type == "NullTokenizer"
    assert cfg.model.vocab_size == CHECKPOINT_VOCAB and not cfg.model.should_pad_vocab


@pytest.mark.parametrize("name,size", RECIPE_PARAMS)
def test_recipes_keep_bridge_convergence_settings(name, size, monkeypatch):
    cfg = _finalized(name, monkeypatch)
    model, transformer = cfg.model, cfg.model.transformer
    # Image-only fine-tuning: frozen vision encoder, trainable projector and language model, no
    # sound modules, one frame per RADIO patch (the checkpoint config says 2).
    assert model.freeze_vision_model and not model.freeze_vision_projection
    assert not model.freeze_language_model
    assert not model.has_sound and model.freeze_sound_encoder
    assert model.temporal_patch_dim == 1
    assert (cfg.train.train_iters, cfg.train.global_batch_size) == (2000, 64)
    assert cfg.train.manual_gc and cfg.train.manual_gc_interval == 100
    assert (cfg.validation.eval_interval, cfg.validation.eval_iters) == (200, 0)
    optimizer, scheduler = cfg.optimizer, cfg.scheduler
    assert (optimizer.lr, optimizer.min_lr) == (6e-6, 6e-7)
    assert (optimizer.adam_beta1, optimizer.adam_beta2) == (0.9, 0.95)
    assert (scheduler.lr_warmup_iters, scheduler.lr_decay_style) == (50, "cosine")
    # Bridge's optimizer helper keeps a constant 0.033 weight decay through its scheduler.
    assert scheduler.start_weight_decay == scheduler.end_weight_decay == 0.033
    assert scheduler.weight_decay_incr_style == "constant"
    assert cfg.ddp.use_distributed_optimizer and not cfg.ddp.average_in_collective
    assert cfg.ddp.data_parallel_sharding_strategy == "optim_grads_params"
    assert cfg.rng.seed == 1234
    assert transformer.sequence_parallel and transformer.bf16
    assert transformer.moe_router_force_load_balancing is False
    assert transformer.moe_expert_capacity_factor is None


def test_4gpu_recipe_layout_and_fp32_optimizer_state(monkeypatch):
    cfg = _finalized("nemotron_omni_cord_v2_sft_4gpu_h100_bf16_config", monkeypatch)
    transformer = cfg.model.transformer
    assert (transformer.tensor_model_parallel_size, transformer.expert_model_parallel_size) == (
        4,
        1,
    )
    assert cfg.train.micro_batch_size == 1
    assert transformer.attention_backend.name == "flash"
    assert (
        transformer.cross_entropy_loss_fusion and transformer.cross_entropy_fusion_impl == "native"
    )
    assert transformer.recompute_granularity is None
    assert not cfg.optimizer.use_precision_aware_optimizer
    assert cfg.ddp.grad_reduce_in_fp32 and cfg.mixed_precision.grad_reduce_in_fp32


def test_8gpu_recipe_layout_and_precision_aware_adam(monkeypatch):
    cfg = _finalized("nemotron_omni_cord_v2_sft_8gpu_h100_bf16_config", monkeypatch)
    transformer = cfg.model.transformer
    assert (transformer.tensor_model_parallel_size, transformer.expert_model_parallel_size) == (
        2,
        8,
    )
    assert transformer.expert_tensor_parallel_size == 1 and cfg.train.micro_batch_size == 4
    assert (transformer.moe_token_dispatcher_type, transformer.moe_flex_dispatcher_backend) == (
        "flex",
        "hybridep",
    )
    assert transformer.moe_flex_dispatcher_num_sms == 16
    assert transformer.moe_hybridep_pad_uneven_dispatch_inputs
    assert not transformer.moe_shared_expert_overlap
    assert transformer.attention_backend.name == "fused"
    assert transformer.cross_entropy_fusion_impl == "te"
    assert transformer.use_fused_weighted_squared_relu and transformer.moe_router_fusion
    assert transformer.recompute_granularity == "selective"
    assert transformer.recompute_modules == ["moe", "layernorm"]
    optimizer = cfg.optimizer
    assert optimizer.use_precision_aware_optimizer and not optimizer.store_param_remainders
    assert optimizer.main_grads_dtype == torch.bfloat16
    assert optimizer.main_params_dtype == torch.float16
    assert optimizer.exp_avg_dtype == optimizer.exp_avg_sq_dtype == torch.bfloat16
    assert (
        not optimizer.overlap_param_gather
        and not optimizer.overlap_param_gather_with_optimizer_step
    )
    assert not cfg.ddp.overlap_grad_reduce
    assert not cfg.ddp.grad_reduce_in_fp32 and not cfg.mixed_precision.grad_reduce_in_fp32


def test_8gpu_recipe_keeps_the_4gpu_objective(monkeypatch):
    four = _finalized("nemotron_omni_cord_v2_sft_4gpu_h100_bf16_config", monkeypatch).to_dict()
    eight = _finalized("nemotron_omni_cord_v2_sft_8gpu_h100_bf16_config", monkeypatch).to_dict()
    # Finalize aligns the in-batch packing pad to the layout's TP (neither recipe packs) and sets
    # the evaluation micro batch from the training one.
    for cfg in (four, eight):
        del cfg["data"]["dataset"]["in_batch_packing_pad_to_multiple_of"]
        del cfg["validation"]["eval_micro_batch_size"]
    for section in ("data", "scheduler", "tokenizer", "rng", "validation"):
        assert eight[section] == four[section], section
    for key in ("train_iters", "global_batch_size"):
        assert eight["train"][key] == four["train"][key], key
    for key in (
        "lr",
        "min_lr",
        "adam_beta1",
        "adam_beta2",
        "adam_eps",
        "weight_decay",
        "clip_grad",
    ):
        assert eight["optimizer"][key] == four["optimizer"][key], key


def test_run_recipe_dry_run(capsys):
    from examples.bridge.recipes import run_recipe

    run_recipe.main(
        [
            "--recipe",
            "megatron.bridge.models.nemotron.nemotron_omni.recipes.h100.nemotron_omni"
            ":nemotron_omni_cord_v2_sft_4gpu_h100_bf16_config",
            "--dry-run",
            "train.train_iters=50",
        ]
    )
    from megatron.core._rank_utils import safe_get_rank

    if safe_get_rank() == 0:
        output = capsys.readouterr().out
        assert "NemotronOmniModelConfig" in output
        assert "'train_iters': 50" in output
