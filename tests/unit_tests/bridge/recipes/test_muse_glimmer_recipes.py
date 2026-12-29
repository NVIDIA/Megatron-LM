# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Muse Glimmer 30B image-text recipes, LoRA included, build, serialize and finalize as native
MLM configs, offline."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.models.muse.muse_glimmer import (
    MuseGlimmerConfig,
    MuseGlimmerModelConfig,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)
from megatron.bridge.models.muse.muse_glimmer.modeling.model import (
    MuseGlimmerVisionAdapter,
    MuseGlimmerVisionModel,
)
from megatron.bridge.models.muse.muse_glimmer.recipes.h100 import muse_glimmer
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.peft import LoRAConfig
from megatron.training.peft.transform import apply_lora

pytestmark = pytest.mark.unit

HF_ID = "meta-models/Muse-Glimmer-30B"
REVISION = "f84ecc3a0ea984a4c04542a84269e3d065350a6e"
CORD_V2_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
PRETRAIN = "muse_glimmer_30b_pretrain_32gpu_h100_bf16_multimodal_config"
SFT = "muse_glimmer_30b_sft_32gpu_h100_bf16_config"
# Recipe -> decoder layers per pipeline stage.
RECIPES = {PRETRAIN: (9, 15, 15, 13), SFT: (20, 32)}
GPUS = 32
PEFT = "muse_glimmer_30b_peft_8gpu_h100_bf16_config"
PEFT_GPUS = 8
# The LoRA recipe leaves the frozen base to the launch command; native PEFT validates that it is set.
BASE_CHECKPOINT = "/checkpoints/muse-glimmer-30b"
VLM_FORWARD_STEP = "megatron.training.forward_steps.vlm_step:forward_step"
NUM_LAYERS = 52
VISION_LAYERS = 50


def _muse_glimmer_hf_config():
    """Muse-Glimmer-30B's Hugging Face config at the release's sizes: every fourth decoder layer
    uses full attention without RoPE, every fourth vision layer full attention."""
    text_config = MuseGlimmerTextConfig(
        vocab_size=202048,
        hidden_size=6656,
        intermediate_size=19968,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        layer_types=[
            "full_attention" if layer % 4 == 3 else "sliding_attention"
            for layer in range(NUM_LAYERS)
        ],
        layer_rope_theta=[0 if layer % 4 == 3 else 500000.0 for layer in range(NUM_LAYERS)],
        rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
        sliding_window=2048,
        max_position_embeddings=131072,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
        bos_token_id=200000,
        eos_token_id=200001,
        tie_word_embeddings=False,
    )
    vision_config = MuseGlimmerVisionConfig(
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=VISION_LAYERS,
        num_attention_heads=16,
        layer_types=[
            "full_attention" if layer % 4 == 3 else "window_attention"
            for layer in range(VISION_LAYERS)
        ],
        patch_size=14,
        patch_temporal=2,
        merge_size=2,
        max_position_embeddings=1024,
        pos_emb_height=32,
        pos_emb_width=32,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
    )
    return MuseGlimmerConfig(
        architectures=["MuseGlimmerForConditionalGeneration"],
        text_config=text_config,
        vision_config=vision_config,
        out_hidden_size=6144,
        projector_hidden_size=4096,
        image_token_id=200092,
        video_token_id=200091,
        dtype="bfloat16",
    )


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch):
    """Serve the Hugging Face config locally and record each read's path and options."""
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("trust_remote_code"), kwargs.get("revision")))
        return _muse_glimmer_hf_config()

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture(params=list(RECIPES))
def recipe(request, monkeypatch):
    """A recipe, finalized against the GPUs it is written for, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: GPUS)
    build = getattr(muse_glimmer, request.param)
    return SimpleNamespace(name=request.param, build=build, stages=RECIPES[request.param])


@pytest.fixture
def peft_recipe(monkeypatch):
    """The LoRA recipe, finalized against the 8 GPUs it is written for."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: PEFT_GPUS)
    return SimpleNamespace(name=PEFT, build=getattr(muse_glimmer, PEFT))


def test_recipe_validates_serializes_and_finalizes(recipe, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = recipe.build()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is MuseGlimmerModelConfig
    assert cfg.forward_step == VLM_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert recipe.build().to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    assert isinstance(restored.data.dataset, DirectHFSFTDatasetConfig)
    assert restored.get_data_parallel_size() == 2
    assert restored.model.seq_length == restored.data.dataset.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


def test_recipe_reads_the_pinned_hub_config(recipe, hf_config_reads):
    recipe.build()
    # Like Bridge, the recipe reads the pinned revision, without remote code.
    assert hf_config_reads == [(HF_ID, False, REVISION)]


def test_recipe_splits_its_decoder_layers_over_the_stages(recipe):
    cfg = recipe.build()
    cfg.finalize()
    stages = cfg.model.hybrid_layer_pattern.split("|")
    assert tuple(len(stage) for stage in stages) == recipe.stages
    assert cfg.model.transformer.pipeline_model_parallel_size == len(recipe.stages)
    assert cfg.model.transformer.num_layers == NUM_LAYERS


def test_recipe_trains_every_part_on_cord_v2_images(recipe):
    cfg = recipe.build()
    assert not cfg.model.freeze_language_model
    assert not cfg.model.freeze_vision_model
    assert not cfg.model.freeze_vision_projection
    assert cfg.model.recompute_vision_layers
    assert cfg.model.vision.num_hidden_layers == VISION_LAYERS
    dataset = cfg.data.dataset
    assert isinstance(dataset, DirectHFSFTDatasetConfig)
    assert dataset.source.dataset_name == "cord_v2"
    assert dataset.source.split == "train"
    assert dataset.source.load_kwargs == {"revision": CORD_V2_REVISION}
    assert dataset.hf_processor_path == HF_ID
    assert dataset.hf_processor_kwargs == {"revision": REVISION, "max_image_tokens": 256}
    assert not dataset.do_validation
    assert not dataset.do_test
    assert cfg.data.dataloader.num_workers == 4
    assert cfg.tokenizer.tokenizer_type == "NullTokenizer"


# Bridge's finalized values (c935cf135) for the architecture, convergence and execution settings.
# Where Bridge's runtime overrides a stored field, this has the value that takes effect: its
# scheduler's weight decay.
SHARED = {
    "train.train_iters": 100,
    "train.manual_gc": True,
    "train.manual_gc_interval": 10,
    "validation.eval_interval": 0,
    "validation.eval_iters": 0,
    "optimizer.min_lr": 0.0,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-8,
    "optimizer.clip_grad": 1.0,
    "optimizer.weight_decay": 0.033,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.use_distributed_optimizer": True,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_decay_iters": 100,
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.use_distributed_optimizer": True,
    "ddp.grad_reduce_in_fp32": True,
    "ddp.overlap_grad_reduce": False,
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": True,
    "ddp.data_parallel_sharding_strategy": "optim_grads_params",
    "ddp.check_for_nan_in_grad": True,
    "logger.log_interval": 1,
    "logger.log_throughput": True,
    "checkpoint.load": None,
    "model.seq_length": 4096,
    "model.vocab_size": 202048,
    "model.share_embeddings_and_output_weights": False,
    "model.transformer.hidden_size": 6656,
    "model.transformer.ffn_hidden_size": 19968,
    "model.transformer.num_attention_heads": 32,
    "model.transformer.num_query_groups": 2,
    "model.transformer.window_size": (2047, 0),
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.cp_comm_type": "p2p",
    "model.transformer.sequence_parallel": True,
    "model.transformer.transformer_impl": "transformer_engine",
    "model.transformer.attention_backend": AttnBackend.auto,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "native",
    "model.transformer.recompute_granularity": "selective",
    "model.transformer.recompute_modules": ["core_attn"],
    "model.transformer.deterministic_mode": False,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.fp8": None,
    "tokenizer.vocab_size": 32000,
}
EXPECTED = {
    PRETRAIN: {
        "train.global_batch_size": 1024,
        "train.micro_batch_size": 2,
        "optimizer.lr": 3e-4,
        "optimizer.use_precision_aware_optimizer": True,
        "scheduler.lr_warmup_iters": 40,
        "checkpoint.save_interval": 50,
        "checkpoint.save_optim": True,
        "checkpoint.save_rng": True,
        "rng.seed": 1234,
        "model.transformer.tensor_model_parallel_size": 4,
        "model.transformer.pipeline_model_parallel_size": 4,
    },
    SFT: {
        "train.global_batch_size": 8,
        "train.micro_batch_size": 1,
        "optimizer.lr": 5e-6,
        "optimizer.use_precision_aware_optimizer": False,
        "scheduler.lr_warmup_iters": 10,
        "checkpoint.save_interval": 100,
        "checkpoint.save_optim": False,
        "checkpoint.save_rng": False,
        "rng.seed": 5678,
        "model.transformer.tensor_model_parallel_size": 8,
        "model.transformer.pipeline_model_parallel_size": 2,
    },
}


def _value(cfg, dotted):
    value = cfg
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


def test_finalized_recipe_matches_bridge(recipe):
    cfg = recipe.build()
    cfg.finalize()
    expected = {**SHARED, **EXPECTED[recipe.name]}
    actual = {key: _value(cfg, key) for key in expected}
    assert actual == expected


def test_shorter_run_keeps_the_decay_horizon(recipe):
    cfg = recipe.build()
    cfg.train.train_iters = 50
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 100


@pytest.mark.parametrize("rank", [0, 1])
def test_runner_dry_run_validates_recipe(recipe, rank, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    run_recipe.main(["--recipe", f"{muse_glimmer.__name__}:{recipe.name}", "--dry-run"])
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


def test_runner_trains_with_the_vlm_step(recipe):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import vlm_step

    cfg = recipe.build()
    # As in Bridge: every rank reads its own image-text batch.
    assert run_recipe._resolve_forward_step(cfg.forward_step) is vlm_step.forward_step


def test_peft_recipe_needs_its_frozen_base(peft_recipe):
    cfg = peft_recipe.build()
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    cfg.validate()


def test_peft_recipe_validates_serializes_and_finalizes(peft_recipe, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = peft_recipe.build()
    assert type(cfg.model) is MuseGlimmerModelConfig
    assert cfg.forward_step == VLM_FORWARD_STEP
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    # The adapter settings serialize with the model config.
    assert isinstance(restored.model.peft, LoRAConfig)
    assert restored.model.peft == cfg.model.peft
    restored.finalize()
    assert isinstance(restored.data.dataset, DirectHFSFTDatasetConfig)
    # One node holds every decoder layer of the frozen base.
    assert restored.model.transformer.pipeline_model_parallel_size == 1
    assert restored.model.transformer.num_layers == NUM_LAYERS
    assert restored.get_data_parallel_size() == 1
    assert restored.model.seq_length == restored.data.dataset.seq_length == 8192
    assert not (tmp_path / "megatron_experiments").exists()


def test_peft_recipe_reads_the_pinned_hub_config(peft_recipe, hf_config_reads):
    cfg = peft_recipe.build()
    # Like Bridge, the recipe reads the pinned revision, without remote code, for the model and
    # for the processor.
    assert hf_config_reads == [(HF_ID, False, REVISION)]
    assert cfg.data.dataset.hf_processor_kwargs["revision"] == REVISION


def test_peft_adapts_no_vision_module(peft_recipe):
    """The vision tower and projector name their projections differently from the decoder, so the
    recipe's targets match none of them and LoRA leaves them frozen."""
    cfg = peft_recipe.build()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    cfg.finalize()
    cfg.model.transformer.init_model_with_meta_device = True
    towers = nn.Module()
    with torch.device("meta"):
        towers.vision_tower = MuseGlimmerVisionModel(cfg.model.vision, cfg.model.transformer)
        towers.vision_adapter = MuseGlimmerVisionAdapter(cfg.model)
        towers.vision_projection = nn.Linear(
            cfg.model.projector_hidden_size, cfg.model.transformer.hidden_size, bias=False
        )
    with pytest.raises(ValueError, match="No modules matched LoRA targets"):
        apply_lora(towers, cfg.model.peft, pg_collection=None)
    assert not any(parameter.requires_grad for parameter in towers.parameters())


def test_shorter_peft_run_keeps_the_decay_horizon(peft_recipe):
    cfg = peft_recipe.build()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    cfg.train.train_iters = 50
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 100


def test_runner_applies_the_base_override_before_validating(peft_recipe, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import vlm_step

    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    recipe = f"{muse_glimmer.__name__}:{peft_recipe.name}"
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        run_recipe.main(["--recipe", recipe, "--dry-run"])
    base = f"checkpoint.pretrained_checkpoint={BASE_CHECKPOINT}"
    run_recipe.main(["--recipe", recipe, "--dry-run", base])
    assert "Recipe config (not finalized)" in capsys.readouterr().out
    cfg = peft_recipe.build()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is vlm_step.forward_step
