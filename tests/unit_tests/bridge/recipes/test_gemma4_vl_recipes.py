# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Gemma 4 VL SFT recipe builds, serializes and finalizes as a native MLM config, offline."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import Gemma4Config, PretrainedConfig

from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_config import Gemma4VLModelConfig
from megatron.bridge.models.gemma.gemma_vl.recipes.h100 import gemma4_vl
from megatron.core.transformer.enums import AttnBackend
from megatron.training.argument_utils import resolve_tokenizer_vocab_size
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.forward_steps.vlm_step import forward_step as vlm_step

HF_ID = "google/gemma-4-26B-A4B-it"
# The checkpoint's config.json. The recipe pins no revision, as Bridge's does; the fixture was
# copied at the revision in its file name.
HF_CONFIG = Path(__file__).parent / "fixtures" / "gemma4_26b_a4b_it_4d7ae498_config.json"
RECIPE = "gemma4_vl_26b_sft_8gpu_h100_bf16_config"
WORLD_SIZE = 8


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
def launch_size(monkeypatch):
    """Finalize against the 8 GPUs the recipe trains on, not this test's ranks."""
    monkeypatch.setattr(container, "safe_get_world_size", lambda: WORLD_SIZE)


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


def _finalized():
    cfg = gemma4_vl.gemma4_vl_26b_sft_8gpu_h100_bf16_config()
    cfg.finalize()
    return cfg


def test_recipe_validates_serializes_and_finalizes(
    launch_size, hf_config_reads, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cfg = gemma4_vl.gemma4_vl_26b_sft_8gpu_h100_bf16_config()
    # The vision-language model the checkpoint describes, which reads only the Hub config.
    assert type(cfg.model) is Gemma4VLModelConfig
    assert hf_config_reads == [(HF_ID, False, None)]
    # The recipe runner trains with the VLM step, which reads its own batch on every rank.
    from examples.bridge.recipes.run_recipe import _resolve_forward_step

    assert _resolve_forward_step(cfg.forward_step) is vlm_step
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert _plain(cfg.to_dict()) == _plain(before)
    # Every call builds fresh config sections.
    assert _plain(gemma4_vl.gemma4_vl_26b_sft_8gpu_h100_bf16_config().to_dict()) == _plain(before)

    # Checkpoints store the run config as YAML, Hugging Face sub-configs through their dicts.
    cfg.to_yaml(str(tmp_path / "run_config.yaml"))
    restored = PretrainConfigContainer.from_yaml(str(tmp_path / "run_config.yaml"))
    assert _plain(restored.to_dict()) == _plain(before)
    restored.finalize()
    assert type(restored.model) is Gemma4VLModelConfig
    assert restored.get_data_parallel_size() == 2
    assert restored.model.seq_length == restored.data.dataset.seq_length == 4096
    assert not (tmp_path / "megatron_experiments").exists()


def test_recipe_fine_tunes_on_cord_v2_with_the_checkpoint_vocabulary(launch_size):
    cfg = _finalized()
    dataset = cfg.data.dataset
    assert isinstance(dataset, DirectHFSFTDatasetConfig)
    assert dataset.source.dataset_name == "cord_v2"
    assert isinstance(dataset.preprocessing, ChatSFTPreprocessingConfig)
    assert dataset.hf_processor_path == HF_ID
    # Native loaders take fixed-width rows; in-batch packing would be rejected at dataset build.
    dataset.check_native_packing()
    assert cfg.data.dataloader.dataloader_type in dataset.allowed_dataloader_types
    # The null tokenizer's 32000 tokens must not resize the model: the pretrained checkpoint has
    # the full Gemma 4 vocabulary.
    cfg.tokenizer.padded_vocab_size = 32000
    resolve_tokenizer_vocab_size(cfg)
    assert cfg.tokenizer.tokenizer_type == "NullTokenizer"
    assert cfg.model.vocab_size == 262144 and not cfg.model.should_pad_vocab


# Bridge's finalized values (c935cf135, after its launcher's syncs and runtime_config_update) for
# the architecture, convergence and execution settings. Bridge's optimizer keeps weight decay 0.1,
# but its scheduler applies a constant 0.033.
EXPECTED = {
    "train.train_iters": 40,
    "train.global_batch_size": 32,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "train.manual_gc_interval": 100,
    "validation.eval_interval": 10,
    "validation.eval_iters": 5,
    "data.dataset.seq_length": 4096,
    "data.dataset.hf_processor_path": "google/gemma-4-26B-A4B-it",
    "data.dataset.source.dataset_name": "cord_v2",
    "data.dataset.enable_in_batch_packing": False,
    "data.dataloader.dataloader_type": "cyclic",
    "data.dataloader.num_workers": 2,
    "data.dataloader.data_sharding": True,
    "data.dataloader.pin_memory": True,
    "data.dataloader.persistent_workers": False,
    "rng.seed": 1234,
    "optimizer.optimizer": "adam",
    "optimizer.lr": 5e-05,
    "optimizer.min_lr": 5e-06,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-08,
    "optimizer.clip_grad": 1.0,
    "optimizer.weight_decay": 0.033,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.use_precision_aware_optimizer": False,
    "optimizer.main_grads_dtype": torch.float32,
    "optimizer.main_params_dtype": torch.float32,
    "optimizer.exp_avg_dtype": torch.float32,
    "optimizer.exp_avg_sq_dtype": torch.float32,
    "optimizer.overlap_param_gather": False,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_decay_iters": 50,
    "scheduler.lr_warmup_iters": 10,
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.use_distributed_optimizer": True,
    "ddp.grad_reduce_in_fp32": True,
    "ddp.overlap_grad_reduce": False,
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": True,
    "ddp.check_for_nan_in_grad": True,
    "ddp.data_parallel_sharding_strategy": "optim_grads_params",
    "ddp.bucket_size": None,
    "dist.distributed_timeout_minutes": 90,
    "model.seq_length": 4096,
    "model.vocab_size": 262144,
    "model.freeze_language_model": False,
    "model.freeze_vision_model": True,
    "model.freeze_vision_projection": False,
    "model.transformer.num_layers": 30,
    "model.transformer.hidden_size": 2816,
    "model.transformer.num_attention_heads": 16,
    "model.transformer.num_query_groups": 8,
    "model.transformer.num_moe_experts": 128,
    "model.transformer.moe_router_topk": 8,
    "model.transformer.moe_ffn_hidden_size": 704,
    "model.transformer.moe_shared_expert_intermediate_size": 2112,
    "model.transformer.moe_aux_loss_coeff": 0.001,
    "model.transformer.moe_router_load_balancing_type": "aux_loss",
    "model.transformer.moe_token_dispatcher_type": "alltoall",
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_permute_fusion": True,
    "model.transformer.tensor_model_parallel_size": 4,
    "model.transformer.pipeline_model_parallel_size": 1,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.expert_model_parallel_size": 8,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.sequence_parallel": True,
    "model.transformer.cp_comm_type": "a2a",
    "model.transformer.transformer_impl": "transformer_engine",
    "model.transformer.attention_backend": AttnBackend.auto,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "native",
    "model.transformer.recompute_granularity": "full",
    "model.transformer.recompute_method": "uniform",
    "model.transformer.recompute_num_layers": 1,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.fp8": None,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
}


def _value(cfg, dotted):
    value = cfg
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


def test_finalized_recipe_matches_bridge(launch_size):
    cfg = _finalized()
    actual = {key: _value(cfg, key) for key in EXPECTED}
    assert actual == EXPECTED


@pytest.mark.parametrize("rank", [0, 1])
def test_runner_dry_run_validates_recipe(rank, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    run_recipe.main(["--recipe", f"{gemma4_vl.__name__}:{RECIPE}", "--dry-run"])
    output = capsys.readouterr().out
    assert ("Recipe config (not finalized)" in output) == (rank == 0)
    if rank == 0:
        assert "Gemma4VLModelConfig" in output
