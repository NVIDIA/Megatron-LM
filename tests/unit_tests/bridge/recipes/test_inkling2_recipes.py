# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Inkling 2 Small recipes build, serialize and finalize as native MLM configs, offline."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoConfig, PreTrainedTokenizerFast

pytest.importorskip("transformers", minversion="5.23")

from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.data.datasets.utils import _chat_preprocess
from megatron.bridge.models.inkling.inkling2 import Inkling2ModelConfig
from megatron.bridge.models.inkling.inkling2.inkling2_tokenizer import (
    INKLING2_BOS_TOKEN,
    INKLING2_EOS_TOKEN,
    Inkling2MegatronTokenizer,
    inkling2_tokenizer_metadata,
)
from megatron.bridge.models.inkling.inkling2.recipes.gb200 import inkling2
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.training.config import PretrainConfigContainer, container
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.peft import LoRAConfig

HF_ID = "thinkingmachines/Inkling-2-Small"
RECIPE = "inkling2_small_pretrain_128gpu_gb200_bf16_config"
# SFT recipe -> launch size, data-parallel size, decoder blocks per pipeline stage.
SFT_RECIPES = {
    "inkling2_small_sft_128gpu_gb200_bf16_config": (128, 8, [12, 12, 12, 12]),
    "inkling2_small_sft_96gpu_gb200_bf16_config": (96, 8, [16, 16, 16]),
    "inkling2_small_sft_128gpu_gb200_bf16_long_context_config": (128, 2, [12, 12, 12, 12]),
}
WORLD_SIZE = 128
TEXT_FORWARD_STEP = "megatron.training.forward_steps.llm_step:forward_step"
MULTIMODAL_RECIPE = "inkling2_small_sft_128gpu_gb200_bf16_multimodal_config"
VLM_FORWARD_STEP = "megatron.training.forward_steps.vlm_step:forward_step"
# LoRA recipe -> launch size, data-parallel size, decoder blocks per pipeline stage.
TEXT_PEFT_RECIPES = {
    "inkling2_small_peft_32gpu_gb200_bf16_config": (32, 8, [48]),
    "inkling2_small_peft_16gpu_gb200_bf16_config": (16, 8, [48]),
}
MULTIMODAL_PEFT_RECIPE = "inkling2_small_peft_32gpu_gb200_bf16_multimodal_config"
PEFT_RECIPES = {**TEXT_PEFT_RECIPES, MULTIMODAL_PEFT_RECIPE: (32, 4, [24, 24])}
# The frozen base a LoRA run loads; validation only requires one to be named.
BASE_CHECKPOINT = "/checkpoints/inkling2-small-base"
PORTED_PROCESSOR = "megatron.bridge.models.inkling.inkling2.inkling2_processor.Inkling2SFTProcessor"
# config.json of the release, thinkingmachines/Inkling-2-Small at revision 78cb6c0e.
RELEASE_CONFIG = (
    Path(__file__).parents[1] / "inkling" / "fixtures" / "inkling2_small_78cb6c0e_config.json"
)
# chat_template of the same release, and the structural tokens it renders.
RELEASE_CHAT_TEMPLATE = RELEASE_CONFIG.with_name("inkling2_small_78cb6c0e_chat_template.jinja")
CHAT_MARKERS = [
    "<|message_system|>",
    "<|message_user|>",
    "<|message_model|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
]


@pytest.fixture(autouse=True)
def hf_config_reads(monkeypatch, tmp_path_factory):
    """Serve the release's Hugging Face config locally and record each read's path and options."""
    snapshot = tmp_path_factory.mktemp("inkling2_small")
    (snapshot / "config.json").write_text(RELEASE_CONFIG.read_text())
    hf_config = AutoConfig.from_pretrained(snapshot)
    reads = []

    def load_config(path, *args, **kwargs):
        reads.append((str(path), kwargs.get("trust_remote_code"), kwargs.get("revision")))
        return hf_config

    monkeypatch.setattr(
        "megatron.bridge.conversion.auto_bridge.safe_load_config_with_retry", load_config
    )
    return reads


@pytest.fixture
def launch_size(monkeypatch):
    """Finalize against the GPUs a recipe is written for (128 unless set), not this test's ranks."""

    def set_size(size):
        monkeypatch.setattr(container, "safe_get_world_size", lambda: size)

    set_size(WORLD_SIZE)
    return set_size


def _stage_blocks(pattern):
    """Inkling 2 decoder blocks (attention + MoE layer pairs) per pipeline stage."""
    return [len(stage) // 2 for stage in pattern.split("|")]


def test_recipe_validates_serializes_and_finalizes(launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = inkling2.inkling2_small_pretrain_128gpu_gb200_bf16_config()
    # The conversion bridge's config for the Hugging Face architecture, as in Bridge.
    assert type(cfg.model) is Inkling2ModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert inkling2.inkling2_small_pretrain_128gpu_gb200_bf16_config().to_dict() == before

    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    assert restored.to_dict() == before
    restored.finalize()
    assert restored.data.dataset_type is MockGPTDataset
    assert restored.get_data_parallel_size() == 64
    assert restored.model.transformer.max_seq_length_per_sample == 4096
    assert not (tmp_path / "megatron_experiments").exists()


@pytest.mark.parametrize("name", [RECIPE, *SFT_RECIPES, *TEXT_PEFT_RECIPES])
def test_recipe_reads_the_release_config_and_tokenizer(name, hf_config_reads):
    cfg = getattr(inkling2, name)()
    # Like Bridge, the recipe reads the repository's default revision, without remote code.
    assert hf_config_reads == [(HF_ID, False, None)]
    assert cfg.tokenizer.tokenizer_type == "HuggingFaceTokenizer"
    assert cfg.tokenizer.tokenizer_model == HF_ID
    assert cfg.tokenizer.metadata_path == inkling2_tokenizer_metadata()
    # The image encoder is built but frozen; text batches never run it.
    assert cfg.model.vision_config
    assert not cfg.model.hf_model_text_only
    assert not cfg.model.freeze_language_model


@pytest.mark.parametrize("name", [RECIPE, *SFT_RECIPES, *TEXT_PEFT_RECIPES])
def test_recipe_tokenizer_config_builds_the_inkling2_tokenizer(name, tmp_path):
    specials = ["[UNK]", "hello", "world", INKLING2_EOS_TOKEN, INKLING2_BOS_TOKEN]
    vocab = {token: index for index, token in enumerate(specials)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]").save_pretrained(tmp_path)

    cfg = getattr(inkling2, name)()
    cfg.tokenizer.tokenizer_model = str(tmp_path)
    tokenizer = build_tokenizer(cfg.tokenizer)
    assert type(tokenizer) is Inkling2MegatronTokenizer
    assert tokenizer.eod == vocab[INKLING2_EOS_TOKEN]


@pytest.mark.parametrize("name", [*SFT_RECIPES, *TEXT_PEFT_RECIPES])
def test_sft_recipe_tokenizer_masks_the_assistant_turn(name, tmp_path):
    words = ["[UNK]", "hello", "world", INKLING2_EOS_TOKEN, INKLING2_BOS_TOKEN, *CHAT_MARKERS]
    vocab = {token: index for index, token in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", additional_special_tokens=CHAT_MARKERS
    )
    hf_tokenizer.chat_template = RELEASE_CHAT_TEMPLATE.read_text()
    hf_tokenizer.save_pretrained(tmp_path)

    cfg = getattr(inkling2, name)()
    cfg.tokenizer.tokenizer_model = str(tmp_path)
    tokenizer = build_tokenizer(cfg.tokenizer)
    # The template has no {% generation %} block, so the recipes' assistant-only preprocessing
    # takes the turn boundaries from the tokenizer.
    conversation = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]
    row = _chat_preprocess({"messages": conversation}, tokenizer)
    supervised = row["input_ids"][row["loss_mask"]].tolist()
    # The loss covers the assistant turn, from its header through the end-of-sampling token.
    assert supervised[0] == vocab["<|message_model|>"]
    assert supervised[-1] == vocab["<|content_model_end_sampling|>"]
    assert vocab["world"] in supervised and vocab["hello"] not in supervised


def test_model_takes_the_tokenizer_vocabulary():
    cfg = inkling2.inkling2_small_pretrain_128gpu_gb200_bf16_config()
    # As in Bridge (use_tokenizer_vocab_size), MLM binds the tokenizer's vocabulary at startup: 200,058 tokens
    # padded to 200,064 rows instead of the release's 201,024.
    assert cfg.model.vocab_size is None
    assert cfg.model.make_vocab_size_divisible_by == 64
    assert cfg.model.transformer.inkling2_unpadded_vocab_size == 200058


# Bridge's finalized values (b690617f9) for the architecture, convergence and execution settings.
EXPECTED = {
    "train.train_iters": 100,
    "train.global_batch_size": 1024,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "train.manual_gc_interval": 100,
    "validation.eval_interval": 0,
    "validation.eval_iters": 0,
    "data.dataset.sequence_length": 4096,
    "data.dataset.random_seed": 1234,
    "data.dataset.split": "9999,8,2",
    "data.dataset.reset_attention_mask": False,
    "data.dataset.reset_position_ids": False,
    "data.dataset.eod_mask_loss": False,
    "data.dataloader.num_workers": 8,
    "rng.seed": 1234,
    "optimizer.optimizer": "adam",
    "optimizer.lr": 3e-5,
    "optimizer.min_lr": 3e-6,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-8,
    "optimizer.clip_grad": 1.0,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.main_params_dtype": torch.float32,
    "optimizer.main_grads_dtype": torch.float32,
    "optimizer.exp_avg_dtype": torch.float32,
    "optimizer.exp_avg_sq_dtype": torch.float32,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.overlap_param_gather": False,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_decay_iters": 100,
    "scheduler.lr_warmup_iters": 40,
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.use_distributed_optimizer": True,
    "ddp.grad_reduce_in_fp32": False,
    "ddp.overlap_grad_reduce": False,
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": False,
    "ddp.check_for_nan_in_grad": True,
    "logger.log_interval": 1,
    "logger.log_throughput": True,
    "checkpoint.save_interval": 50,
    "checkpoint.load": None,
    "model.seq_length": 4096,
    "model.share_embeddings_and_output_weights": False,
    "model.position_embedding_type": "none",
    "model.freeze_language_model": False,
    "model.freeze_vision_model": True,
    "model.freeze_vision_projection": True,
    "model.image_token_id": 200054,
    "model.transformer.num_layers": 96,
    "model.transformer.hidden_size": 4608,
    "model.transformer.num_attention_heads": 48,
    "model.transformer.num_query_groups": 8,
    "model.transformer.num_moe_experts": 384,
    "model.transformer.moe_router_topk": 8,
    "model.transformer.moe_ffn_hidden_size": 2304,
    "model.transformer.inkling2_attn_res_block_size": 6,
    "model.transformer.inkling2_final_logit_softcap": 30.0,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.tensor_model_parallel_size": 1,
    "model.transformer.pipeline_model_parallel_size": 2,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.expert_model_parallel_size": 32,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.sequence_parallel": False,
    "model.transformer.transformer_impl": "transformer_engine",
    "model.transformer.gradient_accumulation_fusion": True,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "native",
    "model.transformer.inkling2_compile_ops": True,
    "model.transformer.moe_router_fusion": False,
    "model.transformer.moe_permute_fusion": True,
    "model.transformer.moe_shared_expert_overlap": False,
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "hybridep",
    "model.transformer.moe_flex_dispatcher_num_sms": 32,
    "model.transformer.moe_permute_fusion_into_hybridep": True,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.moe_aux_loss_coeff": 0.0,
    "model.transformer.moe_router_load_balancing_type": "none",
    "model.transformer.recompute_granularity": "full",
    "model.transformer.recompute_method": "uniform",
    "model.transformer.recompute_num_layers": 1,
    "model.transformer.deallocate_pipeline_outputs": False,
    "model.transformer.variable_seq_lengths": True,
    "model.transformer.overlap_p2p_comm": False,
    "model.transformer.batch_p2p_comm": True,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.overlap_moe_expert_parallel_comm": False,
    "model.transformer.fp8": None,
    "model.transformer.hidden_dropout": 0.0,
    "model.transformer.attention_dropout": 0.0,
}


def _value(cfg, dotted):
    value = cfg
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


# Bridge sets the precision-aware optimizer with FP32 master weights and moments, which with FP8 off it
# runs as the distributed optimizer's FP32 master weights. On Megatron-LM main the flag moves them into
# Transformer Engine's FusedAdam (#10043), where the gradient norm fails on Inkling 2's mixed BF16/FP32
# gradients (#10375); off, the native optimizer takes Bridge's path.
DIFFERENCES_FROM_BRIDGE = {"optimizer.use_precision_aware_optimizer": False}


def test_finalized_recipe_matches_bridge(launch_size):
    cfg = inkling2.inkling2_small_pretrain_128gpu_gb200_bf16_config()
    cfg.finalize()
    actual = {key: _value(cfg, key) for key in EXPECTED}
    assert actual == EXPECTED
    assert {key: _value(cfg, key) for key in DIFFERENCES_FROM_BRIDGE} == DIFFERENCES_FROM_BRIDGE
    # As in Bridge, the distributed optimizer holds the FP32 master weights.
    assert not cfg.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8


def test_pipeline_stages_hold_26_and_22_blocks(launch_size):
    cfg = inkling2.inkling2_small_pretrain_128gpu_gb200_bf16_config()
    cfg.finalize()
    pattern = cfg.model.hybrid_layer_pattern
    assert _stage_blocks(pattern) == [26, 22]
    assert pattern.replace("|", "") == "*E" * 48


def test_shorter_run_keeps_the_decay_horizon(launch_size):
    cfg = inkling2.inkling2_small_pretrain_128gpu_gb200_bf16_config()
    cfg.train.train_iters = 50
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 100


# Bridge's finalized values (c935cf135) shared by the three SFT recipes.
EXPECTED_SFT = {
    "train.global_batch_size": 8,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "train.manual_gc_interval": 100,
    "validation.eval_interval": 0,
    "validation.eval_iters": 0,
    "data.dataset.hf_dataset.dataset_name": "tulu3",
    "data.dataset.hf_dataset.split": "train[:10000]",
    "data.dataset.hf_dataset.load_kwargs": {"revision": "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"},
    "data.dataset.hf_validation_proportion": None,
    "data.dataset.hf_rewrite": False,
    "data.dataset.do_validation": False,
    "data.dataset.do_test": False,
    "data.dataset.seed": 1234,
    "data.dataset.preprocessing.loss_mode": "assistant",
    "data.dataset.enable_offline_packing": True,
    "data.dataset.dataset_kwargs": {"pad_to_max_length": True},
    "data.dataset.offline_packing_specs.pad_cu_seqlens": False,
    "data.dataloader.num_workers": 2,
    "data.dataloader.data_sharding": True,
    "data.dataloader.pin_memory": True,
    "data.dataloader.persistent_workers": False,
    "rng.seed": 5678,
    "optimizer.optimizer": "adam",
    "optimizer.min_lr": 0.0,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-08,
    "optimizer.clip_grad": 1.0,
    "optimizer.bf16": True,
    "optimizer.params_dtype": torch.bfloat16,
    "optimizer.main_params_dtype": torch.float32,
    "optimizer.main_grads_dtype": torch.float32,
    "optimizer.exp_avg_dtype": torch.float32,
    "optimizer.exp_avg_sq_dtype": torch.float32,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.use_precision_aware_optimizer": False,
    "optimizer.overlap_param_gather": False,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.lr_warmup_init": 0.0,
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.use_distributed_optimizer": True,
    "ddp.grad_reduce_in_fp32": True,
    "ddp.overlap_grad_reduce": False,
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": False,
    "ddp.check_for_nan_in_grad": True,
    "logger.log_interval": 1,
    "logger.log_throughput": True,
    "checkpoint.load": None,
    "checkpoint.pretrained_checkpoint": None,
    "tokenizer.tokenizer_type": "HuggingFaceTokenizer",
    "tokenizer.tokenizer_model": HF_ID,
    # The release's vocabulary, which an imported checkpoint has.
    "model.vocab_size": 201024,
    "model.share_embeddings_and_output_weights": False,
    "model.position_embedding_type": "none",
    "model.freeze_language_model": False,
    "model.freeze_vision_model": True,
    "model.freeze_vision_projection": True,
    "model.image_token_id": 200054,
    "model.transformer.num_layers": 96,
    "model.transformer.hidden_size": 4608,
    "model.transformer.num_attention_heads": 48,
    "model.transformer.num_query_groups": 8,
    "model.transformer.num_moe_experts": 384,
    "model.transformer.moe_router_topk": 8,
    "model.transformer.moe_ffn_hidden_size": 2304,
    "model.transformer.bf16": True,
    "model.transformer.params_dtype": torch.bfloat16,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.tensor_model_parallel_size": 4,
    "model.transformer.virtual_pipeline_model_parallel_size": None,
    "model.transformer.expert_model_parallel_size": 32,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.sequence_parallel": True,
    "model.transformer.transformer_impl": "transformer_engine",
    "model.transformer.gradient_accumulation_fusion": True,
    "model.transformer.cross_entropy_loss_fusion": True,
    "model.transformer.cross_entropy_fusion_impl": "native",
    "model.transformer.inkling2_compile_ops": True,
    "model.transformer.moe_router_fusion": False,
    "model.transformer.moe_permute_fusion": True,
    "model.transformer.moe_shared_expert_overlap": False,
    "model.transformer.moe_grouped_gemm": True,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "hybridep",
    "model.transformer.moe_flex_dispatcher_num_sms": 32,
    "model.transformer.moe_permute_fusion_into_hybridep": True,
    "model.transformer.moe_hybridep_pad_uneven_dispatch_inputs": True,
    "model.transformer.moe_router_dtype": "fp32",
    "model.transformer.moe_aux_loss_coeff": 0.0,
    "model.transformer.moe_router_load_balancing_type": "none",
    "model.transformer.deallocate_pipeline_outputs": False,
    "model.transformer.variable_seq_lengths": True,
    "model.transformer.overlap_p2p_comm": False,
    "model.transformer.batch_p2p_comm": True,
    "model.transformer.cuda_graph_impl": "none",
    "model.transformer.overlap_moe_expert_parallel_comm": False,
    "model.transformer.fp8": None,
    "model.transformer.hidden_dropout": 0.0,
    "model.transformer.attention_dropout": 0.0,
}
# Bridge's finalized values (c935cf135) that differ between the SFT recipes.
EXPECTED_SFT_BY_RECIPE = {
    "inkling2_small_sft_128gpu_gb200_bf16_config": {
        "train.train_iters": 100,
        "data.dataset.seq_length": 8192,
        "data.dataset.hf_output_root": "work/data/inkling2/tulu3-10k-8k",
        "data.dataset.offline_packing_specs.packed_sequence_size": 8192,
        "data.dataset.offline_packing_specs.pad_seq_to_mult": 4,
        "data.dataset.offline_packing_specs.max_single_sequence_length": 8188,
        "optimizer.lr": 5e-06,
        "scheduler.lr_decay_iters": 100,
        "scheduler.lr_warmup_iters": 10,
        "checkpoint.save_interval": 100,
        "checkpoint.save_optim": False,
        "checkpoint.save_rng": False,
        "model.seq_length": 8192,
        "model.transformer.pipeline_model_parallel_size": 4,
        "model.transformer.context_parallel_size": 1,
        "model.transformer.calculate_per_token_loss": False,
        "model.transformer.recompute_granularity": None,
        "model.transformer.recompute_method": None,
        "model.transformer.recompute_num_layers": None,
    },
    "inkling2_small_sft_96gpu_gb200_bf16_config": {
        "train.train_iters": 100,
        "data.dataset.seq_length": 8192,
        "data.dataset.hf_output_root": "work/data/inkling2/tulu3-10k-8k",
        "data.dataset.offline_packing_specs.packed_sequence_size": 8192,
        "data.dataset.offline_packing_specs.pad_seq_to_mult": 4,
        "data.dataset.offline_packing_specs.max_single_sequence_length": 8188,
        "optimizer.lr": 5e-06,
        "scheduler.lr_decay_iters": 100,
        "scheduler.lr_warmup_iters": 10,
        "checkpoint.save_interval": 100,
        "checkpoint.save_optim": False,
        "checkpoint.save_rng": False,
        "model.seq_length": 8192,
        "model.transformer.pipeline_model_parallel_size": 3,
        "model.transformer.context_parallel_size": 1,
        "model.transformer.calculate_per_token_loss": False,
        "model.transformer.recompute_granularity": "full",
        "model.transformer.recompute_method": "block",
        "model.transformer.recompute_num_layers": 20,
    },
    "inkling2_small_sft_128gpu_gb200_bf16_long_context_config": {
        "train.train_iters": 20,
        "data.dataset.seq_length": 32768,
        "data.dataset.hf_output_root": "work/data/inkling2/tulu3-10k-32k-pad16",
        "data.dataset.offline_packing_specs.packed_sequence_size": 32768,
        "data.dataset.offline_packing_specs.pad_seq_to_mult": 16,
        "data.dataset.offline_packing_specs.max_single_sequence_length": 32752,
        "optimizer.lr": 1e-06,
        "scheduler.lr_decay_iters": 20,
        "scheduler.lr_warmup_iters": 2,
        "checkpoint.save_interval": None,
        "checkpoint.save_optim": True,
        "checkpoint.save_rng": True,
        "model.seq_length": 32768,
        "model.transformer.pipeline_model_parallel_size": 4,
        "model.transformer.context_parallel_size": 4,
        "model.transformer.calculate_per_token_loss": True,
        "model.transformer.recompute_granularity": "full",
        "model.transformer.recompute_method": "block",
        "model.transformer.recompute_num_layers": 20,
    },
}
# _sft_common()'s native cyclic loader shuffles each epoch with seed = epoch; Bridge's batch loader
# shuffles with 5678 + epoch, so both take the same samples per epoch in different orders. Bridge's
# max_train_samples (10,000) sizes its training split by repeating the packs; the cyclic loader reads
# each pack once per epoch and ignores it, so the recipes leave it unset.
SFT_DIFFERENCES_FROM_BRIDGE = {
    "data.dataloader.dataloader_type": "cyclic",
    "data.dataset.max_train_samples": None,
}


@pytest.mark.parametrize("name", SFT_RECIPES)
def test_sft_recipe_validates_serializes_and_finalizes(name, launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    size, data_parallel_size, _ = SFT_RECIPES[name]
    launch_size(size)
    cfg = getattr(inkling2, name)()
    assert type(cfg.model) is Inkling2ModelConfig
    assert cfg.forward_step == TEXT_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert getattr(inkling2, name)().to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    width = EXPECTED_SFT_BY_RECIPE[name]["data.dataset.seq_length"]
    # Offline packing: fixed-width rows of the recipe's sequence length that carry sequence boundaries.
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig) and restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == width
    assert restored.model.transformer.max_seq_length_per_sample == width
    assert restored.get_data_parallel_size() == data_parallel_size
    # Building and finalizing write nothing; training prepares the packed rows.
    assert not (tmp_path / "megatron_experiments").exists()
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize("name", SFT_RECIPES)
def test_finalized_sft_recipe_matches_bridge(name, launch_size):
    size, _, stage_blocks = SFT_RECIPES[name]
    launch_size(size)
    cfg = getattr(inkling2, name)()
    cfg.finalize()
    # Finalize raises each packing pad to the CP/SP alignment. Bridge's pads already meet it, so the
    # packs keep Bridge's boundaries (offline_packing_specs.pad_seq_to_mult is among the values).
    expected = {**EXPECTED_SFT, **EXPECTED_SFT_BY_RECIPE[name]}
    assert {key: _value(cfg, key) for key in expected} == expected
    actual = {key: _value(cfg, key) for key in SFT_DIFFERENCES_FROM_BRIDGE}
    assert actual == SFT_DIFFERENCES_FROM_BRIDGE
    assert _stage_blocks(cfg.model.hybrid_layer_pattern) == stage_blocks
    # As in Bridge, the distributed optimizer holds the FP32 master weights.
    assert not cfg.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8


# Bridge's finalized values (c935cf135) for the image-text recipe.
EXPECTED_MULTIMODAL = {
    "train.train_iters": 100,
    "train.global_batch_size": 64,
    "train.micro_batch_size": 1,
    "train.manual_gc": True,
    "train.manual_gc_interval": 100,
    "validation.eval_interval": 0,
    "validation.eval_iters": 0,
    "data.dataset.seq_length": 4096,
    "data.dataset.source.dataset_name": "cord_v2",
    "data.dataset.source.split": "train",
    "data.dataset.source.load_kwargs": {"revision": "7f0115a4b758a71d6473b8d085751692da2fef98"},
    "data.dataset.hf_processor_path": HF_ID,
    "data.dataset.hf_processor_kwargs": {"max_image_tokens": 3072},
    "data.dataset.do_validation": False,
    "data.dataset.do_test": False,
    "data.dataset.enable_in_batch_packing": False,
    "data.dataloader.dataloader_type": "cyclic",
    "data.dataloader.num_workers": 4,
    "tokenizer.tokenizer_type": "NullTokenizer",
    "tokenizer.vocab_size": 32000,
    "rng.seed": 5678,
    "optimizer.lr": 5e-06,
    "optimizer.min_lr": 0.0,
    "optimizer.adam_beta1": 0.9,
    "optimizer.adam_beta2": 0.95,
    "optimizer.adam_eps": 1e-08,
    "optimizer.clip_grad": 1.0,
    "optimizer.use_distributed_optimizer": True,
    "optimizer.use_precision_aware_optimizer": False,
    "scheduler.lr_warmup_iters": 10,
    "scheduler.lr_decay_iters": 100,
    "scheduler.lr_decay_style": "cosine",
    "scheduler.start_weight_decay": 0.033,
    "scheduler.end_weight_decay": 0.033,
    "scheduler.weight_decay_incr_style": "constant",
    "ddp.grad_reduce_in_fp32": True,
    "ddp.overlap_grad_reduce": False,
    "ddp.overlap_param_gather": False,
    "ddp.average_in_collective": True,
    "ddp.data_parallel_sharding_strategy": "optim_grads_params",
    "ddp.check_for_nan_in_grad": True,
    "checkpoint.save_interval": 100,
    "checkpoint.save_optim": False,
    "checkpoint.save_rng": False,
    "checkpoint.load": None,
    "logger.log_interval": 1,
    "logger.log_throughput": True,
    "model.seq_length": 4096,
    "model.vocab_size": 201024,
    "model.freeze_language_model": False,
    "model.freeze_vision_model": False,
    "model.freeze_vision_projection": False,
    "model.transformer.bf16": True,
    "model.transformer.pipeline_dtype": torch.bfloat16,
    "model.transformer.tensor_model_parallel_size": 4,
    "model.transformer.pipeline_model_parallel_size": 4,
    "model.transformer.expert_model_parallel_size": 32,
    "model.transformer.expert_tensor_parallel_size": 1,
    "model.transformer.context_parallel_size": 1,
    "model.transformer.sequence_parallel": True,
    "model.transformer.calculate_per_token_loss": False,
    "model.transformer.recompute_granularity": "full",
    "model.transformer.recompute_method": "uniform",
    "model.transformer.recompute_num_layers": 1,
    "model.transformer.inkling2_compile_ops": True,
    "model.transformer.moe_token_dispatcher_type": "flex",
    "model.transformer.moe_flex_dispatcher_backend": "hybridep",
    "model.transformer.moe_flex_dispatcher_num_sms": 32,
    "model.transformer.moe_permute_fusion_into_hybridep": True,
    "model.transformer.moe_hybridep_pad_uneven_dispatch_inputs": False,
}
# Bridge names its own Inkling2Processor; the recipe names the copy ported with it. Bridge sets
# pad_to_max_length; #9966's direct Hugging Face dataset builder pads every row to the sequence
# length whatever the field says, so the recipe leaves it at its default.
MULTIMODAL_DIFFERENCES_FROM_BRIDGE = {
    "data.dataset.hf_processor_class": PORTED_PROCESSOR,
    "data.dataset.pad_to_max_length": False,
}


def test_multimodal_recipe_validates_serializes_and_finalizes(launch_size, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = getattr(inkling2, MULTIMODAL_RECIPE)()
    assert type(cfg.model) is Inkling2ModelConfig
    assert cfg.forward_step == VLM_FORWARD_STEP
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    # Every call builds fresh config sections.
    assert getattr(inkling2, MULTIMODAL_RECIPE)().to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    restored.finalize()
    # Image-text rows go through the checkpoint's processor, unpacked, one receipt per row.
    assert isinstance(restored.data.dataset, DirectHFSFTDatasetConfig)
    assert not restored.data.has_cu_seqlens()
    assert get_training_data_sequence_length(restored) == 4096
    assert restored.get_data_parallel_size() == 8
    # Building and finalizing write nothing.
    assert not (tmp_path / "megatron_experiments").exists()
    assert not (tmp_path / "work").exists()


def test_multimodal_recipe_reads_the_release_config(hf_config_reads):
    cfg = getattr(inkling2, MULTIMODAL_RECIPE)()
    # Like Bridge, the recipe reads the repository's default revision, without remote code.
    assert hf_config_reads == [(HF_ID, False, None)]
    # The image encoder and its projection train with the language model.
    assert cfg.model.vision_config
    assert not cfg.model.hf_model_text_only


def test_finalized_multimodal_recipe_matches_bridge(launch_size):
    cfg = getattr(inkling2, MULTIMODAL_RECIPE)()
    cfg.finalize()
    # The model values the text SFT recipes share, then the image-text recipe's own.
    shared = {key: value for key, value in EXPECTED_SFT.items() if key.startswith("model.")}
    expected = {**shared, **EXPECTED_MULTIMODAL}
    assert {key: _value(cfg, key) for key in expected} == expected
    actual = {key: _value(cfg, key) for key in MULTIMODAL_DIFFERENCES_FROM_BRIDGE}
    assert actual == MULTIMODAL_DIFFERENCES_FROM_BRIDGE
    assert _stage_blocks(cfg.model.hybrid_layer_pattern) == [12, 12, 12, 12]
    # As in Bridge, the distributed optimizer holds the FP32 master weights.
    assert not cfg.optimizer.use_precision_aware_optimizer_no_fp8_or_ds_fp8


def test_shorter_multimodal_run_keeps_the_decay_horizon(launch_size):
    cfg = getattr(inkling2, MULTIMODAL_RECIPE)()
    cfg.train.train_iters = 50
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 100


@pytest.mark.parametrize("name", [MULTIMODAL_RECIPE, MULTIMODAL_PEFT_RECIPE])
def test_runner_trains_the_multimodal_recipe_with_the_vlm_step(name):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import vlm_step

    cfg = getattr(inkling2, name)()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is vlm_step.forward_step


@pytest.mark.parametrize("name", [RECIPE, *SFT_RECIPES, MULTIMODAL_RECIPE])
@pytest.mark.parametrize("rank", [0, 1])
def test_runner_dry_run_validates_recipe(name, rank, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    launch_size(SFT_RECIPES.get(name, (WORLD_SIZE,))[0])
    # Every rank validates the recipe and only rank 0 prints it; pin the rank the runner sees.
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    run_recipe.main(["--recipe", f"{inkling2.__name__}:{name}", "--dry-run"])
    printed = "Recipe config (not finalized)" in capsys.readouterr().out
    assert printed == (rank == 0)


@pytest.mark.parametrize("name", [RECIPE, *SFT_RECIPES, *TEXT_PEFT_RECIPES])
def test_runner_trains_with_the_text_step(name):
    from examples.bridge.recipes import run_recipe
    from megatron.training.forward_steps import llm_step

    cfg = getattr(inkling2, name)()
    assert run_recipe._resolve_forward_step(cfg.forward_step) is llm_step.forward_step


@pytest.mark.parametrize("name", PEFT_RECIPES)
def test_peft_recipe_validates_serializes_and_finalizes_with_its_base(
    name, launch_size, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    size, data_parallel_size, stage_blocks = PEFT_RECIPES[name]
    launch_size(size)
    cfg = getattr(inkling2, name)()
    assert type(cfg.model) is Inkling2ModelConfig
    # LoRA trains adapters on a frozen base, which the launch has to name.
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        cfg.validate()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    assert restored.to_dict() == before
    assert isinstance(restored.model.peft, LoRAConfig)
    restored.finalize()
    assert restored.get_data_parallel_size() == data_parallel_size
    assert _stage_blocks(restored.model.hybrid_layer_pattern) == stage_blocks
    if name == MULTIMODAL_PEFT_RECIPE:
        # Image-text rows go through the checkpoint's processor, unpacked, one receipt per row.
        assert isinstance(restored.data.dataset, DirectHFSFTDatasetConfig)
        assert not restored.data.has_cu_seqlens()
        assert get_training_data_sequence_length(restored) == 4096
    else:
        # The text SFT recipes' fixed-width 8K packs, which carry sequence boundaries.
        assert isinstance(restored.data.dataset, GPTSFTDatasetConfig)
        assert restored.data.has_cu_seqlens()
        assert get_training_data_sequence_length(restored) == 8192
    # Building and finalizing write nothing.
    assert not (tmp_path / "megatron_experiments").exists()
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize("name", PEFT_RECIPES)
def test_shorter_peft_run_keeps_the_decay_horizon(name, launch_size):
    launch_size(PEFT_RECIPES[name][0])
    cfg = getattr(inkling2, name)()
    cfg.checkpoint.pretrained_checkpoint = BASE_CHECKPOINT
    cfg.train.train_iters = 50
    cfg.finalize()
    assert cfg.scheduler.lr_decay_iters == 100


@pytest.mark.parametrize("name", PEFT_RECIPES)
def test_runner_dry_run_needs_the_frozen_base(name, launch_size, monkeypatch, capsys):
    from examples.bridge.recipes import run_recipe

    launch_size(PEFT_RECIPES[name][0])
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: 0)
    recipe = f"{inkling2.__name__}:{name}"
    with pytest.raises(ValueError, match="pretrained_checkpoint"):
        run_recipe.main(["--recipe", recipe, "--dry-run"])
    capsys.readouterr()
    run_recipe.main(
        ["--recipe", recipe, "--dry-run", f"checkpoint.pretrained_checkpoint={BASE_CHECKPOINT}"]
    )
    assert "Recipe config (not finalized)" in capsys.readouterr().out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA for Transformer Engine")
@pytest.mark.parametrize("name", PEFT_RECIPES)
def test_lora_adapts_every_attention_projection_and_nothing_else(name):
    """Apply the recipe's LoRA settings to a small Inkling 2 with Core's adapters."""
    from megatron.bridge.conversion.auto_bridge import AutoBridge
    from megatron.bridge.models.inkling.inkling2 import Inkling2Config
    from megatron.bridge.models.inkling.inkling2.modeling.attention import Inkling2Attention
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.peft.lora import LoRALinear
    from megatron.training.peft.transform import apply_lora
    from tests.unit_tests.bridge.inkling.test_inkling2_bridge import TEXT, VISION
    from tests.unit_tests.test_utilities import Utils

    peft = getattr(inkling2, name)().model.peft
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(1234)
        hf_config = Inkling2Config.from_dict(
            dict(
                text_config=dict(TEXT),
                vision_config=dict(VISION),
                image_token_id=500,
                architectures=["Inkling2ForConditionalGeneration"],
            )
        )
        bridge = AutoBridge.from_hf_config(hf_config)
        model_config = bridge.get_model_config()
        model_config.transformer.gradient_accumulation_fusion = False
        model = bridge.get_model(
            model_config, load_weights=False, wrap_with_ddp=False, mixed_precision_wrapper=None
        )[0]
        apply_lora([model], peft, pg_collection=model.pg_collection)

        attention = [
            path for path, module in model.named_modules() if isinstance(module, Inkling2Attention)
        ]
        assert len(attention) == TEXT["num_hidden_layers"]
        wrapped = {
            path: module for path, module in model.named_modules() if isinstance(module, LoRALinear)
        }
        # Inkling 2's separate Q, K and V projections and the output projection of every attention
        # layer; no other attention projection, expert, router or image-encoder linear.
        projections = ("linear_q", "linear_k", "linear_v", "linear_proj")
        assert set(wrapped) == {f"{path}.{leaf}" for path in attention for leaf in projections}
        trainable = {key for key, param in model.named_parameters() if param.requires_grad}
        assert trainable == {
            f"{path}.adapter.{linear}.weight"
            for path in wrapped
            for linear in ("linear_in", "linear_out")
        }
        for path, module in wrapped.items():
            out_features, in_features = module.to_wrap.weight.shape
            adapter = module.adapter
            # Rank 8, scaled by alpha / rank = 16 / 8, without dropout.
            assert adapter.linear_in.weight.shape == (8, in_features), path
            assert adapter.linear_out.weight.shape == (out_features, 8), path
            assert adapter.alpha / adapter.dim == 2
            assert isinstance(adapter.dropout, torch.nn.Identity)
            # Zero-initialized B leaves the projection's output unchanged until training updates it.
            assert torch.count_nonzero(adapter.linear_out.weight) == 0, path
            assert torch.count_nonzero(adapter.linear_in.weight) > 0, path
            inputs = torch.randn(
                16, 1, in_features, device="cuda", dtype=module.to_wrap.weight.dtype
            )
            output, _ = module(inputs)
            with torch.no_grad():
                expected, _ = module.to_wrap(inputs)
            torch.testing.assert_close(output, expected, rtol=0, atol=0, msg=path)
            output.float().square().sum().backward()
            assert module.to_wrap.weight.grad is None, path
            assert torch.count_nonzero(adapter.linear_out.weight.grad) > 0, path
    finally:
        Utils.destroy_model_parallel()
