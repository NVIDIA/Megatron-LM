# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5 text pretraining using MLM config types and MLM's training loop.

The settings follow Bridge's Qwen3.5 GB200 text pretraining recipes of the same
names at 7ba8133b3ea091f6a528d9b5c5d84b7315a7fa9d, adapted to native MLM config
ownership. No separate Bridge package is required. These are from-scratch mock
training presets with the base checkpoint's tokenizer. Model weights are not
downloaded: constructing a recipe reads the text model config of
Qwen/Qwen3.5-9B-Base or Qwen/Qwen3.5-35B-A3B-Base at a pinned revision, and
training startup loads the same repository's tokenizer.

Launch a recipe from the repository root with MLM's recipe runner:

    RECIPE_MODULE=megatron.bridge.models.qwen.qwen35.recipes.gb200.qwen35
    python -m torch.distributed.run --nproc-per-node=8 examples/bridge/recipes/run_recipe.py \\
        --recipe $RECIPE_MODULE:qwen35_text_9b_pretrain_8gpu_gb200_bf16_config

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.
"""

import torch
from transformers import AutoConfig

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer

_QWEN35_9B_BASE = "Qwen/Qwen3.5-9B-Base"
_QWEN35_9B_BASE_REVISION = "68c46c4b3498877f3ef123c856ecfde50c39f404"
_QWEN35_35B_A3B_BASE = "Qwen/Qwen3.5-35B-A3B-Base"
_QWEN35_35B_A3B_BASE_REVISION = "0f0813072d2358973511097385626f21fcb6d422"


def qwen35_text_9b_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Qwen3.5-9B text pretraining recipe for eight GB200 GPUs."""
    cfg = _pretrain_common()
    text_config = AutoConfig.from_pretrained(
        _QWEN35_9B_BASE, revision=_QWEN35_9B_BASE_REVISION
    ).text_config
    # The nested text config omits architectures; AutoBridge needs it to pick the causal-LM bridge.
    text_config.architectures = ["Qwen3_5ForCausalLM"]
    cfg.model = AutoBridge.from_hf_config(text_config).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary; MLM binds the padded tokenizer size at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.bias_activation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.offload_modules = None
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "mlp"]
    cfg.train.global_batch_size = 128
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.check_for_nan_in_grad = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _QWEN35_9B_BASE
    cfg.rerun_state_machine.check_for_nan_in_loss = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return the deterministic Qwen3.5-9B text pretraining recipe for eight GB200 GPUs.

    With deterministic_mode set, MLM exports the deterministic NCCL, cuBLAS and
    Transformer Engine defaults itself (megatron.training.determinism).
    """
    cfg = qwen35_text_9b_pretrain_8gpu_gb200_bf16_config()
    transformer = cfg.model.transformer
    transformer.deterministic_mode = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_router_aux_loss_fusion = False
    # Use the torch Gated DeltaNet backend, as Bridge's deterministic recipe does. Megatron Core
    # also accepts transformer_engine here, with nvidia-cudnn-frontend 1.33.0 or later.
    transformer.gdn_kernel_backend = "torch"
    # MBS 2 runs out of memory with the torch Gated DeltaNet backend.
    cfg.train.micro_batch_size = 1
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Qwen3.5-35B-A3B text pretraining recipe for eight GB200 GPUs.

    Bridge launches this recipe with NCCL_EP_HT_EM_PULL_PUSH=1 (NCCL EP's
    high-throughput expert-major mode); export it before launching. NCCL EP also
    maps its buffers into every GPU a rank can see, which adds per-step overhead on
    Grace Blackwell nodes, so Bridge makes only each rank's own GPU visible. To do
    the same, launch each rank with one visible GPU and set
    dist.external_gpu_device_mapping=true.
    """
    cfg = _pretrain_common()
    text_config = AutoConfig.from_pretrained(
        _QWEN35_35B_A3B_BASE, revision=_QWEN35_35B_A3B_BASE_REVISION
    ).text_config
    # The nested text config omits architectures; AutoBridge needs it to pick the causal-LM bridge.
    text_config.architectures = ["Qwen3_5MoeForCausalLM"]
    cfg.model = AutoBridge.from_hf_config(text_config).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary; MLM binds the padded tokenizer size at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_model_parallel_size = 8
    transformer.bias_activation_fusion = True
    transformer.moe_router_fusion = True
    transformer.apply_rope_fusion = True
    transformer.offload_modules = None
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "moe_router", "moe_preprocess"]
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every layer,
    # which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_flex_dispatcher_num_sms = 32
    cfg.train.global_batch_size = 512
    # MBS 4 suits force-balanced throughput benchmarks but runs out of memory with learned routing.
    cfg.train.micro_batch_size = 1
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _QWEN35_35B_A3B_BASE
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = [
    "qwen35_text_9b_pretrain_8gpu_gb200_bf16_config",
    "qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config",
    "qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config",
]
