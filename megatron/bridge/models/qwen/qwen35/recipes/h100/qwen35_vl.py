# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5-VL pretraining, full SFT and LoRA using MLM config types and MLM's training loop.

The settings follow Megatron Bridge's H100 Qwen3.5-VL recipes of the same names at
c935cf1354b6b5e953b5fddc2d031e6237374be6, adapted to native MLM config ownership. Qwen3.6-VL
35B-A3B shares the 35B-A3B recipes.

- The ``*_pretrain_*`` recipes train on synthetic image conversations (mock VLM data) built
  with the checkpoint's processor.
- The ``*_sft_*`` recipes fine-tune on CORD-v2 receipts from the Hugging Face Hub
  (``naver-clova-ix/cord-v2``), processed into chat turns. Load the base checkpoint with
  ``checkpoint.pretrained_checkpoint=<path>``.
- The ``*_peft_*`` recipes train LoRA adapters on the same CORD-v2 data and keep the base
  weights frozen. They require ``checkpoint.pretrained_checkpoint=<path>``, a Megatron
  checkpoint of the model; adapter checkpoints go to ``checkpoint.save``. Bridge's recipes of
  these names also accept DoRA, which native PEFT does not support.

Constructing a recipe reads the checkpoint's config from the Hugging Face Hub; no weights are
downloaded. Training startup loads the processor, and the SFT recipes download CORD-v2. Image
preprocessing needs the ``qwen-vl-utils`` package. All recipes train with the VLM forward step,
which reads its own batch on every rank.

Launch a recipe from the repository root with MLM's recipe runner:

    RECIPE_MODULE=megatron.bridge.models.qwen.qwen35.recipes.h100.qwen35_vl
    python -m torch.distributed.run --nproc-per-node=1 examples/bridge/recipes/run_recipe.py \\
        --recipe $RECIPE_MODULE:qwen35_vl_800m_sft_1gpu_h100_bf16_config \\
        checkpoint.pretrained_checkpoint=<Megatron checkpoint of Qwen/Qwen3.5-0.8B>

Bridge launches every recipe with NCCL_GRAPH_REGISTER=0, NCCL_NVLS_ENABLE=0,
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, TORCH_NCCL_AVOID_RECORD_STREAMS=1 and
TORCH_NCCL_HIGH_PRIORITY=1; export them before launching. Recipes that need more name them in
their docstrings.

For H100 MoE recipes, set NUM_OF_TOKENS_PER_CHUNK_DISPATCH_API=64,
NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=64 and NUM_OF_TOKENS_PER_CHUNK_PREPROCESSING_API=64 for
HybridEP fused permutation. On eight-GPU H100 NVLink nodes, use NVLINK_DOMAIN_SIZE=8 and
USE_MNNVL=0. Set NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN to the number of dispatcher group
ranks in each domain.

Differences from Bridge's runs:

- Each size uses the 35B H100 fusion settings for its training task, including Transformer
  Engine cross entropy and, for MoE models, the HybridEP dispatcher.

- Bridge trains these recipes with its Qwen3-VL step, MLM with its VLM step. Both hand the
  model full sequences with no position IDs, attention mask or packing, and the model builds
  the multimodal positions and splits the sequence for context parallelism.
- MLM's direct Hugging Face dataset pads every SFT batch to the full sequence length. Bridge
  pads to a multiple of 128 past the longest sample, and to the full length with pipeline or
  expert parallelism. Padding carries no loss.
- Bridge's micro-batch 4 runs out of memory in the 800M and 4B SFT recipes at that width, so
  they use micro-batches 2 and 1. Gradient accumulation keeps the global batch at 32.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.builders.mock_vlm_sft import MockVLMSFTDatasetConfig
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.bridge.models.qwen.qwen35.qwen35_vl_config import Qwen35VLTransformerConfig
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed
from megatron.training.models import FreezeConfig
from megatron.training.peft import LoRAConfig

_VLM_STEP = "megatron.training.forward_steps.vlm_step:forward_step"


def _apply_h100_fusions(
    transformer: Qwen35VLTransformerConfig, *, fuse_moe_router: bool = False
) -> None:
    """Use the 35B H100 kernels. Its SFT recipe also fuses MoE routing."""
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.cross_entropy_fusion_impl = "te"
    if transformer.num_moe_experts:
        transformer.moe_token_dispatcher_type = "flex"
        transformer.moe_flex_dispatcher_backend = "hybridep"
        transformer.moe_flex_dispatcher_num_sms = 16
        transformer.moe_hybridep_num_sms_preprocessing = 16
        transformer.moe_permute_fusion_into_hybridep = True
        transformer.moe_router_fusion = fuse_moe_router


# =============================================================================
# Pretraining on mock VLM data
# =============================================================================


def qwen35_vl_9b_pretrain_4gpu_h100_bf16_mock_config() -> PretrainConfigContainer:
    """Return vision-projection pretraining for Qwen3.5-VL 9B on four H100 GPUs (TP4).

    The language and vision towers are frozen.
    """
    cfg = _pretrain_common()
    hf_path = "Qwen/Qwen3.5-9B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary; MLM binds the padded tokenizer size at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    cfg.model.freeze = FreezeConfig(target_modules=["*"], exclude_modules=["vision_model.*merger*"])
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    _apply_h100_fusions(transformer)
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.overlap_grad_reduce = False
    cfg.data.dataset = MockVLMSFTDatasetConfig(
        seq_length=4096, hf_processor_path=hf_path, pad_to_max_length=True
    )
    cfg.data.dataloader.num_workers = 1
    cfg.data.dataloader.persistent_workers = False
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_27b_pretrain_16gpu_h100_bf16_mock_config() -> PretrainConfigContainer:
    """Return language-and-projector pretraining for Qwen3.5-VL 27B on 16 H100 GPUs (TP4, PP4).

    The vision tower is frozen.
    """
    cfg = _pretrain_common()
    hf_path = "Qwen/Qwen3.5-27B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary; MLM binds the padded tokenizer size at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    cfg.model.freeze = FreezeConfig(
        target_modules=["vision_model"], exclude_modules=["vision_model.*merger*"]
    )
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    _apply_h100_fusions(transformer)
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.overlap_grad_reduce = False
    cfg.data.dataset = MockVLMSFTDatasetConfig(
        seq_length=4096, hf_processor_path=hf_path, pad_to_max_length=True
    )
    cfg.data.dataloader.num_workers = 1
    cfg.data.dataloader.persistent_workers = False
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_35b_a3b_pretrain_8gpu_h100_bf16_mock_config() -> PretrainConfigContainer:
    """Return vision-projection pretraining for Qwen3.5/Qwen3.6-VL 35B-A3B on eight H100 GPUs.

    TP4, PP2, EP4 with sequence parallelism. The language and vision towers are frozen.
    Dataset-specific batch and execution overrides belong on the command line, so the recipe
    keeps its convergence defaults.
    """
    cfg = _pretrain_common()
    hf_path = "Qwen/Qwen3.5-35B-A3B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary; MLM binds the padded tokenizer size at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    cfg.model.freeze = FreezeConfig(target_modules=["*"], exclude_modules=["vision_model.*merger*"])
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.expert_model_parallel_size = 4
    _apply_h100_fusions(transformer)
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.overlap_grad_reduce = False
    cfg.data.dataset = MockVLMSFTDatasetConfig(
        seq_length=4096, hf_processor_path=hf_path, pad_to_max_length=True
    )
    cfg.data.dataloader.num_workers = 1
    cfg.data.dataloader.persistent_workers = False
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_35b_a3b_pretrain_config() -> PretrainConfigContainer:
    """Return full pretraining for Qwen3.5/Qwen3.6-VL 35B-A3B on 16 H100 GPUs.

    TP1, PP2 (32 and 48 Hybrid positions), EP8 with HybridEP, scoped language CUDA graphs and
    selective recompute; every tower trains. The recipe defaults to mock VLM data; maintained
    launchers may select a real dataset without changing the execution policy.

    Bridge launches it with, in addition to the common variables, CUDA_DEVICE_MAX_CONNECTIONS=32,
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=64,
    NUM_OF_TOKENS_PER_CHUNK_DISPATCH_API=64, NUM_OF_TOKENS_PER_CHUNK_PREPROCESSING_API=64,
    NVLINK_DOMAIN_SIZE=8, USE_MNNVL=0, NVTE_BWD_LAYERNORM_SM_MARGIN=0,
    NVTE_FWD_LAYERNORM_SM_MARGIN=0, NVTE_NORM_BWD_USE_CUDNN=1 and NVTE_NORM_FWD_USE_CUDNN=1.
    """
    cfg = _pretrain_common()
    hf_path = "Qwen/Qwen3.5-35B-A3B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 2
    # Hybrid counts the attention/GDN and MLP positions separately for each HF block. The first
    # stage also owns the vision encoder, so it keeps one block fewer.
    transformer.num_layers_in_first_pipeline_stage = 32
    transformer.num_layers_in_last_pipeline_stage = 48
    transformer.expert_model_parallel_size = 8
    _apply_h100_fusions(transformer)
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["core_attn", "gdn_norm_out", "moe_act"]
    transformer.overlap_dispatch_backward_with_experts_wgrad = True
    transformer.batch_p2p_sync = False
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "moe_router", "moe_preprocess"]
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = False
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.overlap_grad_reduce = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataset = MockVLMSFTDatasetConfig(
        seq_length=4096, hf_processor_path=hf_path, pad_to_max_length=True
    )
    cfg.data.dataloader.num_workers = 1
    cfg.data.dataloader.persistent_workers = False
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_122b_a10b_pretrain_128gpu_h100_bf16_mock_config() -> PretrainConfigContainer:
    """Return vision-projection pretraining for Qwen3.5-VL 122B-A10B on 128 H100 GPUs.

    TP4, PP8, CP2, EP8 with sequence parallelism. The language and vision towers are frozen.
    """
    cfg = _pretrain_common()
    hf_path = "Qwen/Qwen3.5-122B-A10B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary; MLM binds the padded tokenizer size at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    cfg.model.freeze = FreezeConfig(target_modules=["*"], exclude_modules=["vision_model.*merger*"])
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 8
    transformer.context_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.expert_model_parallel_size = 8
    _apply_h100_fusions(transformer)
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataset = MockVLMSFTDatasetConfig(
        seq_length=4096, hf_processor_path=hf_path, pad_to_max_length=True
    )
    cfg.data.dataloader.num_workers = 1
    cfg.data.dataloader.persistent_workers = False
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


# =============================================================================
# Dense full SFT on CORD-v2 (800M, 2B, 4B, 9B, 27B)
# =============================================================================


def qwen35_vl_800m_sft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Qwen3.5-VL 800M on CORD-v2 for one H100 GPU.

    TP1, MBS 2, GBS 32, sequence length 4096, LR 5e-6. With two KV heads, TP is at most 2.
    Bridge's recipe uses MBS 4, which runs out of memory with full-width 4,096-token batches: the
    FP32 logits alone take 15.2 GiB.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-0.8B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    _apply_h100_fusions(transformer)
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 2
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.min_lr = 5e-7
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_2b_sft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Qwen3.5-VL 2B on CORD-v2 for one H100 GPU.

    TP1, MBS 4, GBS 32, sequence length 4096, LR 5e-6. With two KV heads, TP is at most 2.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-2B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    _apply_h100_fusions(transformer)
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 4
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.min_lr = 5e-7
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_4b_sft_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Qwen3.5-VL 4B on CORD-v2 for two H100 GPUs.

    TP2, MBS 1, GBS 32, sequence length 4096, LR 5e-6. With four KV heads, TP is at most 4.
    Bridge's recipe uses MBS 4, which runs out of memory on two H100s even with Bridge's narrower
    batches; with full-width 4,096-token batches MBS 2 does too.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-4B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    _apply_h100_fusions(transformer)
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.min_lr = 5e-7
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_9b_sft_4gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Qwen3.5-VL 9B on CORD-v2 for four H100 GPUs.

    TP4, MBS 4, GBS 32, sequence length 4096, LR 5e-6. With four KV heads, TP is at most 4.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-9B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    _apply_h100_fusions(transformer)
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 4
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.min_lr = 5e-7
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_27b_sft_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Qwen3.5-VL 27B on CORD-v2 for 16 H100 GPUs.

    TP4, PP4 with sequence parallelism, MBS 4, GBS 32, sequence length 4096, LR 5e-6, selective
    recompute of core attention, the GDN output norm and the dense MLP.

    Bridge launches it with TORCH_DIST_USE_NCCL2=0 in addition to the common variables: PyTorch
    builds that back the nccl backend with ProcessGroupNCCL2 (NeMo 26.12 images) create every
    process group's communicator eagerly, and the first pipeline stage then runs out of memory.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-27B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.sequence_parallel = True
    _apply_h100_fusions(transformer)
    # At MBS 4 the first pipeline stage runs out of 80 GB in the first iteration without
    # recomputing the dense MLP too (Bridge measured about 72.6 of 79.1 GiB with it).
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["core_attn", "gdn_norm_out", "mlp"]
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 4
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.min_lr = 5e-7
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


# =============================================================================
# MoE full SFT on CORD-v2 (35B-A3B, 122B-A10B, 397B-A17B)
# =============================================================================


def qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Qwen3.5/Qwen3.6-VL 35B-A3B on CORD-v2 for 16 H100 GPUs.

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    TP1, PP2 (34 and 46 Hybrid positions), EP8 with HybridEP, full recompute of every layer,
    MBS 1, GBS 32, sequence length 4096, LR 2e-5. Full SFT keeps FP32 optimizer state, which
    fits only with recompute; scoped CUDA graphs cannot combine with full recompute, so the
    language and vision stacks run without graphs.

    Bridge launches it with, in addition to the common variables, CUDA_DEVICE_MAX_CONNECTIONS=32,
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=64,
    NUM_OF_TOKENS_PER_CHUNK_DISPATCH_API=64, NUM_OF_TOKENS_PER_CHUNK_PREPROCESSING_API=64,
    NVLINK_DOMAIN_SIZE=8, USE_MNNVL=0, NVTE_BWD_LAYERNORM_SM_MARGIN=0,
    NVTE_FWD_LAYERNORM_SM_MARGIN=0, NVTE_NORM_BWD_USE_CUDNN=1 and NVTE_NORM_FWD_USE_CUDNN=1.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-35B-A3B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    # Bridge's 16-GPU execution policy value; unused while the vision stack has no CUDA graphs.
    cfg.model.max_vision_cuda_graph_seq_length = 784
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 2
    # Hybrid counts the attention/GDN and MLP positions separately for each HF block.
    transformer.num_layers_in_first_pipeline_stage = 34
    transformer.num_layers_in_last_pipeline_stage = 46
    transformer.expert_model_parallel_size = 8
    _apply_h100_fusions(transformer, fuse_moe_router=True)
    transformer.overlap_dispatch_backward_with_experts_wgrad = True
    transformer.batch_p2p_sync = False
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 2e-5
    cfg.optimizer.min_lr = 2e-6
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.rng.te_rng_tracker = True
    cfg.mixed_precision = bf16_mixed()
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_122b_a10b_sft_48gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Qwen3.5-VL 122B-A10B on CORD-v2 for 48 H100 GPUs.

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    TP2, PP6, EP8 with sequence parallelism, full recompute of every layer, MBS 1, GBS 36,
    sequence length 4096, LR 2e-5.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-122B-A10B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 6
    transformer.expert_model_parallel_size = 8
    transformer.sequence_parallel = True
    _apply_h100_fusions(transformer, fuse_moe_router=True)
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 36
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 2e-5
    cfg.optimizer.min_lr = 2e-6
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_397b_a17b_sft_128gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Qwen3.5-VL 397B-A17B on CORD-v2 for 128 H100 GPUs.

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    TP2, PP4, EP32 with sequence parallelism, full recompute of every layer, MBS 1, GBS 32,
    sequence length 4096, LR 2e-5.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-397B-A17B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 32
    transformer.sequence_parallel = True
    _apply_h100_fusions(transformer, fuse_moe_router=True)
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 2e-5
    cfg.optimizer.min_lr = 2e-6
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


# =============================================================================
# Dense LoRA on CORD-v2 (800M, 2B, 4B, 9B, 27B)
# =============================================================================


def qwen35_vl_800m_peft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Qwen3.5-VL 800M on CORD-v2 for one H100 GPU.

    TP1, MBS 4, GBS 32, sequence length 4096, LR 1e-4.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-0.8B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 4
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 3e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    cfg.model.peft = LoRAConfig()
    return cfg


def qwen35_vl_2b_peft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Qwen3.5-VL 2B on CORD-v2 for one H100 GPU.

    TP1, MBS 4, GBS 32, sequence length 4096, LR 1e-4.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-2B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 4
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 3e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    cfg.model.peft = LoRAConfig()
    return cfg


def qwen35_vl_4b_peft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Qwen3.5-VL 4B on CORD-v2 for one H100 GPU.

    TP1, MBS 4, GBS 32, sequence length 4096, LR 1e-4.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-4B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 4
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 3e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    cfg.model.peft = LoRAConfig()
    return cfg


def qwen35_vl_9b_peft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Qwen3.5-VL 9B on CORD-v2 for one H100 GPU.

    TP1, MBS 4, GBS 32, sequence length 4096, LR 1e-4.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-9B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 4
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 3e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    cfg.model.peft = LoRAConfig()
    return cfg


def qwen35_vl_27b_peft_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Qwen3.5-VL 27B on CORD-v2 for two H100 GPUs.

    TP2, MBS 4, GBS 32, sequence length 4096, LR 1e-4.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-27B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.micro_batch_size = 4
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 3e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    cfg.model.peft = LoRAConfig()
    return cfg


# =============================================================================
# MoE LoRA on CORD-v2 (35B-A3B, 122B-A10B, 397B-A17B)
# =============================================================================


def qwen35_vl_35b_a3b_peft_4gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Qwen3.5/Qwen3.6-VL 35B-A3B on CORD-v2 for four H100 GPUs.

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    TP2, EP4 with sequence parallelism, full recompute of every layer, MBS 1, GBS 32, sequence
    length 4096, LR 2e-4.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-35B-A3B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.expert_model_parallel_size = 4
    transformer.sequence_parallel = True
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_router_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 2e-4
    cfg.optimizer.min_lr = 3e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    cfg.model.peft = LoRAConfig()
    return cfg


def qwen35_vl_35b_a3b_peft_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Qwen3.5/Qwen3.6-VL 35B-A3B on CORD-v2 for 16 H100 GPUs.

    The four-GPU recipe on Bridge's measured 16-GPU layout: TP1, PP2 (34 and 46 Hybrid
    positions), EP8 with HybridEP, no recompute, and scoped CUDA graphs for the language and
    vision stacks. Expert weight gradients are not delayed: the adapter wrappers do not support
    it.

    Bridge launches it with, in addition to the common variables, CUDA_DEVICE_MAX_CONNECTIONS=32,
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=64,
    NUM_OF_TOKENS_PER_CHUNK_DISPATCH_API=64, NUM_OF_TOKENS_PER_CHUNK_PREPROCESSING_API=64,
    NVLINK_DOMAIN_SIZE=8, USE_MNNVL=0, NVTE_BWD_LAYERNORM_SM_MARGIN=0,
    NVTE_FWD_LAYERNORM_SM_MARGIN=0, NVTE_NORM_BWD_USE_CUDNN=1 and NVTE_NORM_FWD_USE_CUDNN=1.
    """
    cfg = qwen35_vl_35b_a3b_peft_4gpu_h100_bf16_config()
    cfg.model.vision_cuda_graph_impl = "transformer_engine"
    cfg.model.vision_cuda_graph_scope = ["attn", "mlp"]
    cfg.model.max_vision_cuda_graph_seq_length = 784
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.pipeline_model_parallel_size = 2
    # Hybrid counts the attention/GDN and MLP positions separately for each HF block.
    transformer.num_layers_in_first_pipeline_stage = 34
    transformer.num_layers_in_last_pipeline_stage = 46
    transformer.expert_model_parallel_size = 8
    transformer.recompute_granularity = None
    transformer.recompute_method = None
    transformer.recompute_num_layers = None
    transformer.recompute_modules = []
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_hybridep_num_sms_preprocessing = 16
    transformer.moe_permute_fusion_into_hybridep = True
    transformer.batch_p2p_sync = False
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "moe_router", "moe_preprocess"]
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    return cfg


def qwen35_vl_122b_a10b_peft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Qwen3.5-VL 122B-A10B on CORD-v2 for eight H100 GPUs.

    TP2, EP8 with sequence parallelism, MBS 1, GBS 36, sequence length 4096, LR 2e-4.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-122B-A10B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.expert_model_parallel_size = 8
    transformer.sequence_parallel = True
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_router_fusion = True
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 36
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 2e-4
    cfg.optimizer.min_lr = 3e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    cfg.model.peft = LoRAConfig()
    return cfg


def qwen35_vl_397b_a17b_peft_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Qwen3.5-VL 397B-A17B on CORD-v2 for 32 H100 GPUs.

    TP2, EP32 with sequence parallelism, MBS 1, GBS 32, sequence length 4096, LR 2e-4.
    """
    cfg = _sft_common()
    hf_path = "Qwen/Qwen3.5-397B-A17B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.expert_model_parallel_size = 32
    transformer.sequence_parallel = True
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_router_fusion = True
    transformer.offload_modules = None
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 2e-4
    cfg.optimizer.min_lr = 3e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 200
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    cfg.model.peft = LoRAConfig()
    return cfg


__all__ = [
    "qwen35_vl_9b_pretrain_4gpu_h100_bf16_mock_config",
    "qwen35_vl_27b_pretrain_16gpu_h100_bf16_mock_config",
    "qwen35_vl_35b_a3b_pretrain_8gpu_h100_bf16_mock_config",
    "qwen35_vl_35b_a3b_pretrain_config",
    "qwen35_vl_122b_a10b_pretrain_128gpu_h100_bf16_mock_config",
    "qwen35_vl_800m_sft_1gpu_h100_bf16_config",
    "qwen35_vl_2b_sft_1gpu_h100_bf16_config",
    "qwen35_vl_4b_sft_2gpu_h100_bf16_config",
    "qwen35_vl_9b_sft_4gpu_h100_bf16_config",
    "qwen35_vl_27b_sft_16gpu_h100_bf16_config",
    "qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config",
    "qwen35_vl_122b_a10b_sft_48gpu_h100_bf16_config",
    "qwen35_vl_397b_a17b_sft_128gpu_h100_bf16_config",
    "qwen35_vl_800m_peft_1gpu_h100_bf16_config",
    "qwen35_vl_2b_peft_1gpu_h100_bf16_config",
    "qwen35_vl_4b_peft_1gpu_h100_bf16_config",
    "qwen35_vl_9b_peft_1gpu_h100_bf16_config",
    "qwen35_vl_27b_peft_2gpu_h100_bf16_config",
    "qwen35_vl_35b_a3b_peft_4gpu_h100_bf16_config",
    "qwen35_vl_35b_a3b_peft_16gpu_h100_bf16_config",
    "qwen35_vl_122b_a10b_peft_8gpu_h100_bf16_config",
    "qwen35_vl_397b_a17b_peft_32gpu_h100_bf16_config",
]
