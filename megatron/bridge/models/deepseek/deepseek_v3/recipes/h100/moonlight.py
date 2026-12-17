# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Moonlight-16B-A3B pretraining, SFT and PEFT using MLM config types and MLM's training loop.

The settings follow Bridge's Moonlight-16B H100 BF16 pretraining recipes of the same names at
7ba8133b3ea091f6a528d9b5c5d84b7315a7fa9d, adapted to native MLM config ownership.
No separate Bridge package is required. Moonlight uses the DeepSeek-V3 architecture without
a query LoRA. These are from-scratch mock training presets with a NullTokenizer over the
model's 163840-token vocabulary, as in Bridge. Model weights are not downloaded.
Constructing a recipe reads the Hugging Face model config of moonshotai/Moonlight-16B-A3B
at revision 476b36a473d4467f94469414bef6cee75c9c8172 (or its cached copy).

The ``*_sft_*`` recipes follow Bridge's Moonlight-16B H100 SFT recipes of the same names at
c935cf1354b6b5e953b5fddc2d031e6237374be6: full fine-tuning on SQuAD, packed offline by
_sft_common() into rows of the recipe's sequence length, with Moonlight's own tokenizer and
its 163842 rows. Training reads that tokenizer, which runs the repository's own code, and the
SQuAD dataset from the Hugging Face Hub (or their caches). MLM's tokenizer config has no
revision field, so the tokenizer comes from the repository's current revision, which is
still 476b36a473d4467f94469414bef6cee75c9c8172. Set cfg.checkpoint.pretrained_checkpoint to
a Megatron checkpoint of Moonlight-16B-A3B to fine-tune it; without one, training starts from
random weights.

The ``*_peft_*`` recipes follow Bridge's Moonlight-16B H100 PEFT recipes of the same names at
c935cf1354b6b5e953b5fddc2d031e6237374be6: LoRA with MLM's native PEFT on the same packed SQuAD
data and tokenizer. They train adapters on a frozen base, so they need
cfg.checkpoint.pretrained_checkpoint: a torch_dist Megatron checkpoint of Moonlight-16B-A3B.

Launch with MLM's recipe runner, for example:

    MODULE=megatron.bridge.models.deepseek.deepseek_v3.recipes.h100.moonlight
    python -m torch.distributed.run --nproc-per-node=8 examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:moonlight_16b_pretrain_8gpu_h100_bf16_config
    python -m torch.distributed.run --nproc-per-node=4 examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:moonlight_16b_peft_4gpu_h100_bf16_config \\
        checkpoint.pretrained_checkpoint=/path/to/moonlight_16b_checkpoint

Replace cfg.data and cfg.tokenizer together to train the pretraining recipes on tokenized
real data.

Native configs carry no process environment. Bridge launches every recipe here with the
variables below; export them before launching. The 16-GPU pretraining recipes and the TP1
SFT recipe need more, listed in their docstrings.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed
from megatron.training.peft import LoRAConfig


def moonlight_16b_pretrain_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the Moonlight-16B-A3B mock pretraining recipe for 8 H100 GPUs (TP2, EP8)."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "moonshotai/Moonlight-16B-A3B", revision="476b36a473d4467f94469414bef6cee75c9c8172"
    ).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.expert_model_parallel_size = 8
    transformer.expert_tensor_parallel_size = 1
    transformer.recompute_granularity = "selective"
    cfg.train.train_iters = 500_000
    cfg.train.global_batch_size = 2048
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 500_000
    cfg.ddp.grad_reduce_in_fp32 = False
    # Bridge's communication-overlap setup applies this bucket size at runtime when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.split = "99990,8,2"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.checkpoint.save_interval = 2000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def moonlight_16b_pretrain_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the bounded 100-step Moonlight-16B-A3B recipe for 16 H100 GPUs (TP1, EP8).

    GBS 1024 at MBS 2 with HybridEP flex dispatch and expert-parallel overlap. Each
    expert-parallel group stays inside one 8-GPU NVLink domain, so the two expert-data replicas
    dispatch no tokens across nodes.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32 (expert-parallel overlap needs more than one),
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128,
    NVLINK_DOMAIN_SIZE=8, NVTE_FWD_LAYERNORM_SM_MARGIN=20, NVTE_BWD_LAYERNORM_SM_MARGIN=20
    and USE_MNNVL=0.
    """
    cfg = moonlight_16b_pretrain_8gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.sequence_parallel = False
    transformer.recompute_granularity = None
    transformer.moe_router_fusion = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_shared_expert_overlap = False
    transformer.high_priority_a2a_comm_stream = True
    transformer.overlap_moe_expert_parallel_comm = True
    transformer.delay_wgrad_compute = True
    # DDP must know too: it then reduces the delayed weight gradients from backward_dw().
    cfg.ddp.delay_wgrad_compute = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 2
    cfg.scheduler.lr_warmup_iters = 40
    cfg.scheduler.lr_decay_iters = 100
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return the 16-GPU Moonlight-16B-A3B recipe with the settings bit-exact runs need.

    When ``deterministic_mode`` is set, MLM itself exports the deterministic NCCL, cuBLAS and
    Transformer Engine defaults (``megatron.training.determinism``) before the first kernel runs.
    """
    cfg = moonlight_16b_pretrain_16gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    transformer.deterministic_mode = True
    transformer.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    transformer.moe_router_aux_loss_fusion = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def moonlight_16b_sft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the 100-step Moonlight-16B-A3B full SFT recipe for 8 H100 GPUs (TP4, PP2, EP4).

    2K offline packs at GBS 32. Sequence parallelism pads each packed sequence to a multiple
    of 4, so this recipe packs SQuAD differently from the TP1 recipe, which pads to 1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "moonshotai/Moonlight-16B-A3B", revision="476b36a473d4467f94469414bef6cee75c9c8172"
    ).get_model_config()
    # All 163842 rows of the fine-tuning tokenizer, padded to a multiple of TP.
    cfg.model.vocab_size = 163844
    cfg.model.seq_length = 2048
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 2
    transformer.pipeline_model_parallel_layout = [
        ["embedding"] + ["decoder"] * 14,
        ["decoder"] * 13 + ["loss"],
    ]
    transformer.expert_model_parallel_size = 4
    transformer.sequence_parallel = True
    transformer.recompute_granularity = "selective"
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 50
    cfg.validation.eval_iters = 10
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.checkpoint.load = None
    cfg.ddp.average_in_collective = True
    cfg.data.dataset.offline_packing_specs.pad_seq_to_mult = 4
    cfg.data.dataset.seed = 1234
    cfg.tokenizer.tokenizer_model = "moonshotai/Moonlight-16B-A3B"
    cfg.tokenizer.trust_remote_code = True
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def moonlight_16b_sft_8gpu_h100_bf16_tp1_config() -> PretrainConfigContainer:
    """Return the bounded 100-step Moonlight-16B-A3B full SFT recipe for 8 H100 GPUs (TP1, EP8).

    8K offline packs at GBS 8 and MBS 1 keep 65,536 tokens per update without gradient
    accumulation. The model fits without activation recompute. It dispatches with HybridEP,
    overlaps expert-parallel communication, and keeps BF16 gradients and Adam moments with
    FP32 main parameters.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32 (expert-parallel overlap needs more than one),
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128,
    NVLINK_DOMAIN_SIZE=8, NVTE_FWD_LAYERNORM_SM_MARGIN=20, NVTE_BWD_LAYERNORM_SM_MARGIN=20
    and USE_MNNVL=0.
    """
    cfg = moonlight_16b_sft_8gpu_h100_bf16_config()
    cfg.model.vocab_size = 163842
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.pipeline_model_parallel_size = 1
    transformer.pipeline_model_parallel_layout = None
    transformer.expert_model_parallel_size = 8
    transformer.sequence_parallel = False
    transformer.recompute_granularity = None
    transformer.moe_router_fusion = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_shared_expert_overlap = False
    # Bridge turns this on for eager HybridEP dispatch of packed sequences.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    transformer.high_priority_a2a_comm_stream = True
    transformer.overlap_moe_expert_parallel_comm = True
    transformer.delay_wgrad_compute = True
    # DDP must know too: it then reduces the delayed weight gradients from backward_dw().
    cfg.ddp.delay_wgrad_compute = True
    # Bridge's communication-overlap setup keeps the overlaps on and sets this bucket size when
    # DP > 1. The optimizer owns the parameter-gather overlap natively.
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.train.global_batch_size = 8
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.data.dataset.seq_length = 8192
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 8192
    cfg.data.dataset.offline_packing_specs.pad_seq_to_mult = 1
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def moonlight_16b_sft_8gpu_h100_bf16_8k_config() -> PretrainConfigContainer:
    """Return the 8K-context Moonlight-16B-A3B full SFT recipe for 8 H100 GPUs (TP2, CP2, EP8).

    A 20-step long-context run at GBS 128 with its own optimizer settings (LR 1e-6, Adam
    epsilon 1e-5) and per-token loss, instead of the 2K recipe's 100-step settings.
    """
    cfg = moonlight_16b_sft_8gpu_h100_bf16_config()
    cfg.model.vocab_size = 163842
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 1
    transformer.pipeline_model_parallel_layout = None
    transformer.context_parallel_size = 2
    transformer.expert_model_parallel_size = 8
    transformer.cross_entropy_loss_fusion = False
    transformer.calculate_per_token_loss = True
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.train.train_iters = 20
    cfg.train.global_batch_size = 128
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-6
    cfg.optimizer.adam_beta2 = 0.98
    cfg.optimizer.adam_eps = 1e-5
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2
    cfg.scheduler.lr_decay_iters = 20
    cfg.checkpoint.save_interval = 50
    # Bridge's communication-overlap setup keeps the overlaps on and sets this bucket size when
    # DP > 1. The optimizer owns the parameter-gather overlap natively.
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.seq_length = 8192
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 8192
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def moonlight_16b_peft_2gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the 1000-step Moonlight-16B-A3B LoRA recipe for 2 H100 GPUs (TP1, EP2).

    4K offline packs at GBS 128 and learning rate 1e-4, with BF16 gradients and Adam moments.
    Bridge's default LoRA (rank 32, alpha 32) targets linear_qkv, linear_proj, linear_fc1 and
    linear_fc2. MLA has no fused linear_qkv, so the adapters sit on the attention output
    projection and on every MLP, the routed experts' included, with one adapter shared by
    all experts.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "moonshotai/Moonlight-16B-A3B", revision="476b36a473d4467f94469414bef6cee75c9c8172"
    ).get_model_config()
    # All 163842 rows of the fine-tuning tokenizer.
    cfg.model.vocab_size = 163842
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_model_parallel_size = 2
    transformer.recompute_granularity = "selective"
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 50
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_eps = 1e-5
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 1000
    cfg.checkpoint.save_interval = 50
    # Bridge's communication-overlap setup keeps the overlaps on and sets this bucket size when
    # DP > 1. The optimizer owns the parameter-gather overlap natively.
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.average_in_collective = True
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "moonshotai/Moonlight-16B-A3B"
    cfg.tokenizer.trust_remote_code = True
    cfg.model.peft = LoRAConfig()
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def moonlight_16b_peft_4gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the bounded 100-step Moonlight-16B-A3B LoRA recipe for 4 H100 GPUs (TP1, EP4).

    2K offline packs at GBS 32 and MBS 1, so DP 4 accumulates eight micro batches per step,
    with FP32 gradients and Adam moments. Rank-8, alpha-16 adapters sit on the four MLA
    attention projections only; the MLPs and experts stay frozen without adapters.
    """
    cfg = moonlight_16b_peft_2gpu_h100_bf16_config()
    cfg.model.seq_length = 2048
    transformer = cfg.model.transformer
    transformer.expert_model_parallel_size = 4
    transformer.recompute_granularity = None
    transformer.moe_router_fusion = True
    cfg.mixed_precision.grad_reduce_in_fp32 = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_iters = 10
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100
    cfg.checkpoint.save_interval = 100
    cfg.checkpoint.load = None
    cfg.data.dataset.seq_length = 2048
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 2048
    cfg.data.dataset.offline_packing_specs.pad_seq_to_mult = 4
    cfg.data.dataset.seed = 1234
    cfg.model.peft = LoRAConfig(
        target_modules=["linear_q_proj", "linear_kv_down_proj", "linear_kv_up_proj", "linear_proj"],
        dim=8,
        alpha=16,
    )
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = [
    "moonlight_16b_pretrain_8gpu_h100_bf16_config",
    "moonlight_16b_pretrain_16gpu_h100_bf16_config",
    "moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config",
    "moonlight_16b_sft_8gpu_h100_bf16_config",
    "moonlight_16b_sft_8gpu_h100_bf16_tp1_config",
    "moonlight_16b_sft_8gpu_h100_bf16_8k_config",
    "moonlight_16b_peft_2gpu_h100_bf16_config",
    "moonlight_16b_peft_4gpu_h100_bf16_config",
]
