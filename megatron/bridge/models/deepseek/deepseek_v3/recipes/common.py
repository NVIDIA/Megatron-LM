# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Settings from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek

"""Shared DeepSeek-V3 training defaults and 256-GPU NVL72 tuning."""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.benchmark import apply_benchmark_defaults
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.comm_overlap import CommOverlapConfig
from megatron.training.config.mixed_precision import MixedPrecisionConfig


def _deepseek_v3_pretrain(*, benchmark_mode: bool) -> PretrainConfigContainer:
    """Build a fresh V3 training config with the original tokenizer and optimizer policy."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("deepseek-ai/DeepSeek-V3").get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.init_method_std = 0.006
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_shared_expert_overlap = False

    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 4096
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
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.checkpoint.save_interval = 2000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"

    if benchmark_mode:
        apply_benchmark_defaults(cfg)
    else:
        # Training binds the padded tokenizer size at startup. Benchmarks retain the HF shape.
        cfg.model.vocab_size = None
    return cfg


def _nvl72_pretrain(
    *,
    benchmark_mode: bool,
    precision: MixedPrecisionConfig,
    pp: int,
    ep: int,
    recompute_modules: list[str],
) -> PretrainConfigContainer:
    """Configure the 16 interleaved stages and NCCL EP shared by 256-GPU V3 recipes."""
    cfg = _deepseek_v3_pretrain(benchmark_mode=benchmark_mode)
    precision.grad_reduce_in_fp32 = False
    cfg.mixed_precision = precision

    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.sequence_parallel = False
    transformer.pipeline_model_parallel_size = pp
    transformer.virtual_pipeline_model_parallel_size = 16 // pp
    transformer.pipeline_model_parallel_layout = "Et*4|(t*4|)*14tmL"
    transformer.expert_model_parallel_size = ep
    transformer.context_parallel_size = 1
    transformer.moe_flex_dispatcher_backend = "ncclep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_use_grouped_tensor = True
    transformer.moe_router_fusion = True
    transformer.apply_rope_fusion = True
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = recompute_modules
    transformer.use_te_rng_tracker = True
    cfg.rng.te_rng_tracker = True
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False, overlap_grad_reduce=True)

    if precision.fp8 or precision.fp4:
        transformer.cuda_graph_impl = "full_iteration"
        transformer.cuda_graph_modules = []
        transformer.fp8_output_proj = bool(precision.fp8)
        if precision.fp4:
            precision.fp8_dot_product_attention = True
            transformer.mla_down_proj_fusion = True
        _configure_quantized_moe(cfg)
    else:
        transformer.cuda_graph_impl = "transformer_engine"
        transformer.cuda_graph_modules = ["attn", "moe_router", "moe_preprocess"]
    return cfg


def _configure_quantized_moe(cfg: PretrainConfigContainer) -> None:
    """Overlap expert communication and stash activations for MXFP8 and NVFP4."""
    transformer = cfg.model.transformer
    transformer.high_priority_a2a_comm_stream = True
    transformer.moe_expert_rank_capacity_factor = 1.5
    transformer.moe_mlp_glu_interleave_size = 32
    transformer.moe_pad_experts_for_cuda_graph_inference = True
    transformer.moe_paged_stash = True
    transformer.moe_paged_stash_buffer_size_factor_cpu = 1.0
    transformer.moe_paged_stash_buffer_size_factor_cuda = 1.2
    transformer.use_transformer_engine_op_fuser = True
    cfg.comm_overlap.delay_wgrad_compute = True
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = True
