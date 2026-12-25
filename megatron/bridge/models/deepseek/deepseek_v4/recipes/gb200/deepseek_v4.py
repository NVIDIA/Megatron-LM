# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DeepSeek-V4-Flash proxy pretraining on eight GB200 GPUs.

The six-block proxy follows Megatron Bridge's recipe of the same name at
965cea7700bcbdd59f488dcb53f78a223ff41631 (``recipes/deepseek/gb200/deepseek_v4.py``).
It trains from scratch on mock data and enables fused mHC on Blackwell GPUs. Building the
recipe reads the Hugging Face config of deepseek-ai/DeepSeek-V4-Flash or its cached copy.
Training loads the tokenizer from the same repository.

Launch from the repository root on each of two nodes.

    MODULE=megatron.bridge.models.deepseek.deepseek_v4.recipes.gb200.deepseek_v4
    python -m torch.distributed.run --nnodes=2 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config \\
        checkpoint.save_optim=False

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Export these variables and the ones in the recipe docstring before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import (
    deepseek_v4_supports_blackwell_fused_kernels,
)
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.comm_overlap import CommOverlapConfig


def deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the six-layer DeepSeek-V4-Flash proxy BF16 pretraining recipe for 8 GB200 GPUs (EP8).

    The proxy keeps DeepSeek-V4-Flash's first six blocks and its MTP layer at full width: two
    sliding-window, two CSA (with the DSA indexer) and two HCA attention layers, mHC
    hyper-connections, and 256-expert top-6 MoE whose first three layers are hash-routed. It keeps
    natural expert routing with HybridEP on one pipeline stage and trains the DSA indexer.
    Set checkpoint.save_optim=False when using HybridEP.

    Besides the module's launch environment, Bridge also exports CUDA_DEVICE_MAX_CONNECTIONS=32,
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128,
    NVLINK_DOMAIN_SIZE=72, USE_MNNVL=1, NVTE_FWD_LAYERNORM_SM_MARGIN=20,
    NVTE_BWD_LAYERNORM_SM_MARGIN=20, NVTE_NORM_FWD_USE_CUDNN=1, NVTE_NORM_BWD_USE_CUDNN=1 and
    NVTE_ALLOW_NONDETERMINISTIC_ALGO=0.
    """
    use_fused_mhc = deepseek_v4_supports_blackwell_fused_kernels()
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("deepseek-ai/DeepSeek-V4-Flash").get_model_config()
    # Blocks 0-5 (sliding, sliding, CSA, HCA, CSA, HCA) and the MTP depth. The compression ratios
    # list each hybrid layer: six attention/MoE pairs, then the MTP depth's sliding-window attention
    # and MoE layers.
    cfg.model.hybrid_layer_pattern = "WEWECEHECEHE"
    transformer = cfg.model.transformer
    transformer.num_layers = 12
    transformer.csa_compress_ratios = [0, 0, 0, 0, 4, 0, 128, 0, 4, 0, 128, 0, 0, 0]
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_model_parallel_size = 8
    transformer.expert_tensor_parallel_size = 1
    transformer.attention_backend = AttnBackend.auto
    transformer.dsa_kernel_backend = "cudnn"
    transformer.use_fused_mhc = use_fused_mhc
    # Fused mHC only supports eps outside the sqrt.
    transformer.mhc_norm_eps_inside_sqrt = not use_fused_mhc
    transformer.dsa_indexer_loss_coeff = 0.01
    transformer.dsa_indexer_use_sparse_loss = True
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_shared_expert_overlap = False
    transformer.moe_router_fusion = True
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["mhc", "mla_up_proj"]
    transformer.offload_modules = None
    transformer.cuda_graph_modules = []
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 2000
    cfg.optimizer.lr = 2.7e-4
    cfg.optimizer.min_lr = 2.7e-5
    cfg.optimizer.adam_eps = 1e-20
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 1_000_000
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    # Hash routing looks experts up by token ID, so the proxy reads DeepSeek-V4 tokens and keeps
    # the model's 129,280-row vocabulary, which the imported embeddings and routing tables use.
    cfg.tokenizer.tokenizer_model = "deepseek-ai/DeepSeek-V4-Flash"
    cfg.checkpoint.save_interval = 2000
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    cfg.comm_overlap.overlap_grad_reduce = True
    cfg.comm_overlap.delay_wgrad_compute = False
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = ["deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config"]
