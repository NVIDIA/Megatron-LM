# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Kimi K3 GB300 pretraining using MLM config types and MLM's training loop.

The recipe follows the Megatron Bridge recipe of the same name at
d88be3081f5cc3ddeb3e7c62bb28cd758641a79f (``recipes/kimi/gb300/kimi_k3.py``), adapted to
native MLM config ownership. No separate Bridge package is required. As in Bridge, it is an
early, unoptimized library recipe with no full-model performance or convergence result, and a
from-scratch mock training preset: model weights are not downloaded. Constructing the recipe
reads the Hugging Face config of moonshotai/Kimi-K3, which needs the repository's remote code,
or of the local snapshot that KIMI_K3_HF_PATH names. Training loads the tokenizer from the same
place. Context and virtual pipeline parallelism are not supported by the Kimi K3 model.

As in Bridge, finalizing the config splits the 93 Kimi K3 blocks over the pipeline stages
(24/23/23/23 at PP4); cfg.model.pipeline_block_counts chooses another split.

Launch with MLM's examples/bridge/recipes/run_recipe.py. On each of the 128 nodes, for example:

    MODULE=megatron.bridge.models.kimi.kimi_k3.recipes.gb300.kimi_k3
    python -m torch.distributed.run --nnodes=128 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:kimi_k3_pretrain_512gpu_gb300_bf16_config

Replace cfg.data and cfg.checkpoint to train on tokenized data from a chosen checkpoint.

Bridge's recipe also keeps the Adam states and FP32 master weights on the CPU between updates
(chunked optimizer-state offload, 256 MiB windows), a Megatron Core feature that is only on its
dev branch so far. Here they stay on the GPUs; the optimizer math is the same.

Native configs carry no process environment. Bridge launches this recipe with the variables
below; export them before launching.

    CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_DEBUG=VERSION NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0
    NCCL_PXN_DISABLE=1 NVTE_ALLOW_NONDETERMINISTIC_ALGO=1 NVTE_BWD_LAYERNORM_SM_MARGIN=0
    NVTE_FWD_LAYERNORM_SM_MARGIN=0 NVTE_NORM_BWD_USE_CUDNN=1 NVTE_NORM_FWD_USE_CUDNN=1
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_AVOID_RECORD_STREAMS=0
    TORCH_NCCL_HIGH_PRIORITY=1

Bridge also turns on Megatron Core's experimental flag, which MLM's native configs do not
expose. It changes nothing here: the flag only selects fused kernels for the all-to-all
dispatcher's quantization padding and for DeepEP, and this BF16 recipe dispatches with HybridEP.
"""

import os
from pathlib import Path

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer


def kimi_k3_pretrain_512gpu_gb300_bf16_config() -> PretrainConfigContainer:
    """Return the Kimi K3 BF16 pretraining recipe for 512 GB300 GPUs (TP4, PP4, EP128)."""
    hf_path = os.environ.get("KIMI_K3_HF_PATH", "moonshotai/Kimi-K3")
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(hf_path, trust_remote_code=True).get_model_config()
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 128
    transformer.expert_tensor_parallel_size = 1
    transformer.sequence_parallel = True
    transformer.attention_backend = AttnBackend.fused
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.cross_entropy_fusion_impl = "native"
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    # Checkpoint a complete source block (attention + FFN) per chunk.
    transformer.recompute_num_layers = 2
    cfg.train.train_iters = 10000
    cfg.train.global_batch_size = 128
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.optimizer.lr = 1e-5
    cfg.optimizer.min_lr = 0.0
    cfg.optimizer.params_dtype = torch.bfloat16
    # The first AttnRes branch has unused score parameters, so gradient-ready hooks cannot
    # overlap every bucket's reduction (ddp.overlap_grad_reduce below), which overlapping the
    # parameter gathers needs.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 100
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 10000
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.dist.distributed_timeout_minutes = 60
    cfg.data.dataset.sequence_length = 8192
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.tokenizer.vocab_file = (
        str(Path(hf_path) / "tiktoken.model") if Path(hf_path).is_dir() else None
    )
    cfg.tokenizer.trust_remote_code = True
    cfg.logger.log_interval = 1
    cfg.logger.log_memory_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.log_device_memory_used = True
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = ["kimi_k3_pretrain_512gpu_gb300_bf16_config"]
