# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GLM-5.2 H100 pretraining using MLM config types and MLM's training loop.

The recipe follows the Megatron Bridge recipe of the same name at
d88be3081f5cc3ddeb3e7c62bb28cd758641a79f (``recipes/glm/h100/glm5.py``), adapted to
native MLM config ownership. No separate Bridge package is required. It is a bounded
from-scratch mock pretraining preset. Model weights are not downloaded: constructing the
recipe reads the Hugging Face config of zai-org/GLM-5.2 at the revision Bridge pins (or
its cached copy). The GLM tokenizer loads at startup from the repository's main branch,
since MLM's TokenizerConfig has no revision field.

As in Bridge, the recipe uses the HybridEP MoE dispatcher and the TileLang DSA kernels.
Both compile their kernels in every process during the first training step, and the
pipeline stages reach that point one after another, so the first step takes far longer
than later steps. TileLang loads the compiled kernels from TMPDIR, which must be on a
filesystem that allows executing files. Its DSA backward kernels accumulate with
floating-point atomics, so runs with deterministic mode enabled are not bit-for-bit
reproducible. The GB200 recipes are in ``megatron.bridge.models.glm.glm5.recipes.gb200.glm5``.

Launch with MLM's examples/bridge/recipes/run_recipe.py. On each of the 52 nodes, for
example:

    MODULE=megatron.bridge.models.glm.glm5.recipes.h100.glm5
    python -m torch.distributed.run --nnodes=52 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:glm52_pretrain_416gpu_h100_bf16_config

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Native configs carry no process environment. Bridge launches the recipe with the
variables below; export them before launching. The last three describe HybridEP's 8-GPU
NVLink domains on H100.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8 NVLINK_DOMAIN_SIZE=8 USE_MNNVL=0
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.glm.glm5.glm5_config import split_glm_pattern
from megatron.training.config import PretrainConfigContainer


def glm52_pretrain_416gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5.2 bounded pretraining recipe for 416 H100 GPUs (TP1, PP13, EP32)."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5.2", revision="4d67f66cc64d3219133b767c253b2ad1425c6c88"
    ).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary policy for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    # Each pipeline stage starts on a layer that computes its own DSA top-k indices.
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [6, 4] + [8] * 6 + [4] * 5
    )
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 13
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    # docker/Dockerfile.ci.dev builds FlashMLA, which the cuDNN DSA backend runs, without H100
    # (sm_90) kernels. TileLang compiles the DSA kernels for the local GPU instead.
    transformer.dsa_kernel_backend = "tilelang"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    cfg.logger.log_interval = 1
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5.2"
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    # HybridEP and TileLang compile their kernels at the first step, one pipeline stage after
    # another, so the first stage waits in a pipeline send or receive for far longer than the
    # 10-minute default. Bridge sizes this for compilation well above what it measured.
    cfg.dist.distributed_timeout_minutes = 240
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = ["glm52_pretrain_416gpu_h100_bf16_config"]
