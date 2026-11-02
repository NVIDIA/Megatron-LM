# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MiniMax-M3 pretraining and SFT using MLM config types and MLM's training loop.

minimax_m3_pretrain_256gpu_h100_bf16_config follows Bridge's recipe of the same name at
d88be3081f5cc3ddeb3e7c62bb28cd758641a79f (recipes/minimax/h100/minimax_m3.py), adapted to
native MLM config ownership. No separate Bridge package is required. As in Bridge, the recipe
trains MiniMax-M3's language model (428B total, about 23B active parameters) from scratch on
mock data with a 32000-token NullTokenizer, not the checkpoint's vocabulary. Model weights are
not downloaded: constructing the recipe reads the Hugging Face config of MiniMaxAI/MiniMax-M3
(or its cached copy).

The pretraining recipe differs from Bridge's in one setting: gradients are reduced in FP32, not
BF16. MiniMax-M3 keeps its router weights in FP32, and on Megatron-LM main the precision-aware
optimizer's gradient norm fails on mixed BF16/FP32 gradients (Megatron Core bug, fix in #10375).
Reducing in FP32 keeps every gradient FP32.

minimax_m3_sft_128gpu_h100_bf16_config follows Bridge's recipe of the same name at
c935cf1354b6b5e953b5fddc2d031e6237374be6: full fine-tuning of the language model on SQuAD,
packed offline by _sft_common() into 4096-token rows, with MiniMax-M3's own tokenizer and
vocabulary. Training reads that tokenizer and the SQuAD dataset from the Hugging Face Hub (or
their caches). Set cfg.checkpoint.pretrained_checkpoint to a Megatron checkpoint of the model to
fine-tune it; without one, training starts from random weights.

Launch with MLM's examples/bridge/recipes/run_recipe.py. On each of the 32 nodes (16 for the SFT
recipe), for example:

    MODULE=megatron.bridge.models.minimax.minimax_m3.recipes.h100.minimax_m3
    python -m torch.distributed.run --nnodes=32 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:minimax_m3_pretrain_256gpu_h100_bf16_config

For the pretraining recipe, replace cfg.data and cfg.tokenizer together to train on tokenized
real data.

Native configs carry no process environment. Bridge launches both recipes with the variables
below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8 NVLINK_DOMAIN_SIZE=8 USE_MNNVL=0
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.comm_overlap import CommOverlapConfig


def minimax_m3_pretrain_256gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the MiniMax-M3 BF16 pretraining recipe for 256 GPUs (TP2, PP4, EP32)."""
    cfg = _pretrain_common()
    vlm_config = AutoBridge.from_hf_pretrained("MiniMaxAI/MiniMax-M3").get_model_config()
    cfg.model = vlm_config.to_text_config()
    # Match Bridge's tokenizer-owned vocabulary policy for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    # Bridge reads this config with trust_remote_code=True. The repository's config class
    # declares no attention dropout, so Bridge's model keeps Megatron's default.
    transformer.attention_dropout = 0.1
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 32
    transformer.sequence_parallel = True
    transformer.cross_entropy_fusion_impl = "te"
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["moe_act"]
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 2048
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    # Bridge reduces gradients in BF16, but on Megatron-LM main the precision-aware optimizer's
    # gradient norm fails on mixed BF16/FP32 gradients (Core bug, fix in #10375). Reducing in
    # FP32 keeps every gradient FP32.
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.checkpoint.save_interval = 2000
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    cfg.comm_overlap.delay_wgrad_compute = False
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def minimax_m3_sft_128gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the MiniMax-M3 full SFT recipe for 128 GPUs (TP2, PP4, EP32) on packed SQuAD."""
    cfg = _sft_common()
    vlm_config = AutoBridge.from_hf_pretrained("MiniMaxAI/MiniMax-M3").get_model_config()
    cfg.model = vlm_config.to_text_config()
    transformer = cfg.model.transformer
    # Bridge reads this config with trust_remote_code=True. The repository's config class
    # declares no attention dropout, so Bridge's model keeps Megatron's default.
    transformer.attention_dropout = 0.1
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 32
    transformer.sequence_parallel = True
    transformer.cross_entropy_fusion_impl = "te"
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["moe_act"]
    # Bridge enables this for packed (THD) data with the HybridEP dispatcher: packed token
    # counts can differ across dispatcher ranks.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.tokenizer.tokenizer_model = "MiniMaxAI/MiniMax-M3"
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    cfg.comm_overlap.delay_wgrad_compute = False
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg
