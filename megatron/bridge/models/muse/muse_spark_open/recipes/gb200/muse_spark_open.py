# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Sources:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/muse_spark_open/gb200/muse_spark_open.py
# (pretraining) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/muse_spark_open/gb200/muse_spark_open.py
# (LoRA).

"""Muse Spark Open GB200 proxy pretraining and LoRA recipes for MLM's training loop.

Each recipe follows Bridge's recipe of the same name, adapted to native MLM config ownership. No
separate Bridge package is required. Constructing a recipe reads the Hugging Face config of
meta-models/Muse-Spark-Open-816B-A42B (a gated repository) or its cached copy, and training loads
the tokenizer from the same place; no weights are downloaded.

The 16-GPU pretraining proxy follows Bridge at b690617f90af2419fcaf372dd31dda4a5712ce90.
It trains the first six decoder blocks at full width on mock text for 100 steps, with the
vision and audio towers frozen and deterministic mode enabled. To start from natural expert
routing, pass an imported checkpoint cut to those six blocks as checkpoint.pretrained_checkpoint.

The LoRA recipes follow Bridge at c935cf1354b6b5e953b5fddc2d031e6237374be6. Both require
an imported Muse Spark Open checkpoint in torch_dist format at checkpoint.pretrained_checkpoint.
The 64-GPU recipe adapts the attention projections, every routed expert and the latent MoE
projections on Tulu 3 conversations packed offline into 4K rows. The 16-GPU image-text recipe
adapts the attention projections on CORD-v2 receipts. The perception towers stay frozen.
Keep the base checkpoint for resuming. Adapter checkpoints hold the adapters and training state.

As in Bridge, the recipes run MLM's VLM forward step: the Muse model takes full sequences and
partitions them for context parallelism itself, and text batches carry no visual inputs. The step
reads its own batch on every rank, so MLM's config entry point builds the GPT datasets on every
rank for it.

HybridEP dispatches the 256 routed experts within one NVL72 domain. For text LoRA on 64 GB200
GPUs, run this command on each of the 16 nodes.

    MODULE=megatron.bridge.models.muse.muse_spark_open.recipes.gb200.muse_spark_open
    python -m torch.distributed.run --nnodes=16 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:muse_spark_open_peft_64gpu_gb200_bf16_config \\
        checkpoint.pretrained_checkpoint=<imported Muse Spark Open checkpoint>

Export the following variables before launching text LoRA. For the proxy and image-text LoRA,
set NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN to 16 to match the expert-parallel group size.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=64 NVLINK_DOMAIN_SIZE=72 USE_MNNVL=1

For the proxy Bridge also exports its determinism variables. MLM's deterministic mode sets
NCCL_ALGO=Ring, CUBLAS_WORKSPACE_CONFIG=:4096:8, NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 and
NCCL_EP_HT_EM_AG_SCAN_MODE=1 itself; export MAMBA_DETERMINISTIC=1 CAUSAL_CONV1D_DETERMINISTIC=1
as Bridge does.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRAConfig

_MODEL_ID = "meta-models/Muse-Spark-Open-816B-A42B"
_TULU3_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"
_CORD_V2_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"


def muse_spark_open_pretrain_16gpu_gb200_bf16_proxy_config() -> PretrainConfigContainer:
    """Return the deterministic six-block Muse Spark Open proxy for 16 GB200 GPUs (EP16).

    The proxy keeps the first six of the 62 decoder blocks at full width, with their attention
    schedule: sliding-window attention with RoPE in blocks 0, 2, 3 and 4, and full attention
    without RoPE in blocks 1 and 5. TP1/PP1/EP16 makes the 16 GPUs one HybridEP group inside one
    NVL72 domain, and the 16 data-parallel replicas run 16 microbatches each per step at GBS 256.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    # As in Bridge, the tokenizer sizes the vocabulary, not the Hugging Face config. MLM binds the
    # padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    # The first six decoder blocks: each is an attention position followed by an MoE position.
    cfg.model.hybrid_layer_pattern = "*E" * 6
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_audio_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.num_layers = 12
    # Per position: sliding-window attention in blocks 0, 2, 3 and 4, and no RoPE in the
    # full-attention blocks 1 and 5.
    transformer.window_attn_skip_freq = [1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0]
    transformer.no_rope_freq = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    transformer.expert_model_parallel_size = 16
    transformer.cp_comm_type = "a2a"
    # Deterministic mode requires the unfused router aux-loss kernels.
    transformer.deterministic_mode = True
    transformer.moe_router_aux_loss_fusion = False
    transformer.bias_activation_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.moe_router_fusion = True
    transformer.deallocate_pipeline_outputs = True
    # HybridEP: the EP16 group is all 16 ranks (4 nodes) in one NVL72 domain.
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    return cfg


def muse_spark_open_peft_64gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return a one-epoch Muse Spark Open LoRA recipe on 100K packed Tulu 3 conversations for 64
    GB200 GPUs.

    Rank-32, alpha-32 adapters train on the attention projections, every routed expert (one adapter
    pair per expert) and the latent MoE projections of the frozen base. TP4/PP1/EP64 with sequence
    parallelism makes the 64 GPUs (16 nodes) one EP64 HybridEP group in one NVL72 domain and leaves
    16 data-parallel replicas, each running eight microbatches per step; 85 steps at GBS 128 make
    one epoch of the 10,951 packs. Pass the base as checkpoint.pretrained_checkpoint.
    """
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.seq_length = 4096
    # Text-only data never exercises the perception towers.
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_audio_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.expert_model_parallel_size = 64
    transformer.cp_comm_type = "a2a"
    transformer.sequence_parallel = True
    transformer.cross_entropy_loss_fusion = True
    transformer.bias_activation_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.moe_router_fusion = True
    transformer.deallocate_pipeline_outputs = True
    # HybridEP: the EP64 group is all 64 ranks (16 nodes) in one NVL72 domain.
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    # Packed sequences give EP ranks different token counts; HybridEP needs equal ones, so pad to
    # the group's maximum.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 85
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 85
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.hf_dataset = HFDatasetSourceConfig(
        dataset_name="tulu3", split="train[:100000]", load_kwargs={"revision": _TULU3_REVISION}
    )
    cfg.data.dataset.hf_output_root = "work/data/muse-spark-open/tulu3-100k-peft-gb200-4k"
    cfg.data.dataset.hf_validation_proportion = None
    cfg.data.dataset.seed = 1234
    cfg.data.dataset.preprocessing = ChatSFTPreprocessingConfig()
    cfg.data.dataset.do_validation = False
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 4096
    cfg.data.dataset.offline_packing_specs.max_single_sequence_length = 4096 - 4
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 85
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    cfg.model.peft = LoRAConfig(
        target_modules=[
            "linear_qkv",
            "linear_proj",
            "linear_fc1",
            "linear_fc2",
            "fc1_latent_proj",
            "fc2_latent_proj",
        ],
        share_expert_adapters=False,
    )
    return cfg


def muse_spark_open_peft_16gpu_gb200_bf16_multimodal_config() -> PretrainConfigContainer:
    """Return a 100-step Muse Spark Open LoRA recipe on image-text CORD-v2 data for 16 GB200 GPUs.

    Rank-8, alpha-16 adapters train on the attention projections of the frozen base; the vision
    and audio towers get none. TP4/PP1/EP16 with sequence parallelism makes the 16 GPUs (4 nodes)
    one EP16 HybridEP group in one NVL72 domain and leaves four data-parallel replicas, two samples
    each per step. Pass the base as checkpoint.pretrained_checkpoint.
    """
    from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.expert_model_parallel_size = 16
    transformer.cp_comm_type = "a2a"
    transformer.sequence_parallel = True
    transformer.cross_entropy_loss_fusion = True
    # The model config leaves these Megatron Core fusions and pipeline-output deallocation off;
    # they shorten the step and lower peak memory.
    transformer.bias_activation_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.moe_router_fusion = True
    transformer.deallocate_pipeline_outputs = True
    # HybridEP: the EP16 group is all 16 ranks (4 nodes) in one NVL72 domain.
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(
            dataset_name="cord_v2", split="train", load_kwargs={"revision": _CORD_V2_REVISION}
        ),
        hf_processor_path=_MODEL_ID,
        hf_processor_kwargs={"max_image_tokens": 256},
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 4
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_throughput = True
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    cfg.model.peft = LoRAConfig(target_modules=["linear_qkv", "linear_proj"], dim=8, alpha=16)
    return cfg
