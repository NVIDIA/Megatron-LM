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
# (SFT).

"""Muse Spark Open GB200 pretraining and SFT recipes using MLM config types and MLM's training loop.

Each recipe follows Bridge's recipe of the same name, adapted to native MLM config ownership. No
separate Bridge package is required. Constructing a recipe reads the Hugging Face config of
meta-models/Muse-Spark-Open-816B-A42B (a gated repository) or its cached copy, and training loads
the tokenizer from the same place; no weights are downloaded.

The 16-GPU pretraining proxy follows Bridge at b690617f90af2419fcaf372dd31dda4a5712ce90.
It trains the first six decoder blocks at full width on mock text for 100 steps, with the
vision and audio towers frozen and deterministic mode enabled. To start from natural expert
routing, pass an imported checkpoint cut to those six blocks as checkpoint.pretrained_checkpoint.

The full SFT recipes follow Bridge at c935cf1354b6b5e953b5fddc2d031e6237374be6. They train
the language model with both perception towers frozen. Training reads the Tulu 3 SFT mixture
(allenai/tulu-3-sft-mixture) from the Hugging Face Hub or its cache and packs it offline into
4K, 8K or 32K rows under data.dataset.hf_output_root. Set checkpoint.pretrained_checkpoint to
an imported Muse Spark Open checkpoint to fine-tune it. Otherwise training starts from random
weights.

The ``*_peft_*`` recipes also follow Bridge at c935cf1354b6b5e953b5fddc2d031e6237374be6. They train
LoRA adapters on a frozen base, which training loads from checkpoint.pretrained_checkpoint: an
imported Muse Spark Open checkpoint in torch_dist format, required. The 64-GPU recipe adapts the
attention projections, every routed expert and the latent MoE projections on the 4K SFT recipe's
packed Tulu 3 data; the ``*_multimodal`` one adapts the attention projections on the image-text
CORD-v2 data. The perception towers name their projections differently, so they get no adapters
and stay frozen. Adapter checkpoints hold the adapters and the training state but not the base, so
keep the base checkpoint to resume.

As in Bridge, the recipes run MLM's VLM forward step: the Muse model takes full sequences and
partitions them for context parallelism itself, and text batches carry no visual inputs. The step
reads its own batch on every rank, so MLM's config entry point builds the GPT datasets on every
rank for it.

Every recipe dispatches the 256 routed experts with HybridEP, which needs each expert-parallel
group inside one NVL72 NVLink domain (16 nodes of 4 GPUs); allocate nodes in 16-node segments.
For 32K SFT on 192 GPUs, run this command on each of the 48 nodes.

    MODULE=megatron.bridge.models.muse.muse_spark_open.recipes.gb200.muse_spark_open
    python -m torch.distributed.run --nnodes=48 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:muse_spark_open_sft_192gpu_gb200_bf16_long_context_config \\
        checkpoint.pretrained_checkpoint=<imported Muse Spark Open checkpoint>

Native configs carry no process environment. Bridge launches these recipes with the variables
below; export them before launching, with NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN set to the
recipe's expert-parallel size. Use 32 for 32K SFT, 64 for 4K and 8K SFT and text LoRA,
and 16 for the proxy and image-text LoRA.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=32 NVLINK_DOMAIN_SIZE=72 USE_MNNVL=1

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


def muse_spark_open_sft_192gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return a one-epoch Muse Spark Open full SFT recipe on 100K packed Tulu 3 conversations for
    192 GB200 GPUs.

    The first 100,000 Tulu 3 conversations pack into 10,951 4K sequences; 85 steps at GBS 128 make
    one epoch. TP4/PP3/EP64 with sequence parallelism makes each pipeline stage one EP64 HybridEP
    group (16 nodes) in one NVL72 domain and leaves 16 data-parallel replicas, each running eight
    microbatches per step.
    """
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.seq_length = 4096
    # Text-only data never exercises the perception towers.
    cfg.model.freeze_audio_model = True
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    # Each decoder block has two Hybrid positions. Keep the checkpoint's pattern and
    # put 21 blocks on the first stage, 22 on the second and the remaining 19 on the last.
    pattern = cfg.model.hybrid_layer_pattern
    first_end = 2 * 21
    second_end = first_end + 2 * 22
    cfg.model.hybrid_layer_pattern = "|".join(
        (pattern[:first_end], pattern[first_end:second_end], pattern[second_end:])
    )
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 3
    transformer.expert_model_parallel_size = 64
    transformer.cp_comm_type = "a2a"
    transformer.sequence_parallel = True
    transformer.cross_entropy_loss_fusion = True
    transformer.bias_activation_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.moe_router_fusion = True
    transformer.deallocate_pipeline_outputs = True
    # Each EP64 group spans one pipeline stage.
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    transformer.attention_backend = "auto"
    # Packed sequences give EP ranks different token counts; HybridEP needs equal ones, so pad to
    # the group's maximum.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 85
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 85
    cfg.data.dataset.seq_length = 4096
    cfg.data.dataset.hf_dataset = HFDatasetSourceConfig(
        dataset_name="tulu3", split="train[:100000]", load_kwargs={"revision": _TULU3_REVISION}
    )
    cfg.data.dataset.hf_output_root = "work/data/muse-spark-open/tulu3-100k-full-sft-gb200-4k"
    # On the first run, rank 0 packs the 100K rows while the other ranks wait: about 12.5 minutes on
    # an 8-H100 node, past the 10-minute default.
    cfg.dist.distributed_timeout_minutes = 60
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
    cfg.checkpoint.save_optim = False
    cfg.checkpoint.save_rng = False
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    return cfg


def muse_spark_open_sft_256gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return a 100-step Muse Spark Open full SFT recipe on packed Tulu 3 data for 256 GB200 GPUs
    with four pipeline stages.

    The data is Tulu 3 train[:10000] packed to 8K at GBS 8, the cross-model bounded SFT setting.
    TP4/PP4/CP2/EP64 with sequence parallelism makes each pipeline stage one EP64 HybridEP group
    (16 nodes) in one NVL72 domain and leaves eight data-parallel replicas, one packed sequence
    each. Context parallelism uses all-to-all because Transformer Engine rejects P2P for the
    sliding-window layers.
    """
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.seq_length = 8192
    # Decoder blocks per stage; the first and last stages also hold the embedding with the
    # perception towers and the output layer.
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (16, 16, 16, 14))
    # Text-only data never exercises the perception towers.
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_audio_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 64
    transformer.context_parallel_size = 2
    transformer.cp_comm_type = "a2a"
    # As Bridge's launcher sets for fine-tuning with context parallelism.
    transformer.calculate_per_token_loss = True
    transformer.sequence_parallel = True
    transformer.attention_backend = "auto"
    transformer.cross_entropy_loss_fusion = True
    transformer.bias_activation_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.moe_router_fusion = True
    transformer.deallocate_pipeline_outputs = True
    # HybridEP: each EP64 group is one pipeline stage's 64 contiguous ranks (16 nodes).
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    # Packed sequences give EP ranks different token counts; HybridEP needs equal ones, so pad to
    # the group's maximum.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 100
    cfg.data.dataset.seq_length = 8192
    cfg.data.dataset.hf_dataset = HFDatasetSourceConfig(
        dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": _TULU3_REVISION}
    )
    cfg.data.dataset.hf_output_root = "work/data/muse-spark-open/tulu3-full-sft-gb200-8k-cp2"
    cfg.data.dataset.hf_validation_proportion = None
    cfg.data.dataset.seed = 1234
    cfg.data.dataset.preprocessing = ChatSFTPreprocessingConfig()
    cfg.data.dataset.do_validation = False
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 8192
    cfg.data.dataset.offline_packing_specs.max_single_sequence_length = 8192 - 8
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.logger.log_throughput = True
    cfg.checkpoint.load = None
    cfg.checkpoint.save_optim = False
    cfg.checkpoint.save_rng = False
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    return cfg


def muse_spark_open_sft_192gpu_gb200_bf16_long_context_config() -> PretrainConfigContainer:
    """Return a 20-step Muse Spark Open full SFT recipe on packed 32K Tulu 3 data with context
    parallelism for 192 GB200 GPUs.

    TP4/PP6/CP4/EP32 with sequence parallelism leaves two data-parallel replicas, each running four
    microbatches per step, which keeps the six-stage pipeline busier than CP2 with two
    microbatches. Context parallelism uses all-to-all because Transformer Engine rejects P2P for
    the sliding-window layers. Packing aligns each sequence to lcm(2 * CP, TP * CP) = 16. The
    backward pass recomputes only the MoE layers.
    """
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.seq_length = 32768
    # Decoder blocks per stage; the first and last stages also hold the embedding with the
    # perception towers and the output layer.
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (9, 11, 11, 11, 11, 9))
    # Text-only data never exercises the perception towers.
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_audio_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 6
    transformer.expert_model_parallel_size = 32
    transformer.context_parallel_size = 4
    transformer.cp_comm_type = "a2a"
    # As Bridge's launcher sets for fine-tuning with context parallelism.
    transformer.calculate_per_token_loss = True
    transformer.sequence_parallel = True
    transformer.attention_backend = "auto"
    transformer.cross_entropy_loss_fusion = True
    transformer.bias_activation_fusion = True
    transformer.gradient_accumulation_fusion = True
    transformer.apply_rope_fusion = True
    transformer.moe_router_fusion = True
    transformer.deallocate_pipeline_outputs = True
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["moe"]
    # HybridEP: each EP32 group is one pipeline stage's 32 contiguous ranks (8 nodes).
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    # Packed sequences give EP ranks different token counts; HybridEP needs equal ones, so pad to
    # the group's maximum.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 20
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-6
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 2
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 20
    cfg.data.dataset.seq_length = 32768
    cfg.data.dataset.hf_dataset = HFDatasetSourceConfig(
        dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": _TULU3_REVISION}
    )
    cfg.data.dataset.hf_output_root = "work/data/muse-spark-open/tulu3-full-sft-gb200-32k"
    cfg.data.dataset.hf_validation_proportion = None
    cfg.data.dataset.seed = 1234
    cfg.data.dataset.preprocessing = ChatSFTPreprocessingConfig()
    cfg.data.dataset.do_validation = False
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 32768
    cfg.data.dataset.offline_packing_specs.max_single_sequence_length = 32768 - 16
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 20
    cfg.checkpoint.load = None
    cfg.checkpoint.save_optim = False
    cfg.checkpoint.save_rng = False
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
