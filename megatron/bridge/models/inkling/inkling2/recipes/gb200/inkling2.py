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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/inkling/gb200/inkling2.py
# (pretraining) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/inkling/gb200/inkling2.py
# (SFT and LoRA).

"""Inkling 2 Small GB200 pretraining, SFT and LoRA using MLM config types and MLM's training loop.

The pretraining recipe follows the Megatron Bridge recipe of the same name at
b690617f90af2419fcaf372dd31dda4a5712ce90, adapted to native MLM config ownership. No separate
Bridge package is required. It is a bounded 100-iteration text run on mock data, with the image
encoder and its projection frozen: text batches never run them. Constructing a recipe reads the
Hugging Face config of thinkingmachines/Inkling-2-Small; no weights are downloaded. Training
loads the release's tokenizer with <|endoftext|> as the end-of-document token, as in Bridge.

As in Bridge, the pretraining recipe's 3e-5 peak learning rate assumes the run continues the
released model from its imported checkpoint (checkpoint.pretrained_checkpoint; the recipe leaves
it unset). The recipe's model takes the tokenizer's vocabulary (200,064 rows), and an imported
checkpoint has the release's 201,024 rows, so set cfg.model.vocab_size = 201024 to load one.
Replace cfg.data to train on tokenized data.

The ``*_sft_*`` recipes follow Bridge's Inkling 2 Small text SFT recipes of the same name at
c935cf1354b6b5e953b5fddc2d031e6237374be6, adapted the same way: full fine-tuning on the first
10,000 conversations of allenai/tulu-3-sft-mixture, rendered with the checkpoint's chat template
and packed offline into fixed-width rows of the recipe's sequence length, with the image encoder
and its projection frozen. Training reads the tokenizer and the dataset from the Hugging Face Hub
(or their caches) and, as in Bridge, writes the packed rows under work/data/inkling2 in the launch
directory. These models keep the release's 201,024-row vocabulary: set
cfg.checkpoint.pretrained_checkpoint to a Megatron checkpoint imported from the release to
fine-tune it. Without one, training starts from random weights.

The image-text recipe, inkling2_small_sft_128gpu_gb200_bf16_multimodal_config, follows Bridge's
recipe of the same name at the same commit: full fine-tuning on the CORD-v2 receipts, image
encoder and projection included. Rows go through the Inkling2Processor ported with it
(megatron.bridge.models.inkling.inkling2.inkling2_processor), which renders each conversation
with the release's message framing and gives each image one token per 40x40-pixel patch, and
every row is padded to the 4,096-token sequence length.

The ``*_peft_*`` recipes follow Bridge's Inkling 2 Small LoRA recipes of the same name at the same
commit: LoRA rank 8 / alpha 16 on the attention Q, K, V and output projections of a frozen base.
The text recipes train on the SFT recipes' packed Tulu 3 rows; the image-text recipe trains on the
CORD-v2 receipts through the ported Inkling2Processor, with the image encoder frozen too. Set
cfg.checkpoint.pretrained_checkpoint to the frozen base, a Megatron checkpoint imported from the
release; native LoRA requires it. Checkpoints save the adapters and training state, not the base.

Launch with MLM's examples/bridge/recipes/run_recipe.py on the recipe's GPU count, four GPUs per
node. On each of the 32 nodes of a 128-GPU recipe, for example:

    MODULE=megatron.bridge.models.inkling.inkling2.recipes.gb200.inkling2
    python -m torch.distributed.run --nnodes=32 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:inkling2_small_pretrain_128gpu_gb200_bf16_config

Native configs carry no process environment. Bridge launches these recipes with the variables
below; export them before launching. NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN is the recipe's
expert-parallel size: 32, or 16 for inkling2_small_peft_16gpu_gb200_bf16_config and
inkling2_small_peft_32gpu_gb200_bf16_multimodal_config.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=32 NVLINK_DOMAIN_SIZE=72 USE_MNNVL=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.bridge.models.inkling.inkling2.inkling2_tokenizer import inkling2_tokenizer_metadata
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRAConfig

_MODEL_ID = "thinkingmachines/Inkling-2-Small"
_TULU3_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"  # pragma: allowlist secret
_CORD_V2_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"  # pragma: allowlist secret


def inkling2_small_pretrain_128gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 text pretraining recipe for 128 GB200 GPUs (TP1, PP2, EP32).

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    Each pipeline stage is 64 GPUs in one NVL72 domain, with two EP32 groups that dispatch the
    experts with HybridEP. The stages hold 26 and 22 decoder blocks.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    # As in Bridge, the embedding and output layer take the tokenizer's vocabulary (200,058
    # tokens, padded to 200,064 rows), not the release's 201,024; MLM binds it at startup.
    cfg.model.vocab_size = None
    # Later blocks cost more and the last stage also computes the loss, so the first stage holds
    # more blocks.
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (26, 22))
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 2
    transformer.expert_model_parallel_size = 32
    # Run the AttnRes mixtures, short convolutions, clips and SiTU activations as compiled, fused
    # kernels.
    transformer.inkling2_compile_ops = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 3e-5
    cfg.optimizer.min_lr = 3e-6
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    # Bridge's recipe turns on the precision-aware optimizer with FP32 master weights and moments;
    # with FP8 off, Bridge keeps the master weights in the distributed optimizer. Since #10043,
    # Megatron-LM keeps them in Transformer Engine's FusedAdam, where the gradient norm fails on
    # Inkling 2's mixed BF16/FP32 gradients (Core bug, fix in #10375). Turned off, the optimizer
    # takes Bridge's path, with the same numerics and memory.
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.tokenizer.metadata_path = inkling2_tokenizer_metadata()
    # The metadata selects Inkling2MegatronTokenizer, a non-core class that build_tokenizer refuses otherwise.
    cfg.tokenizer.trust_remote_class = True
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def inkling2_small_sft_128gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 full SFT recipe for 128 GB200 GPUs (TP4, PP4, EP32).

    A 100-step run on 8K packs of Tulu 3 conversations. Sequence parallelism over TP4 leaves eight
    data-parallel replicas, one pack each per step (GBS 8). Each pipeline stage holds 12 decoder
    blocks and one EP32 group of 32 contiguous ranks in one NVL72 domain, which dispatches the
    experts with HybridEP. As in Bridge, no layer recomputes its activations. The last step saves
    the model weights, without optimizer or RNG state.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.seq_length = 8192
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (12, 12, 12, 12))
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.sequence_parallel = True
    # Run the AttnRes mixtures, short convolutions, clips and SiTU activations as compiled, fused
    # kernels.
    transformer.inkling2_compile_ops = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    # Packed rows can give EP ranks different token counts; HybridEP needs equal ones, so it pads
    # to the group maximum.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100
    dataset = cfg.data.dataset
    dataset.seq_length = 8192
    dataset.hf_dataset = HFDatasetSourceConfig(
        dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": _TULU3_REVISION}
    )
    dataset.hf_output_root = "work/data/inkling2/tulu3-10k-8k"
    dataset.hf_validation_proportion = None
    dataset.do_validation = False
    dataset.seed = 1234
    dataset.preprocessing = ChatSFTPreprocessingConfig()
    dataset.offline_packing_specs.packed_sequence_size = 8192
    # Sequence parallelism over TP4 aligns each packed sequence to a multiple of 4.
    dataset.offline_packing_specs.pad_seq_to_mult = 4
    dataset.offline_packing_specs.max_single_sequence_length = 8192 - 4
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.tokenizer.metadata_path = inkling2_tokenizer_metadata()
    # The metadata selects Inkling2MegatronTokenizer, a non-core class that build_tokenizer refuses otherwise.
    cfg.tokenizer.trust_remote_class = True
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 100
    cfg.checkpoint.load = None
    cfg.checkpoint.save_optim = False
    cfg.checkpoint.save_rng = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def inkling2_small_sft_96gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 full SFT recipe for 96 GB200 GPUs (TP4, PP3, EP32).

    Early, unoptimized recipe: it uses full activation recompute on most layers.

    It trains the 128-GPU recipe's data, batch and schedule on three pipeline stages of 16 decoder
    blocks, each with one EP32 group in one NVL72 domain. As in Bridge, the first 20 of each
    stage's 32 layers recompute their activations. The last step saves the model weights, without
    optimizer or RNG state.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.seq_length = 8192
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (16, 16, 16))
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 3
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.sequence_parallel = True
    # Run the AttnRes mixtures, short convolutions, clips and SiTU activations as compiled, fused
    # kernels.
    transformer.inkling2_compile_ops = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "block"
    transformer.recompute_num_layers = 20
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    # Packed rows can give EP ranks different token counts; HybridEP needs equal ones, so it pads
    # to the group maximum.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100
    dataset = cfg.data.dataset
    dataset.seq_length = 8192
    dataset.hf_dataset = HFDatasetSourceConfig(
        dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": _TULU3_REVISION}
    )
    dataset.hf_output_root = "work/data/inkling2/tulu3-10k-8k"
    dataset.hf_validation_proportion = None
    dataset.do_validation = False
    dataset.seed = 1234
    dataset.preprocessing = ChatSFTPreprocessingConfig()
    dataset.offline_packing_specs.packed_sequence_size = 8192
    # Sequence parallelism over TP4 aligns each packed sequence to a multiple of 4.
    dataset.offline_packing_specs.pad_seq_to_mult = 4
    dataset.offline_packing_specs.max_single_sequence_length = 8192 - 4
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.tokenizer.metadata_path = inkling2_tokenizer_metadata()
    # The metadata selects Inkling2MegatronTokenizer, a non-core class that build_tokenizer refuses otherwise.
    cfg.tokenizer.trust_remote_class = True
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 100
    cfg.checkpoint.load = None
    cfg.checkpoint.save_optim = False
    cfg.checkpoint.save_rng = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def inkling2_small_sft_128gpu_gb200_bf16_long_context_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 32K full SFT recipe for 128 GB200 GPUs (TP4, PP4, CP4, EP32).

    Early, unoptimized recipe: it uses full activation recompute on most layers.

    A 20-step run on 32K packs of Tulu 3 conversations. Context parallelism leaves two
    data-parallel replicas, so each runs four packs per step (GBS 8) and keeps the four pipeline
    stages busy. As in Bridge, the first 20 of each stage's 24 layers recompute their activations.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.seq_length = 32768
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (12, 12, 12, 12))
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.context_parallel_size = 4
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.sequence_parallel = True
    # Context-parallel SFT weights the loss by token across ranks.
    transformer.calculate_per_token_loss = True
    # Run the AttnRes mixtures, short convolutions, clips and SiTU activations as compiled, fused
    # kernels.
    transformer.inkling2_compile_ops = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "block"
    transformer.recompute_num_layers = 20
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    # Packed rows can give EP ranks different token counts; HybridEP needs equal ones, so it pads
    # to the group maximum.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 20
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-6
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 2
    cfg.scheduler.lr_decay_iters = 20
    cfg.ddp.average_in_collective = False
    dataset = cfg.data.dataset
    dataset.seq_length = 32768
    dataset.hf_dataset = HFDatasetSourceConfig(
        dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": _TULU3_REVISION}
    )
    dataset.hf_output_root = "work/data/inkling2/tulu3-10k-32k-pad16"
    dataset.hf_validation_proportion = None
    dataset.do_validation = False
    dataset.seed = 1234
    dataset.preprocessing = ChatSFTPreprocessingConfig()
    dataset.offline_packing_specs.packed_sequence_size = 32768
    # CP4 cuts each packed sequence into 8 chunks and sequence parallelism splits each CP rank's
    # share over TP4, so each sequence is aligned to lcm(2 x 4, 4 x 4) = 16 tokens.
    dataset.offline_packing_specs.pad_seq_to_mult = 16
    dataset.offline_packing_specs.max_single_sequence_length = 32768 - 16
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.tokenizer.metadata_path = inkling2_tokenizer_metadata()
    # The metadata selects Inkling2MegatronTokenizer, a non-core class that build_tokenizer refuses otherwise.
    cfg.tokenizer.trust_remote_class = True
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = None
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def inkling2_small_peft_32gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 LoRA recipe for 32 GB200 GPUs (TP4, EP32).

    A 100-step run on the SFT recipes' 8K packs of Tulu 3 conversations. LoRA rank 8 / alpha 16
    adapts the attention Q, K, V and output projections of the frozen base, which runs in one
    pipeline stage: its EP32 group is all 32 GPUs in one NVL72 domain and dispatches the experts
    with HybridEP. Sequence parallelism over TP4 leaves eight data-parallel replicas, one pack each
    per step (GBS 8). As in Bridge, no layer recomputes its activations. Set
    cfg.checkpoint.pretrained_checkpoint to the frozen base.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.seq_length = 8192
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.expert_model_parallel_size = 32
    transformer.sequence_parallel = True
    # Run the AttnRes mixtures, short convolutions, clips and SiTU activations as compiled, fused
    # kernels.
    transformer.inkling2_compile_ops = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    # Packed rows can give EP ranks different token counts; HybridEP needs equal ones, so it pads
    # to the group maximum.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 100
    dataset = cfg.data.dataset
    dataset.seq_length = 8192
    dataset.hf_dataset = HFDatasetSourceConfig(
        dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": _TULU3_REVISION}
    )
    dataset.hf_output_root = "work/data/inkling2/tulu3-10k-8k"
    dataset.hf_validation_proportion = None
    dataset.do_validation = False
    dataset.seed = 1234
    dataset.preprocessing = ChatSFTPreprocessingConfig()
    dataset.offline_packing_specs.packed_sequence_size = 8192
    # Sequence parallelism over TP4 aligns each packed sequence to a multiple of 4.
    dataset.offline_packing_specs.pad_seq_to_mult = 4
    dataset.offline_packing_specs.max_single_sequence_length = 8192 - 4
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.tokenizer.metadata_path = inkling2_tokenizer_metadata()
    # The metadata selects Inkling2MegatronTokenizer, a non-core class that build_tokenizer refuses otherwise.
    cfg.tokenizer.trust_remote_class = True
    cfg.logger.log_throughput = True
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    # Inkling 2 projects Q, K and V separately, and each takes an ordinary adapter, as in Bridge.
    # Native LoRA accepts linear_q/k/v targets only with canonical_qkv_projections, which splits the
    # adapter of a fused linear_qkv projection; Inkling 2 has none.
    cfg.model.peft = LoRAConfig(
        target_modules=["linear_q", "linear_k", "linear_v", "linear_proj"],
        dim=8,
        alpha=16,
        canonical_qkv_projections=True,
    )
    return cfg


def inkling2_small_peft_16gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 LoRA recipe for 16 GB200 GPUs (TP2, EP16).

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    It trains the 32-GPU LoRA recipe's adapters on the same data, batch and schedule. The frozen
    base runs in one pipeline stage: its EP16 group is all 16 GPUs in one NVL72 domain, and
    sequence parallelism over TP2 leaves eight data-parallel replicas, one pack each per step
    (GBS 8). As in Bridge, every layer recomputes its activations. Set
    cfg.checkpoint.pretrained_checkpoint to the frozen base.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.seq_length = 8192
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.expert_model_parallel_size = 16
    transformer.sequence_parallel = True
    # Run the AttnRes mixtures, short convolutions, clips and SiTU activations as compiled, fused
    # kernels.
    transformer.inkling2_compile_ops = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    # Packed rows can give EP ranks different token counts; HybridEP needs equal ones, so it pads
    # to the group maximum.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 100
    dataset = cfg.data.dataset
    dataset.seq_length = 8192
    dataset.hf_dataset = HFDatasetSourceConfig(
        dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": _TULU3_REVISION}
    )
    dataset.hf_output_root = "work/data/inkling2/tulu3-10k-8k"
    dataset.hf_validation_proportion = None
    dataset.do_validation = False
    dataset.seed = 1234
    dataset.preprocessing = ChatSFTPreprocessingConfig()
    dataset.offline_packing_specs.packed_sequence_size = 8192
    # Sequence parallelism over TP2 needs packs aligned to 2; the 32-GPU recipe's alignment of 4
    # keeps the same packs.
    dataset.offline_packing_specs.pad_seq_to_mult = 4
    dataset.offline_packing_specs.max_single_sequence_length = 8192 - 4
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = _MODEL_ID
    cfg.tokenizer.metadata_path = inkling2_tokenizer_metadata()
    # The metadata selects Inkling2MegatronTokenizer, a non-core class that build_tokenizer refuses otherwise.
    cfg.tokenizer.trust_remote_class = True
    cfg.logger.log_throughput = True
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    # Inkling 2 projects Q, K and V separately, and each takes an ordinary adapter, as in Bridge.
    # Native LoRA accepts linear_q/k/v targets only with canonical_qkv_projections, which splits the
    # adapter of a fused linear_qkv projection; Inkling 2 has none.
    cfg.model.peft = LoRAConfig(
        target_modules=["linear_q", "linear_k", "linear_v", "linear_proj"],
        dim=8,
        alpha=16,
        canonical_qkv_projections=True,
    )
    return cfg


def inkling2_small_sft_128gpu_gb200_bf16_multimodal_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 image-text full SFT recipe for 128 GB200 GPUs (TP4, PP4, EP32).

    Early, unoptimized recipe: it uses full activation recompute on every layer.

    A 100-step run on CORD-v2 receipts. Sequence parallelism over TP4 leaves eight data-parallel
    replicas, eight receipts each per step (GBS 64). Images take one token per 40x40-pixel patch,
    and a receipt over 3,072 image tokens is encoded at the largest same-aspect size within that
    budget; the image encoder and its projection train with the language model. Each pipeline
    stage holds 12 decoder blocks and one EP32 group of 32 contiguous ranks in one NVL72 domain,
    which dispatches the experts with HybridEP. Every sample is padded to the full sequence
    length, so every rank dispatches the same number of tokens. As in Bridge, every layer
    recomputes its activations. The last step saves the model weights, without optimizer or RNG
    state.
    """
    from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (12, 12, 12, 12))
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 32
    transformer.sequence_parallel = True
    # Run the AttnRes mixtures, short convolutions, clips and SiTU activations as compiled, fused
    # kernels.
    transformer.inkling2_compile_ops = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 64
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    # As in Bridge, overriding train_iters keeps this decay horizon.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    # The checkpoint holds the tokenizer and processor_config.json. Name the Inkling2Processor
    # ported with this recipe, which marks the assistant turns for the loss and applies the image
    # budget: from Transformers 5.23, AutoProcessor resolves Transformers' own processor of the
    # same name. CORD-v2 phone photos run to 7,676 image tokens at native size; larger receipts are
    # encoded at the largest same-aspect size within 3,072 tokens, which leaves room for the answer.
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(
            dataset_name="cord_v2", split="train", load_kwargs={"revision": _CORD_V2_REVISION}
        ),
        hf_processor_path=_MODEL_ID,
        hf_processor_class=(
            "megatron.bridge.models.inkling.inkling2.inkling2_processor.Inkling2Processor"
        ),
        hf_processor_kwargs={"max_image_tokens": 3072},
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 4
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_throughput = True
    cfg.checkpoint.load = None
    cfg.checkpoint.save_optim = False
    cfg.checkpoint.save_rng = False
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    return cfg


def inkling2_small_peft_32gpu_gb200_bf16_multimodal_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 image-text LoRA recipe for 32 GB200 GPUs (TP4, PP2, EP16).

    A 100-step run on CORD-v2 receipts with the image-text SFT recipe's 3,072-token image budget.
    LoRA rank 8 / alpha 16 adapts the language model's attention Q, K, V and output projections
    while the base, image encoder included, stays frozen. Each pipeline stage holds 24 decoder
    blocks and one EP16 group of 16 contiguous ranks in one NVL72 domain, which dispatches the
    experts with HybridEP. Sequence parallelism over TP4 leaves four data-parallel replicas, two
    receipts each per step (GBS 8). Every sample is padded to the full sequence length, so every
    rank dispatches the same number of tokens. As in Bridge, no layer recomputes its activations.
    Set cfg.checkpoint.pretrained_checkpoint to the frozen base.
    """
    from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_MODEL_ID).get_model_config()
    cfg.model.hybrid_layer_pattern = "|".join("*E" * blocks for blocks in (24, 24))
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 2
    transformer.expert_model_parallel_size = 16
    transformer.sequence_parallel = True
    # Run the AttnRes mixtures, short convolutions, clips and SiTU activations as compiled, fused
    # kernels.
    transformer.inkling2_compile_ops = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = True
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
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
    # The checkpoint holds the tokenizer and processor_config.json. Name the Inkling2Processor
    # ported with the image-text SFT recipe, which marks the assistant turns for the loss and
    # applies the image budget: from Transformers 5.23, AutoProcessor resolves Transformers' own
    # processor of the same name. Larger receipts are encoded at the largest same-aspect size
    # within 3,072 image tokens.
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(
            dataset_name="cord_v2", split="train", load_kwargs={"revision": _CORD_V2_REVISION}
        ),
        hf_processor_path=_MODEL_ID,
        hf_processor_class=(
            "megatron.bridge.models.inkling.inkling2.inkling2_processor.Inkling2Processor"
        ),
        hf_processor_kwargs={"max_image_tokens": 3072},
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 4
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_throughput = True
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    # Inkling 2 projects Q, K and V separately, and each takes an ordinary adapter, as in Bridge.
    # Native LoRA accepts linear_q/k/v targets only with canonical_qkv_projections, which splits the
    # adapter of a fused linear_qkv projection; Inkling 2 has none.
    cfg.model.peft = LoRAConfig(
        target_modules=["linear_q", "linear_k", "linear_v", "linear_proj"],
        dim=8,
        alpha=16,
        canonical_qkv_projections=True,
    )
    return cfg


__all__ = [
    "inkling2_small_pretrain_128gpu_gb200_bf16_config",
    "inkling2_small_sft_128gpu_gb200_bf16_config",
    "inkling2_small_sft_96gpu_gb200_bf16_config",
    "inkling2_small_sft_128gpu_gb200_bf16_long_context_config",
    "inkling2_small_peft_32gpu_gb200_bf16_config",
    "inkling2_small_peft_16gpu_gb200_bf16_config",
    "inkling2_small_sft_128gpu_gb200_bf16_multimodal_config",
    "inkling2_small_peft_32gpu_gb200_bf16_multimodal_config",
]
