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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Source:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/inkling/gb200/inkling2.py

"""Inkling 2 Small GB200 LoRA using MLM config types and MLM's training loop.

The recipes read the Hugging Face config of thinkingmachines/Inkling-2-Small and train
rank-8 adapters (alpha 16) on the attention Q, K, V and output projections. The image encoder
and its projection stay frozen. Set cfg.checkpoint.pretrained_checkpoint to the frozen base,
a Megatron checkpoint imported from the release. Checkpoints save the adapters and training state.

The text recipes train on the first 10,000 conversations of allenai/tulu-3-sft-mixture,
rendered with the release's chat template and packed offline into 8K rows under
work/data/inkling2. The image-text recipe trains on CORD-v2 receipts with the native
Inkling2Processor and pads each row to 4,096 tokens.

Launch with MLM's examples/bridge/recipes/run_recipe.py on the recipe's GPU count, four GPUs per
node. On each of the eight nodes of the 32-GPU text recipe, for example:

    MODULE=megatron.bridge.models.inkling.inkling2.recipes.gb200.inkling2
    python -m torch.distributed.run --nnodes=8 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:inkling2_small_peft_32gpu_gb200_bf16_config \\
        checkpoint.pretrained_checkpoint=<Megatron checkpoint of Inkling 2 Small>

Native configs carry no process environment. Bridge launches these recipes with the variables
below; export them before launching. NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN is the recipe's
expert-parallel size: 32, or 16 for inkling2_small_peft_16gpu_gb200_bf16_config and
inkling2_small_peft_32gpu_gb200_bf16_multimodal_config.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=32 NVLINK_DOMAIN_SIZE=72 USE_MNNVL=1
"""

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _sft_common
from megatron.bridge.models.inkling.inkling2.inkling2_tokenizer import inkling2_tokenizer_metadata
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRAConfig

_MODEL_ID = "thinkingmachines/Inkling-2-Small"
_TULU3_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"  # pragma: allowlist secret
_CORD_V2_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"  # pragma: allowlist secret


def inkling2_small_peft_32gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 LoRA recipe for 32 GB200 GPUs (TP4, EP32).

    A 100-step run on 8K packs of Tulu 3 conversations. LoRA rank 8 / alpha 16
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
    # Allow build_tokenizer to load the non-core Inkling2MegatronTokenizer from the metadata.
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
    # Allow build_tokenizer to load the non-core Inkling2MegatronTokenizer from the metadata.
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


def inkling2_small_peft_32gpu_gb200_bf16_multimodal_config() -> PretrainConfigContainer:
    """Return the Inkling 2 Small BF16 image-text LoRA recipe for 32 GB200 GPUs (TP4, PP2, EP16).

    A 100-step run on CORD-v2 receipts with a 3,072-token image budget.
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
    # Name the native Inkling2Processor explicitly to mask the loss to assistant turns
    # and resize receipts to fit 3,072 image tokens while preserving their aspect ratio.
    # From Transformers 5.23, AutoProcessor resolves Transformers' own processor instead.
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
    "inkling2_small_peft_32gpu_gb200_bf16_config",
    "inkling2_small_peft_16gpu_gb200_bf16_config",
    "inkling2_small_peft_32gpu_gb200_bf16_multimodal_config",
]
