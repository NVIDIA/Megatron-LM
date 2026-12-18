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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/nemotronh_multimodal/h100/nemotron_omni.py

"""Nemotron-3 Nano Omni H100 SFT and LoRA recipes for MLM's training loop.

The recipes follow Megatron Bridge's H100 Nemotron Omni recipes of the same name at
c935cf1354b6b5e953b5fddc2d031e6237374be6, adapted to native MLM config ownership. They fine-tune
nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 on CORD-v2 receipts from the Hugging Face
Hub (``naver-clova-ix/cord-v2``), processed into chat turns. The SFT recipes freeze the vision
encoder and train the vision projector and the language model. The LoRA recipes freeze the
whole model and train rank-16 adapters on every attention, Mamba and MLP projection, routed
experts included, in the language model, the vision encoder and the projector. CORD-v2 has only
images, so the sound encoder and its projector are left out. Load the base checkpoint with
``checkpoint.pretrained_checkpoint=<path>``; the LoRA recipes require it.

The checkpoint's config, processor and tokenizer are remote code in its Hugging Face
repository, pinned to the revision below as in Bridge: constructing a recipe reads the config
(no weights), and training startup loads the processor. All recipes train with the VLM
forward step, which reads its own batch on every rank.

Launch a recipe from the repository root with MLM's recipe runner:

    MODULE=megatron.bridge.models.nemotron.nemotron_omni.recipes.h100.nemotron_omni
    python -m torch.distributed.run --nproc-per-node=8 examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:nemotron_omni_cord_v2_sft_8gpu_h100_bf16_config \\
        checkpoint.pretrained_checkpoint=<Megatron checkpoint of the model>

Bridge launches every recipe with NCCL_GRAPH_REGISTER=0, NCCL_NVLS_ENABLE=0,
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, TORCH_NCCL_AVOID_RECORD_STREAMS=1 and
TORCH_NCCL_HIGH_PRIORITY=1; export them before launching. Recipes that need more name them in
their docstrings.

Differences from Bridge's runs:

- Bridge trains these recipes with its Nemotron Omni step, MLM with its VLM step. Both hand
  the model full sequences with the collator's position IDs and no attention mask or packing,
  plus the image patches, image sizes and media-token validity mask (MLM's collator puts the
  last three in ``visual_inputs`` for the VLM step).
- MLM's direct Hugging Face dataset pads every SFT batch to the full sequence length. Bridge
  pads to a multiple of 128 past the longest sample, and to the full length with pipeline or
  expert parallelism. Padding carries no loss.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.bridge.models.common.recipes.common import _sft_common
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed
from megatron.training.peft import LoRAConfig

_NEMOTRON_OMNI_HF_MODEL_ID = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
_NEMOTRON_OMNI_HF_REVISION = "24e67ea000b7c2837fc8f9488aa2008524fac8ba"
_CORD_V2_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
_VLM_STEP = "megatron.training.forward_steps.vlm_step:forward_step"


def nemotron_omni_cord_v2_sft_4gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Nemotron-3 Nano Omni (30B-A3B) on CORD-v2 for four H100 GPUs.

    TP4 with sequence parallelism, no expert parallelism, MBS 1, GBS 64, sequence length 4096,
    LR 6e-6 over 2000 iterations. FP32 gradients and Adam state.

    As in Bridge, the full model doesn't fit this recipe on H100: with no data parallelism to
    shard them, its FP32 gradients, main parameters and Adam state take about 140 GB per GPU
    before activations. On H100 it needs a reduced model, such as a cut to the checkpoint's
    first layers. Train the full model with the 8-GPU recipe.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        _NEMOTRON_OMNI_HF_MODEL_ID, revision=_NEMOTRON_OMNI_HF_REVISION, trust_remote_code=True
    ).get_model_config()
    cfg.model.seq_length = 4096
    # CORD-v2 has only images: one frame per RADIO patch, as in Bridge (the checkpoint says 2).
    cfg.model.temporal_patch_dim = 1
    cfg.model.has_sound = False
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_sound_encoder = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.sequence_parallel = True
    cfg.train.train_iters = 2000
    cfg.train.global_batch_size = 64
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 200
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 6e-6
    cfg.optimizer.min_lr = 6e-7
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(
            dataset_name="cord_v2", load_kwargs={"revision": _CORD_V2_REVISION}
        ),
        hf_processor_path=_NEMOTRON_OMNI_HF_MODEL_ID,
        hf_processor_kwargs={"revision": _NEMOTRON_OMNI_HF_REVISION},
        trust_remote_code=True,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 200
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


def nemotron_omni_cord_v2_sft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of Nemotron-3 Nano Omni (30B-A3B) on CORD-v2 for one H100 node.

    The 4-GPU recipe's samples, objective, global batch and optimizer hyperparameters on eight
    GPUs: TP2 with sequence parallelism and EP8 folded over the same ranks, HybridEP token
    dispatch with natural routing, MBS 4, fused kernels and selective recompute of the MoE and
    layernorm modules. Precision-aware Adam keeps BF16 gradients and moments and scaled FP16
    main parameters.

    Bridge also stages the expanded optimizer state on CPU when it saves a checkpoint
    (``stage_precision_aware_optimizer_state_on_cpu``); MLM has no such option, so a
    checkpoint save builds that state on the GPU. Training is unchanged.

    Bridge launches it with, in addition to the common variables, CUDA_DEVICE_MAX_CONNECTIONS=32,
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128,
    NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        _NEMOTRON_OMNI_HF_MODEL_ID, revision=_NEMOTRON_OMNI_HF_REVISION, trust_remote_code=True
    ).get_model_config()
    cfg.model.seq_length = 4096
    # CORD-v2 has only images: one frame per RADIO patch, as in Bridge (the checkpoint says 2).
    cfg.model.temporal_patch_dim = 1
    cfg.model.has_sound = False
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_sound_encoder = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.expert_model_parallel_size = 8
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 16
    # HybridEP needs rank-aligned dispatch shapes. Padding uses zero routing weights and is
    # removed after combine, so the variable media-token counts don't change routed outputs.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    transformer.moe_shared_expert_overlap = False
    transformer.attention_backend = AttnBackend.fused
    transformer.cross_entropy_fusion_impl = "te"
    transformer.use_fused_weighted_squared_relu = True
    transformer.moe_router_fusion = True
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["moe", "layernorm"]
    cfg.train.train_iters = 2000
    cfg.train.global_batch_size = 64
    cfg.train.micro_batch_size = 4
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 200
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 6e-6
    cfg.optimizer.min_lr = 6e-7
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.main_params_dtype = torch.float16
    cfg.optimizer.store_param_remainders = False
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(
            dataset_name="cord_v2", load_kwargs={"revision": _CORD_V2_REVISION}
        ),
        hf_processor_path=_NEMOTRON_OMNI_HF_MODEL_ID,
        hf_processor_kwargs={"revision": _NEMOTRON_OMNI_HF_REVISION},
        trust_remote_code=True,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 200
    cfg.rng.seed = 1234
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.forward_step = _VLM_STEP
    return cfg


def nemotron_omni_cord_v2_peft_4gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Nemotron-3 Nano Omni (30B-A3B) on CORD-v2 for four H100 GPUs.

    Rank-16 adapters (alpha 32) on the frozen model. MBS 1, GBS 64, sequence length 4096, LR 1e-4
    over 2000 iterations, FP32 gradients and Adam state, and all-to-all token dispatch with natural
    routing, as in Bridge.

    The layout differs from Bridge's, which runs the experts at TP4 (expert TP 4) and overlaps the
    shared expert's TP communication with the token dispatch. Native LoRA supports expert adapters
    only at expert TP 1, and rejects adapters on overlapped shared-expert projections at TP > 1;
    Bridge builds those, but with the overlap on it adds the shared expert's FC2 adapter output to
    the TP partial sums, so it counts once per TP rank. Here the same four GPUs run attention at
    TP4 with sequence parallelism (CP1, DP1) and the experts at EP4 (expert TP 1, expert DP 1), as
    the 8-GPU recipe folds EP8, and the shared expert communicates without overlap. The adapters
    compute the same functions as at expert TP 4 without the overlap; only the expert sharding,
    and with it the rounding, changes.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        _NEMOTRON_OMNI_HF_MODEL_ID, revision=_NEMOTRON_OMNI_HF_REVISION, trust_remote_code=True
    ).get_model_config()
    cfg.model.seq_length = 4096
    # CORD-v2 has only images: one frame per RADIO patch, as in Bridge (the checkpoint says 2).
    cfg.model.temporal_patch_dim = 1
    cfg.model.has_sound = False
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    cfg.model.freeze_sound_encoder = True
    cfg.model.freeze_sound_projection = True
    cfg.model.peft = LoRAConfig(
        target_modules=[
            "linear_qkv",
            "linear_proj",
            "in_proj",
            "out_proj",
            "linear_fc1",
            "linear_fc2",
        ],
        dim=16,
        alpha=32,
    )
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.sequence_parallel = True
    # Bridge: expert TP 4 and overlapped shared-expert communication, which native LoRA rejects.
    transformer.expert_model_parallel_size = 4
    transformer.moe_shared_expert_overlap = False
    cfg.train.train_iters = 2000
    cfg.train.global_batch_size = 64
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 200
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 1e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(
            dataset_name="cord_v2", load_kwargs={"revision": _CORD_V2_REVISION}
        ),
        hf_processor_path=_NEMOTRON_OMNI_HF_MODEL_ID,
        hf_processor_kwargs={"revision": _NEMOTRON_OMNI_HF_REVISION},
        trust_remote_code=True,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.load = None
    cfg.checkpoint.save_interval = 200
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    return cfg


def nemotron_omni_cord_v2_peft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of Nemotron-3 Nano Omni (30B-A3B) on CORD-v2 for one H100 node.

    The adapters, frozen modules, samples, batch sizes and optimizer hyperparameters of Bridge's
    4-GPU LoRA recipe, on eight GPUs: TP2 with sequence parallelism and EP8 folded over the same
    ranks, HybridEP token dispatch with natural routing, MBS 1. Precision-aware Adam keeps BF16
    gradients and moments and scaled FP16 main parameters for the adapters.

    Bridge launches it with, in addition to the common variables, CUDA_DEVICE_MAX_CONNECTIONS=32,
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128,
    NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        _NEMOTRON_OMNI_HF_MODEL_ID, revision=_NEMOTRON_OMNI_HF_REVISION, trust_remote_code=True
    ).get_model_config()
    cfg.model.seq_length = 4096
    # CORD-v2 has only images: one frame per RADIO patch, as in Bridge (the checkpoint says 2).
    cfg.model.temporal_patch_dim = 1
    cfg.model.has_sound = False
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = True
    cfg.model.freeze_sound_encoder = True
    cfg.model.freeze_sound_projection = True
    cfg.model.peft = LoRAConfig(
        target_modules=[
            "linear_qkv",
            "linear_proj",
            "in_proj",
            "out_proj",
            "linear_fc1",
            "linear_fc2",
        ],
        dim=16,
        alpha=32,
    )
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.expert_model_parallel_size = 8
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 16
    # HybridEP needs rank-aligned dispatch shapes. Padding uses zero routing weights and is
    # removed after combine, so the variable media-token counts don't change routed outputs.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    transformer.moe_shared_expert_overlap = False
    cfg.train.train_iters = 2000
    cfg.train.global_batch_size = 64
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 200
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 1e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.main_params_dtype = torch.float16
    cfg.optimizer.store_param_remainders = False
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(
            dataset_name="cord_v2", load_kwargs={"revision": _CORD_V2_REVISION}
        ),
        hf_processor_path=_NEMOTRON_OMNI_HF_MODEL_ID,
        hf_processor_kwargs={"revision": _NEMOTRON_OMNI_HF_REVISION},
        trust_remote_code=True,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.load = None
    cfg.checkpoint.save_interval = 200
    cfg.rng.seed = 1234
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.forward_step = _VLM_STEP
    return cfg
