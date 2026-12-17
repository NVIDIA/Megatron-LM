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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/b690617f90af2419fcaf372dd31dda4a5712ce90/src/megatron/bridge/recipes/beam/h200/beam.py
# (pretraining) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/beam/h200/beam.py
# (SFT and PEFT).

"""Beam 1.0 501B-A23B H200 pretraining, SFT and LoRA with MLM config types and training loop.

The pretraining recipe follows Bridge's beam_pretrain_128gpu_h200_bf16_config at
b690617f90af2419fcaf372dd31dda4a5712ce90, adapted to native MLM config ownership. No
separate Bridge package is required. It is a from-scratch mock training preset for 16 H200
nodes: TP2 with sequence parallelism, EP128 with the all-to-all dispatcher, full recompute of
every layer, and the precision-aware optimizer with FP32 master weights and BF16 Adam moments.

One setting of the pretraining recipe differs from Bridge's: gradients are reduced in FP32,
not BF16. Beam keeps its router weights in FP32, and on Megatron-LM main the precision-aware
optimizer's gradient norm fails on mixed BF16/FP32 gradients (Megatron Core bug, fix in
#10375). Reducing in FP32 keeps every gradient FP32.

The SFT recipe follows Bridge's beam_sft_128gpu_h200_bf16_config at
c935cf1354b6b5e953b5fddc2d031e6237374be6, adapted the same way. It fine-tunes every
parameter on the first 10,000 rows of allenai/tulu-3-sft-mixture at the revision Bridge pins,
rendered with the tokenizer's chat template, with the loss on the assistant turns. The rows
are packed offline into 8192-token sequences, each conversation padded to a multiple of 8, and
training runs 100 steps of eight packed sequences. It uses 16 H200 nodes: TP8 with sequence
parallelism, PP2, EP64 with the all-to-all dispatcher and full recompute of every layer, with
FP32 gradients, master weights and Adam moments. Set cfg.checkpoint.pretrained_checkpoint to a
Megatron checkpoint of Beam to fine-tune it; without one, training starts from random weights.

The LoRA recipes follow Bridge's beam_peft_16gpu_h200_bf16_config and
beam_peft_32gpu_h200_bf16_config at c935cf1354b6b5e953b5fddc2d031e6237374be6; the base model
stays frozen. Native LoRA loads it from cfg.checkpoint.pretrained_checkpoint, which must name a
torch_dist Megatron checkpoint of Beam; the recipes leave it unset, as Bridge's 16-GPU recipe
does (Bridge's 32-GPU recipe takes a local Hugging Face checkpoint instead).

The 16-GPU recipe keeps the SFT recipe's data, schedule and precision with a learning rate of
1e-4, and trains rank-8 adapters (alpha 16, no dropout) on the attention projections
linear_qkv, whose output also carries Beam's attention output gate, and linear_proj. It uses 2
H200 nodes: TP2 with sequence parallelism, so each conversation is padded to a multiple of 2,
and EP16 with the all-to-all dispatcher and full recompute of every layer.

The 32-GPU recipe is the BF16 control arm of Bridge's NVFP4 expert comparison. It trains rank-128
adapters (alpha 256, no dropout) on the attention projections, the dense MLPs and the routed
experts, one adapter pair per expert. It packs the first 100,000 rows of the same Tulu 3
revision into 4096-token sequences and validates every 25 steps on the next 2,048 rows, with
100 steps of 64 packed sequences at a constant learning rate of 1e-4 without warmup or weight
decay, FP32 gradients, master weights and Adam moments, checkpoints every 50 steps and seed 42.
It uses 4 H200 nodes: TP1, EP32 with the all-to-all dispatcher and full recompute of every
layer. Bridge also exports the adapters as a Hugging Face PEFT adapter next to each checkpoint;
native LoRA has no Hugging Face adapter export, so this recipe saves Megatron checkpoints only.

Constructing a recipe reads only the Hugging Face config of reflection/Beam-1.0-501B-A23B
at the revision Bridge pins (or its cached copy); no weights are downloaded. Training loads
that repository's tokenizer; MLM's tokenizer config has no revision field, so it is read from
the repository's default branch. SFT and LoRA training also read the Tulu 3 rows from the Hugging
Face Hub (or their cache).

Run a recipe with MLM's examples/bridge/recipes/run_recipe.py, launched with
torch.distributed.run on the GPU count in its name:

    --recipe megatron.bridge.models.beam.recipes.h200.beam:beam_pretrain_128gpu_h200_bf16_config
    --recipe megatron.bridge.models.beam.recipes.h200.beam:beam_sft_128gpu_h200_bf16_config
    --recipe megatron.bridge.models.beam.recipes.h200.beam:beam_peft_16gpu_h200_bf16_config
        checkpoint.pretrained_checkpoint=<torch_dist checkpoint of Beam>
    --recipe megatron.bridge.models.beam.recipes.h200.beam:beam_peft_32gpu_h200_bf16_config
        checkpoint.pretrained_checkpoint=<torch_dist checkpoint of Beam>

Replace the pretraining recipe's cfg.data to train it on tokenized real data.

Native configs carry no process environment. Bridge launches these recipes with the variables
below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRAConfig

BEAM_HF_MODEL_ID = "reflection/Beam-1.0-501B-A23B"
BEAM_HF_MODEL_REVISION = "06641076793dad51b8907f7eb2a14f4e08fd3ec8"  # pragma: allowlist secret
TULU3_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"  # pragma: allowlist secret


def beam_pretrain_128gpu_h200_bf16_config() -> PretrainConfigContainer:
    """Return the Beam BF16 pretraining recipe for 128 H200 GPUs (TP2, EP128).

    Early, unoptimized recipe: it uses full activation recompute on every layer.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        BEAM_HF_MODEL_ID, revision=BEAM_HF_MODEL_REVISION
    ).get_model_config()
    # As Bridge does for from-scratch pretraining, size the vocabulary from the tokenizer;
    # MLM pads it for tensor parallelism at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 2
    transformer.expert_model_parallel_size = 128
    transformer.sequence_parallel = True
    # Beam's sliding-window and NoPE layers need all-to-all context parallelism when CP > 1.
    transformer.cp_comm_type = "a2a"
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 1e-5
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    # Bridge reduces gradients in BF16, but on Megatron-LM main the precision-aware optimizer's
    # gradient norm fails on mixed BF16/FP32 gradients (Core bug, fix in #10375). Reducing in
    # FP32 keeps every gradient FP32.
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = BEAM_HF_MODEL_ID
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def beam_sft_128gpu_h200_bf16_config() -> PretrainConfigContainer:
    """Return the Beam BF16 full SFT recipe for 128 H200 GPUs (TP8, PP2, EP64).

    Early, unoptimized recipe: it uses full activation recompute on every layer.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        BEAM_HF_MODEL_ID, revision=BEAM_HF_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.pipeline_model_parallel_size = 2
    transformer.expert_model_parallel_size = 64
    transformer.sequence_parallel = True
    # Beam's sliding-window and NoPE layers need all-to-all context parallelism when CP > 1.
    transformer.cp_comm_type = "a2a"
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.scheduler.lr_warmup_iters = 10
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.ddp.average_in_collective = True
    cfg.checkpoint.load = None
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=8192,
        hf_dataset=HFDatasetSourceConfig(
            dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": TULU3_REVISION}
        ),
        do_validation=False,
        do_test=False,
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(packed_sequence_size=8192, pad_seq_to_mult=8),
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = BEAM_HF_MODEL_ID
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def beam_peft_16gpu_h200_bf16_config() -> PretrainConfigContainer:
    """Return the Beam BF16 LoRA recipe for 16 H200 GPUs (TP2, EP16).

    Early, unoptimized recipe: it uses full activation recompute on every layer.
    Set cfg.checkpoint.pretrained_checkpoint to the frozen base, a torch_dist checkpoint of Beam.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        BEAM_HF_MODEL_ID, revision=BEAM_HF_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.expert_model_parallel_size = 16
    transformer.sequence_parallel = True
    # Beam's sliding-window and NoPE layers need all-to-all context parallelism when CP > 1.
    transformer.cp_comm_type = "a2a"
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 8
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.scheduler.lr_warmup_iters = 10
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.ddp.average_in_collective = True
    cfg.checkpoint.load = None
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=8192,
        hf_dataset=HFDatasetSourceConfig(
            dataset_name="tulu3", split="train[:10000]", load_kwargs={"revision": TULU3_REVISION}
        ),
        do_validation=False,
        do_test=False,
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(packed_sequence_size=8192, pad_seq_to_mult=2),
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = BEAM_HF_MODEL_ID
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    cfg.model.peft = LoRAConfig(target_modules=["linear_qkv", "linear_proj"], dim=8, alpha=16)
    return cfg


def beam_peft_32gpu_h200_bf16_config() -> PretrainConfigContainer:
    """Return the Beam BF16 per-expert LoRA recipe for 32 H200 GPUs (TP1, EP32).

    Early, unoptimized recipe: it uses full activation recompute on every layer.
    Set cfg.checkpoint.pretrained_checkpoint to the frozen base, a torch_dist checkpoint of Beam.
    """
    # Optional dataset dependencies are needed only when building an SFT recipe.
    from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        BEAM_HF_MODEL_ID, revision=BEAM_HF_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.expert_model_parallel_size = 32
    # Beam's sliding-window and NoPE layers need all-to-all context parallelism when CP > 1.
    transformer.cp_comm_type = "a2a"
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 64
    cfg.validation.eval_interval = 25
    cfg.validation.eval_iters = 4
    cfg.scheduler.lr_warmup_iters = 0
    cfg.scheduler.lr_decay_style = "constant"
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.0
    cfg.checkpoint.save_interval = 50
    # Rank 0 packs the 100,000 rows while the other ranks wait; on a cold cache that takes longer
    # than the default 10-minute collective timeout.
    cfg.dist.distributed_timeout_minutes = 120
    cfg.rng.seed = 42
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=4096,
        hf_dataset=HFDatasetSourceConfig(
            dataset_name="tulu3", split="train[:100000]", load_kwargs={"revision": TULU3_REVISION}
        ),
        hf_validation_dataset=HFDatasetSourceConfig(
            dataset_name="tulu3",
            split="train[100000:102048]",
            load_kwargs={"revision": TULU3_REVISION},
        ),
        do_test=False,
        preprocessing=ChatSFTPreprocessingConfig(),
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(packed_sequence_size=4096),
        seed=42,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = BEAM_HF_MODEL_ID
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    cfg.model.peft = LoRAConfig(dim=128, alpha=256, share_expert_adapters=False)
    return cfg


__all__ = [
    "beam_pretrain_128gpu_h200_bf16_config",
    "beam_sft_128gpu_h200_bf16_config",
    "beam_peft_16gpu_h200_bf16_config",
    "beam_peft_32gpu_h200_bf16_config",
]
