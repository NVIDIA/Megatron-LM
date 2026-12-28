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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/muse_glimmer/h100/muse_glimmer.py

"""Muse Glimmer 30B H100 image-text recipes using MLM config types and MLM's training loop.

Each recipe follows Bridge's recipe of the same name at c935cf1354b6b5e953b5fddc2d031e6237374be6,
adapted to native MLM config ownership. No separate Bridge package is required. All three are
bounded 100-step runs on CORD-v2 receipts from the Hugging Face Hub (``naver-clova-ix/cord-v2``),
processed into chat turns:

- ``muse_glimmer_30b_pretrain_32gpu_h100_bf16_multimodal_config`` trains the language model, the
  vision tower and the projection from random weights.
- ``muse_glimmer_30b_sft_32gpu_h100_bf16_config`` fine-tunes all three; load the base checkpoint
  with ``checkpoint.pretrained_checkpoint=<path>``. Without one, training starts from random
  weights.
- ``muse_glimmer_30b_peft_8gpu_h100_bf16_config`` trains LoRA adapters on the language model's
  attention projections and keeps the base frozen, the vision tower included. It requires the base
  as ``checkpoint.pretrained_checkpoint=<path>`` (torch_dist). Adapter checkpoints hold the
  adapters and the training state but not the base, so keep the base checkpoint to resume.

Constructing a recipe reads the Hugging Face config of meta-models/Muse-Glimmer-30B (a gated
repository) at the pinned revision, or its cached copy; no weights are downloaded. Training loads
the processor from the same revision and downloads CORD-v2. As in Bridge, the recipes run MLM's VLM
forward step, which reads its own batch on every rank.

Launch with MLM's examples/bridge/recipes/run_recipe.py on the recipe's GPU count: 32 GPUs (four
8-GPU nodes) for pretraining and SFT, one 8-GPU node for LoRA. For SFT, on each node, for example:

    MODULE=megatron.bridge.models.muse.muse_glimmer.recipes.h100.muse_glimmer
    python -m torch.distributed.run --nnodes=4 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:muse_glimmer_30b_sft_32gpu_h100_bf16_config \\
        checkpoint.pretrained_checkpoint=<Megatron checkpoint of meta-models/Muse-Glimmer-30B>

Native configs carry no process environment. Bridge launches these recipes with
NCCL_GRAPH_REGISTER=0, NCCL_NVLS_ENABLE=0, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,
TORCH_NCCL_AVOID_RECORD_STREAMS=1 and TORCH_NCCL_HIGH_PRIORITY=1; export them before launching.

Difference from Bridge's runs: Bridge's direct Hugging Face dataset repeats the training split's
rows to the schedule's sample count (training iterations times global batch size) before its
cyclic sampler shuffles them, while MLM's cyclic loader reshuffles the 800 CORD-v2 training rows
every epoch. The rows and batch shapes match, but the sample order differs from the first step.
"""

from megatron.bridge import AutoBridge
from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.bridge.models.common.recipes.common import _sft_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRAConfig

_MODEL_ID = "meta-models/Muse-Glimmer-30B"
_MODEL_REVISION = "f84ecc3a0ea984a4c04542a84269e3d065350a6e"
_CORD_V2_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
_VLM_STEP = "megatron.training.forward_steps.vlm_step:forward_step"


def muse_glimmer_30b_pretrain_32gpu_h100_bf16_multimodal_config() -> PretrainConfigContainer:
    """Return a 100-step random-init image-text pretraining recipe for Muse Glimmer 30B on 32
    H100 GPUs.

    TP4/PP4 with sequence parallelism leaves two data-parallel replicas; the stages hold 9, 15,
    15 and 13 decoder layers. GBS 1024 at MBS 2 gives 1024 x 4096 token slots per step.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        _MODEL_ID, revision=_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 4096
    cfg.model.hybrid_layer_pattern = "|".join("*" * layers for layers in (9, 15, 15, 13))
    cfg.model.recompute_vision_layers = True
    transformer = cfg.model.transformer
    # TP4/PP4 measured 15% faster than TP8/PP2, which spends more of each step in TP collectives.
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.cp_comm_type = "p2p"
    transformer.sequence_parallel = True
    transformer.transformer_impl = "transformer_engine"
    transformer.cross_entropy_loss_fusion = True
    transformer.recompute_granularity = "selective"
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    # MBS 4 ran out of memory on the first pipeline stage.
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 2
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 3e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.scheduler.lr_warmup_iters = 40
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
        hf_processor_kwargs={"revision": _MODEL_REVISION, "max_image_tokens": 256},
        do_validation=False,
        do_test=False,
    )
    # Main-process loading stalled the GPUs on image preprocessing; four workers measured 17%
    # faster.
    cfg.data.dataloader.num_workers = 4
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.rng.seed = 1234
    cfg.forward_step = _VLM_STEP
    return cfg


def muse_glimmer_30b_sft_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a 100-step full image-text SFT recipe for Muse Glimmer 30B on 32 H100 GPUs.

    TP8/PP2 with sequence parallelism leaves two data-parallel replicas; the stages hold 20 and 32
    decoder layers. GBS 8 at MBS 1, LR 5e-6.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        _MODEL_ID, revision=_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 4096
    cfg.model.hybrid_layer_pattern = f"{'*' * 20}|{'*' * 32}"
    cfg.model.recompute_vision_layers = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.pipeline_model_parallel_size = 2
    transformer.cp_comm_type = "p2p"
    transformer.sequence_parallel = True
    transformer.transformer_impl = "transformer_engine"
    transformer.cross_entropy_loss_fusion = True
    transformer.recompute_granularity = "selective"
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
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(
            dataset_name="cord_v2", split="train", load_kwargs={"revision": _CORD_V2_REVISION}
        ),
        hf_processor_path=_MODEL_ID,
        hf_processor_kwargs={"revision": _MODEL_REVISION, "max_image_tokens": 256},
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
    cfg.forward_step = _VLM_STEP
    return cfg


def muse_glimmer_30b_peft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a 100-step image-text LoRA recipe for Muse Glimmer 30B on 8 H100 GPUs.

    Rank-8, alpha-16 adapters train on the attention projections of the frozen base; the vision
    tower gets none. TP8 with sequence parallelism holds all 52 decoder layers on one node; GBS 8 at
    MBS 1 on 8K sequences. Pass the base as checkpoint.pretrained_checkpoint.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        _MODEL_ID, revision=_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 8192
    cfg.model.recompute_vision_layers = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.cp_comm_type = "p2p"
    transformer.sequence_parallel = True
    transformer.transformer_impl = "transformer_engine"
    transformer.cross_entropy_loss_fusion = True
    transformer.recompute_granularity = "selective"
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
        seq_length=8192,
        source=HFDatasetSourceConfig(
            dataset_name="cord_v2", split="train", load_kwargs={"revision": _CORD_V2_REVISION}
        ),
        hf_processor_path=_MODEL_ID,
        hf_processor_kwargs={"revision": _MODEL_REVISION, "max_image_tokens": 256},
        do_validation=False,
        do_test=False,
    )
    cfg.data.dataloader.num_workers = 4
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_throughput = True
    cfg.checkpoint.load = None
    cfg.forward_step = _VLM_STEP
    cfg.model.peft = LoRAConfig(target_modules=["linear_qkv", "linear_proj"], dim=8, alpha=16)
    return cfg
