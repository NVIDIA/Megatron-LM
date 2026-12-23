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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/exaone/h100/exaone45.py

"""EXAONE 4.5 VL LoRA fine-tuning with MLM's training loop.

This recipe follows Bridge's exaone45_vl_33b_peft_4gpu_h100_bf16_config at
c935cf1354b6b5e953b5fddc2d031e6237374be6. It fine-tunes LGAI-EXAONE/EXAONE-4.5-33B on
CORD-v2 receipts from the Hugging Face Hub (naver-clova-ix/cord-v2), processed into chat turns.
LoRA adapters train on every linear_qkv, linear_proj, linear_fc1 and linear_fc2 projection in
the language model, its MTP layer, the vision tower and the vision projection.

Building the recipe reads the checkpoint's config from the Hugging Face Hub. Training loads
the processor and downloads CORD-v2. The EXAONE 4.5 collator caps each image at 1280 tokens
to leave room for the conversation in a 4096-token sequence. It excludes the empty thinking
block that opens each answer from the loss. Training uses MLM's VLM forward step.

Launch on four H100 GPUs of one node with the frozen base checkpoint.

    MODULE=megatron.bridge.models.exaone.exaone45.recipes.h100.exaone45
    python -m torch.distributed.run --nproc-per-node=4 examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:exaone45_vl_33b_peft_4gpu_h100_bf16_config \\
        checkpoint.pretrained_checkpoint=<Megatron checkpoint of LGAI-EXAONE/EXAONE-4.5-33B>

PEFT checkpoints hold the adapters and the training state, not the frozen base. The recipe saves
them to ``checkpoint.save`` and resumes from ``checkpoint.load``; keep
``checkpoint.pretrained_checkpoint`` pointed at the same base when resuming.

Native configs carry no process environment. Bridge launches this recipe with the variables
below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1

Also export CUDA_DEVICE_MAX_CONNECTIONS=1, as Megatron-LM requires for tensor parallelism on
Hopper.

Differences from Bridge:

- Megatron Bridge c935cf135 cannot train this recipe. It registers no collator for EXAONE 4.5's
  processor, its launcher picks the text forward step for it, and its EXAONE 4.5 model gives
  the MTP layer neither token IDs nor positions. MLM's EXAONE 4.5 model passes the MTP layer the
  token IDs, the RoPE positions and a mask that leaves out the image and video placeholders.
- MLM's EXAONE 4.5 vision tower normalizes with Transformers' epsilon, 1e-6; Bridge's uses 1e-5.
- Bridge's PEFT recipe takes a ``peft_scheme`` argument that can also select DoRA or no
  adapters. Native PEFT supports LoRA only.
"""

from megatron.bridge import AutoBridge
from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.bridge.models.common.recipes.common import _sft_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRAConfig

_VLM_STEP = "megatron.training.forward_steps.vlm_step:forward_step"


def exaone45_vl_33b_peft_4gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return LoRA fine-tuning of EXAONE 4.5 VL 33B on CORD-v2 for 4 H100 GPUs (TP4).

    MBS 1, GBS 32, sequence length 4096, LR 1e-4 decaying to 1e-5 over 300,000 iterations after
    500 warmup iterations, FP32 optimizer state. Adapters of rank 32 and alpha 32, without
    dropout, with Xavier-initialized A and zero-initialized B, in the base layers' dtype.
    """
    cfg = _sft_common()
    hf_path = "LGAI-EXAONE/EXAONE-4.5-33B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    cfg.model.transformer.tensor_model_parallel_size = 4
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 1e-5
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 500
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.data.dataset = DirectHFSFTDatasetConfig(
        seq_length=4096,
        source=HFDatasetSourceConfig(dataset_name="cord_v2"),
        hf_processor_path=hf_path,
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 500
    cfg.rng.seed = 1234
    cfg.mixed_precision = "bf16_mixed"
    cfg.forward_step = _VLM_STEP
    cfg.model.peft = LoRAConfig()
    return cfg


__all__ = ["exaone45_vl_33b_peft_4gpu_h100_bf16_config"]
