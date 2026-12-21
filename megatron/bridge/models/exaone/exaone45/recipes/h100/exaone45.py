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

"""EXAONE 4.5 VL full SFT using MLM config types and MLM's training loop.

The recipe follows Bridge's exaone45_vl_33b_sft_16gpu_h100_bf16_config at
c935cf1354b6b5e953b5fddc2d031e6237374be6, adapted to native MLM config ownership. It fine-tunes
LGAI-EXAONE/EXAONE-4.5-33B on CORD-v2 receipts from the Hugging Face Hub
(``naver-clova-ix/cord-v2``), processed into chat turns, and trains the language model, the
vision tower, the vision projection and the MTP layer. Load the base checkpoint with
``checkpoint.pretrained_checkpoint=<path>``.

Constructing the recipe reads the checkpoint's config from the Hugging Face Hub; no weights are
downloaded. Training startup loads the checkpoint's processor and downloads CORD-v2. The EXAONE
4.5 collator caps each image at 1280 tokens, so a CORD-v2 receipt leaves room for its
conversation in the 4096-token sequences, and leaves the empty thinking block that opens each
answer out of the loss. The recipe trains with the VLM forward step, which reads its own batch on
every rank.

Launch with MLM's examples/bridge/recipes/run_recipe.py. On each of the two nodes, for example:

    MODULE=megatron.bridge.models.exaone.exaone45.recipes.h100.exaone45
    python -m torch.distributed.run --nnodes=2 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:exaone45_vl_33b_sft_16gpu_h100_bf16_config \\
        checkpoint.pretrained_checkpoint=<Megatron checkpoint of LGAI-EXAONE/EXAONE-4.5-33B>

Native configs carry no process environment. Bridge launches this recipe with the variables
below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1

Also export CUDA_DEVICE_MAX_CONNECTIONS=1, as Megatron-LM requires for tensor parallelism on
Hopper.

Differences from Bridge:

- Megatron Bridge c935cf135 cannot train this recipe. It registers no collator for EXAONE 4.5's
  processor, its launcher picks the text forward step for it, and its EXAONE 4.5 model gives the
  MTP layer neither token IDs nor positions. MLM's EXAONE 4.5 model passes the MTP layer the
  token IDs, the RoPE positions and a mask that leaves out the image and video placeholders.
- MLM's EXAONE 4.5 vision tower normalizes with Transformers' epsilon, 1e-6; Bridge's uses 1e-5.
- MLM's direct Hugging Face dataset pads every SFT batch to the full sequence length. Bridge
  pads to a multiple of 128 past the longest sample, and to the full length with pipeline
  parallelism, as here. Padding carries no loss.
"""

from megatron.bridge import AutoBridge
from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.bridge.models.common.recipes.common import _sft_common
from megatron.training.config import PretrainConfigContainer

_VLM_STEP = "megatron.training.forward_steps.vlm_step:forward_step"


def exaone45_vl_33b_sft_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return full SFT of EXAONE 4.5 VL 33B on CORD-v2 for 16 H100 GPUs (TP4, PP4).

    MBS 1, GBS 32, sequence length 4096, LR 5e-6 decaying to 1e-6 over 300,000 iterations after
    500 warmup iterations, FP32 optimizer state.
    """
    cfg = _sft_common()
    hf_path = "LGAI-EXAONE/EXAONE-4.5-33B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    cfg.train.train_iters = 300000
    cfg.train.global_batch_size = 32
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.validation.eval_interval = 500
    cfg.optimizer.min_lr = 1e-6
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
    return cfg


__all__ = ["exaone45_vl_33b_sft_16gpu_h100_bf16_config"]
