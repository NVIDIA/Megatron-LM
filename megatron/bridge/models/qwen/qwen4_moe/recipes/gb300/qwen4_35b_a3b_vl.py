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

"""Qwen4-35B-A3B image SFT on 16 GB300s with real images and online packing.

Set QWEN4_VL_DATA to an indexed Energon ChatMLWebdataset with a train split.
For Nemotron-Image-Training-v3/clevr_2, store the conversation in json with
typed image and text parts, and its ordered image bytes in jpgs. Keep image
questions and answers together when splitting long conversations for the 8K
budget. Energon skips overlength examples after visual token expansion.

Use the full image + text Megatron checkpoint imported at REVISION and a
trusted Hugging Face snapshot. The recipe runs the snapshot's custom tokenizer
and chat encoder. For example, on each of four nodes with four GPUs::

    MODULE=megatron.bridge.models.qwen.qwen4_moe.recipes.gb300.qwen4_35b_a3b_vl
    RECIPE=qwen4_35b_a3b_vl_thd_sft_frozen_ngram_16gpu_gb300_bf16_config
    python -m torch.distributed.run --nnodes=4 --nproc-per-node=4 \\
        --node-rank=<rank> --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py --recipe $MODULE:$RECIPE \\
        checkpoint.pretrained_checkpoint=<imported VL checkpoint>
"""

import os
from dataclasses import dataclass
from typing import ClassVar

from megatron.bridge.data.builders.energon import EnergonDatasetConfig, EnergonTaskEncoderConfig
from megatron.bridge.models.qwen.qwen4_moe.recipes.common import (
    REVISION,
    _frozen_ngram_pretrain_config,
)
from megatron.training.config import PretrainConfigContainer


@dataclass(kw_only=True)
class Qwen4VLTaskEncoderConfig(EnergonTaskEncoderConfig):
    """Load the pinned Qwen4 tokenizer and image processor only at dataset construction."""

    supports_native_packing: ClassVar[bool] = True
    hf_path: str

    def validate_dataset(self, dataset_config: EnergonDatasetConfig) -> None:
        """Require native online packing and explicit trust for the release tokenizer."""
        if dataset_config.trust_remote_code is not True:
            raise ValueError("Qwen4's custom tokenizer requires trust_remote_code=True.")
        if dataset_config.packing_buffer_size is None or dataset_config.pad_to_max_length:
            raise ValueError("Qwen4 VL requires packing_buffer_size and pad_to_max_length=False.")

    def build_task_encoder(self, dataset_config: EnergonDatasetConfig) -> object:
        """Use the release's chat targets and its configured Qwen2-VL image preprocessing."""
        from transformers import Qwen2VLImageProcessor

        from megatron.bridge.models.qwen.qwen4_moe.recipes.gb300.qwen4_35b_a3b import (
            _release_tokenizer_module,
        )
        from megatron.bridge.models.qwen.qwen4_moe.vl_energon import Qwen4VLTaskEncoder

        module, directory = _release_tokenizer_module(self.hf_path, REVISION)
        tokenizer = module.Qwen4Tokenizer.from_pretrained(directory)
        return Qwen4VLTaskEncoder(
            chat_encoder=module.Qwen4ChatEncoder(tokenizer),
            image_processor=Qwen2VLImageProcessor.from_pretrained(self.hf_path, revision=REVISION),
            image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
            seq_length=dataset_config.seq_length,
        )


def qwen4_35b_a3b_vl_thd_sft_frozen_ngram_16gpu_gb300_bf16_config(
    *, hf_path: str = "Qwen/Qwen4-35B-A3B"
) -> PretrainConfigContainer:
    """Train the vision and language stacks with one packed row per DP rank and update."""
    data = os.environ.get("QWEN4_VL_DATA")
    if not data:
        raise ValueError("Set QWEN4_VL_DATA to a prepared Energon image dataset.")
    cfg = _frozen_ngram_pretrain_config(hf_path, text_only=False)
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.context_parallel_size = 1
    transformer.expert_model_parallel_size = 16
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.gdn_kernel_backend = "transformer_engine"
    cfg.train.global_batch_size = 16
    cfg.data.dataset = EnergonDatasetConfig(
        path=data,
        seq_length=cfg.model.seq_length,
        task_encoder=Qwen4VLTaskEncoderConfig(hf_path=hf_path),
        trust_remote_code=True,
        do_validation=False,
        packing_buffer_size=8,
    )
    cfg.data.dataloader.dataloader_type = "external"
    cfg.data.dataloader.num_workers = 0
    return cfg
