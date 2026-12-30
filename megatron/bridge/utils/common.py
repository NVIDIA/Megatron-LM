# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/53c20f81cb575f19af34ff0ae1749fb13b07999b/src/megatron/bridge/utils/common_utils.py
# hook_hf_module_setattr_for_tp_grad_sync and slice_batch_for_context_parallel are adapted from
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/utils/common_utils.py
# Source license: Apache-2.0.
# resolve_path ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/utils/common_utils.py
# Source license: Apache-2.0.

import logging
import re
from pathlib import Path

import torch

from megatron.bridge.utils.packed_seq import get_packed_seq_cp_partition_indices
from megatron.core.utils import get_batch_on_this_cp_rank


def resolve_path(path: str) -> Path:
    """Resolve a path to an absolute path."""
    return Path(path).expanduser().absolute().resolve()


# Moved from megatron.bridge.models.hf_pretrained.utils; originally from
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/08035723e7a86f94fc54a7f4473bd0519f2ac941/src/megatron/bridge/models/hf_pretrained/utils.py
# Source license: Apache-2.0.
def is_safe_repo(hf_path: str, trust_remote_code: bool | None) -> bool:
    """Enable Hugging Face remote code only when explicitly requested.

    Args:
        hf_path: Hugging Face model or dataset repository identifier.
        trust_remote_code: Explicit trust setting; None disables remote code.

    Returns:
        Whether remote code execution should be enabled.
    """
    logger = logging.getLogger(__name__)
    if trust_remote_code is not None:
        if trust_remote_code is False:
            logger.warning(
                "`trust_remote_code=False`. Remote code may not be executed. "
                "Set `trust_remote_code=True` only if you fully trust the Hugging Face repository."
            )
        return trust_remote_code

    logger.warning(
        "`trust_remote_code` was not explicitly set for %s. Remote code execution is disabled by default. "
        "Set `trust_remote_code=True` only if you fully trust the Hugging Face repository.",
        hf_path,
    )
    return False


def extract_expert_number_from_param(param_name: str) -> int:
    """Extract the expert number from a parameter name.

    Args:
        param_name: The parameter name to extract the expert number from.

    Returns:
        The expert number.
    """
    patterns = (r"local_experts\.(\d+)", r"(?:weight|bias)(\d+)", r"experts\.(\d+)")
    for pattern in patterns:
        match = re.search(pattern, param_name)
        if match:
            return int(match.group(1))
    raise ValueError(
        f"No expert number found in parameter name: {param_name}. "
        f"Please update the regex patterns {patterns} if necessary."
    )


def hook_hf_module_setattr_for_tp_grad_sync(module: torch.nn.Module) -> torch.nn.Module:
    """Mark every parameter of a module for gradient averaging across tensor parallelism.

    Sets ``average_gradients_across_tp_domain=True`` on each parameter under ``module``, the
    attribute Megatron Core reads to average the gradients of parameters replicated on every
    tensor-parallel rank (such as those of a Hugging Face encoder). Only the parameters present
    at the call are marked, so call it once the module is fully built.

    Args:
        module: The root module (typically a Hugging Face module instance), or None.

    Returns:
        The same module instance for convenience.
    """
    if module is None:
        return module

    for param in module.parameters(recurse=True):
        setattr(param, "average_gradients_across_tp_domain", True)
    return module


def slice_batch_for_context_parallel(
    inputs_embeds: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    packed_seq_params,
    pg_collection,
):
    """Slice batch tensors for Context Parallelism (CP) in VLM models.

    This function handles CP slicing AFTER vision-text embedding merge, ensuring
    image token positions are correctly preserved. It supports both:
    - THD format (packed sequences): Uses MCore's packed-sequence CP partitioning
    - BSHD format: Uses Megatron's get_batch_on_this_cp_rank with zigzag pattern

    Args:
        inputs_embeds: Input embeddings tensor in (T, B, D) format.
        labels: Labels tensor.
        loss_mask: Loss mask tensor.
        position_ids: Position IDs tensor.
        attention_mask: Attention mask tensor.
        packed_seq_params: PackedSeqParams for THD format, or None for BSHD.
        pg_collection: ProcessGroupCollection containing CP group info.

    Returns:
        Tuple of (inputs_embeds, labels, loss_mask, position_ids, attention_mask)
        with all tensors sliced for this CP rank. inputs_embeds remains in (T, B, D) format.
    """
    cp_size = pg_collection.cp.size()
    if cp_size <= 1:
        return inputs_embeds, labels, loss_mask, position_ids, attention_mask

    cp_rank = pg_collection.cp.rank()

    # (T, B, D) -> (B, T, D) for slicing
    if inputs_embeds is not None:
        inputs_embeds = inputs_embeds.transpose(0, 1).contiguous()

    # MCore's THD path slices within each packed sequence rather than across them.
    if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
        reference_tensor = inputs_embeds
        if reference_tensor is None:
            reference_tensor = next(
                (tensor for tensor in (labels, loss_mask, position_ids) if tensor is not None), None
            )
        if reference_tensor is None:
            raise ValueError("At least one sequence tensor is required for THD CP slicing")

        seq_len = reference_tensor.size(1)
        index = get_packed_seq_cp_partition_indices(
            packed_seq_params,
            total_tokens=seq_len,
            cp_size=cp_size,
            cp_rank=cp_rank,
            device=reference_tensor.device,
            cp_group=pg_collection.cp,
        )

        # Slice all tensors using THD indices
        if inputs_embeds is not None:
            inputs_embeds = inputs_embeds.index_select(1, index)
        if labels is not None:
            labels = labels.index_select(1, index)
        if loss_mask is not None:
            loss_mask = loss_mask.index_select(1, index)
        if position_ids is not None:
            position_ids = position_ids.index_select(1, index)
        # Note: attention_mask and packed_seq_params stay unchanged for ring attention
    else:
        # For BSHD format, use standard zigzag slicing
        cp_group = pg_collection.cp
        cp_batch = get_batch_on_this_cp_rank(
            {
                "decoder_input": inputs_embeds,
                "labels": labels,
                "loss_mask": loss_mask,
                "position_ids": position_ids,
                "attention_mask": attention_mask,
            },
            dynamic_cp=False,
            cp_group=cp_group,
        )

        inputs_embeds = cp_batch.get("decoder_input")
        labels = cp_batch.get("labels")
        loss_mask = cp_batch.get("loss_mask")
        position_ids = cp_batch.get("position_ids")
        attention_mask = cp_batch.get("attention_mask")

    # Transpose back to (T, B, D)
    if inputs_embeds is not None:
        inputs_embeds = inputs_embeds.transpose(0, 1).contiguous()

    return inputs_embeds, labels, loss_mask, position_ids, attention_mask
