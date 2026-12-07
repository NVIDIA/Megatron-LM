# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/qwen/modeling_qwen4_exp/vl_model.py
# Source license: Apache-2.0.

"""Qwen4-Exp vision encoder and HybridModel composition.

Megatron Bridge defines ``Qwen4ExpVLModelConfig`` and ``Qwen4ExpVLModelBuilder`` in this module, so
the ``run_config.yaml`` of a VL checkpoint it saves names them here. They live in
``qwen4_exp_config`` and ``qwen4_exp_builder``; this module re-exports both under those names.
"""

from copy import copy
from types import SimpleNamespace

import torch

from megatron.bridge.models.qwen.modeling_qwen4_exp.context_parallel import ContextParallelLayout
from megatron.bridge.models.qwen.qwen4_exp_config import Qwen4ExpVLModelConfig
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import get_rope_index
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_config import (
    get_vision_model_config,
)
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
    PatchMergerSubmodules,
    reorganize_inputs,
)
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model import Qwen3VLVisionModel
from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.models.vision.vit_layer_specs import get_vit_layer_with_transformer_engine_spec
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule


def _supervised_token_loss(
    *,
    hidden_states,
    output_layer,
    output_weight,
    labels,
    loss_mask,
    compute_language_model_loss,
    scale_logits,
    runtime_gather_output,
    **kwargs,
):
    """Project the locally supervised tokens, then restore the per-token loss shape."""
    # At CP8 the full local 131K SFT logit tensor alone is ~7.6 GiB in BF16.
    # The LM head is token-wise, so masking prompt and image rows before the
    # projection gives the same masked loss and gradients.
    mask = loss_mask.transpose(0, 1).reshape(-1)
    rows = mask.nonzero(as_tuple=True)[0]
    if rows.numel() == 0:
        # Execute the head on every FSDP rank, with an exactly zero contribution.
        rows = mask.new_zeros((1,), dtype=torch.long)
    selected = hidden_states.flatten(0, 1).index_select(0, rows).unsqueeze(1)
    targets = labels.transpose(0, 1).reshape(-1).index_select(0, rows)
    targets = targets.masked_fill(mask.index_select(0, rows) == 0, 0)
    logits, _ = output_layer(
        selected, weight=output_weight, runtime_gather_output=runtime_gather_output
    )
    losses = compute_language_model_loss(targets.unsqueeze(0), scale_logits(logits)).reshape(-1)
    losses = losses.masked_fill(mask.index_select(0, rows) == 0, 0)
    result = losses.new_zeros(mask.shape).index_copy_(0, rows, losses)
    return result.view(hidden_states.shape[:2]).transpose(0, 1).contiguous()


class Qwen4ExpVLModel(MegatronModule):
    """Compose Qwen vision features with a Qwen4-Exp HybridModel decoder."""

    def __init__(
        self,
        config: Qwen4ExpVLModelConfig,
        language_model: MegatronModule,
        pg_collection: ProcessGroupCollection,
    ) -> None:
        super().__init__(config=config.transformer)
        self.model_config = config
        self.language_model = language_model
        self.pg_collection = pg_collection
        self.pre_process = self.post_process = True
        self.share_embeddings_and_output_weights = (
            language_model.share_embeddings_and_output_weights
        )
        vision_config = get_vision_model_config(
            SimpleNamespace(**config.vision_config), config.transformer
        )
        vision_config.params_dtype = config.params_dtype
        vision_config.bf16 = config.bf16
        vision_config.fp16 = config.fp16
        vision_config.attention_backend = config.attention_backend
        vision_config.gradient_accumulation_fusion = config.gradient_accumulation_fusion
        vision_config.perform_initialization = config.perform_initialization
        spec = get_vit_layer_with_transformer_engine_spec()
        spec.submodules.self_attention.module = Qwen3VLSelfAttention
        vision_groups = pg_collection
        if getattr(config.transformer, "qwen4_long_context", False):
            # TP1 already supplies a real singleton on every rank. Only the tower's
            # compute groups change; the owning MFSDP mesh spans all DP/CP ranks.
            vision_groups = copy(pg_collection)
            vision_groups.cp = vision_groups.tp_cp = pg_collection.tp
        self.vision_model = Qwen3VLVisionModel(
            transformer_config=vision_config,
            transformer_layer_spec=spec,
            patch_merger_spec=PatchMergerSubmodules(
                patch_norm=TENorm, linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear
            ),
            pre_process=True,
            post_process=True,
            pg_collection=vision_groups,
        )

        if getattr(config.transformer, "qwen4_long_context", False):
            self.vision_model.requires_grad_(False)

    def set_input_tensor(self, input_tensor: torch.Tensor | list[torch.Tensor] | None) -> None:
        """Delegate pipeline schedule input setup to the language model."""
        self.language_model.set_input_tensor(input_tensor)

    def shared_embedding_or_output_weight(self) -> torch.Tensor:
        """Expose tied language embeddings for gradient finalization."""
        return self.language_model.shared_embedding_or_output_weight()

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        *,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        image_input_mask: torch.Tensor | None = None,
        video_input_mask: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        runtime_gather_output: bool | None = None,
        inference_context: BaseInferenceContext | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Merge image/video features before running the hybrid language decoder.

        Packed inputs use flattened THD token rows. Padding masks and cached
        inference retain the language model's explicit unsupported guards.
        """
        config = self.model_config
        merge_size = config.vision_config["spatial_merge_size"]
        vision_data, grid_thw, vision_mask = reorganize_inputs(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            image_input_mask=image_input_mask,
            video_input_mask=video_input_mask,
            image_token_id=config.image_token_id,
            video_token_id=config.video_token_id,
            square_merge_size=merge_size**2,
        )
        long_context = getattr(config.transformer, "qwen4_long_context", False)
        layout = None
        if long_context:
            if attention_mask is not None:
                raise ValueError("Use document offsets for causal Qwen4-Exp SFT.")
            if input_ids.size(1) % self.pg_collection.cp.size():
                raise ValueError("CP must evenly partition the physical token count.")
            layout = ContextParallelLayout.from_local(
                input_ids.size(1) // self.pg_collection.cp.size(),
                packed_seq_params,
                self.pg_collection.cp,
                input_ids.device,
            )
            ids_to_embed = input_ids.index_select(1, layout.indices)
        else:
            ids_to_embed = input_ids
        embeddings = self.language_model.embedding(input_ids=ids_to_embed, position_ids=None)
        if long_context and vision_mask is not None:
            expected = (input_ids == config.image_token_id) | (input_ids == config.video_token_id)
            if not torch.equal(expected, vision_mask.bool()):
                raise ValueError("Every visual placeholder needs matching processor media.")
        if vision_data is not None and vision_data.numel():
            with torch.set_grad_enabled(torch.is_grad_enabled() and not long_context):
                vision_embeddings, _ = self.vision_model(
                    hidden_states=vision_data, grid_thw=grid_thw
                )
            if int(vision_mask.sum().item()) != vision_embeddings.shape[0]:
                raise ValueError("Visual token count does not match the vision encoder output.")
            if layout is not None:
                # Feature ordinals are global even when a single image spans CP shards.
                ordinals = vision_mask.flatten().long().cumsum(0).view_as(vision_mask) - 1
                vision_mask = vision_mask.index_select(1, layout.indices)
                ordinals = ordinals.index_select(1, layout.indices)
                vision_embeddings = vision_embeddings.index_select(0, ordinals[vision_mask])
            embeddings = embeddings.transpose(0, 1).clone()
            embeddings[vision_mask] = vision_embeddings.to(embeddings.dtype)
            embeddings = embeddings.transpose(0, 1).contiguous()
        elif long_context:
            # Frozen vision weights still participate in MFSDP all-gathers. Text-only
            # data replicas must enter the same tower units as replicas containing media.
            if ((input_ids == config.image_token_id) | (input_ids == config.video_token_id)).any():
                raise ValueError("Visual tokens require processor pixels and grid metadata.")
            tower = self.vision_model.config
            patch_width = tower.in_channels * tower.temporal_patch_size * tower.patch_size**2
            dummy = embeddings.new_zeros((merge_size**2, patch_width))
            dummy_grid = input_ids.new_tensor([[1, merge_size, merge_size]])
            with torch.no_grad():
                self.vision_model(hidden_states=dummy, grid_thw=dummy_grid)
        if config.sequence_parallel:
            embeddings = tensor_parallel.scatter_to_sequence_parallel_region(
                embeddings, group=self.pg_collection.tp
            ).contiguous()
        if position_ids is None or position_ids.ndim != 3:
            position_ids, _ = get_rope_index(
                merge_size,
                config.image_token_id,
                config.video_token_id,
                config.vision_start_token_id,
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                packed_seq_params=packed_seq_params,
            )
        if layout is not None:
            position_ids = position_ids.index_select(-1, layout.indices)
            if labels is not None:
                labels = labels.index_select(1, layout.indices)
            if loss_mask is not None:
                loss_mask = loss_mask.index_select(1, layout.indices)
        output_kwargs = {}
        if layout is not None and labels is not None and loss_mask is not None:
            output_kwargs = {"loss_mask": loss_mask, "output_processor": _supervised_token_loss}
        output = self.language_model(
            input_ids,
            position_ids,
            attention_mask,
            decoder_input=embeddings,
            labels=labels,
            packed_seq_params=packed_seq_params,
            runtime_gather_output=runtime_gather_output,
            inference_context=inference_context,
            padding_mask=padding_mask,
            **output_kwargs,
        )
        if layout is not None and loss_mask is not None:
            return output, loss_mask
        return output


def __getattr__(name: str) -> type:
    """Import the VL builder on first access; the builder module imports this one."""
    if name == "Qwen4ExpVLModelBuilder":
        from megatron.bridge.models.qwen.qwen4_exp_builder import Qwen4ExpVLModelBuilder

        return Qwen4ExpVLModelBuilder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
