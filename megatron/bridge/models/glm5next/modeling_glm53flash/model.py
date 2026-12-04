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
# See the License for the specific language governing permissions and limitations
# under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/glm5next/glm53flash_bridge.py
# Source license: Apache-2.0.

"""GLM-5.3-Flash model: a Hugging Face vision tower in front of a Megatron ``HybridModel``.

``glm5next_hybrid_stack_spec`` gives the language model's Hybrid stack spec. ``GLM53FlashModel``
inserts the vision tower's image and video features into the token embeddings and runs the
language model on a THD token stream.
"""

import types
from copy import deepcopy
from typing import TYPE_CHECKING, Callable, Optional

import torch
from torch import Tensor

from megatron.bridge.models.glm5next.glm53flash_config import GLM53FlashModelConfig
from megatron.bridge.models.hybrid.hybrid_builder import get_default_hybrid_stack_spec
from megatron.bridge.utils.common import hook_hf_module_setattr_for_tp_grad_sync
from megatron.bridge.utils.packed_seq import (
    get_packed_seq_cp_partition_indices,
    get_packed_seq_q_cu_seqlens,
    preprocess_packed_seqs,
)
from megatron.core import parallel_state
from megatron.core.process_groups_config import global_process_group_fallback
from megatron.core.tensor_parallel import scatter_to_sequence_parallel_region
from megatron.core.transformer import ModuleSpec
from megatron.core.transformer.module import MegatronModule

if TYPE_CHECKING:
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection


# ---------------------------------------------------------------------------
# Packed-layout helpers
# ---------------------------------------------------------------------------


def _is_keep_mask(attention_mask: Optional[Tensor], input_ids: Tensor) -> bool:
    """Whether ``attention_mask`` is a ``[batch, seq]`` keep mask for dense ``input_ids`` rows."""
    return (
        attention_mask is not None
        and attention_mask.dim() == 2
        and attention_mask.shape == input_ids.shape
    )


def _packed_position_ids(
    packed_seq_params: "PackedSeqParams", total_tokens: int, device: torch.device
) -> Tensor:
    """Return per-sequence positions ``[1, total_tokens]`` for a packed THD stream.

    Positions restart at each physical sequence start; tokens past the last boundary get 0.
    """
    _, cu_seqlens = get_packed_seq_q_cu_seqlens(packed_seq_params)
    cu_seqlens = cu_seqlens.to(device=device, dtype=torch.long)
    starts = torch.repeat_interleave(cu_seqlens[:-1], cu_seqlens.diff())
    positions = torch.zeros(total_tokens, dtype=torch.long, device=device)
    covered = min(starts.numel(), total_tokens)
    positions[:covered] = torch.arange(covered, device=device) - starts[:covered]
    return positions.unsqueeze(0)


def _select_tokens(tensor: Optional[Tensor], index: Optional[Tensor]) -> Optional[Tensor]:
    """Select tokens along dim 1 of a ``[1, total_tokens, ...]`` stream; no-op without an index."""
    if tensor is None or index is None:
        return tensor
    return tensor.index_select(1, index.to(tensor.device))


# ---------------------------------------------------------------------------
# Stack spec
# ---------------------------------------------------------------------------


def glm5next_hybrid_stack_spec(config: GLM53FlashModelConfig) -> ModuleSpec:
    """Return the Hybrid stack with MLA q/kv norms wired into the DSA spec."""
    stack_spec = deepcopy(get_default_hybrid_stack_spec(config))
    dsa_submodules = stack_spec.submodules.dsa_layer.submodules
    native_norm = dsa_submodules.input_layernorm
    attention_submodules = dsa_submodules.self_attention.submodules
    attention_submodules.q_layernorm = native_norm
    attention_submodules.kv_layernorm = native_norm
    return stack_spec


# ---------------------------------------------------------------------------
# Model (VLM wrapper: replicated HF vision tower + Megatron HybridModel)
# ---------------------------------------------------------------------------


class GLM53FlashModel(MegatronModule):
    """Inject HF image/video features into the hybrid language model's embeddings.

    Args:
        config: The transformer config of a builder-backed model config. It carries the Hugging
            Face vision config and the multimodal token IDs.
        pre_process: Whether to build the vision tower and the embeddings.
        post_process: Whether to build the language-model output layer.
        vp_stage: Virtual pipeline stage.
        build_language_model: Builds the language model from ``pre_process``, ``post_process``
            and ``vp_stage``. Required; ``GLM53FlashModelBuilder`` passes it.
        pg_collection: Process groups the builder passes.
    """

    def __init__(
        self,
        config,
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: Optional[int] = None,
        *,
        build_language_model: Optional[Callable[..., MegatronModule]] = None,
        pg_collection: Optional["ProcessGroupCollection"] = None,
    ) -> None:
        super().__init__(config=config)
        if pg_collection is not None:
            self.pg_collection = pg_collection

        self.pre_process = pre_process
        self.post_process = post_process
        self.vp_stage = vp_stage

        if pre_process:
            from transformers.models.glm5_next.modeling_glm5_next import (
                Glm5NextModel,
                Glm5NextVisionModel,
            )

            self.visual = Glm5NextVisionModel._from_config(config.vision_config)
            # A builder-built model has no Float16Module during conversion; match the language model.
            params_dtype = getattr(config, "params_dtype", None)
            if params_dtype is not None:
                self.visual.to(dtype=params_dtype)
            hook_hf_module_setattr_for_tp_grad_sync(self.visual)

            # Only the stage that owns the vision tower extracts and inserts its features.
            self.get_image_features = types.MethodType(Glm5NextModel.get_image_features, self)
            self.get_video_features = types.MethodType(Glm5NextModel.get_video_features, self)
            self.get_placeholder_mask = types.MethodType(Glm5NextModel.get_placeholder_mask, self)

        if build_language_model is None:
            raise ValueError(
                "GLM53FlashModel needs build_language_model; GLM53FlashModelBuilder passes it."
            )
        self.language_model = build_language_model(
            pre_process=pre_process, post_process=post_process, vp_stage=vp_stage
        )

        self.share_embeddings_and_output_weights = (
            self.language_model.share_embeddings_and_output_weights
        )
        self.shared_embedding_or_output_weight = (
            self.language_model.shared_embedding_or_output_weight
        )

        self.config.spatial_merge_size = getattr(self.config.vision_config, "spatial_merge_size", 2)

    def _process_groups(self) -> Optional["ProcessGroupCollection"]:
        """Return the process groups a builder passed, or the ones the provider carries."""
        pg_collection = getattr(self, "pg_collection", None)
        if pg_collection is not None:
            return pg_collection
        return getattr(self.config, "_pg_collection", None)

    def set_input_tensor(self, input_tensor) -> None:
        """Set model chunk input tensor."""
        self.language_model.set_input_tensor(input_tensor)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
        packed_seq_params: Optional["PackedSeqParams"] = None,
        *,
        loss_mask: Optional[Tensor] = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Insert vision features, then run the language model on a THD token stream.

        Two input layouts are accepted:

        * Dense rows without ``packed_seq_params`` (Bridge BSHD training, generation).
          ``attention_mask`` is an optional ``[batch, seq]`` keep mask; every token is
          kept when it is omitted, and other masks are rejected. Token IDs, embeddings,
          labels and the loss mask are packed with the same layout, so padding has zero
          loss, and the packed loss mask is returned with the output.
        * A ``[1, total_tokens]`` stream that is already packed, with ``packed_seq_params``
          and ``attention_mask=None`` (Bridge collate-time packing). Its boundaries are
          kept and only this context-parallel rank's tokens are selected.

        The language model applies no positional embedding, so ``position_ids`` is not
        read; per-sequence positions in the packed layout are derived for MTP instead.
        Placeholder masks need whole sequences, so vision features are inserted before
        packing or context-parallel selection; sequence-parallel scattering comes last.
        Only the pre-process stage embeds tokens and runs the vision tower. Later stages
        read activations from ``set_input_tensor`` and use token IDs only for layout.
        """
        if input_ids is None:
            raise ValueError(
                "GLM53FlashModel requires input_ids to derive the packed token layout."
            )

        already_packed = packed_seq_params is not None
        return_loss_mask = False
        cp_index = None
        keep_mask = None
        if already_packed:
            if attention_mask is not None:
                raise ValueError(
                    "Packed GLM-5.3-Flash input takes its sequence boundaries from packed_seq_params; "
                    "pass attention_mask=None."
                )
            if input_ids.dim() != 2 or input_ids.size(0) != 1:
                raise ValueError(
                    "Packed GLM-5.3-Flash input must have shape [1, total_tokens]; got input_ids shape "
                    f"{tuple(input_ids.shape)}."
                )
            cp_index = self._packed_cp_index(packed_seq_params, input_ids)
            lm_input_ids = _select_tokens(input_ids, cp_index)
            lm_position_ids = _select_tokens(
                _packed_position_ids(packed_seq_params, input_ids.size(1), input_ids.device),
                cp_index,
            )
            if cp_index is not None:
                labels = _select_tokens(labels, cp_index)
                if loss_mask is not None:
                    loss_mask = _select_tokens(loss_mask, cp_index)
                    return_loss_mask = True
        else:
            if attention_mask is None:
                keep_mask = torch.ones(input_ids.shape, dtype=torch.bool, device=input_ids.device)
            elif _is_keep_mask(attention_mask, input_ids):
                keep_mask = attention_mask.bool()
            else:
                raise ValueError(
                    "Dense GLM-5.3-Flash rows take a [batch, seq] keep mask or attention_mask=None; the KDA "
                    f"layers cannot apply another mask. Got attention_mask of shape {tuple(attention_mask.shape)} "
                    f"for input_ids of shape {tuple(input_ids.shape)}."
                )
            lm_input_ids, packed_seq_params = self._pack_rows(input_ids, keep_mask)
            row_positions = (keep_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            lm_position_ids = self._pack_rows(row_positions, keep_mask)[0]
            if labels is not None:
                labels = self._pack_rows(labels, keep_mask)[0]
            if loss_mask is not None:
                loss_mask = self._pack_rows(loss_mask, keep_mask)[0]
                return_loss_mask = True

        decoder_input = None
        if self.pre_process:
            if inputs_embeds is None:
                # [seq, batch, hidden], not yet scattered for SP -> HF's [batch, seq, hidden].
                inputs_embeds = self.language_model.embedding(
                    input_ids=input_ids, position_ids=None
                )
                inputs_embeds = inputs_embeds.transpose(0, 1).contiguous()
            inputs_embeds = self._insert_vision_features(
                input_ids,
                inputs_embeds,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )
            if already_packed:
                decoder_input = _select_tokens(inputs_embeds, cp_index)
            else:
                decoder_input = self._pack_rows(inputs_embeds, keep_mask)[0]
            # Megatron expects [seq, batch, hidden]; THD uses batch 1.
            decoder_input = decoder_input.transpose(0, 1).contiguous()
            if self.config.sequence_parallel:
                pg_collection = self._process_groups()
                tp_group = pg_collection.tp if pg_collection is not None else None
                decoder_input = scatter_to_sequence_parallel_region(decoder_input, group=tp_group)

        output = self.language_model.forward(
            input_ids=lm_input_ids,
            position_ids=lm_position_ids,
            attention_mask=None,
            decoder_input=decoder_input,
            labels=labels,
            loss_mask=loss_mask,
            runtime_gather_output=runtime_gather_output,
            packed_seq_params=packed_seq_params,
        )
        if return_loss_mask:
            return output, loss_mask
        return output

    def _insert_vision_features(
        self,
        input_ids: Tensor,
        inputs_embeds: Tensor,
        *,
        pixel_values: Optional[Tensor],
        image_grid_thw: Optional[Tensor],
        pixel_values_videos: Optional[Tensor],
        video_grid_thw: Optional[Tensor],
    ) -> Tensor:
        """Replace image and video placeholder embeddings with HF vision features."""
        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw).pooler_output
            image_embeds = torch.cat(image_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(
                pixel_values_videos, video_grid_thw
            ).pooler_output
            video_embeds = torch.cat(video_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
        return inputs_embeds

    def _pack_rows(self, tensor: Tensor, keep_mask: Tensor) -> tuple[Tensor, "PackedSeqParams"]:
        """Pack the kept tokens of dense rows into this rank's TP/CP/FP8-aligned THD stream."""
        return preprocess_packed_seqs(
            tensor,
            keep_mask,
            pg_collection=self._process_groups(),
            use_fp8_padding=self.config.fp8 in ("e4m3", "hybrid"),
        )

    def _packed_cp_index(
        self, packed_seq_params: "PackedSeqParams", input_ids: Tensor
    ) -> Optional[Tensor]:
        """Return this CP rank's token indices into a packed stream, or None without CP."""
        pg_collection = self._process_groups()
        if pg_collection is None:
            pg_collection = parallel_state.get_registered_process_groups()
        if pg_collection is not None:
            cp_group = pg_collection.cp
        else:
            with global_process_group_fallback(
                type(self).__name__, "pg_collection", deprecated_in="0.21", removed_in="0.23"
            ):
                cp_group = parallel_state.get_context_parallel_group()
        cp_size = cp_group.size()
        if cp_size == 1:
            return None
        return get_packed_seq_cp_partition_indices(
            packed_seq_params,
            total_tokens=input_ids.size(1),
            cp_size=cp_size,
            cp_rank=cp_group.rank(),
            device=input_ids.device,
            cp_group=cp_group,
        )

    # The vision tower's projection to the language model's width: the spatial-merge convolution
    # and the merger MLP. Every other vision submodule (patch embedding, blocks, post-norm) is the
    # vision model.
    VISION_PROJECTION_MODULES = ("downsample", "merger")

    def freeze(
        self, freeze_language_model: bool, freeze_vision_model: bool, freeze_vision_projection: bool
    ):
        """Freeze model modules (set requires_grad=False).

        Args:
            freeze_language_model: Freeze the language model.
            freeze_vision_model: Freeze every vision-tower submodule except the projection.
            freeze_vision_projection: Freeze the projection (``VISION_PROJECTION_MODULES``).
        """
        modules = []
        if (
            freeze_language_model
            and hasattr(self, "language_model")
            and self.language_model is not None
        ):
            modules.append(self.language_model)
        visual = getattr(self, "visual", None)
        if visual is not None:
            for name, module in visual.named_children():
                is_projection = name in self.VISION_PROJECTION_MODULES
                if (freeze_vision_projection and is_projection) or (
                    freeze_vision_model and not is_projection
                ):
                    modules.append(module)
        for module in modules:
            for param in module.parameters():
                param.requires_grad = False
