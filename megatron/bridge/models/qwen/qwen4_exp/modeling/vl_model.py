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

from types import SimpleNamespace

import torch

from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen.qwen3.modeling.rope import get_rope_index
from megatron.bridge.models.qwen.qwen3.modeling.transformer_config import get_vision_model_config
from megatron.bridge.models.qwen.qwen3.modeling.utils import (
    PatchMergerSubmodules,
    reorganize_inputs,
    split_data_cp_rank,
)
from megatron.bridge.models.qwen.qwen3.modeling.vision_model import Qwen3VLVisionModel
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import Qwen4ExpVLModelConfig
from megatron.bridge.utils.packed_seq import get_packed_seq_cp_partition_indices
from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.models.vision.vit_layer_specs import get_vit_layer_with_transformer_engine_spec
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import get_pg_rank, get_pg_size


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
        self.vision_model = Qwen3VLVisionModel(
            transformer_config=vision_config,
            transformer_layer_spec=spec,
            patch_merger_spec=PatchMergerSubmodules(
                patch_norm=TENorm, linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear
            ),
            pre_process=True,
            post_process=True,
            pg_collection=pg_collection,
        )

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

        When context parallelism is active and ``loss_mask`` is provided at the
        full (unpartitioned) sequence length, ``loss_mask`` is CP-sliced to match
        ``output`` and ``(output, loss_mask)`` is returned; otherwise ``output``
        is returned directly.
        """
        cp_group = resolve_cp_group(getattr(self.pg_collection, "cp", None), packed_seq_params)
        cp_size = get_pg_size(cp_group) if cp_group is not None else 1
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

        if cp_size <= 1:
            embeddings = self.language_model.embedding(input_ids=input_ids, position_ids=None)
            if vision_data is not None and vision_data.numel():
                vision_embeddings, _ = self.vision_model(
                    hidden_states=vision_data, grid_thw=grid_thw
                )
                if int(vision_mask.sum().item()) != vision_embeddings.shape[0]:
                    raise ValueError("Visual token count does not match the vision encoder output.")
                embeddings = embeddings.transpose(0, 1).clone()
                embeddings[vision_mask] = vision_embeddings.to(embeddings.dtype)
                embeddings = embeddings.transpose(0, 1).contiguous()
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
            return self.language_model(
                input_ids,
                position_ids,
                attention_mask,
                decoder_input=embeddings,
                labels=labels,
                packed_seq_params=packed_seq_params,
                runtime_gather_output=runtime_gather_output,
                inference_context=inference_context,
                padding_mask=padding_mask,
            )

        cp_rank = get_pg_rank(cp_group)
        full_seq_len = input_ids.size(1)
        is_packed_thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        cp_index = (
            get_packed_seq_cp_partition_indices(
                packed_seq_params,
                total_tokens=full_seq_len,
                cp_size=cp_size,
                cp_rank=cp_rank,
                device=input_ids.device,
                cp_group=cp_group,
            )
            if is_packed_thd
            else None
        )

        def _slice_cp(tensor: torch.Tensor, dim: int) -> torch.Tensor:
            if cp_index is not None:
                return tensor.index_select(dim, cp_index).contiguous()
            return split_data_cp_rank(tensor, cp_size, dim, cp_rank).contiguous()

        def _slice_cp_if_full(tensor: torch.Tensor, dim: int) -> tuple[torch.Tensor, bool]:
            if tensor.shape[dim] == full_seq_len:
                return _slice_cp(tensor, dim), True
            return tensor, False

        if position_ids is None or position_ids.ndim != 3:
            dev = input_ids.device
            position_ids, _ = get_rope_index(
                merge_size,
                config.image_token_id,
                config.video_token_id,
                config.vision_start_token_id,
                input_ids.cpu() if dev.type == "cuda" else input_ids,
                image_grid_thw=(
                    image_grid_thw.cpu()
                    if (image_grid_thw is not None and image_grid_thw.is_cuda)
                    else image_grid_thw
                ),
                video_grid_thw=(
                    video_grid_thw.cpu()
                    if (video_grid_thw is not None and video_grid_thw.is_cuda)
                    else video_grid_thw
                ),
                packed_seq_params=packed_seq_params,
            )
            if position_ids.device != dev:
                position_ids = position_ids.to(dev, non_blocking=True)

        input_ids_local = _slice_cp(input_ids, 1)
        embeddings = self.language_model.embedding(input_ids=input_ids_local, position_ids=None)
        if vision_data is not None and vision_data.numel():
            vision_embeddings, _ = self.vision_model(hidden_states=vision_data, grid_thw=grid_thw)
            vis_id_full = torch.cumsum(vision_mask.reshape(-1), dim=0) - 1
            total_vis_tokens = int(vis_id_full[-1].item()) + 1 if vis_id_full.numel() > 0 else 0
            if total_vis_tokens != vision_embeddings.shape[0]:
                raise ValueError("Visual token count does not match the vision encoder output.")
            vision_mask_local = _slice_cp(vision_mask, 1)
            vis_id_local = _slice_cp(vis_id_full.view_as(vision_mask), 1)
            local_vis_idx = vis_id_local[vision_mask_local]
            embeddings = embeddings.transpose(0, 1).clone()
            embeddings[vision_mask_local] = vision_embeddings[local_vis_idx].to(embeddings.dtype)
            embeddings = embeddings.transpose(0, 1).contiguous()

        position_ids, _ = _slice_cp_if_full(position_ids, 2)
        if labels is not None:
            labels, _ = _slice_cp_if_full(labels, 1)
        loss_mask_sliced = False
        if loss_mask is not None:
            loss_mask, loss_mask_sliced = _slice_cp_if_full(loss_mask, 1)
        if padding_mask is not None:
            padding_mask, _ = _slice_cp_if_full(padding_mask, 1)

        if config.sequence_parallel:
            embeddings = tensor_parallel.scatter_to_sequence_parallel_region(
                embeddings, group=self.pg_collection.tp
            ).contiguous()

        rotary_pos_emb = getattr(self.language_model, "rotary_pos_emb", None)
        has_thd_attr = rotary_pos_emb is not None and hasattr(rotary_pos_emb, "is_thd_format")
        prev_is_thd = rotary_pos_emb.is_thd_format if has_thd_attr else None
        if has_thd_attr:
            rotary_pos_emb.is_thd_format = True

        try:
            output = self.language_model(
                input_ids_local,
                position_ids,
                attention_mask,
                decoder_input=embeddings,
                labels=labels,
                packed_seq_params=packed_seq_params,
                runtime_gather_output=runtime_gather_output,
                inference_context=inference_context,
                padding_mask=padding_mask,
            )
        finally:
            if has_thd_attr:
                rotary_pos_emb.is_thd_format = prev_is_thd
        if loss_mask_sliced and loss_mask is not None:
            return output, loss_mask
        return output


def __getattr__(name: str) -> type:
    """Import the VL builder on first access; the builder module imports this one."""
    if name == "Qwen4ExpVLModelBuilder":
        from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_builder import Qwen4ExpVLModelBuilder

        return Qwen4ExpVLModelBuilder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
