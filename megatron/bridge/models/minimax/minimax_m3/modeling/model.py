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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/minimax_m3/modeling_minimax_m3_vl.py
# Source license: Apache-2.0.

"""MiniMax-M3 vision-language model components.

The released MiniMax-M3 checkpoint predates the native Transformers model
implementation. Keeping the small vision stack local lets the bridge support
the full published checkpoint across the supported Transformers range while
preserving its legacy parameter namespace exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Callable

import torch
import torch.nn.functional as F
from torch import nn

from megatron.bridge.utils.common import (
    hook_hf_module_setattr_for_tp_grad_sync,
    slice_batch_for_context_parallel,
)
from megatron.bridge.utils.packed_seq import get_packed_seq_cp_partition_indices
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.tensor_parallel.mappings import scatter_to_sequence_parallel_region
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.utils import get_batch_on_this_cp_rank

if TYPE_CHECKING:
    from megatron.core.models.gpt import GPTModel
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    """Read a field from either a config object or a plain dictionary."""
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _slice_token_tensors_for_context_parallel(
    input_ids: torch.Tensor | None,
    padding_mask: torch.Tensor | None,
    *,
    packed_seq_params: PackedSeqParams | None,
    pg_collection: ProcessGroupCollection,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Keep this context-parallel rank's tokens of the ``[batch, sequence]`` token tensors.

    Partitions as ``slice_batch_for_context_parallel`` does for the embeddings, labels, loss mask
    and positions: per document for packed (THD) batches, per sequence otherwise.
    """
    if input_ids is None and padding_mask is None:
        return input_ids, padding_mask
    cp_group = pg_collection.cp
    cp_size = cp_group.size()
    if cp_size <= 1:
        return input_ids, padding_mask
    if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
        reference = input_ids if input_ids is not None else padding_mask
        index = get_packed_seq_cp_partition_indices(
            packed_seq_params,
            total_tokens=reference.size(1),
            cp_size=cp_size,
            cp_rank=cp_group.rank(),
            device=reference.device,
            cp_group=cp_group,
        )
        return (
            None if input_ids is None else input_ids.index_select(1, index),
            None if padding_mask is None else padding_mask.index_select(1, index),
        )
    batch = get_batch_on_this_cp_rank(
        {"input_ids": input_ids, "padding_mask": padding_mask}, dynamic_cp=False, cp_group=cp_group
    )
    return batch["input_ids"], batch["padding_mask"]


# TODO: Replace the local vision implementation from
# MiniMaxM3VisionPatchEmbeddings through MiniMaxM3VisionTower with the native
# MiniMax-M3-VL vision model of Transformers (>= 5.12, which Megatron-LM's
# supported range includes). The replacement must normalize the released
# checkpoint's legacy ``clip_vision_model`` config, explicitly map
# ``embeddings.patch_embedding`` to ``embeddings.proj`` and
# ``encoder.layers`` to ``layers``, and keep the patch projection in FP32.
# MiniMaxM3VLModel remains Megatron-specific and is not part of this cleanup.
class MiniMaxM3VisionPatchEmbeddings(nn.Module):
    """Conv3d patch embedding used by the MiniMax-M3 vision tower."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.patch_size = int(_config_value(config, "patch_size", 14))
        self.temporal_patch_size = int(_config_value(config, "temporal_patch_size", 2))
        self.num_channels = int(_config_value(config, "num_channels", 3))
        hidden_size = int(_config_value(config, "hidden_size", 1280))
        kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.patch_embedding = nn.Conv3d(
            self.num_channels, hidden_size, kernel_size=kernel_size, stride=kernel_size, bias=False
        )

        # The released checkpoint stores this one vision tensor in FP32. Mark it
        # so the mixed-precision wrapper does not truncate it to BF16.
        self.patch_embedding.float()
        self.patch_embedding._keep_in_float32_parameter_names = ("weight",)
        mark_keep_in_fp32(self.patch_embedding.weight)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Embed flattened image/video patches."""
        pixel_values = pixel_values.reshape(
            -1, self.num_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.patch_embedding(
            pixel_values.to(dtype=self.patch_embedding.weight.dtype)
        )
        return hidden_states.reshape(-1, hidden_states.shape[1])


class MiniMaxM3Vision3DRotaryEmbedding(nn.Module):
    """Build MiniMax-M3's temporal/height/width rotary embeddings."""

    def __init__(self, head_dim: int, *, theta: float, spatial_merge_size: int) -> None:
        super().__init__()
        rope_dims = 2 * (head_dim // 2)
        self.axis_dim = 2 * ((rope_dims // 3) // 2)
        self.theta = theta
        self.spatial_merge_size = spatial_merge_size

    def forward(
        self, grid_thw: torch.Tensor, *, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cosine and sine tables in spatial-merge patch order."""
        merge_size = self.spatial_merge_size
        coordinates = []
        for temporal, height, width in grid_thw.tolist():
            if height % merge_size or width % merge_size:
                raise ValueError(
                    "MiniMax-M3 vision grid height and width must be divisible by "
                    f"spatial_merge_size={merge_size}, got {(temporal, height, width)}."
                )
            height_ids = torch.arange(height).unsqueeze(1).expand(-1, width)
            height_ids = (
                height_ids.reshape(
                    height // merge_size, merge_size, width // merge_size, merge_size
                )
                .permute(0, 2, 1, 3)
                .flatten()
            )
            width_ids = torch.arange(width).unsqueeze(0).expand(height, -1)
            width_ids = (
                width_ids.reshape(height // merge_size, merge_size, width // merge_size, merge_size)
                .permute(0, 2, 1, 3)
                .flatten()
            )
            temporal_ids = torch.arange(temporal).repeat_interleave(height * width)
            coordinates.append(
                torch.stack(
                    [temporal_ids, height_ids.repeat(temporal), width_ids.repeat(temporal)], dim=-1
                )
            )

        if not coordinates:
            raise ValueError("MiniMax-M3 vision input requires at least one image/video grid.")
        coordinates_tensor = torch.cat(coordinates).to(device=device, dtype=torch.float32)
        inv_freq = 1.0 / (
            self.theta
            ** (
                torch.arange(0, self.axis_dim, 2, dtype=torch.float32, device=device)
                / self.axis_dim
            )
        )
        frequencies = torch.cat(
            [coordinates_tensor[:, axis : axis + 1] * inv_freq for axis in range(3)], dim=-1
        )
        embeddings = torch.cat([frequencies, frequencies], dim=-1)
        return embeddings.cos().to(dtype=dtype), embeddings.sin().to(dtype=dtype)


def _rotate_half(hidden_states: torch.Tensor) -> torch.Tensor:
    first, second = hidden_states.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_vision_rope(
    query: torch.Tensor, key: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary_dim = cosine.shape[-1]
    cosine = cosine[None, :, None, :]
    sine = sine[None, :, None, :]
    query_rotary, query_pass = query[..., :rotary_dim], query[..., rotary_dim:]
    key_rotary, key_pass = key[..., :rotary_dim], key[..., rotary_dim:]
    query_rotary = query_rotary * cosine + _rotate_half(query_rotary) * sine
    key_rotary = key_rotary * cosine + _rotate_half(key_rotary) * sine
    return (
        torch.cat((query_rotary, query_pass), dim=-1),
        torch.cat((key_rotary, key_pass), dim=-1),
    )


class MiniMaxM3VisionAttention(nn.Module):
    """CLIP-style self-attention with 3D RoPE, kept within each image or video segment."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.hidden_size = int(_config_value(config, "hidden_size", 1280))
        self.num_heads = int(_config_value(config, "num_attention_heads", 16))
        if self.hidden_size % self.num_heads:
            raise ValueError(
                f"Vision hidden_size={self.hidden_size} must be divisible by "
                f"num_heads={self.num_heads}."
            )
        self.head_dim = self.hidden_size // self.num_heads
        self.dropout = float(_config_value(config, "attention_dropout", 0.0))
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        segment_lengths: Sequence[int],
    ) -> torch.Tensor:
        """Apply non-causal vision self-attention within each image or video segment.

        Args:
            hidden_states: Packed patch features of shape ``[batch, sequence, hidden]``.
            position_embeddings: Cosine and sine tables for the packed patches.
            segment_lengths: Patch count of each image or video segment, in packing order. A
                patch attends only to patches of its own segment, as in Transformers' MiniMax-M3-VL
                vision attention.
        """
        batch_size, sequence_length, _ = hidden_states.shape
        target_shape = (batch_size, sequence_length, self.num_heads, self.head_dim)
        query = self.q_proj(hidden_states).reshape(target_shape)
        key = self.k_proj(hidden_states).reshape(target_shape)
        value = self.v_proj(hidden_states).reshape(target_shape).transpose(1, 2)
        query, key = _apply_vision_rope(query, key, *position_embeddings)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        dropout = self.dropout if self.training else 0.0
        outputs = [
            F.scaled_dot_product_attention(
                segment_query,
                segment_key,
                segment_value,
                dropout_p=dropout,
                scale=self.head_dim**-0.5,
            )
            for segment_query, segment_key, segment_value in zip(
                query.split(segment_lengths, dim=2),
                key.split(segment_lengths, dim=2),
                value.split(segment_lengths, dim=2),
            )
        ]
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)
        output = output.transpose(1, 2).reshape(batch_size, sequence_length, self.hidden_size)
        return self.out_proj(output)


class MiniMaxM3VisionMLP(nn.Module):
    """GELU feed-forward block for the vision tower."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        hidden_size = int(_config_value(config, "hidden_size", 1280))
        intermediate_size = int(_config_value(config, "intermediate_size", 5120))
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the vision MLP."""
        return self.fc2(F.gelu(self.fc1(hidden_states)))


class MiniMaxM3VisionEncoderLayer(nn.Module):
    """Pre-norm MiniMax-M3 vision transformer layer."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        hidden_size = int(_config_value(config, "hidden_size", 1280))
        epsilon = float(_config_value(config, "layer_norm_eps", 1e-5))
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=epsilon)
        self.self_attn = MiniMaxM3VisionAttention(config)
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=epsilon)
        self.mlp = MiniMaxM3VisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        segment_lengths: Sequence[int],
    ) -> torch.Tensor:
        """Apply attention and MLP residual blocks."""
        hidden_states = hidden_states + self.self_attn(
            self.layer_norm1(hidden_states), position_embeddings, segment_lengths=segment_lengths
        )
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


class MiniMaxM3VisionEncoder(nn.Module):
    """Container preserving the checkpoint's ``encoder.layers`` namespace."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        num_layers = int(_config_value(config, "num_hidden_layers", 32))
        self.layers = nn.ModuleList(
            [MiniMaxM3VisionEncoderLayer(config) for _ in range(num_layers)]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        segment_lengths: Sequence[int],
    ) -> torch.Tensor:
        """Run all vision transformer layers."""
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, position_embeddings, segment_lengths=segment_lengths
            )
        return hidden_states


class MiniMaxM3VisionModel(nn.Module):
    """MiniMax-M3 Conv3d + 3D-RoPE vision encoder."""

    def __init__(self, config: Any, *, spatial_merge_size: int) -> None:
        super().__init__()
        hidden_size = int(_config_value(config, "hidden_size", 1280))
        num_heads = int(_config_value(config, "num_attention_heads", 16))
        epsilon = float(_config_value(config, "layer_norm_eps", 1e-5))
        rope_parameters = _config_value(config, "rope_parameters", {}) or {}
        rope_theta = float(
            _config_value(
                config,
                "rope_theta",
                (
                    rope_parameters.get("rope_theta", 10000.0)
                    if isinstance(rope_parameters, dict)
                    else 10000.0
                ),
            )
        )
        self.embeddings = MiniMaxM3VisionPatchEmbeddings(config)
        # Keep the checkpoint's historical typo in the module name.
        self.pre_layrnorm = nn.LayerNorm(hidden_size, eps=epsilon)
        self.encoder = MiniMaxM3VisionEncoder(config)
        self.rotary_embedding = MiniMaxM3Vision3DRotaryEmbedding(
            hidden_size // num_heads, theta=rope_theta, spatial_merge_size=spatial_merge_size
        )

    def forward(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        """Return unprojected patch features with shape ``[1, patches, hidden]``.

        Each ``image_grid_thw`` row (an image or a video segment) is its own attention segment,
        so packed images and videos never attend to one another.
        """
        hidden_states = self.embeddings(pixel_values).to(dtype=self.pre_layrnorm.weight.dtype)
        segment_lengths = image_grid_thw.prod(dim=-1).tolist()
        if sum(segment_lengths) != hidden_states.shape[0]:
            raise ValueError(
                f"MiniMax-M3 vision grids describe {sum(segment_lengths)} patches, "
                f"but pixel_values holds {hidden_states.shape[0]}."
            )
        position_embeddings = self.rotary_embedding(
            image_grid_thw, device=hidden_states.device, dtype=hidden_states.dtype
        )
        hidden_states = self.pre_layrnorm(hidden_states).unsqueeze(0)
        return self.encoder(hidden_states, position_embeddings, segment_lengths=segment_lengths)


class MiniMaxM3VisionTower(nn.Module):
    """Wrapper preserving the checkpoint's ``vision_tower.vision_model`` path."""

    def __init__(self, config: Any, *, spatial_merge_size: int) -> None:
        super().__init__()
        self.vision_model = MiniMaxM3VisionModel(config, spatial_merge_size=spatial_merge_size)

    def forward(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        """Encode image or video patches."""
        return self.vision_model(pixel_values, image_grid_thw)


class MiniMaxM3ProjectorMLP(nn.Module):
    """Biased GELU MLP with the released projector parameter names."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int, *, bias: bool) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(input_size, hidden_size, bias=bias)
        self.linear_2 = nn.Linear(hidden_size, output_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project vision features."""
        return self.linear_2(F.gelu(self.linear_1(hidden_states)))


class _MiniMaxM3CheckpointWeight(nn.Module):
    """Frozen checkpoint tensor with a conventional ``weight`` leaf."""

    def __init__(self, shape: tuple[int, ...], *, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)


class MiniMaxM3LightningIndexerState(nn.Module):
    """Checkpoint-only state for one Lightning Indexer layer.

    Megatron currently executes full causal attention instead of MiniMax-M3's
    block-sparse selection path. Keeping these tensors as frozen parameters
    makes checkpoint conversion lossless without adding trainable
    parameters or coupling the shared conversion path to the source checkpoint.
    """

    def __init__(self, config: Any) -> None:
        super().__init__()
        hidden_size = int(config.hidden_size)
        index_n_heads = int(config.index_n_heads)
        index_head_dim = int(config.index_head_dim)
        dtype = _config_value(config, "params_dtype", torch.float32) or torch.float32

        self.q_proj = _MiniMaxM3CheckpointWeight(
            (index_n_heads * index_head_dim, hidden_size), dtype=dtype
        )
        self.k_proj = _MiniMaxM3CheckpointWeight((index_head_dim, hidden_size), dtype=dtype)
        self.q_norm = _MiniMaxM3CheckpointWeight((index_head_dim,), dtype=dtype)
        self.k_norm = _MiniMaxM3CheckpointWeight((index_head_dim,), dtype=dtype)


class MiniMaxM3VLModel(MegatronModule):
    """MiniMax-M3 vision tower, projectors, and Megatron language model.

    Args:
        config: The vision-language transformer config of a builder-backed model config. It
            carries the vision config, the token IDs, the projector shape and the Lightning
            Indexer layout.
        pre_process: Whether to build the vision tower, the projectors and the embeddings.
        post_process: Whether to build the language-model output layer.
        vp_stage: Virtual pipeline stage.
        build_language_model: Builds the language model from ``pre_process``, ``post_process`` and
            ``vp_stage``. Required; ``MiniMaxM3VLModelBuilder`` passes it.
        pg_collection: Process groups the builder passes.
    """

    def __init__(
        self,
        config: Any,
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: int | None = None,
        *,
        build_language_model: Callable[..., GPTModel] | None = None,
        pg_collection: ProcessGroupCollection | None = None,
    ) -> None:
        super().__init__(config=config)
        if pg_collection is not None:
            self.pg_collection = pg_collection
        self.pre_process = pre_process
        self.post_process = post_process
        self.vp_stage = vp_stage

        if pre_process:
            if config.vision_config is None:
                raise ValueError("MiniMax-M3 VLM construction requires vision_config.")
            vision_hidden_size = int(_config_value(config.vision_config, "hidden_size", 1280))
            self.vision_tower = MiniMaxM3VisionTower(
                config.vision_config, spatial_merge_size=config.spatial_merge_size
            )
            self.multi_modal_projector = MiniMaxM3ProjectorMLP(
                vision_hidden_size,
                config.projector_hidden_size,
                config.hidden_size,
                bias=config.multimodal_projector_bias,
            )
            self.patch_merge_mlp = MiniMaxM3ProjectorMLP(
                config.hidden_size * (config.spatial_merge_size**2),
                config.projector_hidden_size,
                config.hidden_size,
                bias=config.multimodal_projector_bias,
            )
            for module in (self.vision_tower, self.multi_modal_projector, self.patch_merge_mlp):
                hook_hf_module_setattr_for_tp_grad_sync(module)

        if build_language_model is None:
            raise ValueError(
                "MiniMaxM3VLModel needs build_language_model; MiniMaxM3VLModelBuilder passes it."
            )
        self.language_model = build_language_model(
            pre_process=pre_process, post_process=post_process, vp_stage=vp_stage
        )
        sparse_layer_indices = set(config.lightning_indexer_layers)
        local_layers = getattr(getattr(self.language_model, "decoder", None), "layers", ())
        self.lightning_indexers = nn.ModuleDict()
        for layer in local_layers:
            layer_idx = int(layer.layer_number) - 1
            if layer_idx in sparse_layer_indices:
                self.lightning_indexers[str(layer_idx)] = MiniMaxM3LightningIndexerState(config)
        self.share_embeddings_and_output_weights = (
            self.language_model.share_embeddings_and_output_weights
        )
        self.shared_embedding_or_output_weight = (
            self.language_model.shared_embedding_or_output_weight
        )

    @property
    def decoder(self) -> nn.Module | None:
        """Expose the text decoder for Megatron-Core inference inspection."""
        return getattr(self.language_model, "decoder", None)

    def set_input_tensor(self, input_tensor: torch.Tensor | list[torch.Tensor]) -> None:
        """Set the pipeline input tensor on the language model."""
        self.language_model.set_input_tensor(input_tensor)

    def _project_vision(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        hidden_states = self.vision_tower(pixel_values, grid_thw).squeeze(0)
        hidden_states = self.multi_modal_projector(hidden_states)
        merge_factor = self.config.spatial_merge_size**2
        if hidden_states.shape[0] % merge_factor:
            raise ValueError(
                f"Vision patch count {hidden_states.shape[0]} must be divisible by merge factor "
                f"{merge_factor}."
            )
        hidden_states = hidden_states.reshape(hidden_states.shape[0] // merge_factor, -1)
        return self.patch_merge_mlp(hidden_states)

    def get_image_features(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Encode and project image patches into language-model tokens."""
        return self._project_vision(pixel_values, image_grid_thw)

    def get_video_features(
        self, pixel_values_videos: torch.Tensor, video_grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Encode and project video patches into language-model tokens."""
        return self._project_vision(pixel_values_videos, video_grid_thw)

    @staticmethod
    def _scatter_features(
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor | None,
        *,
        token_id: int,
        features: torch.Tensor | None,
        modality: str,
    ) -> torch.Tensor:
        if features is None:
            return inputs_embeds
        if input_ids is None:
            raise ValueError(
                f"input_ids are required when scattering MiniMax-M3 {modality} features."
            )
        mask = (input_ids == token_id).unsqueeze(-1).expand_as(inputs_embeds)
        if inputs_embeds[mask].numel() != features.numel():
            token_count = int(mask[..., 0].sum().item())
            raise ValueError(
                f"MiniMax-M3 {modality} feature count does not match placeholder tokens: "
                f"{features.shape[0]} features for {token_count} tokens."
            )
        return inputs_embeds.masked_scatter(
            mask, features.to(inputs_embeds.device, inputs_embeds.dtype)
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        inference_context: BaseInferenceContext | None = None,
        runtime_gather_output: bool | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        extra_block_kwargs: dict[str, Any] | None = None,
        *,
        inference_params: BaseInferenceContext | None = None,
        loss_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the multimodal forward path.

        The first three arguments are in ``GPTModel.forward``'s order, in which Megatron-LM's GPT
        training step and inference wrapper pass them. ``padding_mask`` (``[batch, sequence]``,
        ``True`` at padding tokens) reaches the MoE routers, as in ``GPTModel.forward``.

        Returns:
            The language model's output. With context parallelism and a ``loss_mask``, also the
            loss mask's slice for this context-parallel rank, as the Qwen3-VL and Nemotron Super
            VL models return it.
        """
        # The Transformers processor emits this metadata, but MiniMax-M3's text
        # backbone uses standard 1D RoPE and does not consume token-type IDs.
        del mm_token_type_ids

        # GPTModel reads the token IDs' batch size in static batching with local CUDA graphs or
        # flash decoding, so embeddings alone cannot run there.
        context = inference_context if inference_context is not None else inference_params
        if (
            input_ids is None
            and InferenceMode.is_active()
            and context is not None
            and (self.config.cuda_graph_impl == "local" or self.config.flash_decode)
            and context.is_static_batching()
        ):
            raise ValueError(
                "MiniMax-M3 static batching with local CUDA graphs or flash decoding needs "
                "input_ids; pass them with inputs_embeds."
            )

        if self.pre_process:
            if inputs_embeds is None:
                if input_ids is None:
                    raise ValueError("MiniMax-M3 VLM forward requires input_ids or inputs_embeds.")
                inputs_embeds = self.language_model.embedding(
                    input_ids=input_ids, position_ids=None
                )
                inputs_embeds = inputs_embeds.transpose(0, 1).contiguous()

            image_features = None
            if pixel_values is not None:
                if image_grid_thw is None:
                    raise ValueError("image_grid_thw is required with pixel_values.")
                image_features = self.get_image_features(pixel_values, image_grid_thw)
            video_features = None
            if pixel_values_videos is not None:
                if video_grid_thw is None:
                    raise ValueError("video_grid_thw is required with pixel_values_videos.")
                video_features = self.get_video_features(pixel_values_videos, video_grid_thw)

            inputs_embeds = self._scatter_features(
                inputs_embeds,
                input_ids,
                token_id=self.config.image_token_id,
                features=image_features,
                modality="image",
            )
            inputs_embeds = self._scatter_features(
                inputs_embeds,
                input_ids,
                token_id=self.config.video_token_id,
                features=video_features,
                modality="video",
            )
            inputs_embeds = inputs_embeds.transpose(0, 1).contiguous()

        # A builder passes the model its process groups; a provider carries them.
        pg_collection = getattr(self, "pg_collection", None)
        if pg_collection is None:
            pg_collection = getattr(self.config, "_pg_collection", None)
        inputs_embeds, labels, loss_mask, position_ids, attention_mask = (
            slice_batch_for_context_parallel(
                inputs_embeds=inputs_embeds,
                labels=labels,
                loss_mask=loss_mask,
                position_ids=position_ids,
                attention_mask=attention_mask,
                packed_seq_params=packed_seq_params,
                pg_collection=pg_collection,
            )
        )
        input_ids, padding_mask = _slice_token_tensors_for_context_parallel(
            input_ids,
            padding_mask,
            packed_seq_params=packed_seq_params,
            pg_collection=pg_collection,
        )
        if self.config.sequence_parallel:
            tp_group = pg_collection.tp if pg_collection is not None else None
            if inputs_embeds is not None:
                inputs_embeds = scatter_to_sequence_parallel_region(inputs_embeds, group=tp_group)
            # GPTModel scatters the padding mask only when it embeds the tokens itself.
            if padding_mask is not None:
                padding_mask = (
                    scatter_to_sequence_parallel_region(
                        padding_mask.transpose(0, 1).contiguous(), group=tp_group
                    )
                    .transpose(0, 1)
                    .contiguous()
                )

        # The merged embeddings replace the token embedding. GPTModel still reads the token IDs,
        # e.g. for their batch size in static batching with local CUDA graphs.
        output = self.language_model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=inputs_embeds,
            labels=labels,
            loss_mask=loss_mask,
            inference_context=inference_context,
            runtime_gather_output=runtime_gather_output,
            packed_seq_params=packed_seq_params,
            extra_block_kwargs=extra_block_kwargs,
            inference_params=inference_params,
            padding_mask=padding_mask,
        )
        # Only a caller whose loss mask this model split for context parallelism needs the slice
        # back. Without the split the output is a tensor, as GPT training steps expect.
        if loss_mask is not None and pg_collection is not None and pg_collection.cp.size() > 1:
            return output, loss_mask
        return output

    def freeze(
        self,
        *,
        freeze_language_model: bool,
        freeze_vision_model: bool,
        freeze_vision_projection: bool,
    ) -> None:
        """Freeze selected VLM components."""
        modules = []
        if freeze_language_model:
            modules.append(self.language_model)
        if freeze_vision_model and hasattr(self, "vision_tower"):
            modules.append(self.vision_tower)
        if freeze_vision_projection and hasattr(self, "multi_modal_projector"):
            modules.extend((self.multi_modal_projector, self.patch_merge_mlp))
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad = False


__all__ = ["MiniMaxM3LightningIndexerState", "MiniMaxM3VLModel", "MiniMaxM3VisionModel"]
