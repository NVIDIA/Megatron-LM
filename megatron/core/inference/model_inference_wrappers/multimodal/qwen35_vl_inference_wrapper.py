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

"""Dynamic-inference wrapper for Qwen3-VL / Qwen3.5-VL / Qwen3.8-VL models."""

from typing import Any, Dict, Optional

import torch

from megatron.core import tensor_parallel
from megatron.core.inference.config import MediaPromptSpec, MultimodalPromptConfig
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.utils import get_attr_wrapped_model


def _normalize_grid_thw(
    imgs_sizes: torch.Tensor,
    *,
    patch_size: int,
    temporal_patch_size: int = 2,
    num_frames: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize Qwen vision grid sizes to int64 ``[N, 3]`` ``(t, h, w)`` patch counts.

    Accepts native Qwen ``grid_thw`` tensors of shape ``[N, 3]`` directly, or
    per-frame pixel sizes ``[N, 2]`` ``(height_px, width_px)`` which are divided
    by ``patch_size``.
    """
    if imgs_sizes.ndim == 1:
        imgs_sizes = imgs_sizes.unsqueeze(0)
    if imgs_sizes.ndim != 2 or imgs_sizes.shape[-1] not in (2, 3):
        raise ValueError(
            "Qwen35VLInferenceWrapper expects imgs_sizes of shape [N, 3] (grid_thw) "
            f"or [N, 2] (height_px, width_px); got {tuple(imgs_sizes.shape)}."
        )

    if imgs_sizes.shape[-1] == 3:
        grid = imgs_sizes.to(dtype=torch.long)
    else:
        heights = imgs_sizes[:, 0].to(dtype=torch.long)
        widths = imgs_sizes[:, 1].to(dtype=torch.long)
        if bool(((heights % patch_size) != 0).any() or ((widths % patch_size) != 0).any()):
            raise ValueError(
                f"Image pixel dimensions must be divisible by patch_size={patch_size}."
            )
        h_grid = heights // patch_size
        w_grid = widths // patch_size
        if num_frames is None:
            t_grid = torch.ones_like(h_grid)
        else:
            frames = num_frames.to(device=h_grid.device, dtype=torch.long).reshape(-1)
            if frames.numel() != h_grid.numel():
                raise ValueError(
                    f"num_frames length ({frames.numel()}) must match "
                    f"imgs_sizes rows ({h_grid.numel()})."
                )
            t_grid = (frames + temporal_patch_size - 1) // temporal_patch_size
        grid = torch.stack((t_grid, h_grid, w_grid), dim=-1)

    if bool((grid <= 0).any()):
        raise ValueError(f"Vision grid dimensions must be positive; got {grid.tolist()}.")
    return grid


def _compute_mrope_positions_1d(
    tokens: torch.Tensor,
    grid_thw: torch.Tensor,
    *,
    spatial_merge_size: int,
    media_token_id: int,
    vision_start_token_id: int,
    modality: str,
) -> tuple[torch.Tensor, int]:
    """Build Qwen3-VL / Qwen3.5-VL 3D MRoPE positions ``[3, seq_len]`` and decode delta.

    Matches ``get_rope_index`` for both canonical ``<|vision_start|><|image_pad|>...``
    prompts and bare expanded ``<|image_pad|>...`` prompts.
    """
    seq_len = int(tokens.numel())
    if seq_len == 0:
        return torch.empty((3, 0), dtype=torch.long, device=tokens.device), 0

    if modality == "video":
        grid_thw = torch.repeat_interleave(grid_thw, grid_thw[:, 0], dim=0)
        grid_thw = grid_thw.clone()
        grid_thw[:, 0] = 1

    input_tokens = tokens.tolist()
    grid_rows = grid_thw.tolist()

    # Prefer canonical <|vision_start|> markers when present, matching get_rope_index.
    media_starts: list[int] = []
    for idx in range(seq_len - 1):
        if input_tokens[idx] == vision_start_token_id and input_tokens[idx + 1] == media_token_id:
            media_starts.append(idx + 1)

    if len(media_starts) != len(grid_rows):
        # Fall back to scanning contiguous runs of media_token_id.
        media_starts = []
        cursor = 0
        for t, h, w in grid_rows:
            try:
                start = input_tokens.index(media_token_id, cursor)
            except ValueError as exc:
                raise ValueError(
                    "Prompt does not contain enough media token spans for grid_thw."
                ) from exc
            span_len = (t * h * w) // (spatial_merge_size**2)
            media_starts.append(start)
            cursor = start + span_len

    llm_pos_ids_list: list[torch.Tensor] = []
    st = 0
    for start, (t, h, w) in zip(media_starts, grid_rows):
        llm_grid_t = int(t)
        llm_grid_h = int(h) // spatial_merge_size
        llm_grid_w = int(w) // spatial_merge_size
        text_len = start - st
        st_idx = int(llm_pos_ids_list[-1].max().item()) + 1 if llm_pos_ids_list else 0
        if text_len > 0:
            llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

        t_index = torch.arange(llm_grid_t).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten()
        h_index = (
            torch.arange(llm_grid_h).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
        )
        w_index = (
            torch.arange(llm_grid_w).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()
        )
        llm_pos_ids_list.append(torch.stack([t_index, h_index, w_index]) + text_len + st_idx)
        st = start + llm_grid_t * llm_grid_h * llm_grid_w

    if st < seq_len:
        st_idx = int(llm_pos_ids_list[-1].max().item()) + 1 if llm_pos_ids_list else 0
        text_len = seq_len - st
        llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

    llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, seq_len).to(device=tokens.device)
    delta = int(llm_positions.max().item()) + 1 - seq_len
    return llm_positions, delta


class Qwen35VLInferenceWrapper(GPTInferenceWrapper):
    """Dynamic-inference adapter for Qwen3-VL / Qwen3.5-VL / Qwen3.8-VL models."""

    supports_text = True
    supports_image = True
    supports_video = True
    supports_audio = False

    multimodal_prompt_config = MultimodalPromptConfig(
        image_spec=MediaPromptSpec(
            model_token="<|image_pad|>", prefix="<|vision_start|>", suffix="<|vision_end|>"
        ),
        video_spec=MediaPromptSpec(
            model_token="<|video_pad|>", prefix="<|vision_start|>", suffix="<|vision_end|>"
        ),
    )

    def _get_vlm_model(self):
        return get_attr_wrapped_model(self.model, "vision_model", return_model_obj=True)

    def get_preexpanded_media_token_id(self, modality: str) -> int:
        """Return the model's image or video token ID for already-expanded prompts."""
        model = self._get_vlm_model()
        if modality == "video":
            return int(model.video_token_id)
        if modality == "image":
            return int(model.image_token_id)
        raise ValueError(f"Unsupported modality for Qwen35VLInferenceWrapper: {modality!r}.")

    def run_one_forward_step(
        self, inference_input: Dict[str, Any], recv_buffer_seq_len: Optional[int] = None
    ) -> torch.Tensor:
        """Run one TP-only forward step."""
        if getattr(self.config, "pipeline_model_parallel_size", 1) > 1:
            raise NotImplementedError(
                "Qwen35VLInferenceWrapper supports pipeline_model_parallel_size=1 only."
            )
        return super().run_one_forward_step(inference_input, recv_buffer_seq_len)

    def _resolve_grid_thw(
        self, imgs_sizes: Optional[torch.Tensor], num_frames: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if imgs_sizes is None:
            raise ValueError("Qwen35VLInferenceWrapper requires imgs_sizes (grid_thw or [H, W]).")
        model = self._get_vlm_model()
        vision_cfg = model.vision_model.config
        return _normalize_grid_thw(
            imgs_sizes,
            patch_size=int(vision_cfg.patch_size),
            temporal_patch_size=int(vision_cfg.temporal_patch_size),
            num_frames=num_frames,
        )

    def expand_image_tokens(
        self,
        tokens,
        num_tiles=None,
        imgs_sizes=None,
        num_frames=None,
        *,
        image_token_id=None,
        tokenizer=None,
        video_frame_indices=None,
        video_fps=None,
    ):
        """Expand compact image/video placeholders according to Qwen's spatial merge grid."""
        del tokenizer, video_frame_indices, video_fps
        if num_tiles is not None:
            raise ValueError("num_tiles is not used by Qwen35VLInferenceWrapper.")

        model = self._get_vlm_model()
        media_token_id = (
            int(model.video_token_id if num_frames is not None else model.image_token_id)
            if image_token_id is None
            else int(image_token_id)
        )
        grid_thw = self._resolve_grid_thw(imgs_sizes, num_frames=num_frames)
        merge_unit = int(model.square_merge_size)
        if bool(((grid_thw[:, 1] * grid_thw[:, 2]) % merge_unit != 0).any()):
            raise ValueError(
                f"Vision grid H*W must be divisible by square_merge_size={merge_unit}."
            )
        replacement_counts = (grid_thw.prod(dim=-1) // merge_unit).tolist()

        placeholder_count = sum(
            token == media_token_id for sample_tokens in tokens for token in sample_tokens
        )
        if placeholder_count != len(replacement_counts):
            media_kind = "video" if num_frames is not None else "image"
            raise ValueError(
                f"Expected one compact placeholder per {media_kind}: "
                f"expected {len(replacement_counts)}, got {placeholder_count}."
            )

        expanded_tokens = []
        image_masks = []
        image_index = 0
        embedding_offset = 0
        for sample_tokens in tokens:
            expanded_sample = []
            mask_sample = []
            for token in sample_tokens:
                if token != media_token_id:
                    expanded_sample.append(token)
                    mask_sample.append(None)
                    continue

                replacement_count = int(replacement_counts[image_index])
                expanded_sample.extend([-1] * replacement_count)
                mask_sample.extend(range(embedding_offset, embedding_offset + replacement_count))
                image_index += 1
                embedding_offset += replacement_count

            expanded_tokens.append(expanded_sample)
            image_masks.append(mask_sample)

        return expanded_tokens, image_masks

    def compute_mrope_positions(
        self,
        tokens: torch.Tensor,
        *,
        imgs_sizes: Optional[torch.Tensor],
        num_frames: Optional[torch.Tensor] = None,
        modality: str = "image",
    ) -> tuple[torch.Tensor, int]:
        """Compute per-token 3D MRoPE positions and decode delta for one expanded prompt."""
        model = self._get_vlm_model()
        grid_thw = self._resolve_grid_thw(imgs_sizes, num_frames=num_frames)
        spatial_merge_size = int(model.vision_model.spatial_merge_size)
        media_token_id = (
            int(model.video_token_id) if modality == "video" else int(model.image_token_id)
        )
        return _compute_mrope_positions_1d(
            tokens,
            grid_thw,
            spatial_merge_size=spatial_merge_size,
            media_token_id=media_token_id,
            vision_start_token_id=int(model.vision_start_token_id),
            modality=modality,
        )

    def _forward_vision_encoder(
        self,
        images: torch.Tensor,
        num_image_tiles: Optional[torch.Tensor] = None,
        imgs_sizes: Optional[torch.Tensor] = None,
        num_frames: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode Qwen vision patches once per request (or batched across waiting requests)."""
        if num_image_tiles is not None:
            raise ValueError("num_image_tiles is not used by Qwen35VLInferenceWrapper.")

        model = self._get_vlm_model()
        grid_thw = self._resolve_grid_thw(imgs_sizes, num_frames=num_frames).to(
            device=images.device
        )
        media_kind = "video" if num_frames is not None else "image"
        with torch.cuda.nvtx.range(f"megatron.multimodal.{media_kind}_encoder"):
            vision_embeds, deepstack_features = model.vision_model(
                hidden_states=images, grid_thw=grid_thw
            )
        if deepstack_features:
            raise NotImplementedError(
                "Qwen35VLInferenceWrapper does not support DeepStack visual features."
            )
        return vision_embeds.unsqueeze(1)

    def _forward(self, inference_input: Dict[str, Any]) -> torch.Tensor:
        """Dispatch text-only/decode and image-prefill dynamic forwards."""
        return self._forward_dynamic(inference_input)

    def _forward_dynamic(self, inference_input: Dict[str, Any]) -> torch.Tensor:
        """Splice precomputed image embeddings and run the nested HybridModel with 3D MRoPE."""
        tokens = inference_input["tokens"]
        position_ids = inference_input["position_ids"]
        attention_mask = inference_input["attention_mask"]
        image_token_mask = inference_input.get("image_token_mask")
        image_embeddings = inference_input.get("image_embeddings")
        model = self._get_vlm_model()

        input_ids_text = (
            tokens if image_token_mask is None else tokens.masked_fill(image_token_mask >= 0, 0)
        )
        decoder_input = model.language_model.embedding(input_ids=input_ids_text, position_ids=None)
        combined_embeddings = decoder_input.transpose(0, 1).contiguous()

        image_positions = image_token_mask >= 0 if image_token_mask is not None else None
        if image_positions is not None and image_positions.any():
            if image_embeddings is None:
                raise ValueError("Image positions were provided without image embeddings.")
            flat_image_embeddings = image_embeddings.reshape(-1, image_embeddings.shape[-1]).to(
                dtype=combined_embeddings.dtype
            )
            image_indices = image_token_mask[image_positions].to(dtype=torch.long)
            max_index = int(image_indices.max().item())
            if max_index >= flat_image_embeddings.shape[0]:
                raise ValueError(
                    f"Image embedding index {max_index} exceeds "
                    f"{flat_image_embeddings.shape[0]} available embeddings."
                )
            combined_embeddings[image_positions] = flat_image_embeddings[image_indices]

        decoder_input = combined_embeddings.transpose(0, 1).contiguous()
        if getattr(model.language_model.config, "sequence_parallel", False):
            decoder_input = tensor_parallel.scatter_to_sequence_parallel_region(
                decoder_input, group=model.pg_collection.tp
            ).contiguous()

        mrope_position_ids = self.inference_context.current_mrope_position_ids()
        if mrope_position_ids is not None:
            position_ids = mrope_position_ids

        return model.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=decoder_input,
            labels=None,
            inference_context=self.inference_context,
            runtime_gather_output=True,
            packed_seq_params=None,
        )
