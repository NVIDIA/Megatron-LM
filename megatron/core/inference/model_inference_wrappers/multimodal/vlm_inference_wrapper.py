# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
import warnings
from contextlib import contextmanager
from typing import Any, Dict, Optional

import torch

from megatron.core.inference.communication_utils import (
    is_pipeline_first_stage,
    is_pipeline_last_stage,
)
from megatron.core.inference.config import MediaPromptSpec, MultimodalPromptConfig
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.inference.media_preprocessing import (
    dynamic_media_embedding_count_groups,
    dynamic_media_embedding_counts,
)
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.model_inference_wrappers.multimodal.multimodal_inference_wrapper import (  # pylint: disable=line-too-long
    MultimodalInferenceWrapperMixin,
)
from megatron.core.utils import get_attr_wrapped_model


def _embedding_sequence_parallel_shards(module, num_tokens: int) -> int:
    """Number of sequence-parallel shards to reduce-scatter a step's embeddings into, or 1.

    The language model's embedding is built without sequence-parallel scattering so media
    embeddings can be merged into the full sequence first. When the language model runs with
    sequence parallelism (and no context parallelism) each rank only consumes its own shard, so
    the vocab-parallel embedding can be reduce-scattered into it directly instead of being
    all-reduced over the full sequence and split afterwards.
    """
    # Models other than LLaVAModel may implement forward_lm_only without these attributes.
    if (
        not getattr(module, "sequence_parallel_lm", False)
        or getattr(module, "context_parallel_lm", 1) > 1
    ):
        return 1
    embedding = module.language_model.embedding
    tp_size = embedding.tp_group.size()
    if (
        tp_size == 1
        or embedding.add_position_embedding
        or embedding.num_tokentypes > 0
        or num_tokens % tp_size
    ):
        return 1
    return tp_size


@contextmanager
def _reduce_scatter_embeddings(embedding):
    """Make `embedding` reduce-scatter its output to sequence-parallel shards, as it does when
    built to scatter embeddings to sequence-parallel ranks."""
    saved = (
        embedding.reduce_scatter_embeddings,
        embedding.word_embeddings.reduce_scatter_embeddings,
    )
    embedding.reduce_scatter_embeddings = True
    embedding.word_embeddings.reduce_scatter_embeddings = True
    try:
        yield
    finally:
        embedding.reduce_scatter_embeddings, embedding.word_embeddings.reduce_scatter_embeddings = (
            saved
        )


# pylint: disable=line-too-long
class VLMInferenceWrapper(MultimodalInferenceWrapperMixin, GPTInferenceWrapper):
    """Inference wrapper for VLMs"""

    supports_text = True
    supports_image = True
    supports_video = True
    supports_audio = False
    _recv_only_vision_embeds: bool = False
    _encoder_only: bool = False

    _media_prompt_spec = MediaPromptSpec(model_token="<image>")
    multimodal_prompt_config = MultimodalPromptConfig(
        image_spec=_media_prompt_spec, video_spec=_media_prompt_spec
    )

    def __init__(self, model, inference_context=None):
        super().__init__(model, inference_context)
        self._cache_model_attributes()

    def _cache_model_attributes(self):
        self._model_module = get_attr_wrapped_model(
            self.model, "image_token_index", return_model_obj=True
        )
        model_attributes = vars(self._model_module)
        for source, target in (
            ("patch_dim", "_patch_dim"),
            ("_pixel_shuffle", "_pixel_shuffle"),
            ("_conv_merging", "_conv_merging"),
            ("_drop_vision_class_token", "_drop_vision_class_token"),
            ("dynamic_resolution", "_dynamic_resolution"),
            ("img_seq_len", "_img_embeddings_per_tile"),
        ):
            if source in model_attributes:
                setattr(self, target, model_attributes[source])
        self._class_token_len = model_attributes.get("_class_token_len", 0)
        self._temporal_patch_size = model_attributes.get("temporal_patch_dim", 1)

    def get_preexpanded_media_token_id(self, modality: str) -> int:
        """Return LLaVA's internal sentinel without exposing it as a vocabulary ID."""
        del modality
        return int(self._model_module.image_token_index)

    def prep_model_for_inference(self, prompts_tokens: Optional[torch.Tensor] = None):
        """A utility function for preparing model for inference

        The function gets called once before the auto regressive inference loop.
        It puts the model in eval mode.

        Args:
            prompts_tokens (torch.Tensor): Deprecated, will be removed in `megatron-core` 0.13
        """
        if prompts_tokens is not None:
            warnings.warn(
                "Passing `prompts_tokens` is deprecated and this argument will be ignored."
                "This parameter will be removed in `megatron-core` 0.13."
            )

        super().prep_model_for_inference()

        # For TP only model both is_pp_first_stage and _is_pp_last_stage returns True
        # set ignore_virtual=True since vpp is not used in inference
        self.model_is_pipeline_parallel = not (
            is_pipeline_first_stage(self.pp_group) and is_pipeline_last_stage(self.pp_group)
        )

        self._recv_only_vision_embeds = False
        pp_rank = self.pp_group.rank()
        # Checks if the previous stage only has a vision encoder, and that the current stage
        # has part of the LM decoder. In this case, the current stage should only receive
        # vision embeddings.
        if pp_rank > 0:
            self._recv_only_vision_embeds = False  # TODO: Implement new logic for vision embeddings

        # Checks if the current stage only has a vision encoder
        self._encoder_only = False  # TODO: Implement new logic for encoder-only stages

    def prep_inference_input(
        self,
        prompts_tokens: torch.Tensor,
        num_img_embeddings_per_tile: int,
        images: torch.Tensor,
        num_tiles: torch.Tensor,
        decoder_seq_length: int,
    ):
        """Prepares the inference input data.

        Args:
            prompts_tokens (torch.Tensor): A tensor of shape [batch_size, max_seq_len]
            num_img_embeddings_per_tile (int): The number of image embeddings per tile
            images (torch.Tensor): The image embeddings
            num_tiles (torch.Tensor): The number of tiles for each input image
            decoder_seq_length (int): The decoder sequence length
        """
        inference_input = super().prep_inference_input(prompts_tokens)

        total_num_tiles = torch.sum(num_tiles).item()
        num_img_embeddings = num_img_embeddings_per_tile * total_num_tiles

        batch_size, max_sequence_length = prompts_tokens.shape
        self.inference_context = StaticInferenceContext(
            batch_size, max_sequence_length + num_img_embeddings
        )

        inference_input["images"] = images
        inference_input["num_tiles"] = num_tiles
        inference_input["num_img_embeddings"] = num_img_embeddings
        inference_input["decoder_seq_length"] = decoder_seq_length

        return inference_input

    def get_batch_for_context_window(
        self,
        inference_input: Dict[str, Any],
        context_start_position: int,
        context_end_position: int,
    ) -> Dict[str, Any]:
        """Returns the inference data given context window

        This function gets called iteratively in a loop . Given the start and end context positions , it extracts the appropriate data.

        Args:
            inference_input (Dict[str, Any]): The inference input for the batch.
            context_start_position (int): Start of the context window. During the first inference step it is mostly 0
            context_end_position (int): End of the context window. During the last inference step it will mostly be the max generated sequence length.

        Returns:
            Dict[str, Any]: A dict of inputs that will be used by your model in the forward step
        """
        tokens = inference_input["tokens"]
        position_ids = inference_input["position_ids"]
        images = inference_input["images"]
        num_tiles = inference_input["num_tiles"]
        num_img_embeddings = inference_input["num_img_embeddings"]
        decoder_seq_length = inference_input["decoder_seq_length"]

        tokens2use = tokens[:, context_start_position:context_end_position]
        positions2use = position_ids[:, context_start_position:context_end_position]

        return {
            "tokens": tokens2use,
            "position_ids": positions2use,
            "images": images,
            "num_tiles": num_tiles,
            "num_img_embeddings": num_img_embeddings,
            "decoder_seq_length": decoder_seq_length,
        }

    # ---- Dynamic inference methods ----

    def _image_rows(self, imgs_sizes, media_item_embedding_counts, num_frames):
        """Return (num_rows, row_len, break_id, end_id) per image for row-separated layouts.

        Returns None unless the image preprocessing config sets a row break or image end token,
        in which case each dynamic-resolution image is laid out row by row (Pixtral-style).
        """
        image_config = getattr(
            getattr(getattr(self, "inference_context", None), "config", None),
            "image_preprocessing_config",
            None,
        )
        break_id = getattr(image_config, "image_break_token_id", None)
        end_id = getattr(image_config, "image_end_token_id", None)
        if break_id is None and end_id is None:
            return None
        if num_frames is not None:
            raise NotImplementedError("Image row separators are not supported for video inputs.")
        if self._pixel_shuffle:
            raise NotImplementedError("Image row separators are not supported with pixel shuffle.")
        merge = 2 if self._conv_merging else 1
        image_rows = []
        for (height, width), count in zip(imgs_sizes.tolist(), media_item_embedding_counts):
            num_rows = height // self._patch_dim // merge
            row_len = width // self._patch_dim // merge
            if num_rows * row_len != count:
                raise ValueError(
                    f"Image of {num_rows}x{row_len} merged patches does not match its {count} "
                    "embeddings; row separators need one embedding per merged patch."
                )
            image_rows.append((num_rows, row_len, break_id, end_id))
        return image_rows

    def get_embedding_tokens_per_media_item(
        self, num_tiles=None, imgs_sizes=None, num_frames=None
    ) -> list[list[int]]:
        """Return the embedding count for each image or video."""
        if imgs_sizes is None:
            return [[int(tiles) * self._img_embeddings_per_tile] for tiles in num_tiles]

        frame_embedding_counts = dynamic_media_embedding_counts(
            imgs_sizes,
            self._patch_dim,
            pixel_shuffle=self._pixel_shuffle,
            spatial_merge_size=2 if self._conv_merging else 1,
        )
        if not self._drop_vision_class_token:
            class_token_len = int(self._class_token_len)
            if self._pixel_shuffle and class_token_len > 0:
                raise ValueError(
                    "Dynamic-resolution pixel shuffle requires dropping " "vision class tokens."
                )
            frame_embedding_counts = [count + class_token_len for count in frame_embedding_counts]
        media_embedding_count_groups = dynamic_media_embedding_count_groups(
            frame_embedding_counts,
            num_frames=num_frames,
            temporal_patch_size=self._temporal_patch_size,
        )
        return [[sum(counts)] for counts in media_embedding_count_groups]

    def expand_image_tokens(
        self,
        tokens,
        media_item_embedding_counts,
        num_tiles=None,
        imgs_sizes=None,
        num_frames=None,
        *,
        image_token_id=None,
    ):
        """Expand image tokens to multiple pad tokens.

        Supports two modes:
        - Static resolution (num_tiles provided): each <image> is replaced with
          tiles_for_that_image * img_embeddings_per_tile padding values.
        - Dynamic resolution (imgs_sizes provided): each <image> is replaced with
          (H/patch_dim * W/patch_dim) / 4 (if pixel_shuffle) padding values per image.

        Args:
            tokens (List[List[int]]): List of token sequences, one per sample.
            num_tiles (torch.Tensor): Number of tiles per image (static resolution).
            imgs_sizes (torch.Tensor): Per-image sizes [N, 2] with [H, W] (dynamic resolution).

        Returns:
            expanded_tokens (List[List[int]]): Tokens with image tokens expanded to -1 pad values.
            mask (List[List[int or None]]): Mask indicating image embedding indices for each
                position, None for non-image positions.
        """
        module = self._model_module
        image_token_index = (
            module.image_token_index if image_token_id is None else int(image_token_id)
        )

        pad_value = -1
        batch_size = len(tokens)
        img_embeddings_per_tile = 0  # set below in the static-resolution branch

        # Reject dynamic-resolution requests when the model does not expose
        # the required attributes; falling through to the static path would
        # silently miscount tokens.
        if imgs_sizes is not None and not self._dynamic_resolution:
            raise NotImplementedError(
                "Dynamic-resolution image expansion requires LLaVAModel "
                "with dynamic_resolution enabled and patch_dim/_class_token_len "
                "available. Use num_tiles for static-resolution inputs."
            )

        # Compute per-image embedding counts
        if imgs_sizes is not None and self._dynamic_resolution:
            placeholder_count = sum(
                token == image_token_index for sample_tokens in tokens for token in sample_tokens
            )
            media_kind = "video" if num_frames is not None else "image"
            if placeholder_count != len(media_item_embedding_counts):
                raise ValueError(
                    f"Expected one compact placeholder per {media_kind}: "
                    f"expected {len(media_item_embedding_counts)}, got {placeholder_count}."
                )
        else:
            # Static resolution: fixed embeddings per tile
            img_embeddings_per_tile = self._img_embeddings_per_tile

        # Count images per sample
        num_images_per_sample = []
        for sample_tokens in tokens:
            num_images_per_sample.append(
                sum(1 for token in sample_tokens if token == image_token_index)
            )

        expanded_tokens_list = []
        mask_list = []

        if imgs_sizes is not None and self._dynamic_resolution:
            # Dynamic resolution path
            image_rows = self._image_rows(
                imgs_sizes, [counts[0] for counts in media_item_embedding_counts], num_frames
            )
            image_global_idx = 0
            for batch_idx in range(batch_size):
                sample_tokens = tokens[batch_idx]
                expanded_sample = []
                mask_sample = []
                image_embedding_offset = sum(
                    counts[0] for counts in media_item_embedding_counts[:image_global_idx]
                )

                for token in sample_tokens:
                    if token == image_token_index and image_global_idx < len(
                        media_item_embedding_counts
                    ):
                        tokens_for_image = media_item_embedding_counts[image_global_idx][0]
                        if image_rows is None:
                            expanded_sample.extend([pad_value] * tokens_for_image)
                            start_idx = image_embedding_offset
                            end_idx = start_idx + tokens_for_image
                            mask_sample.extend(list(range(start_idx, end_idx)))
                        else:
                            # Row-major image tokens, each row followed by its separator token.
                            num_rows, row_len, break_id, end_id = image_rows[image_global_idx]
                            for row in range(num_rows):
                                start_idx = image_embedding_offset + row * row_len
                                expanded_sample.extend([pad_value] * row_len)
                                mask_sample.extend(range(start_idx, start_idx + row_len))
                                separator = break_id if row < num_rows - 1 else end_id
                                if separator is not None:
                                    expanded_sample.append(separator)
                                    mask_sample.append(None)

                        image_embedding_offset += tokens_for_image
                        image_global_idx += 1
                    else:
                        expanded_sample.append(token)
                        mask_sample.append(None)

                expanded_tokens_list.append(expanded_sample)
                mask_list.append(mask_sample)
        else:
            # Static resolution path (original logic)
            num_tiles_per_sample = num_tiles.split(num_images_per_sample, dim=0)

            for batch_idx in range(batch_size):
                sample_tokens = tokens[batch_idx]
                sample_num_tiles = (
                    num_tiles_per_sample[batch_idx]
                    if len(num_tiles_per_sample[batch_idx]) > 0
                    else torch.tensor([])
                )

                expanded_sample = []
                mask_sample = []

                image_idx = 0
                image_embedding_offset = (
                    sum(num_tiles_per_sample[i].sum().item() for i in range(batch_idx))
                    * img_embeddings_per_tile
                )

                for token in sample_tokens:
                    if token == image_token_index:
                        if image_idx < len(sample_num_tiles):
                            tiles_for_image = sample_num_tiles[image_idx].item()
                            tokens_for_image = tiles_for_image * img_embeddings_per_tile

                            expanded_sample.extend([pad_value] * tokens_for_image)

                            start_idx = image_embedding_offset
                            end_idx = start_idx + tokens_for_image
                            mask_sample.extend(list(range(start_idx, end_idx)))

                            image_embedding_offset += tokens_for_image
                            image_idx += 1
                        else:
                            expanded_sample.append(token)
                            mask_sample.append(None)
                    else:
                        expanded_sample.append(token)
                        mask_sample.append(None)

                expanded_tokens_list.append(expanded_sample)
                mask_list.append(mask_sample)

        return expanded_tokens_list, mask_list

    def _forward_vision_encoder(
        self, images, num_image_tiles=None, imgs_sizes=None, num_frames=None
    ) -> torch.Tensor:
        """Run the vision encoder only, returning image embeddings.

        Temporarily disables the decoder so that the LLaVA forward only runs
        the vision encoder + projection.

        Args:
            images (torch.Tensor): Input images [num_tiles, C, H, W] or [1, total_patches, patch_features].
            num_image_tiles (torch.Tensor): Number of tiles per image (static resolution).
            imgs_sizes (torch.Tensor): Per-image sizes [N, 2] with [H, W] (dynamic resolution).

        Returns:
            torch.Tensor: Image embeddings [img_seq_len, num_tiles, hidden].
        """
        from megatron.core.packed_seq_params import PackedSeqParams

        module = self._model_module
        target_dtype = module.vision_model.config.params_dtype
        if images.dtype != target_dtype:
            images = images.to(dtype=target_dtype)

        # Reject dynamic-resolution requests when the model does not expose
        # the required attributes (see expand_image_tokens for context).
        if imgs_sizes is not None and not self._dynamic_resolution:
            raise NotImplementedError(
                "Dynamic-resolution vision-encoder forward requires LLaVAModel "
                "with dynamic_resolution enabled and patch_dim available. "
                "Use num_tiles for static-resolution inputs."
            )

        # Build vision_packed_seq_params for dynamic resolution
        vision_packed_seq_params = None
        if imgs_sizes is not None and self._dynamic_resolution:
            seq_lens = torch.prod(imgs_sizes // self._patch_dim, dim=-1)
            cu_seqlens = torch.cat(
                [
                    torch.zeros(1, dtype=torch.int32, device=imgs_sizes.device),
                    torch.cumsum(seq_lens, dim=0).to(torch.int32),
                ]
            )
            max_seqlen = int(seq_lens.max().item())
            vision_packed_seq_params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_kv=max_seqlen,
            )

        old_add_decoder = module.add_decoder
        module.add_decoder = False
        media_kind = "video" if num_frames is not None else "image"
        empty_input_ids = torch.empty((1, 0), dtype=torch.long, device=images.device)
        try:
            with torch.cuda.nvtx.range(f"megatron.multimodal.{media_kind}_encoder"):
                output = self.model(
                    images,
                    empty_input_ids,
                    position_ids=None,
                    attention_mask=None,
                    inference_context=self.inference_context,
                    num_image_tiles=num_image_tiles,
                    runtime_gather_output=True,
                    imgs_sizes=imgs_sizes,
                    vision_packed_seq_params=vision_packed_seq_params,
                    num_frames=num_frames,
                )
        finally:
            module.add_decoder = old_add_decoder

        if isinstance(output, tuple):
            image_embeddings, _ = output
        else:
            image_embeddings = output
        return image_embeddings

    def _forward_dynamic(self, inference_input: Dict[str, Any]) -> torch.Tensor:
        """Forward for dynamic inference with pre-computed image embeddings.

        On PP first stage: embeds text tokens (replacing -1 padding with 0 for
        embedding lookup), gets language embeddings, scatters pre-computed image
        embeddings at mask positions, calls forward_lm_only. On non-first PP stages:
        passes None embeddings.

        Args:
            inference_input (Dict[str, Any]): Must contain 'tokens', 'position_ids',
                'image_token_mask', 'image_embeddings', and optionally 'attention_mask'.

        Returns:
            torch.Tensor: Language model output logits.
        """
        tokens = inference_input["tokens"]
        position_ids = inference_input["position_ids"]
        image_token_mask = inference_input.get("image_token_mask", None)
        attention_mask = inference_input.get("attention_mask", None)
        image_embeddings = inference_input.get("image_embeddings", None)

        module = self._model_module

        if is_pipeline_first_stage(self.pp_group) or self._recv_only_vision_embeds:
            # Media positions may contain either compact-path padding or the
            # model's pre-expanded sentinel (for example, -200). The mask is
            # authoritative for both representations.
            input_ids_text = tokens.clone()
            if image_token_mask is not None:
                input_ids_text[image_token_mask >= 0] = 0
            else:
                input_ids_text[input_ids_text == -1] = 0

            num_shards = _embedding_sequence_parallel_shards(module, tokens.shape[1])
            if num_shards > 1:
                # This rank's sequence-parallel shard, [seq_len / tp, b, h_language], already in
                # the language model's input layout. The [b, seq_len / tp, h] view lets media
                # embeddings be merged in place below.
                embedding = module.language_model.embedding
                with _reduce_scatter_embeddings(embedding):
                    sharded_embeddings = embedding(
                        input_ids=input_ids_text, position_ids=position_ids
                    )
                final_embedding = sharded_embeddings.transpose(0, 1)
                if image_token_mask is not None:
                    shard_len = sharded_embeddings.shape[0]
                    shard_start = shard_len * embedding.tp_group.rank()
                    image_token_mask = image_token_mask[:, shard_start : shard_start + shard_len]
            else:
                sharded_embeddings = None
                # Get language embeddings: [seq_len, b, h_language]
                language_embeddings = module.language_model.embedding(
                    input_ids=input_ids_text, position_ids=position_ids
                )

                # Transpose to [b, seq_len, h_language]
                language_embeddings = language_embeddings.transpose(1, 0).contiguous()
                final_embedding = language_embeddings.clone()

            embed_dim = final_embedding.shape[-1]

            # Inject vision embeddings into the decoder input.
            if image_token_mask is not None and image_embeddings is not None:
                image_positions = image_token_mask >= 0

                if image_positions.any():
                    image_indices = image_token_mask[image_positions]

                    # Reshape image embeddings to [total_image_tokens, embed_dim]
                    image_embeddings_flat = image_embeddings.permute(1, 0, 2).reshape(-1, embed_dim)

                    image_embeddings_flat = image_embeddings_flat.to(dtype=final_embedding.dtype)

                    # Guard against count disagreement between expand_image_tokens
                    # (which drove image_token_mask indices) and
                    # _forward_vision_encoder (which produced image_embeddings).
                    # Class-token handling or pixel-shuffle rounding differing
                    # between the two would otherwise silently index out of bounds.
                    # Raise instead of asserting so ``python -O`` doesn't strip
                    # the check and turn a mismatch into out-of-bounds indexing.
                    if image_indices.numel() > 0:
                        max_idx = int(image_indices.max().item())
                        if max_idx >= image_embeddings_flat.shape[0]:
                            raise RuntimeError(
                                f"image_indices max ({max_idx}) exceeds "
                                f"image_embeddings_flat size "
                                f"({image_embeddings_flat.shape[0]}); "
                                f"expand_image_tokens count disagrees with "
                                f"_forward_vision_encoder output"
                            )

                    final_embedding[image_positions] = image_embeddings_flat[image_indices]

            # LLaVAModel.forward_lm_only handles the batch->sequence transpose
            # (and SP/CP sharding when configured) unless the shard was built above.
            if sharded_embeddings is not None:
                final_embedding = sharded_embeddings
        else:
            final_embedding = None
            sharded_embeddings = None

        # Fall through to a clear error rather than an AttributeError if the
        # wrapped model doesn't implement forward_lm_only. LLaVAModel does
        # (added in this PR); other model classes need their own implementation
        # to be usable on the dynamic decode path.
        if not hasattr(module, "forward_lm_only"):
            raise NotImplementedError(
                "Decode-phase forward for this model requires "
                "`forward_lm_only`, which is implemented on LLaVAModel but not "
                "on this model class. Implement `forward_lm_only` on the "
                "wrapped model to enable dynamic-batching decode."
            )

        sharded_kwargs = (
            {"sequence_parallel_sharded": True} if sharded_embeddings is not None else {}
        )
        output = module.forward_lm_only(
            combined_embeddings=final_embedding,
            attention_mask=attention_mask,
            labels=None,
            inference_context=self.inference_context,
            runtime_gather_output=True,
            **sharded_kwargs,
        )

        return output

    # ---- Static inference path ----

    def _forward(self, inference_input: Dict[str, Any]):
        """Runs a forward pass of the model.

        Dispatches to one of three paths:
        1. Dynamic VLM path: 'image_token_mask' key is present.
        2. Static VLM path: 'images' key is present (LLaVA forward).
        3. Pure-text/decode path: neither key present — embeds tokens directly
           and calls LLaVAModel.forward_lm_only without media preprocessing.

        Args:
            inference_input(Dict[str, Any]): The input data.

        Returns:
            The model output logits.
        """
        # Dynamic prefill and media-free decode both use the LM-only path.
        # Keep the legacy static path below only for callers that pass raw
        # images for LLaVAModel.forward to encode.
        if "image_token_mask" in inference_input or "images" not in inference_input:
            return self._forward_dynamic(inference_input)

        # VLM path: standard LLaVA forward
        images = inference_input["images"]
        tokens = inference_input["tokens"]
        position_ids = inference_input["position_ids"]
        num_image_tiles = inference_input["num_tiles"]

        output = self.model(
            images,
            tokens,
            position_ids=position_ids,
            attention_mask=None,
            inference_context=self.inference_context,
            num_image_tiles=num_image_tiles,
            runtime_gather_output=True,
        )
        if isinstance(output, tuple):
            logits, _ = output
        else:
            logits = output
        return logits

    def run_one_forward_step(self, inference_input: Dict[str, Any]) -> torch.Tensor:
        """The forward pass of the model for inference

        Args:
            inference_input (Dict[str, Any]): A dict containing the inputs for the VLM model

        Returns:
            torch.Tensor: The output logits of shape [batch_size, seq_len, padded_vocab_size].
            The logits are returned only in the last pipeline stage for PP models.
        """
        tokens = inference_input["tokens"]

        # Dynamic path: image_token_mask present, no decoder_seq_length
        if "image_token_mask" in inference_input:
            num_tokens = tokens.size(1)
            recv_buffer_seq_len = num_tokens

            if self._recv_only_vision_embeds or self._encoder_only:
                raise NotImplementedError(
                    "Dynamic VLM inference does not yet support split "
                    "encoder/decoder pipeline stages "
                    "(_recv_only_vision_embeds / _encoder_only). PP is not "
                    "supported."
                )
            output = super().run_one_forward_step(
                inference_input, recv_buffer_seq_len=recv_buffer_seq_len
            )
            return output

        # Pure text path: no VLM keys, use base GPT forward
        if "images" not in inference_input:
            return super().run_one_forward_step(inference_input)

        # Static VLM path
        module = self._model_module
        num_image_tokens = (tokens == module.image_token_index).sum().item()
        num_img_embeddings = inference_input["num_img_embeddings"]
        decoder_seq_length = inference_input["decoder_seq_length"]
        num_tokens = tokens.size(1)
        recv_buffer_seq_len = None
        if num_image_tokens > 0:
            # When there are image tokens and this stage only receives vision embeddings,
            # adjust the recv buffer seq length to match the image embeddings sequence length.
            # If there are image tokens and this stage receives full embeddings, make sure we
            # compensate for expansion of image tokens.
            # Note that this will set a recv_buffer_seq_len for the encoder stage,
            # this length is irrelevant since that recv buffer is never allocated.
            if self._recv_only_vision_embeds:
                recv_buffer_seq_len = num_img_embeddings
            else:
                recv_buffer_seq_len = min(
                    num_img_embeddings + num_tokens - num_image_tokens, decoder_seq_length
                )
        elif self._recv_only_vision_embeds:
            # If this stage only receives vision embeddings and there are no image tokens
            # we won't run the encoder and therefore shouldn't try to recv.
            recv_buffer_seq_len = 0

        # If the pipeline stage only has a vision encoder, then it only needs to
        # run when there are image tokens
        if not (self._encoder_only and num_image_tokens == 0):
            output = super().run_one_forward_step(
                inference_input, recv_buffer_seq_len=recv_buffer_seq_len
            )
        else:
            output = None
        logits = output

        # On the first inference iteration, we compute image tokens.
        # On every PP stage(although inference params should only matter for decoder),
        # update the sequence length offset by the number of image tokens.
        if num_tokens > 1 and num_image_tokens > 0:
            if "image_tokens_count" not in self.inference_context.key_value_memory_dict:
                self.inference_context.key_value_memory_dict["image_tokens_count"] = (
                    num_img_embeddings
                )

            if num_img_embeddings + num_tokens - num_image_tokens > decoder_seq_length:
                self.inference_context.sequence_len_offset += decoder_seq_length - num_tokens
            else:
                self.inference_context.sequence_len_offset += (
                    self.inference_context.key_value_memory_dict["image_tokens_count"]
                    - num_image_tokens
                )

        return logits
