# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from typing import ClassVar, Optional

import torch

from megatron.core.inference.config import MultimodalPromptConfig


class MultimodalInferenceWrapperMixin:
    """Shared media-token behavior for multimodal inference wrappers."""

    multimodal_prompt_config: ClassVar[Optional[MultimodalPromptConfig]] = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        configured_prompt_contract = getattr(
            self.inference_context.config, "multimodal_prompt_config", None
        )
        if configured_prompt_contract is not None:
            self.multimodal_prompt_config = configured_prompt_contract

    def get_embedding_tokens_per_media_item(
        self, num_tiles=None, imgs_sizes=None, num_frames=None
    ) -> list[list[int]]:
        """Return the embedding counts per media item, one inner list per item."""
        raise NotImplementedError(
            f"{type(self).__name__} must define its embedding counts per media item."
        )

    def expand_image_tokens(
        self,
        tokens,
        media_item_embedding_counts,
        num_tiles=None,
        imgs_sizes=None,
        num_frames=None,
        *,
        image_token_id=None,
        **kwargs,
    ):
        """Expand compact media placeholders to one token per embedding.

        Returns ``(expanded_tokens, mask)``.
        """
        raise NotImplementedError(f"{type(self).__name__} must define its media token expansion.")

    def _forward_vision_encoder(
        self, images, num_image_tiles=None, imgs_sizes=None, num_frames=None
    ) -> torch.Tensor:
        """Run the vision encoder and projection, returning the media embeddings."""
        raise NotImplementedError(f"{type(self).__name__} must define its vision encoder forward.")

    def get_preexpanded_media_token_id(self, modality: str) -> int:
        """Return the model-internal marker used by already-expanded prompts."""
        raise NotImplementedError(
            f"{type(self).__name__} must define its pre-expanded {modality} token id."
        )

    def build_preexpanded_media_token_mask(
        self, prompt_tokens: torch.Tensor, modality: str
    ) -> torch.Tensor:
        """Map pre-expanded media-token positions to sequential embedding indices."""
        media_token_id = self.get_preexpanded_media_token_id(modality)
        media_positions = prompt_tokens == int(media_token_id)
        media_indices = torch.nonzero(media_positions, as_tuple=False).flatten()
        mask = torch.full_like(prompt_tokens, -1, dtype=torch.int64)
        mask[media_indices] = torch.arange(
            media_indices.numel(), dtype=torch.int64, device=prompt_tokens.device
        )
        return mask
