# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from megatron.core.inference.inference_request import (
    OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD,
    PREFIX_EOS_TOKEN_ID_FIELD,
    PREFIX_EXPANDED_TOKEN_COUNT_FIELD,
    PREFIX_MEDIA_COUNT_FIELD,
    PREFIX_TEMPLATE_TOKEN_IDS_FIELD,
    DynamicVLMInferenceRequest,
    compute_media_hash_keychain,
    packed_media_patch_counts,
    packed_media_patch_dim,
    salt_media_keychain_with_properties,
    split_packed_media_items,
)
from megatron.core.inference.media_preprocessing import resolve_media_token_id
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.utils import internal_api, nvtx_range_pop, nvtx_range_push

from .requests import _weight_scoped_salt

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_MULTIMODAL_STITCHING_FIELDS = {
    PREFIX_EXPANDED_TOKEN_COUNT_FIELD: (
        "a nonnegative integer counting the exact, already-expanded previous-turn tokens "
        "at the start of the prompt"
    ),
    PREFIX_MEDIA_COUNT_FIELD: (
        "a nonnegative integer counting logical image/video items in the previous prefix"
    ),
}


def _take_expanded_prefix_stitching_metadata(offload_params):
    """Remove and return engine-private expanded-prefix stitching metadata."""
    if not isinstance(offload_params, dict):
        return None, offload_params

    required_fields = set(_MULTIMODAL_STITCHING_FIELDS)
    suffix_only = offload_params.get(OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD, False)
    if type(suffix_only) is not bool:
        raise ValueError(
            f"Invalid multimodal stitching field {OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD!r}: "
            "expected a boolean."
        )
    if not suffix_only and required_fields.isdisjoint(offload_params):
        if OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD not in offload_params:
            return None, offload_params
        remaining = offload_params.copy()
        remaining.pop(OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD)
        return None, remaining or None

    missing_fields = required_fields.difference(offload_params)
    if missing_fields:
        missing = "; ".join(
            f"{field!r}: {_MULTIMODAL_STITCHING_FIELDS[field]}" for field in sorted(missing_fields)
        )
        raise ValueError(
            "Incomplete multimodal expanded-prefix stitching metadata. "
            f"Missing {missing}. A RequestPromptPreparer must be configured and return the "
            "stitched prompt with its expanded prefix token count."
        )

    for field in required_fields:
        value = offload_params[field]
        if type(value) is not int or value < 0:
            raise ValueError(
                f"Invalid multimodal stitching field {field!r}: "
                f"expected {_MULTIMODAL_STITCHING_FIELDS[field]}."
            )

    metadata: Dict[str, Any] = {field: offload_params[field] for field in required_fields}
    if OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD in offload_params:
        metadata[OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD] = suffix_only
    consumed_fields = required_fields | {
        OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD,
        PREFIX_TEMPLATE_TOKEN_IDS_FIELD,
        PREFIX_EOS_TOKEN_ID_FIELD,
    }
    remaining = {key: value for key, value in offload_params.items() if key not in consumed_fields}
    return metadata, remaining or None


def _prepend_expanded_multimodal_prefix(
    prefix_tokens, suffix_tokens, suffix_mask, inference_wrapper, modality
):
    """Prepend exact prior model tokens to an expanded current-turn suffix."""
    prefix_mask = inference_wrapper.build_preexpanded_media_token_mask(prefix_tokens, modality)

    # Offset suffix mask positions so we inject the suffix embeddings correctly.
    # For example: [ -1 0 1 2 -1 ] is the prefix mask, then the suffix mask
    # needs to at least start at 3, or else the first prefix embedding will be
    # used for the first suffix embedding.
    prefix_embedding_count = int((prefix_mask >= 0).sum().item())
    suffix_mask = suffix_mask.clone()
    suffix_media_positions = suffix_mask >= 0
    suffix_mask[suffix_media_positions] += prefix_embedding_count

    return torch.cat((prefix_tokens, suffix_tokens)), torch.cat((prefix_mask, suffix_mask))


def _media_counts(name: str, tensor: Tensor, total: int) -> List[int]:
    """Validate a partition before using its counts as slice offsets."""
    dtype = tensor.dtype
    if tensor.ndim != 1 or dtype.is_floating_point or dtype == torch.bool:
        raise ValueError(
            f"Expected 1D integer {name}, got shape={tuple(tensor.shape)}, dtype={dtype}."
        )
    counts = tensor.tolist()
    minimum = 1 if name == "num_frames" else 0
    if any(count < minimum for count in counts):
        expected = "positive" if minimum else "non-negative"
        raise ValueError(f"Expected {expected} {name}, got {counts}.")
    if sum(counts) != total:
        raise ValueError(f"{name} {counts} do not partition {total} rows.")
    return counts


def _slice_suffix_media_metadata(
    prefix_media_count,
    *,
    media_item_embedding_counts,
    num_tiles,
    imgs_sizes,
    num_frames,
    video_frame_indices,
    video_fps,
    frame_counts=None,
):
    """Select metadata for media items following the expanded prefix."""
    if not isinstance(prefix_media_count, int) or prefix_media_count < 0:
        raise ValueError("Expanded-prefix stitching requires a nonnegative prefix media count.")

    # Retrieve the total media count and offset into the media data.
    if num_frames is not None:
        # Number of frame groups (such as videos or tubelets).
        if frame_counts is None:
            frame_counts = _media_counts("num_frames", num_frames, len(imgs_sizes))
        total_media_count = len(frame_counts)
        prefix_media_offset = sum(frame_counts[:prefix_media_count])
    elif imgs_sizes is not None:
        # Number of frames.
        total_media_count = len(imgs_sizes)
        prefix_media_offset = prefix_media_count
    elif num_tiles is not None:
        # Number of tiles.
        total_media_count = len(num_tiles)
        prefix_media_offset = 0
    else:
        total_media_count = 0
        prefix_media_offset = 0

    if prefix_media_count > total_media_count:
        raise ValueError(
            "Expanded-prefix stitching prefix media count exceeds the request media count: "
            f"prefix={prefix_media_count}, total={total_media_count}."
        )

    return {
        "prefix_media_offset": prefix_media_offset,
        "suffix_media_count": total_media_count - prefix_media_count,
        "media_item_embedding_counts": media_item_embedding_counts[prefix_media_count:],
        "num_tiles": (num_tiles[prefix_media_count:] if num_tiles is not None else None),
        "imgs_sizes": (imgs_sizes[prefix_media_offset:] if imgs_sizes is not None else None),
        "num_frames": (num_frames[prefix_media_count:] if num_frames is not None else None),
        "video_frame_indices": (
            video_frame_indices[prefix_media_count:] if video_frame_indices is not None else None
        ),
        "video_fps": (video_fps[prefix_media_count:] if video_fps is not None else None),
    }


def _suffix_media_tensors(
    *,
    prefix_media_count: int,
    imgs: Tensor,
    imgs_sizes: Optional[Tensor],
    num_frames: Optional[Tensor],
    num_tiles: Optional[Tensor],
    packed_layout: Tuple[int, List[int]],
    suffix_metadata: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Tensor]], Dict[str, Tensor]]:
    """Keep prefix geometry and a view of just the suffix pixels for offload."""
    dim, counts = packed_layout
    if imgs_sizes is None:
        rows = prefix_media_count
        geometry = {"num_tiles": num_tiles[:rows]}
    else:
        rows = suffix_metadata["prefix_media_offset"]
        geometry = {"imgs_sizes": imgs_sizes[:rows]}
        if num_frames is not None:
            geometry["num_frames"] = num_frames[:prefix_media_count]

    if suffix_metadata["suffix_media_count"] == 0:
        return None, geometry
    offset = sum(counts[:rows])
    suffix = {name: suffix_metadata[name] for name in geometry}
    suffix["imgs"] = imgs.narrow(dim, offset, imgs.size(dim) - offset)
    return suffix, geometry


@dataclass(frozen=True)
class _VisionCacheEntry:
    """Projected embedding and the preprocessed media needed to reuse it."""

    embedding: Tensor
    modality: str
    imgs: Tensor
    num_tiles: Optional[Tensor]
    num_img_embeddings_per_tile: int
    imgs_sizes: Optional[Tensor]
    num_frames: Optional[Tensor]
    video_frame_indices: Optional[List[List[int]]] = None
    video_fps: Optional[List[float]] = None


@internal_api
class MultimodalRequestMixin:
    """VLM request preparation and vision-embedding caching for `DynamicInferenceEngine`."""

    @staticmethod
    def _tensor_nbytes(tensor: Tensor) -> int:
        return tensor.untyped_storage().nbytes()

    def _vision_cache_entry_nbytes(self, entry: _VisionCacheEntry) -> int:
        total_bytes = 0
        seen_storages = set()
        for tensor in (
            entry.embedding,
            entry.imgs,
            entry.num_tiles,
            entry.imgs_sizes,
            entry.num_frames,
        ):
            if tensor is None or not tensor.is_cuda:
                continue
            storage = tensor.untyped_storage()
            storage_key = (tensor.device, storage.data_ptr())
            if storage_key in seen_storages:
                continue
            seen_storages.add(storage_key)
            total_bytes += self._tensor_nbytes(tensor)
        return total_bytes

    def clear_vision_embedding_cache(self) -> None:
        """Release all projected embeddings and reusable media retained by this engine."""
        self._vision_embedding_cache.clear()
        self._vision_embedding_cache_bytes = 0

    def _invalidate_vision_state(self, *, ignore_allow_stale: bool = False) -> None:
        """Mark cached and request-local projected media as weight-stale."""
        if not ignore_allow_stale and getattr(self, "allow_stale_multimodal_embeddings", False):
            return
        self.clear_vision_embedding_cache()
        for entry in self.requests.values():
            request = entry.record[-1]
            if isinstance(request, DynamicVLMInferenceRequest):
                request.image_embeddings = None

    def _refresh_vlm_request_data(self, request: DynamicVLMInferenceRequest) -> None:
        """Rebuild missing media state for a known-multimodal request."""
        if request.image_embeddings is not None and request.image_token_mask is not None:
            return
        if (
            request.deferred_image_embedding_count is not None
            and request.request_id in self.waiting_request_ids
        ):
            # Still waiting with its encode deferred: the next _encode_waiting_images pass
            # encodes it together with the other waiting requests.
            self._has_deferred_image_encodes = True
            return
        if request.imgs is None:
            raise RuntimeError(
                f"Cannot refresh vision state for request {request.request_id}: raw media "
                "tensors were not retained."
            )

        # Move request tensors to local device for multimodal embedding recomputation.
        # Prompt token tensors are persistently stored on the inference device.
        device = request.prompt_tokens.device
        imgs = request.imgs.to(device=device)
        num_tiles = request.num_tiles.to(device=device) if request.num_tiles is not None else None
        imgs_sizes = (
            request.imgs_sizes.to(device=device) if request.imgs_sizes is not None else None
        )
        num_frames = (
            request.num_frames.to(device=device) if request.num_frames is not None else None
        )

        # Re-construct the input mask that provides multimodal embedding injection guidelines
        # for the inference wrapper decoder inputs.
        wrapper = self.controller.inference_wrapped_model
        modality = "video" if num_frames is not None else "image"
        if request.image_token_mask is not None:
            # If a request is checkpointed, retrieve the previous mask,
            # which can be composed of multiple turns.
            mask = request.image_token_mask.to(device=request.prompt_tokens.device)
            generated_suffix_length = len(request.prompt_tokens) - len(mask)
            if generated_suffix_length < 0:
                raise RuntimeError(
                    f"Preserved media mask for request {request.request_id} is longer than "
                    "its checkpointed prompt."
                )
            if generated_suffix_length > 0:
                # Mask out the previously generated tokens as invalid for media embeddings.
                # This will extend our checkpointed mask for future turns as well.
                mask = torch.cat(
                    (
                        mask,
                        torch.full(
                            (generated_suffix_length,), -1, dtype=mask.dtype, device=mask.device
                        ),
                    )
                )
        elif request.media_tokens_preexpanded:
            # Non-checkpointed pre-expanded input prompt. Build a new mask.
            mask = wrapper.build_preexpanded_media_token_mask(request.prompt_tokens, modality)
        else:
            raise RuntimeError(
                f"Cannot refresh vision state for request {request.request_id}: the media "
                "token mask was not retained."
            )

        encoder_kwargs = {"num_image_tiles": num_tiles, "imgs_sizes": imgs_sizes}
        if num_frames is not None:
            encoder_kwargs["num_frames"] = num_frames
        with torch.inference_mode():
            embeddings = wrapper._forward_vision_encoder(imgs, **encoder_kwargs)

        self._register_image_embeddings(
            request,
            embeddings,
            mask,
            expected_count=int((mask >= 0).sum().item()),
            modality=modality,
            imgs=imgs,
            num_tiles=num_tiles,
            imgs_sizes=imgs_sizes,
            num_frames=num_frames,
            error_subject=f"Refreshed request {request.request_id}",
        )

    @staticmethod
    def _can_defer_image_encode(
        *,
        imgs: Tensor,
        num_tiles: Optional[Tensor],
        imgs_sizes: Optional[Tensor],
        num_frames: Optional[Tensor],
    ) -> bool:
        """Whether a request's image encode can wait until prefill scheduling.

        Only dynamic-resolution images with a concatenable patch layout (``[P, F]`` or
        ``[1, P, F]``) qualify; videos, static tiling and other layouts keep the per-request
        encode in ``_build_vlm_request``.
        """
        if imgs_sizes is None or num_tiles is not None or num_frames is not None:
            return False
        return imgs.ndim == 2 or (imgs.ndim == 3 and imgs.shape[0] == 1)

    def _encode_waiting_images(self) -> None:
        """Encode the images of waiting requests whose admission deferred the encode.

        ``_build_vlm_request`` admits batchable image requests without running the vision
        encoder. This runs right before waiting requests are scheduled for prefill, so the
        images of every such request that arrived since the last prefill go through the
        encoder together: a request with several images already hands
        ``_forward_vision_encoder`` their patches concatenated with one ``imgs_sizes`` row per
        image, so the images of several requests are concatenated the same way and the output
        is split back by each request's embedding count. One call covers at most
        ``context.max_tokens`` embeddings. Cache hits are filled from the vision cache,
        requests sharing the same media hashes are encoded once, a group whose shared encode fails
        falls back to per-request encodes, and a request whose encode fails is failed on its own and
        removed from the waiting queue.
        """
        if not self._has_deferred_image_encodes:
            return
        deferred = [
            request
            for request in (self.get_request(rid) for rid in self.waiting_request_ids)
            if isinstance(request, DynamicVLMInferenceRequest)
            and request.deferred_image_embedding_count is not None
            and request.image_embeddings is None
        ]
        if not deferred:
            self._has_deferred_image_encodes = False
            return
        try:
            self._encode_deferred_image_requests(deferred)
        finally:
            # Anything still waiting without embeddings (after an exception above, or a
            # request failed further down) is picked up by the next pass.
            self._has_deferred_image_encodes = any(
                request.image_embeddings is None and request.request_id in self.waiting_request_ids
                for request in deferred
            )

    def _encode_deferred_image_requests(self, deferred: List[DynamicVLMInferenceRequest]) -> None:
        """Encode, register or fail the given waiting requests (see _encode_waiting_images)."""
        encoded: Dict[int, Tensor] = {}
        failed: Dict[int, Exception] = {}
        pending: List[Tuple[DynamicVLMInferenceRequest, int]] = []
        first_request_by_key: Dict[Tuple[str, ...], int] = {}
        duplicates: List[Tuple[DynamicVLMInferenceRequest, int]] = []
        # Requests whose embeddings alias a tensor the cache or another request already
        # holds; they are registered without inserting into the cache again.
        aliased_ids = set()
        for request in deferred:
            media_hash_keychain = request.media_hash_keychain
            cached = self._get_cached_vision_embedding(media_hash_keychain)
            if cached is not None:
                encoded[request.request_id] = cached
                aliased_ids.add(request.request_id)
                continue
            key = media_hash_keychain or ()
            if key:
                if key in first_request_by_key:
                    duplicates.append((request, first_request_by_key[key]))
                    continue
                else:
                    first_request_by_key[key] = request.request_id
            pending.append((request, request.deferred_image_embedding_count))

        budget = int(self.context.max_tokens)
        groups: List[List[Tuple[DynamicVLMInferenceRequest, int]]] = [[]]
        group_total = 0
        for item in pending:
            if groups[-1] and group_total + item[1] > budget:
                groups.append([])
                group_total = 0
            groups[-1].append(item)
            group_total += item[1]

        for group in groups:
            if len(group) > 1:
                try:
                    encoded.update(self._batched_request_image_encode(group))
                    continue
                except Exception as error:  # pylint: disable=broad-except
                    # Includes out-of-memory and an output that does not match the expected
                    # counts: the group is encoded per request below, so a request whose own
                    # count is wrong fails alone instead of taking the engine down.
                    logger.warning(
                        "shared vision encoding of %d requests failed, encoding per request: %s",
                        len(group),
                        error,
                    )
            for request, _ in group:
                try:
                    encoded[request.request_id] = self._encode_image_request(request)
                except Exception as error:  # pylint: disable=broad-except
                    failed[request.request_id] = error

        for request, first_request_id in duplicates:
            if first_request_id in encoded:
                encoded[request.request_id] = encoded[first_request_id]
                aliased_ids.add(request.request_id)
            elif first_request_id in failed:
                failed[request.request_id] = failed[first_request_id]

        for request in deferred:
            embeddings = encoded.get(request.request_id)
            if embeddings is None or request.request_id in failed:
                continue
            try:
                self._register_image_embeddings(
                    request,
                    embeddings,
                    request.image_token_mask,
                    expected_count=request.deferred_image_embedding_count,
                    modality="image",
                    imgs=request.imgs,
                    num_tiles=None,
                    imgs_sizes=request.imgs_sizes,
                    num_frames=None,
                    error_subject=f"Request {request.request_id}",
                    cache=request.request_id not in aliased_ids,
                )
            except Exception as error:  # pylint: disable=broad-except
                failed[request.request_id] = error

        for request_id, error in failed.items():
            self.get_request(request_id).add_event_error_nontransient(error)
            self.waiting_request_ids.remove(request_id)
            self._handle_failed_request(request_id, stage="encode its images before prefill")

    def _batched_request_image_encode(
        self, group: List[Tuple[DynamicVLMInferenceRequest, int]]
    ) -> Dict[int, Tensor]:
        """Run one vision-encoder call over the images of several requests and split it back.

        Args:
            group: ``(request, embedding_count)`` pairs whose summed count fits the budget.

        Returns:
            Dict[int, Tensor]: Each request's slice of the encoder output, keyed by request id.
        """
        device = torch.cuda.current_device()
        imgs = [request.imgs.to(device=device) for request, _ in group]
        ndims = {tensor.ndim for tensor in imgs}
        if ndims == {2}:
            patch_dim = 0
        elif ndims == {3} and all(tensor.shape[0] == 1 for tensor in imgs):
            patch_dim = 1
        else:
            raise ValueError(
                f"cannot concatenate image tensors of shapes {[tuple(t.shape) for t in imgs]}"
            )
        imgs_sizes = torch.cat([request.imgs_sizes.to(device=device) for request, _ in group])
        counts = [count for _, count in group]
        total = sum(counts)
        nvtx_range_push("megatron.inference.multimodal.batched_vision_encoder")
        try:
            with torch.inference_mode():
                embeddings = self.controller.inference_wrapped_model._forward_vision_encoder(
                    torch.cat(imgs, dim=patch_dim), num_image_tiles=None, imgs_sizes=imgs_sizes
                )
        finally:
            nvtx_range_pop("megatron.inference.multimodal.batched_vision_encoder")
        if embeddings.ndim >= 1 and embeddings.shape[0] == total:
            split_dim = 0
        elif embeddings.ndim >= 2 and embeddings.shape[0] == 1 and embeddings.shape[1] == total:
            split_dim = 1
        else:
            raise ValueError(
                f"shared vision encode of {len(group)} requests produced shape "
                f"{tuple(embeddings.shape)}, expected {total} embeddings on a leading dim"
            )
        # The slices are views of one tensor, which lives until the last of these requests
        # finishes. A slice that goes into the vision cache is copied instead: the cache sizes
        # entries by their storage and keeps them past the group.
        cache_on = self.vision_embedding_cache_max_bytes > 0
        return {
            request.request_id: (
                piece.clone() if cache_on and request.media_block_hash_index else piece
            )
            for (request, _), piece in zip(group, torch.split(embeddings, counts, dim=split_dim))
        }

    def _encode_image_request(self, request: DynamicVLMInferenceRequest) -> Tensor:
        """Run the vision encoder for one request's images (the per-request path)."""
        device = torch.cuda.current_device()
        with torch.inference_mode():
            return self.controller.inference_wrapped_model._forward_vision_encoder(
                request.imgs.to(device=device),
                num_image_tiles=None,
                imgs_sizes=request.imgs_sizes.to(device=device),
            )

    def _register_image_embeddings(
        self,
        request: DynamicVLMInferenceRequest,
        embeddings: Tensor,
        mask: Tensor,
        *,
        expected_count: int,
        modality: str,
        imgs: Tensor,
        num_tiles: Optional[Tensor],
        imgs_sizes: Optional[Tensor],
        num_frames: Optional[Tensor],
        error_subject: str,
        cache: bool = True,
    ) -> None:
        """Check the embedding count against the mask, then store the embeddings on the
        request, in the vision cache and on the context (shared by the post-admission paths)."""
        actual_count = embeddings.numel() // embeddings.shape[-1] if embeddings.ndim > 0 else 0
        if actual_count != expected_count:
            raise ValueError(
                f"{error_subject} has {expected_count} media-token position(s), but the "
                f"vision encoder produced {actual_count} embedding(s)."
            )
        request.image_embeddings = embeddings
        request.image_token_mask = mask
        request.deferred_image_embedding_count = None
        if cache:
            self._cache_vision_embedding(
                request.media_hash_keychain,
                embeddings,
                modality=modality,
                imgs=imgs,
                num_tiles=num_tiles,
                num_img_embeddings_per_tile=request.num_img_embeddings_per_tile,
                imgs_sizes=imgs_sizes,
                num_frames=num_frames,
                video_frame_indices=request.video_frame_indices,
                video_fps=request.video_fps,
            )
        self.context.add_vlm_request_data(
            request.request_id, image_embeddings=embeddings, image_token_mask=mask
        )

    def _get_cached_vision_entry(
        self, media_hash_keychain: Optional[Tuple[str, ...]], modality: Optional[str] = None
    ) -> Optional[_VisionCacheEntry]:
        """Return and promote a complete reusable vision-cache entry."""
        cache_key = media_hash_keychain or ()
        if (
            not cache_key
            or self.vision_embedding_cache_max_bytes == 0
            or cache_key not in self._vision_embedding_cache
        ):
            return None
        entry = self._vision_embedding_cache[cache_key]
        if modality is not None and entry.modality != modality:
            return None
        self._vision_embedding_cache.move_to_end(cache_key)
        return entry

    def _get_cached_vision_embedding(
        self, media_hash_keychain: Optional[Tuple[str, ...]]
    ) -> Optional[Tensor]:
        entry = self._get_cached_vision_entry(media_hash_keychain)
        return entry.embedding if entry is not None else None

    def _cache_vision_embedding(
        self,
        media_hash_keychain: Optional[Tuple[str, ...]],
        embedding: Tensor,
        *,
        modality: str,
        imgs: Tensor,
        num_tiles: Optional[Tensor] = None,
        num_img_embeddings_per_tile: int = 0,
        imgs_sizes: Optional[Tensor] = None,
        num_frames: Optional[Tensor] = None,
        video_frame_indices: Optional[List[List[int]]] = None,
        video_fps: Optional[List[float]] = None,
    ) -> None:
        cache_key = media_hash_keychain or ()
        if not cache_key or self.vision_embedding_cache_max_bytes == 0:
            return
        entry = _VisionCacheEntry(
            embedding=embedding,
            modality=modality,
            imgs=imgs,
            num_tiles=num_tiles,
            num_img_embeddings_per_tile=num_img_embeddings_per_tile,
            imgs_sizes=imgs_sizes,
            num_frames=num_frames,
            video_frame_indices=video_frame_indices,
            video_fps=video_fps,
        )
        cache_entry_bytes = self._vision_cache_entry_nbytes(entry)
        if cache_entry_bytes > self.vision_embedding_cache_max_bytes:
            return
        previous = self._vision_embedding_cache.pop(cache_key, None)
        if previous is not None:
            self._vision_embedding_cache_bytes -= self._vision_cache_entry_nbytes(previous)
        while (
            self._vision_embedding_cache
            and self._vision_embedding_cache_bytes + cache_entry_bytes
            > self.vision_embedding_cache_max_bytes
        ):
            _, evicted = self._vision_embedding_cache.popitem(last=False)
            self._vision_embedding_cache_bytes -= self._vision_cache_entry_nbytes(evicted)
        self._vision_embedding_cache[cache_key] = entry
        self._vision_embedding_cache_bytes += cache_entry_bytes

    def _build_vlm_request(
        self,
        *,
        request_id: int,
        prompt_str: Optional[str],
        tokens: Tensor,
        sampling_params: Optional[SamplingParams],
        imgs: Optional[Tensor],
        num_tiles: Optional[Tensor],
        num_img_embeddings_per_tile: int,
        imgs_sizes: Optional[Tensor],
        precomputed_block_hashes: Optional[List[int]] = None,
        num_frames: Optional[Tensor] = None,
        video_frame_indices: Optional[List[List[int]]] = None,
        video_fps: Optional[List[float]] = None,
        media_tokens_preexpanded: bool = False,
        offload_params: Optional[Dict] = None,
        media_hash_keychain: Optional[Tuple[str, ...]] = None,
    ) -> DynamicVLMInferenceRequest:
        """Prepare media tokens, run the vision encoder, register per-request
        media data on the context, and return a DynamicVLMInferenceRequest.
        """
        # Extract this turn's prefix stitching metadata. It should be regenerated every turn
        # to reflect the turn's multimodal prefix boundary.
        prefix_stitching_metadata, offload_params = _take_expanded_prefix_stitching_metadata(
            offload_params
        )

        cached_vision_entry = self._get_cached_vision_entry(media_hash_keychain)
        if cached_vision_entry is not None:
            modality = cached_vision_entry.modality
            imgs = cached_vision_entry.imgs
            num_tiles = cached_vision_entry.num_tiles
            num_img_embeddings_per_tile = cached_vision_entry.num_img_embeddings_per_tile
            imgs_sizes = cached_vision_entry.imgs_sizes
            num_frames = cached_vision_entry.num_frames
            video_frame_indices = cached_vision_entry.video_frame_indices
            video_fps = cached_vision_entry.video_fps
        elif num_frames is not None:
            modality = "video"
            missing = [
                name
                for name, value in (("imgs", imgs), ("imgs_sizes", imgs_sizes))
                if value is None
            ]
            if missing:
                raise ValueError(
                    "Video input requires imgs, imgs_sizes, and num_frames; " f"missing {missing}."
                )
        elif imgs_sizes is not None:
            modality = "image"
            if imgs is None:
                raise ValueError("Dynamic-resolution image input requires imgs and imgs_sizes.")
        else:
            modality = "image"
            if imgs is None or num_tiles is None or num_img_embeddings_per_tile <= 0:
                raise ValueError(
                    "Static-tiling image input requires imgs, num_tiles, and "
                    "num_img_embeddings_per_tile > 0."
                )

        # PP>1 needs a non-first-stage embedding recv path (the wrapper's
        # _recv_only_vision_embeds TODO). Until that lands, only PP=1 is
        # correct: non-first stages would see None embeddings but a non-None
        # mask and silently skip image splicing.
        pp_group = self.controller.pp_group
        if (
            pp_group is not None
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size(pp_group) > 1
        ):
            raise NotImplementedError(
                "Dynamic VLM inference does not support pipeline parallel. "
                "PP>1 requires the non-first-stage embedding recv path "
                "which is not yet available upstream."
            )

        offload_suffix_media_only = (prefix_stitching_metadata or {}).get(
            OFFLOAD_SUFFIX_MEDIA_ONLY_FIELD, False
        )
        frame_counts = None
        packed_layout = None
        if offload_suffix_media_only:
            # Validate the packed layout before hashing or grouping media in the wrapper.
            if imgs_sizes is None:
                packed_layout = (0, _media_counts("num_tiles", num_tiles, imgs.size(0)))
            else:
                if num_tiles is not None:
                    raise ValueError("Suffix-only offload cannot combine imgs_sizes and num_tiles.")
                dim = packed_media_patch_dim(imgs)
                packed_layout = (dim, packed_media_patch_counts(imgs_sizes, imgs.size(dim)))
                if num_frames is not None:
                    if num_frames.ndim == 0:
                        num_frames = num_frames.reshape(1)
                    frame_counts = _media_counts("num_frames", num_frames, len(imgs_sizes))

        # Multimodal request preparation.
        needs_media_identity = self.context.enable_prefix_caching or (
            self.vision_embedding_cache_max_bytes > 0
        )
        media_inputs = {"imgs": imgs}
        for name, value in (
            ("num_tiles", num_tiles),
            ("imgs_sizes", imgs_sizes),
            ("num_frames", num_frames),
            ("video_frame_indices", video_frame_indices),
            ("video_fps", video_fps),
        ):
            if value is not None:
                media_inputs[name] = value
        if num_img_embeddings_per_tile:
            media_inputs["num_img_embeddings_per_tile"] = num_img_embeddings_per_tile

        # Compute media_hash_keychain and media_block_hash_keychain which salts
        # dynamic media preprocessing properties that vary from request to request.
        media_block_hash_keychain = None
        if needs_media_identity and imgs is not None:
            if media_hash_keychain is None:
                # Compute multimodal media cache key, which is used by generators to
                # skip re-computing multimodal embeddings if the cache is hit.
                # Strongly recommend generating this hash upstream, such as via
                # the InferenceClient or providing this argument in add_request().
                media_hash_keychain = compute_media_hash_keychain(
                    # Packed media Tensor hash keychain.
                    modality,
                    split_packed_media_items(media_inputs),
                )
                media_block_hash_keychain = media_hash_keychain
            else:
                # For each media item, salt the preprocessed media characteristics
                # into the media hashes used for the block hashes. This is necessary
                # for dynamically-sized media that depend on the number of media items
                # in a multimodal inference request, which can increase with multi-turn.
                # The unsalted media_hash_keychain continues to be used with media
                # caching and coordinator routing.
                media_block_hash_keychain = salt_media_keychain_with_properties(
                    media_hash_keychain, media_inputs
                )

        device = torch.cuda.current_device()
        defer_image_encode = (
            imgs is not None
            and cached_vision_entry is None
            and self._can_defer_image_encode(
                imgs=imgs, num_tiles=num_tiles, imgs_sizes=imgs_sizes, num_frames=num_frames
            )
        )
        deferred_embedding_count = None
        num_tiles = num_tiles.to(device=device) if num_tiles is not None else None
        imgs_sizes = imgs_sizes.to(device=device) if imgs_sizes is not None else None
        num_frames = num_frames.to(device=device) if num_frames is not None else None

        # Dynamic-resolution requests derive their embedding count from
        # imgs_sizes downstream and don't need num_tiles.sum() at admission.
        # Static-tiling requests do; only pay the D2H sync on that path so
        # dynamic-res admissions stay sync-free here.
        has_images = imgs_sizes is not None and (
            imgs is not None or cached_vision_entry is not None
        )
        if not has_images:
            total_num_tiles = int(num_tiles.sum().item()) if num_tiles is not None else 0
            num_img_embeddings = num_img_embeddings_per_tile * total_num_tiles
            has_images = num_img_embeddings > 0
        if not has_images:
            raise ValueError("Multimodal input did not contain any processable media.")

        mask_tensor: Optional[Tensor] = None
        image_embeddings: Optional[Tensor] = None
        expected_embedding_count = 0
        suffix_media_metadata = None
        prefix_media_count = 0
        prefix_media_geometry = None

        if has_images:
            inference_wrapper = self.controller.inference_wrapped_model

            # Compute per-media embedding counts.
            media_item_embedding_counts = inference_wrapper.get_embedding_tokens_per_media_item(
                num_tiles=num_tiles, imgs_sizes=imgs_sizes, num_frames=num_frames
            )

            prefix_length = None
            if prefix_stitching_metadata is not None and (
                not media_tokens_preexpanded or offload_suffix_media_only
            ):
                prefix_length = prefix_stitching_metadata[PREFIX_EXPANDED_TOKEN_COUNT_FIELD]
                if prefix_length > len(tokens):
                    raise ValueError(
                        f"Expanded prefix token count {prefix_length} exceeds the prompt "
                        f"length {len(tokens)}."
                    )
                prefix_media_count = prefix_stitching_metadata[PREFIX_MEDIA_COUNT_FIELD]
                suffix_media_metadata = _slice_suffix_media_metadata(
                    prefix_media_count,
                    media_item_embedding_counts=media_item_embedding_counts,
                    num_tiles=num_tiles,
                    imgs_sizes=imgs_sizes,
                    num_frames=num_frames,
                    video_frame_indices=video_frame_indices,
                    video_fps=video_fps,
                    frame_counts=frame_counts,
                )

            # Compute input mask that provides multimodal embedding injection
            # guidelines for the inference wrapper decoder inputs.
            if media_tokens_preexpanded:
                mask_tensor = inference_wrapper.build_preexpanded_media_token_mask(tokens, modality)
                expected_embedding_count = int((mask_tensor >= 0).sum().item())
                if prefix_length is not None:
                    prefix_embeddings = int((mask_tensor[:prefix_length] >= 0).sum().item())
                    expected_prefix_embeddings = sum(
                        sum(counts) for counts in media_item_embedding_counts[:prefix_media_count]
                    )
                    if prefix_embeddings != expected_prefix_embeddings:
                        raise ValueError(
                            f"Expanded prefix token count {prefix_length} contains "
                            f"{prefix_embeddings} media embedding(s), expected "
                            f"{expected_prefix_embeddings} for {prefix_media_count} prefix "
                            "media item(s)."
                        )
            else:
                media_token_id = resolve_media_token_id(
                    self.controller.tokenizer,
                    inference_wrapper.multimodal_prompt_config.get_spec(modality).model_token,
                )
                if media_token_id is None:
                    raise ValueError(f"Tokenizer does not define a {modality} media token.")
                prefix_tokens = None
                if prefix_length is not None:
                    # Split the exact, already-expanded prefix from the compact suffix.
                    prefix_tokens, tokens = tokens[:prefix_length], tokens[prefix_length:]
                expansion_num_tiles = num_tiles
                expansion_imgs_sizes = imgs_sizes
                expansion_num_frames = num_frames
                expansion_video_frame_indices = video_frame_indices
                expansion_video_fps = video_fps
                expansion_media_item_embedding_counts = media_item_embedding_counts
                suffix_media_count = None
                if suffix_media_metadata is not None:
                    # Suffix / compact tokens require multi-modal expansion.
                    # Prefix-stitched tokens do not.
                    expansion_num_tiles = suffix_media_metadata["num_tiles"]
                    expansion_imgs_sizes = suffix_media_metadata["imgs_sizes"]
                    expansion_num_frames = suffix_media_metadata["num_frames"]
                    expansion_video_frame_indices = suffix_media_metadata["video_frame_indices"]
                    expansion_video_fps = suffix_media_metadata["video_fps"]
                    expansion_media_item_embedding_counts = suffix_media_metadata[
                        "media_item_embedding_counts"
                    ]
                    suffix_media_count = suffix_media_metadata["suffix_media_count"]

                if prefix_tokens is not None:
                    slice_placeholders = int((tokens == media_token_id).sum().item())
                    if slice_placeholders != suffix_media_count:
                        raise ValueError(
                            f"Expected {suffix_media_count} compact media placeholder(s) after "
                            f"the expanded prefix, found {slice_placeholders}."
                        )

                if suffix_media_count == 0:
                    # No multimodal data in suffix when prefix stitching.
                    mask_tensor = torch.full_like(tokens, -1, dtype=torch.int64)
                else:
                    # Expand the suffix (suffix > 0) or entire (suffix = None)
                    # sequence of tokens for multimodal embeddings.
                    token_list: List[List[int]] = [tokens.tolist()]
                    expansion_kwargs = {
                        "num_tiles": expansion_num_tiles,
                        "imgs_sizes": expansion_imgs_sizes,
                    }
                    if expansion_num_frames is not None:
                        # Video and tubelet expansion kwargs.
                        expansion_kwargs["num_frames"] = expansion_num_frames
                        prompt_config = inference_wrapper.multimodal_prompt_config
                        if (
                            prompt_config is not None
                            and prompt_config.video_spec.expansion_mode == "temporal_patch"
                        ):
                            expansion_kwargs["tokenizer"] = self.controller.tokenizer
                            expansion_kwargs["video_frame_indices"] = expansion_video_frame_indices
                            expansion_kwargs["video_fps"] = expansion_video_fps
                    # Expand and prompt-format multimodal placeholder tokens.
                    expanded_tokens_list, mask_list = inference_wrapper.expand_image_tokens(
                        token_list,
                        media_item_embedding_counts=expansion_media_item_embedding_counts,
                        image_token_id=media_token_id,
                        **expansion_kwargs,
                    )
                    # Construct expanded token sequence with model-specific media tokens.
                    expanded_tokens = [
                        # Map -1 to <media>.
                        media_token_id if token < 0 else token
                        for token in expanded_tokens_list[0]
                    ]
                    tokens = torch.tensor(expanded_tokens, dtype=torch.int64, device=device)
                    # Multimodal mask: [ -1 = Text / 0, 1, 2, ... = Media Embed Indices ]
                    mask_tensor = torch.tensor(
                        [(-1 if v is None else int(v)) for v in mask_list[0]], device=device
                    )
                    expected_embedding_count = sum(value is not None for value in mask_list[0])

                if prefix_tokens is not None:
                    # Multi-Modal Prefix Stitching
                    tokens, mask_tensor = _prepend_expanded_multimodal_prefix(
                        prefix_tokens, tokens, mask_tensor, inference_wrapper, modality
                    )
                    expected_embedding_count = int((mask_tensor >= 0).sum().item())
                    media_tokens_preexpanded = True

            # Compute the block salt indices for multimodal prefix block hashing.
            media_block_hash_index = {}
            if media_block_hash_keychain:
                if len(media_block_hash_keychain) != len(media_item_embedding_counts):
                    raise ValueError(
                        f"Cannot align {len(media_block_hash_keychain)} media hashes with "
                        f"{len(media_item_embedding_counts)} media items."
                    )
                # Each hash in the keychain is associated with a full image or video.
                embedding_counts_by_hash = [sum(counts) for counts in media_item_embedding_counts]
                media_positions = torch.nonzero(mask_tensor >= 0).flatten().tolist()
                if sum(embedding_counts_by_hash) != len(media_positions):
                    raise ValueError(
                        f"Media embedding counts ({sum(embedding_counts_by_hash)}) do not "
                        f"match the expanded media positions ({len(media_positions)})."
                    )
                embedding_offset = 0
                for media_hash, embedding_count in zip(
                    media_block_hash_keychain, embedding_counts_by_hash
                ):
                    if embedding_count == 0:
                        # Skip empty media embeddings which do not affect the token sequence.
                        continue
                    # Construct a mapping from position to multimodal item hash.
                    media_block_hash_index[media_positions[embedding_offset]] = media_hash
                    # Increment to next media item's indices.
                    embedding_offset += embedding_count

            # Retrieve or compute the vision embedding.
            image_embeddings = self._get_cached_vision_embedding(media_hash_keychain)
            if image_embeddings is None and defer_image_encode:
                # The encode runs together with the other waiting image requests right
                # before they are scheduled for prefill (_encode_waiting_images), and its
                # output is split back by the embedding count the prompt expansion expects.
                deferred_embedding_count = expected_embedding_count
                imgs = imgs.to(device=device)
                self._has_deferred_image_encodes = True
            elif image_embeddings is None and imgs is not None:
                imgs = imgs.to(device=device)
                # PP>1 is rejected above, so this is the only stage that owns
                # the vision encoder.
                with torch.inference_mode():
                    encoder_kwargs = {"num_image_tiles": num_tiles, "imgs_sizes": imgs_sizes}
                    if num_frames is not None:
                        encoder_kwargs["num_frames"] = num_frames
                    image_embeddings = (
                        self.controller.inference_wrapped_model._forward_vision_encoder(
                            imgs, **encoder_kwargs
                        )
                    )

            # Cache the image embedding.
            if image_embeddings is not None:
                actual_embedding_count = (
                    image_embeddings.numel() // image_embeddings.shape[-1]
                    if image_embeddings.ndim > 0
                    else 0
                )
                if actual_embedding_count != expected_embedding_count:
                    prompt_kind = "Pre-expanded" if media_tokens_preexpanded else "Expanded"
                    raise ValueError(
                        f"{prompt_kind} prompt has {expected_embedding_count} media-token "
                        f"position(s), but the vision encoder produced "
                        f"{actual_embedding_count} embedding(s)."
                    )
                self._cache_vision_embedding(
                    media_hash_keychain,
                    image_embeddings,
                    modality=modality,
                    imgs=imgs,
                    num_tiles=num_tiles,
                    num_img_embeddings_per_tile=num_img_embeddings_per_tile,
                    imgs_sizes=imgs_sizes,
                    num_frames=num_frames,
                    video_frame_indices=video_frame_indices,
                    video_fps=video_fps,
                )

        self.context.add_vlm_request_data(
            request_id, image_embeddings=image_embeddings, image_token_mask=mask_tensor
        )

        # Image-bearing requests can share KV only when their block-hash chain
        # is salted by the media identity computed from resolved media tensors.
        # Requests without enough media data to derive an identity remain
        # uncached rather than risk cross-media KV reuse for identical
        # placeholder token sequences.
        request_has_images = has_images
        enable_prefix_caching = self.context.enable_prefix_caching and (
            not request_has_images or bool(media_hash_keychain)
        )
        if offload_suffix_media_only and prefix_media_count > 0:
            media_tensors, prefix_media_geometry = _suffix_media_tensors(
                prefix_media_count=prefix_media_count,
                imgs=imgs,
                imgs_sizes=imgs_sizes,
                num_frames=num_frames,
                num_tiles=num_tiles,
                packed_layout=packed_layout,
                suffix_metadata=suffix_media_metadata,
            )
        else:
            media_tensors = {
                name: tensor
                for name, tensor in (
                    ("imgs", imgs),
                    ("imgs_sizes", imgs_sizes),
                    ("num_frames", num_frames),
                    ("num_tiles", num_tiles),
                )
                if tensor is not None
            }
        return DynamicVLMInferenceRequest(
            request_id=request_id,
            prompt=prompt_str,
            prompt_tokens=tokens,
            media_tensors=media_tensors,
            prefix_media_geometry=prefix_media_geometry,
            sampling_params=sampling_params,
            offload_params=offload_params,
            block_size_tokens=self.context.block_size_tokens,
            enable_prefix_caching=enable_prefix_caching,
            # Block hashes passed in by the caller are used as-is. Otherwise the request
            # computes them from the expanded prompt, where the block_hash_salt aligns the
            # media hashes associated with embeddings to the prefix block in which the
            # associated embeddings start.
            precomputed_block_hashes=precomputed_block_hashes or [],
            block_hash_salt=_weight_scoped_salt(
                self._weight_epoch, media_block_hash_index if request_has_images else None
            ),
            num_img_embeddings_per_tile=num_img_embeddings_per_tile,
            imgs=imgs,
            num_tiles=num_tiles,
            imgs_sizes=imgs_sizes,
            num_frames=num_frames,
            video_frame_indices=video_frame_indices,
            video_fps=video_fps,
            media_tokens_preexpanded=media_tokens_preexpanded,
            media_block_hash_index=media_block_hash_index,
            media_hash_keychain=media_hash_keychain,
            decoder_seq_length=0,
            image_embeddings=image_embeddings,
            image_token_mask=mask_tensor,
            deferred_image_embedding_count=deferred_embedding_count,
        )
