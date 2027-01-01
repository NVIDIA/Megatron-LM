# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Step-local reuse of frozen RADIO projections in colocated policy training."""

import weakref
from typing import TYPE_CHECKING

import torch

from megatron.core.inference.inference_request import compute_media_cache_key

if TYPE_CHECKING:
    from megatron.core.inference.inference_request import DynamicVLMInferenceRequest
    from megatron.core.inference.model_inference_wrappers.abstract_model_inference_wrapper import (
        AbstractModelInferenceWrapper,
    )

    from .modeling_super_vl import Nemotron35SuperVLModel


class FrozenVisionCache:
    """Host projections for one rollout and its training microbatches.

    Bind to a frozen, deterministic vision tower and projector in eval mode. Install
    `capture` on the producing engine's `vision_feature_sink` and pass the cache to
    the corresponding training forwards. Keep the original packed pixels for misses.
    Both phases must use the same visual modules and precision. Use one cache
    per local rollout worker. Discard it before refit or a change in settings.
    TP and PP must be 1. With CP, assign samples of a prompt to each of the
    ranks that will later train on it. An incomplete group recomputes as usual.
    Reuse across microbatches is independent of the language layout. The
    complete input to a single vision forward must remain unchanged. Disable
    the stale-embedding option. Clear the engine cache before rollout if its
    contents could come from a different vision state or precision.

    Example for a colocated worker with frozen visual modules::

        model.vision_model.eval()
        model.vision_projection.eval()
        cache = FrozenVisionCache(model, max_bytes=256 << 20)
        engine.vision_feature_sink = cache.capture
        try:
            batches = rollout(engine)
        finally:
            engine.vision_feature_sink = None
        with torch.no_grad():
            old = [model(**batch, frozen_vision_cache=cache) for batch in batches]
        for batch, reference in zip(batches, old):
            scores = model(**batch, frozen_vision_cache=cache)
            policy_loss(scores, reference).backward()
        cache.clear()
    """

    def __init__(self, model: "Nemotron35SuperVLModel", *, max_bytes: int) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must be nonnegative")
        self._model = weakref.ref(model)
        self._state = self._visual_state(model)
        self._max_bytes = max_bytes
        self._features: dict[str, torch.Tensor] = {}
        self._layouts: set[tuple[torch.Size, torch.dtype]] = set()
        self._last_export: weakref.ReferenceType[torch.Tensor] | None = None
        self._nbytes = 0

    def clear(self) -> None:
        """Release all host projections after the last consumer."""
        self._features.clear()
        self._layouts.clear()
        self._last_export = None
        self._nbytes = 0

    @staticmethod
    def _visual_state(model: "Nemotron35SuperVLModel") -> tuple | None:
        """Fail closed on trainable parameters, stochastic forwards or in-place changes."""
        if (
            getattr(model.config, "tensor_model_parallel_size", 1) != 1
            or getattr(model.config, "pipeline_model_parallel_size", 1) != 1
            or getattr(model.config, "fp8", None)
            or getattr(model.config, "fp4", None)
            or getattr(model, "vision_dp_over_cp", False)
            or torch.is_autocast_enabled()
            or torch.is_autocast_enabled("cpu")
        ):
            return None
        state: list[tuple] = [(model.patch_dim,)]
        for module in (model.vision_model, model.vision_projection):
            if module is None or any(child.training for child in module.modules()):
                return None
            config = getattr(module, "config", None)
            if getattr(config, "fp8", None) or getattr(config, "fp4", None):
                return None
            state.append((id(module), getattr(module, "temporal_patch_dim", 1)))
            for tensor in (*module.parameters(), *module.buffers()):
                if tensor.requires_grad or torch.is_inference(tensor):
                    return None
                state.append((id(tensor), tensor._version, tensor.data_ptr(), tensor.dtype))
        return tuple(state)

    def _key(
        self,
        model: "Nemotron35SuperVLModel",
        images: torch.Tensor | None,
        sizes: torch.Tensor | None,
        frames: torch.Tensor | None,
    ) -> str | None:
        # Match *one complete encoder call*. Concatenating individually
        # encoded videos can change BF16 rounding in RADIO and the projector.
        # Only hash dense frame counts. A one-element slice may report
        # contiguous while still lacking the unit stride needed for a byte view.
        if (
            not self._max_bytes
            or self._state is None
            or self._model() is None
            or images is None
            or not images.numel()
            or images.requires_grad
            or not images.is_contiguous()
            or sizes is None
            or frames is None
            or frames.ndim != 1
            or frames.stride(0) != 1
            or self._state != self._visual_state(model)
        ):
            return None
        return compute_media_cache_key(
            "video", {"imgs": images, "imgs_sizes": sizes, "num_frames": frames}
        )

    def capture(
        self, wrapper: "AbstractModelInferenceWrapper", request: "DynamicVLMInferenceRequest"
    ) -> None:
        """Keep one owned CPU copy per encoder input, including inference cache hits."""
        features = request.image_embeddings
        mask = request.image_token_mask
        source = self._model()
        if (
            getattr(wrapper, "_model_module", None) is not source
            or source is None
            or request.imgs is None
            or request.num_frames is None
            or features is None
            or mask is None
            or features.ndim != 3
            or features.shape[1:] != (1, source.config.hidden_size)
            or not features.numel()
        ):
            return
        # Consecutive responses can share the exact same inference-cache
        # tensor. Skip another pixel copy and hash without pinning it in VRAM.
        if self._last_export is not None and self._last_export() is features:
            return
        size = features.numel() * features.element_size()
        if self._nbytes + size > self._max_bytes:
            return
        key = self._key(source, request.imgs, request.imgs_sizes, request.num_frames)
        if key is None or key in self._features:
            return
        mask = mask.cpu()
        if not torch.equal(mask[mask >= 0], torch.arange(features.size(0), device=mask.device)):
            return
        self._features[key] = features[:, 0].detach().to(device="cpu", copy=True)
        self._layouts.add((request.imgs.shape, request.imgs.dtype))
        self._last_export = weakref.ref(features)
        self._nbytes += size

    def lookup(
        self,
        model: "Nemotron35SuperVLModel",
        images: torch.Tensor | None,
        sizes: torch.Tensor | None,
        frames: torch.Tensor | None,
        anchors: torch.Tensor,
        index: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Transfer just the rows selected by the learner's current CP partition."""
        table = None
        # Regrouped batches typically change shape. Avoid copying their
        # pixels back to the host to compute a key that cannot match.
        if images is not None and (images.shape, images.dtype) in self._layouts:
            key = self._key(model, images, sizes, frames)
            if key is not None:
                table = self._features.get(key)
        if table is not None:
            mask = anchors.cpu()
            if table.shape != (int(mask.sum()), model.config.hidden_size):
                table = None
            elif index is not None:
                # Timestamps can separate the visual runs. Rebuild row numbers
                # before sharding so even a non-monotonic THD index stays aligned.
                rows = torch.full_like(mask, -1, dtype=torch.long)
                rows[mask] = torch.arange(table.size(0), device=mask.device)
                local = rows.index_select(1, index.cpu())
                table = table.index_select(0, local[local >= 0])

        # Even a rank without any local media tokens must participate. A
        # partial hit cannot mix cached and newly computed representations.
        if model.context_parallel_lm > 1:
            hit = torch.tensor(int(table is not None), device=anchors.device)
            torch.distributed.all_reduce(
                hit, op=torch.distributed.ReduceOp.MIN, group=model.pg_collection.cp
            )
            if not hit.item():
                return None
        return None if table is None else table.to(device=anchors.device)
