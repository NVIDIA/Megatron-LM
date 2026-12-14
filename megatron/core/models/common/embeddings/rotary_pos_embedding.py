# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, List, Optional, TypeVar

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.packed_seq_params import PackedSeqParams

import functools
import logging
import math
from collections import OrderedDict
from dataclasses import dataclass
from weakref import ReferenceType, WeakKeyDictionary, WeakSet, ref

import torch
from torch import Tensor, nn

from megatron.core import parallel_state
from megatron.core.models.common.embeddings.rope_utils import (  # for backward compatibility; pylint: disable=unused-import
    _apply_rotary_pos_emb_bshd,
    _apply_rotary_pos_emb_thd,
    _rotate_half,
    apply_rotary_pos_emb,
    get_pos_emb_on_this_cp_rank,
)
from megatron.core.process_groups_config import warn_global_process_group_fallback
from megatron.core.transformer.cuda_graphs import register_capture_constant
from megatron.core.utils import deprecate_inference_params, internal_api

logger = logging.getLogger(__name__)


__all__ = [
    'RotaryEmbedding',
    'MultimodalRotaryEmbedding',
    'RotaryCacheKey',
    'RotaryCacheOwner',
    'RotaryCacheSpec',
    'RotaryEmbeddingCache',
    'clear_all_rotary_caches',
]

DEFAULT_ROTARY_CACHE_CAPACITY = 32
_CacheValue = TypeVar("_CacheValue")


@dataclass(frozen=True)
class RotaryCacheSpec:
    """Immutable configuration fingerprint shared across identically configured RoPE instances."""

    cls: type
    params: tuple[tuple[str, Hashable], ...]

    @classmethod
    def from_params(cls, owner_cls: type, params: Mapping[str, Hashable]) -> RotaryCacheSpec:
        """Build an immutable, order-independent cache spec from config parameters."""
        return cls(owner_cls, tuple(sorted(params.items())))


@dataclass(frozen=True)
class RotaryCacheKey:
    """Unified cache lookup key for rotary embeddings, cos/sin tables, and custom payloads.

    A cache specified by one RotaryCacheSpec could contain multiple RotaryCacheKeys.
    """

    owner: Hashable
    kind: str
    params: tuple[tuple[str, Hashable], ...]

    @classmethod
    def from_params(
        cls, owner: Hashable, kind: str, params: Mapping[str, Hashable]
    ) -> RotaryCacheKey:
        """Build an immutable, order-independent cache key from runtime lookup parameters."""
        return cls(owner, kind, tuple(sorted(params.items())))


_REGISTERED_CACHES: WeakSet[RotaryEmbeddingCache] = WeakSet()


def clear_all_rotary_caches() -> None:
    """Clear all registered rotary caches while retaining live CUDA graph constants."""
    for cache in list(_REGISTERED_CACHES):
        cache.clear()


# Sentinel to represent missing scalar attributes in cache owner
_MISSING = object()


def _tensor_version(tensor: Tensor) -> int | None:
    return None if tensor.is_inference() else tensor._version


class RotaryCacheOwner:
    """Tracks a shared ``RotaryCacheSpec`` and arbitrary spec-backing tensor/scalar attributes.

    Held inside ``RotaryEmbeddingCache._owners`` (a ``WeakKeyDictionary``) rather than on
    the module instance so ``torch.save`` and ``copy.deepcopy`` never serialize weakrefs
    or copy class-wide cache tensors. If any tracked attribute is replaced or mutated,
    ``resolve()`` falls back to an isolated per-instance weakref key and invalidates stale
    per-instance entries on subsequent mutations.
    """

    def __init__(
        self,
        cache: RotaryEmbeddingCache,
        spec: RotaryCacheSpec,
        owner_ref: ReferenceType[object],
        tracked_tensors: dict[str, tuple[Tensor, int | None]],
        tracked_scalars: dict[str, Hashable],
    ) -> None:
        self._cache = cache
        self.spec = spec
        self._owner_ref = owner_ref
        self._tracked_tensors = tracked_tensors
        self._tracked_scalars = tracked_scalars
        self._last_fallback_fingerprint: tuple[Any, ...] | None = None

    def is_attr_unmodified(self, instance: object, attr: str) -> bool:
        """Return True iff ``attr`` on ``instance`` still matches its tracked snapshot."""
        if attr in self._tracked_tensors:
            tracked_tensor, tracked_version = self._tracked_tensors[attr]
            current = getattr(instance, attr, None)
            return (
                isinstance(current, Tensor)
                and tracked_version is not None
                and not current.is_inference()
                and current is tracked_tensor
                and current._version == tracked_version
            )
        if attr in self._tracked_scalars:
            expected = self._tracked_scalars[attr]
            current = getattr(instance, attr, _MISSING)
            return (
                current is not _MISSING
                and (type(current) is bool) == (type(expected) is bool)
                and current == expected
            )
        return False

    def is_valid(self, instance: object) -> bool:
        """Return True iff every tracked tensor and scalar attribute on ``instance`` matches."""
        return all(
            self.is_attr_unmodified(instance, attr) for attr in self._tracked_tensors
        ) and all(self.is_attr_unmodified(instance, attr) for attr in self._tracked_scalars)

    def refresh_attr(self, attr: str, tensor: Tensor) -> None:
        """Update the tracked snapshot for ``attr`` after an intentional internal migration."""
        if attr in self._tracked_tensors:
            self._tracked_tensors[attr] = (tensor, _tensor_version(tensor))

    def _current_fingerprint(self, instance: object) -> tuple[Any, ...]:
        parts: list[Any] = []
        for attr in self._tracked_tensors:
            current = getattr(instance, attr, _MISSING)
            if isinstance(current, Tensor):
                parts.append((id(current), _tensor_version(current)))
            else:
                parts.append((type(current), current))
        for attr in self._tracked_scalars:
            current = getattr(instance, attr, _MISSING)
            parts.append((type(current) is bool, current))
        return tuple(parts)

    def resolve(self, instance: object) -> Hashable:
        """Return the shared spec when valid, or an isolated per-instance weakref key."""
        if self.is_valid(instance):
            if self._last_fallback_fingerprint is not None:
                self._cache.evict_owner(self._cache.instance_owner_key(instance))
                self._last_fallback_fingerprint = None
            return self.spec

        instance_key = self._cache.instance_owner_key(instance)
        fingerprint = self._current_fingerprint(instance)
        if (
            self._last_fallback_fingerprint is not None
            and fingerprint != self._last_fallback_fingerprint
        ):
            self._cache.evict_owner(instance_key)
        self._last_fallback_fingerprint = fingerprint
        return instance_key


class RotaryEmbeddingCache:
    """Shared, CUDA-graph-safe LRU cache for RoPE embeddings, cos/sin tables, and custom payloads.

    Designed for composition: any rotary embedding class (whether or not it inherits
    from ``RotaryEmbedding``) can hold a class-level ``RotaryEmbeddingCache`` to share
    cached tensors across identically configured instances, retain captured CUDA graph
    constants, and automatically evict entries once the last matching owner instance
    is garbage-collected.
    """

    def __init__(self, capacity: int = DEFAULT_ROTARY_CACHE_CAPACITY) -> None:
        self.capacity = capacity
        self.entries: OrderedDict[RotaryCacheKey, tuple[int, Any]] = OrderedDict()
        self._spec_owners: dict[Hashable, set[ReferenceType[object]]] = {}
        self._owners: WeakKeyDictionary[object, RotaryCacheOwner] = WeakKeyDictionary()
        _REGISTERED_CACHES.add(self)

    def register_owner(
        self, instance: object, spec: RotaryCacheSpec, tracked_attrs: Sequence[str] = ()
    ) -> RotaryCacheOwner:
        """Track a live instance sharing ``spec`` and evict entries when the last owner dies.

        Multiple instances (e.g., RotaryEmbedding in different model layers) with the same spec
        should share the exact same cache and capacity. Tensor attributes listed in
        ``tracked_attrs`` are guarded by identity and ``_version``, and scalar attributes are
        guarded by value equality, so mutating any of them falls back to an isolated per-instance
        cache key.
        """
        tracked_tensors: dict[str, tuple[Tensor, int | None]] = {}
        tracked_scalars: dict[str, Hashable] = {}
        for attr in tracked_attrs:
            value = getattr(instance, attr)
            if isinstance(value, Tensor):
                tracked_tensors[attr] = (value, _tensor_version(value))
            else:
                tracked_scalars[attr] = value

        def _on_owner_gc(expired_ref: ReferenceType[object]) -> None:
            owners = self._spec_owners.get(spec)
            if owners is None:
                return
            owners.discard(expired_ref)
            if not owners:
                self._spec_owners.pop(spec, None)
                self.evict_owner(spec)

        owner_ref = ref(instance, _on_owner_gc)
        self._spec_owners.setdefault(spec, set()).add(owner_ref)
        owner = RotaryCacheOwner(self, spec, owner_ref, tracked_tensors, tracked_scalars)
        self._owners[instance] = owner
        return owner

    def get_owner(self, instance: object) -> RotaryCacheOwner | None:
        """Return the registered ``RotaryCacheOwner`` for ``instance``, if any."""
        return self._owners.get(instance)

    def instance_owner_key(self, instance: object) -> ReferenceType[object]:
        """Return a per-instance weakref key for unshared or mutated embedding modules."""
        return ref(instance, self._remove_expired_entries)

    def evict_owner(self, owner: Hashable) -> None:
        """Remove all ordinary cache entries owned by ``owner``."""
        for key in list(self.entries):
            if key.owner == owner:
                self.entries.pop(key, None)

    def _remove_expired_entries(self, _expired_ref: ReferenceType[object]) -> None:
        for key in list(self.entries):
            if isinstance(key.owner, ReferenceType) and key.owner() is None:
                self.entries.pop(key, None)

    def clear(self) -> None:
        """Clear ordinary cached entries; live CUDA graphs retain their constants."""
        self.entries.clear()

    def parameters(self) -> dict[str, int | bool]:
        """Return legacy LRU parameters for the ordinary embedding cache."""
        return {"maxsize": self.capacity, "typed": False}

    def peek(self, key: RotaryCacheKey) -> Any | None:
        """Return a cached value without modifying LRU order, or ``None`` if absent."""
        cached = self.entries.get(key)
        return None if cached is None else cached[1]

    def get(
        self,
        key: RotaryCacheKey,
        *,
        seq_len: int,
        compute: Callable[[], _CacheValue],
        tensors_fn: Callable[[_CacheValue], tuple[Tensor, ...]],
        slice_fn: Callable[[_CacheValue, int], _CacheValue] | None = None,
    ) -> _CacheValue:
        """Look up or compute a cached rotary payload with LRU eviction and CUDA-graph safety.

        When ``slice_fn`` is provided, a cached entry with ``cached_seq_len >= seq_len`` is
        reused and sliced down to ``seq_len``. Otherwise the entry is matched verbatim.
        """
        capturing = torch.cuda.is_current_stream_capturing()

        cached = self.entries.get(key)
        if cached is not None and (slice_fn is None or seq_len <= cached[0]):
            cached_seq_len, value = cached
            self.entries.move_to_end(key)
        else:
            # These constants must also be usable by training backward after rollout.
            # An inference tensor cannot be saved for backward, even without gradients.
            with torch.inference_mode(False), torch.no_grad():
                value = compute()

            cached_seq_len = seq_len
            # Capture allocations belong to a graph's pool and must not escape into
            # the ordinary cache, where they could outlive that graph or be reused by another.
            if not capturing:
                self.entries[key] = (seq_len, value)
                self.entries.move_to_end(key)
                if len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)

        for tensor in tensors_fn(value):
            register_capture_constant(tensor)
        if slice_fn is not None and seq_len < cached_seq_len:
            return slice_fn(value, seq_len)
        return value


class RotaryEmbedding(nn.Module):
    """Rotary Embedding for language model.

    Args:
        kv_channels (int): Projection weights dimension in multi-head attention. Obtained
            from transformer config
        rotary_percent (float): Percent of rotary dimension to use for rotary position
            embeddings.
        rotary_interleaved (bool, optional): If True, interleaved rotary position embeddings.
            Defaults to False.
        seq_len_interpolation_factor (float, optional): scale of linearly interpolating RoPE
            for longer sequences. The value must be a float larger than 1.0. Defaults to None
        rotary_base (int, optional): Base period for rotary position embeddings. Defaults to
            10000.
        rope_scaling (bool, optional): Apply rope scaling as used in llama 3.x.
        rope_scaling_factor (float, optional): rope scaling factor in llama 3.x. Defaults to 8.
        use_cpu_initialization (bool, optional): If False, initialize the inv_freq directly
            on the GPU. Defaults to False
        cp_group (torch.distributed.ProcessGroup, optional): Process group for context parallel.
            Omitting it is deprecated: the global context-parallel group is used and a
            FutureWarning is emitted. It becomes required when the fallback is removed.
    """

    # Maximum number of ordinary cached entries shared across instances of this class.
    CACHE_CAPACITY_FOR_NON_CG_EMBS = DEFAULT_ROTARY_CACHE_CAPACITY
    _cache: ClassVar[RotaryEmbeddingCache] = RotaryEmbeddingCache(CACHE_CAPACITY_FOR_NON_CG_EMBS)

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # Give each subclass its own isolated RotaryEmbeddingCache unless it defines one.
        if "_cache" not in cls.__dict__:
            cls._cache = RotaryEmbeddingCache(cls.CACHE_CAPACITY_FOR_NON_CG_EMBS)
        if "forward" not in cls.__dict__:
            base_forward = cls.forward

            @functools.wraps(base_forward)
            def _subclass_forward(self, *args, **kwargs):
                return base_forward(self, *args, **kwargs)

            cls.forward = _subclass_forward
        setattr(cls.forward, "cache_clear", cls.clear_cache)
        setattr(cls.forward, "cache_parameters", cls.cache_parameters)

    def __init__(
        self,
        kv_channels: int,
        rotary_percent: float,
        rotary_interleaved: bool = False,
        seq_len_interpolation_factor: float = None,
        rotary_base: int = 10000,
        rope_scaling: bool = False,
        rope_scaling_factor: float = 8.0,
        use_cpu_initialization: bool = False,
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> None:
        super().__init__()

        dim = kv_channels
        if rotary_percent < 1.0:
            dim = int(dim * rotary_percent)
        self.rotary_interleaved = rotary_interleaved

        self.seq_len_interpolation_factor = seq_len_interpolation_factor
        device = 'cpu' if use_cpu_initialization else torch.cuda.current_device()
        # We use tensor._version to track whether inv_freq has been modified since construction
        with torch.inference_mode(False):
            self.inv_freq = 1.0 / (
                rotary_base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
            )

            if rope_scaling:
                self.inv_freq = self._apply_scaling(self.inv_freq, factor=rope_scaling_factor)

        if cp_group is None:
            warn_global_process_group_fallback(type(self).__name__, "cp_group")
            cp_group = parallel_state.get_context_parallel_group(check_initialized=False)
        self.cp_group = cp_group

        if type(self) is RotaryEmbedding:
            self._register_cache_spec(
                RotaryCacheSpec.from_params(
                    RotaryEmbedding,
                    {
                        "dim": dim,
                        "rotary_interleaved": bool(rotary_interleaved),
                        "seq_len_interpolation_factor": (
                            None
                            if seq_len_interpolation_factor is None
                            else float(seq_len_interpolation_factor)
                        ),
                        "rotary_base": float(rotary_base),
                        "rope_scaling": bool(rope_scaling),
                        "rope_scaling_factor": float(rope_scaling_factor) if rope_scaling else None,
                    },
                ),
                tracked_attrs=("inv_freq", "rotary_interleaved", "seq_len_interpolation_factor"),
            )

    def _register_cache_spec(
        self, spec: RotaryCacheSpec, tracked_attrs: Sequence[str] = ()
    ) -> None:
        self._cache_spec = spec
        self._cache_tracked_attrs = tuple(tracked_attrs)
        type(self)._cache.register_owner(self, spec, tracked_attrs=self._cache_tracked_attrs)

    def _ensure_cache_owner(self) -> RotaryCacheOwner | None:
        owner = type(self)._cache.get_owner(self)
        if owner is not None:
            return owner
        spec = getattr(self, "_cache_spec", None)
        if spec is None:
            return None
        tracked_attrs = getattr(self, "_cache_tracked_attrs", ())
        return type(self)._cache.register_owner(self, spec, tracked_attrs=tracked_attrs)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        owner = type(self)._cache.get_owner(self)
        # If this instance already diverged from its registered spec, do not let a
        # deserialized or deep-copied clone re-register under the original spec.
        if owner is not None and not owner.is_valid(self):
            state.pop("_cache_spec", None)
            state.pop("_cache_tracked_attrs", None)
        return state

    def _get_cache_owner(self) -> Hashable:
        # Only share across unmodified registered instances; subclasses or instances
        # with mutated tracked attributes fall back to per-instance weakref keys.
        owner = self._ensure_cache_owner()
        if owner is not None:
            return owner.resolve(self)
        return type(self)._cache.instance_owner_key(self)

    def _cache_device_and_dtype(self) -> tuple[torch.device, torch.dtype]:
        # CPU initialization defers frequency tensors' transfer until the first forward.
        device = self.inv_freq.device
        if device.type == "cpu":
            device = torch.device("cuda", torch.cuda.current_device())
        return device, self.inv_freq.dtype

    @classmethod
    def clear_cache(cls) -> None:
        """Clear this class's ordinary caches; live CUDA graphs retain their constants."""
        cls._cache.clear()

    @classmethod
    def cache_parameters(cls) -> dict[str, int | bool]:
        """Return legacy LRU parameters for the ordinary embedding cache."""
        return cls._cache.parameters()

    def _get_emb_and_scale(self, max_seq_len: int, offset: int) -> tuple[Tensor, float]:
        """Compute an uncached embedding and its attention scaling factor."""
        return self.get_emb(max_seq_len, offset), 1.0

    def _compute_sharded_emb(
        self,
        max_seq_len: int,
        offset: int,
        packed_seq: bool,
        cp_group: torch.distributed.ProcessGroup | None,
    ) -> tuple[Tensor, float]:
        emb, scale = self._get_emb_and_scale(max_seq_len, offset)
        if cp_group is not None and cp_group.size() > 1 and not packed_seq:
            emb = get_pos_emb_on_this_cp_rank(emb, 0, cp_group)
        return emb, scale

    def _get_cached_emb(
        self,
        max_seq_len: int,
        offset: int,
        packed_seq: bool,
        cp_group: torch.distributed.ProcessGroup | None,
    ) -> tuple[Tensor, float]:
        """Cache eager embeddings and transfer capture-time ownership to the graph manager."""
        if cp_group is None:
            cp_group = self.cp_group

        self._move_tracked_tensor_to_cuda()
        device, emb_dtype = self._cache_device_and_dtype()
        key = RotaryCacheKey.from_params(
            self._get_cache_owner(),
            "emb",
            {
                "seq_len": max_seq_len,
                "offset": offset,
                "packed_seq": packed_seq,
                "cp_group": cp_group,
                "device": device,
                "dtype": emb_dtype,
            },
        )
        return self._cache.get(
            key,
            seq_len=max_seq_len,
            compute=lambda: self._compute_sharded_emb(max_seq_len, offset, packed_seq, cp_group),
            tensors_fn=lambda item: (item[0],),
        )

    def _apply_scaling(
        self,
        freqs,
        factor=8,
        low_freq_factor=1,
        high_freq_factor=4,
        original_max_position_embeddings=8192,
    ):
        # This implementation is adapted from:
        # https://github.com/huggingface/transformers/blob/2a5a6ad18aa22e98429bb5ecb880660328030ea0/src/transformers/modeling_rope_utils.py#L303-L343

        factor = factor  # `8` in the original implementation
        low_freq_factor = low_freq_factor  # `1` in the original implementation
        high_freq_factor = high_freq_factor  # `4` in the original implementation
        old_context_len = original_max_position_embeddings  # `8192` in the original implementation

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor

        wavelen = 2 * math.pi / freqs
        # wavelen < high_freq_wavelen: do nothing
        # wavelen > low_freq_wavelen: divide by factor
        inv_freq_llama = torch.where(wavelen > low_freq_wavelen, freqs / factor, freqs)
        # otherwise: interpolate between the two, using a smooth factor
        smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        smoothed_inv_freq = (
            1 - smooth_factor
        ) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
        is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
        inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)

        return inv_freq_llama

    def get_freqs_non_repeated(self, max_seq_len: int, offset: int = 0) -> Tensor:
        """Generates matrix of frequencies based on positions in the sequence,
        used to create positional encodings"""
        seq = (
            torch.arange(max_seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
            + offset
        )

        if self.seq_len_interpolation_factor is not None:
            seq *= 1 / self.seq_len_interpolation_factor

        freqs = torch.outer(seq, self.inv_freq)  # [seq len, dim]

        return freqs

    def _move_tracked_tensor_to_cuda(self, attr: str | None = None) -> None:
        attrs = (
            (attr,) if attr is not None else getattr(self, "_cache_tracked_attrs", ("inv_freq",))
        )
        owner = None
        for name in attrs:
            tensor = getattr(self, name, None)
            if isinstance(tensor, Tensor) and tensor.device.type == 'cpu':
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        f"{type(self).__name__}.{name} is still on CPU during CUDA graph capture; "
                        "run at least one eager warmup step before capture or disable "
                        "use_cpu_initialization."
                    )
                if owner is None:
                    owner = self._ensure_cache_owner()
                was_unmodified = owner is not None and owner.is_attr_unmodified(self, name)
                with torch.inference_mode(False):
                    moved = tensor.to(device=torch.cuda.current_device())
                setattr(self, name, moved)
                if was_unmodified:
                    owner.refresh_attr(name, moved)

    def get_cos_sin(self, max_seq_len: int, offset: int = 0) -> tuple[Tensor, Tensor]:
        """Cosine and sine values for RoPE are precomputed for all positions up to the maximum
        sequence length"""
        # Match get_emb(): CPU initialization defers this persistent tensor's
        # device transfer until its first inference forward.
        self._move_tracked_tensor_to_cuda("inv_freq")
        freqs = self.get_freqs_non_repeated(max_seq_len, offset)
        cos = torch.cos(freqs)
        sin = torch.sin(freqs)
        return cos, sin

    def get_emb(self, max_seq_len: int, offset: int = 0) -> Tensor:
        """Forward pass of RoPE embedding before CP sharding.

        Args:
            max_seq_len (int): Maximum size of sequence
            offset (int, optional): RoPE offset. Defaults to 0.

        Returns:
            Tensor: Embeddings after applying RoPE.
        """
        self._move_tracked_tensor_to_cuda("inv_freq")

        freqs = self.get_freqs_non_repeated(max_seq_len, offset)
        # first part even vector components, second part odd vector components,
        #  2 * dim in dimension size
        if not self.rotary_interleaved:
            emb = torch.cat((freqs, freqs), dim=-1)
        else:
            emb = torch.stack((freqs.view(-1, 1), freqs.view(-1, 1)), dim=-1).view(
                freqs.shape[0], -1
            )
        # emb [seq_length, .., dim]
        emb = emb[:, None, None, :]
        return emb

    @internal_api
    def forward(
        self,
        max_seq_len: int,
        offset: int = 0,
        packed_seq: bool = False,
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> Tensor:
        """Forward pass of RoPE embedding.

        Args:
            max_seq_len (int): Maximum size of sequence
            offset (int, optional): RoPE offset. Defaults to 0.
            packed_seq (bool, optional): Whether to use packed sequence. Defaults to False.
            cp_group (torch.distributed.ProcessGroup, optional): Context parallel group.
                Defaults to None.

        Returns:
            Tensor: Embeddings after applying RoPE.
        """
        return self._get_cached_emb(max_seq_len, offset, packed_seq, cp_group)[0]

    def _normalize_cos_sin_mscale(self, mscale: Optional[float]) -> Optional[float]:
        del mscale  # base class has no concentration factor
        return None

    def _compute_cos_sin(
        self, emb: Tensor, scale: float, dtype: torch.dtype, mscale: Optional[float] = None
    ) -> tuple[Tensor, Tensor]:
        del scale, mscale
        return emb.cos().to(dtype).contiguous(), emb.sin().to(dtype).contiguous()

    def get_cached_cos_sin(
        self, seq_len, offset=0, dtype=None, packed_seq=False, cp_group=None, mscale=None
    ):
        """Get cached cos and sin values.

        The cache is shared across identically-configured instances of the class
        and rebuilt on first use or whenever ``seq_len`` grows beyond the cached
        length, or any of ``offset`` / ``dtype`` / ``packed_seq`` / ``cp_group``
        changes. ``YarnRotaryEmbedding`` also bakes its concentration factor into
        the cached cos/sin (controlled by ``mscale``); for the base class without
        a concentration factor the argument is accepted-and-ignored for API
        uniformity.
        """
        if dtype is None:
            dtype = torch.get_default_dtype()
        if cp_group is None:
            cp_group = self.cp_group

        self._move_tracked_tensor_to_cuda()
        device, emb_dtype = self._cache_device_and_dtype()
        owner = self._get_cache_owner()
        cp_sharded = cp_group is not None and cp_group.size() > 1 and not packed_seq
        normalized_mscale = self._normalize_cos_sin_mscale(mscale)

        cos_sin_key = RotaryCacheKey.from_params(
            owner,
            "cos_sin",
            {
                # Zigzag CP sharding depends on exact seq_len so entries cannot be sliced.
                "seq_len": seq_len if cp_sharded else None,
                "offset": offset,
                "packed_seq": packed_seq,
                "cp_group": cp_group,
                "device": device,
                "emb_dtype": emb_dtype,
                "dtype": dtype,
                "mscale": normalized_mscale,
            },
        )
        emb_key = RotaryCacheKey.from_params(
            owner,
            "emb",
            {
                "seq_len": seq_len,
                "offset": offset,
                "packed_seq": packed_seq,
                "cp_group": cp_group,
                "device": device,
                "dtype": emb_dtype,
            },
        )

        uses_default_forward = getattr(type(self).forward, "_is_default_rotary_forward", False)

        def _compute_cos_sin() -> tuple[Tensor, Tensor]:
            if not uses_default_forward:
                # Preserve subclass forward() overrides (e.g. phase adjustments).
                result = self.forward(seq_len, offset, packed_seq=packed_seq, cp_group=cp_group)
                if isinstance(result, tuple):
                    emb, scale = result
                else:
                    emb, scale = result, 1.0
                register_capture_constant(emb)
            else:
                cached_emb = self._cache.peek(emb_key)
                if cached_emb is not None:
                    emb, scale = cached_emb
                    register_capture_constant(emb)
                else:
                    emb, scale = self._compute_sharded_emb(seq_len, offset, packed_seq, cp_group)
            return self._compute_cos_sin(emb, scale, dtype, mscale=normalized_mscale)

        slice_fn = None if cp_sharded else (lambda pair, n: (pair[0][:n, ...], pair[1][:n, ...]))
        return self._cache.get(
            cos_sin_key,
            seq_len=seq_len,
            compute=_compute_cos_sin,
            tensors_fn=lambda pair: pair,
            slice_fn=slice_fn,
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.pop(f'{prefix}inv_freq', None)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def get_rotary_seq_len(
        self,
        inference_context: BaseInferenceContext,
        transformer: TransformerBlock,
        transformer_input: Tensor,
        transformer_config: TransformerConfig,
        packed_seq_params: Optional[PackedSeqParams] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
    ) -> int:
        """Function to get the rotary sequence length.

        Args:
            inference_context : Used during Inference time
            transformer (TransformerBlock): The transformer block (decoder/encoder) used
                by the model
            transformer_input (Tensor): Input tensor to the transformer
            transformer_config (TransformerConfig): Transformer config used by the model
            packed_seq_params (PackedSeqParams): Packed sequence params

        Returns:
            int: The rotary sequence length
        """

        inference_context = deprecate_inference_params(inference_context, inference_params)

        if packed_seq_params is not None:
            # max_seqlen are the max sequence length in the packed sequence before being divived
            # by the tp and cp size.
            if packed_seq_params.cp_layout_views is not None:
                views = packed_seq_params.cp_layout_views
                return max(
                    views.contiguous.max_seqlen_q,
                    views.contiguous.max_seqlen_kv,
                    views.zigzag.max_seqlen_q,
                    views.zigzag.max_seqlen_kv,
                )
            return max(packed_seq_params.max_seqlen_q, packed_seq_params.max_seqlen_kv)
        elif inference_context is not None:
            # Dynamic MTP forwards can stage unpublished lookahead beyond the logical
            # request limit. The context exposes the complete position-bearing bound.
            context_max_seq_len = inference_context.max_sequence_length_for_model
            input_seq_len = 0
            if transformer_input is not None:
                input_seq_len = transformer_input.size(0)
            elif transformer is not None and transformer.input_tensor is not None:
                input_seq_len = transformer.input_tensor.size(0)
            rotary_seq_len = max(context_max_seq_len, input_seq_len)
        else:
            if transformer is not None and transformer.input_tensor is not None:
                rotary_seq_len = transformer.input_tensor.size(0)
            else:
                rotary_seq_len = transformer_input.size(0)

            if transformer_config.sequence_parallel:
                rotary_seq_len *= transformer_config.tensor_model_parallel_size

        rotary_seq_len *= transformer_config.context_parallel_size

        return rotary_seq_len


# Backward compatibility: both RotaryEmbedding.forward.cache_clear()
# and instance.forward.cache_clear() retain the former class-wide cache
# scope while protecting captured constants.
setattr(RotaryEmbedding.forward, "cache_clear", RotaryEmbedding.clear_cache)
setattr(RotaryEmbedding.forward, "cache_parameters", RotaryEmbedding.cache_parameters)
setattr(RotaryEmbedding.forward, "_is_default_rotary_forward", True)


class MultimodalRotaryEmbedding(nn.Module):
    """Multimodal Rotary Embedding for language model.
    Based on https://github.com/alibaba/Pai-Megatron-Patch/blob/
    efa5a752e845267936db9ae7df1b6aba92e9ff9a/megatron_patch/model/qwen2_vl/rotary_pos_embedding.py
    Copyright (c) 2025 alibaba/Pai-Megatron-Patch. Apache 2.0 license.

    Args:
        kv_channels (int): Projection weights dimension in multi-head attention. Obtained
            from transformer config
        rotary_percent (float): Percent of rotary dimension to use for rotary position
            embeddings.
        rotary_interleaved (bool, optional): If True, interleaved rotary position embeddings.
            Defaults to False.
        seq_len_interpolation_factor (float, optional): scale of linearly interpolating RoPE
            for longer sequences. The value must be a float larger than 1.0. Defaults to None
        rotary_base (int, optional): Base period for rotary position embeddings. Defaults to
            10000.
    """

    def __init__(
        self,
        kv_channels: int,
        rotary_percent: float,
        rotary_interleaved: bool = False,
        seq_len_interpolation_factor: Optional[float] = None,
        rotary_base: int = 10000,
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> None:
        super().__init__()

        dim = kv_channels
        if rotary_percent < 1.0:
            dim = int(dim * rotary_percent)
        self.rotary_interleaved = rotary_interleaved

        self.seq_len_interpolation_factor = seq_len_interpolation_factor
        self.inv_freq = 1.0 / (
            rotary_base
            ** (
                torch.arange(0, dim, 2, dtype=torch.float32, device=torch.cuda.current_device())
                / dim
            )
        )
        if cp_group is None:
            warn_global_process_group_fallback(type(self).__name__, "cp_group")
            cp_group = parallel_state.get_context_parallel_group(check_initialized=False)
        self.cp_group = cp_group

    def forward(
        self,
        position_ids: torch.Tensor,
        mrope_section: List[int],
        packed_seq: bool = False,
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> Tensor:
        """Forward pass of multimodal RoPE embedding.

        Args:
            position_ids (torch.Tensor): A postion_id tensor with shape [3, batchsize, seqlens]
            mrope_section (list[int]): Multimodal rope section is for channel dimension of temporal,
                height and width in rope calculation.
            packed_seq (bool, optional): Whether input uses packed THD sequences. When True, skip
                the early CP slice so `_apply_rotary_pos_emb_thd` can index full-sequence positions
                (same gate as RotaryEmbedding). Defaults to False.
            cp_group (torch.distributed.ProcessGroup, optional): Context parallel group.
                Defaults to None.

        Returns:
            Tensor: Embeddings after applying RoPE.
        """
        seq = position_ids.to(device=self.inv_freq.device, dtype=self.inv_freq.dtype)

        if self.seq_len_interpolation_factor is not None:
            seq *= 1 / self.seq_len_interpolation_factor

        # shape (3, bs, seq_length, dim)
        freqs = seq[..., None].float() * self.inv_freq
        # first part even vector components, second part odd vector components,
        #  2 * dim in dimension size
        if not self.rotary_interleaved:
            emb = torch.cat((freqs, freqs), dim=-1)  # shape (3, bs, seq_length, 2 * dim)
        else:
            bs = freqs.shape[1]
            emb = torch.stack((freqs.view(3, bs, -1, 1), freqs.view(3, bs, -1, 1)), dim=-1).view(
                3, bs, freqs.shape[0], -1
            )

        # generate freqs with mrope_section
        # shape (bs, seq_length, 2 * dim)
        mrope_section = mrope_section * 2
        emb = torch.cat([m[i % 3] for i, m in enumerate(emb.split(mrope_section, dim=-1))], dim=-1)

        # shape (seq_length, bs, 1, 2 * dim)
        emb = emb[..., None, :].transpose(0, 1).contiguous()
        if cp_group is None:
            cp_group = self.cp_group
        # For packed THD, skip CP slicing here; _apply_rotary_pos_emb_thd owns CP position
        # mapping (same gate as RotaryEmbedding).
        if cp_group is not None and cp_group.size() > 1 and not packed_seq:
            # slice rotary_pos_emb along sequence dimension and select the parition of the current
            # CP rank
            emb = get_pos_emb_on_this_cp_rank(emb, 0, cp_group)
        return emb
