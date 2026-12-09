# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, ClassVar, List, Optional

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.packed_seq_params import PackedSeqParams

import logging
import math
from collections import OrderedDict
from dataclasses import dataclass
from weakref import ReferenceType, ref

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


__all__ = ['RotaryEmbedding', 'MultimodalRotaryEmbedding']


@dataclass(frozen=True)
class _RotarySpec:
    cls: type[RotaryEmbedding]
    params: tuple[tuple[str, Hashable], ...]

    @classmethod
    def from_params(
        cls, owner_cls: type[RotaryEmbedding], params: Mapping[str, Hashable]
    ) -> _RotarySpec:
        """Build an immutable, order-independent cache spec from config parameters."""
        return cls(owner_cls, tuple(sorted(params.items())))


@dataclass(frozen=True)
class _RotaryCacheKey:
    owner: Hashable
    seq_len: int
    offset: int
    packed_seq: bool
    cp_group: torch.distributed.ProcessGroup | None
    device: torch.device
    dtype: torch.dtype


@dataclass(frozen=True)
class _CosSinCacheKey:
    owner: Hashable
    offset: int
    packed_seq: bool
    cp_group: torch.distributed.ProcessGroup | None
    device: torch.device
    emb_dtype: torch.dtype
    dtype: torch.dtype
    mscale: float | None
    exact_seq_len: int | None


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
    CACHE_CAPACITY_FOR_NON_CG_EMBS = 32
    _embedding_cache: ClassVar[OrderedDict[_RotaryCacheKey, tuple[Tensor, float]]] = OrderedDict()
    _cos_sin_cache: ClassVar[OrderedDict[_CosSinCacheKey, tuple[int, Tensor, Tensor]]] = (
        OrderedDict()
    )
    _spec_owners: ClassVar[dict[Hashable, set[ReferenceType[RotaryEmbedding]]]] = {}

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
        # Create tracked frequencies outside inference mode so version tracking works
        # when models are constructed under torch.inference_mode().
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

        self._track_inv_freq()
        if type(self) is RotaryEmbedding:
            self._register_cache_spec(
                _RotarySpec.from_params(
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
                )
            )

    def _track_inv_freq(self) -> None:
        self._tracked_inv_freq = self.inv_freq
        self._tracked_inv_freq_version = self.inv_freq._version

    def _is_tracked_unmodified(self, tensor: Tensor, ref_attr: str, version_attr: str) -> bool:
        return (
            not tensor.is_inference()
            and getattr(self, ref_attr, None) is tensor
            and tensor._version == getattr(self, version_attr, -1)
        )

    def _register_cache_spec(self, spec: Hashable) -> None:
        cls = type(self)

        def _on_owner_gc(expired_ref: ReferenceType[RotaryEmbedding]) -> None:
            owners = cls._spec_owners.get(spec)
            if owners is None:
                return
            owners.discard(expired_ref)
            if not owners:
                cls._spec_owners.pop(spec, None)
                cls._evict_owner_entries(spec)

        owner_ref = ref(self, _on_owner_gc)
        cls._spec_owners.setdefault(spec, set()).add(owner_ref)
        self._cache_spec = spec
        self._cache_owner_ref = owner_ref

    def _get_cache_owner(self) -> Hashable:
        # Only share across unmodified instances of the exact class; subclasses or
        # instances with mutated inv_freq fall back to per-instance weakref keys.
        if type(self) is RotaryEmbedding and self._is_tracked_unmodified(
            self.inv_freq, "_tracked_inv_freq", "_tracked_inv_freq_version"
        ):
            return self._cache_spec
        return ref(self, type(self)._remove_expired_cache_entries)

    def _cache_device_and_dtype(self) -> tuple[torch.device, torch.dtype]:
        # CPU initialization defers frequency tensors' transfer until the first forward.
        device = self.inv_freq.device
        if device.type == "cpu":
            device = torch.device("cuda", torch.cuda.current_device())
        return device, self.inv_freq.dtype

    @classmethod
    def _evict_owner_entries(cls, owner: Hashable) -> None:
        for key in list(cls._embedding_cache):
            if key.owner == owner:
                cls._embedding_cache.pop(key, None)
        for key in list(cls._cos_sin_cache):
            if key.owner == owner:
                cls._cos_sin_cache.pop(key, None)

    @classmethod
    def _remove_expired_cache_entries(cls, _owner: ReferenceType[RotaryEmbedding]) -> None:
        """Release cached tensors when their embedding instance is destroyed."""
        for key in list(cls._embedding_cache):
            if isinstance(key.owner, ReferenceType) and key.owner() is None:
                cls._embedding_cache.pop(key, None)
        for key in list(cls._cos_sin_cache):
            if isinstance(key.owner, ReferenceType) and key.owner() is None:
                cls._cos_sin_cache.pop(key, None)

    @classmethod
    def clear_cache(cls) -> None:
        """Clear this class's ordinary caches; live CUDA graphs retain their constants."""
        cls._embedding_cache.clear()
        cls._cos_sin_cache.clear()

    @classmethod
    def cache_parameters(cls) -> dict[str, int | bool]:
        """Return legacy LRU parameters for the ordinary embedding cache."""
        return {"maxsize": cls.CACHE_CAPACITY_FOR_NON_CG_EMBS, "typed": False}

    def _get_emb_and_scale(self, max_seq_len: int, offset: int) -> tuple[Tensor, float]:
        """Compute an uncached embedding and its attention scaling factor."""
        return self.get_emb(max_seq_len, offset), 1.0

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

        device, emb_dtype = self._cache_device_and_dtype()
        key = _RotaryCacheKey(
            self._get_cache_owner(), max_seq_len, offset, packed_seq, cp_group, device, emb_dtype
        )

        capturing = torch.cuda.is_current_stream_capturing()
        if key in self._embedding_cache:
            emb, scale = self._embedding_cache[key]
            self._embedding_cache.move_to_end(key)
        else:
            # These constants must also be usable by training backward after rollout.
            # An inference tensor cannot be saved for backward, even without gradients.
            with torch.inference_mode(False), torch.no_grad():
                emb, scale = self._get_emb_and_scale(max_seq_len, offset)
                if cp_group is not None and cp_group.size() > 1 and not packed_seq:
                    emb = get_pos_emb_on_this_cp_rank(emb, 0, cp_group)
            # Capture allocations belong to a graph's pool and must not escape into
            # the ordinary cache, where they could outlive that graph or be reused by another.
            if not capturing:
                self._embedding_cache[key] = (emb, scale)
                if len(self._embedding_cache) > self.CACHE_CAPACITY_FOR_NON_CG_EMBS:
                    self._embedding_cache.popitem(last=False)

        register_capture_constant(emb)
        return emb, scale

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

    def _move_inv_freq_to_cuda(self) -> None:
        if self.inv_freq.device.type != 'cpu':
            return
        was_unmodified = self._is_tracked_unmodified(
            self.inv_freq, "_tracked_inv_freq", "_tracked_inv_freq_version"
        )
        with torch.inference_mode(False):
            self.inv_freq = self.inv_freq.to(device=torch.cuda.current_device())
        if was_unmodified:
            self._track_inv_freq()

    def get_cos_sin(self, max_seq_len: int, offset: int = 0) -> (Tensor, Tensor):
        """Cosine and sine values for RoPE are precomputed for all positions up to the maximum
        sequence length"""
        # Match get_emb(): CPU initialization defers this persistent tensor's
        # device transfer until its first inference forward.
        self._move_inv_freq_to_cuda()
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
        # move `inv_freq` to GPU once at the first micro-batch forward pass
        self._move_inv_freq_to_cuda()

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

        device, emb_dtype = self._cache_device_and_dtype()
        cp_sharded = cp_group is not None and cp_group.size() > 1 and not packed_seq
        owner = self._get_cache_owner()
        normalized_mscale = self._normalize_cos_sin_mscale(mscale)
        cos_sin_key = _CosSinCacheKey(
            owner=owner,
            offset=offset,
            packed_seq=packed_seq,
            cp_group=cp_group,
            device=device,
            emb_dtype=emb_dtype,
            dtype=dtype,
            mscale=normalized_mscale,
            # Zigzag CP sharding depends on exact seq_len so entries cannot be sliced.
            exact_seq_len=seq_len if cp_sharded else None,
        )

        capturing = torch.cuda.is_current_stream_capturing()
        cached = self._cos_sin_cache.get(cos_sin_key)
        if cached is not None and (cp_sharded or seq_len <= cached[0]):
            cached_seq_len, cos, sin = cached
            self._cos_sin_cache.move_to_end(cos_sin_key)
        else:
            emb_key = _RotaryCacheKey(
                owner=owner,
                seq_len=seq_len,
                offset=offset,
                packed_seq=packed_seq,
                cp_group=cp_group,
                device=device,
                dtype=emb_dtype,
            )
            with torch.inference_mode(False), torch.no_grad():
                cached_emb = self._embedding_cache.get(emb_key)
                if cached_emb is not None:
                    emb, scale = cached_emb
                else:
                    emb, scale = self._get_emb_and_scale(seq_len, offset)
                    if cp_sharded:
                        emb = get_pos_emb_on_this_cp_rank(emb, 0, cp_group)
                cos, sin = self._compute_cos_sin(emb, scale, dtype, mscale=normalized_mscale)

            cached_seq_len = seq_len
            if not capturing:
                self._cos_sin_cache[cos_sin_key] = (seq_len, cos, sin)
                self._cos_sin_cache.move_to_end(cos_sin_key)
                if len(self._cos_sin_cache) > self.CACHE_CAPACITY_FOR_NON_CG_EMBS:
                    self._cos_sin_cache.popitem(last=False)

        register_capture_constant(cos)
        register_capture_constant(sin)
        if cp_sharded or seq_len == cached_seq_len:
            return cos, sin
        return cos[:seq_len, ...], sin[:seq_len, ...]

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
