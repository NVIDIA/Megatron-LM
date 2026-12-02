# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from __future__ import annotations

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
from megatron.core.transformer.cuda_graphs import is_graph_capturing, register_capture_constant
from megatron.core.utils import deprecate_inference_params, internal_api

logger = logging.getLogger(__name__)


__all__ = ['RotaryEmbedding', 'MultimodalRotaryEmbedding']


@dataclass(frozen=True)
class _RotaryCacheKey:
    rotary_embedding: ReferenceType[RotaryEmbedding]
    seq_len: int
    offset: int
    packed_seq: bool
    cp_group: torch.distributed.ProcessGroup | None
    device: torch.device
    dtype: torch.dtype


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
        self.inv_freq = 1.0 / (
            rotary_base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )

        if rope_scaling:
            self.inv_freq = self._apply_scaling(self.inv_freq, factor=rope_scaling_factor)

        if cp_group is None:
            warn_global_process_group_fallback(type(self).__name__, "cp_group")
            cp_group = parallel_state.get_context_parallel_group(check_initialized=False)
        self.cp_group = cp_group

    @classmethod
    def _remove_expired_cache_entries(cls, _owner: ReferenceType[RotaryEmbedding]) -> None:
        """Release cached tensors when their embedding instance is destroyed."""
        for key in list(cls._embedding_cache):
            if key.rotary_embedding() is None:
                cls._embedding_cache.pop(key, None)

    @classmethod
    def clear_cache(cls) -> None:
        """Clear this class's ordinary cache; live CUDA graphs retain their constants."""
        cls._embedding_cache.clear()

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
        # CPU initialization defers frequency tensors' transfer until the first forward.
        device = self.inv_freq.device
        if device.type == "cpu":
            device = torch.device("cuda", torch.cuda.current_device())
        key = _RotaryCacheKey(
            ref(self, type(self)._remove_expired_cache_entries),
            max_seq_len,
            offset,
            packed_seq,
            cp_group,
            device,
            self.inv_freq.dtype,
        )
        capturing = torch.cuda.is_current_stream_capturing()
        graph_cache = (
            getattr(self, "_cuda_graph_rotary_embeddings", None)
            if is_graph_capturing() and getattr(self, "_cuda_graph_rotary_cache_active", False)
            else None
        )
        if graph_cache is not None:
            if key in graph_cache:
                emb, scale = graph_cache[key]
                register_capture_constant(emb)
                return emb, scale
            if capturing:
                raise RuntimeError(
                    "RoPE table was not prepared before CUDA graph stream capture: "
                    f"sequence length {max_seq_len}, offset {offset}."
                )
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

        if graph_cache is not None:
            graph_cache[key] = (emb, scale)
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

    def get_cos_sin(self, max_seq_len: int, offset: int = 0) -> (Tensor, Tensor):
        """Cosine and sine values for RoPE are precomputed for all positions up to the maximum
        sequence length"""
        if self.inv_freq.device.type == 'cpu':
            # Match get_emb(): CPU initialization defers this persistent tensor's
            # device transfer until its first inference forward.
            self.inv_freq = self.inv_freq.to(device=torch.cuda.current_device())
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
        if self.inv_freq.device.type == 'cpu':
            # move `inv_freq` to GPU once at the first micro-batch forward pass
            self.inv_freq = self.inv_freq.to(device=torch.cuda.current_device())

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

    def _set_cos_sin_cache(self, seq_len, offset, dtype, packed_seq=False, cp_group=None):
        """Materialize cached cos/sin tensors for ``[seq_len, ..., dim]``."""
        self.max_seq_len_cached = seq_len
        self.offset_cached = offset
        self.dtype_cached = dtype
        self.packed_seq_cached = packed_seq

        emb = self.forward(seq_len, offset, packed_seq=packed_seq, cp_group=cp_group)
        self.register_buffer("cos_cached", emb.cos().to(dtype).contiguous(), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype).contiguous(), persistent=False)

    def get_cached_cos_sin(
        self,
        seq_len,
        offset=0,
        dtype=torch.get_default_dtype(),
        packed_seq=False,
        cp_group=None,
        mscale=None,
    ):
        """Get cached cos and sin values.

        The cache is rebuilt on first use or whenever ``seq_len`` grows
        beyond the cached length, or any of ``offset`` / ``dtype`` /
        ``packed_seq`` changes from the previous call.
        ``YarnRotaryEmbedding`` overrides this to also bake its
        concentration factor into the cached cos/sin (controlled by
        ``mscale``); for the base class without a concentration
        factor the argument is accepted-and-ignored for API uniformity.
        """
        del mscale  # base class has no concentration factor
        if (
            not hasattr(self, "max_seq_len_cached")
            or seq_len > self.max_seq_len_cached
            or offset != self.offset_cached
            or dtype != self.dtype_cached
            or packed_seq != self.packed_seq_cached
        ):
            self._set_cos_sin_cache(seq_len, offset, dtype, packed_seq, cp_group)
        return (self.cos_cached[:seq_len, ...], self.sin_cached[:seq_len, ...])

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
                if getattr(transformer_config, 'enable_attention_residuals', False) and not getattr(
                    transformer, 'pre_process', False
                ):
                    # With attention residuals, non-first stages receive the
                    # depth-source payload: [num_slices * s, b, h]. Divide the
                    # slice count back out to recover the true sequence length.
                    # Under interleaved VPP every payload is padded to the same
                    # uniform width; otherwise the width is per-rank.
                    if transformer_config.virtual_pipeline_model_parallel_size is not None:
                        from megatron.core.transformer.attention_residual import (
                            attn_res_uniform_payload_slices,
                        )

                        num_slices = attn_res_uniform_payload_slices(transformer_config)
                    else:
                        from megatron.core import parallel_state
                        from megatron.core.transformer.attention_residual import (
                            attn_res_payload_slices_for_pp_rank,
                        )

                        num_slices = attn_res_payload_slices_for_pp_rank(
                            transformer_config, parallel_state.get_pipeline_model_parallel_rank()
                        )
                    assert rotary_seq_len % num_slices == 0, (
                        f"attention residual payload length {rotary_seq_len} is not "
                        f"divisible by the expected slice count {num_slices}"
                    )
                    rotary_seq_len //= num_slices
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
        interleaved_mrope (bool, optional): If True, use the interleaved T/H/W MRoPE layout
            (Qwen3.5-VL style). If False (default), use the original section-based layout
            (Qwen2-VL style).
    """

    def __init__(
        self,
        kv_channels: int,
        rotary_percent: float,
        rotary_interleaved: bool = False,
        seq_len_interpolation_factor: Optional[float] = None,
        rotary_base: int = 10000,
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
        interleaved_mrope: bool = False,
    ) -> None:
        super().__init__()

        dim = kv_channels
        if rotary_percent < 1.0:
            dim = int(dim * rotary_percent)
        self.rotary_interleaved = rotary_interleaved
        self.interleaved_mrope = interleaved_mrope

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

    @staticmethod
    def _apply_interleaved_mrope(freqs: Tensor, mrope_section: List[int]) -> Tensor:
        """Merge T/H/W frequency channels into a single interleaved vector.

        Converts from the per-channel outer-product layout ``(3, bs, seq_len, dim)``
        to the interleaved layout ``(bs, seq_len, dim)`` used by HF
        ``Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope`` (unified 2026-02-24)
        and Megatron-Bridge ``Qwen3VLMultimodalRotaryEmbedding``.

        H freqs occupy stride-3 positions ``{1, 4, 7, ...}`` and W freqs occupy
        ``{2, 5, 8, ...}``, while T freqs remain at ``{0, 3, 6, ...}``.
        """
        freqs_out = freqs[0].clone()  # start with T channel: shape (bs, seq_len, dim)
        for dim_idx, offset in enumerate((1, 2), start=1):  # H then W
            length = mrope_section[dim_idx] * 3
            idx = slice(offset, length, 3)
            freqs_out[..., idx] = freqs[dim_idx, ..., idx]
        return freqs_out

    def forward(
        self,
        position_ids: torch.Tensor,
        mrope_section: List[int],
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
        return_raw_freqs: bool = False,
        packed_seq: bool = False,
    ) -> Tensor:
        """Forward pass of multimodal RoPE embedding.

        Args:
            position_ids (torch.Tensor): A postion_id tensor with shape [3, batchsize, seqlens]
            mrope_section (list[int]): Multimodal rope section is for channel dimension of temporal,
                height and width in rope calculation.
            cp_group (torch.distributed.ProcessGroup, optional): Context parallel group.
                Defaults to None.
            return_raw_freqs (bool, optional): If True, return the raw per-axis frequencies with
                shape [3, batchsize, seqlens, dim / 2] for fused mRoPE application.
            packed_seq (bool, optional): Whether the sequence uses THD packing. Packed sequences
                keep full position frequencies because THD RoPE applies CP partitioning later.

        Returns:
            Tensor: Embeddings after applying RoPE, or raw per-axis frequencies when
            return_raw_freqs is True.
        """
        seq = position_ids.to(device=self.inv_freq.device, dtype=self.inv_freq.dtype)

        if self.seq_len_interpolation_factor is not None:
            seq *= 1 / self.seq_len_interpolation_factor

        # shape (3, bs, seq_length, dim)
        freqs = seq[..., None].float() * self.inv_freq

        if cp_group is None:
            cp_group = self.cp_group
        if return_raw_freqs:
            if cp_group is not None and cp_group.size() > 1 and not packed_seq:
                freqs = get_pos_emb_on_this_cp_rank(freqs, 2, cp_group)
            return freqs.contiguous()

        # first part even vector components, second part odd vector components,
        #  2 * dim in dimension size
        if self.interleaved_mrope:
            # Qwen3.5-VL: merge T/H/W with interleaved layout [T₀,H₀,W₀,T₁,H₁,W₁,...].
            # freqs becomes shape (bs, seq_length, dim).
            freqs = self._apply_interleaved_mrope(freqs, mrope_section)
            if not self.rotary_interleaved:
                emb = torch.cat((freqs, freqs), dim=-1)  # shape (bs, seq_length, 2 * dim)
            else:
                bs = freqs.shape[0]
                emb = torch.stack(
                    (freqs.reshape(bs, -1, 1), freqs.reshape(bs, -1, 1)), dim=-1
                ).view(bs, freqs.shape[1], -1)
        else:
            # Original section-based layout (Qwen2-VL style).
            if not self.rotary_interleaved:
                emb = torch.cat((freqs, freqs), dim=-1)  # shape (3, bs, seq_length, 2 * dim)
            else:
                bs = freqs.shape[1]
                emb = torch.stack(
                    (freqs.reshape(3, bs, -1, 1), freqs.reshape(3, bs, -1, 1)), dim=-1
                ).view(3, bs, freqs.shape[2], -1)
            # generate freqs with mrope_section: cycle T/H/W per section chunk
            mrope_section_doubled = list(mrope_section) * 2
            emb = torch.cat(
                [m[i % 3] for i, m in enumerate(emb.split(mrope_section_doubled, dim=-1))], dim=-1
            )  # shape (bs, seq_length, 2 * dim)

        # shape (seq_length, bs, 1, 2 * dim)
        emb = emb[..., None, :].transpose(0, 1).contiguous()
        # For packed THD, skip CP slicing here; _apply_rotary_pos_emb_thd owns CP position
        # mapping (same gate as RotaryEmbedding).
        if cp_group is not None and cp_group.size() > 1 and not packed_seq:
            # slice rotary_pos_emb along sequence dimension and select the parition of the current
            # CP rank
            emb = get_pos_emb_on_this_cp_rank(emb, 0, cp_group)
        return emb
