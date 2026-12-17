# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""V4.1 CSA2 training math with explicit, forward-local cross-layer sharing.

This uses the existing DSv4 attention wrapper, sparse attention kernels and native reference.
Ordinary indexer Top-K and chunked candidate scores also reuse DSv4 kernels.
Candidate-aware Reindex and indexer loss use indexed kernels. Compressor projections
use the model dtype outside FP8/FP4 contexts; gated pooling accumulates in FP32.
Shared graph tensors belong to one stack forward and are passed explicitly; modules retain
no activation state or inference caches.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from megatron.core.component_nvtx import component
from megatron.core.env_flags import env_flag
from megatron.core.fp8_utils import get_fp8_disabled_context
from megatron.core.fusions.fused_mla_yarn_rope_apply import fused_mla_rope_inplace
from megatron.core.ops._backends import require
from megatron.core.ops.attention.csa.compressor_projection import compact_cp_projection
from megatron.core.ops.attention.csa.cudnn_pooling import get_cudnn_r2_pool
from megatron.core.ops.attention.csa.output_rope import OutputRopeParams
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import async_gather_from_sequence_parallel_region
from megatron.core.transformer.attention import QKVLayout
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.csa import (
    CompressedSparseAttentionSubmodules,
    CompressorSubmodules,
    _apply_rope,
    _compute_unfused_csa_non_compressed_lse,
    get_window_topk_idxs,
    unfused_compressed_sparse_attn,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    csa2_kv_gather,
    packed_layout,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
    compute_dsa_indexer_loss,
)
from megatron.core.transformer.experimental_attention_variant.dsa_kernels import (
    use_fused_dsa_kernels,
)
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.utils import get_pg_size

from .csa_utils import csa2_early_compressor
from .csa_utils.csa2_candidates import (
    CSA2CandidateBlocks,
    candidate_blocks_from_scores,
    fused_candidate_blocks,
)
from .csa_utils.csa2_context_parallel import CSA2CPCompressionLayout
from .csa_utils.csa2_indexer import (
    CSA2IndexerInputs,
    fused_candidate_topk,
    fused_compact_topk,
    fused_csa2_indexer_loss,
    fused_csa2_indexer_sparse_attn,
    prepare_csa2_indexer_inputs,
)
from .csa_utils.csa2_shared_layouts import (
    SHARED_CP_LAYOUT,
    shared_compression_layout,
    shared_cp_compression_layout,
    shared_projection_maps,
)
from .csa_utils.csa2_shared_state import (
    CSA2SharedStatePlan,
    gather_shared_state,
    scatter_shared_state,
)
from .csa_utils.fused_sparse_attention import (
    _compact_flat_topk_idxs,
    build_flat_topk_idxs,
    csa_sparse_attn,
)
from .csa_utils.packed_sparse_attention import SparseIndexMetadata
from .csa_utils.packed_sparse_attention import csa_sparse_attn as packed_csa_sparse_attn
from .csa_utils.packed_sparse_attention import get_flash_mla_topk_alignment
from .csa_utils.thd_utils import (
    COPY_KERNELS,
    FUSED_GROUP_MASKS,
    FUSED_PAD_MASK,
    SPARSE_PAD_ZERO,
    CSA2THDCompressionLayout,
    CSA2THDLayout,
    build_csa2_thd_layout,
    copy_into_,
    get_thd_token_metadata,
    get_window_topk_idxs_thd,
    mask_group_rows,
    mask_padding_rows,
    padding_rows,
    zero_padding_rows_,
)

# MCORE_CSA2_REUSE_INDICES=1 (opt-in; read once at import) computes the attention metadata that
# several layers share once instead of in every layer; every output and gradient stays
# bit-identical. Each consumer of an index source (its Full/Reindex owner and the Reuse layers
# after it) receives the source's compact attention indices, lengths and THD padding mask and,
# built by the first consumer that needs them, the indices padded and clamped for the kernels,
# the backward's lengths and the padding-row list (packed_sparse_attention.SparseIndexMetadata),
# so the Reuse layers no longer compact the already compact indices again (cuDNN compactify)
# nor rebuild the padding-row list, whose cumsum/scatter/argmax chain includes a
# torch._assert_async. forward() also builds the padding-row list of the packed layout once per
# CSA2State, for zeroing the query and key padding rows of every layer.
REUSE_INDICES = env_flag("MCORE_CSA2_REUSE_INDICES", False)
# MCORE_CSA2_SHARED_KV=1 (opt-in; read once at import) gives the layers that attend to the same
# shared global KV one KV buffer, [local rows; global rows], instead of concatenating local and
# global KV in every layer's forward and again in its backward. The first consumer writes the
# global KV into the tail once per KV source; every forward and backward then copies only its
# own local KV (a few MiB) into the head before its kernel (packed_sparse_attention.
# CSASharedKVSparseAttnFunc). The kernels read the same values and the gradient splits as the
# concatenation's, so results stay bit-identical. Costs one buffer of the global KV's size per
# KV source while its consumers' backward is outstanding (CSA2State.shared_kv_buffer).
SHARED_KV = env_flag("MCORE_CSA2_SHARED_KV", False)


@component("pad_mask")
def _zero_padding_rows(invalid: torch.Tensor, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Zero THD padding rows out of place (``invalid`` broadcasts over each tensor)."""
    return tuple(t.masked_fill(invalid, 0) for t in tensors)


@component("pad_mask")
def _mask_padding_rows(
    valid_rows: torch.Tensor, *tensors: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """:func:`_zero_padding_rows` of ``~valid_rows`` (flags of dim 0) with one kernel per tensor
    and direction (MCORE_CSA2_FUSED_PAD_MASK); the same bits."""
    return tuple(mask_padding_rows(t, valid_rows) for t in tensors)


@component("pad_mask")
def _zero_padding_rows_inplace(
    valid_rows: torch.Tensor,
    *tensors: torch.Tensor,
    rows: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Zero THD padding rows (``valid_rows`` flags dim 0).

    With MCORE_CSA2_SPARSE_PAD_ZERO (the default) and contiguous tensors, only those rows
    are written, in place; otherwise each tensor is masked out of place. ``rows`` is the
    padding-row list of ``~valid_rows`` if it was already built (CSA2State.token_padding_rows).
    """
    if SPARSE_PAD_ZERO and all(t.is_contiguous() for t in tensors):
        if rows is not None:
            return zero_padding_rows_(None, *tensors, rows=rows)
        return zero_padding_rows_(~valid_rows, *tensors)
    return tuple(t.masked_fill(~valid_rows.view(-1, *[1] * (t.ndim - 1)), 0) for t in tensors)


@dataclass
class CSA2State:
    """Shared attention tensors for one stack forward.

    Source layer IDs are zero-based, matching the configuration. ``global_indices`` uses
    compressed positions (per-batch for SBHD, physical packed rows for THD, and -1 for
    unavailable positions), never offsets into a consumer's concatenated local/global KV
    tensor. ``candidates`` keeps sequence-local block IDs and counts, without a dense mask.
    Float tensors retain their autograd graph,
    so every consumer contributes to its Full owner's gradient. Create a fresh state for each
    forward, including when another microbatch's backward is still outstanding.
    Under CP, queries and selections stay local while canonical shared K spans
    all ranks. An optional local-consumer plan keeps K partitioned outside its
    use interval; the consumer's gather edge receives every local gradient.

    The fused path packs global/indexer K once per Full owner. ``fused_indices``
    contains compact physical addresses for batch-major local+global KV, with
    ``fused_topk_length`` selecting each row's valid prefix. Reuse consumers share
    both buffers; a new index source invalidates them. They are immutable and
    belong to this forward, just like the logical sharing tensors above.
    """

    attention_layer_ids: frozenset[int] | None = None
    global_kv: torch.Tensor | None = None
    indexer_k: torch.Tensor | None = None
    global_kv_flat: torch.Tensor | None = None
    indexer_k_flat: torch.Tensor | None = None
    fused_indices: torch.Tensor | None = None
    fused_topk_length: torch.Tensor | None = None
    fused_q_padding_mask: torch.Tensor | None = None
    fused_window_size: int | None = None
    fused_halo_size: int = 0
    # Packed windows depend on the layout, window and halo sizes, so Full/Reindex
    # sources can share this optional loss buffer independently of their Top-K.
    fused_window_indices: torch.Tensor | None = None
    global_indices: torch.Tensor | None = None
    candidates: CSA2CandidateBlocks | None = None
    kv_source_layer: int | None = None
    index_source_layer: int | None = None
    candidate_source_layer: int | None = None
    sequence_length: int | None = None
    batch_size: int | None = None
    device: torch.device | None = None
    dtype: torch.dtype | None = None
    last_layer: int | None = None
    thd_layout: CSA2THDLayout | None = None
    compressed_layout: CSA2THDCompressionLayout | None = None
    # Layer graphs export the objective and attach its backward scaler outside
    # capture. A zero gradient on an unused hidden output must not inject aux loss.
    defer_indexer_loss: bool = False
    indexer_loss: torch.Tensor | None = None
    # Static local-consumer layout; tensor boundaries can carry CP shards. These
    # host flags describe representation, never data-dependent routing or grads.
    shared_state_plan: CSA2SharedStatePlan | None = None
    shared_state_sharded_fields: frozenset[str] = frozenset()
    # Built on first use and shared by later layers of this forward (see index_metadata,
    # shared_kv_buffer and token_padding_rows); each is rebuilt when its source changes.
    # They belong to this state object: V41StateCodec.restore creates a fresh state at graph,
    # pipeline and recompute boundaries, whose layers rebuild them.
    fused_index_metadata: SparseIndexMetadata | None = None
    fused_kv_owner: int | None = None
    fused_kv_buffer: torch.Tensor | None = None
    fused_kv_buffer_source: torch.Tensor | None = None
    token_pad_rows: tuple[torch.Tensor, torch.Tensor] | None = None

    def attention_kwargs(self, layer_number: int | None = None) -> dict[str, Any]:
        """Supply state only to this component's declared attention consumers."""
        if layer_number is not None and self.attention_layer_ids is not None:
            if layer_number - 1 not in self.attention_layer_ids:
                return {}
        return {"csa2_state": self}

    def recompute_boundary_tensors(self) -> tuple[torch.Tensor, ...]:
        """Guard shared-K consumers even if the local attention output is unused."""
        return tuple(tensor for tensor in (self.global_kv, self.indexer_k) if tensor is not None)

    def prepare_fused_kv(self) -> None:
        """Pack materialized shared K for attention, retaining its autograd graph."""
        if (
            self.global_kv is not None
            and self.global_kv_flat is None
            and 'global_kv' not in self.shared_state_sharded_fields
        ):
            self.global_kv_flat = (
                self.global_kv.transpose(0, 1).reshape(-1, self.global_kv.shape[-1]).contiguous()
            )
        if (
            self.indexer_k is not None
            and self.indexer_k_flat is None
            and 'indexer_k' not in self.shared_state_sharded_fields
        ):
            self.indexer_k_flat = (
                self.indexer_k.transpose(0, 1).reshape(-1, self.indexer_k.shape[-1]).contiguous()
            )

    def prepare_shared_tensors(self, layer_idx, cp_group) -> None:
        """Restore only this layer's first local KV/K uses, inside attention capture.

        The full tensor remains a graph-connected boundary value until its last
        local consumer. Reuse layers never materialize a forwarded indexer K.
        """
        plan = self.shared_state_plan
        if plan is None or not plan.enabled:
            return
        for key in ('global_kv', 'indexer_k'):
            if not plan.needs_gather(key, layer_idx):
                continue
            tensor = getattr(self, key)
            if tensor is None:
                continue  # The attention ownership check reports missing fields.
            if key not in self.shared_state_sharded_fields:
                raise ValueError(f'CSA2 first consumer expected a CP shard for {key}')
            if self.compressed_layout is None:
                raise ValueError('CSA2 CP shared state requires a packed compressed layout')
            full_shape = (self.compressed_layout.capacity, *tensor.shape[1:])
            setattr(self, key, gather_shared_state(tensor, full_shape, cp_group))
            setattr(self, f'{key}_flat', None)
            self.shared_state_sharded_fields = self.shared_state_sharded_fields - {key}

    def finish_shared_tensors(self, layer_idx, cp_group) -> None:
        """Export shards after attention and indexer loss finish reading full keys."""
        plan = self.shared_state_plan
        if plan is None or not plan.enabled:
            return
        for key in ('global_kv', 'indexer_k'):
            if not plan.needs_scatter(key, layer_idx):
                continue
            setattr(self, key, scatter_shared_state(getattr(self, key), cp_group))
            setattr(self, f'{key}_flat', None)
            self.shared_state_sharded_fields = self.shared_state_sharded_fields | {key}
            if key == 'global_kv':
                # MCORE_CSA2_SHARED_KV: this was the full KV's last local consumer. Drop the
                # state's buffer over it (the consumers' attention keeps what its backward reads)
                # so that the state carries only the shard from here on.
                self.fused_kv_buffer = self.fused_kv_buffer_source = None

    def index_metadata(self) -> SparseIndexMetadata:
        """The current index source's compact attention indices, with the tensors the attention
        Functions derive from them, shared by all its consumers (MCORE_CSA2_REUSE_INDICES)."""
        metadata = self.fused_index_metadata
        if (
            metadata is None
            or metadata.indices is not self.fused_indices
            or metadata.topk_length is not self.fused_topk_length
            or metadata.q_padding_mask is not self.fused_q_padding_mask
        ):
            metadata = SparseIndexMetadata(
                self.fused_indices, self.fused_topk_length, self.fused_q_padding_mask
            )
            self.fused_index_metadata = metadata
        return metadata

    def shared_kv_buffer(self, local: torch.Tensor) -> torch.Tensor | None:
        """KV buffer ``[local rows; global rows]`` of the current KV source (MCORE_CSA2_SHARED_KV).

        Its tail holds ``global_kv_flat``, copied once per KV source (and local row count) by the
        first consumer; each consumer's attention Function writes its own local KV into the head.
        Returns None, and the caller concatenates as before, when the KV source did not run in
        this state (a state restored at a graph or recompute boundary, which later layers do not
        share, so a buffer would only add a copy of the global KV per layer), or when ``local``
        cannot share a buffer with the global KV (where torch.cat would promote or reject it).
        """
        flat = self.global_kv_flat
        if (
            self.fused_kv_owner is None
            or self.fused_kv_owner != self.kv_source_layer
            or local.ndim != 2
            or flat.ndim != 2
            or local.shape[1] != flat.shape[1]
            or local.dtype != flat.dtype
            or local.device != flat.device
        ):
            return None
        rows = local.shape[0] + flat.shape[0]
        buffer = self.fused_kv_buffer
        if buffer is None or self.fused_kv_buffer_source is not flat or buffer.shape[0] != rows:
            buffer = flat.new_empty((rows, flat.shape[1]))
            # MCORE_CSA2_COPY_KERNELS: a copy kernel instead of a memcpy node.
            copy_into_(buffer[local.shape[0] :], flat.detach())
            self.fused_kv_buffer, self.fused_kv_buffer_source = buffer, flat
        return buffer

    def token_padding_rows(self, layout: CSA2THDLayout) -> tuple[torch.Tensor, torch.Tensor]:
        """Padding-row list of this forward's packed layout, built by the first layer that asks
        (MCORE_CSA2_REUSE_INDICES). All layers of one forward share the layout's values
        (validate_forward rejects a state reused across forwards or layouts)."""
        if self.token_pad_rows is None:
            self.token_pad_rows = padding_rows(~layout.valid_tokens)
        return self.token_pad_rows

    def validate_forward(
        self, layer_idx: int, query: torch.Tensor, *, thd_layout: CSA2THDLayout | None = None
    ) -> None:
        """Reject reuse across forwards or incompatible sequence/batch layouts."""
        if self.last_layer is not None and layer_idx <= self.last_layer:
            raise ValueError(
                "CSA2State layers must run in increasing order; create a fresh CSA2State "
                "for each stack forward."
            )
        if thd_layout is not None:
            if query.ndim != 3 or query.shape[0] != thd_layout.total_tokens:
                raise ValueError(
                    "CSA2 THD queries must have shape [total_tokens, heads, head_dim]."
                )
            if query.device != thd_layout.valid_tokens.device:
                raise ValueError("CSA2 THD queries and layout must be on the same device.")
            sequence_length, batch_size = query.shape[0], 1
        else:
            sequence_length, batch_size = query.shape[:2]
        if self.sequence_length is None:
            self.sequence_length, self.batch_size = sequence_length, batch_size
            self.device, self.dtype = query.device, query.dtype
            self.thd_layout = thd_layout
        elif (sequence_length, batch_size, query.device, query.dtype) != (
            self.sequence_length,
            self.batch_size,
            self.device,
            self.dtype,
        ):
            raise ValueError(
                "CSA2State sequence length, batch size, device and dtype must match this "
                "forward; create a fresh CSA2State for each stack forward."
            )
        elif (self.thd_layout is None) != (thd_layout is None):
            raise ValueError("CSA2State cannot mix packed and unpacked layouts in one forward.")
        elif thd_layout is not None and self.thd_layout is not thd_layout:
            self.thd_layout.validate_layout(thd_layout)


def csa2_source_layers(config: "MLATransformerConfig", layer: int) -> tuple[int | None, int | None]:
    """Resolve the original Full/Reindex source rule once for math and adapters."""
    if not config.csa_compress_ratios[layer]:
        return None, None
    return tuple(
        max(source for source in sources if source <= layer)
        for sources in (config.csa2_kv_source_layers, config.csa2_index_source_layers)
    )


def apply_csa2_thd_rope(x, rotary_pos_emb, config, layout, cp_group, *, rotary_dtype=None):
    """Rotate physical packed rows at their original document-relative positions."""
    from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd

    compressed = isinstance(layout, CSA2THDCompressionLayout)
    valid = layout.valid_groups if compressed else layout.valid_tokens
    length = layout.max_seqlen * (layout.ratio if compressed else 1)
    if x.shape[0] == 0:
        return x
    if config.apply_rope_fusion:
        cos, sin = rotary_pos_emb.get_cached_cos_sin(
            max(length, 1), dtype=rotary_dtype or x.dtype, packed_seq=True, mscale=1.0
        )
        batch_axis = x.ndim == 4 and x.shape[1] == 1
        output = fused_mla_rope_inplace(
            x.squeeze(1) if batch_axis else x,
            cos,
            sin,
            x.shape[-1] - config.qk_pos_emb_head_dim,
            config.qk_pos_emb_head_dim,
            cu_seqlens_q=layout.cu_seqlens_padded,
            remove_interleaving=True,
            position_ids=layout.position_ids,
        )
        output = output.unsqueeze(1) if batch_axis else output
    else:
        frequencies = rotary_pos_emb(max(length, 1), packed_seq=True)
        if isinstance(frequencies, tuple):
            frequencies = frequencies[0]
        frequencies = frequencies.index_select(0, layout.position_ids.long())
        content, rotary = torch.split(
            x, [x.shape[-1] - config.qk_pos_emb_head_dim, config.qk_pos_emb_head_dim], -1
        )
        rotary = _apply_rotary_pos_emb_bshd(
            rotary,
            frequencies,
            rotary_interleaved=config.rotary_interleaved,
            mla_rotary_interleaved=True,
            mla_output_remove_interleaving=True,
            mscale=1.0,
        )
        output = torch.cat((content, rotary), -1)
    if FUSED_GROUP_MASKS:
        # One MaskRows kernel each way instead of masked_fill's memcpy node and pass.
        return mask_group_rows(output, valid)
    return output.masked_fill(~valid.reshape(-1, *([1] * (x.ndim - 1))), 0)


def select_candidate_blocks(
    logits: torch.Tensor, compress_lens: torch.Tensor | int, topk_blocks: int, block_size: int
) -> torch.Tensor:
    """Select block-max candidates, always including the newest visible position's block.

    ``logits`` has shape ``[..., global positions]`` and is already causally masked.
    ``compress_lens`` broadcasts against its leading dimensions with a trailing singleton
    dimension. The result is a position mask; the caller still applies the causal score mask
    because a selected block can include positions after the query.
    """
    if topk_blocks <= 0 or block_size <= 0:
        raise ValueError("CSA2 candidate block count and size must be positive.")
    width = logits.shape[-1]
    if width == 0:
        return torch.zeros_like(logits, dtype=torch.bool)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.shape[-1]
    newest_block = (compress_lens - 1) // block_size
    scores = scores.masked_fill(
        torch.arange(num_blocks, device=logits.device) == newest_block, torch.inf
    )
    # ReLU index scores often tie at zero. Break ties by the earlier local
    # block so changing packed capacity cannot change which real blocks win.
    top_indices = scores.argsort(dim=-1, descending=True, stable=True)[
        ..., : min(topk_blocks, num_blocks)
    ]
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter(
        -1, top_indices, scores.gather(-1, top_indices) > -torch.inf
    )
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def select_candidate_blocks_thd(
    scores: torch.Tensor,
    layout: CSA2THDLayout,
    compressed_layout: CSA2THDCompressionLayout,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Apply CSA2 block selection in each packed sequence's local group coordinates."""
    if scores.shape[-1] == 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    sequence_ids = layout.sequence_ids.clamp_min(0)
    starts = compressed_layout.cu_seqlens_padded[sequence_ids].long()
    ends = compressed_layout.cu_seqlens_padded[sequence_ids + 1].long()
    local_positions = torch.arange(compressed_layout.max_seqlen, device=scores.device)
    physical_positions = starts[:, None] + local_positions
    assigned = physical_positions < ends[:, None]
    safe_positions = physical_positions.clamp(max=scores.shape[-1] - 1)
    local_scores = scores.gather(1, safe_positions).masked_fill(~assigned, -torch.inf)
    # Force the latest visible group's block, excluding the physical padding
    # after each logical sequence. Rows without any visible group stay empty.
    visible = torch.where(local_scores.isfinite(), local_positions + 1, 0).amax(
        dim=-1, keepdim=True
    )
    keep = select_candidate_blocks(local_scores, visible, topk_blocks, block_size)
    keep = keep & local_scores.isfinite()
    # Clamping unused local capacity can repeat a physical column; accumulate
    # instead of letting a padded False overwrite an earlier selected True.
    return (
        torch.zeros_like(scores, dtype=torch.int32).scatter_add_(1, safe_positions, keep.int()) > 0
    )


def _weight_requires_single_cp_projection(weight: nn.Parameter) -> bool:
    """Detect wgrad overwrite contracts before FSDP's first pre-forward hook."""
    if getattr(weight, "overwrite_main_grad", False):
        return True
    fsdp = getattr(weight, "_megatron_fsdp_model", None)
    if fsdp is None:
        return False
    strategy = getattr(fsdp, "data_parallel_sharding_strategy", "no_shard")
    if strategy == "no_shard":
        return False
    return getattr(fsdp, "enable_fine_grained_param_gather_hook", False) or strategy in (
        "optim",
        "optim_grads",
    )


class CSA2Compressor(MegatronModule):
    """Produce pre-RoPE global latents from complete, non-overlapping token groups."""

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: CompressorSubmodules,
        compress_ratio: int,
        pg_collection: ProcessGroupCollection,
    ) -> None:
        super().__init__(config=config)
        if compress_ratio not in (1, 2):
            raise ValueError("CSA2 compression requires ratio 1 or 2.")
        self.compress_ratio = compress_ratio
        self.tp_group = pg_collection.tp
        self.use_fused_compressor = use_fused_dsa_kernels(config)
        self._fused_r2_pool = (
            get_cudnn_r2_pool() if compress_ratio == 2 and self.use_fused_compressor else None
        )
        linear_kwargs = dict(
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        # Match V4's BF16 training policy, including under FP8/FP4 model init.
        # HF inference instead promotes ratio-2 projections to FP32.
        with get_fp8_disabled_context(config, is_init=True):
            self.linear_wkv = build_module(
                submodules.linear_wkv, config.hidden_size, config.v_head_dim, **linear_kwargs
            )
            self.linear_wgate = None
            if compress_ratio == 2:
                self.linear_wgate = build_module(
                    submodules.linear_wgate, config.hidden_size, config.v_head_dim, **linear_kwargs
                )
        self.norm = build_module(
            submodules.norm,
            config=config,
            hidden_size=config.v_head_dim,
            eps=config.attention_latent_norm_epsilon,
        )

    @component("compressor")
    def forward(
        self,
        x: torch.Tensor,
        packed_seq_params: PackedSeqParams | None = None,
        *,
        thd_layout: CSA2THDLayout | None = None,
        input_is_sanitized: bool = False,
        boundary_hidden: torch.Tensor | None = None,
        layout_cache: CSA2State | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, CSA2THDCompressionLayout | CSA2CPCompressionLayout]:
        """Compress SBHD input or return THD latents with their physical layout.

        Packed inputs keep the usual ``[total_tokens, 1, hidden]`` shape. Their
        result uses DSv4's static compressed capacity, including zero-valued
        padding slots; ``layout.valid_groups`` identifies the complete real groups.
        A caller sharing an existing layout can pass ``thd_layout`` directly.
        ``input_is_sanitized`` lets attention reuse its already cleaned, finite
        hidden buffer for projection. Standalone callers leave it false so
        unused tokens, including incomplete groups, are cleared before Linear.
        CP requires ``boundary_hidden`` from DSv4's exchange and returns local
        latents plus a ``CSA2CPCompressionLayout`` describing local/global rows.
        ``layout_cache``, the forward's CSA2State (MCORE_CSA2_SHARED_CP_LAYOUT), keeps the
        compression layout and CP projection maps for the forward's later KV sources.
        """
        if packed_seq_params is not None or thd_layout is not None:
            if x.ndim != 3 or x.shape[1] != 1:
                raise ValueError("CSA2 THD compressor expects [total_tokens, 1, hidden].")
            if thd_layout is None:
                thd_layout = build_csa2_thd_layout(packed_seq_params, x.shape[0])
            elif packed_seq_params is not None:
                thd_layout.validate_compatible(packed_seq_params, x.shape[0])
            if x.shape[0] != thd_layout.total_tokens or x.device != thd_layout.valid_tokens.device:
                raise ValueError(
                    "CSA2 THD compressor input must match the layout's rows and device."
                )
            if thd_layout.cp_size > 1:
                if boundary_hidden is None:
                    raise ValueError("CSA2 CP compression requires the DSv4 left boundary")
                return self._forward_thd_cp(
                    x,
                    boundary_hidden,
                    thd_layout,
                    input_is_sanitized=input_is_sanitized,
                    layout_cache=layout_cache,
                )
            return self._forward_thd(
                x,
                shared_compression_layout(layout_cache, thd_layout, self.compress_ratio),
                thd_layout.cu_seqlens_padded,
                input_is_sanitized=input_is_sanitized,
            )
        return self._forward_sbhd(x)

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Keep compressor GEMMs in the model dtype even under FP8/FP4 training."""
        with get_fp8_disabled_context(self.config):
            latent, _ = self.linear_wkv(x)
            gate = self.linear_wgate(x)[0] if self.linear_wgate is not None else None
        return latent, gate

    def _pool_r2(self, latent, gate, dtype, valid_groups=None):
        if self._fused_r2_pool is not None:
            if FUSED_GROUP_MASKS and valid_groups is not None:
                # The pooling inputs' and output's group masks as MaskRows kernels.
                pooled = self._fused_r2_pool(
                    latent, gate, dtype, valid_groups, mask_rows=mask_group_rows
                )
            else:
                pooled = self._fused_r2_pool(latent, gate, dtype, valid_groups)
            if pooled is not None:
                return pooled
        return self._pool_r2_native(latent, gate, dtype, valid_groups)

    @torch.compile
    def _pool_r2_native(self, latent, gate, dtype, valid_groups=None):
        """Pool non-overlapping pairs in FP32, with one final activation cast."""
        shape = (latent.shape[0] // 2, 2, *latent.shape[1:])
        pooled = (latent.float().reshape(shape) * gate.float().reshape(shape).softmax(1)).sum(1)
        if valid_groups is not None:
            pooled = pooled.masked_fill(~valid_groups[:, None, None], 0)
        return pooled.to(dtype)

    def _forward_sbhd(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[sequence, batch, hidden]`` to ``[sequence // ratio, batch, head_dim]``."""
        if self.compress_ratio == 1:
            latent, _ = self._project(x)
        else:
            # An incomplete final group remains available through the sliding window only.
            complete_length = x.shape[0] // self.compress_ratio * self.compress_ratio
            xf = x[:complete_length]
            latent, gate = self._project(xf)
            latent = self._pool_r2(latent, gate, x.dtype)
        latent = latent.to(x.dtype)
        if latent.shape[0] == 0:
            # TE RMSNorm cannot normalize zero rows. Keep its zero weight gradient in
            # the graph when the sequence has no complete compression group.
            return latent * self.norm.weight
        return self.norm(latent)

    def _forward_thd(self, x, layout, cu_seqlens_padded, *, input_is_sanitized=False):
        latent = self._forward_thd_projected(
            x, layout, cu_seqlens_padded, input_is_sanitized=input_is_sanitized
        )
        return self._normalize_thd(latent.to(x.dtype), layout), layout

    def _normalize_thd(self, latent, layout):
        """Preserve norm parameters' gradient edges even for empty compression capacity."""
        if layout.capacity == 0:
            latent = latent * self.norm.weight
        else:
            latent = self.norm(latent)
        if FUSED_GROUP_MASKS:
            return mask_group_rows(latent, layout.valid_groups)
        return latent.masked_fill(~layout.valid_groups[:, None, None], 0)

    def _cp_requires_single_projection(self):
        """Deferred or overwriting wgrad cannot consume two calls to one Linear."""
        return self.config.delay_wgrad_compute or any(
            _weight_requires_single_cp_projection(linear.weight)
            for linear in (self.linear_wkv, self.linear_wgate)
            if linear is not None
        )

    def _forward_thd_cp(
        self, x, boundary_hidden, token_layout, *, input_is_sanitized=False, layout_cache=None
    ):
        """Project original local/halo storage before compacting narrow KV/gate.

        Reuse the caller's sanitized local hidden rather than saving a separate
        hidden-size compact allocation. Both
        projections share the source/inverse maps and the small sanitized halo.
        With a ``layout_cache`` (MCORE_CSA2_SHARED_CP_LAYOUT) the layout and maps are built
        once per CSA2State and ratio.
        """
        if boundary_hidden.ndim != x.ndim or boundary_hidden.shape[1:] != x.shape[1:]:
            raise ValueError("CSA2 compressor boundary must match local hidden dimensions")
        layout = shared_cp_compression_layout(
            layout_cache, token_layout, self.compress_ratio, boundary_hidden.shape[0]
        )
        if self._cp_requires_single_projection():
            # FSDP may set overwrite_main_grad only inside Linear's pre-forward
            # hook; inspect wrapping state above, before splitting the GEMMs.
            latent = self._forward_thd_cp_single_projection(
                x, boundary_hidden, token_layout, layout
            )
        else:
            halo_rows = self.compress_ratio
            sources, inverse = shared_projection_maps(
                layout_cache,
                layout.local.source_indices,
                layout.local.valid_groups,
                boundary_hidden.shape[0],
                halo_rows,
                x.shape[0],
                inplace=COPY_KERNELS,
            )
            local = x
            if FUSED_GROUP_MASKS:
                # The same row masks as MaskRows kernels (forward and backward).
                if not input_is_sanitized:
                    local = mask_group_rows(local, inverse[halo_rows:] >= 0)
                halo = mask_group_rows(boundary_hidden[-halo_rows:], inverse[:halo_rows] >= 0)
            else:
                if not input_is_sanitized:
                    # Standalone calls may contain NaN padding. Attention forwards
                    # pass their already sanitized storage without another copy.
                    local = local.masked_fill((inverse[halo_rows:] < 0)[:, None, None], 0)
                halo = boundary_hidden[-halo_rows:].masked_fill(
                    (inverse[:halo_rows] < 0)[:, None, None], 0
                )
            projections = []
            with get_fp8_disabled_context(self.config):
                for linear in (self.linear_wkv, self.linear_wgate):
                    if linear is None:
                        continue
                    cache_setting = getattr(linear, "disable_parameter_transpose_cache", None)
                    if cache_setting is not None:
                        # TELinear then passes is_first_microbatch=None. Both
                        # backwards must accumulate, including microbatch one.
                        linear.disable_parameter_transpose_cache = True
                    try:
                        local_projected, _ = linear(local)
                        halo_projected, _ = linear(halo)
                    finally:
                        if cache_setting is not None:
                            linear.disable_parameter_transpose_cache = cache_setting
                    projections.append(
                        compact_cp_projection(local_projected, halo_projected, sources, inverse)
                    )
            latent = projections[0]
            if self.compress_ratio == 2:
                latent = self._pool_r2(latent, projections[1], x.dtype, layout.local.valid_groups)
        return self._normalize_thd(latent.to(x.dtype), layout.local), layout

    def _forward_thd_cp_single_projection(self, x, boundary_hidden, token_layout, layout):
        """Preserve a single wgrad GEMM for delayed/overwrite-only contracts."""
        inputs, *_ = cp_utils.prepare_cp_compressor_input(
            x,
            boundary_hidden,
            token_layout.cu_seqlens_padded,
            token_layout.global_start,
            token_layout.cp_size,
            self.compress_ratio,
        )
        # Physical compaction includes logical padding; clear it before Linear
        # so a zero output gradient cannot multiply a saved NaN input in wgrad.
        if FUSED_GROUP_MASKS:
            inputs = mask_group_rows(
                inputs, layout.local.valid_groups.repeat_interleave(self.compress_ratio)
            )
        else:
            inputs = inputs.masked_fill(
                ~layout.local.valid_groups.repeat_interleave(self.compress_ratio)[:, None, None], 0
            )
        latent, gate = self._project(inputs)
        if self.compress_ratio == 2:
            latent = self._pool_r2(latent, gate, x.dtype, layout.local.valid_groups)
        return latent

    def _forward_thd_projected(self, x, layout, cu_seqlens_padded, *, input_is_sanitized):
        """Project token-order inputs before gathering the smaller KV/gate tensors."""
        ratio = self.compress_ratio
        # At most ratio-1 physical tail tokens occur per sequence. This host-known
        # bound retains every physical segment while avoiding large orphan capacity.
        rows = min(
            x.shape[0], layout.capacity * ratio + (cu_seqlens_padded.numel() - 1) * (ratio - 1)
        )
        inputs = x[:rows]
        if not input_is_sanitized:
            # Only a token-sized mask is assembled here, never a grouped hidden
            # tensor. Integer addition handles repeated safe indices in invalid
            # groups without overwriting a real token's validity.
            counts = torch.zeros(rows, dtype=torch.int32, device=x.device)
            counts.scatter_add_(
                0,
                layout.source_indices.flatten(),
                layout.valid_groups[:, None].expand(-1, ratio).reshape(-1).int(),
            )
            if FUSED_GROUP_MASKS:
                inputs = mask_group_rows(inputs, counts != 0)
            else:
                inputs = inputs.masked_fill((counts == 0)[:, None, None], 0)
        latent, gate = self._project(inputs)
        if ratio == 1:
            # r1 physical compressed addresses equal the original token addresses.
            if FUSED_GROUP_MASKS:
                return mask_group_rows(latent, layout.valid_groups)
            return latent.masked_fill(~layout.valid_groups[:, None, None], 0)
        # Unsupported frontend/device or deterministic mode: gather only the
        # smaller projections and retain the FP32-intermediate pooling reference.
        if FUSED_GROUP_MASKS:
            latent = mask_group_rows(latent[layout.source_indices], layout.valid_groups)
            gate = mask_group_rows(gate[layout.source_indices], layout.valid_groups)
        else:
            invalid = ~layout.valid_groups[:, None, None, None]
            latent = latent[layout.source_indices].masked_fill(invalid, 0)
            gate = gate[layout.source_indices].masked_fill(invalid, 0)
        shape = (layout.capacity * ratio, 1, latent.shape[-1])
        return self._pool_r2(
            latent.reshape(shape), gate.reshape(shape), x.dtype, layout.valid_groups
        )

    def _forward_thd_grouped(self, x, layout):
        """Project each source token before gathering the smaller latent and gate."""
        return self._forward_thd_projected(
            x, layout, layout.cu_seqlens_padded, input_is_sanitized=False
        )

    def backward_dw(self) -> None:
        """Follow the existing DSv4 linear gradient interface."""
        self.linear_wkv.backward_dw()
        if self.linear_wgate is not None:
            self.linear_wgate.backward_dw()


@dataclass
class CSA2IndexerSubmodules:
    """Projection and normalization specs for Full and Reindex CSA2 indexers."""

    linear_wq_b: ModuleSpec | type
    linear_wk: ModuleSpec | type
    k_norm: ModuleSpec | type
    linear_weights_proj: ModuleSpec | type


class CSA2Indexer(MegatronModule):
    """Select global positions using keys derived from the pre-RoPE compressor latent."""

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: CSA2IndexerSubmodules,
        compress_ratio: int,
        pg_collection: ProcessGroupCollection,
        owns_k: bool = True,
    ) -> None:
        super().__init__(config=config)
        self.compress_ratio = compress_ratio
        self.tp_group = pg_collection.tp
        self.cp_group = pg_collection.cp
        self.n_heads = config.dsa_indexer_n_heads
        self.head_dim = config.dsa_indexer_head_dim
        self.topk = config.dsa_indexer_topk
        self.owns_k = owns_k
        self.use_fused_kernels = getattr(
            config, "dsa_kernel_backend", "none"
        ) == "cudnn" and use_fused_dsa_kernels(config)
        self.precision = getattr(config, "dsa_indexer_precision", "bf16")
        if self.precision == "mxfp8" and not self.use_fused_kernels:
            raise ValueError("CSA2 MXFP8 selection requires the fused indexer backend")
        if self.precision == "mxfp8":
            require(
                "transformer_engine.pytorch.tensor.mxfp8_tensor",
                "MXFP8Quantizer",
                needed_by="CSA2 MXFP8 selection",
            )
        linear_kwargs = dict(
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.linear_wq_b = build_module(
            submodules.linear_wq_b,
            config.q_lora_rank,
            self.n_heads * self.head_dim,
            **linear_kwargs,
        )
        self.linear_wq_b.weight.qkv_layout = QKVLayout.from_mla_head_components(
            self.n_heads, (self.head_dim,)
        )
        # HF keeps head weights and the new latent-to-key projection in BF16.
        # Q remains inside the enclosing quantization context, as in V4.
        with get_fp8_disabled_context(config, is_init=True):
            self.linear_weights_proj = build_module(
                submodules.linear_weights_proj, config.hidden_size, self.n_heads, **linear_kwargs
            )
        self.linear_wk = self.k_norm = None
        if owns_k:
            with get_fp8_disabled_context(config, is_init=True):
                self.linear_wk = build_module(
                    submodules.linear_wk, config.v_head_dim, self.head_dim, **linear_kwargs
                )
            # Full owns the single shared key head; Reindex reuses that parameter.
            self.linear_wk.weight.qkv_layout = QKVLayout.from_mla_head_components(
                1, (self.head_dim,)
            )
            self.k_norm = build_module(
                submodules.k_norm,
                config=config,
                hidden_size=self.head_dim,
                eps=config.attention_latent_norm_epsilon,
            )

    @component("indexer")
    def project_keys(
        self,
        latent: torch.Tensor,
        rotary_pos_emb: nn.Module,
        *,
        thd_layout: CSA2THDCompressionLayout | None = None,
        cp_group: torch.distributed.ProcessGroup | None = None,
    ) -> torch.Tensor:
        """Produce graph-connected rotated index keys at a Full owner."""
        if not self.owns_k:
            raise ValueError("A CSA2 Reindex layer must consume its Full owner's indexer_k.")
        if thd_layout is not None:
            if (
                thd_layout.ratio != self.compress_ratio
                or latent.ndim != 3
                or latent.shape[:2] != (thd_layout.capacity, 1)
                or latent.device != thd_layout.valid_groups.device
            ):
                raise ValueError("CSA2 indexer latent must match its THD compression layout.")
            if FUSED_GROUP_MASKS:
                # Also the new tensor that linear_wk saves: the caller rotates the latent in
                # place afterwards (apply_csa2_thd_rope).
                latent = mask_group_rows(latent, thd_layout.valid_groups)
            else:
                latent = latent.masked_fill(~thd_layout.valid_groups[:, None, None], 0)
        with get_fp8_disabled_context(self.config):
            k, _ = self.linear_wk(latent)
        # An incomplete first compression group produces no key rows.
        k = self.k_norm(k) if k.shape[0] else k * self.k_norm.weight
        key_dtype = k.dtype
        # Match V4's activation-dtype tables independently of scorer precision.
        if thd_layout is not None:
            return apply_csa2_thd_rope(
                k,
                rotary_pos_emb,
                self.config,
                thd_layout,
                cp_group if cp_group is not None else self.cp_group,
            ).to(key_dtype)
        pos_dim = self.config.qk_pos_emb_head_dim
        return _apply_rope(
            k,
            nope_dim=self.head_dim - pos_dim,
            pos_dim=pos_dim,
            rotary_pos_emb_module=rotary_pos_emb,
            config=self.config,
            rotary_seq_len=k.shape[0],
            ratio=self.compress_ratio,
            cp_group=self.cp_group,
            inplace=False,
        ).to(key_dtype)

    def _project_inputs(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        rotary_pos_emb: nn.Module,
        *,
        indexer_k: torch.Tensor | None = None,
        thd_layout: CSA2THDLayout | None = None,
        compressed_layout: CSA2THDCompressionLayout | None = None,
        cp_group: torch.distributed.ProcessGroup | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project Q/W once, preserving the Full owner's shared K autograd graph."""
        if thd_layout is not None:
            if qr.ndim == 2:
                qr = qr.unsqueeze(1)
            if compressed_layout is None:
                compressed_layout = thd_layout.for_compression(self.compress_ratio)
            if compressed_layout.ratio != self.compress_ratio:
                raise ValueError("CSA2 indexer compression ratio must match its THD layout.")
            if x.shape[:2] != (thd_layout.total_tokens, 1) or qr.shape[:2] != x.shape[:2]:
                raise ValueError("CSA2 THD indexer inputs must have shape [total_tokens, 1, dim].")
            if FUSED_GROUP_MASKS:
                x = mask_group_rows(x, thd_layout.valid_tokens)
                qr = mask_group_rows(qr, thd_layout.valid_tokens)
            else:
                invalid = ~thd_layout.valid_tokens[:, None, None]
                x = x.masked_fill(invalid, 0)
                qr = qr.masked_fill(invalid, 0)
        elif compressed_layout is not None:
            raise ValueError("CSA2 compressed THD layout requires a token layout.")
        if indexer_k is None:
            if latent is None:
                raise ValueError("CSA2 indexer scores require latent or shared indexer_k.")
            indexer_k = self.project_keys(
                latent, rotary_pos_emb, thd_layout=compressed_layout, cp_group=cp_group
            )
        elif latent is not None:
            raise ValueError("Provide either latent or indexer_k, not both.")
        q, _ = self.linear_wq_b(qr)
        q = q.reshape(*q.shape[:-1], self.n_heads, self.head_dim)
        query_dtype = q.dtype
        if thd_layout is not None:
            if indexer_k.shape[:2] != (compressed_layout.capacity, 1):
                raise ValueError("CSA2 shared indexer keys must match the THD compression layout.")
            if FUSED_GROUP_MASKS:
                indexer_k = mask_group_rows(indexer_k, compressed_layout.valid_groups)
            else:
                indexer_k = indexer_k.masked_fill(~compressed_layout.valid_groups[:, None, None], 0)
            q = apply_csa2_thd_rope(
                q,
                rotary_pos_emb,
                self.config,
                thd_layout,
                cp_group if cp_group is not None else self.cp_group,
            )
            with get_fp8_disabled_context(self.config):
                weights, _ = self.linear_weights_proj(x)
            return q.to(query_dtype).squeeze(1), indexer_k.squeeze(1), weights.squeeze(1)
        pos_dim = self.config.qk_pos_emb_head_dim
        q = _apply_rope(
            q,
            nope_dim=self.head_dim - pos_dim,
            pos_dim=pos_dim,
            rotary_pos_emb_module=rotary_pos_emb,
            config=self.config,
            rotary_seq_len=q.shape[0],
            cp_group=self.cp_group,
        )
        with get_fp8_disabled_context(self.config):
            weights, _ = self.linear_weights_proj(x)
        return q.to(query_dtype), indexer_k, weights

    def _score_projected(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        *,
        candidates: CSA2CandidateBlocks | torch.Tensor | None = None,
        thd_layout: CSA2THDLayout | None = None,
        compressed_layout: CSA2THDCompressionLayout | None = None,
    ) -> torch.Tensor:
        """Native masked scores for supervision and candidate selection."""
        if isinstance(candidates, CSA2CandidateBlocks):
            candidates = candidates.to_mask(
                k.shape[0], thd_layout=thd_layout, compressed_layout=compressed_layout
            )
        scaled_weights = weights.float() * (self.head_dim**-0.5 * self.n_heads**-0.5)
        if thd_layout is not None:
            scores = torch.einsum("thd,cd->thc", q.float(), k.float()).relu()
            scores = (scores * scaled_weights.unsqueeze(-1)).sum(dim=1)
            valid = (
                thd_layout.valid_tokens[:, None]
                & compressed_layout.valid_groups[None, :]
                & (thd_layout.sequence_ids[:, None] == compressed_layout.sequence_ids[None, :])
                & (
                    compressed_layout.position_ids[None, :] + self.compress_ratio - 1
                    <= thd_layout.position_ids[:, None]
                )
            )
            if candidates is not None:
                valid = valid & candidates
            return scores.masked_fill(~valid, -torch.inf)
        scores = torch.einsum("sbhd,tbd->bsht", q.float(), k.float()).relu()
        scores = (scores * scaled_weights.permute(1, 0, 2).unsqueeze(-1)).sum(dim=2)
        visible = torch.arange(1, q.shape[0] + 1, device=q.device) // self.compress_ratio
        causal = torch.arange(k.shape[0], device=q.device)[None, :] < visible[:, None]
        scores = scores.masked_fill(~causal, -torch.inf)
        if candidates is not None:
            scores = scores.masked_fill(~candidates, -torch.inf)
        return scores

    def forward_before_topk(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        rotary_pos_emb: nn.Module,
        *,
        indexer_k: torch.Tensor | None = None,
        candidates: CSA2CandidateBlocks | torch.Tensor | None = None,
        thd_layout: CSA2THDLayout | None = None,
        compressed_layout: CSA2THDCompressionLayout | None = None,
    ) -> torch.Tensor:
        """Return graph-connected native scores for the indexer auxiliary objective.

        Scores have shape ``[B, S, C]`` in SBHD and ``[T, C]`` in THD. As in
        DSv4, MXFP8 only changes discrete selection; supervision uses the original
        unquantized projections, including shared keys from the Full owner.
        """
        if thd_layout is not None and compressed_layout is None:
            compressed_layout = thd_layout.for_compression(self.compress_ratio)
        q, k, weights = self._project_inputs(
            x,
            qr,
            latent,
            rotary_pos_emb,
            indexer_k=indexer_k,
            thd_layout=thd_layout,
            compressed_layout=compressed_layout,
        )
        return self._score_projected(
            q,
            k,
            weights,
            candidates=candidates,
            thd_layout=thd_layout,
            compressed_layout=compressed_layout,
        )

    def select_indices(self, scores: torch.Tensor) -> torch.Tensor:
        """Return sorted logical positions, with -1 for masked or unavailable entries."""
        # A stable tie order preserves selection across SBHD/THD and different
        # padding capacities. Physical order within each sequence is local order.
        indices = scores.argsort(dim=-1, descending=True, stable=True)[
            ..., : min(self.topk, scores.shape[-1])
        ]
        indices = indices.sort(dim=-1).values
        return indices.masked_fill(~scores.gather(-1, indices).isfinite(), -1).int()

    @torch.no_grad()
    def _fused_topk(self, inputs: CSA2IndexerInputs) -> torch.Tensor:
        """Select physical packed indices with the shared BF16/MXFP8 compact scorer."""
        if inputs.candidates is not None:
            return fused_candidate_topk(inputs, self.topk, self.precision)
        return fused_compact_topk(inputs, self.topk, self.precision)

    @torch.no_grad()
    def _candidate_blocks(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        *,
        selection_scores: torch.Tensor | None,
        thd_layout: CSA2THDLayout | None = None,
        compressed_layout: CSA2THDCompressionLayout | None = None,
    ) -> CSA2CandidateBlocks:
        """Generate compact candidate state from fused chunks or native reference scores."""
        if self.use_fused_kernels:
            return fused_candidate_blocks(
                prepare_csa2_indexer_inputs(
                    q,
                    k,
                    weights,
                    self.compress_ratio,
                    thd_layout=thd_layout,
                    compressed_layout=compressed_layout,
                ),
                topk_blocks=self.config.csa2_candidate_topk_blocks,
                block_size=self.config.csa2_candidate_block_size,
                precision=self.precision,
            )
        if thd_layout is None:
            visible = (torch.arange(q.shape[0], device=q.device) + 1) // self.compress_ratio
        else:
            sequence_ids = thd_layout.sequence_ids.clamp_min(0)
            starts = compressed_layout.cu_seqlens_padded[sequence_ids].long()
            # An all-padding pack can have no sequence at all (prefix [0]).
            cu_k = compressed_layout.cu_seqlens_padded
            ends = cu_k[(sequence_ids + 1).clamp_max(cu_k.numel() - 1)].long()
            local = torch.arange(compressed_layout.max_seqlen, device=q.device)
            physical = starts[:, None] + local
            if k.shape[0] > 0:
                selection_scores = selection_scores.gather(1, physical.clamp(max=k.shape[0] - 1))
                selection_scores = selection_scores.masked_fill(
                    physical >= ends[:, None], -torch.inf
                )
            else:
                selection_scores = selection_scores.new_full(physical.shape, -torch.inf)
            visible = ((thd_layout.position_ids + 1) // self.compress_ratio).masked_fill(
                ~thd_layout.valid_tokens, 0
            )
        return candidate_blocks_from_scores(
            selection_scores,
            visible,
            self.config.csa2_candidate_topk_blocks,
            self.config.csa2_candidate_block_size,
        )

    @component("indexer")
    def forward_with_scores(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        rotary_pos_emb: nn.Module,
        *,
        indexer_k: torch.Tensor | None = None,
        indexer_k_flat: torch.Tensor | None = None,
        candidates: CSA2CandidateBlocks | torch.Tensor | None = None,
        thd_layout: CSA2THDLayout | None = None,
        compressed_layout: CSA2THDCompressionLayout | None = None,
        return_scores: bool = False,
        return_candidates: bool = False,
        return_loss_inputs: bool = False,
        cp_group: torch.distributed.ProcessGroup | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | CSA2IndexerInputs | None, CSA2CandidateBlocks | None]:
        """Select keys and optionally return supervision scores and compact candidates.

        Ordinary fused Top-K avoids dense scores when supervision is disabled.
        Candidate generation and Reindex use bounded score chunks. Fused loss
        consumes graph-connected projections through ``return_loss_inputs``;
        ``return_scores`` explicitly requests the native reference scores.
        """
        if return_scores and return_loss_inputs:
            raise ValueError("Request either native scores or fused loss inputs")
        if (
            self.use_fused_kernels
            and candidates is not None
            and not isinstance(candidates, CSA2CandidateBlocks)
        ):
            raise ValueError("Fused CSA2 Reindex requires compact candidate blocks")
        if thd_layout is not None and compressed_layout is None:
            compressed_layout = thd_layout.for_compression(self.compress_ratio)
        q, k, weights = self._project_inputs(
            x,
            qr,
            latent,
            rotary_pos_emb,
            indexer_k=indexer_k,
            thd_layout=thd_layout,
            compressed_layout=compressed_layout,
            cp_group=cp_group,
        )
        score_kwargs = dict(
            candidates=candidates, thd_layout=thd_layout, compressed_layout=compressed_layout
        )
        fused_topk = self.use_fused_kernels
        native_selection = not fused_topk
        scores = None
        if return_scores or (native_selection and self.precision == "bf16"):
            scores = self._score_projected(q, k, weights, **score_kwargs)
        # Prepare while the projection graph is enabled. Selection reads these
        # same tensors under no_grad; supervised consumers retain the K owner edge.
        inputs = (
            prepare_csa2_indexer_inputs(
                q, k, weights, self.compress_ratio, **score_kwargs, k_flat=indexer_k_flat
            )
            if fused_topk or return_loss_inputs
            else None
        )
        if fused_topk:
            # Selection/loss only need the prepared storage. Release local
            # references to the original Q/W before allocating kernel workspace.
            del q, k, weights
        with torch.no_grad():
            selection_scores = scores
            candidate_blocks = None
            if fused_topk and return_candidates:
                indices, candidate_blocks = self._fused_topk_and_candidates(inputs)
            elif fused_topk:
                indices = self._fused_topk(inputs)
            else:
                indices = self.select_indices(selection_scores)
            if return_candidates and not fused_topk:
                candidate_blocks = self._candidate_blocks(
                    q,
                    k,
                    weights,
                    selection_scores=selection_scores,
                    thd_layout=thd_layout,
                    compressed_layout=compressed_layout,
                )
        loss_inputs = inputs if return_loss_inputs else scores if return_scores else None
        return indices, loss_inputs, candidate_blocks

    def _fused_topk_and_candidates(
        self, inputs: CSA2IndexerInputs
    ) -> tuple[torch.Tensor, CSA2CandidateBlocks]:
        """Use one bounded scoring pass for source Top-K and exported block candidates."""
        return fused_candidate_blocks(
            inputs,
            topk_blocks=self.config.csa2_candidate_topk_blocks,
            block_size=self.config.csa2_candidate_block_size,
            precision=self.precision,
            token_topk=self.topk,
        )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        rotary_pos_emb: nn.Module,
        *,
        indexer_k: torch.Tensor | None = None,
        candidates: CSA2CandidateBlocks | torch.Tensor | None = None,
        thd_layout: CSA2THDLayout | None = None,
        compressed_layout: CSA2THDCompressionLayout | None = None,
    ) -> torch.Tensor:
        """Return sorted global-position indices, with ``-1`` for unavailable positions."""
        indices, _, _ = self.forward_with_scores(
            x,
            qr,
            latent,
            rotary_pos_emb,
            indexer_k=indexer_k,
            candidates=candidates,
            thd_layout=thd_layout,
            compressed_layout=compressed_layout,
        )
        return indices

    def backward_dw(self) -> None:
        """Follow the existing DSv4 linear gradient interface."""
        for linear in (self.linear_wq_b, self.linear_wk, self.linear_weights_proj):
            if linear is not None:
                linear.backward_dw()


class CompressedSparseAttention2(MegatronModule):
    """SWA, Full, Reindex and Reuse behind the existing DSv4 attention interface."""

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: CompressedSparseAttentionSubmodules,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        pg_collection: ProcessGroupCollection,
        attention_dropout: float | None = None,
        softmax_scale: float | None = None,
        k_channels: int | None = None,
        v_channels: int | None = None,
        cp_comm_type: str | None = None,
        rotary_pos_emb: nn.Module | None = None,
        compress_ratio: int | None = None,
        is_mtp_layer: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(config=config)
        if config.dsv4_version != "v4.1" or attn_mask_type != AttnMaskType.causal:
            raise ValueError("CSA2 requires V4.1 causal attention.")
        if attention_type != "self" or is_mtp_layer:
            raise NotImplementedError("CSA2 currently supports backbone self-attention only.")
        if get_pg_size(pg_collection.tp) != 1:
            raise NotImplementedError("Native CSA2 currently requires TP=1.")
        if (attention_dropout or config.attention_dropout) != 0:
            raise NotImplementedError("Native CSA2 does not implement attention dropout.")
        layer_idx = layer_number - 1
        ratio = config.csa_compress_ratios[layer_idx]
        if compress_ratio is not None and compress_ratio != ratio:
            raise ValueError("CSA2 compress_ratio must match the configured layer ratio.")
        self.layer_idx = layer_idx
        self.is_kv_source = layer_idx in config.csa2_kv_source_layers
        self.is_index_source = layer_idx in config.csa2_index_source_layers
        self.kv_source_layer, self.index_source_layer = csa2_source_layers(config, layer_idx)
        self.is_candidate_source = layer_idx == config.csa2_candidate_source_layer
        self.uses_candidates = (
            config.csa2_candidate_source_layer is not None
            and layer_idx > config.csa2_candidate_source_layer
        )
        self.compress_ratio = ratio
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp
        self.cp_group = pg_collection.cp
        self.rotary_pos_emb = rotary_pos_emb
        # Main attention and ordinary indexer Top-K reuse the DSv4 kernels.
        # Candidate operations and indexer supervision retain native math.
        self.use_fused_kernels = use_fused_dsa_kernels(config)
        self.softmax_scale = config.v_head_dim**-0.5 if softmax_scale is None else softmax_scale
        device = "cpu" if config.use_cpu_initialization else torch.cuda.current_device()
        self.attn_sink = mark_keep_in_fp32(
            nn.Parameter(
                torch.zeros(config.num_attention_heads, dtype=torch.float32, device=device)
            )
        )
        self.compressor = self.indexer = None
        if self.is_kv_source:
            kwargs = dict(config=config, compress_ratio=ratio, pg_collection=pg_collection)
            self.compressor = submodules.compressor(**kwargs)
        if self.is_index_source:
            self.indexer = submodules.indexer(
                config=config,
                compress_ratio=ratio,
                pg_collection=pg_collection,
                owns_k=self.is_kv_source,
            )

    def _shared_global_attention(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        state: CSA2State,
        *,
        use_indexer_loss: bool = False,
        boundary_hidden: torch.Tensor | None = None,
        cp_group: torch.distributed.ProcessGroup | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | CSA2IndexerInputs | None]:
        """Publish or consume graph tensors and indices in compressed KV coordinates."""
        thd_layout = state.thd_layout
        cp_group = self.pg_collection.cp if cp_group is None else cp_group
        if not self.is_kv_source:
            state.prepare_shared_tensors(self.layer_idx, cp_group)
        pending_kv = None
        early = csa2_early_compressor.take(state, self.layer_idx) if self.is_kv_source else None
        if early is not None:
            # MCORE_CSA2_EARLY_COMPRESSOR: the QKV projection ran the compressor and launched the
            # gathers; join the indexer keys and publish the state as below.
            pending_kv = early.publish(state, self)
        elif self.is_kv_source:
            cp_layout = None
            if thd_layout is None:
                latent = self.compressor(x)
                state.compressed_layout = None
                local_layout = None
            else:
                # forward() has already cleared padding in this shared hidden
                # buffer. Reuse it for both original Linear modules, as in V4.
                latent, local_layout = self.compressor(
                    x,
                    thd_layout=thd_layout,
                    input_is_sanitized=True,
                    boundary_hidden=boundary_hidden,
                    # MCORE_CSA2_SHARED_CP_LAYOUT: layouts and maps built once per state.
                    **({"layout_cache": state} if SHARED_CP_LAYOUT else {}),
                )
                if isinstance(local_layout, CSA2CPCompressionLayout):
                    cp_layout = local_layout
                    state.compressed_layout = cp_layout.global_layout
                    local_layout = cp_layout.local
                else:
                    state.compressed_layout = local_layout
            # The auxiliary objective trains the indexer, not the main compressor.
            # Detach BEFORE projection so Full and Reindex losses still reach the
            # owning indexer's K projection and normalization through the shared keys.
            indexer_latent = latent.detach() if use_indexer_loss else latent
            state.indexer_k = self.indexer.project_keys(
                indexer_latent, self.rotary_pos_emb, thd_layout=local_layout, cp_group=cp_group
            )
            if thd_layout is None:
                pos_dim = self.config.qk_pos_emb_head_dim
                state.global_kv = _apply_rope(
                    latent,
                    self.config.v_head_dim - pos_dim,
                    pos_dim,
                    self.rotary_pos_emb,
                    self.config,
                    latent.shape[0],
                    ratio=self.compress_ratio,
                    cp_group=self.cp_group,
                    # The indexer's linear backward retains this same latent,
                    # including when its input was detached from the compressor.
                    inplace=False,
                )
            else:
                state.global_kv = apply_csa2_thd_rope(
                    latent, self.rotary_pos_emb, self.config, local_layout, cp_group
                )
            if cp_layout is not None and csa2_kv_gather.defers_kv_gather(self.is_index_source):
                # MCORE_CSA2_DEFER_KV_GATHER_WAIT: the global KV is joined after the indexer.
                pending_kv = csa2_kv_gather.gather_shared_k(state, cp_layout, cp_group)
            elif cp_layout is not None:
                # One autograd edge per shared tensor: reduce-scatter runs after
                # all local consumers contribute, including future Reindex/Reuse.
                indexer_gather = async_gather_from_sequence_parallel_region(
                    state.indexer_k, group=cp_group
                )
                kv_gather = async_gather_from_sequence_parallel_region(
                    state.global_kv, group=cp_group
                )
                state.indexer_k = cp_layout.to_sequence_major(indexer_gather.wait())
                state.global_kv = cp_layout.to_sequence_major(kv_gather.wait())
            state.kv_source_layer = self.layer_idx
            # A new Full owner replaces any incoming shards with canonical keys.
            state.shared_state_sharded_fields = frozenset()
            # Pack shared K once per owner, with graph-connected views/copies.
            # All supervised consumers use the same storage and autograd edge.
            state.global_kv_flat = state.indexer_k_flat = None
            if self.use_fused_kernels:
                # MCORE_CSA2_SHARED_KV: this owner's consumers may share one KV buffer
                # (shared_kv_buffer). The packing itself follows below, as for every layer.
                state.fused_kv_owner = self.layer_idx
            state.global_indices = state.candidates = None
            state.index_source_layer = state.candidate_source_layer = None
        elif (
            state.kv_source_layer != self.kv_source_layer
            or state.global_kv is None
            or (self.is_index_source and state.indexer_k is None)
        ):
            raise ValueError(
                f"CSA2 layer {self.layer_idx} requires KV "
                f"{'and indexer K ' if self.is_index_source else ''}from Full layer "
                f"{self.kv_source_layer} in the same forward's CSA2State."
            )

        if self.use_fused_kernels:
            state.prepare_fused_kv()

        scores = None
        if thd_layout is not None and (
            state.compressed_layout is None or state.compressed_layout.ratio != self.compress_ratio
        ):
            raise ValueError("CSA2 shared compressed layout must match this layer's ratio.")
        if self.is_index_source:
            candidates = None
            if self.uses_candidates:
                if (
                    state.candidate_source_layer != self.config.csa2_candidate_source_layer
                    or state.candidates is None
                ):
                    raise ValueError(
                        f"CSA2 layer {self.layer_idx} requires candidates from layer "
                        f"{self.config.csa2_candidate_source_layer} in the same CSA2State."
                    )
                candidates = state.candidates
            with torch.set_grad_enabled(use_indexer_loss):
                state.global_indices, scores, candidate_blocks = self.indexer.forward_with_scores(
                    x.detach(),
                    qr.detach(),
                    None,
                    self.rotary_pos_emb,
                    indexer_k=state.indexer_k,
                    indexer_k_flat=state.indexer_k_flat,
                    candidates=candidates,
                    thd_layout=thd_layout,
                    compressed_layout=state.compressed_layout,
                    return_scores=use_indexer_loss
                    and not (self.use_fused_kernels and self.indexer.use_fused_kernels),
                    return_candidates=self.is_candidate_source,
                    return_loss_inputs=use_indexer_loss
                    and self.use_fused_kernels
                    and self.indexer.use_fused_kernels,
                    cp_group=cp_group,
                )
            if self.is_candidate_source:
                state.candidates = candidate_blocks
                state.candidate_source_layer = self.layer_idx
            # The source's Top-K is selected over all causal positions. Only
            # later Reindex layers consume the newly produced candidate blocks.
            state.index_source_layer = self.layer_idx
            state.fused_indices = state.fused_topk_length = None
            state.fused_q_padding_mask = None
            state.fused_window_size = None
        elif state.index_source_layer != self.index_source_layer or state.global_indices is None:
            raise ValueError(
                f"CSA2 Reuse layer {self.layer_idx} requires indices from layer "
                f"{self.index_source_layer} in the same forward's CSA2State."
            )
        if pending_kv is not None:
            csa2_kv_gather.join_shared_kv(state, pending_kv, pack=self.use_fused_kernels)
        return state.global_kv, state.global_indices, scores if use_indexer_loss else None

    def _compute_indexer_loss(
        self,
        query: torch.Tensor,
        local_kv: torch.Tensor,
        global_kv: torch.Tensor,
        window_indices: torch.Tensor,
        global_indices: torch.Tensor,
        scores: torch.Tensor | CSA2IndexerInputs,
        *,
        thd_layout: CSA2THDLayout | None = None,
    ) -> torch.Tensor:
        """Apply the existing DSv4 KL objective to this Full/Reindex layer's teacher.

        Dense loss covers all causal global keys, restricted by the candidate mask
        on later Reindex layers. Sparse loss further restricts both distributions to
        this layer's top-k. The teacher includes SWA and sink mass before summing
        heads and renormalizing over global keys. Reuse layers add no objective.

        As in DSv4, this objective covers input tokens independently of the LM label
        mask. Token reduction and backward scaling use the existing DSA interfaces;
        the number of indexer layers only normalizes the reported metric.
        """
        if isinstance(scores, CSA2IndexerInputs):
            return fused_csa2_indexer_loss(
                scores,
                query,
                local_kv,
                global_kv,
                self.attn_sink,
                window_indices,
                global_indices,
                self.softmax_scale,
                self.config.dsa_indexer_loss_coeff,
                self.config.dsa_indexer_use_sparse_loss,
                self.config.calculate_per_token_loss,
            )
        if scores.shape[-1] == 0 or (thd_layout is not None and query.shape[0] == 0):
            # No complete compression group: preserve zero gradients for the indexer.
            return scores.sum() * 0
        non_compressed_lse = _compute_unfused_csa_non_compressed_lse(
            query, local_kv, self.attn_sink, window_indices, self.softmax_scale
        )
        mask = torch.zeros_like(scores).masked_fill(torch.isneginf(scores), -torch.inf)
        num_heads = query.shape[1] if thd_layout is not None else query.shape[2]
        query_valid_rows = None
        if thd_layout is not None:
            scores = scores.unsqueeze(0)
            global_indices = global_indices.unsqueeze(0)
            query_valid_rows = thd_layout.valid_tokens
        is_cp = thd_layout is not None and thd_layout.cp_size > 1
        loss = compute_dsa_indexer_loss(
            # The shared helper adds masks in place; keep the scoring/selection tensor intact.
            scores.clone(),
            global_indices,
            query.detach(),
            global_kv.detach().unsqueeze(2).expand(-1, -1, num_heads, -1),
            self.softmax_scale,
            self.config.dsa_indexer_loss_coeff,
            self.config.dsa_indexer_use_sparse_loss,
            self.pg_collection,
            mask=mask,
            query_valid_rows=query_valid_rows,
            calculate_per_token_loss=self.config.calculate_per_token_loss or is_cp,
            non_compressed_lse=non_compressed_lse,
        )
        if is_cp and not self.config.calculate_per_token_loss:
            loss = loss / thd_layout.cu_seqlens[-1].to(torch.float32).clamp_min(1)
        return loss

    def _attention_inputs(self, local, window, global_kv=None, topk=None):
        """Lower shared logical indices out of place for this consumer's KV buffer."""
        if global_kv is None:
            return local, window
        if local.ndim == 2:
            global_kv = global_kv.squeeze(1)
        indices = torch.cat((window, torch.where(topk >= 0, topk + local.shape[0], -1)), -1)
        return torch.cat((local, global_kv), dim=0), indices

    def _build_fused_thd_indices(self, query, topk, state, *, need_window=False, halo=0):
        """Reuse main's document-aware packed address lowering and compaction."""
        layout = state.thd_layout
        local_topk = None
        mapping = None
        compressed_cu = None
        compressed_rows = 0
        if topk is not None:
            compressed_cu = state.compressed_layout.cu_seqlens_padded
            starts = compressed_cu[layout.sequence_ids.clamp_min(0)][:, None]
            local_topk = torch.where(topk >= 0, topk - starts, -1)
            compressed_rows = state.global_kv_flat.shape[0]
            mapping = torch.arange(compressed_rows, device=query.device, dtype=torch.int64)
        indices, lengths, _, padding = packed_layout.build_attention_indices(
            layout.cu_seqlens_padded,
            layout.global_start,
            query.shape[0],
            halo,
            self.config.csa_window_size,
            self.compress_ratio,
            0 if topk is None else topk.shape[-1],
            compressed_topk=local_topk,
            cu_seqlens_compressed=compressed_cu,
            seq_to_rank_row=mapping,
            compressed_rows=compressed_rows,
            cu_seqlens_unpadded=layout.cu_seqlens,
            output_alignment=get_flash_mla_topk_alignment(),
        )
        if need_window:
            state.fused_window_indices = indices[:, : self.config.csa_window_size]
        indices, lengths = _compact_flat_topk_idxs(indices)
        return indices, lengths, padding

    def _fused_indices(self, query, window, topk, state, *, need_window=False, halo=0):
        """Lower and compact once per index source; Reuse shares indices and lengths."""
        if state.fused_halo_size != halo:
            # A ratio transition can change the halo when the window is small.
            # SWA layers do not overwrite this compressed-index cache.
            state.fused_indices = state.fused_topk_length = state.fused_q_padding_mask = None
            state.fused_window_indices = None
            state.fused_halo_size = halo
        window_size = self.config.csa_window_size if window is None else window.shape[-1]
        have_window = (
            not need_window
            or window is not None
            or (
                state.fused_window_indices is not None
                and state.fused_window_indices.shape[-1] == window_size
            )
        )
        if (
            state.fused_indices is not None
            and state.fused_window_size == window_size
            and have_window
        ):
            return state.fused_indices
        if window is None:
            state.fused_indices, state.fused_topk_length, state.fused_q_padding_mask = (
                self._build_fused_thd_indices(
                    query, topk, state, need_window=need_window, halo=halo
                )
            )
            state.fused_window_size = window_size
            return state.fused_indices
        if state.thd_layout is None:
            seq_len, batch = query.shape[:2]
            window = window.reshape(batch * seq_len, -1)
            topk = topk.reshape(batch * seq_len, -1)
            batch_ids = torch.arange(batch, device=query.device).repeat_interleave(seq_len)[:, None]
            window = torch.where(window >= 0, window + batch_ids * seq_len, -1)
            topk = torch.where(topk >= 0, topk + batch_ids * state.global_kv.shape[0], -1)
            local_rows = batch * seq_len
        else:
            local_rows = halo + query.shape[0]
        state.fused_indices = (
            torch.cat((window, torch.where(topk >= 0, topk + local_rows, -1)), -1)
            .int()
            .contiguous()
        )
        if state.thd_layout is None:
            # Retain V4's sequence-major Q/output. Only key addresses are
            # batch-major; reorder query rows once per index source.
            state.fused_indices = (
                state.fused_indices.reshape(batch, seq_len, -1)
                .transpose(0, 1)
                .reshape(batch * seq_len, -1)
                .contiguous()
            )
        state.fused_indices, state.fused_topk_length = _compact_flat_topk_idxs(state.fused_indices)
        state.fused_q_padding_mask = (
            (state.fused_topk_length == 0) if state.thd_layout is not None else None
        )
        state.fused_window_size = window_size
        return state.fused_indices

    def _fused_attention(
        self, query, local, window, global_kv=None, topk=None, state=None, out_rope=None
    ):
        """Use main's sparse kernels and packed backward padding contract."""
        is_thd = query.ndim == 3
        halo = local.shape[0] - query.shape[0] if is_thd else 0
        if global_kv is None and not is_thd:
            indices, lengths = build_flat_topk_idxs(window, batch_size=query.shape[1], compact=True)
            return csa_sparse_attn(
                query,
                local,
                self.attn_sink,
                indices,
                self.softmax_scale,
                topk_length=lengths,
                out_rope=out_rope,
            )
        metadata = shared_kv = None
        if global_kv is None:
            indices, lengths, padding = self._build_fused_thd_indices(query, None, state, halo=halo)
            kv, parts = local.contiguous(), None
            if REUSE_INDICES:
                # Already compact: the attention wrapper need not compact them again.
                metadata = SparseIndexMetadata(indices, lengths, padding)
        else:
            indices = self._fused_indices(query, window, topk, state, halo=halo)
            lengths, padding = state.fused_topk_length, state.fused_q_padding_mask
            local_flat = (
                local.contiguous()
                if is_thd
                else local.transpose(0, 1).reshape(-1, local.shape[-1]).contiguous()
            )
            if REUSE_INDICES:
                metadata = state.index_metadata()
            buffer = state.shared_kv_buffer(local_flat) if SHARED_KV else None
            if buffer is None:
                kv = torch.cat((local_flat, state.global_kv_flat))
                parts = (local_flat[:0], local_flat, state.global_kv_flat)
            else:
                kv, parts, shared_kv = None, None, (buffer, local_flat, state.global_kv_flat)
        output = packed_csa_sparse_attn(
            query.reshape(-1, query.shape[-2], query.shape[-1]),
            kv,
            self.attn_sink,
            indices,
            self.softmax_scale,
            topk_length=lengths,
            kv_reconstruction_parts=parts,
            q_padding_mask=padding,
            out_rope=out_rope,
            index_metadata=metadata,
            shared_kv=shared_kv,
        )
        return output if is_thd else output.reshape(query.shape[0], query.shape[1], -1)

    def _forward_unfused(
        self, query, local, window, x, qr, state, use_indexer_loss, out_rope=None, **shared_kwargs
    ):
        """Native semantic reference, also handling empty packed batches."""
        loss = None
        kv, indices = local, window
        if self.compress_ratio:
            global_kv, topk, scores = self._shared_global_attention(
                x, qr, state, use_indexer_loss=use_indexer_loss, **shared_kwargs
            )
            if scores is not None:
                loss = self._compute_indexer_loss(
                    query, local, global_kv, window, topk, scores, thd_layout=state.thd_layout
                )
            kv, indices = self._attention_inputs(local, window, global_kv, topk)
        # Repeated KV positions accumulate their gradients in FP32.
        is_thd = query.ndim == 3
        output = unfused_compressed_sparse_attn(
            query.unsqueeze(1) if is_thd else query,
            kv.float().unsqueeze(1) if is_thd else kv.float(),
            self.attn_sink,
            indices.unsqueeze(0) if is_thd else indices,
            self.softmax_scale,
        )
        if is_thd:
            output = output.squeeze(1)
        if out_rope is not None:
            # An empty fused batch also reaches this native fallback. Keep its
            # identity gradient; nonempty fallbacks need differentiable RoPE.
            flat = output.reshape(-1, query.shape[-2], self.config.v_head_dim)
            output = out_rope.apply(flat).view_as(output)
        return output, loss

    @component("swa")
    def _forward_fused_no_indexer(self, query, local, window, state, out_rope=None):
        """Window-only layer: one sparse-attention forward/backward."""
        return self._fused_attention(query, local, window, state=state, out_rope=out_rope), None

    @component("csa")
    def _forward_fused_indexer_training(
        self, query, local, window, x, qr, state, out_rope=None, **shared_kwargs
    ):
        """Full/Reindex with supervision: shared selection, joint attention/KL autograd."""
        global_kv, topk, scores = self._shared_global_attention(
            x, qr, state, use_indexer_loss=True, **shared_kwargs
        )
        need_window = (
            not isinstance(scores, CSA2IndexerInputs) or not self.config.dsa_indexer_use_sparse_loss
        )
        halo = local.shape[0] - query.shape[0] if state.thd_layout is not None else 0
        indices = self._fused_indices(
            query, window, topk, state, need_window=need_window, halo=halo
        )
        if window is None and need_window:
            window = state.fused_window_indices
        if isinstance(scores, CSA2IndexerInputs):
            return fused_csa2_indexer_sparse_attn(
                scores,
                query,
                local,
                global_kv,
                self.attn_sink,
                window,
                topk,
                self.softmax_scale,
                self.config.dsa_indexer_loss_coeff,
                self.config.dsa_indexer_use_sparse_loss,
                self.config.calculate_per_token_loss,
                global_kv_flat=state.global_kv_flat,
                attention_indices=indices,
                attention_topk_length=state.fused_topk_length,
                q_padding_mask=state.fused_q_padding_mask,
                out_rope=out_rope,
                kv_buffer=(
                    state.shared_kv_buffer(local)
                    if SHARED_KV and state.thd_layout is not None
                    else None
                ),
                index_metadata=state.index_metadata() if REUSE_INDICES else None,
            )
        # Keep independently selectable native indexer math for diagnosis.
        output = self._fused_attention(query, local, window, global_kv, topk, state, out_rope)
        loss = self._compute_indexer_loss(
            query, local, global_kv, window, topk, scores, thd_layout=state.thd_layout
        )
        return output, loss

    @component("csa")
    def _forward_fused_indexer_no_loss(
        self, query, local, window, x, qr, state, out_rope=None, **shared_kwargs
    ):
        """Full/Reindex without auxiliary supervision; selection stays discrete."""
        global_kv, topk, _ = self._shared_global_attention(x, qr, state, **shared_kwargs)
        return self._fused_attention(query, local, window, global_kv, topk, state, out_rope), None

    @component("csa")
    def _forward_fused_reuse(
        self, query, local, window, x, qr, state, out_rope=None, **shared_kwargs
    ):
        """Consume the owner's shared KV/Top-K without indexer projection or loss."""
        global_kv, topk, _ = self._shared_global_attention(x, qr, state, **shared_kwargs)
        return self._fused_attention(query, local, window, global_kv, topk, state, out_rope), None

    def _forward_attention(
        self, query, local, window, x, qr, state, use_indexer_loss, out_rope=None, **shared_kwargs
    ):
        """Dispatch the same selection, supervision and attention paths for CP=1 and CP>1."""
        if not self.use_fused_kernels or query.shape[0] == 0:
            return self._forward_unfused(
                query, local, window, x, qr, state, use_indexer_loss, out_rope, **shared_kwargs
            )
        if not self.compress_ratio:
            return self._forward_fused_no_indexer(query, local, window, state, out_rope)
        if not self.is_index_source:
            return self._forward_fused_reuse(
                query, local, window, x, qr, state, out_rope, **shared_kwargs
            )
        if use_indexer_loss:
            return self._forward_fused_indexer_training(
                query, local, window, x, qr, state, out_rope, **shared_kwargs
            )
        return self._forward_fused_indexer_no_loss(
            query, local, window, x, qr, state, out_rope, **shared_kwargs
        )

    def _forward_thd_cp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        x: torch.Tensor,
        qr: torch.Tensor,
        boundary_hidden: torch.Tensor,
        boundary_kv: torch.Tensor,
        state: CSA2State,
        cp_group: torch.distributed.ProcessGroup,
        use_indexer_loss: bool,
        out_rope: OutputRopeParams | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Address halo/local KV, then use the shared Full/Reindex/Reuse training paths."""
        layout = state.thd_layout
        if boundary_kv.ndim != 3 or boundary_kv.shape[1:] != key.shape[1:]:
            raise ValueError("CSA2 CP boundary KV must have shape [halo, 1, head_dim]")
        halo = boundary_kv.shape[0]
        if halo < self.config.csa_window_size - 1:
            raise ValueError("CSA2 CP boundary KV does not cover the attention window")
        boundary_rows = torch.arange(halo, device=query.device) + layout.global_start - halo
        _, _, boundary_valid = get_thd_token_metadata(
            layout.cu_seqlens, layout.cu_seqlens_padded, boundary_rows
        )
        if FUSED_PAD_MASK:
            (boundary_kv,) = _mask_padding_rows(boundary_valid, boundary_kv)
        else:
            (boundary_kv,) = _zero_padding_rows(~boundary_valid[:, None, None], boundary_kv)
        local = torch.cat((boundary_kv, key), dim=0).squeeze(1)
        window = None
        if not self.use_fused_kernels or query.shape[0] == 0:
            query_rows = (
                torch.arange(layout.total_tokens, device=query.device) + layout.global_start
            )
            key_rows = (
                query_rows[:, None]
                - self.config.csa_window_size
                + 1
                + torch.arange(self.config.csa_window_size, device=query.device)
            )
            sequence_ids, _, valid = get_thd_token_metadata(
                layout.cu_seqlens, layout.cu_seqlens_padded, key_rows.contiguous()
            )
            valid = (
                valid
                & layout.valid_tokens[:, None]
                & (sequence_ids == layout.sequence_ids[:, None])
            )
            window = (key_rows - layout.global_start + halo).masked_fill(~valid, -1)
        return self._forward_attention(
            query,
            local,
            window,
            x,
            qr,
            state,
            use_indexer_loss,
            out_rope=out_rope,
            boundary_hidden=boundary_hidden,
            cp_group=cp_group,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        *,
        packed_seq_params: PackedSeqParams | None = None,
        x: torch.Tensor,
        qr: torch.Tensor,
        boundary_hidden: torch.Tensor | None = None,
        boundary_kv: torch.Tensor | None = None,
        csa2_state: CSA2State | None = None,
        thd_layout: CSA2THDLayout | None = None,
        out_rope: OutputRopeParams | None = None,
    ) -> torch.Tensor:
        """Attend jointly to causal window and selected global latents using one softmax.

        As in DSv4 CSA, attention_mask is unused: sparse indices and packed
        sequence metadata define causal visibility and sequence boundaries.
        """
        cp_group = self.pg_collection.cp
        if packed_seq_params is not None and packed_seq_params.cp_group is not None:
            cp_group = packed_seq_params.cp_group
        cp_size = get_pg_size(cp_group)
        if cp_size > 1:
            if packed_seq_params is None or boundary_hidden is None or boundary_kv is None:
                raise ValueError("CSA2 CP requires THD metadata and the DSv4 boundary exchange")
        elif boundary_hidden is not None or boundary_kv is not None:
            raise ValueError("CSA2 boundary tensors require a CP group larger than one")
        is_thd = packed_seq_params is not None
        token_rows = None
        if is_thd:
            if packed_seq_params.qkv_format != "thd":
                raise NotImplementedError("CSA2 packed sequences require qkv_format='thd'.")
            if query.ndim != 3 or key.shape != (query.shape[0], 1, query.shape[-1]):
                raise ValueError("CSA2 THD expects query [T, heads, dim] and key [T, 1, dim].")
            if thd_layout is None:
                thd_layout = build_csa2_thd_layout(
                    packed_seq_params, query.shape[0], cp_group=cp_group
                )
            else:
                thd_layout.validate_compatible(packed_seq_params, query.shape[0], cp_group)
            if out_rope is not None:
                # Use query-document positions, including contiguous CP slices
                # and zero positions for logical padding/unassigned capacity.
                out_rope = replace(
                    out_rope,
                    cu_seqlens_q=thd_layout.cu_seqlens_padded,
                    position_ids=thd_layout.position_ids,
                    cp_rank=0,
                    cp_size=1,
                )
            # The DSv4 QKV wrapper returns packed qr without its dummy batch axis.
            if qr.ndim == 2:
                qr = qr.unsqueeze(1)
            if x.ndim != 3 or x.shape[:2] != (query.shape[0], 1) or qr.shape[:2] != x.shape[:2]:
                raise ValueError(
                    "CSA2 THD hidden states and query latents must have shape [T, 1, dim]."
                )
            invalid = None if FUSED_PAD_MASK else ~thd_layout.valid_tokens[:, None, None]
            if REUSE_INDICES and SPARSE_PAD_ZERO and csa2_state is not None:
                token_rows = csa2_state.token_padding_rows(thd_layout)
            # Query and key are the large ones. x and qr also feed the indexer and the
            # compressor; keep them out of place.
            query, key = _zero_padding_rows_inplace(
                thd_layout.valid_tokens, query, key, rows=token_rows
            )
            # MCORE_CSA2_EARLY_COMPRESSOR: a KV source's QKV projection masked them already.
            masked = csa2_early_compressor.masked_inputs(csa2_state, self.layer_idx, x, qr)
            if masked is not None:
                x, qr = masked
            elif not FUSED_PAD_MASK:
                x, qr = _zero_padding_rows(invalid, x, qr)
            elif self.compress_ratio and (self.is_kv_source or self.is_index_source):
                x, qr = _mask_padding_rows(thd_layout.valid_tokens, x, qr)
            else:
                # Only the compressor and the indexer of Full and Reindex layers read x and qr
                # (_shared_global_attention); SWA and Reuse layers need no masked copies.
                x = qr = None
        elif thd_layout is not None:
            raise ValueError("CSA2 THD layout requires packed sequence metadata.")
        elif query.ndim != 4 or query.shape[0] == 0:
            raise ValueError("CSA2 expects a nonempty [sequence, batch, heads, head_dim] query.")
        if csa2_state is None:
            if self.compress_ratio and not self.is_kv_source:
                raise ValueError(
                    "CSA2 Reindex/Reuse requires an explicit csa2_state shared with its Full "
                    "owner for this forward."
                )
            csa2_state = CSA2State()
        csa2_state.validate_forward(self.layer_idx, query, thd_layout=thd_layout)
        seq_len, batch = query.shape[0], 1 if is_thd else query.shape[1]
        use_indexer_loss = (
            self.training
            and torch.is_grad_enabled()
            and (self.config.dsa_indexer_loss_coeff or 0.0) > 0
        )
        if cp_size > 1:
            output, indexer_loss = self._forward_thd_cp(
                query,
                key,
                x,
                qr,
                boundary_hidden,
                boundary_kv,
                csa2_state,
                cp_group,
                use_indexer_loss,
                out_rope=out_rope,
            )
        else:
            if is_thd and self.use_fused_kernels and query.is_cuda and seq_len > 0:
                # Build the final physical indices after selection. Reuse layers
                # consume the source's cache without constructing a window matrix.
                indices = None
            elif is_thd:
                indices = get_window_topk_idxs_thd(
                    self.config.csa_window_size, thd_layout.cu_seqlens_padded, total_q=seq_len
                )
                # DSv4's window helper returns segment-local positions; native THD
                # sparse attention consumes physical flat rows in the packed KV.
                starts = thd_layout.cu_seqlens_padded[thd_layout.sequence_ids.clamp_min(0)]
                indices = torch.where(indices >= 0, indices + starts[:, None], -1)
                valid_window = (
                    (indices >= 0)
                    & thd_layout.valid_tokens[:, None]
                    & thd_layout.valid_tokens[indices.clamp_min(0).long()]
                )
                indices = indices.masked_fill(~valid_window, -1)
            else:
                indices = get_window_topk_idxs(
                    self.config.csa_window_size, batch, seq_len, query.device
                )
            local = key.squeeze(-2)
            output, indexer_loss = self._forward_attention(
                query, local, indices, x, qr, csa2_state, use_indexer_loss, out_rope
            )
        if is_thd and (out_rope is None or not self.use_fused_kernels or seq_len == 0):
            (output,) = _zero_padding_rows_inplace(thd_layout.valid_tokens, output, rows=token_rows)
        if indexer_loss is not None:
            # The tracker averages microbatches, so report a token mean in either
            # reduction mode. Backward still receives the raw sum in per-token mode.
            logged_loss = indexer_loss.detach()
            if self.config.calculate_per_token_loss:
                token_count = thd_layout.cu_seqlens[-1].clamp_min(1) if is_thd else seq_len * batch
                logged_loss = logged_loss / token_count
            if not csa2_state.defer_indexer_loss:
                DSAIndexerLossLoggingHelper.save_loss_to_tracker(
                    loss=logged_loss,
                    layer_number=self.layer_idx + 1,
                    num_layers=self.config.num_layers,
                    reduce_group=cp_group if cp_size > 1 else None,
                )
            if csa2_state.defer_indexer_loss:
                csa2_state.indexer_loss = indexer_loss
            else:
                output = DSAIndexerLossAutoScaler.apply(output, indexer_loss)
        # Keep this after attention and auxiliary-loss construction: both need
        # canonical keys. The slice and its backward are captured with attention.
        csa2_state.finish_shared_tensors(self.layer_idx, cp_group)
        csa2_state.last_layer = self.layer_idx
        return output

    def backward_dw(self) -> None:
        """Flush the compressor and indexer linears using the existing DSv4 interface."""
        if self.compressor is not None:
            self.compressor.backward_dw()
        if self.indexer is not None:
            self.indexer.backward_dw()
