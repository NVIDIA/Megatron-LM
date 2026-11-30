# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Context-parallel batch partitioning helpers."""

from copy import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable

import torch

from megatron.core.packed_seq_params import PackedSeqParams

from .layout import CPLayout, THDCPLayoutPlan, _build_thd_zigzag_metadata, build_thd_cp_layout_plan
from .module import attach_cp_layout_views


@dataclass(eq=False)
class ContextParallelBatch:
    """Batch views and reusable metadata prepared for the requested CP layouts.

    Entries with the same layout key in ``batches_by_layout`` and
    ``packed_seq_params_by_layout`` describe the same token ordering. Dense attention masks are
    the exception: their query rows remain zigzag because that is the layout consumed by softmax
    attention. Accessors default to ``boundary_layout``, and ``thd_plan`` connects the two packed
    token orderings.
    """

    boundary_layout: CPLayout
    batches_by_layout: dict[CPLayout, Dict[str, Any]]
    packed_seq_params_by_layout: dict[CPLayout, PackedSeqParams | None]
    thd_plan: THDCPLayoutPlan | None = None

    def __post_init__(self) -> None:
        """Attach concrete layouts without mutating caller-owned packed metadata."""
        params_by_layout = {}
        for layout, params in self.packed_seq_params_by_layout.items():
            if layout not in ("contiguous", "zigzag"):
                raise ValueError(f"Expected a concrete CP layout, got {layout!r}")
            if params is not None:
                if params.cp_partition_mode not in (None, layout):
                    raise ValueError(
                        f"Packed metadata layout {params.cp_partition_mode!r} does not match "
                        f"the batch view {layout!r}"
                    )
                if params.cp_partition_mode is None:
                    # A shallow copy preserves precomputed seq_idx and avoids repeating
                    # PackedSeqParams.__post_init__ for every view of the same batch.
                    params = copy(params)
                    params.cp_partition_mode = layout
            params_by_layout[layout] = params
        if any(
            params is not self.packed_seq_params_by_layout[layout]
            for layout, params in params_by_layout.items()
        ):
            self.packed_seq_params_by_layout = params_by_layout

    def prepare_module_layouts(self):
        """Prebuild acyclic module views once; legacy/auto graph metadata stays unchanged."""
        params = self.get_packed_seq_params()
        if self.thd_plan is not None and params.cp_layout_views is None:
            self.packed_seq_params_by_layout = attach_cp_layout_views(
                self.packed_seq_params_by_layout, self.thd_plan
            )
        return self

    @classmethod
    def from_single_layout(
        cls, layout: CPLayout, batch: Dict[str, Any], packed_seq_params: PackedSeqParams | None
    ) -> "ContextParallelBatch":
        """Wrap an already-partitioned batch that has one physical CP layout."""
        return cls(
            boundary_layout=layout,
            batches_by_layout={layout: batch},
            packed_seq_params_by_layout={layout: packed_seq_params},
        )

    def get_batch(self, layout: CPLayout | None = None) -> Dict[str, Any]:
        """Return the batch view for a layout, defaulting to the boundary layout."""
        if layout is None:
            layout = self.boundary_layout
        return self.batches_by_layout[layout]

    def get_packed_seq_params(self, layout: CPLayout | None = None) -> PackedSeqParams | None:
        """Return packed metadata for a layout, defaulting to the boundary layout."""
        if layout is None:
            layout = self.boundary_layout
        return self.packed_seq_params_by_layout[layout]


def _get_batch_on_this_cp_rank_contiguous(
    batch: Dict[str, Any], cp_group: torch.distributed.ProcessGroup
) -> Dict[str, Any]:
    """Use contiguous CP shards while keeping dense attention-mask queries zigzag."""
    cp_size = torch.distributed.get_world_size(cp_group)
    cp_rank = torch.distributed.get_rank(cp_group)

    sequence_keys = (
        "tokens",
        "labels",
        "loss_mask",
        "position_ids",
        "decoder_input",
        "mtp_input_mask",
        "padding_mask",
    )
    if cp_size == 1:
        return batch

    for key, val in batch.items():
        if val is None:
            continue
        if key == 'attention_mask':
            seq_dim = 2
            if val.shape[seq_dim] % (2 * cp_size) != 0:
                raise ValueError(
                    "The attention-mask sequence length must be divisible by 2 * CP size, "
                    f"got {val.shape[seq_dim]} and CP size {cp_size}."
                )
            segment_len = val.shape[seq_dim] // (2 * cp_size)
            front = val.narrow(seq_dim, cp_rank * segment_len, segment_len)
            back = val.narrow(seq_dim, (2 * cp_size - cp_rank - 1) * segment_len, segment_len)
            batch[key] = torch.cat((front, back), dim=seq_dim)
            continue

        if key not in sequence_keys:
            continue

        seq_dim = 1
        if val.shape[seq_dim] % (2 * cp_size) != 0:
            raise ValueError(
                "The sequence length must be divisible by 2 * CP size so the contiguous shard "
                "can be redistributed to zigzag attention, "
                f"got {val.shape[seq_dim]} and CP size {cp_size} for {key!r}."
            )
        local_seq_len = val.shape[seq_dim] // cp_size
        batch[key] = val.narrow(seq_dim, cp_rank * local_seq_len, local_seq_len).contiguous()

    return batch


def _get_batch_on_this_cp_rank_padded_zigzag(
    batch: Dict[str, Any],
    cp_group: torch.distributed.ProcessGroup,
    rank_order_indices: torch.Tensor,
    target_cu_seqlens_padded: torch.Tensor,
) -> Dict[str, Any]:
    """Build a packed zigzag shard padded for TE context-parallel attention."""
    cp_size = torch.distributed.get_world_size(cp_group)
    cp_rank = torch.distributed.get_rank(cp_group)
    if cp_size == 1:
        return batch

    sequence_tensor = None
    sequence_keys = (
        "tokens",
        "labels",
        "loss_mask",
        "position_ids",
        "decoder_input",
        "mtp_input_mask",
        "padding_mask",
    )
    for key in sequence_keys:
        sequence_tensor = batch.get(key)
        if sequence_tensor is not None:
            break
    cu_seqlens = batch['cu_seqlens'].squeeze(0)
    cu_seqlens_padded = batch.get('cu_seqlens_padded')
    if cu_seqlens_padded is not None:
        cu_seqlens_padded = cu_seqlens_padded.squeeze(0)
    physical_cu_seqlens = cu_seqlens if cu_seqlens_padded is None else cu_seqlens_padded
    if sequence_tensor is not None:
        source_positions = torch.arange(
            sequence_tensor.size(1), dtype=physical_cu_seqlens.dtype, device=sequence_tensor.device
        )
        sequence_ids = torch.searchsorted(physical_cu_seqlens[1:], source_positions, right=True)
        valid_ends = physical_cu_seqlens[:-1] + cu_seqlens[1:] - cu_seqlens[:-1]
        source_valid = source_positions < valid_ends.index_select(0, sequence_ids)
        index = rank_order_indices.view(cp_size, -1)[cp_rank]
        valid_index = index.clamp_min(0)
        padding = (index < 0) | ~source_valid.index_select(0, valid_index)
        for key in sequence_keys:
            tensor = batch.get(key)
            if tensor is not None:
                local_tensor = tensor.index_select(1, valid_index)
                padding_shape = (1, -1, *((1,) * (tensor.dim() - 2)))
                fill_value = True if key == "padding_mask" else 0
                batch[key] = local_tensor.masked_fill(padding.view(padding_shape), fill_value)
    batch['cu_seqlens_padded'] = target_cu_seqlens_padded.unsqueeze(0)
    if batch.get('max_seqlen') is not None:
        max_seqlen = (target_cu_seqlens_padded[1:] - target_cu_seqlens_padded[:-1]).max()
        batch['max_seqlen'] = max_seqlen.reshape_as(batch['max_seqlen'])
    return batch


def _build_packed_seq_params(
    batch: Dict[str, Any],
    layout: CPLayout,
    cp_size: int,
    tokens_per_sample: int | None,
    use_logical_qkv_seqlens: bool = False,
    pad_between_seqs: bool | None = None,
    tp_cp_group: torch.distributed.ProcessGroup | None = None,
) -> PackedSeqParams | None:
    """Build packed sequence metadata for one physical CP layout."""
    cu_seqlens = batch.get('cu_seqlens')
    if cu_seqlens is None:
        return None

    cu_seqlens = cu_seqlens.squeeze(0)
    cu_seqlens_padded = batch.get('cu_seqlens_padded')
    if cu_seqlens_padded is not None:
        cu_seqlens_padded = cu_seqlens_padded.squeeze(0)
    physical_cu_seqlens = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
    qkv_cu_seqlens = (
        cu_seqlens
        if (layout == "contiguous" and cp_size > 1) or use_logical_qkv_seqlens
        else physical_cu_seqlens
    )
    if layout == "contiguous" and cp_size > 1 and pad_between_seqs is None:
        # TE's sync-free default uses object identity. Independently materialized
        # but equal boundaries are still unpadded and must remain eligible for FA.
        pad_between_seqs = cu_seqlens_padded is not None and not torch.equal(
            cu_seqlens, cu_seqlens_padded
        )

    max_seqlen = int(batch['max_seqlen'].item())
    local_cp_size = batch.get('local_cp_size')
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=qkv_cu_seqlens,
        cu_seqlens_kv=qkv_cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv_padded=cu_seqlens_padded,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
        local_cp_size=int(local_cp_size.item()) if local_cp_size is not None else None,
        cp_group=batch.get('dynamic_cp_group'),
        tp_cp_group=tp_cp_group,
        total_tokens=int(physical_cu_seqlens[-1].item()),
        tokens_per_sample=tokens_per_sample,
        pad_between_seqs=pad_between_seqs,
        cp_partition_mode=layout,
    )


def get_batches_on_this_cp_rank(
    batch: Dict[str, Any],
    boundary_layout: CPLayout,
    dynamic_cp: bool,
    cp_group: torch.distributed.ProcessGroup | None,
    additional_layouts: Iterable[CPLayout] = (),
    dynamic_cp_group_func: Callable[[int], torch.distributed.ProcessGroup] | None = None,
    use_per_sequence_balancing: bool = False,
    sequence_parallel: bool = False,
    tp_group: torch.distributed.ProcessGroup | None = None,
    tp_cp_group: torch.distributed.ProcessGroup | None = None,
    tokens_per_sample: int | None = None,
) -> ContextParallelBatch:
    """Partition a batch and prepare metadata for the requested CP layouts.

    The input is already broadcast over TP but has not yet been partitioned over CP. A caller
    may request additional physical views when different consumers need different layouts. The
    boundary view is always included and is the default returned by ``ContextParallelBatch``.

    Packed CP batches need special handling when layout conversion requires a padded zigzag
    view, when the standard sharder would balance the flattened sample instead of each sequence,
    or under dynamic CP, whose runtime group is resolved from ``local_cp_size``. The same rank
    ordering is used to build the zigzag batch tensors and their
    ``PackedSeqParams``. When both layouts are requested, it also defines the
    activation-conversion plan. All other cases use the standard batch sharder.

    A ``None`` CP group represents a size-one CP domain and leaves sequence tensors unchanged.
    """
    from megatron.core.utils import _resolve_dynamic_cp_group_for_batch, get_batch_on_this_cp_rank

    if dynamic_cp:
        # Resolve once before selecting layouts. In particular, CP size and the
        # TPxCP conversion plan must describe this microbatch's runtime group,
        # including the real singleton group used for CP-off execution.
        batch = dict(batch)
        cp_group = _resolve_dynamic_cp_group_for_batch(batch, dynamic_cp_group_func)

    requested_layouts = set(additional_layouts)
    requested_layouts.add(boundary_layout)
    cp_size = 1 if cp_group is None else torch.distributed.get_world_size(cp_group)
    fixed_row = use_per_sequence_balancing and not dynamic_cp

    build_packed_zigzag_view = (
        cp_size > 1
        and batch.get('cu_seqlens') is not None
        and "zigzag" in requested_layouts
        and (dynamic_cp or fixed_row or "contiguous" in requested_layouts)
    )
    build_thd_plan = build_packed_zigzag_view and ("contiguous" in requested_layouts or fixed_row)

    if build_packed_zigzag_view:
        # Build the padded zigzag ordering directly from the unsharded batch metadata.
        cu_seqlens = batch['cu_seqlens'].squeeze(0)
        cu_seqlens_padded = batch.get('cu_seqlens_padded')
        if cu_seqlens_padded is not None:
            cu_seqlens_padded = cu_seqlens_padded.squeeze(0)
        tp_size = tp_group.size() if sequence_parallel else 1
        zigzag_metadata = _build_thd_zigzag_metadata(
            cu_seqlens, cu_seqlens_padded, cp_size, tp_size
        )

        batches_by_layout = {
            "zigzag": _get_batch_on_this_cp_rank_padded_zigzag(
                (
                    {
                        key: batch.get(key)
                        for key in (
                            "cu_seqlens",
                            "cu_seqlens_padded",
                            "max_seqlen",
                            "local_cp_size",
                            "dynamic_cp_group",
                        )
                    }
                    if fixed_row
                    else dict(batch)
                ),
                cp_group=cp_group,
                rank_order_indices=zigzag_metadata.rank_order_indices,
                target_cu_seqlens_padded=zigzag_metadata.cu_seqlens_padded,
            )
        }
        if "contiguous" in requested_layouts:
            batches_by_layout["contiguous"] = get_batch_on_this_cp_rank(
                dict(batch),
                dynamic_cp=dynamic_cp,
                cp_group=cp_group,
                dynamic_cp_group_func=dynamic_cp_group_func,
                use_contiguous_cp=True,
            )
        packed_seq_params_by_layout = {
            layout: _build_packed_seq_params(
                layout_batch,
                layout,
                cp_size,
                tokens_per_sample,
                use_logical_qkv_seqlens=layout == "zigzag",
                pad_between_seqs=(zigzag_metadata.pad_between_seqs if layout == "zigzag" else None),
                tp_cp_group=tp_cp_group if dynamic_cp else None,
            )
            for layout, layout_batch in batches_by_layout.items()
        }

        thd_plan = None
        if build_thd_plan:
            if "contiguous" not in packed_seq_params_by_layout:
                # Only metadata is needed for a zigzag-only fixed-row boundary.
                packed_seq_params_by_layout["contiguous"] = _build_packed_seq_params(
                    batch, "contiguous", cp_size, tokens_per_sample
                )
            # The route is a separate artifact connecting the two completed layout views.
            contiguous_packed_seq_params = packed_seq_params_by_layout["contiguous"]
            assert contiguous_packed_seq_params is not None
            assert contiguous_packed_seq_params.total_tokens is not None
            thd_plan = build_thd_cp_layout_plan(
                zigzag_metadata.rank_order_indices,
                contiguous_packed_seq_params.total_tokens,
                cp_group,
                sequence_parallel,
                tp_group,
                tp_cp_group,
            )
        if fixed_row:
            # Keep the PP/residual row fixed. THD compute consumers use the padded
            # per-document view, even when their layout policy is also "zigzag".
            compute_params = packed_seq_params_by_layout
            row_batch = get_batch_on_this_cp_rank(
                dict(batch), dynamic_cp=False, cp_group=cp_group, use_per_sequence_balancing=True
            )
            row_params = _build_packed_seq_params(row_batch, "zigzag", cp_size, tokens_per_sample)
            row_params.cp_sequence_balancing = True
            total_tokens = row_params.total_tokens
            if total_tokens % (2 * cp_size):
                raise ValueError("Fixed-row zigzag requires a token count divisible by 2 * CP")
            chunks = torch.arange(total_tokens, device=cu_seqlens.device).view(2 * cp_size, -1)
            cp_ranks = torch.arange(cp_size, device=cu_seqlens.device)
            row_order = torch.stack((cp_ranks, 2 * cp_size - cp_ranks - 1), dim=1).flatten()
            inverse_row_order = chunks.index_select(0, row_order).flatten().argsort()
            indices = zigzag_metadata.rank_order_indices
            row_indices = torch.where(
                indices >= 0, inverse_row_order[indices.clamp_min(0)], indices
            )
            row_plan = build_thd_cp_layout_plan(
                row_indices, total_tokens, cp_group, sequence_parallel, tp_group, tp_cp_group
            )
            public_params = {
                layout: row_params if layout == "zigzag" else compute_params[layout]
                for layout in requested_layouts
            }
            public_params = attach_cp_layout_views(
                public_params,
                thd_plan,
                compute_params_by_layout=compute_params,
                row_zigzag_plan=row_plan,
            )
            batches_by_layout["zigzag"] = row_batch
            return ContextParallelBatch(
                boundary_layout=boundary_layout,
                batches_by_layout=batches_by_layout,
                packed_seq_params_by_layout=public_params,
                # Public views are whole-row C/Z and use the existing fixed-shape route.
                thd_plan=None,
            )
        return ContextParallelBatch(
            boundary_layout=boundary_layout,
            batches_by_layout=batches_by_layout,
            packed_seq_params_by_layout=packed_seq_params_by_layout,
            thd_plan=thd_plan,
        )

    has_sequence_data = any(
        batch.get(key) is not None
        for key in (
            "tokens",
            "labels",
            "loss_mask",
            "position_ids",
            "attention_mask",
            "decoder_input",
            "mtp_input_mask",
            "padding_mask",
        )
    )
    if has_sequence_data and (cp_size > 1 or dynamic_cp):
        # Copy the dictionary because the CP sharder replaces sequence-valued entries in place.
        batches_by_layout = {
            layout: get_batch_on_this_cp_rank(
                dict(batch),
                dynamic_cp=dynamic_cp,
                cp_group=cp_group,
                dynamic_cp_group_func=dynamic_cp_group_func,
                use_per_sequence_balancing=use_per_sequence_balancing,
                use_contiguous_cp=layout == "contiguous",
            )
            for layout in requested_layouts
        }
    else:
        # CP size one needs no sharding; intermediate PP stages may also have metadata only.
        batches_by_layout = {layout: dict(batch) for layout in requested_layouts}

    # No shared conversion route exists in this path, so build metadata from each physical batch
    # view rather than deriving one layout's metadata from the other.
    packed_seq_params_by_layout = {
        layout: _build_packed_seq_params(
            batches_by_layout[layout],
            layout,
            cp_size,
            tokens_per_sample,
            tp_cp_group=tp_cp_group if dynamic_cp else None,
        )
        for layout in requested_layouts
    }

    return ContextParallelBatch(
        boundary_layout=boundary_layout,
        batches_by_layout=batches_by_layout,
        packed_seq_params_by_layout=packed_seq_params_by_layout,
    )
