# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from . import dsa_flashinfer_plan as plan_lib
from .metadata_base import MetadataBase


class FlashInferDSAMetadata(MetadataBase):
    """Per-step metadata of DSA-over-GQA inference through FlashInfer's DSA kernels
    (``dsa_backend="flashinfer"``; ``DSAMetadata`` serves ``"triton"``).

    Holds the step plan of ``dsa_flashinfer_plan`` (decode-path rows, 128-row prefill tiles, their
    union-core groups, threshold-sample counts) and FlashInfer's 64-key page table, in static
    buffers at their largest sizes. ``update`` builds the plan on the CPU from the step's request
    lengths; ``transfer`` copies it to the GPU and derives the page table from the step's block
    table (once per step, outside CUDA graphs); ``plan`` returns the views a DSA layer reads. A
    step's view sizes depend only on its padded batch, so captured graphs replay on any batch that
    fits them.

    With speculative decoding a decode request adds up to ``decode_tokens = 1 + k`` rows. The MTP
    draft head's forwards, whose lengths exist only on the GPU, stage an all-decode-path plan
    directly on the GPU instead (``stage_decode_rows``).

    The union core's group size is picked per step to fit FlashInfer's ``union_key_limit``
    (``union_key_limits``: the limit of each group size) for the keys the step's rows can see:
    the configured ``max_sequence_length`` under CUDA graphs, the step's longest request when
    eager. A configuration that no group can serve is rejected here.
    """

    def __init__(
        self,
        *,
        max_requests: int,
        max_tokens: int,
        max_kv_blocks: int,
        block_size_tokens: int,
        max_sequence_length: int,
        query_heads: int,
        index_topk: int,
        decode_tokens: int = 1,
        union_key_limits: Optional[Mapping[int, int]] = None,
    ) -> None:
        super().__init__()
        plan_lib.check_plan_rows(max_tokens)
        self.block_size_tokens = block_size_tokens
        self.max_sequence_length = max_sequence_length
        self.query_heads = query_heads
        # Most rows a decode-path request adds: 1 + the speculative tokens it verifies.
        self.decode_tokens = decode_tokens
        self.union_key_limits = dict(union_key_limits or {})
        # Raises now, rather than at the first long prefill, if no group covers the context.
        plan_lib.fitting_union_group(query_heads, max_sequence_length, self.union_key_limits)
        device = torch.cuda.current_device()
        tiles = plan_lib.plan_sizes(max_tokens, max_requests, False)["tiles"]
        tiled = tiles * plan_lib.TILE_ROWS
        # A decode-only step puts every row on the decode path: up to `decode_tokens` rows per
        # request (the MTP commit forward stages `decode_tokens - 1`).
        decode_capacity = max_requests * decode_tokens
        self._capacity = {
            "decode_requests": decode_capacity,
            "decode_lengths": decode_capacity,
            "tile_requests": tiles,
            "tile_ordinals": tiles,
            "row_ends": tiled,
            "query_rows": tiled,
            "request_rows": max_requests,
            "sample_ends": max_requests,
            # Groups can be as small as one row (fitting_union_group).
            "batch_starts": tiled + 1,
            "compact_rows": max_tokens,
            "compact_ends": max_tokens,
            "compact_ordinals": max_tokens,
            "tiled_compact": tiled,
        }
        total = sum(self._capacity.values())
        self._cpu_buf = torch.zeros(total, dtype=torch.int32, pin_memory=True)
        self._gpu_buf = torch.zeros(total, dtype=torch.int32, device=device)
        self._cpu_views, self._gpu_views, offset = {}, {}, 0
        for name, size in self._capacity.items():
            self._cpu_views[name] = self._cpu_buf[offset : offset + size]
            self._gpu_views[name] = self._gpu_buf[offset : offset + size]
            offset += size
        # The context's DSAKVOffload (megatron.core.inference.kv_offload), if any: every planned
        # forward with prefill tiles also stages its prefill requests' K/V blocks into HBM.
        self.offload = None
        self.page_table = torch.zeros(
            max_requests,
            plan_lib.page_table_columns(
                max_kv_blocks, block_size_tokens, max_sequence_length, index_topk
            ),
            dtype=torch.int32,
            device=device,
        )
        self.reset()

    def update(
        self,
        query_lengths: Sequence[int],
        kv_lengths: Sequence[int],
        *,
        padded_tokens: int,
        padded_requests: int,
        decode_only: bool,
        padded_prefill_requests: Optional[int] = None,
        union_keys: Optional[int] = None,
    ) -> None:
        """Build the step's plan on the CPU for requests that add ``query_lengths[i]`` tokens,
        the last at key ``kv_lengths[i] - 1``. ``padded_prefill_requests`` bounds the requests
        that take the prefill tiles (all ``padded_requests`` when not given). ``union_keys``
        bounds the keys any row sees, for the union core's group (``max_sequence_length`` when
        not given, as a CUDA graph needs)."""
        self._union_keys = min(self.max_sequence_length, union_keys or self.max_sequence_length)
        self._group = plan_lib.fitting_union_group(
            self.query_heads, self._union_keys, self.union_key_limits
        )
        arrays = plan_lib.build_step_plan(
            query_lengths,
            kv_lengths,
            padded_rows=padded_tokens,
            padded_requests=padded_requests,
            decode_only=decode_only,
            heads=self.query_heads,
            padded_prefill_requests=padded_prefill_requests,
            decode_tokens=self.decode_tokens,
            group=self._group,
        )
        for name, values in arrays.items():
            assert values.size <= self._capacity[name], name
            self._cpu_views[name][: values.size] = torch.from_numpy(values)
            self._lengths[name] = values.size
        self._sizes = plan_lib.plan_sizes(
            padded_tokens, padded_requests, decode_only, padded_prefill_requests, self.decode_tokens
        )
        self._page_rows = padded_requests
        if self.offload is not None:
            prefill = []
            if self._sizes["tiles"]:
                requests = plan_lib._StepRequests.from_lengths(query_lengths, kv_lengths)
                on_decode, _, _ = plan_lib._plan_decode_rows(
                    requests, self._sizes["decode_rows"], decode_only, self.decode_tokens
                )
                prefill = np.flatnonzero(~on_decode)
            self.offload.update_stage(kv_lengths, prefill, padded_requests)

    def transfer(
        self, block_table: torch.Tensor, non_blocking: bool, dummy_block: Optional[int] = None
    ) -> None:
        """Copy the plan to the GPU and fill the page table from the step's GPU block table.

        The step's own block table already maps padding to the dummy block. Other block tables
        (the eager MTP commit pass's) mark unused blocks and padding requests with -1: pass
        ``dummy_block`` to map those to the dummy block's pages, as ``stage_decode_rows`` does.
        """
        self._gpu_buf.copy_(self._cpu_buf, non_blocking=non_blocking)
        if dummy_block is not None:
            block_table = torch.where(block_table >= 0, block_table, dummy_block)
        plan_lib.fill_page_table(block_table, self.block_size_tokens, self.page_table)
        if self.offload is not None:
            self.offload.transfer_stage(block_table, non_blocking)

    def stage_decode_rows(
        self,
        row_requests: torch.Tensor,
        row_lengths: torch.Tensor,
        padded_rows: int,
        padded_requests: int,
        block_table: torch.Tensor,
        dummy_block: int,
    ) -> None:
        """Stage an all-decode-path plan directly on the GPU, for the MTP draft and CUDA-graphed
        commit forwards, whose lengths exist only on the GPU.

        Row ``r`` reads the first ``row_lengths[r]`` keys of block-table row
        ``row_requests[r]``; rows past ``row_requests.numel()`` (padding) read none. The plan's
        sizes depend only on ``padded_rows`` and ``padded_requests``, so captured graphs replay.
        No host synchronization. As in the step's own page table, unused (-1) blocks and every
        block of a request no row reads map to the dummy block's pages.

        Args:
            row_requests (Tensor): [n] block-table row of each real row.
            row_lengths (Tensor): [n] causal key count of each real row.
            padded_rows (int): Rows the forward runs, including padding.
            padded_requests (int): Block-table rows the forward reads.
            block_table (Tensor): [>=padded_requests, max_kv_blocks] block ids; the MTP forwards
                mark padding requests' blocks with -1.
            dummy_block (int): The KV cache's dummy block.
        """
        n = row_requests.numel()
        assert n <= padded_rows <= self._capacity["decode_requests"]
        requests = self._gpu_views["decode_requests"]
        lengths = self._gpu_views["decode_lengths"]
        requests[:n].copy_(row_requests, non_blocking=True)
        requests[n:padded_rows].zero_()
        lengths[:n].copy_(row_lengths, non_blocking=True)
        lengths[n:padded_rows].zero_()
        blocks = block_table[:padded_requests]
        read = torch.zeros(padded_requests, 1, dtype=torch.bool, device=blocks.device)
        read[row_requests] = True
        blocks = torch.where(read & (blocks >= 0), blocks, dummy_block)
        plan_lib.fill_page_table(blocks, self.block_size_tokens, self.page_table[:padded_requests])
        self._lengths = {name: 0 for name in self._capacity}
        self._lengths["decode_requests"] = padded_rows
        self._lengths["decode_lengths"] = padded_rows
        self._sizes = plan_lib.plan_sizes(padded_rows, padded_requests, decode_only=True)
        self._page_rows = padded_requests
        # No prefill tiles, so the union core does not run; keep the defaults of ``reset``.
        self._group = plan_lib.union_group(self.query_heads)
        self._union_keys = self.max_sequence_length

    def snapshot(self) -> Tuple[Any, ...]:
        """Opaque copy of the staged plan, for MTP forwards that run before the step's main
        forward and must leave its plan in place (``restore`` puts it back)."""
        return (
            self._gpu_buf.clone(),
            self.page_table[: self._page_rows].clone(),
            dict(self._lengths),
            dict(self._sizes),
            self._page_rows,
            self._group,
            self._union_keys,
            self.offload.snapshot_stage() if self.offload is not None else None,
        )

    def restore(self, state: Tuple[Any, ...]) -> None:
        """Put back a plan saved by ``snapshot``."""
        gpu_buf, page_table, lengths, sizes, page_rows, group, union_keys, offload_stage = state
        if offload_stage is not None:
            self.offload.restore_stage(offload_stage)
        self._gpu_buf.copy_(gpu_buf)
        self.page_table[:page_rows].copy_(page_table)
        self._lengths, self._sizes, self._page_rows = lengths, sizes, page_rows
        self._group, self._union_keys = group, union_keys

    def plan(self):
        """The step's ``dsa_flashinfer_plan.StepPlan``; kernel shapes use the configured bound."""
        return plan_lib.StepPlan(
            decode_rows=self._sizes["decode_rows"],
            num_tiles=self._sizes["tiles"],
            max_context=self.max_sequence_length,
            page_table=self.page_table[: self._page_rows],
            group=self._group,
            union_keys=self._union_keys,
            **{name: view[: self._lengths[name]] for name, view in self._gpu_views.items()},
        )

    def reset(self) -> None:
        """Empty plan: no rows, tiles or requests."""
        self._lengths = {name: 0 for name in self._capacity}
        self._sizes = {"decode_rows": 0, "tiles": 0}
        self._page_rows = 0
        self._group = plan_lib.union_group(self.query_heads)
        self._union_keys = self.max_sequence_length
