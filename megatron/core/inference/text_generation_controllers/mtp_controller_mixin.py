# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Multi-token-prediction (MTP) speculative decoding for dynamic inference.

`MTPControllerMixin` holds the MTP half of `TextGenerationController`: the draft-KV commit pass,
the serial draft loop that produces speculative tokens, and the dummy forwards that keep idle
expert-parallel ranks in lockstep with them. It is a mixin rather than a standalone helper
because these paths read a large amount of controller state (sampling buffers, the wrapped
model, SP/PP topology); the split is for readability, and mixing in preserves the previous
behaviour exactly.

The only state the mixin writes is its own: the sampling/draft buffers allocated by
`_init_mtp_sampling_tensors`. Everything else it touches belongs to the inference context or
the model -- including the chunked-prefill boundary carry, which lives on the context's
`MTPMetadata` so that it is invalidated alongside every other piece of MTP state.
"""

from dataclasses import dataclass
from itertools import accumulate
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from megatron.core.inference.communication_utils import broadcast_from_last_pipeline_stage
from megatron.core.inference.text_generation_controllers.mtp_utils_triton import HAVE_TRITON
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.enums import InferenceCudaGraphScope
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.utils import (
    get_pg_rank,
    get_pg_size,
    nvtx_range_pop,
    nvtx_range_push,
    round_up_to_nearest_multiple,
)


@dataclass
class _CommitSegments:
    """One request class's contribution to the varlen fused MTP forward, in active-request order.

    The varlen fused forward concatenates the decode and prefill contributions into a single
    varlen forward, so both are described the same way: one (count, start) pair per request,
    plus the packed hidden/token rows those counts index into. A drafting request's last row is
    its draft-0 row (its last main hidden paired with the newly sampled token), whose output is
    the depth-0 draft.

    Args:
        counts (Tensor): [R] rows each request writes this step, its draft-0 row included. May be
            0 for a request with nothing to write; the entry is still required, because the
            forward's segment count must stay equal to the active request count.
        starts (Tensor): [R] MTP write position of each request's first row.
        hidden (Tensor): [T, 1, H] packed main hidden states; empty when T == 0.
        tokens (Tensor): [T] next-token ids paired with `hidden`; empty when T == 0.
        draft (Tensor): [T] bool, the draft-0 rows.
        drafting (List[bool]): [R] whether each request's last row is its draft-0 row.
    """

    counts: Tensor
    starts: Tensor
    hidden: Tensor
    tokens: Tensor
    draft: Tensor
    drafting: List[bool]


def build_mtp_commit_row_indices(max_requests: int, num_speculative_tokens: int, device) -> Tensor:
    """Main-forward rows feeding the fixed-shape fused MTP forward, for every request slot.

    The fused forward gives each request `num_speculative_tokens + 1` rows, one per row of its
    verify forward: request r's slot j reads row r * (num_speculative_tokens + 1) + j (its base
    token, then its drafts). The layout is row-major, so the rows of the first `padded_count`
    requests are the buffer's first `padded_count * (num_speculative_tokens + 1)` entries; the
    flat index of slot j of request r is the main row itself.
    """
    return torch.arange(
        max_requests * (num_speculative_tokens + 1), dtype=torch.int64, device=device
    )


def moe_runs_before_attention(module: torch.nn.Module) -> bool:
    """Whether an MoE layer inside `module` runs before one of its attention layers.

    Submodules are registered in execution order (a hybrid stack's layers follow its pattern, and
    a transformer layer builds its attention before its MLP), so a pre-order walk visits them in
    the order they run.
    """
    from megatron.core.transformer.attention import Attention
    from megatron.core.transformer.moe.moe_layer import MoELayer

    seen_moe = False
    for submodule in module.modules():
        if isinstance(submodule, MoELayer):
            seen_moe = True
        elif seen_moe and isinstance(submodule, Attention):
            return True
    return False


class MTPControllerMixin:
    """MTP speculative-decoding paths for `TextGenerationController`."""

    def _moe_dispatch_spans_ranks(self) -> bool:
        """Whether MoE token dispatch spans other ranks, which must then issue matching forwards.

        The inference dispatchers gather tokens over the expert tensor-and-model-parallel (tp_ep)
        group, which is the EP group when expert TP is 1 and also includes the expert-TP peers
        when it is not. A rank with no work must run dummy forwards whenever that group has
        more than one rank, so gating on the EP size alone hangs EP == 1, ETP > 1 deployments.
        """
        wrapped = getattr(self, "inference_wrapped_model", None)
        context = getattr(wrapped, "inference_context", None)
        group = getattr(context, "expert_tensor_and_model_parallel_group", None)
        if group is not None:
            return get_pg_size(group) > 1
        config = self.model_config
        ep_size = getattr(config, "expert_model_parallel_size", None) or 1
        etp_size = getattr(config, "expert_tensor_parallel_size", None) or 1
        return ep_size * etp_size > 1

    def _reset_mtp_step_state(self) -> None:
        """Return the per-step speculative-decoding buffers to their idle state.

        A completed step leaves no accepted drafts behind: every row of
        `_accepted_tokens_per_request` is -1 and every accepted count is 0. The other MTP
        buffers (sampled tokens, draft tokens, last-accepted indices) are rewritten for the
        active rows before every read, so they carry no idle state. Anything that runs the
        verify path outside a real step, such as CUDA-graph warmup on dummy requests, must
        call this afterwards so that the next real step starts from the same state.
        """
        if not self.num_speculative_tokens:
            return
        self._accepted_tokens_per_request.fill_(-1)
        self._accepted_token_counts_per_request.fill_(0)

    def _init_mtp_sampling_tensors(self):
        """Pre-allocate MTP sampling tensors.

        Addresses must be stable across steps for CUDA graph capture.
        """
        self._mtp_resolved_padded_count = None
        if not self.num_speculative_tokens:
            self._sampled_mtp_tokens_cuda = None
            self._accepted_tokens_per_request = None
            self._last_accepted_seq_indices = None
            self._async_sched_mtp_token_row_indices = None
            self._async_sched_sampled_mtp_tokens_cpu_buffer = None
            self._async_sched_accepted_tokens_cpu_buffer = None
            self._async_sched_accepted_counts_cpu_buffer = None
            self._async_sched_mtp_verification_gpu_ready_event = None
            self._async_sched_accepted_counts_cpu_ready_event = None
            self._mtp_commit_row_indices_buf = None
            self._alloc_mtp_commit_graph_inputs(0)
            return

        context = self.inference_wrapped_model.inference_context
        self._check_mtp_commit_moe_capacity(context)
        max_requests = context.max_requests
        device = torch.cuda.current_device()
        self._sampled_mtp_tokens_cuda = torch.empty(
            [self.num_speculative_tokens, max_requests], dtype=torch.int64, device=device
        )
        self._async_sched_mtp_token_row_indices = torch.arange(context.max_tokens, device=device)
        self._accepted_tokens_per_request = (
            torch.ones(
                [max_requests, self.num_speculative_tokens], dtype=torch.int64, device=device
            )
            * -1
        )
        self._accepted_token_counts_per_request = torch.zeros(
            max_requests, dtype=torch.int64, device=device
        )
        self._last_accepted_seq_indices_buf = torch.empty(
            max_requests, dtype=torch.int64, device=device
        )
        self._last_accepted_seq_indices = None
        self._mtp_token_ids_buf = torch.empty([1, max_requests], dtype=torch.int64, device=device)
        self._mtp_position_ids_buf = torch.empty(
            [1, max_requests], dtype=torch.int64, device=device
        )
        self._mtp_commit_row_indices_buf = build_mtp_commit_row_indices(
            max_requests, self.num_speculative_tokens, device
        )
        self._alloc_mtp_commit_graph_inputs(self._max_mtp_commit_graph_request_count(context))
        self._async_sched_sampled_mtp_tokens_cpu_buffer = torch.empty(
            [self.num_speculative_tokens, max_requests],
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self._async_sched_accepted_tokens_cpu_buffer = torch.empty(
            [max_requests, self.num_speculative_tokens],
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self._async_sched_accepted_counts_cpu_buffer = torch.empty(
            max_requests, dtype=torch.int64, device="cpu", pin_memory=True
        )
        self._async_sched_mtp_verification_gpu_ready_event = torch.cuda.Event()
        self._async_sched_accepted_counts_cpu_ready_event = torch.cuda.Event()

    def _max_mtp_commit_graph_request_count(self, context) -> int:
        """Largest request count a fused commit + draft-0 CUDA graph is captured for, or 0.

        The engine captures one ("mtp_commit_d0", n) graph per decode-only CUDA-graph batch
        dimension, with n its request count rounded up to a multiple of the TP size under
        sequence parallelism (`DynamicInferenceEngine.create_cuda_graphs`).
        """
        if not (
            getattr(context, "enable_mtp_kv_cache", False) and self._mtp_commit_graph_supported()
        ):
            return 0
        batch_dimensions = getattr(context, "cuda_graph_batch_dimensions_list", None) or []
        counts = [d.req_count for d in batch_dimensions if d.prefill_req_count == 0]
        if not counts:
            return 0
        max_count = max(counts)
        if self._sp_enabled:
            max_count = round_up_to_nearest_multiple(max_count, self._tp_size)
        return max_count

    def _alloc_mtp_commit_graph_inputs(self, max_request_count: int) -> None:
        """Allocate the static inputs shared by every fused commit + draft-0 CUDA graph.

        A graph captured by the CUDA graph manager keeps the tensors it was captured with as its
        static inputs, for as long as the graph lives. Every ("mtp_commit_d0", padded_count)
        capture and replay therefore passes leading slices of these buffers
        (`_mtp_commit_graph_inputs`), so all of these graphs share one allocation sized for the
        largest of them, rather than one allocation per captured request count. Graphs replay
        one at a time on one stream, and each fused forward writes its slice right before its
        replay. Under sequence parallelism the hidden-state buffer holds this rank's shard of
        the rows.

        Args:
            max_request_count (int): Largest padded request count of a fused graph; 0 allocates
                nothing.
        """
        self._mtp_commit_hidden_buf = None
        self._mtp_commit_token_ids_buf = None
        self._mtp_commit_position_ids_buf = None
        self._mtp_commit_draft_rows_buf = None
        if max_request_count <= 0:
            return
        (
            self._mtp_commit_hidden_buf,
            self._mtp_commit_token_ids_buf,
            self._mtp_commit_position_ids_buf,
            self._mtp_commit_draft_rows_buf,
        ) = self._new_mtp_commit_inputs(max_request_count)

    def _new_mtp_commit_inputs(self, request_count: int):
        """Zeroed inputs of a fixed-shape fused forward over `request_count` request slots."""
        device = torch.cuda.current_device()
        rows = request_count * (self.num_speculative_tokens + 1)
        hidden_rows = rows // self._tp_size if self._sp_enabled else rows
        hidden = torch.zeros(
            (hidden_rows, 1, self.model_config.hidden_size),
            dtype=self.model_config.params_dtype,
            device=device,
        )
        token_ids = torch.zeros((1, rows), dtype=torch.int64, device=device)
        # Positions are unused (the write positions come from the metadata), so this stays zero.
        position_ids = torch.zeros((1, rows), dtype=torch.int64, device=device)
        # Row of each request's draft-0 row, whose hidden state and logits the forward returns.
        draft_rows = torch.zeros(request_count, dtype=torch.int64, device=device)
        return hidden, token_ids, position_ids, draft_rows

    def _mtp_commit_graph_inputs(self, padded_count: int):
        """Inputs of the fixed-shape fused forward over `padded_count` request slots.

        Leading slices of the shared static buffers when they are large enough, as every
        ("mtp_commit_d0", padded_count) graph requires. An eager fixed-shape forward over more
        request slots than any captured graph gets fresh tensors.

        Returns:
            (hidden_states, next_token_ids, position_ids, draft_rows): views of shape
            [rows (/ TP under SP), 1, H], [1, rows], [1, rows] and [padded_count], with
            rows = padded_count * (num_speculative_tokens + 1).
        """
        rows = padded_count * (self.num_speculative_tokens + 1)
        if self._mtp_commit_draft_rows_buf is None or (
            padded_count > self._mtp_commit_draft_rows_buf.numel()
        ):
            return self._new_mtp_commit_inputs(padded_count)
        hidden_rows = rows // self._tp_size if self._sp_enabled else rows
        return (
            self._mtp_commit_hidden_buf[:hidden_rows],
            self._mtp_commit_token_ids_buf[:, :rows],
            self._mtp_commit_position_ids_buf[:, :rows],
            self._mtp_commit_draft_rows_buf[:padded_count],
        )

    @staticmethod
    def _mtp_fused_graph_key(padded_count: int) -> tuple:
        """CUDA-graph key of the fixed-shape fused commit + draft-0 forward.

        The graph runs `padded_count * (num_speculative_tokens + 1)` rows. `padded_count` is a
        TP-rounded request count and `max_requests` is a TP multiple, so the rows never exceed
        `max_requests * (num_speculative_tokens + 1)`, the decode-only token bound the bounded
        FlashInfer MXFP8 MoE rows are checked against; the request count alone keys the graph.
        """
        return ("mtp_commit_d0", padded_count)

    def _mtp_fixed_layout_supported(self) -> bool:
        """Whether decode steps can run the fixed-shape fused commit + draft-0 forward.

        The fixed layout gives every request `num_speculative_tokens + 1` rows and attends over
        `start + num_speculative_tokens + 1` keys, which stays inside the positions the draft
        loop itself writes only when the draft loop runs a depth per speculative token. Its
        metadata comes from a Triton kernel.
        """
        return HAVE_TRITON and self.num_mtp_depths == self.num_speculative_tokens

    def _mtp_commit_graph_supported(self) -> bool:
        """Whether the fixed-shape fused forward can also be CUDA-graphed."""
        return (
            self._mtp_fixed_layout_supported()
            and getattr(self.model_config, "cuda_graph_impl", None) == "local"
        )

    def _mtp_fixed_layout_this_step(self, context) -> bool:
        """Whether this step's fused MTP forward replays the fixed-shape CUDA graph.

        Every graphed decode-only step does: the fixed layout's shape depends only on the padded
        request count, and it needs no host sync. Other steps (with prefill requests, or eager)
        take the varlen layout. Either way every rank issues exactly one fused forward per step,
        so the choice is local: EP ranks on different step types still issue the same number of
        MoE collectives (the NVLS all-gather-v and the eager dispatch accept per-rank row
        counts, and under the NCCL dispatcher every graphed step is decode-only on all ranks).
        The graph decision mirrors the main step's via the EP-synced
        `_mtp_resolved_padded_count` (None iff the main step was eager). Idle EP ranks evaluate
        the same rule in `_run_dummy_serial_mtp_forward`.
        """
        return (
            self._mtp_resolved_padded_count is not None
            and self._mtp_commit_graph_supported()
            and context.padded_batch_dimensions.prefill_req_count == 0
        )

    def _check_mtp_commit_moe_capacity(self, context) -> None:
        """Reject a token-dropping MoE that runs before an MTP attention layer.

        The fixed-shape fused forward also feeds each request's unused slots (rejected drafts)
        through the MTP block. Under an expert capacity limit those rows compete for capacity and
        can drop the accepted or draft-0 rows, which changes the KV of a later MTP attention
        layer and the drafts. Dropless MoE, the inference-optimized router (which never drops),
        a capacity factor of at least num_experts / topk, and the CUDA-graph decode padding
        (which uses that factor) are safe.
        """
        config = self.model_config
        capacity_factor = getattr(config, "moe_expert_capacity_factor", None)
        if (
            not getattr(context, "enable_mtp_kv_cache", False)
            or not self._mtp_commit_graph_supported()
            or capacity_factor is None
            or not getattr(config, "num_moe_experts", None)
            or config.transformer_impl == "inference_optimized"
            or getattr(config, "moe_pad_experts_for_cuda_graph_inference", False)
            or capacity_factor >= config.num_moe_experts / config.moe_router_topk
        ):
            return
        mtp = getattr(self._language_model, "mtp", None)
        if mtp is not None and moe_runs_before_attention(mtp):
            raise ValueError(
                "MTP inference with the MTP KV cache does not support a token-dropping MoE "
                f"(moe_expert_capacity_factor={capacity_factor} < num_moe_experts / "
                f"moe_router_topk = {config.num_moe_experts / config.moe_router_topk:g}) ahead of "
                "an attention layer in the MTP block: the fixed-shape fused MTP forward's unused "
                "rows would compete for expert capacity and change the draft KV. Use a "
                "dropless MoE (unset moe_expert_capacity_factor), a capacity factor of at least "
                "num_moe_experts / moe_router_topk, or transformer_impl='inference_optimized'."
            )

    def _mtp_refresh_nvls_metadata(self, context, unwrapped_model, max_rows: int) -> None:
        """Size the NVLS step metadata for this step's MTP forwards, up to `max_rows` rows.

        Only the model's first MoE layer refreshes the NVLS all-gather-v offsets and per-rank row
        limit, so when that layer is in the base model the MTP forwards reuse the main forward's
        values, and the fused commit + draft-0 forward can hold more rows per rank than the main
        forward (the fixed layout gives every request `num_speculative_tokens + 1` rows, and the
        varlen one adds a draft-0 row after a final chunk's seam). `max_rows` (before any SP
        scatter) bounds the fused forward and the draft loop, so the metadata is refreshed once,
        before the fused forward, and kept for the draft loop; the rows a forward leaves unused
        in its slot are never read back. The next main forward refreshes it again. The update is
        a collective over the tp_ep group: every rank calls this exactly once per MTP phase, idle
        ranks from `_run_dummy_serial_mtp_forward`.
        """
        dispatcher = self._mtp_nvls_metadata_dispatcher(context, unwrapped_model)
        if dispatcher is None:
            return
        if self._sp_enabled:
            max_rows = round_up_to_nearest_multiple(max_rows, self._tp_size) // self._tp_size
        # At least the one row of a dummy forward, at most the dispatcher's buffer slot.
        dispatcher.update_metadata(
            min(max(max_rows, 1), NVLSAllGatherVDispatcher._per_rank_worst_case_token_count)
        )

    def _mtp_nvls_metadata_dispatcher(self, context, unwrapped_model):
        """The MTP block's NVLS dispatcher, if MTP forwards need their metadata refreshed.

        None without NVLS, without MoE in the MTP block, when the dispatch spans a single rank
        (there is no all-gather-v), or when the MTP block's MoE refreshes the metadata itself.
        """
        if not context._nvls_dispatcher:
            return None
        if not hasattr(self, "_mtp_nvls_dispatcher"):
            self._mtp_nvls_dispatcher = None
            for submodule in unwrapped_model.mtp.modules():
                dispatcher = getattr(submodule, "_inference_token_dispatcher", None)
                if isinstance(dispatcher, NVLSAllGatherVDispatcher):
                    if dispatcher.tp_size * dispatcher.ep_size > 1 and not (
                        dispatcher._runs_metadata_sync
                    ):
                        self._mtp_nvls_dispatcher = dispatcher
                    break
        return self._mtp_nvls_dispatcher

    def _mtp_commit_row_indices(self, padded_count: int) -> Tensor:
        """[padded_count * (num_spec + 1)] main-forward rows feeding the fixed-shape forward.

        Request r's slot j reads the main hidden at r * (num_spec + 1) + j (base, then drafts),
        and pairs it with the input token one row later; its draft-0 slot instead reads the last
        accepted row and the newly sampled token. The rows of the first `padded_count` requests
        are a prefix of the buffer built for `max_requests`, so this returns a view.
        """
        num_slots = self.num_speculative_tokens + 1
        num_rows = padded_count * num_slots
        assert num_rows <= self._mtp_commit_row_indices_buf.numel(), (
            f"padded_count {padded_count} exceeds the request slots the commit rows were "
            f"built for ({self._mtp_commit_row_indices_buf.numel() // num_slots})"
        )
        return self._mtp_commit_row_indices_buf[:num_rows]

    def _mtp_fused_forward_fixed(
        self,
        context,
        unwrapped_model,
        gathered_hidden,
        active_request_count: int,
        padded_count: int,
        base_position,
        token_row_indices: Optional[Tensor] = None,
        graphed: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """Fused commit + draft-0 MTP forward of a decode-only step, in the fixed-shape layout.

        One forward of `num_speculative_tokens + 1` rows per request slot (the layout of the
        verify forward that produced `gathered_hidden`). Request r accepted a_r drafts:
        - slots j < a_r refresh the accepted drafts' MTP KV at `base_r - 1 - a_r + j` from the
          main hidden of row j and the input token of row j + 1, as the varlen layout does;
        - slot a_r writes the depth-0 draft entry at `base_r - 1` from the last accepted main
          hidden and the newly sampled base token, and its output is the depth-0 draft;
        - later slots, and every slot of a padding request, write the dummy block.
        In-batch causal attention lets slot a_r read the rows written before it in the same
        forward. The forward's shape depends only on `padded_count` and it needs no host sync,
        so a graphed decode step replays the ("mtp_commit_d0", padded_count) graph. `graphed`
        False runs the same layout eagerly (tests compare the two).

        `token_row_indices` is async scheduling's map from each token row of the survivor-ordered
        batch to its row in the forward that produced `gathered_hidden` (see
        `_mtp_fused_forward_varlen`); None means the two orders agree. The gathers read through
        it on the GPU before the forward, so it stays sync-free and leaves the shape unchanged.

        Returns:
            (Tensor, Tensor): the draft-0 rows' MTP hidden states ([padded_count, 1, H], this
            rank's shard under SP) and logits ([padded_count, 1, vocab]).
        """
        num_slots = self.num_speculative_tokens + 1
        real_rows = active_request_count * num_slots
        rows = self._mtp_commit_row_indices(padded_count)
        request = torch.div(rows, num_slots, rounding_mode="floor")
        accepted = self._accepted_token_counts_per_request[:padded_count].to(torch.int64)
        draft_slot = (rows - request * num_slots) == accepted[request]
        hidden_rows = rows
        token_rows = rows + 1
        if token_row_indices is not None:
            # Async compaction leaves the hidden states and input tokens in the pending forward's
            # row order; read them through the same row map as verification. Padded rows past
            # the map are clamped here and zeroed below.
            last = token_row_indices.shape[0] - 1
            hidden_rows = token_row_indices[hidden_rows.clamp(max=last)]
            token_rows = token_row_indices[token_rows.clamp(max=last)]
        # The draft-0 row takes depth 0's inputs: the last accepted main hidden (already in the
        # pending forward's row order) and the newly sampled base token.
        last_accepted = self._last_accepted_seq_indices_buf[:padded_count][request]
        hidden_rows = torch.where(draft_slot, last_accepted, hidden_rows)
        # Gather straight into the forward's static inputs, so a replay copies nothing.
        hidden, token_ids, position_ids, draft_rows = self._mtp_commit_graph_inputs(padded_count)
        first_row = 0
        if self._sp_enabled:
            # This rank's shard of the rows, the one `scatter_to_sequence_parallel_region` keeps.
            first_row = get_pg_rank(self.inference_wrapped_model.tp_group) * hidden.shape[0]
            hidden_rows = hidden_rows[first_row : first_row + hidden.shape[0]]
        torch.index_select(
            gathered_hidden,
            0,
            hidden_rows.clamp(min=0, max=gathered_hidden.shape[0] - 1),
            out=hidden,
        )
        input_ids = context.gpu_view.token_to_input_ids
        input_tokens = input_ids.index_select(0, token_rows.clamp(max=input_ids.shape[0] - 1))
        sampled = self._sampled_tokens_cuda[:padded_count][request].to(input_tokens.dtype)
        token_ids[0].copy_(torch.where(draft_slot, sampled, input_tokens))
        # Rows past the real requests read padding (or clamped) main-forward rows.
        hidden[max(real_rows - first_row, 0) :] = 0
        token_ids[0, real_rows:] = 0
        # Each request's draft-0 row; padding requests point at their first (dummy) row.
        first_slots = self._mtp_commit_row_indices_buf[: padded_count * num_slots : num_slots]
        torch.add(first_slots, accepted.clamp(min=0, max=num_slots - 1), out=draft_rows)
        draft_rows[active_request_count:] = first_slots[active_request_count:]

        # Same rule as the varlen layout: drop the carried boundary hidden only when no chunked
        # request is in flight. The scheduler can hold a chunked request out of a step while
        # decode requests run, so a decode-only step does not imply no chunk is in flight.
        if context.chunked_prefill_request_id == -1:
            context.mtp_metadata.invalidate_chunk_boundary()
        active_slice = slice(context.paused_request_count, context.total_request_count)
        context._mtp_setup_commit_graphed(
            active_request_count,
            padded_count,
            accepted_counts=self._accepted_token_counts_per_request,
            base_positions=base_position,
            block_table_src=context.request_to_kv_block_ids[active_slice],
        )
        # Point the real token count at the forward's rows whatever the dispatcher: besides the
        # NVLS routing mask, it bounds the padding rows zeroed ahead of FP8/FP4 GEMMs, which
        # would otherwise carry stale attention output into the projection's amax.
        context.gpu_view.real_token_count.fill_(real_rows)

        mtp_hidden, mtp_logits = unwrapped_model.compute_mtp_single_step(
            hidden_states=hidden,
            next_token_ids=token_ids,
            # Positions are unused for attention (no RoPE); the write positions come from the
            # metadata.
            position_ids=position_ids,
            eager=not graphed,
            cache_key=self._mtp_fused_graph_key(padded_count) if graphed else None,
            mtp_inference_context=context,
            draft_rows=draft_rows,
        )
        context.mtp_metadata.end_forward()
        return mtp_hidden, mtp_logits

    def _mtp_fused_forward_varlen(
        self,
        context,
        unwrapped_model,
        gathered_hidden,
        num_decode_requests: int,
        active_request_count: int,
        padded_count: int,
        base_position,
        num_draft_requests: int,
        token_row_indices: Optional[Tensor] = None,
    ) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """Fused commit + draft-0 MTP forward of a step with prefill requests (varlen layout).

        One varlen roll-by-one forward over every active request's rows: it refreshes every
        committed position's draft KV from the MAIN hidden, so a committed position p always
        holds draft KV = f(h_p^main + emb(t_{p+1})) and never a stale chained-draft-hidden value
        (the cause of depth-increasing acceptance decay), and it appends each drafting request's
        draft-0 row (its last main hidden with the newly sampled token, at `base_r - 1`) right
        after its refreshed run, so the draft row's output is the depth-0 draft. K/V depend only
        on the input and the write position (MLA's RoPE reads it from the context's token
        positions; other heads have no RoPE). Each request attends causally over its committed
        keys and its own rows. `_mtp_decode_commit_segments` and `_mtp_prefill_commit_segments`
        derive the per-request rows and positions.

        `token_row_indices` is the async-scheduling map from each token row of the current
        (survivor-ordered) batch to its row in the forward that produced `gathered_hidden`; None
        means the two orders agree.

        Returns:
            (Optional[Tensor], Optional[Tensor]): the draft-0 rows' MTP hidden states
            ([padded_count, 1, H], this rank's shard under SP) and logits
            ([padded_count, 1, vocab]); (None, None) when no request has a row this step (a
            dummy forward then keeps the EP forward count).
        """
        stride = self.num_speculative_tokens + 1
        decode_len = num_decode_requests * stride
        chunked_id = context.chunked_prefill_request_id

        segments: List[_CommitSegments] = []
        if num_decode_requests > 0:
            segments.append(
                self._mtp_decode_commit_segments(
                    context,
                    gathered_hidden,
                    num_decode_requests,
                    base_position,
                    stride,
                    token_row_indices,
                )
            )
        if active_request_count > num_decode_requests:
            segments.append(
                self._mtp_prefill_commit_segments(
                    context,
                    gathered_hidden,
                    decode_len,
                    num_decode_requests,
                    active_request_count,
                    num_draft_requests,
                )
            )

        # No in-flight chunked request (none, or it finished its final chunk this step): drop the
        # carried boundary hidden so a later request can never match a stale id.
        if chunked_id == -1:
            context.mtp_metadata.invalidate_chunk_boundary()

        append_counts = torch.cat([s.counts for s in segments]) if segments else None
        total = 0 if append_counts is None else int(append_counts.sum().item())
        if total == 0:
            # Nothing to write this step (only a one-token mid-prompt chunk, with no seam). A
            # dummy forward keeps the EP forward count.
            self._mtp_dummy_prefill_forward(context, unwrapped_model)
            return None, None
        tp_multiple = self._tp_size if self._sp_enabled else 1
        assert round_up_to_nearest_multiple(total, tp_multiple) <= context.max_tokens, (
            f"the fused MTP forward needs {total} rows, more than max_tokens "
            f"({context.max_tokens}); the chunked-prefill budget reserves one token for the "
            "draft-0 row of a final continuation chunk"
        )

        return self._mtp_commit_forward(
            context,
            unwrapped_model,
            # [total, 1, H] and [total], both in decode-first request order.
            packed_hidden=torch.cat([s.hidden for s in segments]),
            packed_tokens=torch.cat([s.tokens for s in segments]),
            append_counts=append_counts,
            request_start_positions=torch.cat([s.starts for s in segments]),
            draft=torch.cat([s.draft for s in segments]),
            drafting=[d for s in segments for d in s.drafting],
            total=total,
            active_request_count=active_request_count,
            padded_count=padded_count,
        )

    def _mtp_decode_commit_segments(
        self,
        context,
        gathered_hidden,
        num_decode_requests: int,
        base_position,
        stride: int,
        token_row_indices: Optional[Tensor] = None,
    ) -> _CommitSegments:
        """Rows of every decode request: its accepted drafts' refresh, then its draft-0 row.

        Request r accepted `a_r` drafts, whose KV was written during the previous step's draft
        loop from chained draft hiddens. Rewrite those positions from the main hiddens now that
        they are committed, and write the depth-0 draft entry at `base_r - 1` from the last
        accepted hidden and the newly sampled token: `a_r + 1` consecutive positions starting at
        `base_r - 1 - a_r`.
        """
        device = gathered_hidden.device
        accepted = (
            self._accepted_token_counts_per_request[:num_decode_requests]
            .to(device, non_blocking=True)
            .to(torch.long)
        )
        counts = accepted + 1
        # start of each request's run: (last committed MTP pos) - a_r.
        starts = base_position[:num_decode_requests] - 1 - accepted

        # Needed to size the gathers below.
        total = int(accepted.sum().item()) + num_decode_requests

        # `output_size` is already known on the host, so pass it and skip repeat_interleave's
        # own device sync.
        rows_d = torch.repeat_interleave(
            torch.arange(num_decode_requests, device=device), counts, output_size=total
        )
        within_d = torch.arange(total, device=device) - (torch.cumsum(counts, 0) - counts)[rows_d]
        draft = within_d == accepted[rows_d]
        hidden_idx = rows_d * stride + within_d  # base..draft_{a-1} main hiddens
        token_idx = hidden_idx + 1  # draft_0..draft_{a-1}; the draft row's is replaced below
        if token_row_indices is not None:
            # Async compaction reorders the pending forward's logits into survivor order but
            # leaves its hidden states and input tokens in the forward's own row order. Read
            # them through the same row map as verification, or a request moved into a
            # finished request's row would commit that request's hiddens and tokens.
            last = token_row_indices.shape[0] - 1
            hidden_idx = token_row_indices[hidden_idx.clamp(max=last)]
            token_idx = token_row_indices[token_idx.clamp(max=last)]
        input_ids = context.gpu_view.token_to_input_ids
        hidden_idx = torch.where(draft, self._last_accepted_seq_indices[rows_d], hidden_idx)
        tokens = torch.where(
            draft,
            self._sampled_tokens_cuda[rows_d].to(input_ids.dtype),
            input_ids[token_idx.clamp(max=input_ids.shape[0] - 1)],
        )
        return _CommitSegments(
            counts=counts,
            starts=starts,
            hidden=gathered_hidden[hidden_idx],
            tokens=tokens,
            draft=draft,
            drafting=[True] * num_decode_requests,
        )

    def _mtp_prefill_commit_segments(
        self,
        context,
        gathered_hidden,
        decode_len: int,
        num_decode_requests: int,
        active_request_count: int,
        num_draft_requests: int,
    ) -> _CommitSegments:
        """Seed each prefill request's prompt positions from main hiddens (roll-by-one).

        Entry p is f(h_p, emb(t_{p+1})): its two inputs are one position apart. With `off` =
        `request_kv_length_offsets` and `q` = this chunk's `request_query_lengths`, pairing each
        of the chunk's hiddens with the token after it seeds positions `off .. off+q-2`. The
        chunk's last hidden is paired with the newly sampled token instead: that is the
        request's draft-0 row at `off+q-1`, whose output is the depth-0 draft. A request still
        mid-prompt (the in-flight chunked request) does not draft, so its last hidden is
        dropped -- the next chunk writes it as a seam.

        SEAM: position `off-1` needs the PREVIOUS chunk's last hidden, so only this chunk can
        write it, and only if that hidden was carried over -- i.e. this same request computed
        `off-1`. At most one request per step qualifies, since chunked prefill admits one
        in-flight request.

        A prefix-cache hit also gives `off > 0` but writes no seam: the skipped prefix came from
        a DIFFERENT request, so no carry matches. None is needed -- `_compute_prefix_match` drops
        the last hash-matched block, which leaves `off-1` already correct in the inherited block
        and moves the divergent entry into one the body rows below write. Removing that back-off
        silently breaks this.

        Every request contributes exactly ONE segment (q-1 body rows, plus a seam row and a
        draft-0 row where they apply), so the segment count stays `active_request_count` and the
        fixed-size MHA buffers never overflow. Also refreshes the carried chunk-boundary hidden
        for the in-flight chunked request.
        """
        device = gathered_hidden.device
        active_slice = slice(context.paused_request_count, context.total_request_count)
        chunked_id = context.chunked_prefill_request_id

        # request_* are CPU pinned tensors, so `.tolist()` is a cheap host read (no GPU sync).
        prefill_slice = slice(num_decode_requests, active_request_count)
        q_list = context.request_query_lengths[active_slice][prefill_slice].tolist()
        off_list = context.request_kv_length_offsets[active_slice][prefill_slice].tolist()
        id_list = context.request_ids[active_slice][prefill_slice].tolist()
        total_prompt = sum(q_list)
        prefill_hidden = gathered_hidden[decode_len : decode_len + total_prompt]
        prefill_tokens = context.gpu_view.token_to_input_ids[decode_len : decode_len + total_prompt]

        # Host-side chunk geometry. `q_list` entries are >= 1, so every request contributes
        # q-1 >= 0 body rows and `chunk_start[i]` is the first row of request i's chunk.
        num_prefill = len(q_list)
        chunk_start = [0, *accumulate(q_list[:-1])]  # exclusive cumsum of the chunk lengths
        body_counts = [q - 1 for q in q_list]
        start_list = list(off_list)

        # Body rows: for request i, chunk rows chunk_start[i] .. chunk_start[i]+q_i-2. Built
        # arithmetically (segment row -> global row) rather than by masking, so no
        # `nonzero()`-style device sync is introduced.
        counts = torch.tensor(body_counts, dtype=torch.long, device=device)
        body_total = total_prompt - num_prefill
        rows = torch.repeat_interleave(
            torch.arange(num_prefill, device=device), counts, output_size=body_total
        )
        chunk_start_gpu = torch.tensor(chunk_start, dtype=torch.long, device=device)
        within = torch.arange(body_total, device=device) - (torch.cumsum(counts, 0) - counts)[rows]
        body_idx = chunk_start_gpu[rows] + within
        hidden = prefill_hidden[body_idx]
        tokens = prefill_tokens[body_idx + 1]  # the token one position to the right

        # Seam: at most one request continues its own prior chunk, so this is a single splice
        # rather than a per-request branch. Matching `chunk_boundary_req_id` here is what makes
        # `take_chunk_boundary`'s asserts hold: it verifies the carry's request AND recorded
        # position, so a carry that does not describe this seam is a bug, not a miss.
        mtp_meta = context.mtp_metadata
        seam = (
            id_list.index(mtp_meta.chunk_boundary_req_id)
            if mtp_meta.chunk_boundary_req_id in id_list
            else None
        )
        if seam is not None:
            seam_hidden = mtp_meta.take_chunk_boundary(
                req_id=id_list[seam], seam_position=off_list[seam] - 1
            )
            # The seam row precedes request `seam`'s body rows, which start after every earlier
            # request's q-1 body rows.
            insert_at = chunk_start[seam] - seam
            seam_token = prefill_tokens[chunk_start[seam] : chunk_start[seam] + 1]  # t_off
            # The carry buffer is allocated at `params_dtype`; cast rather than assume the
            # decoder's output dtype matches it, since `torch.cat` requires exact agreement.
            hidden = torch.cat(
                [hidden[:insert_at], seam_hidden.to(hidden.dtype), hidden[insert_at:]]
            )
            tokens = torch.cat([tokens[:insert_at], seam_token, tokens[insert_at:]])
            body_counts[seam] += 1
            start_list[seam] -= 1

        # Carry the in-flight chunk's last hidden so its next chunk can write the seam entry. The
        # recorded position is this chunk's last PROMPT position, which is exactly the seam
        # position the next chunk will ask for (`off_next - 1 == off + q - 1`).
        if chunked_id != -1 and chunked_id in id_list:
            i = id_list.index(chunked_id)
            last_row = chunk_start[i] + q_list[i] - 1
            mtp_meta.carry_chunk_boundary(
                hidden=prefill_hidden[last_row],
                req_id=chunked_id,
                position=off_list[i] + q_list[i] - 1,
            )

        # Draft-0 rows: every prefill request drafts except one still mid-prompt, which is the
        # last active row (see `_compute_serial_mtp_and_sample_impl`). Each goes right after its
        # request's rows, at `off + q - 1`, so a request's rows stay one consecutive run. The
        # layout is built on the host from host-known counts, then moved with one copy each.
        drafting = [num_decode_requests + i < num_draft_requests for i in range(num_prefill)]
        draft_counts = [c + int(d) for c, d in zip(body_counts, drafting)]
        seg_start = [0, *accumulate(draft_counts[:-1])]
        body_start = [0, *accumulate(body_counts[:-1])]
        body_counts_cpu = torch.tensor(body_counts, dtype=torch.long)
        body_rows = torch.arange(sum(body_counts), dtype=torch.long) + torch.repeat_interleave(
            torch.tensor(seg_start, dtype=torch.long) - torch.tensor(body_start, dtype=torch.long),
            body_counts_cpu,
        )
        draft_requests = [i for i, d in enumerate(drafting) if d]
        draft_rows = [seg_start[i] + body_counts[i] for i in draft_requests]
        total = sum(draft_counts)
        body_rows = body_rows.to(device)
        draft_rows_gpu = torch.tensor(draft_rows, dtype=torch.long, device=device)
        draft_requests_gpu = (
            torch.tensor(draft_requests, dtype=torch.long, device=device) + num_decode_requests
        )
        packed_hidden = hidden.new_empty((total, *hidden.shape[1:]))
        packed_tokens = tokens.new_empty(total)
        packed_hidden[body_rows] = hidden
        packed_tokens[body_rows] = tokens
        packed_hidden[draft_rows_gpu] = gathered_hidden[
            self._last_accepted_seq_indices[draft_requests_gpu]
        ].to(hidden.dtype)
        packed_tokens[draft_rows_gpu] = self._sampled_tokens_cuda[draft_requests_gpu].to(
            tokens.dtype
        )
        draft = torch.zeros(total, dtype=torch.bool, device=device)
        draft[draft_rows_gpu] = True

        return _CommitSegments(
            counts=torch.tensor(draft_counts, dtype=torch.long, device=device),
            starts=torch.tensor(start_list, dtype=torch.long, device=device),
            hidden=packed_hidden,
            tokens=packed_tokens,
            draft=draft,
            drafting=drafting,
        )

    def _mtp_commit_forward(
        self,
        context,
        unwrapped_model,
        packed_hidden: Tensor,
        packed_tokens: Tensor,
        append_counts: Tensor,
        request_start_positions: Tensor,
        draft: Tensor,
        drafting: List[bool],
        total: int,
        active_request_count: int,
        padded_count: int,
    ) -> Tuple[Tensor, Tensor]:
        """Run the packed rows of the varlen fused forward through the MTP layer.

        Pads to a TP multiple and scatters for sequence parallelism, publishes the varlen write
        metadata on the context, and issues the forward. Returns the hidden states and logits of
        each request's last row (its draft-0 row when it drafts), padded to `padded_count`.
        """
        device = packed_hidden.device
        active_slice = slice(context.paused_request_count, context.total_request_count)
        block_table = (
            context.request_to_kv_block_ids[active_slice][:active_request_count]
            .to(device, non_blocking=True)
            .to(context.gpu_view.mha_block_table.dtype)
        )

        padded_total = total
        if self._sp_enabled:
            padded_total = round_up_to_nearest_multiple(total, self._tp_size)
            packed_hidden = F.pad(packed_hidden, (0, 0, 0, 0, 0, padded_total - total))
            packed_hidden = scatter_to_sequence_parallel_region(
                packed_hidden, group=self.inference_wrapped_model.tp_group
            )

        context._mtp_setup_prefill_step(
            append_counts=append_counts,
            block_table_prefill=block_table,
            padded_token_count=padded_total,
            padded_request_count=active_request_count,
            request_start_positions=request_start_positions,
            total=total,
            draft_rows=draft,
            attention_segments=self._mtp_varlen_attention_segments(
                context, append_counts, request_start_positions, drafting, padded_total > total
            ),
        )
        if context._nvls_dispatcher:
            NVLSAllGatherVDispatcher.modify_real_token_count_for_mtp(total)

        token_ids = packed_tokens.view(1, -1).to(torch.long)
        # Attention takes its positions from the metadata's write maps (MLA's RoPE included), and
        # MTP KV caching rejects learned position embeddings, so these positions are unused.
        position_ids = torch.zeros_like(token_ids)
        if padded_total > total:
            token_ids = F.pad(token_ids, (0, padded_total - total))
            position_ids = F.pad(position_ids, (0, padded_total - total))

        # Each request's last row; a request with no rows points at row 0 (its output is masked
        # by the caller), as do the padding request slots.
        draft_rows = torch.zeros(padded_count, dtype=torch.long, device=device)
        draft_rows[:active_request_count] = (torch.cumsum(append_counts, 0) - 1).clamp(min=0)

        mtp_hidden, mtp_logits = unwrapped_model.compute_mtp_single_step(
            hidden_states=packed_hidden,
            next_token_ids=token_ids,
            position_ids=position_ids,
            eager=True,
            cache_key=None,
            mtp_inference_context=context,
            draft_rows=draft_rows,
        )
        context.mtp_metadata.end_forward()
        return mtp_hidden, mtp_logits

    @staticmethod
    def _mtp_varlen_attention_segments(
        context, counts: Tensor, starts: Tensor, drafting: List[bool], padded: bool
    ) -> Tuple[List[int], List[int], List[int]]:
        """Attention segments of the varlen fused forward: (query lengths, key counts, request).

        Only a drafting request's last row (its draft-0 row) needs its whole history; the other
        rows only write KV, and their attention output is discarded. A request whose run starts
        past its first position (a continuation chunk, a prefix-cache hit, a decode request's
        refreshed run) would otherwise make every row attend over that history: its run is split
        into the refresh rows, which read just their own run's length of keys, and the draft-0
        row, which reads all `start + count` keys. A non-drafting request (a mid-prompt chunk)
        reads its run's length of keys only. Splits are taken in decreasing order of the
        attention they save, as far as the request slots of the MHA metadata allow (one slot is
        kept for the trailing pad segment of a TP-padded batch).
        """
        counts_l, starts_l = counts.tolist(), starts.tolist()
        budget = context.max_requests - len(counts_l) - int(padded)
        candidates = sorted(
            (
                r
                for r, (c, s, d) in enumerate(zip(counts_l, starts_l, drafting))
                if d and c > 1 and s > 0
            ),
            key=lambda r: -(counts_l[r] - 1) * starts_l[r],
        )
        split = set(candidates[: max(budget, 0)])
        seg_q, seg_kv, seg_req = [], [], []
        for r, (c, s, d) in enumerate(zip(counts_l, starts_l, drafting)):
            if r in split:
                seg_q += [c - 1, 1]
                seg_kv += [c - 1, s + c]
                seg_req += [r, r]
            else:
                seg_q.append(c)
                seg_kv.append(s + c if d else c)
                seg_req.append(r)
        return seg_q, seg_kv, seg_req

    def _mtp_dummy_prefill_forward(self, context, unwrapped_model) -> None:
        """Issue one MTP-layer forward with dummy tensors whose KV goes to the dummy block.

        Every rank must run exactly one fused MTP forward per step so the MoE/EP all-to-alls stay
        balanced when some ranks run a fused forward and others (idle ranks, or a rank with no
        row to write) do not. Like the real forwards it runs the attention through the inference
        context; every row writes and reads only the dummy block, so the requests in the context
        keep their draft KV.
        """
        device = torch.cuda.current_device()
        dtype = self.model_config.params_dtype
        hidden_size = self.model_config.hidden_size
        n = self._tp_size if self._sp_enabled else 1
        dummy_hidden = torch.zeros((n, 1, hidden_size), device=device, dtype=dtype)
        if self._sp_enabled:
            dummy_hidden = scatter_to_sequence_parallel_region(
                dummy_hidden, group=self.inference_wrapped_model.tp_group
            )
        dummy_tokens = torch.zeros((1, n), device=device, dtype=torch.long)
        dummy_positions = torch.zeros((1, n), device=device, dtype=torch.long)
        context.mtp_metadata.begin_decode_for_capture(n, graphed=False)
        context._mtp_setup_decode_step()
        unwrapped_model.mtp.layers[0].forward_single_position(
            hidden_states=dummy_hidden,
            next_token_ids=dummy_tokens,
            position_ids=dummy_positions,
            embedding=unwrapped_model.embedding,
            inference_context=context,
        )
        context.mtp_metadata.end_forward()

    def _mtp_dummy_fused_forward_fixed(
        self, context, unwrapped_model, padded_count: int, graphed: bool = True
    ) -> Tuple[Tensor, Tensor]:
        """Run the fixed-shape fused forward with every row on the dummy block.

        The EP-dummy counterpart of `_mtp_fused_forward_fixed`, issuing the same MoE collectives
        with the same token count and, when `graphed`, replaying the same
        ("mtp_commit_d0", padded_count) graph. Its KV writes and reads touch only the dummy
        block. CUDA-graph warmup captures the fused graphs through this method, on the same
        shared static inputs.

        Returns:
            (Tensor, Tensor): the forward's draft-0 hidden states and logits.
        """
        hidden, token_ids, position_ids, draft_rows = self._mtp_commit_graph_inputs(padded_count)
        # A real forward may have left its rows in the shared inputs.
        hidden.zero_()
        token_ids.zero_()
        num_slots = self.num_speculative_tokens + 1
        draft_rows.copy_(self._mtp_commit_row_indices_buf[: padded_count * num_slots : num_slots])
        context._mtp_setup_commit_graphed(padded_count, padded_count)
        mtp_hidden, mtp_logits = unwrapped_model.compute_mtp_single_step(
            hidden_states=hidden,
            next_token_ids=token_ids,
            position_ids=position_ids,
            eager=not graphed,
            cache_key=self._mtp_fused_graph_key(padded_count) if graphed else None,
            mtp_inference_context=context,
            draft_rows=draft_rows,
        )
        context.mtp_metadata.end_forward()
        return mtp_hidden, mtp_logits

    def _compute_serial_mtp_and_sample(
        self, base_position: Optional[Tensor] = None, token_row_indices: Optional[Tensor] = None
    ) -> None:
        """Run the MTP phase with the main forward's execution state held across it."""
        context = self.inference_wrapped_model.inference_context
        with context._mtp_forward_phase():
            self._compute_serial_mtp_and_sample_impl(base_position, token_row_indices)

    def _compute_serial_mtp_and_sample_impl(
        self, base_position: Optional[Tensor], token_row_indices: Optional[Tensor] = None
    ) -> None:
        """Compute MTP logits serially after verification and sample speculative tokens.

        This ensures that MTP predictions are always conditioned on verified tokens.
        Each MTP depth receives the correctly sampled token from the previous depth
        (or the base token for depth 0) rather than stale speculative tokens from
        the previous step.

        With the MTP KV cache, draft depth 0 is fused into the step's commit forward: one MTP
        forward refreshes the accepted drafts' draft KV and runs depth 0 (see
        `_mtp_fused_forward_fixed` and `_mtp_fused_forward_varlen`), so a step issues
        `num_mtp_depths` MTP forwards on every rank.

        When sequence parallelism is active, hidden states are kept in SP format
        (scattered along the first dimension) between MTP depths to avoid a
        redundant gather + scatter round-trip per depth.

        Args:
            base_position (Optional[Tensor]): GPU position of the first new MTP draft
                for each request. Legacy scheduling derives it from rewound CPU state.
            token_row_indices (Optional[Tensor]): Async scheduling's map from each token row
                of the survivor-ordered batch to its row in the pending forward, whose hidden
                states and input tokens the fused forward reads. None when the orders agree.
        """
        nvtx_range_push("mtp-spec-decoding/serial-mtp-init")
        context = self.inference_wrapped_model.inference_context
        active_request_count = context.total_request_count - context.paused_request_count
        active_slice = slice(context.paused_request_count, context.total_request_count)

        unwrapped_model = self._language_model

        # On non-last pipeline stages, the model won't have decoder hidden states.
        has_mtp = self._is_last_pp_stage and context.mtp_decoder_hidden_states is not None
        mtp_kv_cache_on = getattr(context, "enable_mtp_kv_cache", False) and has_mtp

        if has_mtp:
            hidden_states = context.mtp_decoder_hidden_states

            # Block-scope CUDA graphs write into a persistent max_tokens-sized
            # buffer. Only the prefix for this step is valid. Slice each rank's
            # local SP shard before gathering; gathering the oversized buffer
            # would place rank 0's stale tail between the valid rank shards.
            if context.inference_cuda_graph_scope == InferenceCudaGraphScope.block:
                local_token_count = context.padded_active_token_count
                if self._sp_enabled:
                    assert local_token_count % self._tp_size == 0
                    local_token_count //= self._tp_size
                hidden_states = hidden_states[:local_token_count]

            # When SP is active the decoder output is in scattered format
            # [S/TP, B, H], but _last_accepted_seq_indices are indices into
            # the full (gathered) sequence.
            if self._sp_enabled:
                hidden_states = gather_from_sequence_parallel_region(
                    hidden_states, group=self.inference_wrapped_model.tp_group
                )

        if base_position is None:
            # Legacy scheduling derives positions from post-rewind CPU state.
            # After rewind, request_kv_length_offsets has been adjusted. Read from
            # CPU context (post-rewind values), NOT gpu_view (stale pre-rewind snapshot).
            # The next position to predict is: adjusted_offset + processed_tokens.
            cuda_device = torch.cuda.current_device()
            adjusted_offsets = context.request_kv_length_offsets[active_slice].to(
                cuda_device, non_blocking=True
            )
            processed_tokens = context.request_query_lengths[active_slice].to(
                cuda_device, non_blocking=True
            )
            # Cast to int64 to match CUDA graph capture dtype expectations.
            base_position = (adjusted_offsets + processed_tokens).to(torch.int64)

        # Compute padding needed to make batch compatible with SP and CUDA graphs.
        if self._mtp_resolved_padded_count is not None:
            # CUDA-graph path: use the EP-synced padded count.
            padded_count = self._mtp_resolved_padded_count
            assert not self._sp_enabled or padded_count % self._tp_size == 0
        elif has_mtp:
            # Eager path: pad only for SP alignment.
            padded_count = active_request_count
            if self._sp_enabled:
                padded_count = round_up_to_nearest_multiple(padded_count, self._tp_size)
        else:
            padded_count = active_request_count
        pad_count = padded_count - active_request_count

        # A still-prefilling chunked request is mid-prompt, so it must not draft; its chunk KV is
        # seeded by the fused forward. Dropping it from the draft count makes it a padding row of
        # the draft loop, leaving `padded_count` and the forward count -- and so EP parity --
        # unchanged. Condition on it having an ACTIVE ROW, not just on the id being set: under
        # memory pressure its next chunk may not be admitted and it stays hidden for a step, and
        # then the last active row is a real decode request whose drafts must not be discarded.
        chunked_row = context.get_index_of_chunked_prefill_request(safe=True)
        chunked_is_active = chunked_row >= context.paused_request_count
        if chunked_is_active:
            assert chunked_row == context.total_request_count - 1, (
                "the chunked-prefill request must be the last active row for the draft loop to "
                f"drop it as padding, but it sits at row {chunked_row} of "
                f"{context.total_request_count}"
            )
        num_mtp_draft_requests = active_request_count - (1 if chunked_is_active else 0)

        # Fused commit + draft-0 forward. It refreshes every committed position's draft KV from
        # the MAIN model hidden states, so committed KV never carries a stale chained-draft-hidden
        # value (which would decay acceptance with depth), and runs draft depth 0 in the same
        # forward. Runs only on the last PP stage, where the gathered decoder hidden states exist.
        # EP consistency: every rank runs exactly one fused forward per step (fixed-shape, varlen,
        # or a dummy) so the MoE collectives stay count-matched.
        fused_hidden = fused_logits = None
        if mtp_kv_cache_on:
            # Rows bound: the fixed-shape layout, the varlen one (at most the main forward's
            # tokens, plus the draft-0 row after a final chunk's seam on a step with prefill
            # requests) and the draft loop. A decode-only step stays within
            # `max_requests * (num_speculative_tokens + 1)` rows (`_mtp_fused_graph_key`).
            self._mtp_refresh_nvls_metadata(
                context,
                unwrapped_model,
                max(
                    padded_count * (self.num_speculative_tokens + 1),
                    context.padded_active_token_count + int(context.num_prefill_requests > 0),
                ),
            )
            if self._mtp_fixed_layout_this_step(context):
                assert num_mtp_draft_requests == active_request_count
                fused_hidden, fused_logits = self._mtp_fused_forward_fixed(
                    context,
                    unwrapped_model,
                    hidden_states,
                    active_request_count=active_request_count,
                    padded_count=padded_count,
                    base_position=base_position,
                    token_row_indices=token_row_indices,
                )
            else:
                fused_hidden, fused_logits = self._mtp_fused_forward_varlen(
                    context,
                    unwrapped_model,
                    hidden_states,
                    num_decode_requests=active_request_count - context.num_prefill_requests,
                    active_request_count=active_request_count,
                    padded_count=padded_count,
                    base_position=base_position,
                    num_draft_requests=num_mtp_draft_requests,
                    token_row_indices=token_row_indices,
                )
            if fused_hidden is None:
                # No request had a row (see `_mtp_fused_forward_varlen`), so none drafts.
                hidden_rows = padded_count // self._tp_size if self._sp_enabled else padded_count
                fused_hidden = hidden_states.new_zeros(
                    (hidden_rows, 1, self.model_config.hidden_size)
                )
                fused_logits = torch.zeros(
                    (padded_count, 1, self.vocab_size),
                    dtype=torch.float32,
                    device=hidden_states.device,
                )

        # Start with the freshly sampled base token.
        next_token_ids = self._sampled_tokens_cuda[:active_request_count].clone()
        current_hidden = None
        if has_mtp and not mtp_kv_cache_on:
            # Decoder hidden states at last accepted positions: [active_request_count, 1, H],
            # padded and scattered for sequence parallelism.
            current_hidden = hidden_states[self._last_accepted_seq_indices, :, :]
            current_hidden = F.pad(current_hidden, (0, 0, 0, 0, 0, pad_count))
            if self._sp_enabled:
                current_hidden = scatter_to_sequence_parallel_region(
                    current_hidden, group=self.inference_wrapped_model.tp_group
                )

        token_ids_buf = self._mtp_token_ids_buf[:, :padded_count]
        position_ids_buf = self._mtp_position_ids_buf[:, :padded_count]

        # Zero-fill padding slots so the embedding layer never sees out-of-range IDs.
        token_ids_buf[0, active_request_count:] = 0
        position_ids_buf[0, active_request_count:] = 0

        nvtx_range_pop("mtp-spec-decoding/serial-mtp-init")

        # MTP MoE forwards are request-count shaped: the routing map holds
        # active_request_count real rows followed by padding up to padded_count.
        # The NVLS routing mask defaults to the main step's token count, so point
        # it at the MTP row count instead, else padding rows route to experts.
        if context._nvls_dispatcher:
            NVLSAllGatherVDispatcher.modify_real_token_count_for_mtp(active_request_count)

        # Give the draft attention its own KV in the shared buffer's reserved
        # slot. Each depth is a decode-style forward (one token per active request). The depth-0
        # write position is base_position - 1 (roll-by-one): the MTP entry for main position
        # base_position-1 is computed from H_{base_position-1} + emb(base token). Deriving it from
        # base_position each step (rather than tracking a separate MTP length) means it can never
        # desync through compaction/pause/rewind. `advance_decode_step` bumps it per depth; depth
        # 0 itself ran inside the fused forward.
        # Mirror the main step's graph decision via the EP-synced `_mtp_resolved_padded_count`,
        # never the live flag -- see `_run_dummy_serial_mtp_forward` for why.
        mtp_graphed = mtp_kv_cache_on and self._mtp_resolved_padded_count is not None
        # The KV-aware graph is captured under its own key; the dummy path replays the cache-free
        # one (again, see `_run_dummy_serial_mtp_forward`).
        mtp_graph_key_prefix = "mtp_kv" if mtp_kv_cache_on else "mtp"
        # Replay requires the exact captured kwarg set, and the cache-free graph is captured with
        # no `mtp_inference_context` at all -- passing it explicitly as None fails with
        # "CUDA graph argument mismatch: Unexpected kwargs".
        mtp_context_kwarg = {"mtp_inference_context": context} if mtp_kv_cache_on else {}
        if mtp_kv_cache_on:
            context._mtp_begin_decode(
                num_mtp_draft_requests, padded_count, base_position - 1, graphed=mtp_graphed
            )

        for depth in range(self.num_mtp_depths):
            nvtx_range_push(f"mtp-spec-decoding/depth-{depth}")

            token_ids_buf[0, :active_request_count] = next_token_ids
            position_ids_buf[0, :active_request_count] = base_position + depth

            mtp_logits_2d = None
            if has_mtp:
                nvtx_range_push(f"mtp-spec-decoding/depth-{depth}/forward")
                mtp_depth = None if unwrapped_model.mtp.mtp_use_repeated_layer else depth
                if mtp_kv_cache_on and depth == 0:
                    # Depth 0 ran inside the fused forward.
                    current_hidden, mtp_logits = fused_hidden, fused_logits
                else:
                    if mtp_kv_cache_on:
                        context._mtp_setup_decode_step()
                    current_hidden, mtp_logits = unwrapped_model.compute_mtp_single_step(
                        hidden_states=current_hidden,
                        next_token_ids=token_ids_buf,
                        position_ids=position_ids_buf,
                        depth=mtp_depth,
                        eager=not context.using_cuda_graph_this_step(),
                        cache_key=(
                            (mtp_graph_key_prefix, padded_count, mtp_depth)
                            if context.using_cuda_graph_this_step()
                            else None
                        ),
                        **mtp_context_kwarg,
                    )
                if mtp_kv_cache_on:
                    context.mtp_metadata.advance_decode_step()
                nvtx_range_pop(f"mtp-spec-decoding/depth-{depth}/forward")

                # Strip padding from logits only. Hidden states stay padded+SP
                # between depths to avoid redundant gather/scatter round-trips.
                mtp_logits = mtp_logits[:active_request_count]

                # mtp_logits: [active_request_count, 1, vocab_size]
                mtp_logits_2d = mtp_logits.squeeze(1)  # [active_request_count, vocab_size]

            # Broadcast MTP logits across pipeline stages.
            if self.model_is_pipeline_parallel:
                nvtx_range_push(f"mtp-spec-decoding/depth-{depth}/pp-broadcast")
                mtp_logits_2d = broadcast_from_last_pipeline_stage(
                    [active_request_count, self.vocab_size],
                    dtype=self._logits_dtype,
                    tensor=mtp_logits_2d,
                    pp_group=self.pp_group,
                )
                nvtx_range_pop(f"mtp-spec-decoding/depth-{depth}/pp-broadcast")

            # Sample speculative token using the same sampling parameters.
            #
            # A dropped row is a padding row for the draft attention -- `write_mha_metadata` gives
            # it kv_length 0 -- so its logits come back NaN (at depth 0, the fused forward returns
            # its last body row's logits instead). Unlike trailing padding, the dropped
            # chunked-prefill row is the last ACTIVE row, so the slice above keeps it and its NaN
            # would trip `torch.multinomial`'s device-side assert. Mask it to a uniform
            # distribution; a mid-prompt request's drafts are discarded. Masked out of place
            # because under CUDA graphs these logits are a captured output buffer.
            nvtx_range_push(f"mtp-spec-decoding/depth-{depth}/sample")
            if mtp_kv_cache_on and num_mtp_draft_requests < active_request_count:
                mtp_logits_2d = mtp_logits_2d.clone()
                mtp_logits_2d[num_mtp_draft_requests:] = 0
            spec_tokens = self._sample_from_logits_2d(mtp_logits_2d)
            self._sampled_mtp_tokens_cuda[depth, :active_request_count] = spec_tokens
            nvtx_range_pop(f"mtp-spec-decoding/depth-{depth}/sample")

            # Use sampled token as input for the next depth.
            next_token_ids = spec_tokens
            nvtx_range_pop(f"mtp-spec-decoding/depth-{depth}")

        # The final sampled token needs no additional MTP forward. On the next step, its
        # position is either refreshed from a main hidden by the fused forward (if accepted),
        # overwritten by its draft-0 row, or remains beyond the causal read range until a later
        # depth overwrites it. The main verifier reads a separate KV plane.

    def _run_dummy_serial_mtp_forward(self) -> None:
        """Run dummy MTP forward passes to participate in EP collectives.

        When speculative decoding is active and MTP layers contain MoE sublayers
        (inherited from the decoder layer spec), each serial MTP step triggers
        EP all-to-all collectives. The dummy EP rank must issue matching
        collective calls so the real ranks do not hang.

        This mirrors the structure of `_compute_serial_mtp_and_sample`:
        - On the last PP stage (where MTP resides): run `num_mtp_depths` MTP forwards with dummy
          tensors so the MoE collectives are executed. With the MTP KV cache the first is the
          dummy counterpart of the fused commit + draft-0 forward.
        - When PP > 1: participate in the `broadcast_from_last_pipeline_stage`
          that the real ranks also perform.
        """
        if self.num_speculative_tokens == 0 or self.num_mtp_depths == 0:
            return
        if not self._moe_dispatch_spans_ranks():
            return

        context = self.inference_wrapped_model.inference_context
        unwrapped_model = self._language_model
        has_mtp = self._is_last_pp_stage and hasattr(unwrapped_model, "mtp")
        if not has_mtp and not self.model_is_pipeline_parallel:
            # No MTP on this rank and no PP broadcast to participate in.
            return

        device = torch.cuda.current_device()
        dtype = self.model_config.params_dtype
        hidden_size = self.model_config.hidden_size

        # Use precomputed MTP CUDA graph batch size when available;
        # otherwise use minimal SP-compatible size.
        if self._mtp_resolved_padded_count is not None:
            padded_count = self._mtp_resolved_padded_count
            assert not self._sp_enabled or padded_count % self._tp_size == 0
        else:
            # Eager path: use TP-aligned minimum size for dummy tensors. Non-final pipeline
            # stages need the same count as the receive shape of the PP logits broadcast.
            padded_count = self._tp_size if self._sp_enabled else 1

        dummy_hidden = None
        if has_mtp:
            # Minimal dummy tensors to drive the MTP layer forward
            # so that the MoE all-to-all collectives are issued.
            dummy_hidden = torch.zeros((padded_count, 1, hidden_size), device=device, dtype=dtype)
            if self._sp_enabled:
                dummy_hidden = scatter_to_sequence_parallel_region(
                    dummy_hidden, group=self.inference_wrapped_model.tp_group
                )
            dummy_token_ids = torch.zeros((1, padded_count), device=device, dtype=torch.long)
            dummy_position_ids = torch.zeros((1, padded_count), device=device, dtype=torch.long)

        # When the MTP KV cache is active, real ranks run one fused commit + draft-0 forward and
        # then depths 1..D-1. The dummy EP rank must mirror the count (D forwards) and, where it
        # can, the fused forward's layout (fixed-shape on decode-only steps, else a one-row
        # forward) and graph/eager mode, else the shared MoE collective count mismatches and the
        # collective hangs. Mirror the real path's mode via the EP-synced
        # `_mtp_resolved_padded_count` (None iff the main step was eager) -- NOT the local live
        # `using_cuda_graph_this_step()`, which the fused forward clobbers on the real ranks.
        #
        # With the MTP KV cache the dummy runs the attention through the inference context like
        # the real path, replaying the same KV-aware ("mtp_kv", ...) graphs. Its draft state is
        # staged on the dummy block (`begin_decode_for_capture`) rather than taken from the
        # context's requests: this also runs on ranks holding real requests (the async-sched
        # primer), whose draft KV it must not overwrite. `_mtp_forward_phase` restores the main
        # step's attention metadata afterwards, and since this runs before the step's own forward
        # (which reads the same shared GPU bookkeeping buffer), the step's bookkeeping too.
        mtp_cache_active = getattr(context, "enable_mtp_kv_cache", False) and has_mtp
        main_graphed = getattr(self, "_mtp_resolved_padded_count", None) is not None
        mtp_forward_eager = not main_graphed
        mtp_graph_key_prefix = "mtp_kv" if mtp_cache_active else "mtp"
        mtp_context_kwarg = {"mtp_inference_context": context} if mtp_cache_active else {}
        with context._mtp_forward_phase(preserve_step_bookkeeping=mtp_cache_active):
            if mtp_cache_active:
                # The same refresh as the real ranks', over this rank's own (dummy) rows.
                self._mtp_refresh_nvls_metadata(
                    context, unwrapped_model, padded_count * (self.num_speculative_tokens + 1)
                )
                if self._mtp_fixed_layout_this_step(context):
                    self._mtp_dummy_fused_forward_fixed(context, unwrapped_model, padded_count)
                else:
                    self._mtp_dummy_prefill_forward(context, unwrapped_model)
                context.mtp_metadata.begin_decode_for_capture(padded_count, graphed=main_graphed)
            for depth in range(self.num_mtp_depths):
                nvtx_range_push(f"mtp-spec-decoding/dummy-depth-{depth}")
                mtp_logits_2d = None
                if has_mtp:
                    if mtp_cache_active and depth == 0:
                        # Depth 0 ran inside the fused forward above; only the PP broadcast
                        # below needs its (unused) logits.
                        if self.model_is_pipeline_parallel:
                            mtp_logits_2d = torch.zeros(
                                (padded_count, self.vocab_size),
                                dtype=self._logits_dtype,
                                device=device,
                            )
                    else:
                        mtp_depth = None if unwrapped_model.mtp.mtp_use_repeated_layer else depth
                        if mtp_context_kwarg:
                            context._mtp_setup_decode_step()
                        dummy_hidden, mtp_logits = unwrapped_model.compute_mtp_single_step(
                            hidden_states=dummy_hidden,
                            next_token_ids=dummy_token_ids,
                            position_ids=dummy_position_ids,
                            depth=mtp_depth,
                            eager=mtp_forward_eager,
                            cache_key=(
                                (mtp_graph_key_prefix, padded_count, mtp_depth)
                                if not mtp_forward_eager
                                else None
                            ),
                            **mtp_context_kwarg,
                        )
                        mtp_logits_2d = mtp_logits.squeeze(1)  # [padded_count, vocab_size]
                    if mtp_context_kwarg:
                        context.mtp_metadata.advance_decode_step()

                # Match the PP broadcast that real ranks do in _compute_serial_mtp_and_sample.
                if self.model_is_pipeline_parallel:
                    broadcast_from_last_pipeline_stage(
                        [padded_count, self.vocab_size],
                        dtype=self._logits_dtype,
                        tensor=mtp_logits_2d,
                        pp_group=self.pp_group,
                    )
                nvtx_range_pop(f"mtp-spec-decoding/dummy-depth-{depth}")
