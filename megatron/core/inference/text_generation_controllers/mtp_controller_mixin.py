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

import logging
from dataclasses import dataclass, field
from itertools import accumulate
from typing import Dict, List, Optional, Sequence, Tuple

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

logger = logging.getLogger(__name__)


@dataclass
class _CommitSegments:
    """One request class's contribution to the commit pass, in active-request order.

    The commit pass concatenates the decode and prefill contributions into a single varlen
    forward, so both are described the same way: one (count, start) pair per request, plus the
    packed hidden/token rows those counts index into.

    Args:
        counts (Tensor): [R] tokens each request rewrites this step. May be 0 for a request
            with nothing to refresh; the entry is still required, because the commit pass's
            segment count must stay equal to the active request count.
        starts (Tensor): [R] MTP write position of each request's first rewritten token.
        hidden (Tensor): [T, 1, H] packed main hidden states; empty when T == 0.
        tokens (Tensor): [T] next-token ids paired with `hidden`; empty when T == 0.
    """

    counts: Tensor
    starts: Tensor
    hidden: Tensor
    tokens: Tensor


@dataclass
class _RejectionPlan:
    """Decode requests verified by rejection sampling this step, in ascending active-row order.

    Built on the host from pinned CPU context metadata; the device copies are issued once, with
    a single non-blocking H2D copy, so later stages index with them directly.

    Args:
        rows (Tensor): [K] int64 CPU. Active decode row of each request.
        draft_rows (Tensor): [K] int64 CPU. Its row in the last draft loop
            (`_mtp_draft_probs` / `_sampled_mtp_tokens_cuda` column).
        rows_gpu (Tensor): [K] device copy of `rows`.
        draft_rows_gpu (Tensor): [K] device copy of `draft_rows`.
    """

    rows: Tensor
    draft_rows: Tensor
    rows_gpu: Tensor
    draft_rows_gpu: Tensor
    # Plan index -> (q [num_mtp_depths, vocab] fp32 GPU, drafts [num_mtp_depths] int64 GPU) for
    # requests whose drafts were imported from a disaggregated prefill engine; their
    # `draft_rows` entry is -1 (0 in `draft_rows_gpu`) and unused.
    imported: Dict[int, Tuple[Tensor, Tensor]] = field(default_factory=dict)


def build_mtp_commit_row_indices(max_requests: int, num_speculative_tokens: int, device) -> Tensor:
    """Main-forward rows feeding the fixed-shape commit pass, for every request slot.

    Request r's slot j reads row r * (num_speculative_tokens + 1) + j (its base token, then its
    drafts). The layout is row-major, so the rows of the first `padded_count` requests are the
    buffer's first `padded_count * num_speculative_tokens` entries.
    """
    requests = torch.arange(max_requests, dtype=torch.int64, device=device)
    slots = torch.arange(num_speculative_tokens, dtype=torch.int64, device=device)
    return (requests[:, None] * (num_speculative_tokens + 1) + slots[None, :]).reshape(-1)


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
        self._mtp_draft_probs = None
        self._mtp_draft_request_ids = None
        # Request id -> (q, drafts) imported with a disaggregated prefill->decode handoff,
        # consumed by that request's first rejection-sampling verification.
        self._imported_mtp_draft_q: Dict[int, Tuple[Tensor, Tensor]] = {}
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

        if self._mtp_rejection_enabled() and self.num_mtp_depths > 0:
            # Rejection sampling of probabilistic drafts needs each depth's full draft
            # distribution q at verification, one step later. Keep the filtered fp32 q the draft
            # was sampled from (rather than the logits) so verification neither rebuilds q (a
            # softmax + top-k/top-p renorm per draft row) nor can see a q that differs from the
            # sampled one. Written and read eagerly outside every CUDA graph; static address, no
            # host sync. Greedy drafts keep nothing.
            self._mtp_draft_probs = torch.empty(
                [self.num_mtp_depths, max_requests, self.vocab_size],
                dtype=torch.float32,
                device=device,
            )
            logger.info(
                "MTP rejection sampling: draft-probability buffer %d x %d x %d fp32 = %.1f MiB",
                self.num_mtp_depths,
                max_requests,
                self.vocab_size,
                self._mtp_draft_probs.numel() * 4 / 2**20,
            )

    def _mtp_greedy_drafts(self) -> bool:
        """Whether MTP drafts are the argmax of each depth's logits (one-hot draft distribution)."""
        return getattr(self, "mtp_draft_sample_method", "greedy") == "greedy"

    def _mtp_rejection_enabled(self) -> bool:
        """Whether MTP drafts are verified by the chain rejection sampler with a stored q.

        Only probabilistic drafts need it. A greedy draft's q is one-hot, for which rejection
        sampling (accept with probability p(x), otherwise emit a sample of p with x removed) is
        exactly the exact-match verifier, so greedy drafts always take the exact-match path.
        """
        return (
            bool(self.num_speculative_tokens)
            and getattr(self, "mtp_verification", "exact_match") == "rejection"
            and not self._mtp_greedy_drafts()
        )

    def _sample_mtp_draft(self, depth: int, logits_2d: Tensor, num_rows: int) -> Tensor:
        """Choose one draft depth's tokens, keeping q for rejection-sampling verification.

        Greedy drafting (`mtp_draft_sample_method='greedy'`) returns the argmax; temperature
        and top-k / top-p filtering do not change it, and nothing is stored. Probabilistic
        drafting under exact-match verification is the plain sampler. Probabilistic drafting
        under rejection sampling stores q, the backend's filtered distribution (`probs_kernel`,
        the request's temperature / top-k / top-p), in `_mtp_draft_probs[depth]` and samples
        the draft from that stored q, so verification uses exactly the distribution the draft
        was drawn from. Greedy (`is_greedy`) rows draft their argmax in every mode, and an
        all-greedy batch keeps the plain sampler, so it is bit-identical across modes.

        Args:
            depth (int): Draft depth.
            logits_2d (Tensor): `[num_rows, vocab]` draft logits for the active requests.
            num_rows (int): Active request count.

        Returns:
            Tensor: `[num_rows]` draft tokens.
        """
        context = self.inference_wrapped_model.inference_context
        # Pinned CPU metadata: no device sync. An all-greedy batch keeps the plain sampler in
        # every mode, so its drafts are bit-identical across modes. Greedy rows are flagged by
        # `is_greedy`; their top_k / top_p / temperature metadata hold neutral values.
        greedy = context.active_request_metadata["is_greedy"][:num_rows].bool()
        if num_rows == 0 or bool(greedy.all()):
            return self._sample_from_logits_2d(logits_2d)
        if self._mtp_greedy_drafts():
            return logits_2d.argmax(dim=-1)
        # getattr: controllers built without `_init_mtp_sampling_tensors` (tests) draft plainly.
        draft_probs_buf = getattr(self, "_mtp_draft_probs", None)
        if draft_probs_buf is None:
            return self._sample_from_logits_2d(logits_2d)

        assert logits_2d.shape[-1] == draft_probs_buf.shape[-1], (
            f"MTP logits vocab {logits_2d.shape[-1]} != draft buffer vocab "
            f"{draft_probs_buf.shape[-1]}"
        )
        stored = draft_probs_buf[depth, :num_rows]
        stored.copy_(self._sampling.probs_kernel(logits_2d, context))
        tokens = self._sampling.sample_from_probs(stored)
        if bool(greedy.any()):
            greedy_gpu = greedy.to(tokens.device, non_blocking=True)
            tokens = torch.where(greedy_gpu, logits_2d.argmax(dim=-1), tokens)
        return tokens

    def _record_mtp_draft_rows(self, context, num_draft_requests: int) -> None:
        """Remember which request each draft row belongs to, for the next verification.

        Requests are reordered (finished, paused, compacted) between drafting and verification,
        so the next verification looks the draft rows up by request id. Keeps a CPU copy of the
        draft loop's request ids (draft row i drafted for request id `[i]`); `request_ids` is
        pinned CPU context state, so this is a host-side copy with no device sync.
        """
        if getattr(self, "_mtp_draft_probs", None) is None:
            return
        start = context.paused_request_count
        self._mtp_draft_request_ids = context.request_ids[
            start : start + num_draft_requests
        ].clone()

    def _mtp_rejection_plan(self, num_decode_requests: int) -> Optional[_RejectionPlan]:
        """Host-side selection of the decode requests verified by rejection sampling.

        A request qualifies when it is not greedy (greedy keeps exact match, which is identical)
        and the last draft loop drafted for it (looked up by request id; e.g. a request resumed
        after a pause carries drafts from an older loop and keeps exact match). Consumes the
        recorded draft request ids: one verification per draft loop.

        Vectorized over requests: one stable sort matches the active request ids to the draft-loop
        ids. Everything here is CPU tensor math on the context's
        pinned CPU metadata (`request_ids`, `active_request_metadata["is_greedy"]`), so it never
        syncs with the device. The plan's size K -- which the verify-row sampler and the chain
        sampler need as a host-side shape -- is `rows.numel()` of that CPU result.

        Returns:
            Optional[_RejectionPlan]: The qualifying rows, or None when there are none.
        """
        draft_request_ids = getattr(self, "_mtp_draft_request_ids", None)
        self._mtp_draft_request_ids = None
        has_drafts = draft_request_ids is not None and draft_request_ids.numel() > 0
        imported = getattr(self, "_imported_mtp_draft_q", None) or {}
        if (
            getattr(self, "_mtp_draft_probs", None) is None
            or not (has_drafts or imported)
            or num_decode_requests == 0
            or self.num_mtp_depths == 0
        ):
            return None
        context = self.inference_wrapped_model.inference_context
        start = context.paused_request_count
        request_ids = context.request_ids[start : start + num_decode_requests]
        is_greedy = context.active_request_metadata["is_greedy"][:num_decode_requests].bool()

        if has_drafts:
            # Stable-sort the draft-loop ids followed by the active ids: a drafted request's id
            # lands right after its draft row (the last one, should a draft id repeat; active ids
            # are unique). These element-wise CPU ops stay single-threaded at any batch size,
            # whereas `torch.searchsorted` starts the intra-op thread pool above ~200 queries.
            num_drafts = draft_request_ids.numel()
            ids = torch.cat([draft_request_ids, request_ids]).long()
            order = torch.sort(ids, stable=True).indices
            sorted_pos = torch.empty_like(order)
            sorted_pos[order] = torch.arange(order.numel())
            request_pos = sorted_pos[num_drafts:]
            draft_row_of_row = order[(request_pos - 1).clamp_(min=0)]
            drafted = (
                (request_pos > 0)
                & (draft_row_of_row < num_drafts)
                & (ids[draft_row_of_row] == ids[num_drafts:])
            )
        else:
            drafted = torch.zeros(num_decode_requests, dtype=torch.bool)
            draft_row_of_row = torch.zeros(num_decode_requests, dtype=torch.int64)
        selected = drafted & ~is_greedy
        plan_imported: Dict[int, Tuple[Tensor, Tensor]] = {}
        import_rows = None
        if imported:
            # First verification of a disaggregated import: its drafts came from the prefill
            # engine's draft loop, and q came with the handoff. Imports are rare, so only the
            # matching rows are visited one by one.
            import_ids = torch.tensor(list(imported), dtype=torch.int64)
            import_rows = (
                (~is_greedy & ~drafted & torch.isin(request_ids.long(), import_ids))
                .nonzero()
                .squeeze(1)
            )
            selected[import_rows] = True
            draft_row_of_row = torch.where(drafted, draft_row_of_row, -1)
        rows = selected.nonzero().squeeze(1)
        if imported:
            plan_index = torch.searchsorted(rows, import_rows).tolist()
            for index, rid in zip(plan_index, request_ids[import_rows].tolist()):
                plan_imported[index] = imported.pop(rid)
        if imported:
            # Drop imports whose request left the context before its first verification.
            live = context.request_ids[: context.total_request_count].long()
            alive = torch.isin(torch.tensor(list(imported), dtype=torch.int64), live).tolist()
            for rid in [rid for rid, ok in zip(list(imported), alive) if not ok]:
                del imported[rid]
        if rows.numel() == 0:
            return None
        draft_rows = draft_row_of_row[rows]
        # One H2D copy for both index vectors (CPU results are pageable: the copy is staged on
        # the host without a device sync, like any small tensor-from-list copy). Imported
        # requests (draft row -1) gather a placeholder row 0, overwritten in
        # `_apply_mtp_rejection_sampling`.
        device = self._mtp_draft_probs.device
        both_gpu = torch.stack([rows, draft_rows.clamp(min=0)]).to(device, non_blocking=True)
        return _RejectionPlan(
            rows=rows,
            draft_rows=draft_rows,
            rows_gpu=both_gpu[0],
            draft_rows_gpu=both_gpu[1],
            imported=plan_imported,
        )

    def _mtp_last_draft_row(self, request_id: int) -> Optional[int]:
        """Row of `request_id` in the last draft loop, or None if that loop did not draft it."""
        draft_request_ids = getattr(self, "_mtp_draft_request_ids", None)
        if draft_request_ids is None:
            return None
        hits = (draft_request_ids == request_id).nonzero()
        return int(hits[-1]) if hits.numel() > 0 else None

    def mtp_draft_q_shape(self) -> Optional[Tuple[int, int]]:
        """`(num_mtp_depths, vocab)` of the stored draft distributions, or None when MTP
        rejection-sampling verification is off."""
        buf = getattr(self, "_mtp_draft_probs", None)
        if buf is None or self.num_mtp_depths == 0:
            return None
        return self.num_mtp_depths, int(buf.shape[-1])

    def export_mtp_draft_q(self, request_id: int) -> Optional[Tuple[Tensor, List[int]]]:
        """q and drafts of a request drafted by the last draft loop, for a handoff export.

        Side: disaggregated prefill engine, after the step whose draft loop produced the
        handoff's `resume_tokens` proposals. Returns None when rejection verification is off or
        the request was not drafted by the last draft loop. Call only for sampled requests.
        Copies `[num_mtp_depths, vocab]` fp32 to the host (synchronizes the stream).
        """
        if getattr(self, "_mtp_draft_probs", None) is None or self.num_mtp_depths == 0:
            return None
        draft_row = self._mtp_last_draft_row(request_id)
        if draft_row is None:
            return None
        # The caller skips greedy requests (their rows may hold an unwritten q): the per-row
        # sampling metadata may already be compacted for the next step here.
        q = self._mtp_draft_probs[:, draft_row].cpu()
        drafts = self._sampled_mtp_tokens_cuda[: self.num_mtp_depths, draft_row].tolist()
        return q, drafts

    def import_mtp_draft_q(self, request_id: int, q: Tensor, drafts: Sequence[int]) -> None:
        """Register an imported request's draft distributions for its first verification.

        Side: disaggregated decode engine, when the imported request is admitted. Ignored under
        exact-match verification.
        """
        if getattr(self, "_mtp_draft_probs", None) is None:
            return
        expected = (self.num_mtp_depths, self._mtp_draft_probs.shape[-1])
        if tuple(q.shape) != expected or len(drafts) != self.num_mtp_depths:
            raise ValueError(
                f"Imported MTP draft q has shape {tuple(q.shape)} / {len(drafts)} drafts; "
                f"expected {expected} / {self.num_mtp_depths}"
            )
        device = self._mtp_draft_probs.device
        self._imported_mtp_draft_q[int(request_id)] = (
            q.to(device=device, dtype=torch.float32, non_blocking=True),
            torch.tensor([int(t) for t in drafts], dtype=torch.int64).to(device, non_blocking=True),
        )

    def _sample_speculative_verify_rows(
        self,
        sample_logits: Tensor,
        sample_gather_indices: Optional[Tensor],
        num_decode_requests: int,
        num_prefill_requests: int,
        plan: Optional[_RejectionPlan],
    ) -> Tensor:
        """Independent target samples for the verify rows the rejection sampler does not write.

        Without a plan this is the backend's `sample_speculative`. With one, the rows
        `r * (D + 1) + 0..num_mtp_depths` of each planned request are produced by the chain
        sampler in `_apply_mtp_rejection_sampling`, so they are skipped here (filled with -1);
        every other row (exact-match requests, draft positions past `num_mtp_depths`, prefill)
        is sampled exactly as before.

        Returns:
            Tensor: `[num_decode * (D + 1) + num_prefill]` sampled tokens.
        """
        context = self.inference_wrapped_model.inference_context
        num_spec = self.num_speculative_tokens
        if plan is None:
            return self._sampling.sample_speculative(
                sample_logits,
                num_decode_requests,
                num_prefill_requests,
                num_spec,
                context,
                gather_indices=sample_gather_indices,
            )

        stride = num_spec + 1
        num_decode_rows = num_decode_requests * stride
        total = num_decode_rows + num_prefill_requests
        device = sample_logits.device
        # Host-side (CPU) keep mask: drop rows r * stride + 0..num_mtp_depths of each planned
        # request in one index op. The sampled-row count is a host value from this CPU mask.
        offsets = torch.arange(self.num_mtp_depths + 1)
        keep = torch.ones(total, dtype=torch.bool)
        keep[(plan.rows.unsqueeze(1) * stride + offsets.unsqueeze(0)).reshape(-1)] = False
        subset = keep.nonzero().squeeze(1)

        output = torch.full((total,), -1, dtype=torch.int64, device=device)
        if subset.numel() > 0:
            # Request of each kept row: decode row i -> i // stride, prefill row -> its request.
            row_request = torch.where(
                subset < num_decode_rows,
                subset // stride,
                subset - num_decode_rows + num_decode_requests,
            )
            subset_gpu, row_request_gpu = torch.stack([subset, row_request]).to(
                device, non_blocking=True
            )
            gather = (
                subset_gpu if sample_gather_indices is None else sample_gather_indices[subset_gpu]
            )
            no_top_k, no_top_p = context.active_sampling_filter_flags()
            output[subset_gpu] = self._sampling.sample_kernel(
                sample_logits,
                subset.numel(),
                context,
                no_top_k=no_top_k,
                no_top_p=no_top_p,
                gather_indices=gather,
                token_to_request_index=row_request_gpu,
                eager=True,
            )
        return output

    def _apply_mtp_rejection_sampling(
        self,
        output_tokens: Tensor,
        sample_logits: Tensor,
        sample_gather_indices: Optional[Tensor],
        input_tokens_required: Tensor,
        plan: _RejectionPlan,
    ) -> None:
        """Write the chain speculative sampling result of each planned request into its rows.

        `output_tokens` holds one token per verify row; request i's rows are `i * (D + 1) + j`,
        row j predicting the token after input row j (so row k - 1 is the target position of
        draft x_k). For each planned request this runs chain speculative sampling over its
        `num_mtp_depths` drafts and writes rows 0..num_mtp_depths: the accepted drafts
        (j < num_accepted), the replacement / bonus token (j == num_accepted), then -1. The
        unchanged exact-match verifier downstream then reproduces exactly that acceptance:
        accepted rows equal their draft, the replacement differs from the rejected draft (the
        residual max(0, p - q) is zero there), and later rows are masked by the
        consecutive-acceptance cummin. last_one_indices, the accepted mask/counts, the KV
        rewind, the commit pass and the next draft inputs therefore need no changes.

        A planned request whose verified draft tokens differ from the stored drafts (they were
        replaced upstream) is verified against a point-mass q at its actual drafts: acceptance
        p(x), residual p without x -- exact-match verification expressed as a chain, still
        target-exact.

        Modifies `output_tokens` in place.
        """
        nvtx_range_push("mtp-spec-decoding/verify/rejection")
        context = self.inference_wrapped_model.inference_context
        num_depths = self.num_mtp_depths
        device = output_tokens.device
        num_rows = plan.rows.numel()
        stride = self.num_speculative_tokens + 1
        rows_cpu = plan.rows
        rows_gpu = plan.rows_gpu
        # Imported requests (draft row -1) gather a placeholder row, overwritten below.
        draft_rows_gpu = plan.draft_rows_gpu

        # [num_rows, num_depths + 1] verify rows: target positions of x_1..x_Dm, then the bonus.
        offsets = torch.arange(num_depths + 1, device=device)
        verify_rows = rows_gpu.unsqueeze(1) * stride + offsets.unsqueeze(0)
        logit_rows = verify_rows.reshape(-1)
        if sample_gather_indices is not None:
            logit_rows = sample_gather_indices[logit_rows].long()
        vocab = sample_logits.shape[-1]

        target_probs = self._sampling.probs_kernel(
            sample_logits[logit_rows],
            context,
            token_to_request_index=rows_cpu.repeat_interleave(num_depths + 1),
        ).view(num_rows, num_depths + 1, vocab)
        # [num_rows, num_depths, vocab] gathered copy of the stored q.
        draft_probs = self._mtp_draft_probs.transpose(0, 1)[draft_rows_gpu]

        # Drafts x_1..x_Dm sit on input rows 1..Dm of each request.
        draft_tokens = input_tokens_required[verify_rows[:, 1:]]
        stored_drafts = self._sampled_mtp_tokens_cuda[:num_depths, draft_rows_gpu].transpose(0, 1)
        if plan.imported:
            imported_idx = torch.tensor(list(plan.imported), dtype=torch.long).to(
                device, non_blocking=True
            )
            draft_probs[imported_idx] = torch.stack([q for q, _ in plan.imported.values()])
            stored_drafts = stored_drafts.clone()
            stored_drafts[imported_idx] = torch.stack([d for _, d in plan.imported.values()])
        consistent = (stored_drafts == draft_tokens).all(dim=1)
        # Point-mass q for inconsistent requests (in place, no host sync).
        draft_probs.mul_(consistent.view(-1, 1, 1))
        draft_probs.scatter_add_(
            2,
            draft_tokens.unsqueeze(-1),
            (~consistent).to(draft_probs.dtype).view(-1, 1, 1).expand(-1, num_depths, 1),
        )

        chain_tokens, _ = self._sampling.chain_speculative_sampling(
            draft_probs, draft_tokens, target_probs
        )
        output_tokens[verify_rows.reshape(-1)] = chain_tokens.reshape(-1)
        nvtx_range_pop("mtp-spec-decoding/verify/rejection")

    def _max_mtp_commit_graph_request_count(self, context) -> int:
        """Largest request count a commit-pass CUDA graph is captured for, or 0 if none is.

        The engine captures one ("mtp_commit", n) graph per decode-only CUDA-graph batch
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
        """Allocate the static inputs shared by every commit-pass CUDA graph.

        A graph captured by the CUDA graph manager keeps the tensors it was captured with as its
        static inputs, for as long as the graph lives. Every ("mtp_commit", padded_count) capture
        and replay therefore passes leading slices of these buffers (`_mtp_commit_graph_inputs`),
        so all commit graphs share one allocation sized for the largest of them, rather than one
        allocation per captured request count. Graphs replay one at a time on one stream, and
        each commit pass writes its slice right before its replay. Under sequence parallelism
        the hidden-state buffer holds this rank's shard of the rows.

        Args:
            max_request_count (int): Largest padded request count of a commit graph; 0
                allocates nothing.
        """
        self._mtp_commit_hidden_buf = None
        self._mtp_commit_token_ids_buf = None
        self._mtp_commit_position_ids_buf = None
        if max_request_count <= 0:
            return
        device = torch.cuda.current_device()
        max_rows = max_request_count * self.num_speculative_tokens
        hidden_rows = max_rows // self._tp_size if self._sp_enabled else max_rows
        self._mtp_commit_hidden_buf = torch.zeros(
            (hidden_rows, 1, self.model_config.hidden_size),
            dtype=self.model_config.params_dtype,
            device=device,
        )
        self._mtp_commit_token_ids_buf = torch.zeros(
            (1, max_rows), dtype=torch.int64, device=device
        )
        # Positions are unused by the commit pass (its write positions come from the metadata),
        # so this buffer stays zero.
        self._mtp_commit_position_ids_buf = torch.zeros(
            (1, max_rows), dtype=torch.int64, device=device
        )

    def _mtp_commit_graph_inputs(self, padded_count: int):
        """Static inputs of the ("mtp_commit", padded_count) graph, as slices of shared buffers.

        Returns:
            (hidden_states, next_token_ids, position_ids): views of shape [rows (/ TP under SP), 1,
            H], [1, rows] and [1, rows], with rows = padded_count * num_speculative_tokens.
        """
        rows = padded_count * self.num_speculative_tokens
        hidden_rows = rows // self._tp_size if self._sp_enabled else rows
        assert (
            self._mtp_commit_hidden_buf is not None
            and hidden_rows <= self._mtp_commit_hidden_buf.shape[0]
        ), (
            f"no commit-graph input buffer for padded_count {padded_count}: buffers hold "
            f"{0 if self._mtp_commit_hidden_buf is None else self._mtp_commit_hidden_buf.shape[0]}"
            " hidden rows"
        )
        return (
            self._mtp_commit_hidden_buf[:hidden_rows],
            self._mtp_commit_token_ids_buf[:, :rows],
            self._mtp_commit_position_ids_buf[:, :rows],
        )

    def _mtp_commit_graph_supported(self) -> bool:
        """Whether the commit pass can be CUDA-graphed at all for this model.

        The graphed layout gives every request `num_speculative_tokens` rows and attends over
        `start + num_speculative_tokens` keys, which stays inside the positions the draft loop
        itself writes only when the draft loop runs a depth per speculative token.
        """
        return (
            HAVE_TRITON
            and getattr(self.model_config, "cuda_graph_impl", None) == "local"
            and self.num_mtp_depths == self.num_speculative_tokens
        )

    def _mtp_commit_graphed_this_step(self, context) -> bool:
        """Whether this step's commit pass replays the fixed-shape CUDA graph.

        Requires a graphed, decode-only main step. Under the NVLS dispatcher each rank decides
        locally (its all-gather-v / reduce-scatter-v accept per-rank token counts); under the NCCL
        and training dispatchers the EP batch-dimension sync makes every graphed step decode-only
        on all ranks, so the decision is uniform there. Idle EP ranks evaluate the same decision in
        `_run_dummy_serial_mtp_forward` and then run `_mtp_dummy_commit_graphed_forward`, which
        issues the commit pass's MoE collectives with the same token count.
        """
        return (
            self._mtp_resolved_padded_count is not None
            and self._mtp_commit_graph_supported()
            and context.padded_batch_dimensions.prefill_req_count == 0
        )

    def _check_mtp_commit_moe_capacity(self, context) -> None:
        """Reject a token-dropping MoE that runs before an MTP attention layer.

        The fixed-shape commit pass also feeds each request's unused slots (rejected drafts)
        through the MTP block. Under an expert capacity limit those rows compete for capacity and
        can drop accepted rows, which changes the KV of a later MTP attention layer. Dropless
        MoE, the inference-optimized router (which never drops), a capacity factor of at least
        num_experts / topk, and the CUDA-graph decode padding (which uses that factor) are safe.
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
                "an attention layer in the MTP block: the fixed-shape commit pass's unused rows "
                "would compete for expert capacity and change the committed draft KV. Use a "
                "dropless MoE (unset moe_expert_capacity_factor), a capacity factor of at least "
                "num_moe_experts / moe_router_topk, or transformer_impl='inference_optimized'."
            )

    def _mtp_refresh_nvls_metadata(self, context, unwrapped_model, max_rows: int) -> None:
        """Size the NVLS step metadata for this step's MTP forwards, up to `max_rows` rows.

        Only the model's first MoE layer refreshes the NVLS all-gather-v offsets and per-rank row
        limit, so when that layer is in the base model the MTP forwards reuse the main forward's
        values, and the fixed-shape commit pass can hold more rows per rank than the main forward
        (it gives every request `num_speculative_tokens` rows). `max_rows` (before any SP
        scatter) bounds the commit pass and the draft loop, so the metadata is refreshed once,
        before the commit pass, and kept for the draft loop; the rows a forward leaves unused in
        its slot are never read back. The next main forward refreshes it again. The update is a
        collective over the tp_ep group: every rank calls this exactly once per MTP phase, idle
        ranks from `_run_dummy_serial_mtp_forward`.
        """
        dispatcher = self._mtp_nvls_metadata_dispatcher(context, unwrapped_model)
        if dispatcher is None:
            return
        if self._sp_enabled:
            max_rows = round_up_to_nearest_multiple(max_rows, self._tp_size) // self._tp_size
        # At least the one row of a dummy commit forward, at most the dispatcher's buffer slot.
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
        """[padded_count * num_speculative_tokens] main-forward rows feeding the graphed commit.

        Request r's slot j reads the main hidden at r * (num_spec + 1) + j (base, then drafts),
        and pairs it with the input token one row later. The rows of the first `padded_count`
        requests are a prefix of the buffer built for `max_requests`, so this returns a view.
        """
        num_rows = padded_count * self.num_speculative_tokens
        assert num_rows <= self._mtp_commit_row_indices_buf.numel(), (
            f"padded_count {padded_count} exceeds the request slots the commit rows were "
            f"built for ({self._mtp_commit_row_indices_buf.numel() // self.num_speculative_tokens})"
        )
        return self._mtp_commit_row_indices_buf[:num_rows]

    def _mtp_commit_pass_graphed(
        self,
        context,
        unwrapped_model,
        gathered_hidden,
        active_request_count: int,
        padded_count: int,
        base_position,
        token_row_indices: Optional[Tensor] = None,
    ) -> None:
        """Commit pass for a graphed decode-only step, replayed from a CUDA graph.

        Same KV writes as `_mtp_commit_pass` on a decode-only step, given the same
        `token_row_indices`: request r's accepted drafts are refreshed from the main hiddens at
        positions `base_r - 1 - a_r ..`. Instead of packing the variable number of refreshed rows,
        every request gets `num_speculative_tokens` rows whose unused tail writes the dummy block,
        so the forward's shape depends only on `padded_count`, needs no host sync, and replays the
        ("mtp_commit", padded_count) graph.

        `token_row_indices` is async scheduling's map from each token row of the survivor-ordered
        batch to its row in the forward that produced `gathered_hidden` (see `_mtp_commit_pass`);
        None means the two orders agree. The gather reads through it on the GPU before the
        replay, so it stays sync-free and leaves the captured shape unchanged.
        """
        num_slots = self.num_speculative_tokens
        real_rows = active_request_count * num_slots
        rows = self._mtp_commit_row_indices(padded_count)
        hidden_rows = rows
        token_rows = rows + 1
        if token_row_indices is not None:
            # Async compaction leaves the hidden states and input tokens in the pending forward's
            # row order; read them through the same row map as verification. Padded rows past
            # the map are clamped here and zeroed below.
            last = token_row_indices.shape[0] - 1
            hidden_rows = token_row_indices[hidden_rows.clamp(max=last)]
            token_rows = token_row_indices[token_rows.clamp(max=last)]
        # Gather straight into the graph's static inputs, so the replay copies nothing.
        hidden, token_ids, position_ids = self._mtp_commit_graph_inputs(padded_count)
        first_row = 0
        if self._sp_enabled:
            # This rank's shard of the rows, the one `scatter_to_sequence_parallel_region` keeps.
            first_row = get_pg_rank(self.inference_wrapped_model.tp_group) * hidden.shape[0]
            hidden_rows = hidden_rows[first_row : first_row + hidden.shape[0]]
        torch.index_select(
            gathered_hidden, 0, hidden_rows.clamp(max=gathered_hidden.shape[0] - 1), out=hidden
        )
        input_ids = context.gpu_view.token_to_input_ids
        torch.index_select(
            input_ids, 0, token_rows.clamp(max=input_ids.shape[0] - 1), out=token_ids[0]
        )
        # Rows past the real requests read padding (or clamped) main-forward rows.
        hidden[max(real_rows - first_row, 0) :] = 0
        token_ids[0, real_rows:] = 0

        # Same rule as `_mtp_commit_pass`: drop the carried boundary hidden only when no chunked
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
        # Point the real token count at the commit's rows whatever the dispatcher: besides the
        # NVLS routing mask, it bounds the padding rows zeroed ahead of FP8/FP4 GEMMs, which
        # would otherwise carry stale attention output into the projection's amax.
        context.gpu_view.real_token_count.fill_(real_rows)

        unwrapped_model.compute_mtp_single_step(
            hidden_states=hidden,
            next_token_ids=token_ids,
            # Positions are unused for attention (no RoPE); the write positions come from the
            # metadata.
            position_ids=position_ids,
            eager=False,
            cache_key=("mtp_commit", padded_count),
            mtp_inference_context=context,
            compute_logits=False,
        )
        context.mtp_metadata.end_forward()

    def _mtp_commit_pass(
        self,
        context,
        unwrapped_model,
        gathered_hidden,
        num_decode_requests: int,
        active_request_count: int,
        base_position,
        token_row_indices: Optional[Tensor] = None,
    ) -> bool:
        """Refresh every committed position's draft KV from the MAIN hidden (a per-step first pass).

        One varlen roll-by-one forward over all active requests' committed tokens, so a committed
        position p always holds draft KV = f(h_p^main + emb(t_{p+1})) and never a stale
        chained-draft-hidden value (the cause of depth-increasing acceptance decay). K/V depend
        only on the input and the write position (MLA's RoPE reads it from the context's token
        positions; other heads have no RoPE), so only the write positions matter; the output
        hidden is discarded. `_mtp_decode_commit_segments` and `_mtp_prefill_commit_segments`
        derive the per-request positions.

        `token_row_indices` is the async-scheduling map from each token row of the current
        (survivor-ordered) batch to its row in the forward that produced `gathered_hidden`; None
        means the two orders agree.

        Returns True if it issued a forward (caller runs a dummy slot otherwise for EP balance).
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
                    context, gathered_hidden, decode_len, num_decode_requests, active_request_count
                )
            )

        # No in-flight chunked request (none, or it finished its final chunk this step): drop the
        # carried boundary hidden so a later request can never match a stale id.
        if chunked_id == -1:
            context.mtp_metadata.invalidate_chunk_boundary()

        append_counts = torch.cat([s.counts for s in segments]) if segments else None
        total = 0 if append_counts is None else int(append_counts.sum().item())
        if total == 0:
            # Nothing committed to (re)write this step (e.g. all decode requests accepted 0 drafts
            # and no prefill). Caller runs a dummy slot so the EP forward count stays matched.
            return False

        self._mtp_commit_forward(
            context,
            unwrapped_model,
            # [total, 1, H] and [total], both in decode-first request order.
            packed_hidden=torch.cat([s.hidden for s in segments]),
            packed_tokens=torch.cat([s.tokens for s in segments]),
            append_counts=append_counts,
            request_start_positions=torch.cat([s.starts for s in segments]),
            total=total,
            active_request_count=active_request_count,
            num_decode_requests=num_decode_requests,
        )
        return True

    def _mtp_decode_commit_segments(
        self,
        context,
        gathered_hidden,
        num_decode_requests: int,
        base_position,
        stride: int,
        token_row_indices: Optional[Tensor] = None,
    ) -> _CommitSegments:
        """Refresh the accepted-draft positions of every decode request from this step's hiddens.

        Request r accepted `a_r` drafts, whose KV was written during the previous step's draft
        loop from chained draft hiddens. Rewrite the earlier `a_r` of those positions from the
        main hiddens now that they are committed; the last accepted position is (re)written by
        decode depth 0, so it is excluded here.
        """
        device = gathered_hidden.device
        accepted = (
            self._accepted_token_counts_per_request[:num_decode_requests]
            .to(device, non_blocking=True)
            .to(torch.long)
        )
        # start of each request's refreshed run: (last committed MTP pos) - a_r.
        starts = base_position[:num_decode_requests] - 1 - accepted

        # Needed to size the gathers below. When every request accepted zero drafts this is 0 and
        # the arithmetic falls through to empty index tensors, yielding empty (but correctly
        # shaped) hidden/token rows -- the (count, start) pairs are still emitted, because the
        # segment count must stay equal to the active request count.
        total_a = int(accepted.sum().item())

        # `output_size` is already known on the host, so pass it and skip repeat_interleave's
        # own device sync.
        rows_d = torch.repeat_interleave(
            torch.arange(num_decode_requests, device=device), accepted, output_size=total_a
        )
        within_d = (
            torch.arange(total_a, device=device) - (torch.cumsum(accepted, 0) - accepted)[rows_d]
        )
        hidden_idx = rows_d * stride + within_d  # base..draft_{a-2} main hiddens
        token_idx = hidden_idx + 1  # draft_0..draft_{a-1}
        if token_row_indices is not None:
            # Async compaction reorders the pending forward's logits into survivor order but
            # leaves its hidden states and input tokens in the forward's own row order. Read
            # them through the same row map as verification, or a request moved into a
            # finished request's row would commit that request's hiddens and tokens.
            hidden_idx = token_row_indices[hidden_idx]
            token_idx = token_row_indices[token_idx]
        return _CommitSegments(
            counts=accepted,
            starts=starts,
            hidden=gathered_hidden[hidden_idx],
            tokens=context.gpu_view.token_to_input_ids[token_idx],
        )

    def _mtp_prefill_commit_segments(
        self,
        context,
        gathered_hidden,
        decode_len: int,
        num_decode_requests: int,
        active_request_count: int,
    ) -> _CommitSegments:
        """Seed each prefill request's prompt positions from main hiddens (roll-by-one).

        Entry p is f(h_p, emb(t_{p+1})): its two inputs are one position apart. With `off` =
        `request_kv_length_offsets` and `q` = this chunk's `request_query_lengths`, pairing each
        of the chunk's hiddens with the token after it seeds positions `off .. off+q-2`. The
        chunk's last hidden is dropped because its partner token is not in this chunk -- the next
        chunk writes it as a seam, or draft depth 0 does on the final chunk.

        SEAM: position `off-1` needs the PREVIOUS chunk's last hidden, so only this chunk can
        write it, and only if that hidden was carried over -- i.e. this same request computed
        `off-1`. At most one request per step qualifies, since chunked prefill admits one
        in-flight request.

        A prefix-cache hit also gives `off > 0` but writes no seam: the skipped prefix came from
        a DIFFERENT request, so no carry matches. None is needed -- `_compute_prefix_match` drops
        the last hash-matched block, which leaves `off-1` already correct in the inherited block
        and moves the divergent entry into one the body rows below write. Removing that back-off
        silently breaks this.

        Every request contributes exactly ONE segment (q-1 entries, or q with a seam), so the
        segment count stays `active_request_count` and the fixed-size MHA buffers never overflow.
        Also refreshes the carried chunk-boundary hidden for the in-flight chunked request.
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
        counts = torch.tensor([q - 1 for q in q_list], dtype=torch.long, device=device)
        starts = torch.tensor(off_list, dtype=torch.long, device=device)

        # Body rows: for request i, chunk rows chunk_start[i] .. chunk_start[i]+q_i-2. Built
        # arithmetically (segment row -> global row) rather than by masking, so no
        # `nonzero()`-style device sync is introduced.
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
            counts[seam] += 1
            starts[seam] -= 1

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

        return _CommitSegments(counts=counts, starts=starts, hidden=hidden, tokens=tokens)

    def _mtp_commit_forward(
        self,
        context,
        unwrapped_model,
        packed_hidden: Tensor,
        packed_tokens: Tensor,
        append_counts: Tensor,
        request_start_positions: Tensor,
        total: int,
        active_request_count: int,
        num_decode_requests: int,
    ) -> None:
        """Run the packed commit-pass rows through the MTP layer to populate draft K/V.

        Pads to a TP multiple and scatters for sequence parallelism, publishes the varlen write
        metadata on the context, and issues the forward. The output hidden is discarded -- only
        the KV write matters.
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

        # Run the MTP attention to populate K/V only (output hidden discarded).
        unwrapped_model.mtp.layers[0].forward_single_position(
            hidden_states=packed_hidden,
            next_token_ids=token_ids,
            position_ids=position_ids,
            embedding=unwrapped_model.embedding,
            inference_context=context,
        )
        context.mtp_metadata.end_forward()

    def _mtp_dummy_prefill_forward(self, context, unwrapped_model) -> None:
        """Issue one MTP-layer forward with dummy tensors whose KV goes to the dummy block.

        Every rank must run exactly one MTP "prefill-slot" forward per step so the MoE/EP
        all-to-alls stay balanced when some ranks seed a real prompt and others (idle ranks,
        or active ranks with no prefill this step) do not. Mirrors the real seed's single eager
        `forward_single_position` call, and like it runs the attention through the inference
        context; every row writes and reads only the dummy block, so the requests in the
        context keep their draft KV.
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

    def _mtp_dummy_commit_graphed_forward(
        self, context, unwrapped_model, padded_count: int
    ) -> None:
        """Replay the ("mtp_commit", padded_count) graph with every row on the dummy block.

        The EP-dummy counterpart of `_mtp_commit_pass_graphed`, issuing the same MoE collectives
        with the same token count. Its KV writes and reads touch only the dummy block. CUDA-graph
        warmup captures the commit graphs through this method, on the same shared static inputs.
        """
        hidden, token_ids, position_ids = self._mtp_commit_graph_inputs(padded_count)
        # A real commit pass may have left its rows in the shared inputs.
        hidden.zero_()
        token_ids.zero_()
        context._mtp_setup_commit_graphed(padded_count, padded_count)
        unwrapped_model.compute_mtp_single_step(
            hidden_states=hidden,
            next_token_ids=token_ids,
            position_ids=position_ids,
            eager=False,
            cache_key=("mtp_commit", padded_count),
            mtp_inference_context=context,
            compute_logits=False,
        )
        context.mtp_metadata.end_forward()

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

        When sequence parallelism is active, hidden states are kept in SP format
        (scattered along the first dimension) between MTP depths to avoid a
        redundant gather + scatter round-trip per depth.

        Args:
            base_position (Optional[Tensor]): GPU position of the first new MTP draft
                for each request. Legacy scheduling derives it from rewound CPU state.
            token_row_indices (Optional[Tensor]): Async scheduling's map from each token row
                of the survivor-ordered batch to its row in the pending forward, whose hidden
                states and input tokens the commit pass reads. None when the orders agree.
        """
        nvtx_range_push("mtp-spec-decoding/serial-mtp-init")
        context = self.inference_wrapped_model.inference_context
        active_request_count = context.total_request_count - context.paused_request_count
        active_slice = slice(context.paused_request_count, context.total_request_count)

        unwrapped_model = self._language_model

        # On non-last pipeline stages, the model won't have decoder hidden states.
        has_mtp = self._is_last_pp_stage and context.mtp_decoder_hidden_states is not None

        if has_mtp:
            # Get decoder hidden states at last accepted positions.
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
            last_accepted_hidden = hidden_states[self._last_accepted_seq_indices, :, :]
            # Shape: [active_request_count, 1, hidden_size]
        else:
            last_accepted_hidden = None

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

        # Before the draft loop, refresh every committed position's draft KV from the MAIN model
        # hidden states, so committed KV never carries a stale chained-draft-hidden value (which
        # would decay acceptance with depth). One forward covers both prefill prompts (seeded
        # roll-by-one from the prompt) and decode accepted drafts (refreshed). Runs only on the
        # last PP stage, where the gathered decoder hidden states exist. EP consistency: every
        # rank runs exactly one commit-pass forward per step (graphed, eager, or the dummy below)
        # so the MoE collectives stay count-matched.
        if getattr(context, "enable_mtp_kv_cache", False) and has_mtp:
            # Rows bound: the fixed-shape commit pass, the packed one (at most the main forward's
            # tokens) and the draft loop (`padded_count` rows).
            self._mtp_refresh_nvls_metadata(
                context,
                unwrapped_model,
                max(padded_count * self.num_speculative_tokens, context.padded_active_token_count),
            )
            if self._mtp_commit_graphed_this_step(context):
                self._mtp_commit_pass_graphed(
                    context,
                    unwrapped_model,
                    hidden_states,
                    active_request_count=active_request_count,
                    padded_count=padded_count,
                    base_position=base_position,
                    token_row_indices=token_row_indices,
                )
            elif not self._mtp_commit_pass(
                context,
                unwrapped_model,
                hidden_states,
                num_decode_requests=active_request_count - context.num_prefill_requests,
                active_request_count=active_request_count,
                base_position=base_position,
                token_row_indices=token_row_indices,
            ):
                self._mtp_dummy_prefill_forward(context, unwrapped_model)

        # Start with the freshly sampled base token.
        next_token_ids = self._sampled_tokens_cuda[:active_request_count].clone()
        current_hidden = last_accepted_hidden if has_mtp else None

        # Pad hidden states and scatter for sequence parallelism.
        if has_mtp:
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
        # desync through compaction/pause/rewind. `advance_decode_step` bumps it per depth.
        mtp_kv_cache_on = getattr(context, "enable_mtp_kv_cache", False) and has_mtp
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
        # A still-prefilling chunked request is mid-prompt, so it must not draft; its chunk KV was
        # already seeded by the commit pass. Dropping it from the draft count makes it a padding
        # row, leaving `padded_count` and the forward count -- and so EP parity -- unchanged.
        # Condition on it having an ACTIVE ROW, not just on the id being set: under memory
        # pressure its next chunk may not be admitted and it stays hidden for a step, and then
        # the last active row is a real decode request whose drafts must not be discarded.
        chunked_row = context.get_index_of_chunked_prefill_request(safe=True)
        chunked_is_active = chunked_row >= context.paused_request_count
        if chunked_is_active:
            assert chunked_row == context.total_request_count - 1, (
                "the chunked-prefill request must be the last active row for the draft loop to "
                f"drop it as padding, but it sits at row {chunked_row} of "
                f"{context.total_request_count}"
            )
        num_mtp_draft_requests = active_request_count - (1 if chunked_is_active else 0)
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
            # it kv_length 0 -- so its logits come back NaN. Unlike trailing padding, the dropped
            # chunked-prefill row is the last ACTIVE row, so the slice above keeps it and its NaN
            # would trip `torch.multinomial`'s device-side assert. Mask it to a uniform
            # distribution; a mid-prompt request's drafts are discarded. Masked out of place
            # because under CUDA graphs these logits are a captured output buffer.
            nvtx_range_push(f"mtp-spec-decoding/depth-{depth}/sample")
            if mtp_kv_cache_on and num_mtp_draft_requests < active_request_count:
                mtp_logits_2d = mtp_logits_2d.clone()
                mtp_logits_2d[num_mtp_draft_requests:] = 0
            spec_tokens = self._sample_mtp_draft(depth, mtp_logits_2d, active_request_count)
            self._sampled_mtp_tokens_cuda[depth, :active_request_count] = spec_tokens
            nvtx_range_pop(f"mtp-spec-decoding/depth-{depth}/sample")

            # Use sampled token as input for the next depth.
            next_token_ids = spec_tokens
            nvtx_range_pop(f"mtp-spec-decoding/depth-{depth}")

        # Rejection-sampling verification of these drafts looks their rows up by request id.
        # The dropped chunked-prefill row (drafted from masked logits) is not recorded.
        self._record_mtp_draft_rows(context, num_mtp_draft_requests)

        # The final sampled token needs no additional MTP forward. On the next step, its
        # position is either refreshed from a main hidden by the commit pass (if accepted),
        # overwritten by draft depth 0, or remains beyond the causal read range until a later
        # depth overwrites it. The main verifier reads a separate KV plane.

    def _run_dummy_serial_mtp_forward(self) -> None:
        """Run dummy MTP forward passes to participate in EP collectives.

        When speculative decoding is active and MTP layers contain MoE sublayers
        (inherited from the decoder layer spec), each serial MTP step triggers
        EP all-to-all collectives. The dummy EP rank must issue matching
        collective calls so the real ranks do not hang.

        This mirrors the structure of `_compute_serial_mtp_and_sample`:
        - On the last PP stage (where MTP resides): run `compute_mtp_single_step`
          with dummy tensors so the MoE all-to-all is executed.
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

        context = self.inference_wrapped_model.inference_context

        # When the MTP KV cache is active, real ranks run one commit-pass forward before the
        # depth loop. The dummy EP rank must mirror the count (D+1 forwards), the commit pass's
        # layout (fixed-shape on graphed decode-only steps, else the one-row prefill-style pass)
        # and the graph/eager mode, else the shared MoE all-to-all count/shape
        # mismatches and the collective hangs. Mirror the real path's mode via the EP-synced
        # `_mtp_resolved_padded_count` (None iff the main step was eager) -- NOT the local live
        # `using_cuda_graph_this_step()`, which the commit pass clobbers on the real ranks.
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
                    context, unwrapped_model, padded_count * self.num_speculative_tokens
                )
                if self._mtp_commit_graphed_this_step(context):
                    self._mtp_dummy_commit_graphed_forward(context, unwrapped_model, padded_count)
                else:
                    self._mtp_dummy_prefill_forward(context, unwrapped_model)
                context.mtp_metadata.begin_decode_for_capture(padded_count, graphed=main_graphed)
            for depth in range(self.num_mtp_depths):
                nvtx_range_push(f"mtp-spec-decoding/dummy-depth-{depth}")
                mtp_logits_2d = None
                if has_mtp:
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
                    if mtp_context_kwarg:
                        context.mtp_metadata.advance_decode_step()
                    mtp_logits_2d = mtp_logits.squeeze(1)  # [padded_count, vocab_size]

                # Match the PP broadcast that real ranks do in _compute_serial_mtp_and_sample.
                if self.model_is_pipeline_parallel:
                    broadcast_from_last_pipeline_stage(
                        [padded_count, self.vocab_size],
                        dtype=self._logits_dtype,
                        tensor=mtp_logits_2d,
                        pp_group=self.pp_group,
                    )
                nvtx_range_pop(f"mtp-spec-decoding/dummy-depth-{depth}")
