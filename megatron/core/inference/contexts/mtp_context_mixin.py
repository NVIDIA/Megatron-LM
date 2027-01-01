# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Context-side half of the MTP draft-KV cache.

`MTPContextMixin` owns the draft KV plane's initialization, block reservation, prefix-match
policy, and per-forward bookkeeping. `DynamicInferenceContext` calls these helpers from its
shared request lifecycle and scheduling paths. Draft forwards publish their own write maps and
attention metadata without disturbing the main forward's state.
"""

import contextlib
from typing import List, Optional, Tuple

import torch
from torch import Tensor

from megatron.core.inference.config import PrefixCachingEvictionPolicy
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.transformer.enums import InferenceCudaGraphScope

from .attention_context.mha_metadata import MHAMetadata
from .mtp_metadata import MTPForwardMode, MTPMetadata


class MTPContextMixin:
    """MTP draft-KV bookkeeping for `DynamicInferenceContext`."""

    @staticmethod
    def should_enable_mtp_kv_cache(
        model_config, mtp_layer_type_list: Optional[List[str]], num_speculative_tokens: int
    ) -> bool:
        """Whether this model/config can populate an MTP draft-KV plane.

        Args:
            model_config: Transformer config, read for the MTP head's shape.
            mtp_layer_type_list (Optional[List[str]]): Layer types of one MTP draft-head depth
                for a hybrid model; None for a non-hybrid one.
            num_speculative_tokens (int): Draft depth; 0 disables speculative decoding.

        Returns:
            (bool): True when the draft KV plane should be reserved.
        """
        if not (num_speculative_tokens > 0 and getattr(model_config, "mtp_num_layers", None)):
            return False

        # The draft plane reserves exactly one attention slot, so one MTP layer must draft every
        # depth. `mtp_use_repeated_layer` guarantees that: it builds a single layer and applies it
        # at every depth, where the non-repeated path builds `mtp_num_layers` of them. A
        # non-repeated head of one layer drafts a single depth, so it fits too. MLA heads of that
        # shape take the plane, since MLA cannot draft without one (`TextGenerationController`
        # rejects MLA heads that get none); other heads of that shape draft without it.
        multi_latent_attention = getattr(model_config, "multi_latent_attention", False)
        if not (
            getattr(model_config, "mtp_use_repeated_layer", False)
            or (multi_latent_attention and model_config.mtp_num_layers == 1)
        ):
            return False

        if mtp_layer_type_list is None:
            # Non-hybrid model -- `HybridModel` builds a head only when the pattern has an MTP
            # section, so a hybrid head always exposes one. That layer is cloned from the last
            # decoder layer spec, so it is attention by construction. With MLA the plane holds
            # only the latent cache, so a head with an experimental attention variant (such as
            # DSA, which also caches indexer keys) gets none.
            return not (
                multi_latent_attention
                and getattr(model_config, "experimental_attention_variant", None) is not None
            )

        # The reserved slot holds one layer's KV, so a head with a second attention layer would
        # have both depths read and write the same plane.
        num_attention = sum(t in Symbols.KV_CACHE_LAYERS for t in mtp_layer_type_list)
        has_recurrent = any(t in Symbols.RECURRENT_STATE_LAYERS for t in mtp_layer_type_list)
        # With MLA, that layer must be plain MLA (not DSA), for the same reason.
        is_plain_attention = not multi_latent_attention or Symbols.MLA in mtp_layer_type_list
        return num_attention == 1 and not has_recurrent and is_plain_attention

    def _mtp_initialize_kv_cache(
        self, model_config, mtp_layer_type_list: Optional[List[str]]
    ) -> None:
        """Reserve the MTP attention plane before sizing the shared KV buffer."""
        # Reserve one extra attention-layer plane in the shared KV `memory_buffer` for the
        # repeated MTP draft attention. Draft position i is aligned with main position i;
        # lookahead blocks cover the positions beyond the main forward. `append_key_value_cache` and
        # `key_value_cache` route to this slot on `mtp_metadata.forward_active`.
        self.enable_mtp_kv_cache = self.should_enable_mtp_kv_cache(
            model_config=model_config,
            mtp_layer_type_list=mtp_layer_type_list,
            num_speculative_tokens=self.num_speculative_tokens,
        )
        if self.enable_mtp_kv_cache:
            self.mtp_kv_layer_slot = self.num_attention_layers
            self.num_attention_layers += 1
        else:
            self.mtp_kv_layer_slot = None

    def _mtp_initialize_metadata(self) -> None:
        """Create MTP metadata after the context's request and block limits are known."""
        # MTP draft-loop metadata. Inert unless `enable_mtp_kv_cache`; its buffers are reserved
        # by `initialize_all_tensors` so no tensor is allocated during construction.
        self.mtp_metadata = MTPMetadata(
            enabled=self.enable_mtp_kv_cache,
            max_requests=self.max_requests,
            max_kv_block_count=self.max_kv_block_count,
            block_size_tokens=self.block_size_tokens,
            dummy_block_idx=self.kv_block_allocator.dummy_block_idx,
            # Matches the `mha_block_table` view in ContextGPUView.
            block_table_dtype=torch.int32,
            # Sizes the chunked-prefill boundary carry, which holds one main hidden state.
            hidden_size=self.hidden_size,
            hidden_dtype=self.params_dtype,
        )

    def _mtp_allocate_buffers(self) -> None:
        """Allocate fixed-address hidden-state and draft-loop buffers with the context."""
        # MTP speculative decoding: persistent buffer for decoder hidden states.
        # Only needed for block-scope CUDA graphs, where the Python assignment in
        # forward() runs only during graph capture. Using copy_() into a fixed
        # buffer ensures every batch-size graph replay writes to the same GPU
        # address. Sized to max_tokens; only [:actual_tokens] is valid each step.
        if (
            self.num_speculative_tokens > 0
            and self.inference_cuda_graph_scope == InferenceCudaGraphScope.block
        ):
            self.mtp_decoder_hidden_states = torch.empty(
                self.max_tokens,
                1,
                self.hidden_size,
                device=torch.cuda.current_device(),
                dtype=self.params_dtype,
            )

        # MTP draft-loop scratch: fixed-address buffers updated in place by every MTP forward.
        self.mtp_metadata.allocate(device=torch.cuda.current_device())

    def _mtp_prefill_reserve_blocks(
        self, req: DynamicInferenceRequest, prefill_chunk_length: int
    ) -> int:
        """Extra blocks needed by the draft loop after the completing prefill chunk."""
        finished = req.finished_chunk_token_count
        # The draft loop runs in the SAME step as the prefill that completes a prompt, writing
        # up to `num_speculative_tokens - 1` positions past the prompt's last. Conservatively
        # reserve through the first verification's end too, before decode scheduling has run.
        # Only the completing chunk drafts. Earlier chunks track allocated blocks by their
        # token count, so reserving per chunk would leak the previous chunk's extra block.
        #
        # Keep this reserve separate from the prompt's block count, which bounds prefix matching,
        # names the last token-bearing block, and drives the Mamba boundary store.
        #
        # Gated on `enable_mtp_kv_cache`, not just on `num_speculative_tokens`: a head that
        # drafts without writing KV (per-depth, recurrent, multi-attention -- see
        # `should_enable_mtp_kv_cache`) has nothing to write past the prompt, and the ordinary
        # decode scheduler grants the block a step later as usual. Reserving there would pin one
        # extra block per boundary-adjacent prompt for the request's whole lifetime.
        speculative_reserve_blocks = 0
        if self.enable_mtp_kv_cache and (finished + prefill_chunk_length >= len(req.prompt_tokens)):
            last_block_offset = (finished + prefill_chunk_length - 1) % self.block_size_tokens
            if last_block_offset >= self.block_size_tokens - 1 - self.num_speculative_tokens:
                speculative_reserve_blocks = 1
        return speculative_reserve_blocks

    def _mtp_trim_prefix_match(
        self,
        req: DynamicInferenceRequest,
        matched_block_ids: List[int],
        already_allocated_blocks: int,
    ) -> Tuple[List[int], int, Optional[int]]:
        """Return the inheritable prefix and what was declined for MTP.

        Returns:
            (Tuple): the inheritable matched block ids; how many matched blocks were declined;
            and the first declined block's id when a per-block successor check declined it
            against a successor this request has, else None.
        """
        # MTP draft KV: give up matched blocks we cannot inherit correctly. A block's FINAL draft
        # slot consumes one token past the block, so it is not determined by the block's hash and
        # the block is ref-counted, meaning it cannot be corrected in place. Keep a block only
        # while the token its producer paired into that slot is the token we continue with;
        # truncate at the first disagreement, since everything after it is unreachable anyway.
        # This covers both the last matched block (whose successor is past the match, so the
        # producer's choice rarely agrees) and a branch point mid-chain, where an earlier block
        # was registered by a request that continued differently.
        #
        # A continuation chunk still holding a boundary carry takes no prefix SKIP (see
        # `_compute_prefix_match`): the carry is only consumable at `finished - 1`, and any skip
        # (block granular) would move past it. It may still INHERIT its matched blocks when they
        # extend the request's leading run of inherited blocks, since that run is exactly what
        # the draft commit pass keeps its writes out of. A match after a gap gives up the WHOLE
        # match, because the commit pass would write into those shared blocks.
        #
        # A request with a private suffix also declines later matches: it cannot inherit
        # descendants without owning their canonical ancestors. Trim the list rather than the
        # skip so the two stay consistent.
        backed_off_blocks = 0
        declined_block_id = None
        if self.enable_mtp_kv_cache and matched_block_ids:
            holds_carry = self.mtp_metadata.chunk_boundary_req_id == req.request_id
            if req.mtp_private_suffix_start is not None or (
                holds_carry and req.num_matched_prefix_blocks < already_allocated_blocks
            ):
                backed_off_blocks = len(matched_block_ids)
                matched_block_ids = []
            else:
                keep = len(matched_block_ids)
                for k, block_id in enumerate(matched_block_ids):
                    # Matching starts at `already_allocated_blocks`, so k is an offset into the
                    # match, not an absolute block index -- a continuation chunk's first matched
                    # block is not the prompt's block 0.
                    absolute_block = already_allocated_blocks + k
                    next_token_idx = (absolute_block + 1) * self.block_size_tokens
                    our_next = (
                        int(req.prompt_tokens[next_token_idx])
                        if next_token_idx < len(req.prompt_tokens)
                        else -1
                    )
                    producer_next = int(
                        self.kv_block_allocator.pc_state.block_mtp_next_token[block_id]
                    )
                    # -1 on either side means the slot holds no draft KV (the producer's
                    # successor had not arrived) or that we have no successor to match it
                    # against, so equality there is not agreement -- neither is inheritable.
                    if producer_next < 0 or producer_next != our_next:
                        keep = k
                        if our_next >= 0:
                            declined_block_id = block_id
                        break
                backed_off_blocks = len(matched_block_ids) - keep
                matched_block_ids = matched_block_ids[:keep]
        return matched_block_ids, backed_off_blocks, declined_block_id

    def _mtp_try_replace_declined_block(self, match) -> bool:
        """Take over a declined cached block whose draft slot this request can supersede.

        A request that declines a block recomputes it privately. Its copy cannot be registered
        while the producer's copy holds the hash, so without this it would keep its whole
        suffix private -- and every later turn of the same session, which extends this prompt,
        would decline the same block again and re-prefill everything after it. When the
        declined block is a cached leaf nobody holds (the usual case: the previous turn's last
        complete prompt block), evict it instead, so this request registers its own copy, whose
        final draft slot pairs with the token later turns continue with.

        Returns:
            (bool): True if the declined block was evicted and this request may register its
            recomputed copy and the rest of its prompt.
        """
        block_id = match.mtp_declined_block_id
        alloc = self.kv_block_allocator
        if (
            block_id is None
            or match.backed_off_blocks != 1
            or self.prefix_caching_eviction_policy != PrefixCachingEvictionPolicy.LRU
            or int(alloc.pc_state.block_ref_counts[block_id]) != 0
            or int(alloc.pc_state.block_child_count[block_id]) != 0
            or int(alloc.pc_state.block_hashes[block_id]) == -1
        ):
            return False
        victims = torch.tensor([block_id], dtype=torch.int32)
        hashes = alloc.pc_state.deregister_blocks(victims)
        alloc._push_to_pool(victims)
        alloc._notify_deregistered(victims, hashes)
        return True

    @property
    def _decode_kv_lookahead_tokens(self) -> int:
        """Tokens to reserve beyond the committed prefix for the next step.

        Verification writes D+1 tokens. With full acceptance, the following D draft
        forwards write through offset 2D-1 relative to the next main input. Reserve
        both before scheduling that main forward, so pausing precedes either write.
        """
        depth = self.num_speculative_tokens
        return max(depth + 1, 2 * depth if self.enable_mtp_kv_cache else 0)

    def _mtp_next_decode_block_counts(self, request_slice: slice) -> Tensor:
        """Blocks needed to cover verification and drafting after full acceptance."""
        committed_length = (
            self.request_kv_length_offsets[request_slice]
            + self.request_query_lengths[request_slice]
        )
        required = (
            committed_length + self._decode_kv_lookahead_tokens + self.block_size_tokens - 1
        ) // self.block_size_tokens
        return (required - self.request_kv_block_counts[request_slice]).clamp(min=0)

    def _allocate_mtp_decode_blocks(self, request_slice: slice) -> None:
        """Grant budgeted lookahead without advancing the main write pointer."""
        counts = self._next_decode_block_counts(request_slice)
        total = int(counts.sum().item())
        if total == 0:
            return
        block_ids = self.kv_block_allocator.allocate_memory_blocks(total)
        assert block_ids is not None and block_ids.numel() == total
        self._queue_kv_page_zeroing(block_ids)
        rows = torch.repeat_interleave(
            torch.arange(request_slice.start, request_slice.stop), counts
        )
        within = torch.arange(total) - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
        columns = self.request_kv_block_counts[rows] + within
        self.request_to_kv_block_ids[rows, columns] = block_ids
        self.request_kv_block_counts[request_slice] += counts

    def _mtp_map_next_decode_tokens(self, request_slice: slice) -> None:
        """Map main inputs by position, leaving draft-only blocks as spare capacity."""
        active_tokens = slice(0, self.active_token_count)
        rows = self.token_to_request_idx[active_tokens].long()
        columns = (self.token_to_pos_ids[active_tokens] // self.block_size_tokens).long()
        self.token_to_block_idx[active_tokens] = self.request_to_kv_block_ids[rows, columns]
        last_columns = (
            self.request_kv_length_offsets[request_slice]
            + self.request_query_lengths[request_slice]
            - 1
        ) // self.block_size_tokens
        request_rows = torch.arange(request_slice.start, request_slice.stop)
        self.request_last_kv_block_id[request_slice] = self.request_to_kv_block_ids[
            request_rows, last_columns.long()
        ]

    # ------------------------------------------------------------------
    # MTP draft-KV bookkeeping.
    #
    # The draft attention reuses this context's KV `memory_buffer` (slot `mtp_kv_layer_slot`)
    # and main's block table. Each draft depth is a decode-style forward: one token per active
    # request, written at its own draft position and attending over its own history
    # (write-then-attend). The draft forwards give attention no rotary embeddings: a head without
    # MLA runs without RoPE (`TextGenerationController` requires position_embedding_type='none'),
    # and MLA applies its own RoPE at the token positions the write maps publish, which are the
    # draft write positions.
    #
    # There is NO persistent per-request draft length. Depth 0's write position is DERIVED each
    # step as `base_position - 1` (roll-by-one). Because the main KV offsets it comes from are
    # already maintained through compaction, pause/resume and speculative rewind, the derived
    # position cannot desync -- and no separate draft rewind is needed, since `base_position`
    # advances by exactly 1 + accepted and rejected drafts are overwritten next step.
    #
    # The metadata is driven directly on the GPU, bypassing the coalesced CPU->GPU bookkeeping
    # transfer, so draft forwards never disturb the main step's Mamba/H2D state.
    # ------------------------------------------------------------------
    @contextlib.contextmanager
    def _mtp_forward_phase(self, preserve_step_bookkeeping: bool = False):
        """Scope one step's MTP forwards and undo their effects on the context on the way out.

        Every MTP forward republishes the active attention metadata, token counts and CUDA-graph
        flag, and leaves `forward_mode` set so KV append/read route to the draft plane. Log-prob
        computation runs after this scope and reads those fields expecting the MAIN forward's
        values, and a `forward_mode` left set would keep `is_decode_only` False and KV routing on
        the draft plane for the rest of the run. Both are undone on exit, including when a draft
        forward raises.

        Args:
            preserve_step_bookkeeping (bool): Also restore the step's attention bookkeeping: the
                GPU bookkeeping buffer and the MHA metadata bounds. MTP forwards stage their draft
                metadata in that shared buffer, which is only safe once the step's main forward
                has run. The EP dummy MTP forwards run before it (the async-scheduling primer and
                the idle-rank step), so they restore it.
        """
        saved = (
            self.active_attn_metadata,
            self.active_token_count,
            self.padded_active_token_count,
            self._using_cuda_graph_this_step,
        )
        # MTP forwards stage their own DSA sparse-attention plan when indexer keys are cached.
        dsa_metadata = self.dsa_metadata if getattr(self, "cache_dsa_indexer_keys", False) else None
        if preserve_step_bookkeeping:
            saved_bookkeeping = self.gpu_view._buf.clone()
            saved_dsa_plan = dsa_metadata.snapshot() if dsa_metadata is not None else None
            saved_mha_state = [
                (mha, mha.state_data, mha._max_seqlen_q, mha._max_seqlen_k)
                for mha in (
                    self.graph_attn_metadata["mha_metadata"],
                    self.non_graph_attn_metadata["mha_metadata"],
                )
            ]
        try:
            yield
        finally:
            self.mtp_metadata.end_forward()
            # In eager mode `forward()` assigns the hidden states straight to the context
            # attribute; release it so the tensor can be collected. Under block-scope CUDA graphs
            # the attribute is a pre-allocated buffer that must persist across replays.
            if self.inference_cuda_graph_scope != InferenceCudaGraphScope.block:
                self.mtp_decoder_hidden_states = None
            (
                self.active_attn_metadata,
                self.active_token_count,
                self.padded_active_token_count,
                self._using_cuda_graph_this_step,
            ) = saved
            if preserve_step_bookkeeping:
                self.gpu_view._buf.copy_(saved_bookkeeping)
                for mha, state_data, max_seqlen_q, max_seqlen_k in saved_mha_state:
                    mha.state_data = state_data
                    mha._max_seqlen_q = max_seqlen_q
                    mha._max_seqlen_k = max_seqlen_k
                if saved_dsa_plan is not None:
                    dsa_metadata.restore(saved_dsa_plan)

    def _mtp_activate_attn_metadata(
        self,
        graphed: bool,
        padded_request_count: int,
        max_seqlen_q: int,
        max_seqlen_k: int,
        token_count: int,
        padded_token_count: int,
    ) -> MHAMetadata:
        """Publish the attention metadata for one MTP forward and return the active MHA object.

        The buffer writes above target the fixed-address `gpu_view` buffers that the append/attend
        kernels read; those buffers are shared by the graphed and non-graphed MHA metadata objects,
        so a captured MTP graph replays correctly against whatever positions were just written.
        Only the metadata object selected here, the sequence-length bounds, and the token counts
        vary per step.
        """
        attn_metadata = self.graph_attn_metadata if graphed else self.non_graph_attn_metadata
        mha = attn_metadata["mha_metadata"]
        mha.set_state_data(
            padded_active_request_count=padded_request_count,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
        )
        self.active_attn_metadata = attn_metadata
        self.active_token_count = token_count
        self.padded_active_token_count = padded_token_count
        self._using_cuda_graph_this_step = graphed
        return mha

    def _mtp_begin_decode(
        self,
        active_request_count: int,
        padded_count: int,
        start_positions: Tensor,
        graphed: bool = False,
    ) -> None:
        """Enter MTP-forward mode.

        `start_positions[r] == base_position[r] - 1` is the MTP write position for depth 0 of
        request r (derived from the main KV offsets by the caller), advanced by one per depth.

        `graphed` mirrors the main decode step's CUDA-graph decision (the caller passes it from the
        EP-synced `_mtp_resolved_padded_count`, NOT the live `_using_cuda_graph_this_step` which the
        commit pass has already clobbered). When True, `_mtp_setup_decode_step` routes to the graph
        attention metadata so the captured KV-aware MTP graph is replayed.
        """
        assert self.enable_mtp_kv_cache
        active_slice = slice(self.paused_request_count, self.total_request_count)
        # Rewind retains MTP lookahead blocks, so the live table owns every draft write.
        # Reading the live row also follows compaction and sync/async scheduler transitions.
        self.mtp_metadata.begin_decode(
            active_request_count=active_request_count,
            padded_count=padded_count,
            start_positions=start_positions,
            block_table_src=self.request_to_kv_block_ids[active_slice],
            graphed=graphed,
        )

    def _mtp_setup_decode_step(self) -> None:
        """Populate token write maps + MHA read metadata for one MTP draft depth."""
        mtp = self.mtp_metadata
        n = mtp.active_request_count
        padded = mtp.padded_count

        # Token write maps (one token per active request at its MTP write position P_r, padded
        # rows sent to the dummy block) and MHA read metadata (query_length=1 per request,
        # kv_length = P_r + 1, write-then-attend), in one sync-free launch.
        kv_len = mtp.write_draft_step_metadata(self.gpu_view)

        # Outside the eager max below, the graph reads `gpu_view` alone, whose addresses are
        # fixed, so replaying against them is graph-safe.
        if mtp.graphed:
            # Graphed: route to the graph metadata and use the FIXED capture-time sequence-length
            # bound (baked into the flash-attn kernel launch at capture) rather than a per-step
            # `.item()` sync. `kv_len = position + 1 <= max_sequence_length`, so `max_seqlen` is a
            # safe upper bound; the actual per-request lengths come from the GPU cu_kv tensors.
            max_seqlen_k = self.graph_attn_metadata["mha_metadata"].max_seqlen
        else:
            # Eager: tight per-step max via a GPU->CPU sync, non-graph metadata, graphs disabled.
            max_seqlen_k = int(kv_len.max().item()) if n > 0 else 1
        mha = self._mtp_activate_attn_metadata(
            graphed=mtp.graphed,
            padded_request_count=padded,
            max_seqlen_q=1,
            max_seqlen_k=max_seqlen_k,
            token_count=n,
            padded_token_count=padded,
        )
        if getattr(self, "cache_dsa_indexer_keys", False):
            # One query row per request, reading its first `position + 1` keys.
            self.dsa_metadata.stage_decode_rows(
                row_requests=mtp.row_ids[:n],
                row_lengths=kv_len,
                padded_rows=padded,
                padded_requests=padded,
                block_table=mha.state_data["block_table"],
                dummy_block=self.kv_block_allocator.dummy_block_idx,
            )

    def _mtp_setup_commit_graphed(
        self,
        active_request_count: int,
        padded_count: int,
        accepted_counts: Optional[Tensor] = None,
        base_positions: Optional[Tensor] = None,
        block_table_src: Optional[Tensor] = None,
    ) -> None:
        """Publish the metadata for a CUDA-graphed (fixed-shape) commit pass.

        Every request contributes `num_speculative_tokens` rows, so the forward's shape depends
        only on `padded_count` and one graph per request count serves every step. With no
        `accepted_counts` (CUDA-graph capture and EP dummy forwards), every row writes the dummy
        block and attends over the dummy block's first `num_speculative_tokens` positions.

        Args:
            active_request_count (int): Decode requests whose accepted drafts are refreshed.
            padded_count (int): Request slots the forward launches over.
            accepted_counts (Optional[Tensor]): [>=active_request_count] accepted drafts.
            base_positions (Optional[Tensor]): [>=active_request_count] position of each
                request's next draft, one past its last committed token.
            block_table_src (Optional[Tensor]): [>=active_request_count, max_kv_block_count]
                block ids per request.
        """
        assert self.enable_mtp_kv_cache
        mtp = self.mtp_metadata
        num_slots = self.num_speculative_tokens
        if accepted_counts is None:
            accepted_counts = mtp.capture_accepted_counts
            base_positions = mtp.capture_base_positions
            block_table_src = None
            active_request_count = padded_count
        mtp.begin_commit_graphed(active_request_count, padded_count, block_table_src)
        mtp.write_commit_step_metadata(
            self.gpu_view, accepted_counts, base_positions, num_slots=num_slots
        )
        # Fixed capture-time KV bound, as in the graphed draft loop: kv_length = start + slots
        # never exceeds the draft loop's own last kv_length.
        mha = self._mtp_activate_attn_metadata(
            graphed=True,
            padded_request_count=padded_count,
            max_seqlen_q=num_slots,
            max_seqlen_k=self.graph_attn_metadata["mha_metadata"].max_seqlen,
            token_count=active_request_count * num_slots,
            padded_token_count=padded_count * num_slots,
        )
        if getattr(self, "cache_dsa_indexer_keys", False):
            # `num_slots` causal rows per real request: row j of a request with `kv` keys reads
            # its first `kv - num_slots + j + 1`, as the MHA kernel's bottom-right causal mask
            # does. Padding requests' rows read none.
            kv_lengths = self.gpu_view.mha_kv_seq_lengths[:active_request_count]
            slot = torch.arange(num_slots, device=kv_lengths.device, dtype=kv_lengths.dtype)
            self.dsa_metadata.stage_decode_rows(
                row_requests=mtp.row_ids[:active_request_count].repeat_interleave(num_slots),
                row_lengths=(kv_lengths[:, None] - num_slots + 1 + slot).clamp_(min=0).flatten(),
                padded_rows=padded_count * num_slots,
                padded_requests=padded_count,
                block_table=mha.state_data["block_table"],
                dummy_block=self.kv_block_allocator.dummy_block_idx,
            )

    def _mtp_setup_prefill_step(
        self,
        append_counts: Tensor,
        block_table_prefill: Tensor,
        padded_token_count: Optional[int] = None,
        padded_request_count: Optional[int] = None,
        request_start_positions: Optional[Tensor] = None,
        total: Optional[int] = None,
    ) -> None:
        """Populate token write maps + MHA metadata for a varlen roll-by-one MTP write forward.

        Each request writes `append_counts[r]` consecutive positions starting at
        `request_start_positions[r]`, or at 0 when that is None (a fresh prompt seed).

        `append_counts`/`block_table_prefill` are GPU tensors for the P requests in active-slice
        order. `total` is `append_counts.sum()`; pass it when the caller already has it, to skip
        a redundant device sync.
        """
        assert self.enable_mtp_kv_cache
        gv = self.gpu_view
        device = gv.token_to_block_idx.device
        num_prefill = append_counts.numel()
        if total is None:
            total = int(append_counts.sum().item())
        padded_total = total if padded_token_count is None else padded_token_count
        padded_p = num_prefill if padded_request_count is None else padded_request_count

        # Per-token request row and within-request index (0..count-1); then shift each request's
        # write positions by its start offset (0 for prompt seed; committed offset for refresh).
        # `output_size` is known on the host, so pass it and skip repeat_interleave's own sync.
        rows = torch.repeat_interleave(
            torch.arange(num_prefill, device=device), append_counts, output_size=total
        )
        seg_start = torch.cumsum(append_counts, 0) - append_counts
        positions = torch.arange(total, device=device) - seg_start[rows]
        if request_start_positions is not None:
            positions = positions + request_start_positions.to(device)[rows]

        # Keep writes out of blocks this request inherited. The two spans overlap whenever the
        # prefix skip covers fewer tokens than the matched blocks span -- a short chunk, a
        # non-block-aligned resume, a short Mamba match, or memory-only mode.
        active_slice = slice(self.paused_request_count, self.total_request_count)
        inherited = (
            self.mtp_metadata.request_matched_prefix_blocks[active_slice][
                : block_table_prefill.shape[0]
            ]
            .to(block_table_prefill.device, non_blocking=True)
            .to(torch.long)
        )
        self.mtp_metadata.write_token_maps(
            gpu_view=gv,
            rows=rows,
            positions=positions,
            block_table=block_table_prefill,
            padded_token_count=padded_total,
            inherited_blocks=inherited,
        )

        # MHA metadata: fresh causal prefill, so per-request kv_length == query_length and one
        # staged length buffer serves as both. `stage_prefill_lengths` also absorbs the padded
        # query rows, either into a trailing pad request or into the last real request.
        seq_lengths = self.mtp_metadata.stage_prefill_lengths(
            append_counts=append_counts, pad_tokens=padded_total - total
        )
        p = seq_lengths.numel()
        padded_p = max(padded_p, p)

        self.mtp_metadata.write_mha_metadata(
            gpu_view=gv,
            query_lengths=seq_lengths,
            kv_lengths=seq_lengths,
            block_table=block_table_prefill,
            padded_request_count=padded_p,
        )

        # Read the bound back off `seq_lengths` rather than off `append_counts`: either branch
        # above may have introduced a run longer than any single `append_counts` entry.
        max_seqlen = int(seq_lengths.max().item()) if p > 0 else 1
        # Never publish max_seqlen_q == 1 for this varlen pass: FlashAttention-2 would read it as
        # one query token per sequence and, under GQA, reshape q assuming total_q == num_seqs,
        # which requests contributing zero rows break. Raising the bound is safe.
        mha = self._mtp_activate_attn_metadata(
            graphed=False,
            padded_request_count=padded_p,
            max_seqlen_q=max(2, max_seqlen),
            max_seqlen_k=max_seqlen,
            token_count=total,
            padded_token_count=padded_total,
        )
        if getattr(self, "cache_dsa_indexer_keys", False):
            # Eager varlen pass whose lengths the host already waited for above: plan it on the
            # CPU like a prefill step, over the same block-table rows as the MHA metadata.
            lengths = seq_lengths.tolist()
            self.dsa_metadata.update(
                lengths,
                lengths,
                padded_tokens=padded_total,
                padded_requests=padded_p,
                decode_only=False,
            )
            # Padding requests' and unused blocks are -1 here; point them at the dummy block.
            self.dsa_metadata.transfer(
                mha.state_data["block_table"],
                non_blocking=False,
                dummy_block=self.kv_block_allocator.dummy_block_idx,
            )
        # COMMIT rather than DRAFT: per-request query lengths differ here, so the attention must
        # take the varlen path. On a pure-decode step `num_prefill_requests == 0` would otherwise
        # make `is_decode_only()` True and route to the decode kernel, whose uniform
        # `q.reshape(num_requests, tokens_per_request, ...)` cannot express ragged input.
        self.mtp_metadata.forward_mode = MTPForwardMode.COMMIT
