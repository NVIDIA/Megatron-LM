# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-style two-pass text decoder using native token-level sparse MLA."""

import copy
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from types import SimpleNamespace

import torch.distributed as dist

from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.layers.utils import Symbols
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAttention,
    dsa_nonreentrant_checkpoint_scope,
)
from megatron.core.transformer.forward_replay import in_forward_replay, routing_tape_active
from megatron.core.transformer.loop.flops import native_dsa_forward_work
from megatron.core.transformer.loop.glm_ring_stack import GLMRingStack
from megatron.core.transformer.loop.live_recompute import dp_ranges

_INDEX_SHARE = ContextVar("glm_loop_dsa_index_share", default=None)


class GLMLoopDSAttention(DSAttention):
    """Number decoder blocks (D + FFN) and start each section with its own selector."""

    def __init__(self, config, submodules, layer_number, **kwargs):
        if layer_number % 2 != 1:
            raise ValueError("Expected native DSA in the first sublayer of each decoder block")
        ordinal = (layer_number + 1) // 2
        first_core = 1 + config.loop_prelude_sublayers // 2
        first_coda = 1 + (config.num_layers - config.loop_coda_sublayers) // 2
        config = copy.copy(config)
        if ordinal >= first_coda:
            config.dsa_indexer_skip_topk_offset = first_coda
        elif ordinal >= first_core:
            config.dsa_indexer_skip_topk_offset = first_core
        super().__init__(config, submodules, layer_number=ordinal, **kwargs)

    def _get_index_share_carrier(self, packed_seq_params, attention_mask):
        carrier = _INDEX_SHARE.get()
        if carrier is None:
            raise RuntimeError("A GLM loop DSA layer needs its microbatch's index-sharing scope")
        return carrier

    def _get_nonpacked_cp_layout_cache(self):
        carrier = _INDEX_SHARE.get()
        return None if carrier is None else carrier.cp_layout


class GLMDSALoopStack(GLMRingStack):
    """Use one cross-layer index holder per microbatch and pass, including block replay."""

    def __init__(self, config, **kwargs):
        if config.experimental_attention_variant != "dsa" or not config.multi_latent_attention:
            raise ValueError("GLM loop requires native DSA over absorbed MLA")
        splits = config.loop_prelude_sublayers, config.loop_coda_sublayers
        if any(n is None or n % 2 for n in splits):
            raise ValueError("GLM loop splits must be specified in complete DSA/FFN pairs")
        super().__init__(config, **kwargs)
        if (
            getattr(config, "loop_ring_mtp_split_depth", 0)
            and self.loop_ring is not None
            and self.loop_ring.role == "prelude"
            and dist.is_initialized()
        ):
            # The first decoder is built before PP0 synchronizes its token embedding
            # with the MTP stages, which may only reach that collective in their coda.
            from megatron.core.transformer.loop.ring_selector_p2p import initialize_ring_pairs

            initialize_ring_pairs(self.pg_collection.pp)
        pattern = self.layer_type_list
        offset = self.pp_layer_offset
        for i, symbol in enumerate(pattern, offset):
            allowed = (Symbols.DS_ATTENTION,) if i % 2 == 0 else (Symbols.MOE, Symbols.MLP)
            if symbol not in allowed:
                raise ValueError(
                    "GLM loop requires alternating DSA and dense or expert FFN sublayers"
                )
        if self.loop_ring is not None and "layernorm" in (
            getattr(config, "loop_ring_live_recompute_modules", None) or ()
        ):
            self._prepare_live_norms()

    def _prepare_live_norms(self):
        """Prepare quantized consumers only on physical layers with retained visits.

        TE must save a reference to the original norm output for a discarded-output
        checkpoint. The actual norm checkpoint is selected independently on each lap.
        """
        laps = {"prelude": (0,), "core": (1, 2), "coda": (3,)}[self.loop_ring.role]
        indices = {
            i
            for lap in laps
            for start, end, replay in self._ring_decoder_ranges(lap, True)
            if not replay
            for i in range(start, end)
        }
        for i in sorted(indices):
            layer = self.layers[i]
            attention = self.layer_type_list[i] == Symbols.DS_ATTENTION
            if attention and not layer.mhc_checkpoint_input_layernorm:
                raise ValueError("Live DSA requires a materialized input norm")
            if not attention and not (
                layer.is_moe_layer and layer.mhc_checkpoint_pre_mlp_layernorm
            ):
                raise ValueError("Live FFN requires a materialized pre-MoE norm")
            if layer.config.fp8 or layer.config.fp4:
                if attention:
                    layer.self_attention.set_for_recompute_input_layernorm()
                else:
                    layer.mlp.set_for_recompute_pre_mlp_layernorm()

    @contextmanager
    def layer_prewarm_context(self, chunk_carriers):
        """Share the standalone prewarm sample's indices only within this physical chunk."""
        if "glm_index_holder" not in chunk_carriers:
            chunk_carriers["glm_index_holder"] = SimpleNamespace(cp_layout={})
        token = _INDEX_SHARE.set(chunk_carriers["glm_index_holder"])
        link = None
        try:
            if (
                getattr(self.config, "loop_ring_mtp_split_depth", 0)
                and self.loop_ring is not None
                and self.loop_ring.role in ("core", "coda")
            ):
                from megatron.core.transformer.loop.ring_selector_p2p import prewarm_selector_link

                if "glm_selector_link" not in chunk_carriers:
                    chunk_carriers["glm_selector_link"] = prewarm_selector_link(self)
                link = chunk_carriers["glm_selector_link"]
            with link.bind() if link is not None else nullcontext():
                yield
        finally:
            if link is not None:
                link.finish_send()
            _INDEX_SHARE.reset(token)

    def _run_range(self, x, start, end, ctx, label):
        # The block checkpoint closures hold ctx and the original pass label. A
        # different microbatch or a second core visit must never replace their indices.
        if ctx.forward_adapter_context is None:
            ctx.forward_adapter_context = {}
        holders = ctx.forward_adapter_context
        if label not in holders:
            # All layers and replays see the same fixed SBHD shard geometry. Sparse
            # selections still have a separate holder per pass and sample.
            holders[label] = SimpleNamespace(cp_layout=holders.setdefault("sbhd_cp_layout", {}))
        carrier = holders[label]
        checkpoint = nullcontext()
        if self.config.dsa_indexer_reuse_checkpoint_topk and routing_tape_active():
            # A pass may have several disjoint block checkpoints, replayed in reverse order.
            # The holder is specific to this physical stack, sample and logical visit.
            owners = vars(carrier).setdefault("checkpoint_owners", {})
            key = (start, end)
            if not in_forward_replay():
                owners[key] = object()
            checkpoint = dsa_nonreentrant_checkpoint_scope(owners[key], replay=in_forward_replay())
        token = _INDEX_SHARE.set(carrier)
        try:
            with checkpoint:
                return super()._run_range(x, start, end, ctx, label)
        finally:
            _INDEX_SHARE.reset(token)

    def _validate_cross_loop_attention_targets(self):
        roles = self.loop_ring.local if self.loop_ring is not None else self.loop_roles
        return {
            index: (1, self.layers[index].self_attention.core_attention.indexer is not None)
            for index in range(roles.core_start, roles.core_end)
            if self.layer_type_list[index] == Symbols.DS_ATTENTION
        }

    def _compress_ratio(self, symbol, index):
        # All native attention layers use one KV entry per token.
        return None

    def _ring_body_work(self, body, start, end, tokens, sequence, replay, sparse_pass):
        """Split retained Q work out of the body without changing useful FLOPs."""
        reuse_first = sparse_pass is not None and not sparse_pass.is_source
        if not replay and "mla_up_proj" in (
            getattr(self.config, "loop_ring_live_recompute_modules", None) or ()
        ):
            # The absorbed Q checkpoint contains Q up and K-weight absorption.
            # native_dsa_forward_work excludes pointwise RoPE and norm kernels.
            for i in range(start, end):
                symbol, c, _ = self._loop_flop_rows[i]
                if symbol == Symbols.DS_ATTENTION:
                    q = (
                        2
                        * tokens
                        * c.num_attention_heads
                        * (
                            c.q_lora_rank * (c.qk_head_dim + c.qk_pos_emb_head_dim)
                            + c.qk_head_dim * c.kv_lora_rank
                        )
                    )
                    body -= q
                    yield q, 2, True
        yield from self._dsa_body_terms(body, start, end, tokens, sequence, replay, reuse_first)

    def _dsa_body_terms(self, body, start, end, tokens, sequence, replay, reuse_first):
        selectors = list(self._selector_terms(start, end, tokens, sequence, replay, reuse_first))
        yield body - sum(work for work, _, _ in selectors), 2, replay
        yield from selectors

    def _selector_terms(self, start, end, tokens, sequence, replay, reuse_first):
        if not reuse_first:
            for i in range(start, end):
                symbol, config, _ = self._loop_flop_rows[i]
                if (
                    symbol != Symbols.DS_ATTENTION
                    or self.layers[i].self_attention.core_attention.indexer is None
                ):
                    continue
                _, select = native_dsa_forward_work(
                    config, tokens, self._ring_global_sequence(sequence)
                )
                train = bool(config.dsa_indexer_loss_coeff)
                compute_replay = replay and not config.dsa_indexer_reuse_checkpoint_topk
                if replay and config.dsa_indexer_reuse_checkpoint_topk and train:
                    # The KL still projects the BF16 Q/K/weights in replay, but reads the
                    # original dense selection and sparse-loss log probabilities.
                    dim, heads = config.dsa_indexer_head_dim, config.dsa_indexer_n_heads
                    projection = (
                        2
                        * tokens
                        * (config.q_lora_rank * heads * dim + config.hidden_size * (dim + heads))
                    )
                    yield projection, 2, True
                    select -= projection
                yield select, 2 if train else 0, compute_replay

    def _record_range(
        self,
        start,
        end,
        tokens,
        squared_lengths,
        sequence,
        *,
        backward=True,
        recompute=False,
        extra=0,
        arbitrary_mask=False,
        cross_loop_pass=None,
    ):
        reuse = cross_loop_pass is not None and not cross_loop_pass.is_source
        retained = getattr(self.config, "loop_dp_live_tail_blocks", None) is not None
        if retained:
            lap = (
                cross_loop_pass.step + 1
                if cross_loop_pass is not None
                else (0 if start == 0 else 3)
            )
            ranges = dp_ranges(self.config, lap, start, end)
        else:
            ranges = ((start, end, recompute),)
        for first, last, whole in ranges:
            body = self.range_forward_flops(
                first,
                last,
                tokens,
                squared_lengths,
                sequence,
                arbitrary_mask=arbitrary_mask,
                cross_loop_pass=cross_loop_pass,
            )
            if retained and not whole:
                # Count just the query up projection and K-weight absorption.
                # As in native_dsa_forward_work, pointwise norms and RoPE are omitted.
                for i in range(first, last, 2):
                    _, c, _ = self._loop_flop_rows[i]
                    q = (
                        2
                        * tokens
                        * c.num_attention_heads
                        * (
                            c.q_lora_rank * (c.qk_head_dim + c.qk_pos_emb_head_dim)
                            + c.qk_head_dim * c.kv_lora_rank
                        )
                    )
                    body -= q
                    self._add_work(q, backward=backward, recompute=True)
            for value, factor, replay in self._dsa_body_terms(
                body, first, last, tokens, sequence, whole, reuse
            ):
                self._add_work(value, backward=backward, backward_factor=factor, recompute=replay)
        # Under full/uniform the residual gate lives outside the sublayer groups.
        separate = (
            self.config.recompute_granularity == "full" or self.config.loop_recompute_ring_gates
        )
        gate_replay = self.config.loop_recompute_ring_gates if separate else recompute
        self._add_work(extra, backward=backward, recompute=gate_replay)

    def _layer_forward_flops(
        self, index, tokens, squared_lengths, sequence, arbitrary_mask, cross_loop_pass=None
    ):
        symbol, config, _ = self._loop_flop_rows[index]
        if symbol != Symbols.DS_ATTENTION:
            return super()._layer_forward_flops(
                index, tokens, squared_lengths, sequence, arbitrary_mask
            )
        recurrent_read = cross_loop_pass is not None and not cross_loop_pass.is_source
        has_indexer = self.layers[index].self_attention.core_attention.indexer is not None
        attention, indexer = native_dsa_forward_work(
            config,
            tokens,
            self._ring_global_sequence(sequence),
            select=has_indexer and not recurrent_read,
            window=config.loop_sparse_kv_window_size if recurrent_read else 0,
        )
        return attention + indexer


def loop_hybrid_glm_dsa_stack_spec(config):
    """Keep the ordinary absorbed-MLA/TE training spec and specialize index selection."""
    submodules = hybrid_stack_spec.submodules
    layer = submodules.dsa_layer
    attention = layer.submodules.self_attention
    core = replace(attention.submodules.core_attention, module=GLMLoopDSAttention)
    attention = replace(attention, submodules=replace(attention.submodules, core_attention=core))
    layer = replace(layer, submodules=replace(layer.submodules, self_attention=attention))
    module = GLMDSALoopStack
    if getattr(config, "loop_schedule", None) == "contiguous":
        from megatron.core.transformer.loop.glm_contiguous_stack import GLMContiguousStack

        module = GLMContiguousStack
    return replace(
        hybrid_stack_spec,
        module=module,
        # Repeated MTP has its own native layer numbers, index carrier, and latent-KV scope.
        submodules=replace(submodules, dsa_layer=layer, mtp_stack_submodules=submodules),
    )
