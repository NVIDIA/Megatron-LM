# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The DeepSeek-V4.1 layer loop: explicit state through recomputation and pipeline stages."""

import math
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import Any

from torch import Tensor

from megatron.bridge.models.deepseek.deepseek_v41.modeling.layers import V41OutputNorm
from megatron.bridge.models.deepseek.deepseek_v41.modeling.layout import (
    ContextParallelLink,
    DocumentLayout,
)
from megatron.bridge.models.deepseek.deepseek_v41.modeling.sparse_attention import recomputes
from megatron.bridge.models.deepseek.deepseek_v41.modeling.state import (
    V41State,
    initial_state,
    pack_boundary,
    unpack_boundary,
)
from megatron.core.activation_policy.recompute.checkpointing import precision_aware_checkpoint
from megatron.core.activation_policy.recompute.residual_recompute import (
    ResidualStreamRecomputeContext,
    build_residual_stream_recompute_plan,
)
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_layer_specs import (
    hybrid_stack_spec as default_hybrid_stack_spec,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.utils import WrappedTensor, make_viewless_tensor


class DeepSeekV41Stack(HybridStack):
    """Core's hybrid stack with a layer loop that threads the DeepSeek-V4.1 state explicitly.

    Core builds the layers, splits them over pipeline stages and checkpoints their parameters.
    This class runs them. A layer here reads what earlier layers computed (collapse weights,
    compressed keys/values, selections, token IDs), so the loop passes that state from layer to
    layer as a tuple of tensors instead of keeping it on modules:

    * full activation recomputation saves the tuple with the residual streams and replays the
      layers from it;
    * selective recomputation of ``mhc`` groups the layers into blocks that keep only the
      residual streams they end with;
    * a stage that is not the last one packs the tuple into the tensor it sends on, and the next
      stage unpacks it (see :mod:`.state`).

    With context parallelism every rank runs the loop on its contiguous slice of the sequence;
    the layers fetch what they read from other ranks through the layout (see :mod:`.layout`).
    """

    def _document_layout(
        self, hidden_states: Tensor, packed_seq_params: PackedSeqParams | None
    ) -> DocumentLayout:
        """Lay this rank's tokens out as document rows, with the halo the layers read."""
        config = self.config
        group = self.cp_group
        link = None
        if group is not None and group.size() > 1:
            runtime = packed_seq_params.local_cp_size if packed_seq_params is not None else None
            if runtime not in (None, group.size()):
                raise NotImplementedError(
                    "DeepSeek-V4.1 context parallelism is static; a microbatch cannot change "
                    "the context-parallel size."
                )
            # One link for every forward pass: a step captured in a CUDA graph sends its
            # messages through buffers that the link keeps.
            link = getattr(self, "_context_parallel_link", None)
            if link is None or link.group is not group:
                captured = getattr(config, "cuda_graph_impl", "none") == "full_iteration"
                link = self._context_parallel_link = ContextParallelLink(
                    group, keep_buffers=captured
                )
        ngram = config.engram_max_ngram_size if config.engram_layers else 1
        alignment = math.lcm(*(r for r in config.csa_compress_ratios if r))
        graph_alignment = None
        if config.cuda_graph_impl == "full_iteration" and packed_seq_params is not None:
            graph_alignment = alignment
            source = config.csa2_candidate_source_layer
            if source is not None:
                block = config.csa_compress_ratios[source] * config.csa2_candidate_block_size
                graph_alignment = math.lcm(alignment, block)
        return DocumentLayout(
            hidden_states,
            packed_seq_params,
            link=link,
            reach=max(config.csa_window_size, ngram) - 1,
            alignment=alignment,
            graph_alignment=graph_alignment,
        )

    def _token_ids_needed_from(self, layer_index: int) -> bool:
        """Whether a layer at or after the zero-based physical ``layer_index`` hashes tokens."""
        return any(layer >= layer_index for layer in self.config.engram_layers or [])

    def _run_layers(
        self,
        start: int,
        end: int,
        streams: Tensor,
        *state: Tensor,
        layout: DocumentLayout,
        packed_seq_params: PackedSeqParams | None,
        padding_mask: Tensor | None,
        plan: Sequence[ResidualStreamRecomputeContext | None] | None = None,
    ) -> tuple[Tensor, ...]:
        current = V41State(*state)
        for index in range(start, end):
            recompute = plan[index] if plan is not None else None
            layer = self.layers[index]
            # FP8 training quantizes the GEMMs of the layers that the config does not keep
            # in BF16; elsewhere this is no context at all.
            with get_fp8_context(self.config, layer.layer_number - 1):
                streams, current = layer(
                    streams,
                    current,
                    layout,
                    packed_seq_params=packed_seq_params,
                    padding_mask=padding_mask,
                    recompute=recompute,
                )
            if recompute is not None:
                # At the end of a block this releases what the block's sublayers checkpointed.
                recompute.finalize(streams)
        return (streams, *current)

    def forward(
        self,
        hidden_states: Tensor | WrappedTensor | None,
        attention_mask: Tensor | None = None,
        inference_context: Any = None,
        rotary_pos_emb: Any = None,
        *,
        inference_params: Any = None,
        packed_seq_params: PackedSeqParams | None = None,
        padding_mask: Tensor | None = None,
        input_ids: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Run this stage's layers.

        The attention is causal within each document: a batch row, or with packed (``thd``)
        inputs each span of ``packed_seq_params``. ``attention_mask`` is not consulted.

        Args:
            hidden_states: ``[sequence, batch, hidden]`` token embeddings on the first stage;
                ignored on later stages, which read the tensor of the previous stage.
            attention_mask: Unused.
            inference_context: Must be None; cached inference is not supported.
            rotary_pos_emb: Unused; the attention applies its own rotary embedding.
            inference_params: Deprecated alias of ``inference_context``; must be None.
            packed_seq_params: Layout of packed documents.
            padding_mask: Forwarded to the MoE layers.
            input_ids: ``[batch, sequence]`` token IDs; the first stage needs them when the
                model has Engram layers.
            **kwargs: Layout arguments of Core's stack that this stack does not use.

        Returns:
            On the last stage the ``[sequence, batch, hidden]`` normalized hidden states,
            otherwise the packed tensor for the next stage.
        """
        del attention_mask, rotary_pos_emb, kwargs
        if inference_context is not None or inference_params is not None:
            raise NotImplementedError("DeepSeek-V4.1 does not support cached inference.")
        if not self.pre_process:
            hidden_states = self.input_tensor
        if isinstance(hidden_states, WrappedTensor):
            hidden_states = hidden_states.unwrap()
        if hidden_states is None:
            raise ValueError("The DeepSeek-V4.1 stack needs an input activation.")

        config = self.config
        streams_count = config.mhc_num_residual_streams
        layout = self._document_layout(hidden_states, packed_seq_params)
        packing = dict(
            candidate_block_size=max(config.csa2_candidate_block_size, 1),
            candidate_capacity=config.csa2_candidate_topk_blocks,
        )
        first_layer = self._v41_layer_offset
        if first_layer == 0:
            needs_ids = self._token_ids_needed_from(0)
            if needs_ids and input_ids is None:
                raise ValueError("DeepSeek-V4.1 Engram layers need the token IDs of the batch.")
            # Every residual stream starts as a copy of the token embedding.
            streams = hidden_states.repeat(1, 1, streams_count)
            state = initial_state(
                streams,
                layout,
                streams_count,
                config.v_head_dim,
                config.dsa_indexer_head_dim,
                input_ids if needs_ids else None,
            )
        else:
            streams, state = unpack_boundary(
                hidden_states,
                layout,
                stream_width=streams_count * config.hidden_size,
                num_streams=streams_count,
                head_dim=config.v_head_dim,
                index_head_dim=config.dsa_indexer_head_dim,
                **packing,
            )
        streams = make_viewless_tensor(
            inp=streams, requires_grad=streams.requires_grad, keep_graph=True
        )

        full = self.training and config.recompute_granularity == "full"
        if full and config.recompute_method not in ("uniform", "block"):
            raise ValueError("DeepSeek-V4.1 full recompute needs the uniform or block method.")
        chunk = config.recompute_num_layers if full else len(self.layers)
        if full and (not chunk or chunk < 1):
            raise ValueError("recompute_num_layers must be positive.")
        plan = None
        if self.training and recomputes(config, "mhc") and streams.requires_grad:
            # Blocks of mhc_recompute_layer_num layers keep the streams they end with; the
            # streams and collapsed inputs inside a block are recomputed in backward.
            plan = build_residual_stream_recompute_plan(
                num_layers=len(self.layers), block_size=config.mhc_recompute_layer_num
            )
        run = partial(
            self._run_layers,
            layout=layout,
            packed_seq_params=packed_seq_params,
            padding_mask=padding_mask,
            plan=plan,
        )
        start = 0
        while start < len(self.layers):
            # "uniform" recomputes every chunk; "block" only the first recompute_num_layers.
            end = min(start + chunk, len(self.layers)) if full else len(self.layers)
            recompute = full and (config.recompute_method == "uniform" or start == 0)
            if recompute and streams.requires_grad:
                # FP8 has to replay through Transformer Engine's checkpoint.
                streams, *fields = precision_aware_checkpoint(
                    partial(run, start, end), config, self.tp_group, streams, *state
                )
            else:
                if full and not recompute:
                    end = len(self.layers)
                streams, *fields = run(start, end, streams, *state)
            state = V41State(*fields)
            start = end

        if state.indexer_loss.requires_grad:
            # The indexer objective rides on the activations: identity in forward, and in
            # backward it starts the loss's own gradient with the scale of the main loss.
            # Log the mean per real token. Backward still needs the local sum; the
            # training schedule scales it once across all microbatches and CP ranks.
            logged = state.indexer_loss.detach()
            if config.calculate_per_token_loss:
                if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
                    tokens = packed_seq_params.cu_seqlens_q[-1].clamp_min(1)
                else:
                    tokens = streams.size(0) * streams.size(1) * config.context_parallel_size
                logged = logged / tokens
            DSAIndexerLossLoggingHelper.save_loss_to_tracker(
                logged,
                first_layer + len(self.layers),
                config.num_layers,
                reduce_group=self.cp_group if config.calculate_per_token_loss else None,
            )
            # One element, the shape of the loss scale that the schedule publishes.
            streams = DSAIndexerLossAutoScaler.apply(streams, state.indexer_loss.reshape(1))
        if not self.post_process:
            next_layer = first_layer + len(self.layers)
            if not self._token_ids_needed_from(next_layer):
                state = state._replace(token_ids=state.token_ids[:, :0])
            packed = pack_boundary(streams, state, layout, **packing)
            return make_viewless_tensor(
                inp=packed, requires_grad=packed.requires_grad, keep_graph=True
            )
        hidden_states = self.final_norm(streams, state.pre_mix)
        return make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )

    @property
    def _v41_layer_offset(self) -> int:
        """Zero-based physical index of this stage's first layer."""
        if len(self.layers):
            return self.layers[0].layer_number - 1
        raise ValueError("A DeepSeek-V4.1 pipeline stage must hold at least one block.")


def get_deepseek_v41_hybrid_stack_spec() -> ModuleSpec:
    """Core's hybrid stack spec with the DeepSeek-V4.1 layer loop and output norm."""
    return replace(
        default_hybrid_stack_spec,
        module=DeepSeekV41Stack,
        submodules=replace(default_hybrid_stack_spec.submodules, final_norm=V41OutputNorm),
    )
