# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Build combined-1F1B callables for transformer layers and MTP depths."""

from contextlib import nullcontext
from dataclasses import replace
from functools import partial

import torch

from megatron.core import tensor_parallel
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionLayer,
    _prepare_mtp_hidden_states,
    get_mtp_layer_offset,
)
from megatron.core.transformer.transformer_layer import TransformerLayer, make_viewless_tensor


def build_mtp_layer_callables(layer):
    """Callables for multi-token prediction layer nodes.

    Wraps the inner ``layer.mtp_model_layer``'s callables with MTP-specific
    pre-process (chunk and concat embeddings) and post-process (gather across
    depths) steps.
    """

    forward_funcs, backward_dw = build_layer_callables(layer.mtp_model_layer)
    is_moe, _ = get_layer_moe_metadata(layer.mtp_model_layer)
    assert is_moe, "MTP layer in a2a overlap only supports MoE layer for now."
    return wrap_mtp_layer_callables(layer, forward_funcs, backward_dw)


def wrap_mtp_layer_callables(layer, forward_funcs, backward_dw):
    """Attach one MTP depth's pre- and post-processing to its inner layer's callables.

    ``layer`` is the ``MultiTokenPredictionLayer``; ``forward_funcs`` and ``backward_dw``
    schedule its inner layer, or a model-supplied group of its inner physical layers.
    """
    pre_dispatch_forward, dispatch_forward, mlp_forward, combine_forward, _ = forward_funcs

    def submodule_mtp_pre_dispatch_forward(node, hidden_states):
        state = node.chunk_state
        # MTP Block Preprocess
        if node.is_first_layer:
            # The depths roll these inputs; the loss needs the originals back.
            node.chunk_state.mtp_original_inputs = (
                node.chunk_state.input_ids,
                node.chunk_state.position_ids,
                node.chunk_state.padding_mask,
                node.chunk_state.mtp_input_mask,
                getattr(node.chunk_state, "aux_inputs", None),
            )
            # A Hybrid schedule leaves the decoder's final norm to its output node,
            # so normalize the main hidden states before splitting off the depths.
            from megatron.core.models.hybrid.hybrid_model import HybridModel

            model = state.model
            if isinstance(model, HybridModel):
                final_norm = getattr(model.decoder, "final_norm", None) or getattr(
                    model.decoder, "final_layernorm", None
                )
                if final_norm is not None:
                    hidden_states = final_norm(hidden_states)
                    hidden_states = make_viewless_tensor(
                        inp=hidden_states, requires_grad=True, keep_graph=True
                    )

            offset = get_mtp_layer_offset(
                layer.config, model.vp_stage, pp_rank=model.pg_collection.pp.rank()
            )
            chunks = list(torch.chunk(hidden_states, 1 + offset, dim=0))
            # These chunks cross from pre-dispatch to MTP post-process. Detach
            # their stored views so the slots do not traverse final_norm's graph
            # twice; node.backward_impl merges their gradients into this slot.
            state.mtp_hidden_states = [node.detach(chunk) for chunk in chunks]
            hidden_states = chunks[offset]
            if layer.config.mtp_detach_heads:
                # As in MultiTokenPredictionBlock.forward: no MTP gradient into the backbone.
                hidden_states = hidden_states.detach()

        # Hybrid inner layers read the SP-aligned mask from aux_inputs; shift that one,
        # as the eager MTP block does with its layer_inputs.
        aux_inputs = getattr(state, "aux_inputs", None)
        padding_mask = state.padding_mask if aux_inputs is None else aux_inputs.padding_mask
        # The schedule saves and restores the shifted fields for replay.
        decoder_input, state.input_ids, state.position_ids, state.mtp_input_mask, padding_mask = (
            layer._shift_and_embed(
                state.input_ids,
                state.position_ids,
                state.model.embedding,
                mtp_input_mask=getattr(state, 'mtp_input_mask', None),
                padding_mask=padding_mask,
                packed_seq_params=state.packed_seq_params,
            )
        )
        if aux_inputs is None:
            state.padding_mask = padding_mask
        else:
            state.aux_inputs = replace(aux_inputs, padding_mask=padding_mask)
        hidden_states = _prepare_mtp_hidden_states(hidden_states)

        # MTP Layer Preprocess
        # norm, linear projection and transformer
        assert (
            state.context is None
        ), f"multi token prediction + cross attention is not yet supported."
        assert (
            state.packed_seq_params is None
        ), f"multi token prediction + sequence packing is not yet supported."

        if layer.config.sequence_parallel:
            rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
        else:
            rng_context = nullcontext()

        # fp8 context is added in 1f1b schedule, so we don't need to add it here
        with rng_context:
            hidden_states = layer._concat_embeddings(hidden_states, decoder_input)
            return pre_dispatch_forward(node, hidden_states)

    def submodule_mtp_postprocess_forward(node, hidden_states):
        hidden_states = layer._postprocess(hidden_states)
        if node.is_last_layer:
            hidden_states = torch.cat(node.chunk_state.mtp_hidden_states + [hidden_states], dim=0)
            node.chunk_state.mtp_hidden_states = None
            (
                node.chunk_state.input_ids,
                node.chunk_state.position_ids,
                node.chunk_state.padding_mask,
                node.chunk_state.mtp_input_mask,
                node.chunk_state.aux_inputs,
            ) = node.chunk_state.mtp_original_inputs
            node.chunk_state.mtp_original_inputs = None
        else:
            # This depth's output feeds both the next depth and the torch.cat in the last
            # depth's mtp_post_process. Hand the cat a detached copy: otherwise the last
            # depth's backward would run through this node's graph and free it before this
            # node's own backward. ``node.detach`` keeps the loss-side gradient that lands
            # on the copy and adds it back during this node's backward.
            node.chunk_state.mtp_hidden_states.append(node.detach(hidden_states))
        return hidden_states

    def rng_context_wrapper(func, *args, **kwargs):
        """
        Wrapper to add rng context to submodule callables
        """
        if layer.config.sequence_parallel:
            rng_context = tensor_parallel.get_cuda_rng_tracker().fork()
        else:
            rng_context = nullcontext()
        with rng_context:
            return func(*args, **kwargs)

    # Build forward and backward callable functions.
    # pre_dispatch_func already has rng context (rolled into
    # submodule_mtp_pre_dispatch_forward), so it does not need to be wrapped.
    pre_dispatch_func = submodule_mtp_pre_dispatch_forward
    dispatch_func = partial(rng_context_wrapper, dispatch_forward)
    mlp_func = partial(rng_context_wrapper, mlp_forward)
    combine_func = partial(rng_context_wrapper, combine_forward)
    mtp_post_process_func = submodule_mtp_postprocess_forward

    forward_funcs = [
        pre_dispatch_func,
        dispatch_func,
        mlp_func,
        combine_func,
        mtp_post_process_func,
    ]
    pre_dispatch_bwd = backward_dw.get("pre_dispatch_computation")
    # A model-supplied group lists only the wgrad it defers, so it can have none.
    if pre_dispatch_bwd is not None or layer.config.delay_wgrad_compute:
        if isinstance(pre_dispatch_bwd, list):
            pre_dispatch_bwd.append(layer.eh_proj)
        else:
            backward_dw["pre_dispatch_computation"] = [
                *([] if pre_dispatch_bwd is None else [pre_dispatch_bwd]),
                layer.eh_proj,
            ]

    return forward_funcs, backward_dw


def get_layer_moe_metadata(layer):
    """Return ``(is_moe, num_local_experts)`` for schedule-node construction."""

    if isinstance(layer, MultiTokenPredictionLayer):
        return get_layer_moe_metadata(layer.mtp_model_layer)
    if isinstance(layer, TransformerLayer):
        is_moe = isinstance(layer.mlp, MoELayer)
        num_local_experts = layer.mlp.num_local_experts if is_moe else None
        return is_moe, num_local_experts

    raise ValueError(f"Unsupported layer type: {type(layer)}")


def build_layer_callables(layer):
    """Dispatch to the appropriate layer-callable builder.

    Returns ``(forward_funcs, backward_dw)``.
    """

    if isinstance(layer, MultiTokenPredictionLayer):
        return build_mtp_layer_callables(layer)
    if isinstance(layer, TransformerLayer):
        from megatron.core.models.gpt.fine_grained_callables import (
            build_transformer_layer_callables,
        )

        return build_transformer_layer_callables(layer)

    raise ValueError(f"Unsupported layer type: {type(layer)}")
