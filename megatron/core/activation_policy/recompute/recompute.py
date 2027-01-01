# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from typing import List, Optional, Set, Tuple, Union

from torch import Tensor

from megatron.core.activation_policy.recompute.policy import LayerRecomputePolicy
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.quantization.context import get_quantization_context
from megatron.core.quantization.utils import is_quantization_enabled
from megatron.core.tensor_observation import observe_layer_residuals
from megatron.core.transformer.layer_interface import AuxInputs
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.utils import precision_aware_checkpoint
from megatron.core.utils import make_viewless_tensor


def _checkpoint_rope(
    pos_emb: Tensor | tuple[Tensor | None, Tensor | None] | None,
) -> tuple[Tensor | None, Tensor | None]:
    """Store a single RoPE embedding in the global slot, or split a local/global pair."""
    if not isinstance(pos_emb, (tuple, list)):
        return None, pos_emb
    if len(pos_emb) != 2:
        raise ValueError("Dual RoPE requires a local and a global embedding.")
    return pos_emb[0], pos_emb[1]


def _pack_checkpoint_inputs(inputs: AuxInputs) -> tuple[AuxInputs, tuple[Tensor | None, ...]]:
    """Separate the tensors saved for backward from the metadata kept in the replay closure."""
    metadata = replace(
        inputs,
        attention_mask=None,
        context=None,
        context_mask=None,
        rotary=replace(inputs.rotary, pos_emb=None),
        padding_mask=None,
        input_ids=None,
    )
    tensors = (
        inputs.attention_mask,
        inputs.context,
        inputs.context_mask,
        *_checkpoint_rope(inputs.rotary.pos_emb),
        inputs.padding_mask,
        inputs.input_ids,
    )
    return metadata, tensors


def _unpack_checkpoint_inputs(
    metadata: AuxInputs, tensors: tuple[Tensor | None, ...], *, is_dual_rope: bool
) -> AuxInputs:
    """Restore one bundle per chunk, preserving dual RoPE even when one side is None."""
    attention_mask, context, context_mask, local_rope, global_rope, padding_mask, input_ids = (
        tensors
    )
    pos_emb = (local_rope, global_rope) if is_dual_rope else global_rope
    return replace(
        metadata,
        attention_mask=attention_mask,
        context=context,
        context_mask=context_mask,
        rotary=replace(metadata.rotary, pos_emb=pos_emb),
        padding_mask=padding_mask,
        input_ids=input_ids,
    )


def checkpointed_forward(
    self: MegatronModule,
    hidden_states: Tensor,
    attention_mask: Optional[Tensor] = None,
    context: Optional[Tensor] = None,
    context_mask: Optional[Tensor] = None,
    rotary_pos_emb: Tensor | tuple[Tensor | None, Tensor | None] | None = None,
    attention_bias: Optional[Tensor] = None,
    packed_seq_params: Optional[PackedSeqParams] = None,
    use_inner_quantization_context: bool = False,
    padding_mask: Optional[Tensor] = None,
    extract_layer_indices: Optional[Set[int]] = None,
    layer_offset: int = 0,
    *,
    aux_inputs: AuxInputs | None = None,
    rotary_pos_cos: Optional[Tensor] = None,
    rotary_pos_sin: Optional[Tensor] = None,
    rotary_pos_cos_sin: Optional[Tensor] = None,
    sequence_len_offset: Optional[Tensor] = None,
    layer_recompute_policies: Optional[Sequence[LayerRecomputePolicy]] = None,
) -> Union[Tensor, Tuple[Tensor, List[Tensor]]]:
    """Run a block with full activation checkpointing.

    TransformerBlock passes flat arguments and threads cross-attention context through
    the layers. HybridStack supplies aux_inputs for its forward_interface calls.

    ``extract_layer_indices`` uses global indices starting at ``layer_offset`` on this
    stage. Uniform recomputation exposes only chunk-end states.
    """
    metadata = None
    quant_context = None
    # Transitional glue while TransformerBlock still passes flat arguments. Keep both
    # callers on the same checkpoint loop and preserve the inputs each needs for replay.
    if aux_inputs is not None:
        if use_inner_quantization_context or any(
            value is not None
            for value in (
                attention_mask,
                context,
                context_mask,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                rotary_pos_cos_sin,
                attention_bias,
                packed_seq_params,
                sequence_len_offset,
                padding_mask,
            )
        ):
            raise TypeError("Pass either aux_inputs or flat checkpoint arguments.")
        metadata, tensors = _pack_checkpoint_inputs(aux_inputs)
        attention_mask, context, *static_tensors = tensors
        packed_seq_params = aux_inputs.packed_seq_params
        is_dual_rope = isinstance(aux_inputs.rotary.pos_emb, (tuple, list))
    else:
        is_dual_rope = isinstance(rotary_pos_emb, (tuple, list))
        attention_bias_is_tensor = isinstance(attention_bias, Tensor)
        static_tensors = [
            context_mask,
            *_checkpoint_rope(rotary_pos_emb),
            padding_mask,
            None,
            rotary_pos_cos,
            rotary_pos_sin,
            rotary_pos_cos_sin,
            sequence_len_offset,
            attention_bias if attention_bias_is_tensor else None,
        ]
        if use_inner_quantization_context:
            quant_context = get_quantization_context

    if extract_layer_indices is None:
        extract_layer_indices = set()
    intermediate_hidden_states: List[Tensor] = []

    dsa_index_share_carrier = None
    dsa_index_share_carrier_scope = None
    if (
        packed_seq_params is None
        and getattr(self.config, "experimental_attention_variant", None) == "dsa"
        and (getattr(self.config, "dsa_indexer_topk_freq", 1) or 1) > 1
    ):
        from megatron.core.transformer.experimental_attention_variant.dsa import (
            _dsa_index_share_carrier_scope,
            _DSAIndexShareCarrier,
        )

        dsa_index_share_carrier = _DSAIndexShareCarrier()
        dsa_index_share_carrier_scope = _dsa_index_share_carrier_scope

    def custom(start: int, end: int):
        def custom_forward(hidden_states, *tensors):
            if metadata is not None:
                replay_inputs = _unpack_checkpoint_inputs(
                    metadata, tensors, is_dual_rope=is_dual_rope
                )
                for index in range(start, end):
                    hidden_states = self._apply_layer(index, hidden_states, replay_inputs)
                return hidden_states, replay_inputs.context

            # The legacy TransformerBlock path must thread updated cross-attention
            # context between layers until it can use the same replay path as HybridStack.
            (
                attention_mask,
                context,
                context_mask,
                local_rope,
                global_rope,
                padding_mask,
                _,
                rotary_pos_cos,
                rotary_pos_sin,
                rotary_pos_cos_sin,
                sequence_len_offset,
                attention_bias_tensor,
            ) = tensors
            rotary_pos_emb = (local_rope, global_rope) if is_dual_rope else global_rope
            layer_attention_bias = (
                attention_bias_tensor if attention_bias_is_tensor else attention_bias
            )
            for index in range(start, end):
                layer = self.layers[index]
                residual = hidden_states
                quant = (
                    quant_context(self.config, layer.layer_number - 1)
                    if quant_context is not None
                    else nullcontext()
                )
                with quant:
                    output = layer(
                        hidden_states,
                        attention_mask=attention_mask,
                        context=context,
                        context_mask=context_mask,
                        rotary_pos_emb=rotary_pos_emb,
                        rotary_pos_cos=rotary_pos_cos,
                        rotary_pos_sin=rotary_pos_sin,
                        rotary_pos_cos_sin=rotary_pos_cos_sin,
                        attention_bias=layer_attention_bias,
                        inference_context=None,
                        packed_seq_params=packed_seq_params,
                        sequence_len_offset=sequence_len_offset,
                        padding_mask=padding_mask,
                    )
                if isinstance(output, tuple):
                    hidden_states, context = output
                else:
                    hidden_states = output
                observe_layer_residuals(layer, residual, hidden_states)
            return hidden_states, context

        if dsa_index_share_carrier_scope is None:
            return custom_forward

        def carrier_scoped_forward(*args):
            with dsa_index_share_carrier_scope(dsa_index_share_carrier):
                return custom_forward(*args)

        return carrier_scoped_forward

    def chunk_runner(start: int, end: int, use_checkpoint: bool):
        nonlocal hidden_states, context
        cf = custom(start, end)
        if use_checkpoint and self.config.enable_mhc_connections:
            # mHC expands the block input and its zero-dropout BDA path can return views.
            # Distributed activation checkpointing replaces the first input's .data, which
            # requires a viewless tensor at every checkpoint boundary.
            hidden_states = make_viewless_tensor(
                inp=hidden_states, requires_grad=True, keep_graph=True
            )
        # TransformerBlock may update its cross-attention context between chunks.
        args = (hidden_states, attention_mask, context, *static_tensors)
        if use_checkpoint:
            hidden_states, context = precision_aware_checkpoint(
                cf,
                self.config,
                self.pg_collection.tp,
                *args,
                distribute_saved_activations=self.config.distribute_saved_activations,
            )
        else:
            hidden_states, context = cf(*args)

        if layer_recompute_policies is not None:
            if (start + layer_offset) in extract_layer_indices:
                intermediate_hidden_states.append(hidden_states)
        elif self.config.recompute_method == "uniform":
            if (end - 1 + layer_offset) in extract_layer_indices:
                intermediate_hidden_states.append(hidden_states)
        else:
            if (start + layer_offset) in extract_layer_indices:
                intermediate_hidden_states.append(hidden_states)

    if layer_recompute_policies is not None:
        if len(layer_recompute_policies) != len(self.layers):
            raise ValueError(
                f"layer_recompute_policies length ({len(layer_recompute_policies)}) must match "
                f"number of layers in block ({len(self.layers)})."
            )
        for layer_idx, policy in enumerate(layer_recompute_policies):
            use_checkpoint = policy.mode == "full"
            # Reentrant checkpointing requires a grad-tracking input tensor. Under explicit
            # per-layer policy, fall back to eager for this layer instead of shifting the
            # whole-layer checkpoint onto a later layer.
            if use_checkpoint and not hidden_states.requires_grad:
                use_checkpoint = False
            chunk_runner(layer_idx, layer_idx + 1, use_checkpoint)
    elif self.config.recompute_method == 'uniform':
        # Uniformly divide the total number of layers and checkpoint
        # the input activation of each divided chunk.
        layer_idx = 0
        while layer_idx < self.num_layers_per_pipeline_rank:
            chunk_end = min(
                layer_idx + self.config.recompute_num_layers, self.num_layers_per_pipeline_rank
            )
            chunk_runner(layer_idx, chunk_end, True)
            layer_idx += self.config.recompute_num_layers
    elif self.config.recompute_method == 'block':
        # Checkpoint the input activation of only a set number of individual
        # layers and skip the rest. Need at least one input tensor with
        # gradient computation for the re-entrant autograd engine, so under
        # FP8/FP4 we skip checkpointing while hidden_states.requires_grad
        # is False (these slots get pushed past the recompute window).
        recompute_skip_num_layers = 0
        for layer_idx in range(self.num_layers_per_pipeline_rank):
            if is_quantization_enabled(self.config) and not hidden_states.requires_grad:
                recompute_skip_num_layers += 1
            use_checkpoint = (
                layer_idx >= recompute_skip_num_layers
                and layer_idx < self.config.recompute_num_layers + recompute_skip_num_layers
            )
            chunk_runner(layer_idx, layer_idx + 1, use_checkpoint)
    else:
        raise ValueError("Invalid activation recompute method.")

    # Return intermediate hidden states if feature extraction was requested
    if len(extract_layer_indices) > 0:
        return hidden_states, intermediate_hidden_states

    return hidden_states
