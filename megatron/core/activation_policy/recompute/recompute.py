# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from contextlib import nullcontext
from dataclasses import replace
from typing import Any, List, Optional, Set

from torch import Tensor
from torch.utils._pytree import tree_flatten, tree_unflatten

from megatron.core.context_parallel import ContextParallelLayoutState, CPLayout
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.models.hybrid.layers import utils as hybrid_layer_utils
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.mamba_layer_config import MambaLayerConfig
from megatron.core.tensor_observation import observe_layer_residuals
from megatron.core.transformer.layer_interface import AuxInputs
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.utils import precision_aware_checkpoint
from megatron.core.utils import make_viewless_tensor


def checkpointed_forward(
    self: MegatronModule,
    hidden_states: Tensor,
    attention_mask: Tensor | None = None,
    context: Tensor | None = None,
    context_mask: Tensor | None = None,
    rotary_pos_emb: Tensor | tuple[Tensor, Tensor] | list[Tensor] | None = None,
    attention_bias: Tensor | None = None,
    packed_seq_params: PackedSeqParams | None = None,
    use_inner_quantization_context: bool = False,
    padding_mask: Optional[Tensor] = None,
    padding_mask_by_layout: Optional[dict[CPLayout, Optional[Tensor]]] = None,
    extract_layer_indices: Optional[Set[int]] = None,
    layer_offset: int = 0,
    cp_layout_state: Optional[ContextParallelLayoutState] = None,
    packed_sequence_cp_metadata: object | None = None,
    input_ids: Tensor | None = None,
    *,
    aux_inputs: AuxInputs | None = None,
    **layer_kwargs: Any,
) -> Tensor | tuple[Tensor, list[Tensor]]:
    """Run layers in checkpointed chunks using packed or explicit layer inputs.

    Return hidden states alone unless ``extract_layer_indices`` requests intermediate
    states. Those indices are global; ``layer_offset`` locates this pipeline stage."""
    if extract_layer_indices is None:
        extract_layer_indices = set()
    intermediate_hidden_states: List[Tensor] = []
    shared_inputs = aux_inputs is not None
    if shared_inputs and layer_kwargs:
        raise TypeError("Pass either auxiliary inputs or explicit layer arguments")
    if input_ids is not None:
        layer_kwargs["input_ids"] = input_ids
    if packed_sequence_cp_metadata is not None:
        layer_kwargs["packed_sequence_cp_metadata"] = packed_sequence_cp_metadata
    input_fields = (
        aux_inputs
        if shared_inputs
        else dict(
            layer_kwargs,
            attention_mask=attention_mask,
            context=context,
            context_mask=context_mask,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            rotary_pos_emb=rotary_pos_emb,
            padding_mask=padding_mask,
            padding_mask_by_layout=padding_mask_by_layout,
        )
    )
    if isinstance(rotary_pos_emb, (tuple, list)):
        assert len(rotary_pos_emb) == 2, "Dual RoPE input length is not equal to 2"

    if shared_inputs:
        packed_seq_params = aux_inputs.packed_seq_params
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
        # Checkpoint functions accept only tensors. Keep non-tensor metadata in
        # the closure, and reconstruct immutable input snapshots for each replay.
        leaves, input_spec = tree_flatten(input_fields)
        tensor_indices = [i for i, value in enumerate(leaves) if isinstance(value, Tensor)]
        tensor_inputs = tuple(leaves[i] for i in tensor_indices)
        for i in tensor_indices:
            leaves[i] = None

        def custom_forward(hidden_states, *input_tensors):
            restored = list(leaves)
            for i, tensor in zip(tensor_indices, input_tensors):
                restored[i] = tensor
            inputs = tree_unflatten(restored, input_spec)
            if shared_inputs:
                padding_mask = inputs.padding_mask
                padding_mask_by_layout = inputs.padding_mask_by_layout
            else:
                layer_kwargs = inputs
                padding_mask = layer_kwargs.pop("padding_mask")
                padding_mask_by_layout = layer_kwargs.pop("padding_mask_by_layout")
            for index in range(start, end):
                # Use self.layers[index] (not self._get_layer) so this
                # function works for both TransformerBlock and HybridStack.
                layer = self.layers[index]
                if cp_layout_state is not None:
                    hidden_states, layer_packed_seq_params = cp_layout_state.prepare_layer(
                        index, hidden_states
                    )
                    if not shared_inputs:
                        layer_kwargs["packed_seq_params"] = layer_packed_seq_params
                # Keep both residuals in the layer's layout, inside the CP conversions.
                residual_accumulator = hidden_states
                layer_padding_mask = padding_mask
                if cp_layout_state is not None:
                    layer_padding_mask = cp_layout_state.get_layer_padding_mask(
                        index, padding_mask, padding_mask_by_layout
                    )

                if shared_inputs:
                    layer_inputs = replace(
                        inputs,
                        packed_seq_params=(
                            layer_packed_seq_params
                            if cp_layout_state is not None
                            else inputs.packed_seq_params
                        ),
                        padding_mask=layer_padding_mask,
                        packed_sequence_cp_metadata=(
                            inputs.packed_sequence_cp_metadata
                            if inputs.packed_sequence_cp_metadata is not None
                            and type(layer.config) is MambaLayerConfig
                            and layer.config.linear_cp_mode == "chunkwise"
                            else None
                        ),
                    )
                else:
                    layer_kwargs["padding_mask"] = layer_padding_mask

                # Get appropriate inner quantization context
                if use_inner_quantization_context:
                    if self.config.fp8:
                        inner_quantization_context = get_fp8_context(
                            self.config, layer.layer_number - 1
                        )
                    # TODO: check if fp4 is supported in this case
                    elif self.config.fp4:
                        inner_quantization_context = get_fp4_context(
                            self.config, layer.layer_number - 1
                        )
                    else:
                        inner_quantization_context = nullcontext()
                else:
                    inner_quantization_context = nullcontext()

                with inner_quantization_context:
                    if shared_inputs:
                        if (
                            cp_layout_state is not None
                            and hybrid_layer_utils.get_custom_layer_type(
                                getattr(layer, "config", None)
                            )
                        ):
                            layer_inputs = replace(
                                layer_inputs,
                                input_ids=cp_layout_state.get_layer_input_ids(
                                    index, layer_inputs.input_ids
                                ),
                            )
                        hidden_states, aux_outputs = hybrid_layer_utils.call_hybrid_layer(
                            layer, hidden_states, layer_inputs
                        )
                        assert (
                            aux_outputs.bias is None
                        ), "Recompute requires complete residual layers"
                    else:
                        output = layer(hidden_states, **layer_kwargs)
                        if isinstance(output, tuple):
                            hidden_states, layer_kwargs["context"] = output
                        else:
                            hidden_states, layer_kwargs["context"] = output, None

                observe_layer_residuals(layer, residual_accumulator, hidden_states)
                if cp_layout_state is not None:
                    hidden_states = cp_layout_state.finalize_layer(index, hidden_states)
            return hidden_states if shared_inputs else (hidden_states, layer_kwargs.get("context"))

        if dsa_index_share_carrier_scope is None:
            return custom_forward, tensor_inputs

        def carrier_scoped_forward(*args):
            with dsa_index_share_carrier_scope(dsa_index_share_carrier):
                return custom_forward(*args)

        return carrier_scoped_forward, tensor_inputs

    def chunk_runner(start: int, end: int, use_checkpoint: bool):
        nonlocal hidden_states
        cf, tensor_inputs = custom(start, end)
        if use_checkpoint and self.config.enable_mhc_connections:
            # mHC expands the block input and its zero-dropout BDA path can return views.
            # Distributed activation checkpointing replaces the first input's .data, which
            # requires a viewless tensor at every checkpoint boundary.
            hidden_states = make_viewless_tensor(
                inp=hidden_states, requires_grad=True, keep_graph=True
            )
        args = (hidden_states, *tensor_inputs)
        if use_checkpoint:
            result = precision_aware_checkpoint(
                cf,
                self.config,
                self.pg_collection.tp,
                *args,
                distribute_saved_activations=self.config.distribute_saved_activations,
            )
        else:
            result = cf(*args)
        if shared_inputs:
            hidden_states = result
        else:
            hidden_states, input_fields["context"] = result

        if self.config.recompute_method == "uniform":
            if (end - 1 + layer_offset) in extract_layer_indices:
                intermediate_hidden_states.append(hidden_states)
        else:
            if (start + layer_offset) in extract_layer_indices:
                intermediate_hidden_states.append(hidden_states)

    if self.config.recompute_method == 'uniform':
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
            if (self.config.fp8 or self.config.fp4) and not hidden_states.requires_grad:
                recompute_skip_num_layers += 1
            use_checkpoint = (
                layer_idx >= recompute_skip_num_layers
                and layer_idx < self.config.recompute_num_layers + recompute_skip_num_layers
            )
            chunk_runner(layer_idx, layer_idx + 1, use_checkpoint)
    else:
        raise ValueError("Invalid activation recompute method.")

    if extract_layer_indices:
        return hidden_states, intermediate_hidden_states
    return hidden_states
