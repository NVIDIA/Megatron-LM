# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import List, Optional, Set, Tuple, Union

from torch import Tensor
from torch.utils._pytree import tree_flatten, tree_unflatten

from megatron.core.context_parallel import ContextParallelLayoutState, CPLayout
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.models.hybrid.layers import utils as hybrid_layer_utils
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.mamba_layer_config import MambaLayerConfig
from megatron.core.tensor_observation import observe_layer_residuals
from megatron.core.transformer.layer_interface import AuxInputs, LayerAuxOutputs, LayerOutput
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.transformer.utils import precision_aware_checkpoint
from megatron.core.utils import make_viewless_tensor


@dataclass
class CheckpointedForward:
    """Run a block's full-recompute schedule through the hybrid layer interface."""

    block: MegatronModule
    use_inner_quantization_context: bool
    cp_layout_state: ContextParallelLayoutState | None = None

    def layer_interface(self, hidden_states: Tensor, aux_inputs: AuxInputs) -> LayerOutput:
        """Checkpoint the hybrid layers, passing tensor inputs explicitly through autograd."""
        output = checkpointed_forward(
            self.block,
            hidden_states,
            attention_mask=aux_inputs.attention_mask,
            context=aux_inputs.context,
            context_mask=aux_inputs.context_mask,
            rotary_pos_emb=aux_inputs.rotary_pos_emb,
            attention_bias=aux_inputs.attention_bias,
            packed_seq_params=aux_inputs.packed_seq_params,
            use_inner_quantization_context=self.use_inner_quantization_context,
            padding_mask=aux_inputs.padding_mask,
            input_ids=aux_inputs.input_ids,
            cp_layout_state=self.cp_layout_state,
            _hybrid_inputs=aux_inputs,
        )
        return output, LayerAuxOutputs()


def _hybrid_checkpoint_call(forward, hidden_states, inputs):
    # CheckpointFunction.save_for_backward accepts tensors. Keep the dataclass
    # structure and non-tensor metadata for replay, without closing over its tensor leaves.
    leaves, spec = tree_flatten(inputs)
    indices = [i for i, value in enumerate(leaves) if isinstance(value, Tensor)]
    args = (hidden_states, *(leaves[i] for i in indices))
    for i in indices:
        leaves[i] = None

    def replay(hidden_states, *tensors):
        restored = leaves.copy()
        for i, tensor in zip(indices, tensors, strict=True):
            restored[i] = tensor
        inputs = tree_unflatten(restored, spec)
        rope = inputs.rotary_pos_emb
        rope = rope if isinstance(rope, (tuple, list)) else (None, rope)
        return forward(
            hidden_states,
            inputs.attention_mask,
            inputs.context,
            inputs.context_mask,
            *rope,
            inputs.padding_mask,
            inputs.input_ids,
            inputs,
        )

    return replay, args


def checkpointed_forward(
    self: MegatronModule,
    hidden_states: Tensor,
    attention_mask: Tensor,
    context: Optional[Tensor],
    context_mask: Optional[Tensor],
    rotary_pos_emb: Tensor,
    attention_bias: Optional[Tensor],
    packed_seq_params: PackedSeqParams,
    use_inner_quantization_context: bool,
    padding_mask: Optional[Tensor] = None,
    padding_mask_by_layout: Optional[dict[CPLayout, Optional[Tensor]]] = None,
    extract_layer_indices: Optional[Set[int]] = None,
    layer_offset: int = 0,
    cp_layout_state: Optional[ContextParallelLayoutState] = None,
    packed_sequence_cp_metadata: object | None = None,
    input_ids: Optional[Tensor] = None,
    *,
    _hybrid_inputs: AuxInputs | None = None,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """Forward method with activation checkpointing.

    Args:
        extract_layer_indices (Set[int], optional): Global layer
            indices (across all pipeline stages) from which to
            extract features.
        layer_offset (int): The global layer offset for the current
            pipeline stage. Used to convert local layer indices to
            global indices when checking extract_layer_indices.
        cp_layout_state (ContextParallelLayoutState, optional): CP layout state for this forward.
        packed_sequence_cp_metadata (optional): Packed-sequence CP metadata for Mamba layers.
        input_ids (Tensor, optional): Boundary-layout token IDs for hash-routed MoE
            and custom layers.

    Returns:
        If extract_layer_indices is empty: hidden_states tensor
        If extract_layer_indices is non-empty: (hidden_states, intermediate_hidden_states) tuple
    """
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

    # Wrap non-dual RoPE to tuple to unify custom_forward interface.
    is_dual_rope = isinstance(rotary_pos_emb, (tuple, list))
    assert not is_dual_rope or len(rotary_pos_emb) == 2, "Dual RoPE input length is not equal to 2"
    rotary_pos_emb = rotary_pos_emb if is_dual_rope else (None, rotary_pos_emb)

    def custom(start: int, end: int):
        def custom_forward(
            hidden_states,
            attention_mask,
            context,
            context_mask,
            rotary_pos_emb_local,
            rotary_pos_emb_global,
            padding_mask=None,
            input_ids=None,
            aux_inputs=None,
        ):
            rotary_pos_emb = (
                (rotary_pos_emb_local, rotary_pos_emb_global)
                if is_dual_rope
                else rotary_pos_emb_global
            )

            for index in range(start, end):
                # Use self.layers[index] (not self._get_layer) so this
                # function works for both TransformerBlock and HybridStack.
                layer = self.layers[index]
                layer_packed_seq_params = packed_seq_params
                if cp_layout_state is not None:
                    hidden_states, layer_packed_seq_params = cp_layout_state.prepare_layer(
                        index, hidden_states
                    )
                # Keep both residuals in the layer's layout, inside the CP conversions.
                residual_accumulator = hidden_states
                layer_padding_mask = padding_mask
                if cp_layout_state is not None:
                    layer_padding_mask = cp_layout_state.get_layer_padding_mask(
                        index,
                        padding_mask,
                        (
                            aux_inputs.padding_mask_by_layout
                            if aux_inputs is not None
                            else padding_mask_by_layout
                        ),
                    )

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

                # Build the full TransformerLayer kwarg set. Hybrid mHC wrappers expose
                # an explicit capability flag so this module does not need to import
                # hybrid_block (which would create a circular import).
                layer_kwargs = dict(
                    attention_mask=attention_mask,
                    context=context,
                    context_mask=context_mask,
                    rotary_pos_emb=rotary_pos_emb,
                    attention_bias=attention_bias,
                    inference_context=None,
                    packed_seq_params=layer_packed_seq_params,
                    padding_mask=layer_padding_mask,
                )
                inner_layer = getattr(layer, "inner_layer", layer)
                router = getattr(getattr(inner_layer, "mlp", None), "router", None)
                is_custom_layer = (
                    hybrid_layer_utils.get_custom_layer_type(getattr(layer, "config", None))
                    is not None
                )
                layer_input_ids = input_ids
                if is_custom_layer and cp_layout_state is not None:
                    layer_input_ids = cp_layout_state.get_layer_input_ids(index, input_ids)
                if input_ids is not None and (
                    is_custom_layer or getattr(router, "is_hash_layer", False)
                ):
                    layer_kwargs["input_ids"] = layer_input_ids
                with inner_quantization_context:
                    if aux_inputs is not None:
                        layer_inputs = replace(
                            aux_inputs,
                            packed_seq_params=layer_packed_seq_params,
                            padding_mask=layer_padding_mask,
                            input_ids=layer_input_ids,
                            packed_sequence_cp_metadata=(
                                aux_inputs.packed_sequence_cp_metadata
                                if aux_inputs.packed_sequence_cp_metadata is not None
                                and type(layer.config) is MambaLayerConfig
                                and layer.config.linear_cp_mode == "chunkwise"
                                else None
                            ),
                        )
                        hidden_states, aux_outputs = hybrid_layer_utils.call_hybrid_layer(
                            layer, hidden_states, layer_inputs
                        )
                        assert (
                            aux_outputs.bias is None
                        ), "Recompute requires complete residual layers"
                        context = None
                    elif is_custom_layer and not getattr(
                        layer, "supports_hybrid_recompute_kwargs", False
                    ):
                        hidden_states = hybrid_layer_utils.invoke_custom_layer(
                            layer,
                            hidden_states,
                            attention_mask=attention_mask,
                            rotary_pos_emb=rotary_pos_emb,
                            packed_seq_params=layer_packed_seq_params,
                            padding_mask=layer_padding_mask,
                            input_ids=layer_input_ids,
                        )
                    elif isinstance(layer, TransformerLayer):
                        hidden_states, context = layer(hidden_states, **layer_kwargs)
                    elif getattr(layer, "supports_hybrid_recompute_kwargs", False):
                        # HyperConnectionHybridLayer accepts the routing metadata
                        # consumed by wrapped MoE layers, but not cross-attention kwargs
                        # from the TransformerLayer interface. This also covers a wrapper
                        # around a MambaLayer; the wrapper narrows kwargs for its inner layer.
                        for k in ("context", "context_mask", "attention_bias"):
                            layer_kwargs.pop(k, None)
                        if packed_sequence_cp_metadata is not None:
                            layer_kwargs["packed_sequence_cp_metadata"] = (
                                packed_sequence_cp_metadata
                            )
                        hidden_states, context = layer(hidden_states, **layer_kwargs)
                    else:  # MambaLayer (HybridStack `M` slot)
                        for k in (
                            "context",
                            "context_mask",
                            "attention_bias",
                            "padding_mask",
                            "input_ids",
                        ):
                            layer_kwargs.pop(k, None)
                        if (
                            packed_sequence_cp_metadata is not None
                            and type(layer.config) is MambaLayerConfig
                            and layer.config.linear_cp_mode == "chunkwise"
                        ):
                            layer_kwargs["packed_sequence_cp_metadata"] = (
                                packed_sequence_cp_metadata
                            )
                        hidden_states = layer(hidden_states, **layer_kwargs)
                        context = None

                # Some layer paths may still return a tuple (defensive).
                if isinstance(hidden_states, tuple):
                    hidden_states = hidden_states[0]
                observe_layer_residuals(layer, residual_accumulator, hidden_states)
                if cp_layout_state is not None:
                    hidden_states = cp_layout_state.finalize_layer(index, hidden_states)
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
        # Unpack the RoPE tuple as torch cannot save tuples for backward pass.
        args = (
            hidden_states,
            attention_mask,
            context,
            context_mask,
            *rotary_pos_emb,
            padding_mask,
            input_ids,
        )
        if _hybrid_inputs is not None:
            cf, args = _hybrid_checkpoint_call(cf, hidden_states, _hybrid_inputs)
        if use_checkpoint:
            hidden_states, context = precision_aware_checkpoint(
                cf,
                self.config,
                self.pg_collection.tp,
                *args,
                distribute_saved_activations=self.config.distribute_saved_activations,
            )
        else:
            # Note: original block-branch no-checkpoint path omitted padding_mask
            # (relied on its default=None); restored here for consistency.
            hidden_states, context = cf(*args)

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

    # Return intermediate hidden states if feature extraction was requested
    if len(extract_layer_indices) > 0:
        return hidden_states, intermediate_hidden_states

    return hidden_states
