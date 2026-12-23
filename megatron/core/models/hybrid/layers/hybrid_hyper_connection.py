# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Adapt HybridLayer to the Transformer Engine graph interface for mHC."""

from typing import Optional, Tuple

from torch import Tensor

from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.models.hybrid.layers.hybrid_hyper_connection_cuda_graphs import (
    TECudaGraphHyperConnectionHybridLayerMixin,
)
from megatron.core.models.hybrid.layers.hybrid_layer import HybridLayer
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.context_parallel.chunkwise import PackedSequenceCPMetadata
from megatron.core.transformer.hyper_connection import HyperConnectionResidual
from megatron.core.transformer.layer_interface import (
    AuxInputs,
    LayerAuxOutputs,
    LayerOutput,
    RecomputeInputs,
    RotaryInputs,
)


class HyperConnectionHybridLayer(TECudaGraphHyperConnectionHybridLayerMixin, HybridLayer):
    """Preserve the TE graph entry points while HybridLayer owns the residual update."""

    def __init__(self, config, layer, *, residual=HyperConnectionResidual):
        super().__init__(config, layer, residual=residual)
        self._validate_te_graph_inner_layer()

    @property
    def hyper_connection(self):
        """Expose the registered mHC module to the existing graph mixin."""
        return self.residual.hyper_connection

    def forward_interface(self, hidden_states: Tensor, aux_inputs: AuxInputs) -> LayerOutput:
        """Map HybridStack inputs to the arguments shared by mHC forward and TE replay."""
        aux_inputs = self._branch_inputs(aux_inputs)
        # Transitional glue for TE's flat tensor signature. The split graph passes
        # the replay context through its existing mhc_recompute_manager argument.
        output, _ = self(
            hidden_states,
            attention_mask=aux_inputs.attention_mask,
            inference_context=aux_inputs.inference_context,
            rotary_pos_emb=aux_inputs.rotary.pos_emb,
            sequence_len_offset=aux_inputs.sequence_len_offset,
            packed_seq_params=aux_inputs.packed_seq_params,
            padding_mask=aux_inputs.padding_mask,
            packed_sequence_cp_metadata=aux_inputs.packed_sequence_cp_metadata,
            mhc_recompute_manager=aux_inputs.recompute.residual_stream_context,
            input_ids=aux_inputs.input_ids,
        )
        return output, LayerAuxOutputs()

    # TE graph capture still requires flat arguments and the legacy context return.
    def forward(  # type: ignore[override]
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        inference_context: Optional[BaseInferenceContext] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        sequence_len_offset: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        padding_mask: Optional[Tensor] = None,
        packed_sequence_cp_metadata: Optional[PackedSequenceCPMetadata] = None,
        mhc_recompute_manager=None,
        input_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Adapt flat arguments from graph capture and legacy callers to HybridLayer."""
        aux_inputs = AuxInputs(
            attention_mask=attention_mask,
            inference_context=inference_context,
            rotary=RotaryInputs(pos_emb=rotary_pos_emb),
            sequence_len_offset=sequence_len_offset,
            packed_seq_params=packed_seq_params,
            padding_mask=padding_mask,
            packed_sequence_cp_metadata=packed_sequence_cp_metadata,
            recompute=RecomputeInputs(residual_stream_context=mhc_recompute_manager),
            input_ids=input_ids,
        )
        return self._forward_with_residual(hidden_states, aux_inputs)

    def _apply_mhc_post(
        self,
        h_res,
        residual,
        h_post,
        layer_output_with_bias,
        *,
        dropout_prob,
        bias_dropout_fusion,
        mhc_recompute_manager,
    ):
        # Transitional glue for split attention replay. The graph returns separate
        # tensors, while the residual write takes the state produced by the read.
        return self.residual.write(
            layer_output_with_bias, (residual, h_res, h_post), mhc_recompute_manager
        )
