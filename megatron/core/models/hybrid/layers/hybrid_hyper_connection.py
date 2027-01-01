# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from typing import Optional, Tuple

from torch import Tensor

from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.hybrid.layers import utils as layer_utils
from megatron.core.models.hybrid.layers.hybrid_hyper_connection_cuda_graphs import (
    TECudaGraphHyperConnectionHybridLayerMixin,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.context_parallel.chunkwise import PackedSequenceCPMetadata
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.hyper_connection import HyperConnectionModule
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.layer_interface import (
    AuxInputs,
    LayerAuxOutputs,
    LayerInterface,
    LayerOutput,
    RotaryInputs,
)
from megatron.core.transformer.module import (
    GraphableMegatronModule,
    MegatronModule,
    convert_module_to_dtype_except_fp32_marked,
    estimate_layer_flops,
)
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.typed_torch import copy_signature


class HyperConnectionHybridLayer(
    TECudaGraphHyperConnectionHybridLayerMixin, GraphableMegatronModule, LayerInterface
):
    """Layer-boundary mHC wrapper for HybridStack layers.

    Hybrid layers already own their local residual paths. Each wrapped layer is
    treated as one function by aggregating n streams to its input, running the
    existing layer, and feeding only the layer delta back through mHC expansion.

    This wrapper nests the inner layer under inner_layer. Checkpoints cannot
    switch between mHC-enabled and ordinary HybridStacks without key migration.
    """

    def __init__(self, config: TransformerConfig, layer: MegatronModule) -> None:
        super().__init__(config=config)
        self.inner_layer = layer
        self._is_custom_layer = layer_utils.get_custom_layer_type(config) is not None
        self.layer_number = layer.layer_number
        if config.cuda_graph_impl == "transformer_engine":
            self._validate_te_graph_inner_layer()
        self.hyper_connection = HyperConnectionModule(config=config, layer_number=self.layer_number)
        if config.params_dtype is not None:
            convert_module_to_dtype_except_fp32_marked(self.hyper_connection, config.params_dtype)
        if hasattr(layer, 'tp_group'):
            self.tp_group = layer.tp_group

    def create_mcore_cudagraph_manager(self, config: TransformerConfig) -> None:
        """Keep the existing local-graph ownership on the inner layer.

        This wrapper owns TE training graphs only. In particular, inheriting the
        graphable protocol must not create a second local manager around the
        inner layer's existing manager.
        """

    def estimate_flops(self, *, forward_grad_enabled: bool | None = None, **kwargs) -> float:
        """Delegate to the wrapped layer; residual mixing remains outside the estimate."""
        return estimate_layer_flops(
            self.inner_layer, forward_grad_enabled=forward_grad_enabled, **kwargs
        )

    def mamba_state_shapes_per_request(self) -> Optional[Tuple[Tuple[int], Tuple[int]]]:
        """Delegate Mamba inference state shape requests to the wrapped layer."""
        if hasattr(self.inner_layer, 'mamba_state_shapes_per_request'):
            return self.inner_layer.mamba_state_shapes_per_request()
        mixer = getattr(self.inner_layer, 'self_attention', None)
        if mixer is not None and hasattr(mixer, 'mamba_state_shapes_per_request'):
            return mixer.mamba_state_shapes_per_request()
        return None

    def _call_inner_layer(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        inference_context: Optional[BaseInferenceContext],
        rotary_pos_emb: Optional[Tensor],
        sequence_len_offset: Optional[Tensor],
        packed_seq_params: Optional[PackedSeqParams],
        packed_sequence_cp_metadata: Optional[PackedSequenceCPMetadata],
        padding_mask: Optional[Tensor],
        input_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        # Transitional glue while mHC wraps complete layers. Custom layers take AuxInputs,
        # but the built-in wrappers still expose different named arguments to graph capture.
        if self._is_custom_layer:
            inputs = AuxInputs(
                attention_mask=attention_mask,
                rotary=RotaryInputs(pos_emb=rotary_pos_emb),
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
                input_ids=input_ids,
            )
            return layer_utils.invoke_custom_layer(self.inner_layer, hidden_states, inputs), None
        from megatron.core.transformer.cuda_graphs import is_graph_capturing

        inner = self.inner_layer.forward if is_graph_capturing() else self.inner_layer
        if isinstance(self.inner_layer, TransformerLayer):
            output = inner(
                hidden_states,
                attention_mask=attention_mask,
                inference_context=inference_context,
                rotary_pos_emb=rotary_pos_emb,
                sequence_len_offset=sequence_len_offset,
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
                input_ids=input_ids,
            )
        else:
            # Mamba-like layers only consume the common HybridStack arguments.
            extra_kwargs = {}
            if packed_sequence_cp_metadata is not None:
                extra_kwargs["packed_sequence_cp_metadata"] = packed_sequence_cp_metadata
            output = inner(
                hidden_states,
                attention_mask=attention_mask,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
                **extra_kwargs,
            )

        if isinstance(output, tuple):
            context = output[1] if len(output) > 1 else None
            return output[0], context
        return output, None

    def _call_inner_transformer_layer_without_local_bda(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        inference_context: Optional[BaseInferenceContext],
        rotary_pos_emb: Optional[Tensor],
        sequence_len_offset: Optional[Tensor],
        packed_seq_params: Optional[PackedSeqParams],
        padding_mask: Optional[Tensor],
        input_ids: Optional[Tensor] = None,
        mhc_recompute_manager=None,
    ) -> Optional[Tuple[Tuple[Tensor, Optional[Tensor]], Optional[Tensor], float, bool]]:
        """Return a raw branch output for split Hybrid TransformerLayer instances.

        Hybrid layers are normally attention-only or MLP/MoE-only. For those
        layers, bypass the inner layer's local residual/BDA and let the mHC BDA
        own that operation directly.
        """
        # This bypass is temporary. Calling the layer core directly will give mHC the branch
        # output before TransformerLayer adds the residual.
        if self._is_custom_layer or not isinstance(self.inner_layer, TransformerLayer):
            return None

        layer = self.inner_layer
        if InferenceMode.is_active() and layer.config.inference_fuse_tp_communication:
            return None

        has_attention = not isinstance(layer.self_attention, IdentityOp)
        has_cross_attention = not isinstance(layer.cross_attention, IdentityOp)
        has_mlp = not isinstance(layer.mlp, IdentityOp)

        if has_cross_attention or has_attention == has_mlp:
            return None

        if has_attention:
            output_with_bias, attn_norm_manager, residual = (
                layer._forward_self_attention_output_with_bias(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    inference_context=inference_context,
                    rotary_pos_emb=rotary_pos_emb,
                    packed_seq_params=packed_seq_params,
                    sequence_len_offset=sequence_len_offset,
                    mhc_recompute_manager=mhc_recompute_manager,
                )
            )
            output_with_bias = layer._group_offload_output_with_bias(
                output_with_bias, attn_norm_manager, forced_released_tensors=[residual]
            )
            return output_with_bias, None, layer.hidden_dropout, layer.config.bias_dropout_fusion

        output_with_bias, residual = layer._forward_mlp_output_with_bias(
            hidden_states,
            inference_context=inference_context,
            padding_mask=padding_mask,
            packed_seq_params=packed_seq_params,
            input_ids=input_ids,
            mhc_recompute_manager=mhc_recompute_manager,
        )
        if layer.recompute_pre_mlp_layernorm or (
            mhc_recompute_manager is not None and layer.mhc_checkpoint_pre_mlp_layernorm
        ):
            layer.pre_mlp_norm_checkpoint.discard_output_and_register_recompute(output_with_bias[0])
        if layer.mlp_norm_manager is not None:
            output_with_bias = layer._group_offload_output_with_bias(
                output_with_bias, layer.mlp_norm_manager, forced_released_tensors=[residual]
            )
            layer.mlp_norm_manager = None
        return output_with_bias, None, layer.hidden_dropout, layer.config.bias_dropout_fusion

    def forward_interface(self, hidden_states: Tensor, aux_inputs: AuxInputs) -> LayerOutput:
        """Map HybridStack inputs to the arguments shared by mHC forward and TE replay."""
        # Transitional glue until mHC calls layer cores directly. The wrapper must currently
        # decide whether to forward token IDs before entering the captured layer.
        if aux_inputs.recompute.residual_stream_context is not None:
            raise TypeError("Hybrid mHC uses mhc_recompute_manager for recomputation.")

        # Only custom layers and hash routers consume token IDs.
        input_ids = aux_inputs.input_ids
        if input_ids is not None and not self._is_custom_layer:
            router = getattr(getattr(self.inner_layer, "mlp", None), "router", None)
            if not getattr(router, "is_hash_layer", False):
                input_ids = None

        output, _ = self(
            hidden_states,
            attention_mask=aux_inputs.attention_mask,
            inference_context=aux_inputs.inference_context,
            rotary_pos_emb=aux_inputs.rotary.pos_emb,
            sequence_len_offset=aux_inputs.sequence_len_offset,
            packed_seq_params=aux_inputs.packed_seq_params,
            padding_mask=aux_inputs.padding_mask,
            packed_sequence_cp_metadata=aux_inputs.packed_sequence_cp_metadata,
            mhc_recompute_manager=aux_inputs.recompute.mhc_manager,
            input_ids=input_ids,
        )
        return output, LayerAuxOutputs()

    def _eager_forward(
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
        """Run the wrapped hybrid layer through one layer-boundary mHC update."""
        aggregated, h_res, h_post, residual = self.hyper_connection(
            hidden_states, mhc_recompute_manager=mhc_recompute_manager, return_residual=True
        )
        fast_path_result = self._call_inner_transformer_layer_without_local_bda(
            aggregated,
            attention_mask,
            inference_context,
            rotary_pos_emb,
            sequence_len_offset,
            packed_seq_params,
            padding_mask,
            input_ids,
            mhc_recompute_manager,
        )

        if fast_path_result is None:
            layer_output, context = self._call_inner_layer(
                aggregated,
                attention_mask,
                inference_context,
                rotary_pos_emb,
                sequence_len_offset,
                packed_seq_params,
                packed_sequence_cp_metadata,
                padding_mask,
                input_ids,
            )
            if self.config.fp32_residual_connection and aggregated.dtype != layer_output.dtype:
                aggregated = aggregated.to(layer_output.dtype)
            layer_output_with_bias = (layer_output - aggregated, None)
            dropout_prob = 0.0
            bias_dropout_fusion = False
        else:
            layer_output_with_bias, context, dropout_prob, bias_dropout_fusion = fast_path_result

        layer_output = layer_output_with_bias[0]
        if layer_output.shape != aggregated.shape:
            raise RuntimeError(
                "HyperConnectionHybridLayer requires wrapped branches to preserve "
                f"hidden-state shape. Got {tuple(layer_output.shape)} from wrapped branch "
                f"vs {tuple(aggregated.shape)} input."
            )

        hidden_states = self._apply_mhc_post(
            h_res,
            residual,
            h_post,
            layer_output_with_bias,
            dropout_prob=dropout_prob,
            bias_dropout_fusion=bias_dropout_fusion,
            mhc_recompute_manager=mhc_recompute_manager,
        )
        return hidden_states, context

    @copy_signature(_eager_forward)
    def forward(self, *args, **kwargs) -> Tuple[Tensor, Optional[Tensor]]:
        """Keep the layer's sharding hooks around graph replay."""
        if self._should_replay_in_forward():
            return self._te_cuda_graph_replay(*args, **kwargs)
        return self._eager_forward(*args, **kwargs)

    def _apply_mhc_post(
        self,
        h_res: Tensor,
        residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias: Tuple[Tensor, Optional[Tensor]],
        dropout_prob: float,
        bias_dropout_fusion: bool,
        mhc_recompute_manager=None,
    ) -> Tensor:
        """Expand the branch output back to n streams with H_res, H_post and bias-dropout-add."""
        is_last_in_recompute_block = bool(
            mhc_recompute_manager is not None
            and getattr(mhc_recompute_manager, "is_last_layer_in_recompute_block", False)
        )
        mhc_bda_manager = None if is_last_in_recompute_block else mhc_recompute_manager
        hidden_states = self.hyper_connection.fused_h_res_h_post_bda(
            h_res,
            residual,
            h_post,
            layer_output_with_bias,
            dropout_prob=dropout_prob,
            training=self.training,
            fused=bias_dropout_fusion,
            manager=mhc_bda_manager,
        )
        if (
            self.config.fp32_residual_connection
            and self.config.params_dtype is not None
            and hidden_states.dtype != self.config.params_dtype
        ):
            hidden_states = hidden_states.to(self.config.params_dtype)
        return hidden_states
