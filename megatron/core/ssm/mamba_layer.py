# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2024, Tri Dao, Albert Gu.

# Some of this code was adopted from https://github.com/state-spaces/mamba/
# This source code is licensed under the Apache license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, field
from inspect import signature
from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch import Tensor

from megatron.core.context_parallel.module import CPLayoutIntermediate, prepare_module_cp_input

try:
    from nemo.lens.helpers import managed_span as _otel_managed_span
except ImportError:
    from megatron.core.telemetry.fallbacks import managed_span as _otel_managed_span

from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import apply_prefix_mapping
from megatron.core.extensions.te_cuda_graphs import TECudaGraphMixin
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.ops.norm.torch_norm import LayerNormBuilder
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.context_parallel.chunkwise import PackedSequenceCPMetadata
from megatron.core.transformer.enums import CudaGraphModule, InferenceCudaGraphScope
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.layer_interface import AuxInputs, LayerAuxOutputs, LayerOutput
from megatron.core.transformer.module import (
    GraphableMegatronModule,
    TwoStageAttentionLayer,
    call_layer_for_bda,
    estimate_layer_flops,
)
from megatron.core.transformer.residual_connection import ResidualBranchInput
from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import deprecate_inference_params


@dataclass
class MambaLayerSubmodules:
    """
    Configuration class for specifying the submodules of a Mamba layer.

    This class defines the structure and default implementations for various
    components of a Mamba layer, allowing for flexible customization of the
    layer's architecture.

    Args:
        norm (Union[ModuleSpec, type]): Specification for the input layer normalization.
        mixer (Union[ModuleSpec, type]): Specification for the along-sequence mixing mechanism.
        mamba_bda (Union[ModuleSpec, type]): Specification for the bias-dropout-add operation
            after the mixer.
    """

    norm: LayerNormBuilder = IdentityOp
    mixer: Union[ModuleSpec, type] = IdentityOp
    mamba_bda: Union[ModuleSpec, type] = IdentityOp

    # Mapping for sharded tensor keys to be applied in `sharded_state_dict` method
    sharded_state_dict_keys_map: Dict[str, str] = field(default_factory=dict)


class TECudaGraphMambaLayerMixin(TECudaGraphMixin):
    """Declare the Mamba scope and its TE graph input restrictions."""

    def _te_cuda_graph_prepare_replay(self, hidden_states: Tensor, *args, **kwargs):
        """Reject inference contexts and prepare Mamba's tensor inputs for replay."""
        if args:
            positional_inputs = signature(self.forward).bind(hidden_states, *args).arguments
            positional_inputs.pop("hidden_states")
            kwargs = dict(**positional_inputs, **kwargs)
        assert kwargs.get('inference_context') is None, (
            "CUDA graph accepts only Tensor inputs. inference_context is excluded from input list. "
            "For inference cuda graph, please use cuda_graph_impl=local instead."
        )
        return super()._te_cuda_graph_prepare_replay(
            hidden_states, **{k: v for k, v in kwargs.items() if v is not None}
        )

    def is_graphable_for_scope(self, modules):
        """Return whether the requested TE graph scope includes this Mamba layer."""
        return not modules or CudaGraphModule.mamba in modules


class MambaLayer(TECudaGraphMambaLayerMixin, GraphableMegatronModule, TwoStageAttentionLayer):
    """
    A single Mamba layer.

    Mamba layer takes input with size [s, b, h] and returns an
    output of the same size.
    """

    #: Whether this layer class owns a wide-residual connection around its mixer.
    supports_wide_residual_connections: bool = False

    @property
    def cp_input_layout(self):
        """The mixer consumes the compute layout resolved in its configuration."""
        return self.config.linear_attention_cp_layout

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
        forward_grad_enabled: bool | None = None,
    ) -> float:
        """Use the mixer actually selected for this layer."""
        return estimate_layer_flops(
            self.mixer,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            include_backward=include_backward,
            forward_grad_enabled=forward_grad_enabled,
        )

    def __init__(
        self,
        config: TransformerConfig,
        submodules: MambaLayerSubmodules,
        layer_number: int = 1,
        pg_collection: ProcessGroupCollection = None,
        pp_layer_offset: int = 0,
        name: str | None = None,
        is_mtp_layer: bool = False,
    ):
        """Initialize Mamba Layer.

        Args:
            name (str | None): module instance name passed top-down from its paranet module
        """
        super().__init__(config)
        if (
            config.wide_residual is not None
            and not self.supports_wide_residual_connections
            and not is_mtp_layer
        ):
            raise ValueError(
                f"{type(self).__name__} does not implement wide-residual streams. Build the "
                "hybrid stack with WideResidualMambaLayer when wide_residual is configured."
            )
        assert pg_collection is not None, "pg_collection must be provided for MambaLayer"
        self.tp_group = pg_collection.tp
        self.pg_collection = pg_collection

        self.config = config
        self.submodules_config = submodules
        self.layer_number = layer_number
        self.is_mtp_layer = is_mtp_layer
        self.hidden_dropout = config.hidden_dropout
        self.mixer = build_module(
            submodules.mixer,
            self.config,
            d_model=self.config.hidden_size,
            layer_number=layer_number,
            pg_collection=pg_collection,
            pp_layer_offset=pp_layer_offset,
            name=(name + f".mixer") if name is not None else None,
        )
        self.norm = submodules.norm(
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )
        self.mamba_bda = build_module(submodules.mamba_bda)
        self.bias_dropout_add_exec_handler = torch.enable_grad

    def shared_prefix_unsupported(self) -> list[str]:
        """The hidden dropout this layer holds. One draw on a reused row would serve every
        sequence that reads it."""
        return ["hidden dropout"] if self.hidden_dropout > 0 else []

    def create_mcore_cudagraph_manager(self, config):
        """Register the mamba layer for cudagraphs."""
        assert self.config.cuda_graph_impl == "local"

        from megatron.core.transformer.cuda_graphs import CudaGraphManager

        if (
            not self.config.cuda_graph_modules
            and self.config.inference_cuda_graph_scope != InferenceCudaGraphScope.block
        ) or CudaGraphModule.mamba in self.config.cuda_graph_modules:
            self.cudagraph_manager = CudaGraphManager(config)

    def mamba_state_shapes_per_request(self) -> Tuple[Tuple[int], Tuple[int]]:
        """Returns the Mamba conv and ssm states shapes per request."""
        return self.mixer.mamba_state_shapes_per_request()

    def supports_two_stage_attention(self) -> bool:
        """Return whether the configured sequence mixer supports two-stage execution."""
        return (
            isinstance(self.mixer, TwoStageAttentionLayer)
            and self.mixer.supports_two_stage_attention()
        )

    def _prepare_mixer_input(self, hidden_states: Tensor) -> Tensor:
        """Convert a branch input to parameter precision and normalize it."""
        hidden_states = hidden_states.to(dtype=self.config.params_dtype)
        return apply_module(self.norm)(hidden_states)

    def _prepare_residual(self, hidden_states: Tensor) -> Tensor:
        """Preserve an ordinary residual stream in its configured dtype."""

        return hidden_states.float() if self.config.fp32_residual_connection else hidden_states

    def _apply_mixer_bda(self, mixer_out_with_bias, residual: Tensor) -> Tensor:
        """Apply the layer's bias-dropout-add tail to a projected mixer output."""

        with self.bias_dropout_add_exec_handler():
            return self.mamba_bda(training=self.training, fused=self.config.bias_dropout_fusion)(
                mixer_out_with_bias, residual, self.hidden_dropout
            )

    def _prepare_mixer_state(
        self,
        hidden_states: Tensor,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
    ) -> tuple[ResidualBranchInput, ResidualStreamRecomputeContext | None]:
        """Prepare the ordinary branch and its saved residual for the shared schedule.

        Subclasses choose their own local state and replay policy. Ordinary Mamba
        does not register residual-stream checkpoints, even when a context is supplied.
        """

        residual = self._prepare_residual(hidden_states)
        hidden_states = self._prepare_mixer_input(hidden_states)
        return ResidualBranchInput(hidden_states, residual), None

    def _apply_mixer_update(
        self,
        mixer_out_with_bias,
        state: Any,
        recompute_context: ResidualStreamRecomputeContext | None = None,
    ) -> Tensor:
        """Complete the ordinary mixer update using its saved residual."""

        return self._apply_mixer_bda(mixer_out_with_bias, state)

    def _pack_two_stage_output(self, ssm_output: Tensor, state: Any) -> tuple:
        """Keep the ordinary two-stage API's ``(ssm_output, residual)`` result."""

        return ssm_output, state

    def _call_with_aux_inputs(self, forward, hidden_states: Tensor, aux_inputs: AuxInputs):
        """Pass the layer's residual replay context along with the mixer inputs."""
        # Transitional glue until HybridStack and shortcuts call the mixer directly.
        # Both MambaLayer entry points still take the replay context as a named argument.
        return forward(
            hidden_states,
            inference_context=aux_inputs.inference_context,
            packed_seq_params=aux_inputs.packed_seq_params,
            packed_sequence_cp_metadata=aux_inputs.packed_sequence_cp_metadata,
            residual_stream_recompute_context=aux_inputs.recompute.residual_stream_context,
        )

    def forward_pre_attn_and_core_attn(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,  # Not used in MambaLayer
        inference_context: Optional[BaseInferenceContext] = None,
        rotary_pos_emb: Optional[Tensor] = None,  # Not used in MambaLayer
        sequence_len_offset: Optional[int] = None,  # Not used in MambaLayer
        padding_mask: Optional[Tensor] = None,  # Not used in MambaLayer
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        packed_sequence_cp_metadata: PackedSequenceCPMetadata | None = None,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, tuple[Tensor, ...]]:
        """Run normalization, input projection, and the selective SSM/SSD.

        Args:
            hidden_states (Tensor): Input tensor of shape [s, b, h] where s is sequence length,
                b is batch size, and h is hidden size.
            attention_mask (Tensor): Mask tensor for self-attention. Not used by this layer.
            inference_context (BaseInferenceContext, optional): Must be ``None`` because two-stage
                mixer execution is training-only.
            rotary_pos_emb (Tensor, optional): Rotary positional embeddings.

        Returns:
            Core SSM result and residual, followed by connection state for a connected layer.
            Pass the entire tuple to the layer's ``forward_post_core_attn`` method.
        """

        inference_context = deprecate_inference_params(inference_context, inference_params)
        assert inference_context is None, "Two-stage mixer execution does not support inference."

        prepared, _ = self._prepare_mixer_state(
            hidden_states, residual_stream_recompute_context=residual_stream_recompute_context
        )

        branch_input, packed_seq_params, cp_reverse = prepare_module_cp_input(
            self, prepared.branch_input, packed_seq_params, target_layout=self.cp_input_layout
        )
        # The split wrapper temporarily rebuilds AuxInputs after converting to the
        # mixer's CP layout so the mixer sees the updated packed sequence parameters.
        ssm_output = self.mixer.core_interface(
            branch_input,
            AuxInputs(
                packed_seq_params=packed_seq_params,
                packed_sequence_cp_metadata=packed_sequence_cp_metadata,
            ),
        )
        if cp_reverse is not None:
            ssm_output = CPLayoutIntermediate(ssm_output, cp_reverse)
        return self._pack_two_stage_output(ssm_output, prepared.state)

    def forward_post_core_attn(
        self,
        ssm_output: Tensor,
        residual: Tensor,
        inference_context: Optional[BaseInferenceContext] = None,
        padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Apply Mamba's output projection and the layer's residual-update hook."""

        del inference_context, padding_mask
        return self._apply_mixer_update(self._project_mixer_output(ssm_output), residual)

    def _project_mixer_output(self, ssm_output):
        """Project a split-call result and restore its residual boundary layout."""
        cp_reverse = None
        if isinstance(ssm_output, CPLayoutIntermediate):
            cp_reverse = ssm_output.converter
            ssm_output = ssm_output.value
        mixer_out_with_bias = self.mixer.forward_post_core_attn(ssm_output)
        if cp_reverse is not None:
            mixer_out_with_bias = cp_reverse.restore_output(mixer_out_with_bias)
        return mixer_out_with_bias

    def _get_residual_connection(self):
        """Return an optional architecture-owned connection around the Mamba mixer."""

        return None

    def forward_interface(self, hidden_states: Tensor, aux_inputs: AuxInputs) -> LayerOutput:
        """Return the hidden states after MambaLayer applies the mixer bias and residual."""
        # Transitional glue for MambaLayer's graph return format. HybridStack needs
        # only the activation because MambaLayer already applied the bias and residual.
        output = self._call_with_aux_inputs(self, hidden_states, aux_inputs)
        return (output[0] if isinstance(output, tuple) else output), LayerAuxOutputs()

    def forward(
        self,
        # PyTorch full-backward hooks only track positional inputs. Pass the
        # activation positionally so MFSDP can release weights promptly.
        hidden_states: Tensor,
        /,
        attention_mask: Optional[Tensor] = None,  # Not used in MambaLayer
        inference_context: Optional[BaseInferenceContext] = None,
        rotary_pos_emb: Optional[Tensor] = None,  # Not used in MambaLayer
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        packed_sequence_cp_metadata: PackedSequenceCPMetadata | None = None,
    ):
        """
        Perform a forward pass through the Mamba layer.

        This method implements the core computation of a Mamba layer, including
        the convolution and the selective SSM/SSD.

        Args:
            hidden_states (Tensor): Input tensor of shape [s, b, h] where s is sequence length,
                b is batch size, and h is hidden size.
            attention_mask (Tensor): Mask tensor for self-attention. Not used by this layer.
            inference_context (BaseInferenceContext, optional): Parameters for inference-time
                optimizations.
            rotary_pos_emb (Tensor, optional): Rotary positional embeddings.
            packed_sequence_cp_metadata (PackedSequenceCPMetadata, optional): Rank-local
                packed-sequence metadata for chunkwise CP.
            residual_stream_recompute_context (ResidualStreamRecomputeContext, optional):
                Call-local ordered replay state for a configured residual connection.

        Returns:
            output (Tensor): Transformed hidden states of shape [s, b, h].
        """

        inference_context = deprecate_inference_params(inference_context, inference_params)

        # Whole-layer + mixer lens spans, mirroring transformer_layer.py so the hybrid
        # model's Mamba layers aren't a blind spot in the per-layer breakdown (they were
        # ~34s of uninstrumented first-iteration warmup). No-op unless the 'layer' span
        # group is enabled, so zero cost on normal runs.
        with _otel_managed_span(
            'layer', 'megatron.layer.forward', **{'megatron.layer_number': self.layer_number}
        ):
            prepared, recompute_context = self._prepare_mixer_state(
                hidden_states, residual_stream_recompute_context=residual_stream_recompute_context
            )

            # Mamba mixer: conv + selective SSM/SSD -- the compute block, analog of the
            # transformer layer's self_attention/mlp (this is where the SSD kernel autotune
            # lands on the first pass).
            with _otel_managed_span('layer', 'megatron.layer.mamba'):
                branch_input, packed_seq_params, cp_reverse = prepare_module_cp_input(
                    self,
                    prepared.branch_input,
                    packed_seq_params,
                    target_layout=self.cp_input_layout,
                    inference_context=inference_context,
                )
                # Transitional glue while MambaLayer owns the residual add. The mixer
                # takes AuxInputs, but the local BDA still expects an output and bias.
                mixer_out_with_bias = call_layer_for_bda(
                    self.mixer,
                    branch_input,
                    AuxInputs(
                        inference_context=inference_context,
                        packed_seq_params=packed_seq_params,
                        packed_sequence_cp_metadata=packed_sequence_cp_metadata,
                    ),
                )

            if cp_reverse is not None:
                mixer_out_with_bias = cp_reverse.restore_output(mixer_out_with_bias)
            hidden_states = self._apply_mixer_update(
                mixer_out_with_bias, prepared.state, recompute_context=recompute_context
            )
            if (
                recompute_context is not None
                and self.config.residual_stream_recompute_num_layers == 1
            ):
                recompute_context.finalize(hidden_states)
            return hidden_states

    def backward_dw(self):
        """Compute the delayed weight gradients of the mixer's linear projections.

        Lets the hybrid EP-overlap schedule plan register a Mamba pre-layer's wgrad
        alongside attention/GDN pre-layers, so the schedule node iterates a uniform set
        of callables.
        """
        self.mixer.backward_dw()

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """
        Generate a sharded state dictionary for the mamba layer.

        Args:
            prefix (str, optional): Prefix to be added to all keys in the state dict.
            sharded_offsets (tuple, optional): Tuple of sharding offsets.
            metadata (Optional[dict], optional): Additional metadata for sharding.

        Returns:
            ShardedStateDict: A dictionary containing the sharded state of the mamba layer.
        """
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        prefixed_map = {
            f'{prefix}{k}': f'{prefix}{v}'
            for k, v in self.submodules_config.sharded_state_dict_keys_map.items()
        }
        if prefixed_map:
            apply_prefix_mapping(sharded_state_dict, prefixed_map)
        return sharded_state_dict

    def _should_call_local_cudagraph(self, *args, **kwargs):
        """
        Check if we should call the local cudagraph path.
        """
        # Training and validation mode CUDA graphs.
        if (
            hasattr(self, 'cudagraph_manager')
            and kwargs.get('inference_context') is None
            and not torch.is_inference_mode_enabled()  # for inference eager dummy_forward
        ):
            return True
        elif InferenceMode.is_active() and (
            hasattr(self, 'cudagraph_manager')
            and kwargs.get('attention_mask') is None
            and kwargs.get('inference_context') is not None
            and not self.config.cuda_graph_modules  # empty-list = per-layer CUDA graphs
        ):
            context = kwargs['inference_context']
            using_cuda_graph = (context.is_static_batching() and context.is_decode_only()) or (
                not context.is_static_batching() and context.using_cuda_graph_this_step()
            )
            return using_cuda_graph
        return False
