# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Transformer layer specialization for manifold-constrained hyper-connections."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch import Tensor

try:
    from nemo.lens.helpers import managed_span as _otel_managed_span
except ImportError:
    from megatron.core.telemetry.fallbacks import managed_span as _otel_managed_span

from megatron.core import tensor_parallel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.cuda_graphs import is_graph_capturing
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.hyper_connection import (
    HyperConnectionExecutionContext,
    HyperConnectionResidualConnection,
)
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.residual_connection import (
    ResidualBranchOutput,
    ResidualConnection,
    ResidualConnectionState,
)
from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.transformer_layer_mixins import (
    TECudaGraphHyperConnectionTransformerLayerMixin,
)
from megatron.core.typed_torch import apply_module
from megatron.core.utils import (
    deprecate_inference_params,
    make_viewless_tensor,
    nvtx_range_pop,
    nvtx_range_push,
)

if TYPE_CHECKING:
    from megatron.core.tensor_parallel.random import MHCCheckpointManager


class HyperConnectionTransformerLayer(
    TECudaGraphHyperConnectionTransformerLayerMixin, TransformerLayer
):
    """A transformer layer with Manifold-Constrained Hyper-Connections (mHC).

    Extends TransformerLayer by adding hyper connection modules around each active
    self-attention or MLP branch. The n-stream hidden states are aggregated before each
    branch and expanded back afterwards using learned mappings (H_pre, H_post, H_res).

    Replay uses the shared residual-stream recompute contract, accepting
    ``ResidualStreamRecomputeContext`` via ``residual_stream_recompute_context``.
    The deprecated ``mhc_recompute_manager`` keyword is still converted to a context.

    Cross-attention hyper connection is not supported.
    """

    supports_mhc_connections: bool = True

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerLayerSubmodules,
        layer_number: int = 1,
        hidden_dropout: Optional[float] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        vp_stage: Optional[int] = None,
        pp_layer_offset: Optional[int] = None,
        is_mtp_layer: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            hidden_dropout=hidden_dropout,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
            pp_layer_offset=pp_layer_offset,
            is_mtp_layer=is_mtp_layer,
            name=name,
        )

        if submodules.cross_attention_hyper_connection is not IdentityOp:
            raise ValueError(
                "HyperConnectionTransformerLayer does not support cross-attention "
                "hyper connections. Use IdentityOp for cross_attention_hyper_connection."
            )

        has_attention, has_mlp = self._validate_residual_branch_layout()
        if not has_attention and not has_mlp:
            raise ValueError("HyperConnectionTransformerLayer requires an attention or MLP branch.")

        for active, owner_spec, stage in (
            (has_attention, submodules.self_attention_hyper_connection, "self-attention"),
            (has_mlp, submodules.mlp_hyper_connection, "MLP"),
        ):
            if active and owner_spec is IdentityOp:
                raise ValueError(f"The active {stage} branch requires a hyper connection module.")
            if not active and owner_spec is not IdentityOp:
                raise ValueError(
                    f"The inactive {stage} branch requires an identity hyper connection."
                )

        self.self_attention_hyper_connection = None
        self.residual_read_self_attn = None
        self.residual_write_self_attn = None
        if has_attention:
            self.self_attention_hyper_connection = build_module(
                submodules.self_attention_hyper_connection,
                config=self.config,
                layer_number=self.layer_number,
            )
            self.residual_read_self_attn = HyperConnectionResidualConnection(
                self.config, operation="read", use_input_residual=True
            )
            self.residual_write_self_attn = HyperConnectionResidualConnection(
                self.config, operation="write"
            )

        self.mlp_hyper_connection = None
        self.residual_read_mlp = None
        self.residual_write_mlp = None
        if has_mlp:
            self.mlp_hyper_connection = build_module(
                submodules.mlp_hyper_connection, config=self.config, layer_number=self.layer_number
            )
            self.residual_read_mlp = HyperConnectionResidualConnection(
                self.config, operation="read", use_input_residual=True
            )
            self.residual_write_mlp = HyperConnectionResidualConnection(
                self.config, operation="write"
            )

        # The shared TransformerLayer schedule carries each read's input as its residual.
        # The dedicated two-stage forward reads through the same adapters but carries the
        # owner's residual view, as its split CUDA Graph replay does, so eager and replayed
        # stages share the same BroadcastTensorFused residual gradient.

        # mHC has always bypassed this legacy hook, which cannot carry residual state.
        self._legacy_forward_post_mlp = None

        # Replay state for the current public call only (set and cleared in __call__). Deferred
        # local CUDA-graph capture bypasses __call__ after the block was finalized, so it sees
        # None and runs mHC eagerly, like TE capture.
        self._mhc_recompute_context: ResidualStreamRecomputeContext | None = None
        # The mHC split and EP-overlap replay paths read the manager rather than the context.
        # __call__ keeps it in sync; schedule-driven callers that bypass __call__ install it.
        self._mhc_recompute_manager: Optional[MHCCheckpointManager] = None
        self._validate_mhc_recompute_attn_cuda_graph_split()
        if self.config.cuda_graph_impl == "local":
            if self.is_moe_layer and {
                CudaGraphModule.moe,
                CudaGraphModule.moe_router,
                CudaGraphModule.moe_preprocess,
            }.intersection(self.config.cuda_graph_modules):
                raise NotImplementedError(
                    "HyperConnectionTransformerLayer does not support local partial-MoE CUDA "
                    "graph scopes. Transformer Engine capture retains the mHC MoE paths."
                )
            # GraphableMegatronModule runs before the MLP is built; decide again now
            # that the actual dense/MoE layer type is known.
            self.create_mcore_cudagraph_manager(self.config)

    def _uses_mhc_recompute_attn_cuda_graph_split(self) -> bool:
        """Whether the graph starts after eager mHC aggregation.

        This first production slice deliberately supports one exact scope.  It
        keeps the mHC producer and post-processing eager while capturing only
        the dense attention consumer, so ``CheckpointWithoutOutput`` remains a
        real eager checkpoint rather than being bypassed during graph capture.
        """
        from megatron.core.transformer.mhc_recompute import uses_mhc_recompute_attn_cuda_graph_split

        return uses_mhc_recompute_attn_cuda_graph_split(self.config)

    def _validate_mhc_recompute_attn_cuda_graph_split(self) -> None:
        """Reject the variants the direct-write arena provably cannot represent.

        Deliberately short. Only conditions with a mechanism in this file are
        rejected here; "not yet exercised" is not a reason to fail a user's
        configuration. An earlier revision of this PR rejected FP4, non-BF16,
        non-mxfp8 FP8 recipes, fine-grained activation offloading, delayed
        weight-gradient compute, MoE without EP overlap and an unfused input
        layernorm on exactly that basis, which left the feature reachable by
        almost nothing. Those are left to the guards that already own them --
        the split's own constraints, attention-scope offloading included, live
        with ``mhc_recompute_attn_cuda_graph_split`` in TransformerConfig and
        apply only when that switch is set, and delayed wgrad in particular is
        *supported*: the capture-order bookkeeping extends a sample's liveness
        window across its wgrad entry.

        What actually protects this path is enforced at runtime and fails loudly:
        ``MHCRecomputeArenaSlot.validate_output`` checks that the producer
        direct-wrote the captured address, and
        ``TECudaGraphHelper._validate_mhc_static_hidden_inputs`` checks that
        aliased static inputs have disjoint liveness windows.
        """
        if not self._uses_mhc_recompute_attn_cuda_graph_split():
            return

        if not isinstance(self.cross_attention, IdentityOp):
            # A captured cross-attention adds a context output, and
            # _replay_mhc_attention_consumer accepts exactly one attention output
            # plus an optional bias. Rejecting here turns a mid-capture
            # RuntimeError into a config-time message.
            raise ValueError(
                "mHC recompute with attention-only TE CUDA Graphs cannot represent "
                "cross-attention: its context output exceeds the split's graph "
                "output arity."
            )

    def __call__(self, *args, **kwargs):
        # Remove the context from kwargs because CUDA graphs cannot accept its live manager.
        # The residual and norm hooks read it from the layer while this call runs.
        context = kwargs.pop("residual_stream_recompute_context", None)
        legacy_manager = kwargs.pop("mhc_recompute_manager", None)
        if legacy_manager is not None:
            # Deprecated entry point: snapshot the manager's mutable block-end flag.
            if context is not None:
                raise ValueError(
                    "Pass residual_stream_recompute_context or the deprecated "
                    "mhc_recompute_manager, not both."
                )
            warnings.warn(
                "HyperConnectionTransformerLayer's mhc_recompute_manager keyword is deprecated "
                "and will be removed in a future release. Pass "
                "residual_stream_recompute_context=ResidualStreamRecomputeContext(manager, "
                "is_block_end) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            context = ResidualStreamRecomputeContext(
                legacy_manager, is_block_end=legacy_manager.is_last_layer_in_recompute_block
            )
        self._mhc_recompute_context = context
        self._mhc_recompute_manager = context.manager if context is not None else None
        try:
            return super().__call__(*args, **kwargs)
        finally:
            self._mhc_recompute_context = None
            self._mhc_recompute_manager = None

    def _residual_recompute_context(
        self, *, is_mlp: bool = False
    ) -> ResidualStreamRecomputeContext | None:
        """Only the last configured residual write preserves the layer's block-end flag."""
        context = self._mhc_recompute_context
        if context is None and self._mhc_recompute_manager is not None:
            # Schedule-driven callers install the manager directly and bypass __call__.
            manager = self._mhc_recompute_manager
            context = ResidualStreamRecomputeContext(
                manager, is_block_end=getattr(manager, "is_last_layer_in_recompute_block", False)
            )
        if context is None or self._is_last_residual_write(is_mlp=is_mlp):
            return context
        return ResidualStreamRecomputeContext(context.manager, is_block_end=False)

    @property
    def _is_single_stage(self) -> bool:
        """Whether only one of the attention and MLP stages has a hyper connection."""
        return self.self_attention_hyper_connection is None or self.mlp_hyper_connection is None

    def _uses_residual_adapters(self, mhc_recompute_manager) -> bool:
        """Whether a two-stage eager stage routes through the residual read/write adapters.

        The adapters derive replay state from the manager installed for this layer call.
        Schedule-driven callers that pass a different manager keep the direct owner calls.
        """
        return mhc_recompute_manager is getattr(self, "_mhc_recompute_manager", None)

    def supports_two_stage_attention(self) -> bool:
        """mHC layers run only through ``__call__``, where their replay state enters.

        The split two-stage entry points bypass it, so attention-only mHC layers must not
        advertise them (for example, to Shortcut MoE grouping).
        """
        return False

    def get_layer_static_inputs(self, seq_length, micro_batch_size):
        """Use hidden-size graph inputs for the attention-only mHC split.

        The mixin produces n-stream hidden_states of shape [s, b, n*C]. The split's captured
        callable begins at the attention consumer, after the eager mHC producer has reduced
        the n streams to one hidden-size tensor, so it keeps the base layer's static inputs.
        """
        if self._uses_mhc_recompute_attn_cuda_graph_split():
            return super(
                TECudaGraphHyperConnectionTransformerLayerMixin, self
            ).get_layer_static_inputs(seq_length, micro_batch_size)
        return super().get_layer_static_inputs(seq_length, micro_batch_size)

    def create_mcore_cudagraph_manager(self, config):
        """Create only CUDA graph managers compatible with this mHC layer."""
        # The first call comes from GraphableMegatronModule before TransformerLayer has
        # constructed self.mlp and set self.is_moe_layer.
        if not hasattr(self, "mlp"):
            return

        if self.is_moe_layer:
            # Whole-layer and MLP-scope graphs would capture dynamic MoE dispatch. Mixed
            # models may still request MLP graphs globally, so leave only this MoE layer eager.
            # An MLP-only MoE layer has no attention branch for an attn scope to graph, and
            # the base MLP branch would reject it.
            if (
                not config.cuda_graph_modules
                or (
                    CudaGraphModule.mlp in config.cuda_graph_modules
                    and CudaGraphModule.attn not in config.cuda_graph_modules
                )
                or isinstance(self.self_attention, IdentityOp)
            ):
                return

        super().create_mcore_cudagraph_manager(config)

    def _get_submodules_under_cudagraphs(self):
        """Add the mHC split and MoE-scope hooks to the mixin's hyper connection modules.

        Hyper connection parameters (mapping_proj, alpha_*, bias) need manual pre-forward
        hooks during CUDA graph replay so that parameter all-gathers are triggered.
        """
        if self._uses_mhc_recompute_attn_cuda_graph_split():
            # mHC pre/post run eagerly and therefore receive ordinary hooks.
            # Registering them as graph-owned modules would trigger duplicate
            # manual hooks during replay.
            return [self.input_layernorm, self.self_attention]

        submodules = super()._get_submodules_under_cudagraphs()
        # The moe and moe_router graphs also capture the MLP hyper connection.
        if (
            self.is_moe_layer
            and self.mlp_hyper_connection is not None
            and {CudaGraphModule.moe, CudaGraphModule.moe_router}.intersection(
                self.config.cuda_graph_modules
            )
            # The mixin already lists it for moe_router; register its replay hooks once.
            and not any(module is self.mlp_hyper_connection for module in submodules)
        ):
            submodules.append(self.mlp_hyper_connection)
        return submodules

    def forward(self, *args, **kwargs):
        """Forward pass with MHC recompute manager support."""
        kwargs.pop("dynamic_inference_decode_only", None)
        kwargs.pop("_called_from_hybrid_mhc_wrapper", None)

        if self._is_single_stage:
            # A single-stage layer has no fused attention+MLP mHC path. Run the inherited
            # forward: its residual read/write hooks apply the active stage's hyper
            # connection and leave the inactive identity stage untouched.
            return super().forward(*args, _called_from_hybrid_mhc_wrapper=True, **kwargs)

        mhc_recompute_manager = getattr(self, '_mhc_recompute_manager', None)

        with _otel_managed_span(
            'layer', 'megatron.layer.forward', **{'megatron.layer_number': self.layer_number}
        ):
            hidden_states, context = self._forward_attention(
                *args, mhc_recompute_manager=mhc_recompute_manager, **kwargs
            )

            with _otel_managed_span('layer', 'megatron.layer.mlp'):
                output = self._forward_mlp(
                    hidden_states,
                    kwargs.get("inference_context", None),
                    padding_mask=kwargs.get("padding_mask", None),
                    input_ids=kwargs.get("input_ids", None),
                    packed_seq_params=kwargs.get("packed_seq_params", None),
                    mhc_recompute_manager=mhc_recompute_manager,
                )
            return output, context

    def _forward_mhc_attention_cuda_graph_consumer(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        rotary_pos_cos: Optional[Tensor] = None,
        rotary_pos_sin: Optional[Tensor] = None,
        rotary_pos_cos_sin: Optional[Tensor] = None,
        attention_bias: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[Tensor] = None,
        **_unused_kwargs,
    ):
        """Captured input-layernorm/self-attention consumer for split mHC.

        ``hidden_states`` is the one-stream aggregate produced eagerly by mHC.
        mHC mapping, aggregation, post-processing, and the MLP intentionally stay
        outside this callable so their checkpoint registrations execute at every
        logical microbatch rather than only during CUDA Graph warmup.
        """
        input_layernorm_output = self.input_layernorm(hidden_states)
        attention_output_with_bias = self.self_attention(
            input_layernorm_output,
            attention_mask=attention_mask,
            inference_context=None,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
        )
        if (
            not isinstance(attention_output_with_bias, tuple)
            or len(attention_output_with_bias) != 2
        ):
            raise TypeError(
                "mHC attention-only CUDA Graph expects self-attention to return "
                "(output, optional_bias)"
            )

        attention_output, output_bias = attention_output_with_bias
        if output_bias is None:
            return (attention_output,)
        return attention_output, output_bias

    def _te_cuda_graph_capture(self, *args, **kwargs):
        """Capture only the attention consumer for the split mHC path.

        This GPT layer is itself the top-level TE graph callable. HybridStack instead wraps
        plain ``TransformerLayer`` instances in ``HyperConnectionHybridLayer``, so no outer
        wrapper calls this subclass's ``_te_cuda_graph_capture_impl``. If that topology changes,
        this subclass must override the implementation entry point as well.
        """
        if not self._uses_mhc_recompute_attn_cuda_graph_split():
            return super()._te_cuda_graph_capture(*args, **kwargs)

        self._reconstruct_packed_graph_inputs(kwargs)
        return self._forward_mhc_attention_cuda_graph_consumer(*args, **kwargs)

    def _forward_mhc_attention_post_cuda_graph(
        self,
        attention_output_with_bias,
        self_attn_h_res,
        residual,
        self_attn_hc_h_post,
        context=None,
        context_mask=None,
        inference_context=None,
        mhc_recompute_manager=None,
    ):
        """Run eager mHC post-processing after attention graph replay."""
        nvtx_range_push(suffix="self_attention_fused_h_res_h_post_bda")
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.self_attention_hyper_connection.fused_h_res_h_post_bda(
                self_attn_h_res,
                residual,
                self_attn_hc_h_post,
                attention_output_with_bias,
                self.hidden_dropout,
                self.training,
                self.config.bias_dropout_fusion,
                mhc_recompute_manager,
            )
        nvtx_range_pop(suffix="self_attention_fused_h_res_h_post_bda")

        # HyperConnectionTransformerLayer does not support a hyper-connected
        # cross-attention branch, but preserve the existing IdentityOp-compatible
        # layer flow here so output semantics remain unchanged.
        residual = hidden_states
        pre_cross_attn_layernorm_output = self.pre_cross_attn_layernorm(hidden_states)
        attention_output_with_bias = self.cross_attention(
            pre_cross_attn_layernorm_output,
            attention_mask=context_mask,
            key_value_states=context,
            inference_context=inference_context,
        )
        if isinstance(attention_output_with_bias, dict) and "context" in attention_output_with_bias:
            context = attention_output_with_bias["context"]
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.cross_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )

        return hidden_states, context

    def _forward_attention(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        rotary_pos_cos: Optional[Tensor] = None,
        rotary_pos_sin: Optional[Tensor] = None,
        rotary_pos_cos_sin: Optional[Tensor] = None,
        attention_bias: Optional[Tensor] = None,
        inference_context: Optional[Any] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        input_ids: Optional[Tensor] = None,
        mhc_recompute_manager: Optional['MHCCheckpointManager'] = None,
        *,
        strict_runtime_validation: Optional[bool] = None,
        inference_params: Optional[Any] = None,
    ):
        """Forward attention with hyper connection pre/post processing on self-attention."""
        inference_context = deprecate_inference_params(inference_context, inference_params)
        if self._is_single_stage:
            # The inherited forward dispatches here; keep it on the inherited schedule.
            return super()._forward_attention(
                hidden_states,
                attention_mask=attention_mask,
                context=context,
                context_mask=context_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                attention_bias=attention_bias,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                padding_mask=padding_mask,
                input_ids=input_ids,
                strict_runtime_validation=strict_runtime_validation,
            )

        nvtx_range_push(suffix="self_attention_hyper_connection")
        use_residual_adapters = self._uses_residual_adapters(mhc_recompute_manager)
        if use_residual_adapters:
            hidden_states, (residual, self_attn_h_res, self_attn_hc_h_post) = (
                self._read_residual_connection(
                    self.residual_read_self_attn,
                    hidden_states,
                    is_mlp=False,
                    recompute_context=None,
                    owner_residual_view=True,
                )
            )
        else:
            hidden_states, self_attn_h_res, self_attn_hc_h_post, residual = (
                self.self_attention_hyper_connection(
                    hidden_states, mhc_recompute_manager=mhc_recompute_manager, return_residual=True
                )
            )
        nvtx_range_pop(suffix="self_attention_hyper_connection")

        # Optional Input Layer norm
        checkpoint_input_layernorm = self.recompute_input_layernorm or (
            mhc_recompute_manager is not None and self.mhc_checkpoint_input_layernorm
        )
        attn_norm_manager = self.off_interface(self.offload_attn_norm, hidden_states, "attn_norm")
        if checkpoint_input_layernorm:
            self.input_layernorm_checkpoint = tensor_parallel.CheckpointWithoutOutput(
                ckpt_manager=mhc_recompute_manager
            )
            with attn_norm_manager as hidden_states:
                input_layernorm_output = self.input_layernorm_checkpoint.checkpoint(
                    self.input_layernorm, hidden_states
                )
        else:
            with attn_norm_manager as hidden_states:
                input_layernorm_output = self.input_layernorm(hidden_states)

        input_layernorm_output = self._reject_residual_returning_norm(
            input_layernorm_output, "input_layernorm"
        )

        runtime_validation_kwargs = {}
        if strict_runtime_validation is not None and getattr(
            self.self_attention, "supports_strict_runtime_validation", False
        ):
            runtime_validation_kwargs["strict_runtime_validation"] = strict_runtime_validation

        # Self attention.
        nvtx_range_push(suffix="self_attention")
        attention_output_with_bias = self.self_attention(
            input_layernorm_output,
            attention_mask=attention_mask,
            inference_context=inference_context,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            **runtime_validation_kwargs,
        )
        nvtx_range_pop(suffix="self_attention")

        if checkpoint_input_layernorm:
            self.input_layernorm_checkpoint.discard_output_and_register_recompute(
                attention_output_with_bias[0]
            )

        nvtx_range_push(suffix="self_attention_fused_h_res_h_post_bda")
        with self.bias_dropout_add_exec_handler():
            if use_residual_adapters:
                hidden_states = self._write_residual_connection(
                    self.residual_write_self_attn,
                    attention_output_with_bias,
                    (residual, self_attn_h_res, self_attn_hc_h_post),
                    is_mlp=False,
                    recompute_context=None,
                )
            else:
                hidden_states = self.self_attention_hyper_connection.fused_h_res_h_post_bda(
                    self_attn_h_res,
                    residual,
                    self_attn_hc_h_post,
                    attention_output_with_bias,
                    self.hidden_dropout,
                    self.training,
                    self.config.bias_dropout_fusion,
                    mhc_recompute_manager,
                )
        nvtx_range_pop(suffix="self_attention_fused_h_res_h_post_bda")

        hidden_states = attn_norm_manager.group_offload(hidden_states)

        # Cross-attention (no hyper connection support).
        residual = hidden_states
        pre_cross_attn_layernorm_output = self.pre_cross_attn_layernorm(hidden_states)

        attention_output_with_bias = self.cross_attention(
            pre_cross_attn_layernorm_output,
            attention_mask=context_mask,
            key_value_states=context,
            inference_context=inference_context,
        )

        if isinstance(attention_output_with_bias, dict) and "context" in attention_output_with_bias:
            context = attention_output_with_bias["context"]

        with self.bias_dropout_add_exec_handler():
            hidden_states = self.cross_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )

        return hidden_states, context

    def _forward_mlp(
        self,
        hidden_states,
        inference_context=None,
        padding_mask=None,
        input_ids=None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        mhc_recompute_manager: Optional['MHCCheckpointManager'] = None,
    ):
        """Forward MLP with hyper connection pre/post processing."""
        if self._is_single_stage:
            # The inherited forward dispatches here; keep it on the inherited schedule.
            return super()._forward_mlp(
                hidden_states,
                inference_context,
                padding_mask=padding_mask,
                packed_seq_params=packed_seq_params,
                input_ids=input_ids,
            )
        recompute_context = getattr(self, "_mhc_recompute_context", None)
        if recompute_context is not None and recompute_context.manager is mhc_recompute_manager:
            # TransformerBlock carries the block-end flag on the residual-stream recompute
            # context and no longer sets it on the shared manager.
            is_last_in_recompute_block = recompute_context.is_block_end
        else:
            # Schedule-driven callers bypass __call__ and set the manager's flag directly.
            is_last_in_recompute_block = bool(
                mhc_recompute_manager is not None
                and getattr(mhc_recompute_manager, "is_last_layer_in_recompute_block", False)
            )
        mhc_mlp_bda_manager = None if is_last_in_recompute_block else mhc_recompute_manager

        nvtx_range_push(suffix="mlp_hyper_connection")
        use_residual_adapters = self._uses_residual_adapters(mhc_recompute_manager)
        if use_residual_adapters:
            hidden_states, (residual, mlp_h_res, mlp_hc_h_post) = self._read_residual_connection(
                self.residual_read_mlp,
                hidden_states,
                is_mlp=True,
                recompute_context=None,
                owner_residual_view=True,
            )
        else:
            hidden_states, mlp_h_res, mlp_hc_h_post, residual = self.mlp_hyper_connection(
                hidden_states, mhc_recompute_manager=mhc_recompute_manager, return_residual=True
            )
        nvtx_range_pop(suffix="mlp_hyper_connection")
        # mHC aggregation upcasts the single-stream MLP input to fp32 for numerical
        # stability of the mixing weights, and that fp32 propagates through the residual
        # stream. MoE layers absorb it in their own routing dtype handling, but a dense
        # MLP feeds it straight into a low-precision TE layer whose fused layernorm weight
        # is in params_dtype, so restore params_dtype for dense (non-MoE) layers.
        if not self.is_moe_layer and hidden_states.dtype != self.config.params_dtype:
            hidden_states = hidden_states.to(self.config.params_dtype)

        # Optional Layer norm post the cross-attention.
        checkpoint_pre_mlp_layernorm = self.recompute_pre_mlp_layernorm or (
            mhc_recompute_manager is not None and self.mhc_checkpoint_pre_mlp_layernorm
        )
        self.mlp_norm_manager = self.off_interface(self.offload_mlp_norm, hidden_states, "mlp_norm")
        if checkpoint_pre_mlp_layernorm:
            self.pre_mlp_norm_checkpoint = tensor_parallel.CheckpointWithoutOutput(
                ckpt_manager=mhc_recompute_manager
            )
            with self.mlp_norm_manager as hidden_states:
                pre_mlp_layernorm_output = self.pre_mlp_norm_checkpoint.checkpoint(
                    self.pre_mlp_layernorm, hidden_states
                )
        else:
            with self.mlp_norm_manager as hidden_states:
                pre_mlp_layernorm_output = self.pre_mlp_layernorm(hidden_states)

        pre_mlp_layernorm_output = self._reject_residual_returning_norm(
            pre_mlp_layernorm_output, "pre_mlp_layernorm"
        )
        pre_mlp_layernorm_output, padding_mask, input_ids, moe_unflatten_mbs = (
            self._maybe_unflatten_for_moe(
                pre_mlp_layernorm_output, padding_mask, input_ids, packed_seq_params
            )
        )
        mlp_output_with_bias = self._run_mlp(
            pre_mlp_layernorm_output,
            residual,
            padding_mask,
            inference_context,
            input_ids=input_ids,
            packed_seq_params=packed_seq_params,
        )
        if moe_unflatten_mbs is not None:
            output, bias = mlp_output_with_bias
            output = self._maybe_reflatten_from_moe(output, packed_seq_params, moe_unflatten_mbs)
            mlp_output_with_bias = (output, bias)

        # During TE CUDA graph partial MoE capture, skip HC post-processing and return
        # intermediate outputs + HC state. The post-processing will be done during replay.
        if (
            self.is_moe_layer
            and self.config.cuda_graph_impl == "transformer_engine"
            and self.training
            and is_graph_capturing()
            and CudaGraphModule.moe_router in self.config.cuda_graph_modules
        ):
            if self.recompute_pre_mlp_layernorm or (
                mhc_recompute_manager is not None and self.mhc_checkpoint_pre_mlp_layernorm
            ):
                for tensor in mlp_output_with_bias:
                    self.pre_mlp_norm_checkpoint.discard_output_and_register_recompute(tensor)
            # Append HC state (mlp_hc_h_post, mlp_h_res, residual) for replay.
            return list(mlp_output_with_bias) + [mlp_hc_h_post, mlp_h_res, residual]

        return self._forward_post_mlp_with_fused_hyper_connection(
            mlp_output_with_bias,
            mlp_h_res,
            residual,
            mlp_hc_h_post,
            mhc_mlp_bda_manager,
            use_residual_adapter=use_residual_adapters,
        )

    def _forward_mhc_mlp_post_core(
        self,
        mlp_output_with_bias,
        mlp_h_res,
        residual,
        mlp_hc_h_post,
        mhc_mlp_bda_recompute_manager: Optional['MHCCheckpointManager'] = None,
    ):
        """Run the fused mHC post-MLP H_res/H_post/BDA computation."""
        nvtx_range_push(suffix="mlp_fused_h_res_h_post_bda")
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.mlp_hyper_connection.fused_h_res_h_post_bda(
                mlp_h_res,
                residual,
                mlp_hc_h_post,
                mlp_output_with_bias,
                self.hidden_dropout,
                self.training,
                self.config.bias_dropout_fusion,
                mhc_mlp_bda_recompute_manager,
            )
        nvtx_range_pop(suffix="mlp_fused_h_res_h_post_bda")
        return hidden_states

    def _forward_mhc_mlp_post(
        self,
        mlp_output,
        mlp_h_res,
        residual,
        mlp_hc_h_post,
        mhc_mlp_bda_recompute_manager: Optional['MHCCheckpointManager'] = None,
    ):
        """Run mHC post-MLP fused H_res/H_post/BDA without MLP norm offload."""
        return self._forward_mhc_mlp_post_core(
            (mlp_output, None), mlp_h_res, residual, mlp_hc_h_post, mhc_mlp_bda_recompute_manager
        )

    def _forward_post_mlp_with_fused_hyper_connection(
        self,
        mlp_output_with_bias,
        mlp_h_res,
        residual,
        mlp_hc_h_post,
        mhc_mlp_bda_recompute_manager: Optional['MHCCheckpointManager'] = None,
        *,
        use_residual_adapter: bool = False,
    ):
        """
        Perform operations after the MLP computation with fused hyper connection kernel.

        This method uses the fused kernel combining apply_h_res, apply_h_post and bias-dropout-add.

        Args:
            mlp_output_with_bias (Tensor): Output tensor of the MLP layer with bias.
            mlp_h_res (Tensor): [s, b, n, n] - residual mixing matrix from hyper connection.
            residual (Tensor): [s, b, n*C] - original residual (n-stream hidden states).
            mlp_hc_h_post (Tensor): [s, b, n] - expansion weights from hyper connection.
            mhc_recompute_manager: Optional MHCCheckpointManager for checkpoint management.
            use_residual_adapter (bool): Write through ``residual_write_mlp`` so the shared
                residual-stream replay contract observes this stage.

        Returns:
            output (Tensor): Transformed hidden states of shape [s, b, h].
        """
        if self.recompute_pre_mlp_layernorm or (
            mhc_mlp_bda_recompute_manager is not None and self.mhc_checkpoint_pre_mlp_layernorm
        ):
            self.pre_mlp_norm_checkpoint.discard_output_and_register_recompute(
                mlp_output_with_bias[0]
            )

        if use_residual_adapter:
            nvtx_range_push(suffix="mlp_fused_h_res_h_post_bda")
            with self.bias_dropout_add_exec_handler():
                hidden_states = self._write_residual_connection(
                    self.residual_write_mlp,
                    mlp_output_with_bias,
                    (residual, mlp_h_res, mlp_hc_h_post),
                    is_mlp=True,
                    recompute_context=None,
                )
            nvtx_range_pop(suffix="mlp_fused_h_res_h_post_bda")
        else:
            hidden_states = self._forward_mhc_mlp_post_core(
                mlp_output_with_bias,
                mlp_h_res,
                residual,
                mlp_hc_h_post,
                mhc_mlp_bda_recompute_manager,
            )

        hidden_states = self.mlp_norm_manager.group_offload(hidden_states)

        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )
        return output

    def _te_cuda_graph_replay(self, *args, **kwargs):
        """Keep packed metadata intact for the split's eager continuation.

        The parent decomposes PackedSeqParams before dispatching replay. The split instead
        decomposes a separate copy for the attention graph, retaining the original object
        (including CP route metadata) for the eager MLP. Preserve the parent's offload lifecycle.
        """
        if not self._uses_mhc_recompute_attn_cuda_graph_split():
            return super()._te_cuda_graph_replay(*args, **kwargs)
        assert (
            kwargs.get("inference_context") is None
        ), "mHC attention-only TE CUDA Graphs do not support inference_context"
        off_interface = self.get_offload_interface()
        delay_offload_until_cuda_graph = (
            off_interface is not None and self.config.delay_offload_until_cuda_graph
        )
        if delay_offload_until_cuda_graph:
            off_interface.enter_replay()
        try:
            return self._te_cuda_graph_replay_impl(args, kwargs, None)
        finally:
            self._te_cuda_graph_route_replay_state = None
            if delay_offload_until_cuda_graph:
                off_interface.exit_replay()

    def _replay_mhc_attention_consumer(self, args, kwargs, context):
        """Eager mHC aggregate -> captured attention replay -> eager post-BDA.

        Shared head of the attention-only split for both the dense 1F1B path and
        the EP-overlap path. Binds the captured static input as an arena slot,
        runs the eager mHC aggregate directly into that slot (and registers its
        checkpoint against the recompute manager), replays the captured
        input-layernorm + self-attention graph, and runs the eager self-attention
        mHC post-processing. Returns the post-attention hidden state, the cross-
        attention context, and the recompute manager for the caller's MLP tail.
        """
        kwargs = kwargs.copy()
        if len(args) > 1:
            raise ValueError(
                "mHC attention-only CUDA Graph expects exactly one positional hidden input"
            )
        if args:
            if "hidden_states" in kwargs:
                raise ValueError("hidden_states must be positional or keyword, not both")
            hidden_states = args[0]
        else:
            hidden_states = kwargs.pop("hidden_states")

        # Forward only the tensor arguments consumed by the captured attention
        # callable. Include unused static kwargs such as padding_mask: TE requires
        # every captured kwarg on replay. Keep the originals for the eager continuation.
        graph_kwargs = {}
        graph_tensor_kwargs = (
            "rotary_pos_emb",
            "rotary_pos_cos",
            "rotary_pos_sin",
            "rotary_pos_cos_sin",
            "attention_bias",
            "sequence_len_offset",
            "padding_mask",
            "input_ids",
        )
        if "attention_mask" in kwargs:
            # TransformerLayer's replay-argument helper turns a None mask into
            # the capture-compatible representation when necessary.
            graph_kwargs["attention_mask"] = kwargs["attention_mask"]
        for name in graph_tensor_kwargs:
            value = kwargs.get(name)
            if value is not None:
                graph_kwargs[name] = value
        if kwargs.get("packed_seq_params") is not None:
            graph_kwargs["packed_seq_params"] = kwargs["packed_seq_params"]
            self._decompose_packed_seq_params_to_kwargs(graph_kwargs)

        # Decomposition also pins graph-dynamic CP route replay to its retained slot.
        # Select the mHC direct-write buffer only after that slot has been resolved.
        mhc_recompute_manager = getattr(self, '_mhc_recompute_manager', None)
        output_slot = None
        if mhc_recompute_manager is not None:
            static_hidden_input = self.get_te_cuda_graph_static_hidden_input()
            output_slot = mhc_recompute_manager.mhc_arena.bind_external_slot(
                ("attention", self.layer_number, "aggregate", 0), static_hidden_input
            )

        nvtx_range_push(suffix="self_attention_hyper_connection")
        aggregated, self_attn_h_res, self_attn_hc_h_post, residual = (
            self.self_attention_hyper_connection(
                hidden_states,
                mhc_recompute_manager=mhc_recompute_manager,
                output_slot=output_slot,
                return_residual=True,
            )
        )
        nvtx_range_pop(suffix="self_attention_hyper_connection")

        cuda_graph_output = self._te_cuda_graph_replay_graph(aggregated, **graph_kwargs)

        # Flush delayed offload groups from previous layers after graph replay, as
        # TECudaGraphMixin._te_cuda_graph_replay does. The split returns out of
        # that method before reaching its flush and exit_replay() only clears the
        # _in_replay flag, so without this the queued groups never run and reset()
        # drops them at the end of the iteration. This is the shared head of both
        # split variants, so one call covers them.
        off_interface = self.get_offload_interface()
        if off_interface is not None and self.config.delay_offload_until_cuda_graph:
            off_interface.flush_delayed_groups()

        if isinstance(cuda_graph_output, torch.Tensor):
            cuda_graph_output = (cuda_graph_output,)
        else:
            cuda_graph_output = tuple(cuda_graph_output)
        if len(cuda_graph_output) == 1:
            attention_output_with_bias = (cuda_graph_output[0], None)
        elif len(cuda_graph_output) == 2:
            attention_output_with_bias = cuda_graph_output
        else:
            raise RuntimeError(
                "mHC attention-only CUDA Graph must return attention output and optional bias; "
                f"got {len(cuda_graph_output)} tensors"
            )

        hidden_states, context = self._forward_mhc_attention_post_cuda_graph(
            attention_output_with_bias,
            self_attn_h_res,
            residual,
            self_attn_hc_h_post,
            context=kwargs.get("context", context),
            context_mask=kwargs.get("context_mask"),
            inference_context=kwargs.get("inference_context"),
            mhc_recompute_manager=mhc_recompute_manager,
        )
        return hidden_states, context, mhc_recompute_manager, kwargs

    def _te_cuda_graph_replay_mhc_attention_split(self, args, kwargs, context):
        """Replay captured attention between eager mHC pre/post operations."""
        hidden_states, context, mhc_recompute_manager, kwargs = self._replay_mhc_attention_consumer(
            args, kwargs, context
        )
        output = self._forward_mlp(
            hidden_states,
            inference_context=kwargs.get("inference_context"),
            padding_mask=kwargs.get("padding_mask"),
            input_ids=kwargs.get("input_ids"),
            packed_seq_params=kwargs.get("packed_seq_params"),
            mhc_recompute_manager=mhc_recompute_manager,
        )
        return output, context

    def _te_cuda_graph_replay_mhc_attention_split_overlap(self, args, kwargs, context):
        """Attention-only split replay for the EP a2a-overlap schedule.

        Shares the arena/attention head with the dense path, then—instead of
        running the whole MLP synchronously—emits the MoE preprocessing tail
        (mHC MLP aggregate, pre-MLP layernorm checkpoint, shared-expert compute,
        routing, dispatch preprocess) so the fine-grained schedule can overlap
        dispatch/experts/combine. The return contract matches the eager mHC-MoE
        callable in fine_grained_callables.submodule_attn_forward.
        """
        hidden_states, _context, mhc_recompute_manager, kwargs = (
            self._replay_mhc_attention_consumer(args, kwargs, context)
        )
        if not self.is_moe_layer:
            # Dense hyper-connection layers coexist with MoE ones under overlap;
            # they carry no MoE tail (mirror of the eager non-MoE early return).
            return hidden_states, None, None, None

        nvtx_range_push(suffix="mlp_hyper_connection")
        hidden_states, mlp_h_res, mlp_hc_h_post, residual = self.mlp_hyper_connection(
            hidden_states, mhc_recompute_manager=mhc_recompute_manager, return_residual=True
        )
        nvtx_range_pop(suffix="mlp_hyper_connection")

        checkpoint_pre_mlp_layernorm = self.recompute_pre_mlp_layernorm or (
            mhc_recompute_manager is not None and self.mhc_checkpoint_pre_mlp_layernorm
        )
        if checkpoint_pre_mlp_layernorm:
            self.pre_mlp_norm_checkpoint = tensor_parallel.CheckpointWithoutOutput(
                ckpt_manager=mhc_recompute_manager
            )
            pre_mlp_layernorm_output = self.pre_mlp_norm_checkpoint.checkpoint(
                apply_module(self.pre_mlp_layernorm), hidden_states
            )
        else:
            pre_mlp_layernorm_output = apply_module(self.pre_mlp_layernorm)(hidden_states)

        # Fused residual norm (e.g. TEFusedResidualRMSNorm) returns (output,
        # residual); the mHC residual comes from mlp_hyper_connection, so the
        # fused residual is dropped here to match the eager mHC-MoE tail.
        if isinstance(pre_mlp_layernorm_output, tuple):
            if len(pre_mlp_layernorm_output) != 2:
                raise ValueError(
                    "When the output of pre_mlp_layernorm is a tuple, it is expected to "
                    f"have 2 elements (output, residual), but got "
                    f"{len(pre_mlp_layernorm_output)}"
                )
            pre_mlp_layernorm_output, _ = pre_mlp_layernorm_output

        shared_expert_output = self.mlp.shared_experts_compute(pre_mlp_layernorm_output)
        # Route with exactly the arguments the eager overlap callable passes
        # (fine_grained_callables.submodule_attn_forward): padding_mask only.
        # The router consumes it in three places -- the z-loss mean, dropless
        # gating, and the expert-load counters behind the aux-loss-free bias --
        # so dropping it would make the graphed path drift from eager on padded
        # batches without failing anything. input_ids and packed_seq_params are
        # deliberately not forwarded: the eager callable does not pass them
        # either, and parity with eager is this method's contract.
        probs, routing_map = self.mlp.route(
            pre_mlp_layernorm_output, padding_mask=kwargs.get("padding_mask")
        )
        local_tokens, probs = self.mlp.preprocess(
            pre_mlp_layernorm_output, probs, routing_map, kwargs.get("padding_mask")
        )
        return (residual, local_tokens, probs, shared_expert_output, mlp_h_res, mlp_hc_h_post)

    def _te_cuda_graph_replay_impl(self, args, kwargs, context):
        """Replay the attention-only mHC split between eager mHC pre/post operations.

        The caller owns the delay_offload_until_cuda_graph lifecycle
        (enter_replay/exit_replay). Other scopes replay through the mixin's prepare/finish
        steps, with this layer's mHC continuation in ``_te_cuda_graph_finish_replay``.
        """
        if not self._uses_mhc_recompute_attn_cuda_graph_split():
            raise RuntimeError(
                "_te_cuda_graph_replay_impl replays only the mHC attention-only graph split."
            )
        if self.config.overlap_moe_expert_parallel_comm:
            return self._te_cuda_graph_replay_mhc_attention_split_overlap(args, kwargs, context)
        return self._te_cuda_graph_replay_mhc_attention_split(args, kwargs, context)

    def _te_cuda_graph_finish_replay(
        self,
        cuda_graph_output,
        *,
        context: Optional[Tensor] = None,
        graph_has_context: bool = False,
        padding_mask: Optional[Tensor] = None,
        input_ids: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Finish the eager layer stages after replay, with hyper connection support.

        During MoE partial CUDA graph capture, the graph outputs include HC state
        (mlp_hc_h_post, mlp_h_res) in addition to the base class outputs. This method
        extracts the HC state and uses it for post-processing after resuming the MoE forward.
        TECudaGraphMixin._te_cuda_graph_replay has already flushed delayed offload groups.
        """
        cuda_graph_output = list(cuda_graph_output)
        if graph_has_context:
            context = cuda_graph_output.pop()

        if (
            not self.config.cuda_graph_modules
            or (not self.is_moe_layer and CudaGraphModule.mlp in self.config.cuda_graph_modules)
            or (self.is_moe_layer and CudaGraphModule.moe in self.config.cuda_graph_modules)
        ):
            assert len(cuda_graph_output) == 1, "CUDA Graph output should be the layer output."
            output = cuda_graph_output.pop()
            assert not self.config.overlap_moe_expert_parallel_comm, "EP overlap must be \
                disabled when CUDA graph captures the whole MLP/MoE part."
        elif self.is_moe_layer and CudaGraphModule.moe_router in self.config.cuda_graph_modules:
            # Pop HC state (appended during capture in _forward_mlp).
            residual = cuda_graph_output.pop()
            mlp_h_res = cuda_graph_output.pop()
            mlp_hc_h_post = cuda_graph_output.pop()

            mlp_output_with_bias = self.mlp._te_cuda_graph_resume(
                cuda_graph_output, padding_mask, packed_seq_params=packed_seq_params
            )
            if self.config.overlap_moe_expert_parallel_comm:
                # The EP-overlap schedule owns the remaining MoE work and the mHC tail.
                return (residual, *mlp_output_with_bias, mlp_h_res, mlp_hc_h_post)

            # HC post-processing with fused h_res, h_post and BDA.
            recompute_pre_mlp_layernorm = self.recompute_pre_mlp_layernorm
            self.recompute_pre_mlp_layernorm = False
            output = self._forward_post_mlp_with_fused_hyper_connection(
                mlp_output_with_bias, mlp_h_res, residual, mlp_hc_h_post
            )
            self.recompute_pre_mlp_layernorm = recompute_pre_mlp_layernorm
        else:
            if self.config.overlap_moe_expert_parallel_comm:
                assert (
                    len(cuda_graph_output) == 1
                ), "CUDA Graph output should be the attention output."
                hidden_states = cuda_graph_output.pop()
                if not self.is_moe_layer:
                    return hidden_states, None, None, None

                # Whole-attention capture with mHC recompute: the attention-side
                # producer sits inside the graph (its checkpoint cannot register),
                # but the MLP-side mHC group runs eagerly here and must register
                # against the schedule's manager exactly as the split tail does --
                # the schedule builds the manager and calls discard_all_outputs()
                # at group end regardless of which capture shape the layer took.
                mhc_recompute_manager = getattr(self, '_mhc_recompute_manager', None)

                nvtx_range_push(suffix="mlp_hyper_connection")
                hidden_states, mlp_h_res, mlp_hc_h_post, residual = self.mlp_hyper_connection(
                    hidden_states, mhc_recompute_manager=mhc_recompute_manager, return_residual=True
                )
                nvtx_range_pop(suffix="mlp_hyper_connection")

                checkpoint_pre_mlp_layernorm = self.recompute_pre_mlp_layernorm or (
                    mhc_recompute_manager is not None and self.mhc_checkpoint_pre_mlp_layernorm
                )
                if checkpoint_pre_mlp_layernorm:
                    self.pre_mlp_norm_checkpoint = tensor_parallel.CheckpointWithoutOutput(
                        ckpt_manager=mhc_recompute_manager
                    )
                    hidden_states = self.pre_mlp_norm_checkpoint.checkpoint(
                        apply_module(self.pre_mlp_layernorm), hidden_states
                    )
                else:
                    hidden_states = apply_module(self.pre_mlp_layernorm)(hidden_states)
                if isinstance(hidden_states, tuple):
                    if len(hidden_states) != 2:
                        raise ValueError(
                            "When the output of pre_mlp_layernorm is a tuple, it is "
                            f"expected to have 2 elements (output, residual), but "
                            f"got {len(hidden_states)}"
                        )
                    hidden_states, _ = hidden_states

                shared_expert_output = self.mlp.shared_experts_compute(hidden_states)
                # padding_mask mirrors the eager overlap callable and the split
                # tail: the router consumes it in the z-loss mean, dropless
                # gating, and the expert-load counters, so dropping it makes the
                # graphed path drift from eager on padded batches.
                probs, routing_map = self.mlp.route(hidden_states, padding_mask=padding_mask)
                hidden_states, probs = self.mlp.preprocess(
                    hidden_states,
                    probs,
                    routing_map,
                    padding_mask,
                    packed_seq_params=packed_seq_params,
                )
                return (
                    residual,
                    hidden_states,
                    probs,
                    shared_expert_output,
                    mlp_h_res,
                    mlp_hc_h_post,
                )

            # Same threading as the dense split tail: the whole-attention capture
            # keeps the MLP-side mHC group eager, so it registers against the
            # manager __call__ stashed on the layer, and the router needs the
            # replay padding_mask.
            output = self._forward_mlp(
                *cuda_graph_output,
                padding_mask=padding_mask,
                input_ids=input_ids,
                packed_seq_params=packed_seq_params,
                mhc_recompute_manager=getattr(self, '_mhc_recompute_manager', None),
            )
        return output, context

    def _run_input_layernorm(self, hidden_states):
        """Use the shared attention schedule with the call's mHC norm manager."""
        return super()._run_input_layernorm(
            hidden_states, mhc_recompute_manager=self._mhc_recompute_manager
        )

    @staticmethod
    def _reject_residual_returning_norm(layernorm_output, norm_name):
        """Reject layernorms that also return a residual.

        Base ``TransformerLayer`` accepts a ``(output, residual)`` tuple from a
        layernorm and uses the returned residual. mHC cannot: its residual must
        be the n-stream tensor captured *before* the hyper-connection aggregates
        n-stream -> single-stream, because ``fused_h_res_h_post_bda`` mixes it
        with ``H_res``. A norm-supplied single-stream residual would silently
        produce wrong shapes, so fail fast instead.
        """
        if isinstance(layernorm_output, tuple):
            raise ValueError(
                f"HyperConnectionTransformerLayer does not support a {norm_name} that "
                f"returns a (output, residual) tuple. mHC requires the n-stream residual "
                f"captured before hyper-connection aggregation. Use a layernorm submodule "
                f"that returns only the normalized output."
            )
        return layernorm_output

    def _pre_mlp_layernorm_and_residual(self, hidden_states):
        """Use the shared MLP schedule with the call's mHC norm manager."""
        return super()._pre_mlp_layernorm_and_residual(
            hidden_states, mhc_recompute_manager=self._mhc_recompute_manager
        )

    def _read_residual_connection(
        self,
        connection: ResidualConnection,
        hidden_states: Tensor,
        *,
        is_mlp: bool,
        recompute_context: ResidualStreamRecomputeContext | None,
        owner_residual_view: bool = False,
    ) -> tuple[Tensor, ResidualConnectionState]:
        """Read through the current owner, preserving its activation dtype."""
        if recompute_context is not None:
            raise ValueError(
                "Pass the mHC recompute context through the layer call, not the base schedule."
            )
        owner = self.mlp_hyper_connection if is_mlp else self.self_attention_hyper_connection
        # Pass replay state to the adapter while preserving the shared schedule's
        # existing mHC norm and offload behavior.
        return apply_module(connection)(
            hidden_states,
            execution_context=HyperConnectionExecutionContext(
                owner, owner_residual_view=owner_residual_view
            ),
            recompute_context=self._residual_recompute_context(is_mlp=is_mlp),
        )

    def _write_residual_connection(
        self,
        connection: ResidualConnection,
        branch_output: ResidualBranchOutput,
        state: ResidualConnectionState,
        *,
        is_mlp: bool,
        recompute_context: ResidualStreamRecomputeContext | None,
    ) -> Tensor:
        """Write through the current owner within the base BDA gradient scope."""
        if recompute_context is not None:
            raise ValueError(
                "Pass the mHC recompute context through the layer call, not the base schedule."
            )
        owner = self.mlp_hyper_connection if is_mlp else self.self_attention_hyper_connection
        return apply_module(connection)(
            branch_output,
            state=state,
            dropout_probability=self.hidden_dropout,
            training=self.training,
            execution_context=HyperConnectionExecutionContext(
                owner, self.config.bias_dropout_fusion
            ),
            recompute_context=self._residual_recompute_context(is_mlp=is_mlp),
        )
