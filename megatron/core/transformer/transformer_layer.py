# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from __future__ import annotations

import functools
import logging
import warnings
from abc import ABC
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, Tuple, Union

if TYPE_CHECKING:
    from megatron.core.tensor_parallel.random import (
        MHCCheckpointManager,
        CheckpointWithoutOutputManager,
    )

import torch
import torch.distributed
from torch import Tensor

from megatron.core.context_parallel.module import (
    CPLayoutIntermediate,
    attention_cp_layout,
    prepare_module_cp_input,
)

try:
    from nemo.lens.helpers import managed_span as _otel_managed_span
except ImportError:
    from megatron.core.telemetry.fallbacks import managed_span as _otel_managed_span

from megatron.core import parallel_state, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import apply_prefix_mapping
from megatron.core.enums import Fp8Recipe
from megatron.core.fusions.fused_bias_dropout import configure_bias_dropout_add
from megatron.core.inference.utils import InferenceMode
from megatron.core.ops.norm.torch_norm import LayerNormBuilder
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.attention_residual import (
    AttentionResidual,
    attn_res_final_num_sources,
    attn_res_num_sources,
    is_attn_res_block_start,
)
from megatron.core.transformer.enums import CudaGraphModule, InferenceCudaGraphScope, LayerType
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.module import (
    GraphableMegatronModule,
    TwoStageAttentionLayer,
    estimate_layer_flops,
)
from megatron.core.transformer.moe.router_replay import ChunkedRouterReplay
from megatron.core.transformer.residual_connection import (
    ResidualBranchOutput,
    ResidualConnection,
    ResidualConnectionOperation,
    ResidualConnectionState,
)
from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer_mixins import TECudaGraphTransformerLayerMixin
from megatron.core.transformer.utils import precision_aware_checkpoint
from megatron.core.typed_torch import apply_module, copy_signature
from megatron.core.utils import (
    deprecate_inference_params,
    get_pg_rank,
    log_single_rank,
    make_viewless_tensor,
    nvtx_range_pop,
    nvtx_range_push,
)

if TYPE_CHECKING:
    from megatron.core.inference.contexts import BaseInferenceContext

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def _get_offloading_interface():
    """Get the offloading interface for fine-grained activation offloading."""
    # Keep this import lazy to avoid a transformer/pipeline circular import.
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        FineGrainedActivationOffloadingInterface,
    )

    return FineGrainedActivationOffloadingInterface


def get_transformer_layer_offset(
    config: TransformerConfig, vp_stage: Optional[int] = None, pp_rank: Optional[int] = None
):
    """Get the index offset of current pipeline stage, given the level of pipelining."""
    if pp_rank is None:
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()

    is_first_pp_stage = pp_rank == 0

    if config.pipeline_model_parallel_size > 1:

        if config.pipeline_model_parallel_layout:
            offset = config.pipeline_model_parallel_layout.get_layer_offset(
                layer_type=LayerType.decoder, vp_stage=vp_stage
            )
        elif (
            config.num_layers_in_first_pipeline_stage is not None
            or config.num_layers_in_last_pipeline_stage is not None
        ):
            # Calculate number of pipeline stages to distribute the remaining Transformer
            # layers after deducting the Transformer layers in the first or the last stages
            middle_pipeline_stages = config.pipeline_model_parallel_size
            middle_pipeline_stages -= sum(
                [
                    1 if x is not None else 0
                    for x in (
                        config.num_layers_in_first_pipeline_stage,
                        config.num_layers_in_last_pipeline_stage,
                    )
                ]
            )

            # Calculate layers to distribute in each pipeline stage. If the
            # num_layers_in_first_pipeline_stage and num_layers_in_last_pipeline_stage
            # are not set, we will not enable uneven pipeline. All layers will be treated
            # as middle layers.
            num_layers_in_first_pipeline_stage = (
                0
                if config.num_layers_in_first_pipeline_stage is None
                else config.num_layers_in_first_pipeline_stage
            )
            num_layers_in_last_pipeline_stage = (
                0
                if config.num_layers_in_last_pipeline_stage is None
                else config.num_layers_in_last_pipeline_stage
            )

            middle_num_layers = (
                config.num_layers
                - num_layers_in_first_pipeline_stage
                - num_layers_in_last_pipeline_stage
            )

            middle_pipeline_rank = (
                pp_rank if config.num_layers_in_first_pipeline_stage is None else pp_rank - 1
            )

            if (vp_size := config.virtual_pipeline_model_parallel_size) is not None:
                assert (
                    vp_stage is not None
                ), "vp_stage must be provided if virtual pipeline model parallel size is set"

                # Calculate number of layers in each virtual model chunk
                # If the num_layers_in_first_pipeline_stage and
                # num_layers_in_last_pipeline_stage are not set, all pipeline stages
                # will be treated as middle pipeline stages in the calculation
                num_layers_per_virtual_model_chunk_in_first_pipeline_stage = (
                    0
                    if config.num_layers_in_first_pipeline_stage is None
                    else config.num_layers_in_first_pipeline_stage // vp_size
                )

                num_layers_per_virtual_model_chunk_in_last_pipeline_stage = (
                    0
                    if config.num_layers_in_last_pipeline_stage is None
                    else config.num_layers_in_last_pipeline_stage // vp_size
                )

                num_layers_per_virtual_model_chunk_in_middle_pipeline_stage = (
                    middle_num_layers // vp_size
                )

                # First stage + middle stage + last stage
                total_virtual_chunks = (
                    num_layers_per_virtual_model_chunk_in_first_pipeline_stage
                    + num_layers_per_virtual_model_chunk_in_middle_pipeline_stage
                    + num_layers_per_virtual_model_chunk_in_last_pipeline_stage
                )

                # Calculate the layer offset with interleaved uneven pipeline parallelism
                if pp_rank == 0:
                    offset = vp_stage * total_virtual_chunks
                else:
                    offset = (
                        vp_stage * total_virtual_chunks
                        + num_layers_per_virtual_model_chunk_in_first_pipeline_stage
                        + middle_pipeline_rank
                        * (
                            num_layers_per_virtual_model_chunk_in_middle_pipeline_stage
                            // middle_pipeline_stages
                        )
                    )
            else:
                if middle_pipeline_stages > 0:
                    num_layers_per_pipeline_rank = middle_num_layers // middle_pipeline_stages
                else:
                    num_layers_per_pipeline_rank = 0

                if pp_rank == 0:
                    offset = 0
                else:
                    offset = (
                        middle_pipeline_rank * num_layers_per_pipeline_rank
                    ) + num_layers_in_first_pipeline_stage
        else:
            num_layers = config.num_layers

            # Increase the number of layers by one if we include the embedding (loss)
            # layer into pipeline parallelism partition and placement
            if config.account_for_embedding_in_pipeline_split:
                num_layers += 1

            if config.account_for_loss_in_pipeline_split:
                num_layers += 1

            num_layers_per_pipeline_rank = num_layers // config.pipeline_model_parallel_size

            # import here to avoid circular import
            from megatron.core.pipeline_parallel.utils import is_vp_first_stage

            if (vp_size := config.virtual_pipeline_model_parallel_size) is not None:
                assert (
                    vp_stage is not None
                ), "vp_stage must be provided if virtual pipeline model parallel size is set"

                num_layers_per_virtual_rank = num_layers_per_pipeline_rank // vp_size
                total_virtual_chunks = num_layers // vp_size
                offset = vp_stage * total_virtual_chunks + (pp_rank * num_layers_per_virtual_rank)

                # Reduce the offset of embedding layer from the total layer number
                if config.account_for_embedding_in_pipeline_split and not (
                    is_vp_first_stage(vp_stage, vp_size) and is_first_pp_stage
                ):
                    offset -= 1
            else:
                offset = pp_rank * num_layers_per_pipeline_rank

                # Reduce the offset of embedding layer from the total layer number
                if config.account_for_embedding_in_pipeline_split and not (
                    is_vp_first_stage(vp_stage, vp_size) and is_first_pp_stage
                ):
                    offset -= 1
    else:
        offset = 0
    return offset


class MlpInterface(Protocol):
    """Interface for MLP implementations in the transformer layer."""

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Estimate forward and backward work for a global batch."""
        ...

    def forward(
        self,
        hidden_states: Tensor,
        /,
        *,
        intermediate_tensors: tuple[Tensor, ...] | None = None,
        padding_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Forward method for the MLP interface."""
        ...


class MlpBuilder(Protocol):
    """MLP builder protocol for building MLPs in the transformer layer."""

    def __call__(
        self,
        *,
        config: TransformerConfig,
        pg_collection: ProcessGroupCollection,
        is_mtp_layer: bool,
        name: str | None = None,
        hash_moe_layer_threshold: int | None = None,
    ) -> MlpInterface: ...


@dataclass
class TransformerLayerSubmodules:
    """
    Configuration class for specifying the submodules of a transformer layer.

    This class defines the structure and default implementations for various
    components of a transformer layer, allowing for flexible customization
    of the layer's architecture.

    Args:
        input_layernorm: Specification for the input layer normalization.
        self_attention (Union[ModuleSpec, type]): Specification for the self-attention mechanism.
        self_attn_bda (Union[ModuleSpec, type]): Specification for the bias-dropout-add operation
            after self-attention.
        pre_cross_attn_layernorm: Specification for the layer
            normalization before cross-attention.
        cross_attention (Union[ModuleSpec, type]): Specification for the cross-attention mechanism.
        cross_attn_bda (Union[ModuleSpec, type]): Specification for the bias-dropout-add operation
            after cross-attention.
        pre_mlp_layernorm: Specification for the layer normalization
            before the MLP.
        mlp (Union[ModuleSpec, type]): Specification for the MLP in Dense layer.
        mlp_bda (Union[ModuleSpec, type]): Specification for the bias-dropout-add operation
            after the MLP.
        sharded_state_dict_keys_map (Dict[str, str]): Mapping for sharded tensor keys to be applied
            in the `sharded_state_dict` method.
    """

    input_layernorm: LayerNormBuilder = IdentityOp
    self_attention_hyper_connection: Union[ModuleSpec, type] = IdentityOp
    self_attention: Union[ModuleSpec, type] = IdentityOp
    self_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    pre_cross_attn_layernorm: LayerNormBuilder = IdentityOp
    cross_attention_hyper_connection: Union[ModuleSpec, type] = IdentityOp
    cross_attention: Union[ModuleSpec, type] = IdentityOp
    cross_attn_bda: Union[ModuleSpec, type] = IdentityFuncOp

    pre_mlp_layernorm: LayerNormBuilder = IdentityOp
    mlp_hyper_connection: Union[ModuleSpec, type] = IdentityOp
    mlp: MlpBuilder | type[IdentityOp] = IdentityOp
    mlp_bda: Union[ModuleSpec, type] = IdentityFuncOp

    # Mapping for sharded tensor keys to be applied in `sharded_state_dict` method
    sharded_state_dict_keys_map: Dict[str, str] = field(default_factory=dict)


class BaseTransformerLayer(ABC):
    """A common parent class for `TransformerLayer` like implementations.

    A dummy class that is subclassed by similar `TransformerLayer`s e.g. the
    `TransformerLayer` in this file and possibly other `TransformerLayer`
    implementations that aim to use `TransformerBlock` as the base module.
    The main purpose is to check if any layer (or module) provided in the spec
    is a subclass of this class to allow fanning-out of that spec for all the
    layers in the `TransformerBlock`. See `_get_block_submodules` method
    implementation in `transformer_block.py` file for more details.
    """

    #: Whether the layer accepts mHC n-stream hidden states ([s, b, n*C])
    #: when owned directly by a TransformerBlock. Custom layer implementations
    #: that implement this contract should override the marker with ``True``.
    #: While mHC selective recompute is active, TransformerBlock calls every layer
    #: with a ``residual_stream_recompute_context`` keyword argument
    #: (``ResidualStreamRecomputeContext``) and finalizes each replay block after its
    #: last layer. This replaces the ``mhc_recompute_manager`` keyword and the manager's
    #: ``is_last_layer_in_recompute_block`` flag. The context holds a live checkpoint
    #: manager, so keep it out of CUDA-graph kwargs. If stored on the layer, retain it
    #: only for the duration of the public call and clear that reference in a ``finally``
    #: block, including on exceptions. Deferred local CUDA-graph capture bypasses
    #: ``__call__`` and must not reuse a context whose replay block was already finalized.
    supports_mhc_connections: bool = False

    #: Whether the layer owns wide-residual branch connections.
    supports_wide_residual_connections: bool = False

    def __init__(self):
        pass


class _TransformerLayer(GraphableMegatronModule, BaseTransformerLayer, TwoStageAttentionLayer):
    """A single transformer layer.

    Transformer layer takes input with size [s, b, h] and returns an
    output of the same size.
    """

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
        forward_grad_enabled: bool | None = None,
    ) -> float:
        """Compose the computational sublayers without counting their children twice."""
        return sum(
            estimate_layer_flops(
                layer,
                total_real_tokens_in_batch=total_real_tokens_in_batch,
                seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
                include_backward=include_backward,
                forward_grad_enabled=forward_grad_enabled,
            )
            for layer in (self.self_attention, self.cross_attention, self.mlp)
        )

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerLayerSubmodules,
        layer_number: int = 1,
        hidden_dropout: Optional[float] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        vp_stage: Optional[int] = None,
        is_mtp_layer: bool = False,
        add_layer_offset: bool = True,
        pp_layer_offset: Optional[int] = None,
        hash_moe_layer_threshold: Optional[int] = None,
        name: str | None = None,
    ):
        """
        Args:
            hash_moe_layer_threshold (int, optional): Explicit layer-number threshold passed
                to an MoE router when constructing a HybridStack layer.
            name (str | None): module instance name passed top-down from its paranet module
        """
        self.submodules_config = submodules
        # GraphableMegatronModule may create a local CUDA graph manager during super().__init__().
        # Dense layers need a default before that hook runs, while MoETransformerLayer sets this
        # to True before entering this constructor.
        self.is_moe_layer = getattr(self, "is_moe_layer", False)
        super().__init__(config=config, vp_stage=vp_stage)

        if (
            config.wide_residual is not None
            and not self.supports_wide_residual_connections
            and not is_mtp_layer
        ):
            raise ValueError(
                f"{type(self).__name__} does not implement wide-residual streams. Build the "
                "decoder with WideResidualTransformerLayer when wide_residual is configured."
            )

        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp

        # MTP inner layers use their own layer numbering (starting from 1 within each MTP depth),
        # so they should NOT add the decoder layer offset. The router.py handles MTP layer
        # numbering separately by adding config.num_layers to distinguish MTP layers from decoder
        # layers in the aux loss tracker.
        #
        # When add_layer_offset is False, the caller has already included the correct offset
        # in layer_number (e.g. when using --hybrid-layer-pattern with fVPP).
        if is_mtp_layer or not add_layer_offset:
            self.layer_number = layer_number
        else:
            self.layer_number = layer_number + get_transformer_layer_offset(
                self.config, vp_stage, get_pg_rank(pg_collection.pp)
            )
        self.hidden_dropout = config.hidden_dropout if hidden_dropout is None else hidden_dropout
        self.is_mtp_layer = is_mtp_layer

        # [Module 1: Input Layernorm] Optional Layernorm on the input data
        # TODO: add pytorch only layernorm
        self.input_layernorm = submodules.input_layernorm(
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )
        self._input_layernorm_returns_residual = getattr(
            self.input_layernorm, 'returns_residual', False
        )

        attention_optional_kwargs = {}
        if (
            config.context_parallel_size > 1 or config.dynamic_context_parallel
        ) and config.cp_comm_type is not None:
            if isinstance(config.cp_comm_type, list):
                # layer_number is 1-indexed, so we need to subtract 1 to get the correct index
                attention_optional_kwargs["cp_comm_type"] = config.cp_comm_type[
                    self.layer_number - 1
                ]
            else:
                attention_optional_kwargs["cp_comm_type"] = config.cp_comm_type

        attention_optional_kwargs["pg_collection"] = pg_collection
        if pp_layer_offset is not None:
            attention_optional_kwargs["pp_layer_offset"] = pp_layer_offset
        attention_optional_kwargs["is_mtp_layer"] = is_mtp_layer

        # [Module 2: SelfAttention]
        self.self_attention = build_module(
            submodules.self_attention,
            config=self.config,
            layer_number=self.layer_number,
            **attention_optional_kwargs,
            name=(name + ".self_attention") if name is not None else None,
        )

        # [Module 3: BiasDropoutFusion]
        self.self_attn_bda = configure_bias_dropout_add(
            build_module(submodules.self_attn_bda), self.config.gradient_accumulation_fusion
        )

        # [Module 4: Post SelfAttention] Optional Layernorm after self-attn
        self.pre_cross_attn_layernorm = submodules.pre_cross_attn_layernorm(
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )
        self._pre_cross_attn_layernorm_returns_residual = getattr(
            self.pre_cross_attn_layernorm, 'returns_residual', False
        )

        # [Module 5: CrossAttention]
        self.cross_attention = build_module(
            submodules.cross_attention,
            config=self.config,
            layer_number=self.layer_number,
            **attention_optional_kwargs,
            name=(name + ".cross_attention") if name is not None else None,
        )

        # [Module 6: BiasDropoutFusion]
        self.cross_attn_bda = configure_bias_dropout_add(
            build_module(submodules.cross_attn_bda, config=self.config),
            self.config.gradient_accumulation_fusion,
        )

        # [Module 7: Pre MLP] Optional Layernorm before MLP
        self.pre_mlp_layernorm = submodules.pre_mlp_layernorm(
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )
        self._pre_mlp_layernorm_returns_residual = getattr(
            self.pre_mlp_layernorm, 'returns_residual', False
        )
        # [Module 8: MLP block]
        # import here to avoid circular import
        from megatron.core.extensions.transformer_engine import TEFusedMLP
        from megatron.core.transformer.moe.moe_layer import MoELayer

        # MLP expects tp_group but MoELayer expects pg_collection to be passed in.
        # We can change MLP to accept pg_collection but it makes the logic implicit
        # The conditional below is to make the logic explicit
        # if submodules.mlp is not a ModuleSpec,we dont have to handle passing additional kwargs
        if isinstance(submodules.mlp, ModuleSpec) and submodules.mlp.module in (MLP, TEFusedMLP):
            submodules.mlp = functools.partial(
                submodules.mlp.module.as_mlp_submodule,
                submodules=submodules.mlp.submodules,
                **submodules.mlp.params,
            )
            log_single_rank(
                logger,
                logging.WARNING,
                f"Rewrapping ModuleSpec with module {type(submodules.mlp)} to forward kwargs. "
                "Consider migrating the `mlp` submodule spec to a direct call of the "
                "`as_mlp_submodule` classmethod instead.",
            )
        self.mlp = submodules.mlp(
            config=self.config,
            pg_collection=pg_collection,
            is_mtp_layer=self.is_mtp_layer,
            name=(name + ".mlp") if name is not None else None,
            hash_moe_layer_threshold=hash_moe_layer_threshold,
        )
        if hasattr(self.mlp, 'set_layer_number'):
            self.mlp.set_layer_number(self.layer_number)

        # [Module 9: BiasDropoutFusion]
        self.mlp_bda = configure_bias_dropout_add(
            build_module(submodules.mlp_bda), self.config.gradient_accumulation_fusion
        )

        self.is_moe_layer = isinstance(self.mlp, MoELayer)

        # Cache whether these optional layernorms are materialized. The split hybrid mHC
        # recompute and fine-grained activation-offloading paths share these predicates.
        self.mhc_checkpoint_input_layernorm = not isinstance(self.input_layernorm, IdentityOp)
        self.mhc_checkpoint_pre_mlp_layernorm = not isinstance(self.pre_mlp_layernorm, IdentityOp)

        self.recompute_input_layernorm = False
        self.recompute_pre_mlp_layernorm = False
        self.recompute_mlp = False
        if self.config.recompute_granularity == 'selective':
            assert self.config.recompute_modules is not None
            if "layernorm" in self.config.recompute_modules:
                if not isinstance(self.input_layernorm, IdentityOp):
                    self.recompute_input_layernorm = True
                    if self.config.fp8 or self.config.fp4:
                        self.self_attention.set_for_recompute_input_layernorm()

                can_recompute_pre_mlp_layernorm = not isinstance(self.pre_mlp_layernorm, IdentityOp)
                if (
                    can_recompute_pre_mlp_layernorm
                    and self.config.cuda_graph_impl == "transformer_engine"
                ):
                    can_recompute_pre_mlp_layernorm = (
                        self.can_recompute_pre_mlp_layernorm_for_te_cudagraph(
                            self.config, self.is_moe_layer
                        )
                    )
                if can_recompute_pre_mlp_layernorm:
                    self.recompute_pre_mlp_layernorm = True
                    if self.config.fp8 or self.config.fp4:
                        if isinstance(self.mlp, MoELayer):
                            self.mlp.set_for_recompute_pre_mlp_layernorm()
                        else:
                            from megatron.core.extensions.transformer_engine import (
                                set_save_original_input,
                            )

                            set_save_original_input(self.mlp.linear_fc1)
            if "mlp" in self.config.recompute_modules:
                if not self.is_moe_layer:
                    self.recompute_mlp = True

        self._set_offload_modules()
        self.off_interface = _get_offloading_interface()
        self.mlp_norm_manager = None
        # @jcasper how should we handle nvfuser?
        # Set bias+dropout+add fusion grad_enable execution handler.
        # TORCH_MAJOR = int(torch.__version__.split('.')[0])
        # TORCH_MINOR = int(torch.__version__.split('.')[1])
        # use_nvfuser = TORCH_MAJOR > 1 or (TORCH_MAJOR == 1 and TORCH_MINOR >= 10)
        # self.bias_dropout_add_exec_handler = nullcontext if use_nvfuser else torch.enable_grad
        self.bias_dropout_add_exec_handler = torch.enable_grad

        # Resolve the legacy `_forward_post_mlp` override once instead of walking the MRO on
        # every MLP bias-dropout-add. See _apply_mlp_bda_step for the deprecation contract.
        self._legacy_forward_post_mlp = None
        for klass in type(self).__mro__:
            if klass is TransformerLayer:
                break
            if "_forward_post_mlp" in vars(klass):
                self._legacy_forward_post_mlp = klass._forward_post_mlp
                break

    def init_backward_dw_wrapper(self):
        """Initialize ``self.backward_dw_wrapper`` for delayed-wgrad scheduling.

        The wrapper coordinates the per-layer wgrad callables (attention
        wgrad, optional shared-expert wgrad) with cuda-graph replay scope so
        captured components are not re-run eagerly. ``_BackwardDWWrapper``
        requires a ``TransformerLayer``; MambaLayer-derived modules implement
        ``backward_dw`` directly and skip this helper.
        """
        from megatron.core.models.common.utils import _BackwardDWWrapper

        config = getattr(self, 'config', None)
        assert config is not None, (
            "Module must be fully constructed (config set) before calling "
            "`init_backward_dw_wrapper`."
        )
        if config.cuda_graph_impl == "transformer_engine":
            from megatron.core.models.common.utils import _TECudaGraphBackwardDWWrapper

            self.backward_dw_wrapper = _TECudaGraphBackwardDWWrapper(self)
        else:
            self.backward_dw_wrapper = _BackwardDWWrapper(self)

    def get_inner_quantization_context(self) -> AbstractContextManager:
        """Return the quantization context for fine-grained layer execution."""
        if self.config.fp8 and self.config.fp8_recipe != Fp8Recipe.delayed:
            from megatron.core.fp8_utils import get_fp8_context  # to avoid circular import

            return get_fp8_context(self.config, self.layer_number - 1)
        if self.config.fp4:
            from megatron.core.fp4_utils import get_fp4_context  # to avoid circular import

            return get_fp4_context(self.config, self.layer_number - 1)
        return nullcontext()

    def create_mcore_cudagraph_manager(self, config):
        """Register the transformer layer for cudagraphs."""

        assert self.config.cuda_graph_impl == "local"

        from megatron.core.transformer.cuda_graphs import CudaGraphManager

        # If full scope (no specific sub-scope), cudagraph the entire layer.
        # Skip only when inference uses TransformerBlock-level graphs; otherwise the layer keeps
        # owning the empty-scope manager.
        if (
            not self.config.cuda_graph_modules
            and self.config.inference_cuda_graph_scope != InferenceCudaGraphScope.block
        ):
            self.cudagraph_manager = CudaGraphManager(config)
        elif (
            CudaGraphModule.attn in self.config.cuda_graph_modules
            and self.submodules_config.self_attention != IdentityOp
        ):
            self.cudagraph_manager = CudaGraphManager(config)
        elif (
            CudaGraphModule.mlp in self.config.cuda_graph_modules
            and self.submodules_config.mlp != IdentityOp
        ):
            # Cudagraphing MoE layers is handled by MoETransformerLayer.
            assert not self.is_moe_layer
            self.cudagraph_manager = CudaGraphManager(config)

    @staticmethod
    def _get_layer_offset(config: TransformerConfig):
        """
        Get the layer offset for the current pipeline stage.

        Deprecated: please use `get_transformer_layer_offset` instead.
        """

        warnings.warn(
            "TransformerLayer._get_layer_offset is deprecated."
            "Please use get_transformer_layer_offset instead."
        )
        return get_transformer_layer_offset(config)

    @staticmethod
    def _group_offload_output_with_bias(
        output_with_bias, offload_manager, forced_released_tensors: Optional[list[Tensor]] = None
    ):
        """Commit a fine-grained offload group for a raw branch output tuple."""
        if isinstance(output_with_bias, tuple):
            output = offload_manager.group_offload(
                output_with_bias[0], forced_released_tensors=forced_released_tensors
            )
            return (output, *output_with_bias[1:])
        return offload_manager.group_offload(
            output_with_bias, forced_released_tensors=forced_released_tensors
        )

    def _forward_self_attention_output_with_bias(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        rotary_pos_cos: Optional[Tensor] = None,
        rotary_pos_sin: Optional[Tensor] = None,
        rotary_pos_cos_sin: Optional[Tensor] = None,
        attention_bias: Optional[Tensor] = None,
        inference_context: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[Tensor] = None,
        strict_runtime_validation: Optional[bool] = None,
        mhc_recompute_manager: Optional['CheckpointWithoutOutputManager'] = None,
        input_is_normalized: bool = False,
        *,
        inference_params: Optional[Any] = None,
    ):
        """Run input norm and self-attention, returning the raw output before BDA.

        ``input_is_normalized`` (AttnRes norm fusion): ``hidden_states`` is already the
        input_layernorm output (the depth aggregation applied the norm with this layer's
        weight inside the fused kernel), so the norm module and its checkpoint are bypassed.
        """
        inference_context = deprecate_inference_params(inference_context, inference_params)

        norm_kwargs = {"mhc_recompute_manager": mhc_recompute_manager}
        if input_is_normalized:
            norm_kwargs["input_is_normalized"] = True
        input_layernorm_output, residual, attn_state = self._run_input_layernorm(
            hidden_states, **norm_kwargs
        )
        if attn_state:
            raise RuntimeError(
                "Raw HybridStack attention execution requires an ordinary TransformerLayer "
                "without subclass-specific attention state."
            )

        using_fused_tp_inference_kernel = (
            InferenceMode.is_active() and self.config.inference_fuse_tp_communication
        )
        if using_fused_tp_inference_kernel:
            self._set_proj_residual(residual)

        runtime_validation_kwargs = {}
        if strict_runtime_validation is not None and getattr(
            self.self_attention, "supports_strict_runtime_validation", False
        ):
            runtime_validation_kwargs["strict_runtime_validation"] = strict_runtime_validation

        nvtx_range_push(suffix="self_attention")
        input_layernorm_output, packed_seq_params, cp_reverse = prepare_module_cp_input(
            self,
            input_layernorm_output,
            packed_seq_params,
            target_layout=attention_cp_layout(self),
            attention_mask=attention_mask,
            attention_bias=attention_bias,
            inference_context=inference_context,
        )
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

        if cp_reverse is not None:
            attention_output_with_bias = cp_reverse.restore_output(attention_output_with_bias)

        if self._input_layernorm_checkpoint_active:
            self.input_layernorm_checkpoint.discard_output_and_register_recompute(
                attention_output_with_bias[0]
            )

        return attention_output_with_bias, self.attn_norm_manager, residual

    @property
    def cp_input_layout(self):
        """Compute-branch layout; an MLP-only layer has no attention requirement."""
        return None if isinstance(self.self_attention, IdentityOp) else attention_cp_layout(self)

    def supports_two_stage_attention(self) -> bool:
        """Return whether this is an attention-only layer that supports two-stage execution."""
        return (
            isinstance(self.self_attention, TwoStageAttentionLayer)
            and self.self_attention.supports_two_stage_attention()
            and isinstance(self.cross_attention, IdentityOp)
            and isinstance(self.mlp, IdentityOp)
        )

    def attention_bda_and_cross_attention(
        self,
        attention_output_with_bias,
        residual: Tensor,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        inference_context: Optional[BaseInferenceContext] = None,
        attn_state=(),
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
    ):
        """Apply checkpoint bookkeeping, self-attention BDA, and cross-attention."""
        if self._input_layernorm_checkpoint_active:
            # discard the output of the input layernorm and register the recompute
            # as a gradient hook of attention_output_with_bias[0]
            self.input_layernorm_checkpoint.discard_output_and_register_recompute(
                attention_output_with_bias[0]
            )

        if residual_stream_recompute_context is None:
            hidden_states = self._apply_self_attn_bda_step(
                attention_output_with_bias, residual, attn_state
            )
        else:
            hidden_states = self._apply_self_attn_bda_step(
                attention_output_with_bias,
                residual,
                attn_state,
                residual_stream_recompute_context=residual_stream_recompute_context,
            )
        return self._run_cross_attention(hidden_states, context, context_mask, inference_context)

    def _forward_attention(
        self,
        # PyTorch's full-backward hooks only track positional inputs. Pass the
        # activation positionally so MFSDP can release weights promptly.
        # Supporting keyword inputs would require a custom autograd hook,
        # adding complexity to MFSDP.
        hidden_states: Tensor,
        /,
        attention_mask: Optional[Tensor] = None,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        rotary_pos_cos: Optional[Tensor] = None,
        rotary_pos_sin: Optional[Tensor] = None,
        rotary_pos_cos_sin: Optional[Tensor] = None,
        attention_bias: Optional[Tensor] = None,
        inference_context: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        input_ids: Optional[Tensor] = None,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
        strict_runtime_validation: Optional[bool] = None,
        *,
        inference_params: Optional[Any] = None,
    ):
        """
        Perform a forward pass through the attention layer and the layernorms before and after
        the attention operations.

        Args:
            hidden_states (Tensor): Input tensor of shape [s, b, h] where s is sequence length,
                b is batch size, and h is hidden size.
            attention_mask (Tensor): Mask tensor for self-attention.
            context (Tensor, optional): Context tensor for cross-attention.
            context_mask (Tensor, optional): Mask tensor for cross-attention.
            rotary_pos_emb (Tensor, optional): Rotary positional embeddings.
            rotary_pos_cos (Optional[Tensor]): Rotary embedding cosine.
            rotary_pos_sin (Optional[Tensor]): Rotary embedding sine.
            rotary_pos_cos_sin (Optional[Tensor]): Combined rotary embedding cosine and sine.
            Currently used exclusively for inference with dynamic batching and flashinfer RoPE.
            attention_bias (Tensor, optional): Bias tensor for Q * K.T.
            inference_context (object, optional): Parameters for inference-time optimizations.
            packed_seq_params (object, optional): Parameters for packed sequence processing.
            sequence_len_offset (Tensor, optional): Offset along sequence dimension
                during inference.
            input_ids (Tensor, optional): Token IDs retained in the shared layer-forward
                signature for the MLP phase. Self-attention does not consume them; hash-routed
                MoE layers use them later in ``_forward_mlp``.
            residual_stream_recompute_context (ResidualStreamRecomputeContext, optional):
                Call-local ordered replay state for configured residual connections.

        Returns:
            Tuple[Tensor, Tensor]: A tuple containing:
                hidden_states (Tensor): Transformed hidden states before the MLP layernorm.
                context (Tensor): Updated context tensor if cross-attention is used,
                otherwise None.
        """
        inference_context = deprecate_inference_params(inference_context, inference_params)
        if residual_stream_recompute_context is None:
            input_layernorm_output, residual, attn_state = self._run_input_layernorm(hidden_states)
        else:
            input_layernorm_output, residual, attn_state = self._run_input_layernorm(
                hidden_states, residual_stream_recompute_context=residual_stream_recompute_context
            )

        using_fused_tp_inference_kernel = (
            InferenceMode.is_active() and self.config.inference_fuse_tp_communication
        )
        if using_fused_tp_inference_kernel:
            self._set_proj_residual(residual)

        runtime_validation_kwargs = {}
        if strict_runtime_validation is not None and getattr(
            self.self_attention, "supports_strict_runtime_validation", False
        ):
            runtime_validation_kwargs["strict_runtime_validation"] = strict_runtime_validation

        nvtx_range_push(suffix="self_attention")
        with _otel_managed_span('layer', 'megatron.layer.self_attention'):
            input_layernorm_output, packed_seq_params, cp_reverse = prepare_module_cp_input(
                self,
                input_layernorm_output,
                packed_seq_params,
                target_layout=attention_cp_layout(self),
                attention_mask=attention_mask,
                attention_bias=attention_bias,
                inference_context=inference_context,
            )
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

        if cp_reverse is not None:
            attention_output_with_bias = cp_reverse.restore_output(attention_output_with_bias)

        return self.attention_bda_and_cross_attention(
            attention_output_with_bias,
            residual,
            context=context,
            context_mask=context_mask,
            inference_context=inference_context,
            attn_state=attn_state,
            residual_stream_recompute_context=residual_stream_recompute_context,
        )

    def forward_pre_attn_and_core_attn(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        attention_bias: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
        *,
        packed_sequence_cp_metadata=None,
    ):
        """Run the training path through pre-attention and core attention."""
        assert self.supports_two_stage_attention()

        input_layernorm_output, residual, attn_state = self._run_input_layernorm(
            hidden_states, residual_stream_recompute_context=residual_stream_recompute_context
        )

        nvtx_range_push(suffix="self_attention")
        with _otel_managed_span('layer', 'megatron.layer.self_attention'):
            input_layernorm_output, packed_seq_params, cp_reverse = prepare_module_cp_input(
                self,
                input_layernorm_output,
                packed_seq_params,
                target_layout=attention_cp_layout(self),
                attention_mask=attention_mask,
                attention_bias=attention_bias,
            )
            attention_intermediate = self.self_attention.forward_pre_attn_and_core_attn(
                input_layernorm_output,
                attention_mask=attention_mask,
                rotary_pos_emb=rotary_pos_emb,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                packed_sequence_cp_metadata=packed_sequence_cp_metadata,
            )
        nvtx_range_pop(suffix="self_attention")

        if cp_reverse is not None:
            attention_intermediate = CPLayoutIntermediate(attention_intermediate, cp_reverse)
        return attention_intermediate, residual, context, attn_state

    def forward_post_core_attn(
        self,
        attention_intermediate: Tensor,
        residual: Tensor,
        context: Optional[Tensor] = None,
        attn_state=(),
        context_mask: Optional[Tensor] = None,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
    ):
        """Run the training path after core attention."""
        assert self.supports_two_stage_attention()

        cp_reverse = None
        if isinstance(attention_intermediate, CPLayoutIntermediate):
            cp_reverse = attention_intermediate.converter
            attention_intermediate = attention_intermediate.value
        attention_output_with_bias = self.self_attention.forward_post_core_attn(
            attention_intermediate
        )
        if cp_reverse is not None:
            attention_output_with_bias = cp_reverse.restore_output(attention_output_with_bias)
        return self.attention_bda_and_cross_attention(
            attention_output_with_bias,
            residual,
            context=context,
            context_mask=context_mask,
            attn_state=attn_state,
            residual_stream_recompute_context=residual_stream_recompute_context,
        )

    def _validate_residual_branch_layout(self) -> tuple[bool, bool]:
        """Validate branch layouts for advanced residual-stream architectures.

        mHC and Wide Residual subclasses opt in after base construction; ordinary
        Transformer layers do not call this helper. Cross-attention is unsupported: a
        non-identity cross-attention module raises NotImplementedError, and a non-identity
        cross-attention norm or BDA raises ValueError. Inactive self-attention or MLP paths
        still execute at stream width, so a non-identity norm or BDA on them raises
        ValueError.

        Returns:
            Whether self-attention and the MLP are active.
        """
        if not isinstance(self.cross_attention, IdentityOp):
            raise NotImplementedError(
                f"{type(self).__name__} does not support cross-attention branches."
            )
        if not isinstance(self.pre_cross_attn_layernorm, IdentityOp) or not isinstance(
            self.cross_attn_bda, IdentityOp
        ):
            raise ValueError("Residual-stream layers require an identity cross-attention path.")

        has_attention = not isinstance(self.self_attention, IdentityOp)
        has_mlp = not isinstance(self.mlp, IdentityOp)
        for active, norm, bda, stage in (
            (has_attention, self.input_layernorm, self.self_attn_bda, "self-attention"),
            (has_mlp, self.pre_mlp_layernorm, self.mlp_bda, "MLP"),
        ):
            if not active and (not isinstance(norm, IdentityOp) or not isinstance(bda, IdentityOp)):
                raise ValueError(f"The inactive {stage} branch requires identity norm and BDA.")
        return has_attention, has_mlp

    def _get_residual_connection_for_self_attention(
        self, operation: ResidualConnectionOperation
    ) -> ResidualConnection | None:
        """Return the optional architecture-owned self-attention reader or writer."""

        match operation:
            case "read":
                return getattr(self, "residual_read_self_attn", None)
            case "write":
                return getattr(self, "residual_write_self_attn", None)
            case _:
                raise ValueError(f"Unsupported residual connection operation: {operation}.")

    def _get_residual_connection_for_mlp(
        self, operation: ResidualConnectionOperation
    ) -> ResidualConnection | None:
        """Return the optional architecture-owned MLP reader or writer."""

        match operation:
            case "read":
                return getattr(self, "residual_read_mlp", None)
            case "write":
                return getattr(self, "residual_write_mlp", None)
            case _:
                raise ValueError(f"Unsupported residual connection operation: {operation}.")

    def _is_last_residual_write(self, *, is_mlp: bool) -> bool:
        """Whether an active stage supplies the layer's last configured residual write."""
        return is_mlp or self._get_residual_connection_for_mlp(operation="write") is None

    def _read_residual_connection(
        self,
        connection: ResidualConnection,
        hidden_states: Tensor,
        *,
        is_mlp: bool,
        recompute_context: ResidualStreamRecomputeContext | None,
    ) -> tuple[Tensor, ResidualConnectionState]:
        """Invoke a stage's reader with the caller's dtype and replay settings."""
        return apply_module(connection)(
            hidden_states,
            fp32_residual_connection=self.config.fp32_residual_connection,
            branch_input_dtype=self.config.params_dtype,
            recompute_context=recompute_context,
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
        """Invoke a stage's writer inside the shared schedule's gradient scope."""
        return apply_module(connection)(
            branch_output,
            state=state,
            dropout_probability=self.hidden_dropout,
            training=self.training,
            recompute_context=recompute_context,
        )

    def _run_input_layernorm(
        self,
        hidden_states,
        mhc_recompute_manager: Optional['CheckpointWithoutOutputManager'] = None,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
        input_is_normalized: bool = False,
    ):
        """Run input layernorm with optional output-discarding checkpoint and
        fine-grained activation offloading.

        Sets ``self._input_layernorm_checkpoint_active`` so the caller can gate
        the post-attention discard-and-register hook on the same condition. The
        flag is consumed by the next ``self._apply_self_attn_bda_step`` step.

        ``input_is_normalized`` (AttnRes norm fusion): ``hidden_states`` is already
        the input_layernorm output, so the norm module and its checkpoint are
        bypassed and the norm input doubles as the returned residual.

        Returns:
            Tuple ``(input_layernorm_output, residual, attn_state)`` where
            ``attn_state`` is an opaque payload subclasses can use to thread
            extra intermediates (e.g. mHC ``h_res``/``h_post``) through to
            ``_apply_self_attn_bda_step``. A configured residual connection uses
            it for the corresponding write state; otherwise base returns ``()``.
        """
        residual_connection = self._get_residual_connection_for_self_attention(operation="read")
        recompute_context = (
            residual_stream_recompute_context if residual_connection is not None else None
        )
        connection_state = ()
        if residual_connection is not None:
            hidden_states, connection_state = self._read_residual_connection(
                residual_connection,
                hidden_states,
                is_mlp=False,
                recompute_context=recompute_context,
            )

        self.attn_norm_manager = self.off_interface(
            self.offload_attn_norm and recompute_context is None, hidden_states, "attn_norm"
        )
        if input_is_normalized:
            # AttnRes norm fusion: the depth aggregation already applied input_layernorm
            # (with this layer's weight) inside the fused kernel; bypass the module and
            # leave no norm checkpoint for the post-attention discard hook.
            self._input_layernorm_checkpoint_active = False
            return hidden_states, hidden_states, connection_state
        replay_input_layernorm = recompute_context is not None and not isinstance(
            self.input_layernorm, IdentityOp
        )
        self._input_layernorm_checkpoint_active = (
            self.recompute_input_layernorm
            or replay_input_layernorm
            or (mhc_recompute_manager is not None and self.mhc_checkpoint_input_layernorm)
        )
        if self._input_layernorm_checkpoint_active:
            self.input_layernorm_checkpoint = tensor_parallel.CheckpointWithoutOutput(
                ckpt_manager=(
                    recompute_context.manager if replay_input_layernorm else mhc_recompute_manager
                ),
                retain_input_tensors=(
                    self._input_layernorm_returns_residual and residual_connection is None
                ),
            )
            with self.attn_norm_manager as hidden_states:
                input_layernorm_output = self.input_layernorm_checkpoint.checkpoint(
                    apply_module(self.input_layernorm), hidden_states
                )
        else:
            with self.attn_norm_manager as hidden_states:
                input_layernorm_output = apply_module(self.input_layernorm)(hidden_states)

        if recompute_context is not None and self.config.fine_grained_activation_offloading:
            output = (
                input_layernorm_output[0]
                if isinstance(input_layernorm_output, tuple)
                else input_layernorm_output
            )
            self.off_interface.mark_not_offload(output)

        if residual_connection is not None:
            if isinstance(input_layernorm_output, tuple):
                raise ValueError(
                    "input_layernorm cannot return a residual when a residual connection "
                    "owns the carried state."
                )
            residual = residual_connection.residual_stream(connection_state)
        elif self._input_layernorm_returns_residual:
            input_layernorm_output, residual = input_layernorm_output
        else:
            residual = hidden_states

        if residual_connection is None and self.config.fp32_residual_connection:
            residual = residual.float()
        return input_layernorm_output, residual, connection_state

    def _apply_self_attn_bda_step(
        self,
        attention_output_with_bias,
        residual,
        attn_state=(),
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
    ):
        """bias-dropout-add for self-attention output + post-step offload commit.

        Subclasses may override this to consume custom intermediates threaded via
        ``attn_state``. Base uses that state for an optional residual connection and
        otherwise performs the ordinary bias-dropout-add.
        """
        using_fused_tp_inference_kernel = (
            InferenceMode.is_active() and self.config.inference_fuse_tp_communication
        )
        residual_connection = self._get_residual_connection_for_self_attention(operation="write")
        recompute_context = (
            residual_stream_recompute_context if residual_connection is not None else None
        )
        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        nvtx_range_push(suffix="self_attn_bda")
        if using_fused_tp_inference_kernel:
            # In inference optimized transformer layer, there is no bias and dropout
            # The remaining residual add is already handled inside the
            # self attention module.
            hidden_states = attention_output_with_bias[0]
        elif residual_connection is not None:
            if not attn_state:
                raise RuntimeError("Missing state for the self-attention residual connection.")
            is_terminal_write = bool(
                recompute_context is not None
                and recompute_context.is_block_end
                and self._is_last_residual_write(is_mlp=False)
            )
            write_recompute_context = None if is_terminal_write else recompute_context
            grad_scope = (
                self.bias_dropout_add_exec_handler()
                if write_recompute_context is None
                else nullcontext()
            )
            with grad_scope:
                hidden_states = self._write_residual_connection(
                    residual_connection,
                    attention_output_with_bias,
                    attn_state,
                    is_mlp=False,
                    recompute_context=write_recompute_context,
                )
        else:
            with self.bias_dropout_add_exec_handler():
                hidden_states = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
                    attention_output_with_bias, residual, self.hidden_dropout
                )
        nvtx_range_pop(suffix="self_attn_bda")

        # Delay the offload of the attention norm until after the self_attn_bda has been computed
        # because the residual is needed in the self_attn_bda.
        forced_released_tensors = [residual] if residual_connection is None else []
        hidden_states = self.attn_norm_manager.group_offload(
            hidden_states, forced_released_tensors=forced_released_tensors
        )
        self.attn_norm_manager = None
        return hidden_states

    def _run_cross_attention(self, hidden_states, context, context_mask, inference_context):
        """Optional pre-cross-attn layernorm + cross-attention + bda block."""
        pre_cross_attn_layernorm_output = apply_module(self.pre_cross_attn_layernorm)(hidden_states)

        if self._pre_cross_attn_layernorm_returns_residual:
            pre_cross_attn_layernorm_output, residual = pre_cross_attn_layernorm_output
        else:
            residual = hidden_states

        if self.config.fp32_residual_connection:
            residual = residual.float()
        attention_output_with_bias = self.cross_attention(
            pre_cross_attn_layernorm_output,
            attention_mask=context_mask,
            key_value_states=context,
            inference_context=inference_context,
        )

        if isinstance(attention_output_with_bias, dict) and "context" in attention_output_with_bias:
            context = attention_output_with_bias["context"]

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        with self.bias_dropout_add_exec_handler():
            hidden_states = self.cross_attn_bda(self.training, self.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, self.hidden_dropout
            )

        return hidden_states, context

    @copy_signature(_forward_attention)
    def forward(self, hidden_states: Tensor, /, *args, **kwargs):
        """
        Perform a forward pass through the transformer layer.

        This method calls the core computation of a transformer layer, including
        self-attention, cross-attention (if applicable), and feed-forward operations.
        """
        # CUDA-graph key metadata and the dev mHC wrapper marker are not layer kwargs.
        kwargs.pop("dynamic_inference_decode_only", None)
        called_from_hybrid_mhc_wrapper = kwargs.pop("_called_from_hybrid_mhc_wrapper", False)
        if self.config.enable_hyper_connections and not called_from_hybrid_mhc_wrapper:
            raise RuntimeError(
                "Use the mHC TransformerLayer/Hybrid wrapper when hyper connections are enabled."
            )
        called_from_hybrid_attn_res_wrapper = kwargs.pop(
            "_called_from_hybrid_attn_res_wrapper", False
        )
        return_layer_delta = kwargs.pop("_return_layer_delta", False)
        input_is_normalized = kwargs.pop("_input_is_normalized", False)
        if self.config.enable_attention_residuals and not called_from_hybrid_attn_res_wrapper:
            raise RuntimeError(
                "TransformerLayer.forward() must not be called directly when "
                "enable_attention_residuals=True. Use AttnResTransformerLayer (selected "
                "automatically by the GPT layer specs); AttnResHybridLayer drives the "
                "wrapped layer through this path automatically for hybrid stacks."
            )
        if return_layer_delta:
            if not called_from_hybrid_attn_res_wrapper:
                raise RuntimeError(
                    "Layer deltas are only supported for the hybrid AttnRes wrapper."
                )
            return self._forward_hybrid_attn_res_delta(
                hidden_states, *args, input_is_normalized=input_is_normalized, **kwargs
            )
        if input_is_normalized:
            raise RuntimeError(
                "Pre-normalized inputs are only supported for the hybrid AttnRes wrapper."
            )
        with _otel_managed_span(
            'layer', 'megatron.layer.forward', **{'megatron.layer_number': self.layer_number}
        ):
            hidden_states, context = self._forward_attention(hidden_states, *args, **kwargs)
            with _otel_managed_span('layer', 'megatron.layer.mlp'):
                residual_stream_recompute_context = kwargs.get(
                    "residual_stream_recompute_context", None
                )
                mlp_kwargs = {
                    "padding_mask": kwargs.get("padding_mask", None),
                    "packed_seq_params": kwargs.get("packed_seq_params", None),
                }
                if residual_stream_recompute_context is not None:
                    mlp_kwargs["residual_stream_recompute_context"] = (
                        residual_stream_recompute_context
                    )
                if kwargs.get("input_ids", None) is not None:
                    mlp_kwargs["input_ids"] = kwargs["input_ids"]
                output = self._forward_mlp(
                    hidden_states, kwargs.get("inference_context", None), **mlp_kwargs
                )
            if (
                residual_stream_recompute_context is not None
                and self.config.residual_stream_recompute_num_layers == 1
            ):
                residual_stream_recompute_context.finalize(output)
            return output, context

    def _forward_hybrid_attn_res_delta(
        self, hidden_states: Tensor, *, input_is_normalized: bool = False, **kwargs
    ):
        """Return a split hybrid entry's contribution without rounding a local residual.

        This is dispatched from ``forward``, not called by the wrapper directly:
        normal module hooks (in particular parameter all-gather hooks) must run.
        Adding a scalar zero through the entry's BDA preserves its bias/dropout
        implementation without the lossy BF16 ``(input + branch) - input`` round trip.
        With ``input_is_normalized`` (AttnRes norm fusion) ``hidden_states`` is already
        the output of this entry's pre-norm, which is bypassed.
        """
        has_attention = not isinstance(self.self_attention, IdentityOp)
        has_mlp = not isinstance(self.mlp, IdentityOp)
        if has_attention == has_mlp or not isinstance(self.cross_attention, IdentityOp):
            raise ValueError(
                "Hybrid AttnRes requires exactly one attention or MLP branch per entry."
            )
        if kwargs.get("inference_context") is not None:
            raise NotImplementedError("Attention residuals do not support inference yet.")

        if has_attention:
            output_with_bias, norm_manager, norm_input = (
                self._forward_self_attention_output_with_bias(
                    hidden_states,
                    attention_mask=kwargs.get("attention_mask"),
                    rotary_pos_emb=kwargs.get("rotary_pos_emb"),
                    sequence_len_offset=kwargs.get("sequence_len_offset"),
                    packed_seq_params=kwargs.get("packed_seq_params"),
                    strict_runtime_validation=kwargs.get("strict_runtime_validation"),
                    input_is_normalized=input_is_normalized,
                )
            )
            with self.bias_dropout_add_exec_handler():
                delta = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
                    output_with_bias, output_with_bias[0].new_zeros(()), self.hidden_dropout
                )
            # Same post-step as _apply_self_attn_bda_step: commit the attention-norm offload
            # group now that the BDA no longer needs the norm input, then release the manager.
            delta = norm_manager.group_offload(delta, forced_released_tensors=[norm_input])
            self.attn_norm_manager = None
            return delta, kwargs.get("context")

        output_with_bias, residual = self._forward_mlp_output_with_bias(
            hidden_states,
            padding_mask=kwargs.get("padding_mask"),
            input_ids=kwargs.get("input_ids"),
            packed_seq_params=kwargs.get("packed_seq_params"),
            input_is_normalized=input_is_normalized,
        )
        delta = self._apply_mlp_bda_step(output_with_bias, residual, _return_layer_delta=True)
        return delta, kwargs.get("context")

    def _forward_pre_mlp_layernorm(
        self,
        hidden_states: Tensor,
        mhc_recompute_manager: Optional['CheckpointWithoutOutputManager'] = None,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
        input_is_normalized: bool = False,
    ):
        self.mlp_norm_manager = self.off_interface(
            self.offload_mlp_norm and residual_stream_recompute_context is None,
            hidden_states,
            "mlp_norm",
        )
        if input_is_normalized:
            # AttnRes norm fusion: the depth aggregation already applied pre_mlp_layernorm
            # (with this layer's weight) inside the fused kernel; bypass the module and
            # leave no norm checkpoint for _apply_mlp_bda_step to discard.
            self.pre_mlp_norm_checkpoint = None
            return hidden_states
        replay_pre_mlp_layernorm = residual_stream_recompute_context is not None and not isinstance(
            self.pre_mlp_layernorm, IdentityOp
        )
        checkpoint_pre_mlp_layernorm = (
            self.recompute_pre_mlp_layernorm
            or replay_pre_mlp_layernorm
            or (mhc_recompute_manager is not None and self.mhc_checkpoint_pre_mlp_layernorm)
        )
        if checkpoint_pre_mlp_layernorm:
            self.pre_mlp_norm_checkpoint = tensor_parallel.CheckpointWithoutOutput(
                ckpt_manager=(
                    residual_stream_recompute_context.manager
                    if replay_pre_mlp_layernorm
                    else mhc_recompute_manager
                ),
                retain_input_tensors=(
                    self._pre_mlp_layernorm_returns_residual
                    and self._get_residual_connection_for_mlp(operation="read") is None
                ),
            )
            with self.mlp_norm_manager as hidden_states:
                pre_mlp_layernorm_output = self.pre_mlp_norm_checkpoint.checkpoint(
                    apply_module(self.pre_mlp_layernorm), hidden_states
                )
        else:
            with self.mlp_norm_manager as hidden_states:
                pre_mlp_layernorm_output = apply_module(self.pre_mlp_layernorm)(hidden_states)

        if (
            residual_stream_recompute_context is not None
            and self.config.fine_grained_activation_offloading
        ):
            output = (
                pre_mlp_layernorm_output[0]
                if isinstance(pre_mlp_layernorm_output, tuple)
                else pre_mlp_layernorm_output
            )
            self.off_interface.mark_not_offload(output)

        return pre_mlp_layernorm_output

    def _maybe_unflatten_for_moe(self, hidden_states, padding_mask, input_ids, packed_seq_params):
        """Un-flatten packed sequences to restore the batch dimension for MoE.

        When inter-document masking flattens MBS > 1 into [mbs*S, 1, H], the MoE
        router sees bsz=1 and computes seq_aux_loss over the entire flattened
        sequence instead of per sample. Un-flattening to [S, mbs, H] before the
        MoE layer restores the correct per-sample structure.

        Returns:
            (hidden_states, padding_mask, input_ids, mbs) where mbs is None if no
            un-flattening was applied.
        """
        if (
            not self.is_moe_layer
            or packed_seq_params is None
            or getattr(packed_seq_params, 'tokens_per_sample', None) is None
        ):
            return hidden_states, padding_mask, input_ids, None

        tokens_per_sample = packed_seq_params.tokens_per_sample
        mbs = hidden_states.shape[0] // tokens_per_sample
        if mbs <= 1:
            return hidden_states, padding_mask, input_ids, None

        # The flattened tensor has all tokens from sample 0, then all tokens
        # from sample 1, etc. A plain reshape would keep that ordering, but we
        # need dim 0 to be the token position and dim 1 to be the sample index,
        # so view + transpose is required.
        hidden_states = hidden_states.view(mbs, tokens_per_sample, -1).transpose(0, 1).contiguous()
        if padding_mask is not None:
            padding_mask = padding_mask.view(mbs, tokens_per_sample)
        if input_ids is not None:
            input_ids = input_ids.view(mbs, tokens_per_sample)
        return hidden_states, padding_mask, input_ids, mbs

    def _maybe_reflatten_from_moe(self, output, packed_seq_params, mbs):
        """Re-flatten MoE output back to [mbs*S, 1, H] for the residual add."""
        if mbs is None:
            return output
        return output.transpose(0, 1).reshape(mbs * packed_seq_params.tokens_per_sample, 1, -1)

    def _pre_mlp_layernorm_and_residual(
        self,
        hidden_states,
        mhc_recompute_manager: Optional['CheckpointWithoutOutputManager'] = None,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
        input_is_normalized: bool = False,
    ):
        """Run pre-MLP layernorm (with optional recompute and offload), unpack a
        tuple-output layernorm, and apply the fp32-residual cast.

        ``input_is_normalized`` (AttnRes norm fusion) bypasses the norm module; see
        ``_forward_pre_mlp_layernorm``.

        Returns:
            Tuple ``(pre_mlp_layernorm_output, residual, mlp_state)`` where
            ``mlp_state`` is an opaque payload subclasses can use to thread
            extra intermediates (e.g. mHC ``mlp_h_res`` / ``mlp_hc_h_post``)
            through to ``_apply_mlp_bda_step``. A configured residual connection
            uses it for the corresponding write state; otherwise base returns ``()``.
        """
        residual_connection = self._get_residual_connection_for_mlp(operation="read")
        recompute_context = (
            residual_stream_recompute_context if residual_connection is not None else None
        )
        connection_state = ()
        if residual_connection is not None:
            hidden_states, connection_state = self._read_residual_connection(
                residual_connection, hidden_states, is_mlp=True, recompute_context=recompute_context
            )

        pre_mlp_layernorm_output = self._forward_pre_mlp_layernorm(
            hidden_states,
            mhc_recompute_manager=mhc_recompute_manager,
            residual_stream_recompute_context=recompute_context,
            input_is_normalized=input_is_normalized,
        )

        if residual_connection is not None:
            if isinstance(pre_mlp_layernorm_output, tuple):
                raise ValueError(
                    "pre_mlp_layernorm cannot return a residual when a residual connection "
                    "owns the carried state."
                )
            residual = residual_connection.residual_stream(connection_state)
        elif self._pre_mlp_layernorm_returns_residual:
            pre_mlp_layernorm_output, residual = pre_mlp_layernorm_output
        else:
            residual = hidden_states

        if residual_connection is None and self.config.fp32_residual_connection:
            residual = residual.float()

        return pre_mlp_layernorm_output, residual, connection_state

    def _forward_mlp_output_with_bias(
        self,
        hidden_states: Tensor,
        inference_context: BaseInferenceContext | None = None,
        padding_mask: Tensor | None = None,
        packed_seq_params=None,
        input_ids: Optional[Tensor] = None,
        mhc_recompute_manager: Optional['CheckpointWithoutOutputManager'] = None,
        input_is_normalized: bool = False,
    ) -> tuple[tuple[Tensor, Tensor | None], Tensor]:
        """Run pre-MLP norm and MLP/MoE, returning the raw output before BDA.

        ``input_is_normalized`` (AttnRes norm fusion): ``hidden_states`` is already the
        pre_mlp_layernorm output, so the norm module and its checkpoint are bypassed.
        """
        norm_kwargs = {"mhc_recompute_manager": mhc_recompute_manager}
        if input_is_normalized:
            norm_kwargs["input_is_normalized"] = True
        pre_mlp_layernorm_output, residual, mlp_state = self._pre_mlp_layernorm_and_residual(
            hidden_states, **norm_kwargs
        )
        if mlp_state:
            raise RuntimeError(
                "Raw HybridStack MLP execution requires an ordinary TransformerLayer "
                "without subclass-specific MLP state."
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
            mlp_output, mlp_bias = mlp_output_with_bias
            mlp_output = self._maybe_reflatten_from_moe(
                mlp_output, packed_seq_params, moe_unflatten_mbs
            )
            mlp_output_with_bias = (mlp_output, mlp_bias)

        return mlp_output_with_bias, residual

    def _forward_mlp(
        self,
        hidden_states: Tensor,
        inference_context: BaseInferenceContext | None = None,
        padding_mask: Tensor | None = None,
        packed_seq_params=None,
        input_ids: Optional[Tensor] = None,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
    ) -> Tensor | list[Tensor | None]:
        """
        Perform a forward pass through the feed-forward layer.

        Args:
            hidden_states (Tensor): Transformed hidden states before the MLP layernorm.
                Shape [seq_length, batch_size, hidden_size].
            inference_context: Inference context for optimizations.
            padding_mask (Tensor, optional): Padding mask for MoE routing.
                Shape [bsz, seq_length]. True = padding (exclude), False = valid (include).
                Only used for MoE layers to exclude padding tokens from aux loss computations.
                The MoELayer will internally transform this to [seq_length, bsz] format.
            packed_seq_params: Packed sequence parameters, used to detect flattened
                batches that need reshaping for MoE sequence load balancing.
            input_ids (Tensor, optional): Token IDs with shape [batch_size, seq_length].
                Required by hash-routed MoE layers.
            residual_stream_recompute_context: Call-local ordered replay state for the
                configured MLP residual connection.
        Returns:
            output (Tensor): Transformed hidden states of shape [s, b, h].
        """
        if residual_stream_recompute_context is None:
            pre_mlp_layernorm_output, residual, mlp_state = self._pre_mlp_layernorm_and_residual(
                hidden_states
            )
        else:
            pre_mlp_layernorm_output, residual, mlp_state = self._pre_mlp_layernorm_and_residual(
                hidden_states, residual_stream_recompute_context=residual_stream_recompute_context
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
            mlp_output, mlp_bias = mlp_output_with_bias
            mlp_output = self._maybe_reflatten_from_moe(
                mlp_output, packed_seq_params, moe_unflatten_mbs
            )
            mlp_output_with_bias = (mlp_output, mlp_bias)

        if self.config.cuda_graph_impl == "transformer_engine":
            cuda_graph_output = self._te_cuda_graph_mlp_capture_output(
                mlp_output_with_bias, residual, mlp_state
            )
            if cuda_graph_output is not None:
                return cuda_graph_output

        if residual_stream_recompute_context is None:
            return self._apply_mlp_bda_step(mlp_output_with_bias, residual, mlp_state)
        return self._apply_mlp_bda_step(
            mlp_output_with_bias,
            residual,
            mlp_state,
            residual_stream_recompute_context=residual_stream_recompute_context,
        )

    def _run_mlp(
        self,
        pre_mlp_layernorm_output: Tensor,
        residual: Tensor,
        padding_mask: Tensor | None,
        inference_context: BaseInferenceContext | None,
        input_ids: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Execute the MLP submodule with the appropriate variant.

        Picks between the recompute (te_checkpoint / tensor_parallel.checkpoint),
        chunked-prefill, and direct-call paths. Shared by both
        :class:`TransformerLayer` and :class:`HyperConnectionTransformerLayer` so
        the MLP-call branching stays in one place. ``input_ids`` (hash-based routing)
        and ``packed_seq_params`` are forwarded to MoE layers only.

        Returns:
            ``mlp_output_with_bias``: tuple of (mlp_output, mlp_bias).
        """
        nvtx_range_push(suffix="mlp")
        # Potentially chunk the MLP computation during prefill to minimize the peak activation size
        should_chunk_mlp_for_prefill = (
            self.config.mlp_chunks_for_prefill > 1
            and inference_context is not None
            and not inference_context.is_decode_only()
            and not isinstance(self.mlp, IdentityOp)
            and not self.config.transformer_impl == "inference_optimized"
        )
        should_chunk_mlp_for_training = (
            self.config.mlp_chunks_for_training > 1
            and inference_context is None
            and self.training
            and not isinstance(self.mlp, IdentityOp)
        )

        using_fused_tp_inference_kernel = (
            InferenceMode.is_active() and self.config.inference_fuse_tp_communication
        )
        moe_kwargs = {}
        if self.is_moe_layer and input_ids is not None:
            moe_kwargs["input_ids"] = input_ids
        if self.is_moe_layer and packed_seq_params is not None:
            moe_kwargs["packed_seq_params"] = packed_seq_params

        if self.recompute_mlp:
            mlp_output_with_bias = precision_aware_checkpoint(
                apply_module(self.mlp),
                self.config,
                self.pg_collection.tp,
                pre_mlp_layernorm_output,
                padding_mask=padding_mask,
                **moe_kwargs,
            )
        elif should_chunk_mlp_for_prefill or should_chunk_mlp_for_training:
            if self.is_moe_layer and self.config.sequence_parallel:
                # Slice replicated metadata into the same TP ownership frame as the
                # activations before chunking. Newer callers may already provide local masks.
                local_length = pre_mlp_layernorm_output.shape[0]

                def local_metadata(value):
                    if value is None or value.shape[1] == local_length:
                        return value
                    assert value.shape[1] == local_length * self.pg_collection.tp.size()
                    return (
                        tensor_parallel.scatter_to_sequence_parallel_region(
                            value.transpose(0, 1).contiguous(), group=self.pg_collection.tp
                        )
                        .transpose(0, 1)
                        .contiguous()
                    )

                padding_mask = local_metadata(padding_mask)
                input_ids = local_metadata(input_ids)
            mlp_output_with_bias = self._run_mlp_in_chunks(
                pre_mlp_layernorm_output,
                padding_mask,
                input_ids,
                packed_seq_params,
                (
                    self.config.mlp_chunks_for_prefill
                    if should_chunk_mlp_for_prefill
                    else self.config.mlp_chunks_for_training
                ),
            )
        else:
            if using_fused_tp_inference_kernel:
                # Set the residual for fused reduce-scatter + add + layer-norm + all-gather
                # operation in MLP's fc2.
                self._set_fc2_residual(residual)
            mlp_output_with_bias = apply_module(self.mlp)(
                pre_mlp_layernorm_output, padding_mask=padding_mask, **moe_kwargs
            )

        nvtx_range_pop(suffix="mlp")
        return mlp_output_with_bias

    def _run_mlp_in_chunks(
        self,
        hidden_states: Tensor,
        padding_mask: Tensor | None,
        input_ids: Optional[Tensor],
        packed_seq_params: Optional[PackedSeqParams],
        num_chunks: int,
    ) -> tuple[Tensor, Tensor | None]:
        """Run the MLP over ``num_chunks`` sequence chunks of ``hidden_states`` ([s, b, h]).

        For an MoE layer, every call runs expert-parallel collectives, so every EP rank must make
        the same number of calls whatever its local sequence length. The input is therefore
        always split into exactly ``num_chunks`` non-empty chunks: a sequence shorter than that
        is padded with masked dummy tokens, whose outputs are dropped. With routing replay, each
        chunk replays its own tokens' indices (see ``ChunkedRouterReplay``).

        Returns:
            ``mlp_output_with_bias``: tuple of (mlp_output, mlp_bias).
        """
        seq_len, batch_size = hidden_states.shape[:2]
        router = getattr(self.mlp, "router", None)
        pad = 0
        if self.is_moe_layer:
            pad = max(0, num_chunks - seq_len)
        else:
            num_chunks = min(num_chunks, seq_len)
        if pad and getattr(router, "routing_type", None) == "quantile_balancing":
            # The dummy tokens need a padding mask, which quantile balancing does not support yet.
            raise NotImplementedError(
                f"MLP chunking (mlp_chunks_for_training / mlp_chunks_for_prefill = {num_chunks}) "
                f"with quantile-balancing routing needs a local sequence of at least {num_chunks} "
                f"tokens, got {seq_len}: shorter sequences are padded with masked dummy tokens, "
                "and quantile balancing does not support padding masks yet."
            )
        if pad:
            hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, 0, 0, pad))
            # Mask the dummy tokens even without a caller mask, so the router leaves them out
            # of its aux-loss, z-loss and expert-bias token counts.
            if padding_mask is None:
                padding_mask = torch.zeros(
                    (batch_size, seq_len), dtype=torch.bool, device=hidden_states.device
                )
            padding_mask = torch.nn.functional.pad(padding_mask, (0, pad), value=True)
            if input_ids is not None:
                input_ids = torch.nn.functional.pad(input_ids, (0, pad))

        # tensor_split, unlike chunk, always returns exactly num_chunks pieces.
        chunks = hidden_states.tensor_split(num_chunks, dim=0)
        padding_mask_chunks = (
            padding_mask.tensor_split(num_chunks, dim=1)
            if padding_mask is not None
            else (None,) * num_chunks
        )
        input_id_chunks = (
            input_ids.tensor_split(num_chunks, dim=1)
            if self.is_moe_layer and input_ids is not None
            else (None,) * num_chunks
        )
        replay = ChunkedRouterReplay(
            getattr(router, "router_replay", None),
            [chunk.shape[0] * batch_size for chunk in chunks],
            pad * batch_size,
            # MoELayer checkpoints each call under selective "moe" recompute.
            chunks_recompute=getattr(self.mlp, "moe_layer_recompute", False) and self.mlp.training,
        )

        # Compute outputs for each chunk, preserving sequence-aligned MoE metadata.
        outputs = []
        for i, (chunk, padding_mask_chunk, input_id_chunk) in enumerate(
            zip(chunks, padding_mask_chunks, input_id_chunks)
        ):
            chunk_moe_kwargs = {}
            if input_id_chunk is not None:
                chunk_moe_kwargs["input_ids"] = input_id_chunk
            if self.is_moe_layer:
                chunk_moe_kwargs["packed_seq_params"] = packed_seq_params
            replay_topk_idx = replay.chunk_indices(i)
            if replay_topk_idx is not None:
                chunk_moe_kwargs["replay_topk_idx"] = replay_topk_idx
            outputs.append(
                apply_module(self.mlp)(chunk, padding_mask=padding_mask_chunk, **chunk_moe_kwargs)
            )
            replay.after_chunk()
        replay.finish()

        # Aggregate chunk outputs, dropping the dummy tokens.
        mlp_output = torch.cat([out for out, _ in outputs], dim=0)[:seq_len]
        bias_chunks = [bias for _, bias in outputs if bias is not None]
        # elements in bias_chunks are the same for all chunks, so we can just use the first one
        bias_output = bias_chunks[0] if bias_chunks else None
        return mlp_output, bias_output

    def _apply_mlp_bda_step(
        self,
        mlp_output_with_bias: tuple[Tensor, Tensor | None],
        residual: Tensor,
        mlp_state: tuple = (),
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
        *,
        _return_layer_delta: bool = False,
        mlp_norm_input: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Perform operations after the MLP computation: bias-dropout-add for
        the MLP output + post-step offload commit + viewless-tensor wrap.

        Subclasses may override this to consume custom intermediates threaded via
        ``mlp_state``. Base uses that state for an optional residual connection and
        otherwise performs the ordinary bias-dropout-add.

        Args:
            mlp_output_with_bias (Tensor): Output tensor of the MLP layer with bias.
            residual (Tensor): Residual tensor.
            mlp_state: Opaque payload from ``_pre_mlp_layernorm_and_residual``. Default ``()``.
            _return_layer_delta (bool): Internal split-hybrid AttnRes mode: omit the residual
                addition while retaining norm ownership and recompute hooks.
            mlp_norm_input (Tensor, optional): Input owned by the pre-MLP norm offload group.
                Defaults to ``residual``. AttnRes supplies this separately because its BDA
                residual is the running partial sum, not the aggregated norm input.

        Returns:
            output (Tensor): Transformed hidden states of shape [s, b, h].
        """
        # Back-compat shim: prior to the MLP-hook refactor this method was named
        # `_forward_post_mlp` and took only (mlp_output_with_bias, residual). If a
        # subclass still overrides the legacy name, route through it and emit a
        # DeprecationWarning. `mlp_state` is dropped — the legacy contract didn't
        # have it. The override is resolved once in __init__ so this hot path stays
        # a single attribute check. To be removed in a future release.
        if self._legacy_forward_post_mlp is not None:
            warnings.warn(
                "TransformerLayer._forward_post_mlp has been renamed to "
                "_apply_mlp_bda_step and gained an `mlp_state` parameter. "
                "Override `_apply_mlp_bda_step` instead; the legacy hook "
                "will be removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
            return self._legacy_forward_post_mlp(self, mlp_output_with_bias, residual)

        using_fused_tp_inference_kernel = (
            InferenceMode.is_active() and self.config.inference_fuse_tp_communication
        )

        residual_connection = self._get_residual_connection_for_mlp(operation="write")
        recompute_context = (
            residual_stream_recompute_context if residual_connection is not None else None
        )
        if self.recompute_pre_mlp_layernorm and self.pre_mlp_norm_checkpoint is not None:
            # discard the output of the pre-mlp layernorm and register the recompute
            # as a gradient hook of mlp_output_with_bias[0] (no checkpoint exists when the
            # AttnRes norm fusion bypassed the norm)
            self.pre_mlp_norm_checkpoint.discard_output_and_register_recompute(
                mlp_output_with_bias[0]
            )

        # TODO: could we move `bias_dropout_add_exec_handler` itself
        # inside the module provided in the `bias_dropout_add_spec` module?
        nvtx_range_push(suffix="mlp_bda")
        if using_fused_tp_inference_kernel:
            # In inference optimized transformer layer, there is no bias and dropout
            # The remaining residual add is already handled inside the
            # MLP module.
            hidden_states = mlp_output_with_bias[0]
        elif residual_connection is not None:
            if not mlp_state:
                raise RuntimeError("Missing state for the MLP residual connection.")
            write_recompute_context = (
                recompute_context
                if recompute_context is not None and not recompute_context.is_block_end
                else None
            )
            grad_scope = (
                self.bias_dropout_add_exec_handler()
                if write_recompute_context is None
                else nullcontext()
            )
            with grad_scope:
                hidden_states = self._write_residual_connection(
                    residual_connection,
                    mlp_output_with_bias,
                    mlp_state,
                    is_mlp=True,
                    recompute_context=write_recompute_context,
                )
        else:
            with self.bias_dropout_add_exec_handler():
                hidden_states = self.mlp_bda(self.training, self.config.bias_dropout_fusion)(
                    mlp_output_with_bias,
                    residual.new_zeros(()) if _return_layer_delta else residual,
                    self.hidden_dropout,
                )
        nvtx_range_pop(suffix="mlp_bda")
        # Delay the offload of the mlp norm until after the mlp_bda has been computed
        # because the residual is needed in the mlp_bda.
        if self.mlp_norm_manager is not None:
            norm_input = residual if mlp_norm_input is None else mlp_norm_input
            forced_released_tensors = [norm_input] if residual_connection is None else []
            hidden_states = self.mlp_norm_manager.group_offload(
                hidden_states, forced_released_tensors=forced_released_tensors
            )
            self.mlp_norm_manager = None

        # Jit compiled function creates 'view' tensor. This tensor
        # potentially gets saved in the MPU checkpoint function context,
        # which rejects view tensors. While making a viewless tensor here
        # won't result in memory savings (like the data loader, or
        # p2p_communication), it serves to document the origin of this
        # 'view' tensor.
        output = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )

        return output

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """
        Generate a sharded state dictionary for the transformer layer.

        Args:
            prefix (str, optional): Prefix to be added to all keys in the state dict.
            sharded_offsets (tuple, optional): Tuple of sharding offsets.
            metadata (Optional[dict], optional): Additional metadata for sharding.

        Returns:
            ShardedStateDict: A dictionary containing the sharded state of the transformer layer.
        """
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        prefixed_map = {
            f'{prefix}{k}': f'{prefix}{v}'
            for k, v in self.submodules_config.sharded_state_dict_keys_map.items()
        }
        if prefixed_map:
            apply_prefix_mapping(sharded_state_dict, prefixed_map)
        return sharded_state_dict

    def configure_fused_tp_inference(
        self,
        skip_qkv_norm_and_all_gather: bool = False,
        fc2_next_layer_norm_weights: Optional[Tensor] = None,
    ):
        """
        Configure settings for fused TP communication in inference mode.

        Args:
            skip_qkv_norm (bool): Whether to skip norm and all-gather for linear_qkv.
            fc2_next_layer_norm_weights (Optional[Tensor]): Next layer's QKV norm weights
                for current layer's MLP FC2.
        """
        self.self_attention.linear_qkv.skip_norm_and_all_gather = skip_qkv_norm_and_all_gather

        # Use current layer's own MLP FC1 norm weights for attention's/mixer's out_proj
        mlp_fc1_weights = self.get_mlp_layer_norm_weights()
        self._set_proj_next_layer_norm_weights(mlp_fc1_weights)

        self.mlp.linear_fc1.skip_norm_and_all_gather = True
        # Use next layer's attention norm weights for current layer's MLP FC2
        self._set_fc2_next_layer_norm_weights(fc2_next_layer_norm_weights)

    def _set_proj_next_layer_norm_weights(self, weights: Tensor):
        """Set next layer norm weights for attention/mixer's linear_proj."""
        self.self_attention.linear_proj._set_next_layer_norm_weights(weights)

    def _set_fc2_next_layer_norm_weights(self, weights: Optional[Tensor]):
        """Set next layer norm weights for MLP FC2."""
        if weights is None:
            # Create dummy tensor for last layer (same shape as fc1 norm weights)
            weights = torch.empty_like(self.get_mlp_layer_norm_weights())
        self.mlp.linear_fc2._set_next_layer_norm_weights(weights)

    def _set_proj_residual(self, residual: Tensor):
        """Set residual for attention's/mixer's out_proj (linear_proj)."""
        self.self_attention.linear_proj._set_residual(residual)

    def _set_fc2_residual(self, residual: Tensor):
        """Set residual for MLP FC2."""
        self.mlp.linear_fc2._set_residual(residual)

    def get_mlp_layer_norm_weights(self) -> Tensor:
        """
        Get the MLP FC1 layer norm weights.

        Returns:
            Tensor: The layer norm weight data.
        """
        return self.mlp.linear_fc1.layer_norm_weight.data

    def get_qkv_layer_norm_weights(self) -> Tensor:
        """
        Get the QKV layer norm weights.

        Returns:
            Tensor: The layer norm weight data.
        """
        return self.self_attention.linear_qkv.layer_norm_weight.data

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
        # Inference mode. CUDA graphs are used in the decode phase only, when attn mask is None
        elif InferenceMode.is_active() and (
            hasattr(self, 'cudagraph_manager')
            # Owned by the model-level graph `_setup_mtp_cuda_graphs` installs; a nested
            # per-layer graph can be neither captured nor replayed ("Cannot prepare for
            # replay during capturing stage").
            and not self.is_mtp_layer
            and kwargs['attention_mask'] is None
            and (
                (kwargs.get('inference_context') is not None)
                or (kwargs.get('inference_params') is not None)
            )
            and not self.config.cuda_graph_modules  # empty-list = per-layer CUDA graphs
        ):
            if kwargs['inference_context'].is_static_batching():
                using_cuda_graph = kwargs['inference_context'].is_decode_only()
            else:
                # it can happen that non-decode steps have a token count greater than the max
                # supported cuda graph token count. In that case this flag will be set to
                # False by initialize_attention, and we should not use cuda graphs.
                using_cuda_graph = kwargs['inference_context'].using_cuda_graph_this_step()
            if using_cuda_graph:
                return True
        return False

    def backward_dw_cudagraph(self, microbatch_idx):
        """
        CUDA Graph backward weight gradient computation for this layer.
        """
        cg_index = microbatch_idx % len(self.te_cuda_graphs)
        if not hasattr(self.te_cuda_graphs[cg_index], 'backward_dw'):
            return
        self.te_cuda_graphs[cg_index].backward_dw()

    def offload_scope_in_cuda_graph(self, *, require_concrete_modules: bool = False) -> bool:
        """Return whether this layer's CUDA Graph scope contains an offload boundary.

        Args:
            require_concrete_modules: When ``True``, ignore configured scopes whose branch is an
                ``IdentityOp``. HybridStack uses this mode because it represents attention and
                MLP/MoE branches as separate ``TransformerLayer`` instances that share one config.
                The default preserves the regular GPT ``TransformerLayer`` scope semantics.

        An empty ``cuda_graph_modules`` list means whole-layer capture, but the legacy
        fine-grained-offload integration does not install a per-module event boundary for that
        scope. ``TransformerConfig`` warns about that shared GPT/Hybrid limitation; keep returning
        ``False`` here until whole-layer attention, norm, and expert boundaries are handled
        together.
        """
        if not self.config.fine_grained_activation_offloading:
            return False

        cuda_graph_modules = self.config.cuda_graph_modules
        if not cuda_graph_modules:
            return False

        if CudaGraphModule.attn in cuda_graph_modules and (
            self.offload_core_attn or self.offload_attn_proj or self.offload_qkv_linear
        ):
            has_attention = not (
                isinstance(self.self_attention, IdentityOp)
                and isinstance(self.cross_attention, IdentityOp)
            )
            if not require_concrete_modules or has_attention:
                return True

        if (
            not self.is_moe_layer
            and CudaGraphModule.mlp in cuda_graph_modules
            and self.offload_mlp_norm
        ):
            if not require_concrete_modules or not isinstance(self.mlp, IdentityOp):
                return True

        return False

    def _set_offload_modules(self):
        """Set the offload modules for the transformer layer."""
        if self.config.fine_grained_activation_offloading:
            self.offload_attn_norm = (
                "attn_norm" in self.config.offload_modules and self.mhc_checkpoint_input_layernorm
            )
            self.offload_qkv_linear = "qkv_linear" in self.config.offload_modules
            self.offload_core_attn = "core_attn" in self.config.offload_modules
            self.offload_attn_proj = "attn_proj" in self.config.offload_modules
            self.offload_mlp_norm = (
                "mlp_norm" in self.config.offload_modules and self.mhc_checkpoint_pre_mlp_layernorm
            )
            self.offload_expert_fc1 = "expert_fc1" in self.config.offload_modules
            self.offload_moe_act = "moe_act" in self.config.offload_modules
        else:
            self.offload_attn_norm = False
            self.offload_qkv_linear = False
            self.offload_core_attn = False
            self.offload_attn_proj = False
            self.offload_mlp_norm = False
            self.offload_expert_fc1 = False
            self.offload_moe_act = False

    def get_layer_norm_weights(self):
        """
        Get the weights of all layernorms (attention and MLP) in the transformer layer.
        Returns:
            List[Tensor]: A list of layernorm weight tensors.
        """
        return


class TransformerLayer(TECudaGraphTransformerLayerMixin, _TransformerLayer):
    """A single transformer layer mapping [s, b, h] inputs to outputs of the same size.

    The TE mixin precedes the implementation so it can wrap attention and initialize
    graph state after layer construction. TE behavior is enabled only by config.
    """

    def __call__(self, *args, **kwargs):
        # Defined on this class so it runs before TECudaGraphMixin.__call__ in the MRO.
        # Extract mhc_recompute_manager before CUDA graph manager processes kwargs,
        # since MHCCheckpointManager is not a CUDA-graph-supported type. mHC layers
        # take it in their own __call__ and arrive here without the kwarg, so keep
        # the manager they already stored.
        if "mhc_recompute_manager" in kwargs or not self.supports_mhc_connections:
            self._mhc_recompute_manager = kwargs.pop("mhc_recompute_manager", None)
        kwargs.pop("is_last_layer_in_recompute_block", None)

        if self._should_call_local_cudagraph(*args, **kwargs):
            # Inference mode.
            if kwargs.get('inference_context') is not None:
                # dynamic_inference_decode_only is not a real argument to forward, it is only used
                # to differentiate the cuda graph used for decode from the one used for non-decode
                # inference.
                kwargs["dynamic_inference_decode_only"] = kwargs[
                    'inference_context'
                ].is_decode_only()

        return super().__call__(*args, **kwargs)


class AttnResTransformerLayer(TransformerLayer):
    """A transformer layer with Attention Residuals (AttnRes, arXiv:2603.15031).

    Extends TransformerLayer by replacing the residual capture of both sublayers
    with a per-token softmax attention over depth sources. The hidden state
    carried between layers is the intra-block partial sum; the depth-source
    list is owned by the enclosing TransformerBlock (or MTP layer) and passed
    per call as the ``attn_res_sources`` keyword (a tuple whose arity is a
    static per-layer constant).

    For each sublayer::

        h = AttentionResidual(sources [+ partial])   # softmax over depth, fp32
        out = sublayer(norm(h))
        partial = partial + dropout(out)             # BDA; plain dropout at block starts

    Cross-attention is not supported. Training-only for now: inference contexts
    are rejected at the top of ``forward``.
    """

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
    ):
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

        assert isinstance(
            self.cross_attention, IdentityOp
        ), "AttnResTransformerLayer does not support cross-attention."

        block_layers = self.config.attn_res_block_layers
        if is_mtp_layer:
            # MTP layers attend over the completed trunk history (all sources
            # plus the trailing partial block) and never open a new block; their
            # own input (eh_proj output) is the fresh partial sum.
            self.attn_res_is_block_start = False
            self.attn_res_num_sources = attn_res_final_num_sources(
                self.config.num_layers, block_layers
            )
        else:
            self.attn_res_is_block_start = is_attn_res_block_start(self.layer_number, block_layers)
            self.attn_res_num_sources = attn_res_num_sources(self.layer_number, block_layers)

        # Norm fusion: the aggregation emits norm(h) with the norm module's own weight, so it
        # applies per sublayer wherever the norm exists as a standalone module. Specs that fold
        # the norm into the first linear (TE LayerNormLinear) leave an IdentityOp here; those
        # sublayers keep the unfused aggregation.
        self.attn_res_norm_fusion = self.config.attn_res_norm_fusion

        def has_standalone_norm(norm):
            return not isinstance(norm, IdentityOp) and isinstance(
                getattr(norm, "weight", None), torch.Tensor
            )

        self._fuse_input_norm = self.attn_res_norm_fusion and has_standalone_norm(
            self.input_layernorm
        )
        self._fuse_pre_mlp_norm = self.attn_res_norm_fusion and has_standalone_norm(
            self.pre_mlp_layernorm
        )
        attn_res_recompute = self.config.recompute_granularity == 'selective' and 'attn_res' in (
            self.config.recompute_modules or []
        )
        self.self_attention_attn_res = AttentionResidual(
            self.config, self.layer_number, recompute=attn_res_recompute
        )
        self.mlp_attn_res = AttentionResidual(
            self.config, self.layer_number, recompute=attn_res_recompute
        )

    def forward(self, *args, **kwargs):
        """Forward pass threading the depth-source tuple into both sublayers."""
        kwargs.pop("dynamic_inference_decode_only", None)
        attn_res_sources = kwargs.pop("attn_res_sources", None)
        if attn_res_sources is None:
            raise RuntimeError(
                "AttnResTransformerLayer requires the attn_res_sources keyword; it is "
                "provided by TransformerBlock / MultiTokenPredictionLayer. An execution "
                "path that does not thread it (e.g. full recompute, the fine-grained "
                "EP-overlap schedule, or inference) cannot run attention residuals."
            )
        if (
            kwargs.get("inference_context") is not None
            or kwargs.get("inference_params") is not None
        ):
            raise NotImplementedError("Attention residuals do not support inference yet.")
        assert len(attn_res_sources) == self.attn_res_num_sources, (
            f"layer {self.layer_number}: expected {self.attn_res_num_sources} depth "
            f"sources, got {len(attn_res_sources)}; block-boundary bookkeeping is broken"
        )

        hidden_states, context = self._forward_attention(
            *args, attn_res_sources=attn_res_sources, **kwargs
        )
        output = self._forward_mlp(
            hidden_states,
            kwargs.get("inference_context", None),
            padding_mask=kwargs.get("padding_mask", None),
            input_ids=kwargs.get("input_ids", None),
            packed_seq_params=kwargs.get("packed_seq_params", None),
            attn_res_sources=attn_res_sources,
        )
        return output, context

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
        inference_context: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        input_ids: Optional[Tensor] = None,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
        strict_runtime_validation: Optional[bool] = None,
        *,
        attn_res_sources: Tuple[Tensor, ...] = (),
        inference_params: Optional[Any] = None,
    ):
        """Attention sublayer with AttnRes residual handling.

        At block-start layers the incoming hidden state was just appended to the
        depth sources by the caller, so there is no partial sum: the sublayer
        output starts a new one (plain bias + dropout, no residual add).
        """
        if residual_stream_recompute_context is not None:
            raise TypeError(
                "'residual_stream' recomputation (wide residuals) cannot be combined with "
                "attention residuals."
            )
        # At non-block-start layers the incoming hidden state IS the partial sum.
        partial = None if self.attn_res_is_block_start else hidden_states
        values = list(attn_res_sources) if partial is None else [*attn_res_sources, partial]

        nvtx_range_push(suffix="self_attention_attn_res")
        aggregated = self.self_attention_attn_res(
            values,
            output_norm_weight=self.input_layernorm.weight if self._fuse_input_norm else None,
        )
        nvtx_range_pop(suffix="self_attention_attn_res")

        attention_output_with_bias, attn_norm_manager, attn_norm_input = (
            self._forward_self_attention_output_with_bias(
                aggregated,
                attention_mask=attention_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                attention_bias=attention_bias,
                inference_context=None,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                strict_runtime_validation=strict_runtime_validation,
                input_is_normalized=self._fuse_input_norm,
            )
        )

        nvtx_range_push(suffix="self_attn_bda")
        with self.bias_dropout_add_exec_handler():
            if partial is None:
                # First sublayer of a depth block: no residual add. Keep the
                # partial sum in the residual-stream dtype so the payload cat /
                # downstream BDAs never get silently promoted.
                attention_output, attention_bias_out = attention_output_with_bias
                if attention_bias_out is not None:
                    attention_output = attention_output + attention_bias_out
                hidden_states = torch.nn.functional.dropout(
                    attention_output, p=self.hidden_dropout, training=self.training
                ).to(values[0].dtype)
            else:
                hidden_states = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
                    attention_output_with_bias, partial, self.hidden_dropout
                )
        nvtx_range_pop(suffix="self_attn_bda")

        # Same post-step as _apply_self_attn_bda_step: commit the attention-norm offload
        # group now that the BDA no longer needs the norm input, then release the manager.
        hidden_states = attn_norm_manager.group_offload(
            hidden_states, forced_released_tensors=[attn_norm_input]
        )
        self.attn_norm_manager = None
        # The forward is done with the aggregation output; under 'attn_res' recompute release
        # it now and rebuild it when the gradient of this sublayer's output arrives, which is
        # before the input-norm checkpoint's own hook (on the attention output) and backward.
        self.self_attention_attn_res.discard_output_and_register_recompute(hidden_states)

        return hidden_states, context

    def _forward_mlp(
        self,
        hidden_states: Tensor,
        inference_context: Optional[BaseInferenceContext] = None,
        padding_mask: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        input_ids: Optional[Tensor] = None,
        residual_stream_recompute_context: ResidualStreamRecomputeContext | None = None,
        *,
        attn_res_sources: Tuple[Tensor, ...] = (),
    ):
        """MLP sublayer with AttnRes residual handling.

        The incoming hidden state is always the (non-empty) partial sum here:
        block boundaries only fall on attention sublayers.
        """
        if residual_stream_recompute_context is not None:
            raise TypeError(
                "'residual_stream' recomputation (wide residuals) cannot be combined with "
                "attention residuals."
            )
        partial = hidden_states
        values = [*attn_res_sources, partial]

        nvtx_range_push(suffix="mlp_attn_res")
        aggregated = self.mlp_attn_res(
            values,
            output_norm_weight=self.pre_mlp_layernorm.weight if self._fuse_pre_mlp_norm else None,
        )
        nvtx_range_pop(suffix="mlp_attn_res")

        # The aggregated input belongs to the norm offload group, while the BDA
        # residual is the independently owned partial sum.
        mlp_output_with_bias, mlp_norm_input = self._forward_mlp_output_with_bias(
            aggregated,
            inference_context=inference_context,
            padding_mask=padding_mask,
            input_ids=input_ids,
            packed_seq_params=packed_seq_params,
            input_is_normalized=self._fuse_pre_mlp_norm,
        )

        output = self._apply_mlp_bda_step(
            mlp_output_with_bias, partial, mlp_norm_input=mlp_norm_input
        )
        # See _forward_attention: the sublayer output's gradient precedes the pre-MLP norm
        # checkpoint's hook (on the MLP output), so the aggregation is rebuilt first.
        self.mlp_attn_res.discard_output_and_register_recompute(output)
        return output


class MoETransformerLayer(TransformerLayer):
    """
    A Transformer layer specialized for Mixture-of-Experts (MoE) architectures.

    Implements specific functionality to support CUDA graph capture for MoE layers.
    Due to the dynamic nature of MoE, capturing the entire layer in a single CUDA graph
    can be challenging. This class supports "partial" CUDA graphs by decomposing the
    MLP forward pass into router, expert-compute, and post-process stages.
    """

    def __init__(self, *args, **kwargs):
        self.is_moe_layer = True
        self.use_partial_cudagraphs = False
        self.moe_layer_recompute = False
        self._local_cudagraph_attr_names = None

        super().__init__(*args, **kwargs)

    def _should_call_local_cudagraph(self, *args, **kwargs):
        """
        Controls whether the full-layer cudagraph_manager captures the entire forward call
        as a single graph. Returns False to skip full-layer capture and route through _forward_mlp.

        MoE layers have two cudagraph modes:
        - Full-layer (use_partial_cudagraphs=False): the full-layer cudagraph_manager captures
          the forward pass as one graph. This is used during inference.
        - Partial (use_partial_cudagraphs=True): the full-layer manager is bypassed (returns
          False), and _forward_mlp routes through cudagraph_manager_router and
          cudagraph_manager_postprocess, which are monkey-patched onto _forward_mlp_router
          and _forward_mlp_postprocess by CudaGraphManager.__init__. The expert dispatch
          in between runs eagerly. This is used during training.
        """
        if self.use_partial_cudagraphs:
            return False
        if self.config.cuda_graph_impl != "local":
            return False
        return super()._should_call_local_cudagraph(*args, **kwargs)

    def transition_cudagraph_scope(self, mode):
        """Transition between full-layer and partial CUDA graph capture.

        Args:
            mode: 'full' for inference (full-layer capture) or 'partial' for training
            (router + postprocess captured, expert dispatch runs eagerly).
        """
        from megatron.core.transformer.cuda_graphs import CudaGraphManager

        if mode == 'partial':
            self.use_partial_cudagraphs = True
            self.moe_layer_recompute = (
                self.config.recompute_granularity == 'selective'
                and "moe" in self.config.recompute_modules
                and self.config.cuda_graph_impl == "local"
            )
            if not hasattr(self, 'cudagraph_manager_router'):
                self.cudagraph_manager_router = CudaGraphManager(
                    self.config, self, function_name="_forward_mlp_router"
                )
            if not hasattr(self, 'cudagraph_manager_postprocess'):
                self.cudagraph_manager_postprocess = CudaGraphManager(
                    self.config, self, function_name="_forward_mlp_postprocess"
                )
        elif mode == 'full':
            self.use_partial_cudagraphs = False
            self.mlp.fwd_execution_map = ["route", "expert_compute", "postprocess"]
            assert hasattr(self, 'cudagraph_manager'), (
                "MoETransformerLayer missing full cudagraph_manager; "
                "expected it to be created at __init__ with scope = [] "
            )
        else:
            raise ValueError(f"Unknown MoE cudagraph mode: {mode}, expected 'full' or 'partial'")

    def create_mcore_cudagraph_manager(self, config):
        """
        Initializes the CUDA graph manager(s) for the MoE layer.

        Unlike the standard layer which typically uses a single manager, this method
        can configure multiple graph managers if partial CUDA graphs are enabled via
        `cuda_graph_modules`. This allows capturing the static parts of the MoE pass
        while leaving the expert computation to execute eagerly.
        """

        assert self.config.cuda_graph_impl == "local"

        from megatron.core.transformer.cuda_graphs import CudaGraphManager

        if (
            not self.config.cuda_graph_modules
            and self.config.inference_cuda_graph_scope != InferenceCudaGraphScope.block
        ) or CudaGraphModule.moe in self.config.cuda_graph_modules:
            self.cudagraph_manager = CudaGraphManager(config)
        elif (
            CudaGraphModule.moe_router in self.config.cuda_graph_modules
            or CudaGraphModule.moe_preprocess in self.config.cuda_graph_modules
        ):
            self.transition_cudagraph_scope('partial')

    def _resolve_token_dispatcher_attr(self, attr_name: str) -> tuple[Any, str]:
        parent_attr_name, _, leaf_attr_name = attr_name.rpartition('.')
        obj = self.mlp.token_dispatcher
        for parent_name in parent_attr_name.split('.') if parent_attr_name else ():
            obj = getattr(obj, parent_name)
        return obj, leaf_attr_name or attr_name

    def _restore_token_dispatcher_attrs(self, attr_outputs):
        assert len(attr_outputs) == len(self._local_cudagraph_attr_names)
        for attr_name, attr in zip(self._local_cudagraph_attr_names, attr_outputs):
            obj, name = self._resolve_token_dispatcher_attr(attr_name)
            setattr(obj, name, attr)

    def _get_token_dispatcher_attrs(self):
        attr_names = []
        token_dispatcher_attr_outputs = []
        for attr_name in self.mlp.token_dispatcher.cudagraph_attrs:
            obj, name = self._resolve_token_dispatcher_attr(attr_name)
            attr = getattr(obj, name)
            if torch.is_tensor(attr):
                attr_names.append(attr_name)
                token_dispatcher_attr_outputs.append(attr)

        return tuple(attr_names), token_dispatcher_attr_outputs

    def _synchronize_router_host_outputs(self, attr_outputs):
        """Wait for partial-router graph outputs only when they reside on the host."""
        if not any(attr.device.type == "cpu" for attr in attr_outputs):
            return

        if not hasattr(self, '_router_dtoh_event'):
            self._router_dtoh_event = torch.cuda.Event()
        self._router_dtoh_event.record()
        self._router_dtoh_event.synchronize()

    def _forward_mlp_router(
        self, hidden_states, padding_mask=None, input_ids=None, packed_seq_params=None
    ):
        """
        Executes the router phase of the MoE block.

        This includes the pre-MLP layernorm and the routing logic.
        This method is isolated so it can be captured by `cudagraph_manager_router`.
        """

        self.mlp.fwd_execution_map = "route"
        pre_mlp_layernorm_output, residual, _ = self._pre_mlp_layernorm_and_residual(hidden_states)

        hidden_states, probs, shared_expert_output = apply_module(self.mlp)(
            pre_mlp_layernorm_output,
            intermediate_tensors=(),
            padding_mask=padding_mask,
            input_ids=input_ids,
            packed_seq_params=packed_seq_params,
        )

        if self.use_partial_cudagraphs:
            attr_names, token_dispatcher_attr_outputs = self._get_token_dispatcher_attrs()
            if self._local_cudagraph_attr_names is None:
                self._local_cudagraph_attr_names = attr_names
            else:
                assert attr_names == self._local_cudagraph_attr_names
        else:
            # For eager mode, no need to pass the token_dispatcher attributes
            token_dispatcher_attr_outputs = []

        return (
            residual,
            hidden_states,
            probs,
            shared_expert_output,
            *token_dispatcher_attr_outputs,
        )

    def _forward_mlp_expert_compute(self, hidden_states, probs, token_dispatcher_attr_outputs):
        """
        Executes the actual computation of the experts.

        This phase takes the routing information and inputs, dispatches them to the
        appropriate experts, and computes the results. In partial graph modes, this
        step runs eagerly between the router and postprocess graph replays.
        """

        if self.use_partial_cudagraphs:
            # Restore the token dispatcher attrs returned on the router graph's output surface.
            self._restore_token_dispatcher_attrs(token_dispatcher_attr_outputs)

        self.mlp.fwd_execution_map = "expert_compute"
        return apply_module(self.mlp)(None, intermediate_tensors=(hidden_states, probs))

    def _forward_mlp_postprocess(self, residual, output, shared_expert_output, mlp_bias):
        """
        Executes the post-processing phase of the MoE block.

        Handles combining the expert outputs, applying biases, re-registering
        activation recomputation hooks if necessary, and performing the final
        Bias-Dropout-Add. This method is isolated so it can be captured by cudagraphs.

        """

        self.mlp.fwd_execution_map = "postprocess"
        output = apply_module(self.mlp)(None, intermediate_tensors=(output, shared_expert_output))
        return self._apply_mlp_bda_step((output, mlp_bias), residual)

    def _forward_mlp(
        self,
        hidden_states,
        inference_context=None,
        padding_mask=None,
        input_ids=None,
        packed_seq_params=None,
    ):
        """
        Orchestrates the MLP forward pass, handling partial CUDA graph execution logic.

        If `use_partial_cudagraphs` is True, this method stitches together the
        router, expert_compute, and postprocess calls.
        """

        if inference_context is not None:
            assert not self.use_partial_cudagraphs, (
                "Partial cudagraphs for MoEs were detected during inference!"
                "Please do not use --cuda-graph-modules moe_router moe_preprocess "
                "alongside inference."
            )

        def _forward_mlp_partial_cudagraphs(
            hidden_states,
            inference_context=None,
            padding_mask=None,
            input_ids=None,
            packed_seq_params=None,
        ):
            router_outputs = self._forward_mlp_router(
                hidden_states,
                padding_mask=padding_mask,
                input_ids=input_ids,
                packed_seq_params=packed_seq_params,
            )
            (
                residual,
                hidden_states,
                probs,
                shared_expert_output,
                *token_dispatcher_attr_outputs,
            ) = router_outputs

            # CUDA outputs remain ordered by the graph-completion event. Only host outputs need
            # a CPU-blocking wait before the eager dispatcher can consume them.
            self._synchronize_router_host_outputs(token_dispatcher_attr_outputs)

            expert_output, mlp_bias = self._forward_mlp_expert_compute(
                hidden_states, probs, token_dispatcher_attr_outputs
            )
            return self._forward_mlp_postprocess(
                residual, expert_output, shared_expert_output, mlp_bias
            )

        if self.use_partial_cudagraphs:
            hidden_states, padding_mask, input_ids, moe_unflatten_mbs = (
                self._maybe_unflatten_for_moe(
                    hidden_states, padding_mask, input_ids, packed_seq_params
                )
            )

            if self.moe_layer_recompute:
                result = precision_aware_checkpoint(
                    _forward_mlp_partial_cudagraphs,
                    self.config,
                    self.pg_collection.tp,
                    hidden_states,
                    padding_mask=padding_mask,
                    input_ids=input_ids,
                    packed_seq_params=packed_seq_params,
                )
            else:
                result = _forward_mlp_partial_cudagraphs(
                    hidden_states,
                    padding_mask=padding_mask,
                    input_ids=input_ids,
                    packed_seq_params=packed_seq_params,
                )

            result = self._maybe_reflatten_from_moe(result, packed_seq_params, moe_unflatten_mbs)

            return result
        else:
            return super()._forward_mlp(
                hidden_states,
                padding_mask=padding_mask,
                packed_seq_params=packed_seq_params,
                input_ids=input_ids,
            )


def __getattr__(name):
    """Resolve the legacy mHC layer import to its canonical implementation."""
    if name == "HyperConnectionTransformerLayer":
        from megatron.core.transformer.hyper_connection_transformer_layer import (
            HyperConnectionTransformerLayer,
        )

        return HyperConnectionTransformerLayer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
