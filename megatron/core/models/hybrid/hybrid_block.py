# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2024, Tri Dao, Albert Gu.

# Some of this code was adopted from https://github.com/state-spaces/mamba/
# This source code is licensed under the Apache license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from megatron.core.context_parallel import ContextParallelLayoutManager, CPLayout, THDCPLayoutPlan
from megatron.core.context_parallel.module import get_cp_boundary_layout
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.enums import Fp8Recipe
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.fp4_utils import get_fp4_context, get_layer_fp4_context
from megatron.core.fp8_utils import get_fp8_context, get_layer_fp8_context
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.hybrid.hybrid_layer_allocation import (
    get_layer_type_list_from_layer_config_list,
    validate_layer_group,
    validate_segment_layers,
)
from megatron.core.models.hybrid.layers import utils as layer_utils
from megatron.core.models.hybrid.layers.hybrid_attention_residual import AttnResHybridLayer
from megatron.core.models.hybrid.layers.hybrid_hyper_connection import HyperConnectionHybridLayer
from megatron.core.models.hybrid.shortcut_block import (
    ShortcutMoEBlock,
    group_layers_into_shortcut_blocks,
)
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group, resolve_tp_cp_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.recompute import checkpointed_forward
from megatron.core.ssm.context_parallel.chunkwise import build_packed_sequence_cp_metadata
from megatron.core.ssm.mamba_layer import MambaLayer
from megatron.core.tensor_observation import is_observing_tensor, observe_layer_residuals
from megatron.core.tensor_parallel.random import MHCCheckpointManager
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention_residual import (
    AttentionResidual,
    AttnResStageSources,
    attn_res_final_num_sources,
)
from megatron.core.transformer.chunk_cuda_graph import ChunkCudaGraphBlockMixin
from megatron.core.transformer.cuda_graphs import annotate_first_last_layer
from megatron.core.transformer.hyper_connection import (
    HyperConnectionModule,
    learned_output_contract,
)
from megatron.core.transformer.module import (
    GraphableMegatronModule,
    estimate_layer_flops,
    mark_keep_in_fp32,
)
from megatron.core.transformer.residual_recompute import (
    build_recompute_block_end_plan,
    build_residual_stream_recompute_plan,
    finalize_recompute_block,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    make_sharded_tensors_for_checkpoint,
    sharded_state_dict_default,
)
from megatron.core.transformer.wide_residual import (
    build_wide_residual_readout,
    expand_wide_residual_stream,
    wide_residual_recompute_enabled,
)
from megatron.core.typed_torch import apply_module
from megatron.core.utils import (
    WrappedTensor,
    deprecate_inference_params,
    make_viewless_tensor,
    nvtx_range_pop,
    nvtx_range_push,
)

# ``AttnResHybridLayer`` lives in layers/hybrid_attention_residual.py; importing it here keeps
# ``from megatron.core.models.hybrid.hybrid_block import AttnResHybridLayer`` working.


@dataclass
class HybridStackSubmodules:
    """
    A class for the module specs for the HybridStack.
    """

    mamba_layer: ModuleSpec | type | None = None
    gdn_layer: ModuleSpec | type | None = None
    gdn2_layer: ModuleSpec | None = None
    kda_layer: ModuleSpec | type | None = None
    attention_layer: ModuleSpec | type | None = None
    dsa_layer: ModuleSpec | type | None = None
    csa_layer: ModuleSpec | type | None = None
    csa_qk_layernorm_layer: ModuleSpec | type | None = None
    hca_layer: ModuleSpec | type | None = None
    window_layer: ModuleSpec | type | None = None
    mla_layer: ModuleSpec | type | None = None
    mla_fused_down_proj_layer: ModuleSpec | None = None
    mlp_layer: ModuleSpec | type | None = None
    moe_layer: ModuleSpec | type | None = None
    mtp_block_spec: ModuleSpec | None = None
    mtp_stack_submodules: "HybridStackSubmodules | None" = None
    final_norm: ModuleSpec | type = TENorm


class HybridStack(ChunkCudaGraphBlockMixin, GraphableMegatronModule):
    """
    Constructor for the HybridStack class.

    Args:
        config (TransformerConfig): the model configuration
        submodules (HybridStackSubmodules): the submodules for the stack
        pre_process (bool, optional): whether to include an embedding layer.
            Defaults to True.
        layer_type_list (list[str], optional): This argument exists for backwards-compatibility
            reasons, allowing callers to construct ``HybridStack`` directly with layer symbols.
            It is immediately converted to independent per-layer configs.
        layer_config_list (Sequence[TransformerConfig], optional): per-layer configs for this
            pipeline segment. When provided by HybridModel, pipeline stage selection has already
            been done via '|' separators in the pattern. Exactly one of ``layer_type_list`` or
            ``layer_config_list`` must be provided.
        schedule_group_sizes (Sequence[int], optional): number of consecutive layers in each
            EP-overlap schedule entry, for example ``(1, 2, 1)`` for ``M[*E]-``. Read them from
            ``HybridLayerPattern.schedule_group_sizes``. Only the EP-overlap schedule uses them.
            Defaults to one entry per layer.
        pp_layer_offset (int, optional): the global physical layer offset for this pipeline
            segment. Defaults to 0.
        vp_stage (int, optional): the virtual pipeline stage of this segment. Consumed by
            the attention-residual depth-source bookkeeping under interleaved VPP.
        post_layer_norm (bool, optional): whether to include a final layer norm.
            Defaults to True.
        post_process (bool, optional): whether to include an output layer.
            Defaults to True.
        device (optional): the device to use. Defaults to None.
        dtype (optional): the data type to use. Defaults to None.
        pg_collection (ProcessGroupCollection): the required model communication
            process groups to use.
        is_mtp_layer (bool, optional): whether this is an MTP layer. Defaults to False.
        boundary_layout (CPLayout, optional): CP layout at the stack boundary.
        mtp_layer_number (int, optional): enclosing MTP depth for nested MoE metrics.
        hash_moe_layer_threshold (int, optional): global Hybrid layer-number threshold used
            to select hash-routed MoE layers.
    """

    def create_mcore_cudagraph_manager(self, config):
        """The stack is graphed as a whole only through Transformer Engine (chunk-wise graphs);
        the local CUDA graph implementation keeps graphing its layers."""
        return None

    def __init__(
        self,
        config: TransformerConfig,
        submodules: HybridStackSubmodules,
        pre_process: bool = True,
        layer_type_list: list[str] | None = None,
        pp_layer_offset: int = 0,
        vp_stage: Optional[int] = None,
        post_layer_norm: bool = True,
        post_process: bool = True,
        device=None,
        dtype=None,
        pg_collection: ProcessGroupCollection = None,
        is_mtp_layer: bool = False,
        mtp_layer_number: Optional[int] = None,
        hash_moe_layer_threshold: Optional[int] = None,
        name: str | None = None,
        layer_config_list: Sequence[TransformerConfig] | None = None,
        boundary_layout: CPLayout | None = None,
        schedule_group_sizes: Sequence[int] | None = None,
    ) -> None:
        """
        Args:
            name (str | None): module instance name passed top-down from its paranet module
        """
        if (layer_type_list is None) == (layer_config_list is None):
            raise ValueError("Exactly one of layer_type_list or layer_config_list must be provided")
        if layer_type_list is not None:
            if any(
                not isinstance(layer_symbol, str) or len(layer_symbol) != 1
                for layer_symbol in layer_type_list
            ):
                raise ValueError("Each entry in layer_type_list must be a single layer symbol")
            segment = ''.join(layer_type_list)
            warnings.warn(
                "DEPRECATED(layer_type_list): please use `layer_config_list` instead",
                DeprecationWarning,
                stacklevel=2,
            )
            layer_config_list = validate_segment_layers(segment, config)

        assert layer_config_list is not None
        if schedule_group_sizes is not None:
            # Schedule entries only group layers for EP overlap. All modules and configs stay
            # physical. Custom layers have no symbol, so only multi-layer groups map to one.
            schedule_group_sizes = tuple(schedule_group_sizes)
            if any(size < 1 for size in schedule_group_sizes) or sum(schedule_group_sizes) != len(
                layer_config_list
            ):
                raise ValueError(
                    f"schedule_group_sizes {schedule_group_sizes} do not partition "
                    f"{len(layer_config_list)} layers."
                )
            group_start = 0
            for size in schedule_group_sizes:
                if size > 1:
                    validate_layer_group(
                        get_layer_type_list_from_layer_config_list(
                            layer_config_list[group_start : group_start + size]
                        )
                    )
                group_start += size
        for layer_config in layer_config_list:
            if layer_utils.get_custom_layer_type(layer_config) is None:
                segment = layer_utils.get_layer_symbol_from_config(layer_config)
            else:
                # Custom layers have no built-in symbol. An empty segment skips symbol-specific
                # checks while preserving MTP validation.
                segment = ""
            layer_utils.validate_tp_comm_overlap(layer_config, segment, has_mtp=is_mtp_layer)

        super().__init__(config=config)
        self.pre_process = pre_process
        self.post_layer_norm = post_layer_norm
        self.post_process = post_process
        self.is_mtp_layer = is_mtp_layer
        # Only the decoder stack is a chunk CUDA graph callable. An MTP stack runs inside the
        # post-process callable's capture and must not re-enter the chunk-capture adapter.
        self.is_cuda_graph_chunk_callable = not is_mtp_layer
        self.mtp_layer_number = mtp_layer_number
        self.pp_layer_offset = pp_layer_offset
        self.vp_stage = vp_stage
        uses_stack_cp_layout = getattr(self.config, "_linear_cp_layout_explicit", True)
        # MTP consumes the decoder readout and shifted-token embedding at hidden_size.
        # Its auxiliary stack therefore remains ordinary width when the decoder is wide.
        self.uses_wide_residual_stream = self.config.wide_residual is not None and not is_mtp_layer
        # The producer builds each batch at the global boundary (get_cp_boundary_layout), so
        # the stack-owned conversions start from that layout, as main's stack does.
        boundary_layout = (
            get_cp_boundary_layout(self.config) if boundary_layout is None else boundary_layout
        )
        self.mtp_layer_number = mtp_layer_number
        self.boundary_layout = boundary_layout

        assert pg_collection is not None, "pg_collection must be provided for HybridStack"

        self.pp_group = pg_collection.pp
        self.tp_group = pg_collection.tp
        self.cp_group = pg_collection.cp
        self.tp_cp_group = pg_collection.tp_cp

        # Required for pipeline parallel schedules
        self.input_tensor = None
        self.pg_collection = pg_collection

        self._mhc_block_end_plan: Optional[Tuple[bool, ...]] = None

        self.layer_config_list = layer_config_list
        self.schedule_group_sizes = schedule_group_sizes
        self._has_custom_layers = any(
            layer_utils.get_custom_layer_type(layer_config) is not None
            for layer_config in self.layer_config_list
        )
        self._has_linear_layer_with_chunkwise_cp = any(
            type(layer_config) is layer_utils.MambaLayerConfig
            and layer_config.linear_cp_mode == "chunkwise"
            for layer_config in self.layer_config_list
        )
        self.layer_cp_layouts = tuple(
            (
                layer_config.attention_cp_layout
                if type(layer_config) in layer_utils.Symbols.ATTENTION_LAYER_CONFIGS
                else layer_config.linear_cp_layout
            )
            for layer_config in self.layer_config_list
        )
        self._cp_layout_manager = None
        if self.cp_group.size() > 1 and uses_stack_cp_layout:
            self._cp_layout_manager = ContextParallelLayoutManager(
                layer_layouts=self.layer_cp_layouts,
                boundary_layout=self.boundary_layout,
                sequence_parallel=self.config.sequence_parallel,
                cp_group=self.cp_group,
                tp_group=self.tp_group,
                tp_cp_group=self.tp_cp_group,
            )
        if self.config.enable_attention_residuals:
            # AttnRes owns the residual stream of every entry; the other residual-stream
            # generalizations and the grouped shortcut execution unit bypass that ownership.
            assert not self.config.enable_mhc_connections, (
                "enable_attention_residuals and enable_mhc_connections / enable_hyper_connections "
                "are mutually exclusive in HybridStack."
            )
            assert not self.config.moe_shortcut_connection, (
                "enable_attention_residuals does not support moe_shortcut_connection: "
                "ShortcutMoEBlock bypasses the per-entry residual interception."
            )
            assert (
                not self.uses_wide_residual_stream
            ), "enable_attention_residuals does not support wide_residual streams."
            assert self._cp_layout_manager is None, (
                "enable_attention_residuals does not support the per-layer CP layout manager "
                "(explicit linear_cp_layout / attention_cp_layout): depth sources stay in the "
                "stack boundary layout and would not follow per-layer layout conversions."
            )
            # Dynamic CP builds the same manager per microbatch in _resolve_runtime_cp_layout,
            # even when the static CP group has size 1, so the check above cannot see it.
            assert not (
                getattr(self.config, "dynamic_context_parallel", False) and uses_stack_cp_layout
            ), (
                "enable_attention_residuals does not support dynamic_context_parallel with an "
                "explicit linear_cp_layout: each microbatch builds the per-layer CP layout "
                "manager at runtime, and depth sources would not follow its layout conversions."
            )
        # Build layers from the pre-selected segment
        self.layers = nn.ModuleList()
        required_cp_layouts = {self.boundary_layout}
        for i, layer_config in enumerate(self.layer_config_list):
            layer_number = i + 1 + pp_layer_offset
            if layer_config.fp8:
                quant_init_context = get_fp8_context(
                    layer_config, i + pp_layer_offset, is_init=True
                )
            elif layer_config.fp4:
                quant_init_context = get_fp4_context(
                    layer_config, i + pp_layer_offset, is_init=True
                )
            else:
                quant_init_context = nullcontext()
            with quant_init_context:
                custom_layer_type = layer_utils.get_custom_layer_type(layer_config)
                if custom_layer_type is not None:
                    layer = custom_layer_type(
                        config=layer_config,
                        pg_collection=pg_collection,
                        layer_number=layer_number,
                        pp_layer_offset=pp_layer_offset,
                        is_mtp_layer=is_mtp_layer,
                        mtp_layer_number=mtp_layer_number,
                        name=(name + f".layers.{i}") if name is not None else None,
                    )
                    if (
                        layer.config is not layer_config
                        or getattr(layer, "layer_number", None) != layer_number
                    ):
                        raise ValueError(
                            "Custom layers must preserve the supplied config and layer number."
                        )
                    if getattr(layer, "tp_group", None) is not pg_collection.tp:
                        raise ValueError("Custom layers must retain the supplied tp_group.")
                elif type(layer_config) is layer_utils.MambaLayerConfig:
                    self._assert_submodule_configured(submodules, "mamba_layer")
                    layer = build_module(
                        submodules.mamba_layer,
                        config=layer_config,
                        layer_number=layer_number,
                        pp_layer_offset=pp_layer_offset,
                        pg_collection=pg_collection,
                        is_mtp_layer=is_mtp_layer,
                        name=(name + f".layers.{i}") if name is not None else None,
                    )
                elif type(layer_config) is layer_utils.AttentionLayerConfig:
                    self._assert_submodule_configured(submodules, "attention_layer")
                    layer = build_module(
                        submodules.attention_layer,
                        config=layer_config,
                        layer_number=layer_number,
                        pg_collection=pg_collection,
                        is_mtp_layer=is_mtp_layer,
                        add_layer_offset=False,
                        pp_layer_offset=pp_layer_offset,
                        name=(name + f".layers.{i}") if name is not None else None,
                    )
                elif type(layer_config) is layer_utils.DSALayerConfig:
                    self._assert_submodule_configured(submodules, "dsa_layer")
                    layer = build_module(
                        submodules.dsa_layer,
                        config=layer_config,
                        layer_number=layer_number,
                        pg_collection=pg_collection,
                        is_mtp_layer=is_mtp_layer,
                        add_layer_offset=False,
                        pp_layer_offset=pp_layer_offset,
                        name=(name + f".layers.{i}") if name is not None else None,
                    )
                elif type(layer_config) is layer_utils.CSALayerConfig:
                    csa_layer_spec_name = (
                        "csa_qk_layernorm_layer" if layer_config.qk_layernorm else "csa_layer"
                    )
                    csa_layer_spec = getattr(submodules, csa_layer_spec_name)
                    legacy_csa_spec = (
                        submodules.hca_layer
                        if layer_config.compress_ratio == 128
                        else submodules.window_layer if layer_config.compress_ratio == 0 else None
                    )
                    if legacy_csa_spec is not None:
                        csa_layer_spec = legacy_csa_spec
                    if csa_layer_spec is None and submodules.csa_layer is not None:
                        csa_layer_spec = submodules.csa_layer
                    if csa_layer_spec is None:
                        self._assert_submodule_configured(submodules, csa_layer_spec_name)
                    layer = build_module(
                        csa_layer_spec,
                        config=layer_config,
                        layer_number=layer_number,
                        pg_collection=pg_collection,
                        is_mtp_layer=is_mtp_layer,
                        add_layer_offset=False,
                        pp_layer_offset=pp_layer_offset,
                        name=(name + f".layers.{i}") if name is not None else None,
                    )
                elif type(layer_config) is layer_utils.MLALayerConfig:
                    mla_layer_spec_name = (
                        "mla_fused_down_proj_layer"
                        if getattr(layer_config, "mla_down_proj_fusion", False)
                        else "mla_layer"
                    )
                    self._assert_submodule_configured(submodules, mla_layer_spec_name)
                    mla_layer_spec = getattr(submodules, mla_layer_spec_name)
                    layer = build_module(
                        mla_layer_spec,
                        config=layer_config,
                        layer_number=layer_number,
                        pg_collection=pg_collection,
                        is_mtp_layer=is_mtp_layer,
                        add_layer_offset=False,
                        pp_layer_offset=pp_layer_offset,
                        name=(name + f".layers.{i}") if name is not None else None,
                    )
                elif type(layer_config) is layer_utils.MLPLayerConfig:
                    self._assert_submodule_configured(submodules, "mlp_layer")
                    layer = build_module(
                        submodules.mlp_layer,
                        config=layer_config,
                        layer_number=layer_number,
                        pg_collection=pg_collection,
                        is_mtp_layer=is_mtp_layer,
                        add_layer_offset=False,
                        name=(name + f".layers.{i}") if name is not None else None,
                    )
                elif type(layer_config) is layer_utils.MoELayerConfig:
                    self._assert_submodule_configured(submodules, "moe_layer")
                    layer = build_module(
                        submodules.moe_layer,
                        config=layer_config,
                        layer_number=layer_number,
                        pg_collection=pg_collection,
                        is_mtp_layer=is_mtp_layer,
                        add_layer_offset=False,
                        hash_moe_layer_threshold=hash_moe_layer_threshold,
                        name=(name + f".layers.{i}") if name is not None else None,
                    )
                elif type(layer_config) is layer_utils.GDNLayerConfig:
                    gdn_layer_spec_name = (
                        "gdn2_layer"
                        if layer_config.experimental_attention_variant == "gdn2"
                        else "gdn_layer"
                    )
                    self._assert_submodule_configured(submodules, gdn_layer_spec_name)
                    gdn_layer_spec = getattr(submodules, gdn_layer_spec_name)
                    layer = build_module(
                        gdn_layer_spec,
                        config=layer_config,
                        layer_number=layer_number,
                        pg_collection=pg_collection,
                        is_mtp_layer=is_mtp_layer,
                        # Set to False as we do not want to change offset.
                        add_layer_offset=False,
                        pp_layer_offset=pp_layer_offset,
                        name=(name + f".layers.{i}") if name is not None else None,
                    )
                elif type(layer_config) is layer_utils.KDALayerConfig:
                    self._assert_submodule_configured(submodules, "kda_layer")
                    layer = build_module(
                        submodules.kda_layer,
                        config=layer_config,
                        layer_number=layer_number,
                        pg_collection=pg_collection,
                        is_mtp_layer=is_mtp_layer,
                        # Set to False as we do not want to change offset.
                        add_layer_offset=False,
                        pp_layer_offset=pp_layer_offset,
                        name=(name + f".layers.{i}") if name is not None else None,
                    )
                else:
                    raise ValueError(
                        f"Unexpected hybrid layer config type: {type(layer_config).__name__}"
                    )
            if self.is_mtp_layer and self.mtp_layer_number is not None:
                self._set_mtp_layer_number_for_moe_metrics(layer, self.mtp_layer_number)

            if self.uses_wide_residual_stream and not getattr(
                layer, "supports_wide_residual_connections", False
            ):
                raise ValueError(
                    "wide_residual requires HybridStack layer specs to name explicit "
                    "wide-residual layer classes; "
                    f"layer {layer_number} constructed {type(layer).__name__}."
                )
            # Keep caller-owned configs intact, including custom constructor side effects.
            # A stack-owned CP layout converts each layer's input before the layer runs, so
            # the module boundary already sees the layer's own layout and stays a no-op.
            layer.cp_boundary_layout = (
                self.layer_cp_layouts[i] if uses_stack_cp_layout else self.boundary_layout
            )
            compute_layout = getattr(layer, "cp_input_layout", None)
            if compute_layout is None and layer_utils.get_custom_layer_type(layer_config):
                compute_layout = layer_config.linear_attention_cp_layout
            if compute_layout is not None:
                required_cp_layouts.add(compute_layout)
            if self.config.enable_mhc_connections:
                layer = HyperConnectionHybridLayer(config=layer_config, layer=layer)
            if self.config.enable_attention_residuals:
                # Same construction-time wrap precedent as mHC; checkpoint keys stay
                # nested under ``inner_layer.``.
                layer = AttnResHybridLayer(
                    config=layer_config, layer=layer, is_mtp_layer=self.is_mtp_layer
                )
            self.layers.append(layer)

        self.required_cp_layouts = frozenset(required_cp_layouts)

        if self.config.cuda_graph_impl == "local":
            annotate_first_last_layer(self.layers)

        # Required for activation recomputation
        self.num_layers_per_pipeline_rank = len(self.layers)

        self.residual_stream_readout = (
            build_wide_residual_readout(self.config)
            if self.post_process and self.uses_wide_residual_stream
            else None
        )

        if self.post_process and self.post_layer_norm:
            # Final layer norm before output.
            self.final_norm = build_module(
                submodules.final_norm,
                config=self.config,
                hidden_size=self.config.hidden_size,
                eps=self.config.layernorm_epsilon,
            )

        if self.config.enable_mhc_connections and self.post_process and not self.is_mtp_layer:
            hc_mult = self.config.mhc_num_residual_streams
            hc_dim = self.config.hidden_size * hc_mult
            if self.config.mhc_learned_output_contract:
                self.hc_head_fn = mark_keep_in_fp32(nn.Parameter(torch.randn(hc_mult, hc_dim)))
                self.hc_head_base = mark_keep_in_fp32(nn.Parameter(torch.zeros(hc_mult)))
                self.hc_head_scale = mark_keep_in_fp32(nn.Parameter(torch.ones(1)))
                nn.init.xavier_uniform_(self.hc_head_fn)
                if self.config.sequence_parallel:
                    setattr(self.hc_head_fn, 'sequence_parallel', True)
                    setattr(self.hc_head_base, 'sequence_parallel', True)
                    setattr(self.hc_head_scale, 'sequence_parallel', True)

        if self.config.enable_attention_residuals and self.post_process and not self.is_mtp_layer:
            assert self.post_layer_norm, (
                "Attention residuals in an outer hybrid stack require the final norm on the "
                "post-process stage (the depth-source aggregation precedes it)."
            )
            # Final AttnRes output head: aggregates all depth sources plus the
            # trailing partial block right before the final norm.
            self.final_attn_res = AttentionResidual(self.config)

        self._execution_layer_indices = list(range(len(self.layers)))
        if self.config.moe_shortcut_connection:
            self.layers = group_layers_into_shortcut_blocks(
                self.layers, self.layer_config_list, self.config, pp_layer_offset=pp_layer_offset
            )
            self._execution_layer_indices = [
                (
                    layer.attn_local_idx
                    if isinstance(layer, ShortcutMoEBlock)
                    else layer.layer_number - pp_layer_offset - 1
                )
                for layer in self.layers
            ]
        self._residual_stream_atomic_layer_pairs = self._shortcut_layer_pairs()
        self._execution_layer_config_list = [
            self.layer_config_list[layer_index] for layer_index in self._execution_layer_indices
        ]

    def _assert_submodule_configured(
        self, submodules: HybridStackSubmodules, attr_name: str
    ) -> None:
        if getattr(submodules, attr_name, None) is None:
            raise ValueError(
                f"Tried to build a `{attr_name}` for `{self.__class__.__name__}`, but the "
                f"`{submodules.__class__.__name__}` doesn't have a `{attr_name}` spec configured."
            )

    def _shortcut_layer_pairs(self) -> tuple[tuple[int, int], ...]:
        """Return physical layer indices that must share one residual replay block."""

        pairs = []
        for layer in self.layers:
            if not isinstance(layer, ShortcutMoEBlock):
                continue
            if layer.attn_local_idx is None or layer.moe_local_idx is None:
                raise RuntimeError("A registered ShortcutMoEBlock is missing physical indices.")
            if layer.moe_local_idx != layer.attn_local_idx + 1:
                raise RuntimeError("A ShortcutMoEBlock must contain adjacent physical layers.")
            pairs.append((layer.attn_local_idx, layer.moe_local_idx))
        return tuple(pairs)

    @property
    def layer_type_list(self) -> list[str]:
        """Return layer symbols derived from the per-layer configs.

        This property exists for backwards-compatibility reasons so callers that read
        ``HybridStack.layer_type_list`` continue to work. ``layer_config_list`` remains
        the source of truth.
        """
        return get_layer_type_list_from_layer_config_list(self.layer_config_list)

    @staticmethod
    def _set_mtp_layer_number_for_moe_metrics(
        layer: torch.nn.Module, mtp_layer_number: int
    ) -> None:
        """Propagate the enclosing MTP depth to nested MTP MoE routers."""
        for module in layer.modules():
            router = getattr(module, "router", None)
            if router is not None and getattr(router, "is_mtp_layer", False):
                router.mtp_layer_number = mtp_layer_number

    @staticmethod
    def _uses_hash_routing(layer: torch.nn.Module) -> bool:
        """Return whether a (possibly mHC-wrapped) TransformerLayer uses hash routing."""
        inner_layer = getattr(layer, "inner_layer", layer)
        if not isinstance(inner_layer, TransformerLayer):
            return False
        router = getattr(getattr(inner_layer, "mlp", None), "router", None)
        return bool(getattr(router, "is_hash_layer", False))

    def _resolve_runtime_cp_layout(
        self, packed_seq_params: PackedSeqParams | None
    ) -> tuple[torch.distributed.ProcessGroup, ContextParallelLayoutManager | None]:
        """Resolve the CP group and layout manager for one microbatch."""
        runtime_cp_group = resolve_cp_group(self.cp_group, packed_seq_params)
        assert runtime_cp_group is not None, "HybridStack requires a context-parallel group"

        if packed_seq_params is None or packed_seq_params.local_cp_size is None:
            return runtime_cp_group, self._cp_layout_manager

        if runtime_cp_group.size() == 1 or not getattr(
            self.config, "_linear_cp_layout_explicit", True
        ):
            # Without an explicit stack layout (DSv4), the attention modules own the
            # runtime-CP boundaries, matching the static manager gate in __init__.
            return runtime_cp_group, None

        runtime_tp_cp_group = resolve_tp_cp_group(
            self.tp_cp_group,
            packed_seq_params,
            sequence_parallel=self.config.sequence_parallel,
            tp_group=self.tp_group,
        )

        return runtime_cp_group, ContextParallelLayoutManager(
            layer_layouts=self.layer_cp_layouts,
            boundary_layout=self.boundary_layout,
            sequence_parallel=self.config.sequence_parallel,
            cp_group=runtime_cp_group,
            tp_group=self.tp_group,
            tp_cp_group=runtime_tp_cp_group,
        )

    def set_input_tensor(self, input_tensor: Tensor):
        """Set input tensor to be used instead of forward()'s input.

        When doing pipeline parallelism the input from the previous
        stage comes from communication, not from the input, so the
        model's forward_step_func won't have it. This function is thus
        used by internal code to bypass the input provided by the
        forward_step_func"""
        self.input_tensor = input_tensor

    def estimate_flops(self, *, forward_grad_enabled: bool | None = None, **kwargs) -> float:
        """Sum the layers executed on this pipeline chunk, including shortcut pairs."""
        return sum(
            estimate_layer_flops(layer, forward_grad_enabled=forward_grad_enabled, **kwargs)
            for layer in self.physical_layers()
        )

    def physical_layers(self) -> tuple[nn.Module, ...]:
        """Return one layer per layer_type_list entry, in execution order.

        self.layers holds what runs: Shortcut-MoE registers each paired layer and the MoE
        after it as a single ShortcutMoEBlock. This unpacks those pairs, so the result lines up
        index-for-index with layer_type_list and layer_config_list.
        """
        physical_layers = []
        for layer in self.layers:
            if isinstance(layer, ShortcutMoEBlock):
                physical_layers.extend((layer.compute_layer, layer.moe_layer))
            else:
                physical_layers.append(layer)
        return tuple(physical_layers)

    def mamba_state_shapes_per_request(self) -> Optional[Tuple[Tuple[int], Tuple[int]]]:
        """
        Returns the recurrent mixer's conv and SSM state shapes per input sequence
        if this block contains Mamba or GDN layers (this may not be the case with PP > 1).
        """
        for layer_config, layer in zip(self.layer_config_list, self.physical_layers(), strict=True):
            if type(layer_config) is layer_utils.MambaLayerConfig:
                return layer.mamba_state_shapes_per_request()
            if type(layer_config) is layer_utils.GDNLayerConfig:
                if hasattr(layer, 'mamba_state_shapes_per_request'):
                    state_shapes = layer.mamba_state_shapes_per_request()
                    if state_shapes is not None:
                        return state_shapes
                return layer.self_attention.mamba_state_shapes_per_request()
        return None

    def _compute_mhc_block_end_plan(self) -> Tuple[bool, ...]:
        """Compute deterministic per-layer mHC recompute block boundaries."""
        return build_recompute_block_end_plan(len(self.layers), self.config.mhc_recompute_layer_num)

    def _build_mhc_recompute_layer_plan(
        self, use_mhc_recompute: bool
    ) -> Tuple[List[Optional[MHCCheckpointManager]], List[bool]]:
        """Build single-use recompute managers for this forward pass."""
        num_layers = len(self.layers)
        if not use_mhc_recompute or num_layers == 0:
            return [None] * num_layers, [False] * num_layers

        if self._mhc_block_end_plan is None:
            self._mhc_block_end_plan = self._compute_mhc_block_end_plan()
        block_ends = self._mhc_block_end_plan

        # mHC layers bind arena slots on, and register phase-checked replay with, the
        # manager; build_recompute_layer_managers only creates plain
        # CheckpointWithoutOutputManager instances, which have neither.
        layer_managers: List[Optional[MHCCheckpointManager]] = [None] * num_layers
        manager = MHCCheckpointManager()
        for layer_idx in range(num_layers):
            layer_managers[layer_idx] = manager
            if block_ends[layer_idx] and layer_idx != num_layers - 1:
                manager = MHCCheckpointManager()
        return layer_managers, list(block_ends)

    @staticmethod
    def _finalize_mhc_recompute_layer(
        manager: Optional[MHCCheckpointManager], hidden_states: Tensor, is_block_end: bool
    ) -> None:
        """Finalize the current mHC recompute block when its last layer finishes."""
        finalize_recompute_block(manager, hidden_states, is_block_end)

    def forward(
        self,
        hidden_states: Union[Tensor, WrappedTensor],
        attention_mask: Tensor,
        inference_context: Optional[BaseInferenceContext] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        padding_mask=None,
        input_ids: Optional[Tensor] = None,
        padding_mask_by_layout: dict[CPLayout, Tensor | None] | None = None,
        packed_seq_params_by_layout: dict[CPLayout, PackedSeqParams | None] | None = None,
        cp_layout_plan: THDCPLayoutPlan | None = None,
        attn_res_sources: Optional[Tuple[Tensor, ...]] = None,
    ):
        """
        Forward function of the HybridStack class.

        It either returns the Loss values if labels are given or the
            final hidden units

        Args:
            hidden_states (Union[Tensor, WrappedTensor]): the input tensor.
                Can be passed as a WrappedTensor during inference to avoid an obsolete
                reference in the calling function.
            attention_mask (Tensor): the attention mask.
            inference_context (BaseInferenceContext): the inference parameters.
            rotary_pos_emb (Tensor, optional): the rotary positional embeddings.
                Defaults to None.
            input_ids (Tensor, optional): Token IDs forwarded to hash-routed
                TransformerLayer instances and custom layers. Defaults to None.
                Custom layers must accept None; HybridModel does not forward IDs to MTP stacks.
            attn_res_sources: Fixed complete trunk depth-source tuple for an
                AttnRes-enabled nested MTP stack. Outer stacks build this state
                themselves and must not receive it.
        Returns:
            Tensor in the common case. With MTP, an outer post-process stack may
            return a 2-tuple whose second element is either the pre-contraction
            mHC multi-stream tensor or the complete AttnRes trunk source tuple.
            The two modes are mutually exclusive. Nested MTP stacks always
            return only their updated partial tensor.
        """

        inference_context = deprecate_inference_params(inference_context, inference_params)
        if self._has_custom_layers and (inference_context is not None or InferenceMode.is_active()):
            raise ValueError("Custom hybrid layers do not support inference contexts yet.")
        packed_seq_params = self._stage_te_cuda_graph_route_metadata(packed_seq_params)

        runtime_cp_group, cp_layout_manager = self._resolve_runtime_cp_layout(packed_seq_params)

        cp_layout_state = None
        if cp_layout_manager is not None:
            cp_layout_state = cp_layout_manager.build_forward_state(
                packed_seq_params,
                packed_seq_params_by_layout=packed_seq_params_by_layout,
                thd_plan=cp_layout_plan,
            )

        input_ids_by_layout = None
        if cp_layout_state is not None and input_ids is not None:
            input_ids_by_layout = {
                layout: cp_layout_state.convert_sequence_metadata(input_ids, layout)
                for layout in set(cp_layout_state.manager.layer_layouts)
            }

        packed_sequence_cp_metadata = None
        if (
            self._has_linear_layer_with_chunkwise_cp
            and runtime_cp_group.size() > 1
            and packed_seq_params is not None
        ):
            linear_params: PackedSeqParams | None = packed_seq_params
            if packed_seq_params_by_layout is not None:
                linear_params = packed_seq_params_by_layout["contiguous"]
            elif packed_seq_params.cp_layout_views is not None:
                # Metadata-only callers still provide the consumer's physical view.
                linear_params = packed_seq_params.cp_layout_views.contiguous
            if linear_params is None or linear_params.seq_idx is None:
                raise ValueError("Packed chunkwise CP requires packed_seq_params.seq_idx")
            packed_sequence_cp_metadata = build_packed_sequence_cp_metadata(
                linear_params.seq_idx,
                cp_rank=runtime_cp_group.rank(),
                cp_size=runtime_cp_group.size(),
            )

        if not self.pre_process:
            # See set_input_tensor()
            hidden_states = self.input_tensor

        # Delete the obsolete reference to the initial input tensor if necessary
        if isinstance(hidden_states, WrappedTensor):
            hidden_states = hidden_states.unwrap()

        if (
            cp_layout_state is not None
            and padding_mask_by_layout is None
            and padding_mask is not None
        ):
            # HybridModel supplies per-layout masks when it has a dynamic-CP batch,
            # where each layout can carry its own padded length. Otherwise derive
            # them from the contiguous mask. HybridModel and MTP callers may already
            # have scattered that mask into the activations' sequence-parallel frame.
            metadata_kwargs = {}
            if (
                cp_layout_state.manager.sequence_parallel
                and padding_mask.shape[1] == hidden_states.shape[0]
            ):
                metadata_kwargs["sequence_parallel_local"] = True
            padding_mask_by_layout = {
                layout: cp_layout_state.convert_sequence_metadata(
                    padding_mask, layout, **metadata_kwargs
                )
                for layout in set(cp_layout_state.manager.layer_layouts)
            }

        if self.config.enable_mhc_connections and self.pre_process and not self.is_mtp_layer:
            hidden_states = HyperConnectionModule.input_expand(
                hidden_states, self.config.mhc_num_residual_streams
            )
        elif self.uses_wide_residual_stream and self.pre_process:
            hidden_states = expand_wide_residual_stream(
                hidden_states, self.config.wide_residual.num_streams
            )

        # Attention residuals: recover (depth sources, partial sum) for this stage.
        # On the first stage the embedding output is the initial partial sum (it
        # becomes depth source b_0 when entry 1 opens the first block); later
        # stages unpack the seq-dim-concatenated payload from the previous stage.
        # Under interleaved VPP the payload is a padded delta and the rest of
        # the prefix comes from the rank-local source cache.
        attn_res_state: Optional[AttnResStageSources] = None
        if self.config.enable_attention_residuals:
            if self.is_mtp_layer:
                if attn_res_sources is None:
                    raise RuntimeError(
                        "An AttnRes-enabled nested MTP HybridStack requires the complete "
                        "trunk attn_res_sources tuple."
                    )
                expected_num_sources = attn_res_final_num_sources(
                    self.config.num_layers, self.config.attn_res_block_layers
                )
                assert len(attn_res_sources) == expected_num_sources, (
                    f"nested MTP HybridStack expected {expected_num_sources} complete trunk "
                    f"depth sources, got {len(attn_res_sources)}"
                )
            else:
                assert attn_res_sources is None, (
                    "Only a nested MTP HybridStack may receive attn_res_sources; outer "
                    "HybridStack instances own their pipeline depth-source state."
                )
                current_microbatch = None
                if self.config.virtual_pipeline_model_parallel_size is not None:
                    current_microbatch = (
                        getattr(self.layers[0], 'current_microbatch', None) if self.layers else None
                    )
                attn_res_state, hidden_states = AttnResStageSources.enter(
                    self.config,
                    hidden_states,
                    layers_before=self.pp_layer_offset,
                    pp_rank=(
                        torch.distributed.get_rank(self.pp_group)
                        if self.config.virtual_pipeline_model_parallel_size is not None
                        else 0
                    ),
                    vp_stage=self.vp_stage,
                    microbatch_id=current_microbatch,
                    pre_process=self.pre_process,
                )

        if inference_context and inference_context.is_static_batching():
            # NOTE(bnorick): match BaseInferenceContext attributes for
            # mamba_ssm.utils.generation.BaseInferenceContext,
            # this hack supports eval
            inference_context.max_seqlen = inference_context.max_sequence_length
            inference_context.seqlen_offset = inference_context.sequence_len_offset

        if (
            (self.config.cuda_graph_impl == "local" or self.config.flash_decode)
            and inference_context
            and inference_context.is_static_batching()
            and InferenceMode.is_active()
        ):
            current_batch_size = hidden_states.shape[1]
            sequence_len_offset = torch.tensor(
                [inference_context.sequence_len_offset] * current_batch_size,
                dtype=torch.int32,
                device='cuda',
            )
        else:
            sequence_len_offset = None

        # If fp8_recipe is delayed, wrap the entire pass with get_fp8_context(),
        # otherwise do nothing extra at the outer level
        # if we are using other fp8 recipes, then the context manager enter&exit are free
        # we can wrap fp8_context within the for loop over layers, so that we can fine-grained
        # control which layer will be fp8 or bf16
        use_outer_fp8_context = self.config.fp8 and self.config.fp8_recipe == Fp8Recipe.delayed
        use_inner_fp8_context = self.config.fp8 and self.config.fp8_recipe != Fp8Recipe.delayed
        use_fp4_context = self.config.fp4 is not None
        outer_fp8_context = get_fp8_context(self.config) if use_outer_fp8_context else nullcontext()

        if use_inner_fp8_context:

            def get_inner_quant_context(config, layer_number):
                # Under chunk graphs, BF16 boundary layers opt out of the block-wide FP8 context
                # and MTP layers (numbered from 1 in their own stack) opt in explicitly.
                return get_layer_fp8_context(config, layer_number, is_mtp_layer=self.is_mtp_layer)

        elif use_fp4_context:

            def get_inner_quant_context(config, layer_number):
                # Same under NVFP4: BF16 boundary layers opt out of the block-wide capture
                # autocast, MTP layers open the NVFP4 context themselves.
                return get_layer_fp4_context(config, layer_number, is_mtp_layer=self.is_mtp_layer)

        else:

            def get_inner_quant_context(config, layer_number):
                return nullcontext()

        use_mhc_recompute = (
            self.training
            and self.config.enable_mhc_connections
            and self.config.recompute_granularity == 'selective'
            and "mhc" in self.config.recompute_modules
        )
        mhc_layer_managers, mhc_block_ends = self._build_mhc_recompute_layer_plan(use_mhc_recompute)
        use_residual_stream_recompute = (
            self.uses_wide_residual_stream
            and wide_residual_recompute_enabled(self.config, self.training)
        )
        residual_stream_recompute_plan = (
            build_residual_stream_recompute_plan(
                self.num_layers_per_pipeline_rank,
                self.config.residual_stream_recompute_num_layers,
                atomic_layer_pairs=self._residual_stream_atomic_layer_pairs,
            )
            if use_residual_stream_recompute
            else [None] * self.num_layers_per_pipeline_rank
        )

        with outer_fp8_context:
            if self.config.recompute_granularity == 'full' and self.training:
                hidden_states = checkpointed_forward(
                    self,
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    context=None,
                    context_mask=None,
                    rotary_pos_emb=rotary_pos_emb,
                    attention_bias=None,
                    packed_seq_params=packed_seq_params,
                    padding_mask=padding_mask,
                    use_inner_quantization_context=(use_inner_fp8_context or use_fp4_context),
                    cp_layout_state=cp_layout_state,
                    packed_sequence_cp_metadata=packed_sequence_cp_metadata,
                    input_ids=input_ids,
                    input_ids_by_layout=input_ids_by_layout,
                    padding_mask_by_layout=padding_mask_by_layout,
                    strict_runtime_validation_frequency=(
                        self.config.strict_runtime_validation_frequency
                    ),
                )
            else:
                strictly_validated_layer_types = set()
                grouped_tail_to_skip = None
                observe_residuals = is_observing_tensor(
                    "residual_accumulator"
                ) or is_observing_tensor("residual_contribution")
                for layer_idx, (physical_layer_idx, layer_config, layer) in enumerate(
                    zip(
                        self._execution_layer_indices,
                        self._execution_layer_config_list,
                        self.layers,
                        strict=True,
                    )
                ):
                    if layer is grouped_tail_to_skip:
                        grouped_tail_to_skip = None
                        continue
                    layer_packed_seq_params = packed_seq_params
                    residual_stream_recompute_context = residual_stream_recompute_plan[
                        physical_layer_idx
                    ]
                    mhc_manager = mhc_layer_managers[layer_idx]
                    if mhc_manager is not None:
                        mhc_manager.is_last_layer_in_recompute_block = mhc_block_ends[layer_idx]
                    layer_cp_metadata = (
                        packed_sequence_cp_metadata
                        if type(layer_config) is layer_utils.MambaLayerConfig
                        and layer_config.linear_cp_mode == "chunkwise"
                        else None
                    )

                    if isinstance(layer, ShortcutMoEBlock):
                        if layer.moe_local_idx is None:
                            raise RuntimeError(
                                "A registered ShortcutMoEBlock is missing its MoE physical index."
                            )
                        moe_recompute_context = residual_stream_recompute_plan[layer.moe_local_idx]
                        hidden_states = layer(
                            hidden_states=hidden_states,
                            attention_mask=attention_mask,
                            inference_context=inference_context,
                            rotary_pos_emb=rotary_pos_emb,
                            sequence_len_offset=sequence_len_offset,
                            packed_seq_params=layer_packed_seq_params,
                            padding_mask=padding_mask,
                            quant_context_factory=get_inner_quant_context,
                            cp_layout_state=cp_layout_state,
                            packed_sequence_cp_metadata=layer_cp_metadata,
                            input_ids=input_ids,
                            input_ids_by_layout=input_ids_by_layout,
                            padding_mask_by_layout=padding_mask_by_layout,
                            attn_recompute_context=residual_stream_recompute_context,
                            moe_recompute_context=moe_recompute_context,
                        )
                        residual_stream_recompute_context = moe_recompute_context
                    else:
                        if cp_layout_state is not None:
                            hidden_states, layer_packed_seq_params = cp_layout_state.prepare_layer(
                                physical_layer_idx, hidden_states
                            )
                        # Keep both residuals in the layer's layout, inside the CP conversions.
                        residual_accumulator = hidden_states
                        layer_padding_mask = padding_mask
                        if cp_layout_state is not None:
                            layer_padding_mask = cp_layout_state.get_layer_padding_mask(
                                physical_layer_idx, padding_mask, padding_mask_by_layout
                            )
                        # Layers have 1-indexed layer numbers attribute.
                        inner_quant_context = get_inner_quant_context(
                            layer_config, layer.layer_number - 1
                        )
                        is_custom_layer = (
                            layer_utils.get_custom_layer_type(layer_config) is not None
                        )
                        layer_input_ids = input_ids
                        if is_custom_layer and cp_layout_state is not None:
                            layer_input_ids = cp_layout_state.get_layer_input_ids(
                                physical_layer_idx, input_ids
                            )
                        # Strict runtime validation is gated per layer-config type so that
                        # ``once_per_microbatch`` validates the first G/K/attention/... layer
                        # of every microbatch only. ``layer_type_list`` is a derived property,
                        # so key on the per-layer config type from the execution tuple.
                        layer_type = type(layer_config)
                        frequency = self.config.strict_runtime_validation_frequency
                        strict_runtime_validation = frequency == "always" or (
                            frequency == "once_per_microbatch"
                            and layer_type not in strictly_validated_layer_types
                        )
                        strictly_validated_layer_types.add(layer_type)
                        with inner_quant_context:
                            if isinstance(layer, AttnResHybridLayer):
                                if residual_stream_recompute_context is not None:
                                    raise TypeError(
                                        "'residual_stream' recomputation cannot be applied to "
                                        "AttnResHybridLayer."
                                    )
                                if layer.attn_res_is_block_start:
                                    # Block boundary: the completed partial sum becomes
                                    # a depth source; the entry starts a fresh partial.
                                    assert attn_res_state is not None
                                    attn_res_state.append_block_start(hidden_states)
                                if self.is_mtp_layer:
                                    layer_attn_res_sources = attn_res_sources
                                else:
                                    assert attn_res_state is not None
                                    layer_attn_res_sources = tuple(attn_res_state.graph_sources)
                                layer_kwargs = dict(
                                    hidden_states=hidden_states,
                                    attention_mask=attention_mask,
                                    inference_context=inference_context,
                                    rotary_pos_emb=rotary_pos_emb,
                                    sequence_len_offset=sequence_len_offset,
                                    packed_seq_params=layer_packed_seq_params,
                                    padding_mask=padding_mask,
                                    input_ids=input_ids,
                                    attn_res_sources=layer_attn_res_sources,
                                    strict_runtime_validation=strict_runtime_validation,
                                )
                                if layer_cp_metadata is not None:
                                    layer_kwargs["packed_sequence_cp_metadata"] = layer_cp_metadata
                                hidden_states = layer(**layer_kwargs)
                            elif is_custom_layer and not isinstance(
                                layer, HyperConnectionHybridLayer
                            ):
                                hidden_states = layer_utils.invoke_custom_layer(
                                    layer,
                                    hidden_states,
                                    attention_mask=attention_mask,
                                    rotary_pos_emb=rotary_pos_emb,
                                    packed_seq_params=layer_packed_seq_params,
                                    padding_mask=layer_padding_mask,
                                    input_ids=layer_input_ids,
                                )
                            elif isinstance(layer, (TransformerLayer, HyperConnectionHybridLayer)):
                                layer_kwargs = dict(
                                    attention_mask=attention_mask,
                                    inference_context=inference_context,
                                    rotary_pos_emb=rotary_pos_emb,
                                    sequence_len_offset=sequence_len_offset,
                                    packed_seq_params=layer_packed_seq_params,
                                    padding_mask=layer_padding_mask,
                                )
                                if input_ids is not None and self._uses_hash_routing(layer):
                                    layer_kwargs["input_ids"] = (
                                        input_ids_by_layout[
                                            cp_layout_state.manager.layer_layouts[
                                                physical_layer_idx
                                            ]
                                        ]
                                        if input_ids_by_layout is not None
                                        else input_ids
                                    )
                                if layer_cp_metadata is not None:
                                    layer_kwargs["packed_sequence_cp_metadata"] = layer_cp_metadata
                                if residual_stream_recompute_context is not None:
                                    if isinstance(layer, HyperConnectionHybridLayer):
                                        raise TypeError(
                                            "'residual_stream' recomputation cannot be applied to "
                                            "HyperConnectionHybridLayer. Wide residuals replay "
                                            "connection reads, connected norms, and writes "
                                            "through ResidualStreamRecomputeContext, while mHC "
                                            "uses its own mhc_recompute_manager. For mHC, select "
                                            "'mhc' in recompute_modules and configure "
                                            "mhc_recompute_layer_num instead."
                                        )
                                    layer_kwargs["residual_stream_recompute_context"] = (
                                        residual_stream_recompute_context
                                    )
                                if mhc_manager is not None and isinstance(
                                    layer, HyperConnectionHybridLayer
                                ):
                                    layer_kwargs["mhc_recompute_manager"] = mhc_manager
                                if input_ids is not None and is_custom_layer:
                                    # Custom inner layers read IDs in their own CP layout;
                                    # hash-routed layers received layout-aware IDs above.
                                    layer_kwargs["input_ids"] = layer_input_ids
                                layer_kwargs["strict_runtime_validation"] = (
                                    strict_runtime_validation
                                )
                                if observe_residuals and isinstance(
                                    layer, HyperConnectionHybridLayer
                                ):
                                    # Observe each physical boundary accurately. nn.Module's
                                    # call path keeps hooks while bypassing grouped graph replay.
                                    # Match the wrapper's __call__ state binding so an eval
                                    # observation cannot reuse a previous training manager.
                                    layer._mhc_recompute_manager = layer_kwargs.pop(
                                        "mhc_recompute_manager", None
                                    )
                                    hidden_states, _ = nn.Module.__call__(
                                        layer, hidden_states, **layer_kwargs
                                    )
                                else:
                                    hidden_states, _ = layer(hidden_states, **layer_kwargs)
                            elif isinstance(layer, MambaLayer):
                                layer_kwargs = dict(
                                    attention_mask=attention_mask,
                                    inference_context=inference_context,
                                    packed_seq_params=layer_packed_seq_params,
                                )
                                if layer_cp_metadata is not None:
                                    layer_kwargs["packed_sequence_cp_metadata"] = layer_cp_metadata
                                if residual_stream_recompute_context is not None:
                                    layer_kwargs["residual_stream_recompute_context"] = (
                                        residual_stream_recompute_context
                                    )
                                if getattr(layer, "supports_strict_runtime_validation", False):
                                    layer_kwargs["strict_runtime_validation"] = (
                                        strict_runtime_validation
                                    )
                                hidden_states = layer(hidden_states, **layer_kwargs)
                            else:  # Expert or MLP
                                if residual_stream_recompute_context is not None:
                                    raise TypeError(
                                        "Residual-stream recomputation in HybridStack supports "
                                        "TransformerLayer and MambaLayer modules only."
                                    )
                                layer_kwargs = dict(
                                    hidden_states=hidden_states,
                                    attention_mask=attention_mask,
                                    inference_context=inference_context,
                                    packed_seq_params=layer_packed_seq_params,
                                )
                                if getattr(layer, "supports_strict_runtime_validation", False):
                                    layer_kwargs["strict_runtime_validation"] = (
                                        strict_runtime_validation
                                    )
                                hidden_states = layer(**layer_kwargs)

                        if isinstance(hidden_states, tuple):
                            hidden_states = hidden_states[0]
                        observe_layer_residuals(layer, residual_accumulator, hidden_states)
                        if isinstance(layer, HyperConnectionHybridLayer) and not observe_residuals:
                            grouped_tail_to_skip = layer._get_active_te_cuda_graph_group_tail()
                        if cp_layout_state is not None:
                            final_physical_idx = (
                                physical_layer_idx + 1
                                if grouped_tail_to_skip is not None
                                else physical_layer_idx
                            )
                            hidden_states = cp_layout_state.finalize_layer(
                                final_physical_idx, hidden_states
                            )

                    if (
                        residual_stream_recompute_context is not None
                        and self.config.residual_stream_recompute_num_layers != 1
                    ):
                        residual_stream_recompute_context.finalize(hidden_states)
                    self._finalize_mhc_recompute_layer(
                        manager=mhc_manager,
                        hidden_states=hidden_states,
                        is_block_end=mhc_block_ends[layer_idx],
                    )

        if self.residual_stream_readout is not None:
            hidden_states = apply_module(self.residual_stream_readout)(hidden_states)

        mhc_multistream = None
        if self.config.enable_mhc_connections and self.post_process and not self.is_mtp_layer:
            if (self.config.mtp_num_layers or 0) > 0:
                mhc_multistream = hidden_states
            if self.config.mhc_learned_output_contract:
                hidden_states = learned_output_contract(
                    hidden_states,
                    self.hc_head_fn,
                    self.hc_head_base,
                    self.hc_head_scale,
                    self.config.mhc_num_residual_streams,
                    self.config.layernorm_epsilon,
                )
            else:
                n = self.config.mhc_num_residual_streams
                hidden_states = (
                    hidden_states.unflatten(-1, (n, self.config.hidden_size))
                    .float()
                    .mean(dim=-2)
                    .to(hidden_states.dtype)
                )

        mtp_attn_res_sources = None
        if self.config.enable_attention_residuals and not self.is_mtp_layer:
            assert attn_res_state is not None
            # The network end is a block boundary: the trailing partial sum always
            # holds the last (possibly incomplete) depth block and is never in the
            # source list, so it must be aggregated (and shipped) alongside them.
            if self.post_process:
                attn_res_values = attn_res_state.exit_aggregate_values(hidden_states)
                if (self.config.mtp_num_layers or 0) > 0:
                    # MTP depths all consume the same immutable complete trunk
                    # history. Preserve it before the trunk's final aggregation.
                    mtp_attn_res_sources = tuple(attn_res_values)
                nvtx_range_push(msg="attn_res.final_aggregate")
                hidden_states = self.final_attn_res(attn_res_values)
                nvtx_range_pop(msg="attn_res.final_aggregate")
            else:
                # Not the final stage: pack the pipeline payload (full prefix, or
                # delta + padding under interleaved VPP), concatenated along the
                # sequence dim.
                nvtx_range_push(msg="attn_res.pack_payload")
                hidden_states = attn_res_state.exit_pack(hidden_states)
                nvtx_range_pop(msg="attn_res.pack_payload")

        # Final layer norm.
        if self.post_process and self.post_layer_norm:
            hidden_states = self.final_norm(hidden_states)

        # Ensure that the tensor passed between pipeline parallel stages is
        # viewless. See related notes in TransformerBlock and TransformerLayer
        hidden_states = make_viewless_tensor(
            inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True
        )

        if not self.pre_process and not self.post_process and len(self.layers) == 0:
            # The schedule may pseudo-deallocate our output after sending it. An
            # empty stage must not return the input object itself: its shape and
            # storage are still needed to receive and propagate the gradient.
            hidden_states = hidden_states.clone()

        if mhc_multistream is not None:
            return hidden_states, mhc_multistream
        if mtp_attn_res_sources is not None:
            return hidden_states, mtp_attn_res_sources
        return hidden_states

    def sharded_state_dict(
        self,
        prefix: str = '',
        sharded_offsets: Optional[tuple] = None,
        metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        """
        Returns a sharded state dictionary for the current object.

        This function constructs a sharded state dictionary by iterating over the layers
        in the current object, computing the sharded state dictionary for each layer,
        and combining the results into a single dictionary.

        Parameters:
            prefix (str): The prefix to use for the state dictionary keys.
            sharded_offsets (tuple): The sharded offsets to use for the state dictionary.
            metadata (dict): Additional metadata to use when computing the sharded state dictionary.

        Returns:
            dict: The sharded state dictionary for the current object.
        """

        sharded_offsets = sharded_offsets or ()
        sharded_state_dict = {}
        layer_prefix = f'{prefix}layers.'

        if self._has_custom_layers:
            metadata = dict(metadata or {})
            if metadata.get("dp_cp_group") is None:
                metadata["dp_cp_group"] = getattr(self.pg_collection, "dp_cp", None)
            if metadata["dp_cp_group"] is None:
                raise ValueError("Custom layer checkpoints require pg_collection.dp_cp.")

        for local_layer_idx, layer in enumerate(self.layers):

            global_layer_offset = layer.layer_number - 1  # self.layer_number starts at 1
            state_dict_prefix = (
                f'{layer_prefix}{local_layer_idx}.'  # module list index in HybridStack
            )

            sharded_prefix = f'{layer_prefix}{global_layer_offset}.'
            sharded_pp_offset = []

            layer_sharded_state_dict = layer.sharded_state_dict(
                state_dict_prefix, sharded_pp_offset, metadata
            )

            replace_prefix_for_sharding(layer_sharded_state_dict, state_dict_prefix, sharded_prefix)

            sharded_state_dict.update(layer_sharded_state_dict)

        # Add modules other than self.layers
        for name, module in self.named_children():
            if not module is self.layers:
                sharded_state_dict.update(
                    sharded_state_dict_default(
                        module,
                        f'{prefix}{name}.',
                        sharded_offsets,
                        metadata,
                        tp_group=self.tp_group,
                    )
                )

        local_state_dict: dict = {}
        self._save_to_state_dict(local_state_dict, '', keep_vars=True)
        if local_state_dict:
            metadata = ensure_metadata_has_dp_cp_group(metadata)
            sharded_state_dict.update(
                make_sharded_tensors_for_checkpoint(
                    local_state_dict,
                    prefix,
                    sharded_offsets=sharded_offsets or (),
                    tp_group=self.tp_group,
                    dp_cp_group=metadata['dp_cp_group'],
                )
            )

        return sharded_state_dict


# Backward-compatible aliases
MambaStackSubmodules = HybridStackSubmodules
MambaStack = HybridStack
