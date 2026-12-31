# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2024, Tri Dao, Albert Gu.

# Some of this code was adopted from https://github.com/state-spaces/mamba/
# This source code is licensed under the Apache license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from megatron.core.context_parallel import CPLayout, THDCPLayoutPlan
from megatron.core.context_parallel.module import attach_cp_layout_views, get_cp_boundary_layout
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.enums import Fp8Recipe
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.hybrid.hybrid_layer_allocation import (
    get_layer_type_list_from_layer_config_list,
    validate_layer_group,
    validate_segment_layers,
)
from megatron.core.models.hybrid.layers import utils as layer_utils
from megatron.core.models.hybrid.layers.hybrid_hyper_connection import HyperConnectionHybridLayer
from megatron.core.models.hybrid.shortcut_block import (
    ShortcutMoEBlock,
    group_layers_into_shortcut_blocks,
    shortcut_layer_groups,
)
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.quantization.context import get_quantization_context
from megatron.core.quantization.utils import is_quantization_enabled
from megatron.core.recompute import checkpointed_forward
from megatron.core.ssm.context_parallel.chunkwise import build_packed_sequence_cp_metadata
from megatron.core.tensor_observation import observe_layer_residuals
from megatron.core.tensor_parallel.random import CheckpointWithoutOutputManager
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.cuda_graphs import annotate_first_last_layer
from megatron.core.transformer.hyper_connection import (
    HyperConnectionModule,
    learned_output_contract,
)
from megatron.core.transformer.layer_interface import (
    AuxInputs,
    LayerAuxOutputs,
    LayerInterface,
    LayerOutput,
    RecomputeInputs,
    RotaryInputs,
)
from megatron.core.transformer.module import MegatronModule, estimate_layer_flops, mark_keep_in_fp32
from megatron.core.transformer.residual_recompute import (
    build_recompute_block_end_plan,
    build_recompute_layer_managers,
    build_residual_stream_recompute_plan,
    finalize_recompute_block,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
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
from megatron.core.utils import WrappedTensor, deprecate_inference_params, make_viewless_tensor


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
    mla_layer: ModuleSpec | type | None = None
    mla_fused_down_proj_layer: ModuleSpec | None = None
    mlp_layer: ModuleSpec | type | None = None
    moe_layer: ModuleSpec | type | None = None
    mtp_block_spec: ModuleSpec | None = None
    mtp_stack_submodules: "HybridStackSubmodules | None" = None
    final_norm: ModuleSpec | type = TENorm


class HybridStack(MegatronModule, LayerInterface):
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

    def __init__(
        self,
        config: TransformerConfig,
        submodules: HybridStackSubmodules,
        pre_process: bool = True,
        layer_type_list: list[str] | None = None,
        pp_layer_offset: int = 0,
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
        preceding_shortcut_pairs: int = 0,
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
        custom_layer_types = []
        for layer_config in layer_config_list:
            custom_layer_type = layer_utils.get_custom_layer_type(layer_config)
            custom_layer_types.append(custom_layer_type)
            if custom_layer_type is None:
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
        # MTP consumes the decoder readout and shifted-token embedding at hidden_size.
        # Its auxiliary stack therefore remains ordinary width when the decoder is wide.
        self.uses_wide_residual_stream = self.config.wide_residual is not None and not is_mtp_layer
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
        self._has_custom_layers = any(layer_type is not None for layer_type in custom_layer_types)
        self._chunkwise_cp_layers: set[int] = set()
        self._direct_custom_layers: set[int] = set()
        required_cp_layouts = {self.boundary_layout}
        # Match the eventual module hierarchy before weight initialization. Physical
        # layer numbers still drive scheduling and quantization contexts.
        layer_paths = []
        if self.config.moe_shortcut_connection:
            offset = pp_layer_offset - preceding_shortcut_pairs
            for index, (_, paired) in enumerate(shortcut_layer_groups(layer_config_list), offset):
                if paired:
                    layer_paths.extend((f"{index}.compute_layer", f"{index}.moe_layer"))
                else:
                    layer_paths.append(str(index))

        # Build layers from the pre-selected segment
        self.layers = nn.ModuleList()
        for i, layer_config in enumerate(self.layer_config_list):
            if layer_utils.uses_chunkwise_cp(layer_config):
                self._chunkwise_cp_layers.add(i)
            layer_number = i + 1 + pp_layer_offset
            # Global, pipeline-aware name shared by every layer type, so per-module recipes and
            # finish_init() see the same name for this layer on every pipeline stage.
            path = layer_paths[i] if layer_paths else i + pp_layer_offset
            layer_name = f"{name}.layers.{path}" if name is not None else None
            quant_init_context = get_quantization_context(
                layer_config, i + pp_layer_offset, is_init=True
            )
            with quant_init_context:
                custom_layer_type = custom_layer_types[i]
                if custom_layer_type is not None:
                    layer = custom_layer_type(
                        config=layer_config,
                        pg_collection=pg_collection,
                        layer_number=layer_number,
                        pp_layer_offset=pp_layer_offset,
                        is_mtp_layer=is_mtp_layer,
                        mtp_layer_number=mtp_layer_number,
                        name=layer_name,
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
                        name=layer_name,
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
                        name=layer_name,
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
                        name=layer_name,
                    )
                elif type(layer_config) is layer_utils.CSALayerConfig:
                    csa_layer_spec_name = (
                        "csa_qk_layernorm_layer" if layer_config.qk_layernorm else "csa_layer"
                    )
                    self._assert_submodule_configured(submodules, csa_layer_spec_name)
                    csa_layer_spec = getattr(submodules, csa_layer_spec_name)
                    layer = build_module(
                        csa_layer_spec,
                        config=layer_config,
                        layer_number=layer_number,
                        pg_collection=pg_collection,
                        is_mtp_layer=is_mtp_layer,
                        add_layer_offset=False,
                        pp_layer_offset=pp_layer_offset,
                        name=layer_name,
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
                        name=layer_name,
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
                        name=layer_name,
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
                        name=layer_name,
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
                        name=layer_name,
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
                        name=layer_name,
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
            layer.cp_boundary_layout = self.boundary_layout
            compute_layout = getattr(layer, "cp_input_layout", None)
            if compute_layout is None and custom_layer_type is not None:
                compute_layout = layer_config.linear_attention_cp_layout
            if compute_layout is not None:
                required_cp_layouts.add(compute_layout)
            if self.config.enable_mhc_connections:
                layer = HyperConnectionHybridLayer(config=layer_config, layer=layer)
            elif custom_layer_type is not None:
                self._direct_custom_layers.add(i)
            self.layers.append(layer)

        self._has_linear_layer_with_chunkwise_cp = bool(self._chunkwise_cp_layers)
        self.required_cp_layouts = frozenset(required_cp_layouts)
        self._validate_hybrid_mlp_fc1_act_recompute()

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

    def _assert_submodule_configured(
        self, submodules: HybridStackSubmodules, attr_name: str
    ) -> None:
        if getattr(submodules, attr_name, None) is None:
            raise ValueError(
                f"Tried to build a `{attr_name}` for `{self.__class__.__name__}`, but the "
                f"`{submodules.__class__.__name__}` doesn't have a `{attr_name}` spec configured."
            )

    def _validate_hybrid_mlp_fc1_act_recompute(self) -> None:
        """Validate HybridStack root-controlled settings against local 'mlp_fc1_act' layers."""
        fc1_layers = []
        for idx, (layer_config, layer) in enumerate(zip(self.layer_config_list, self.layers)):
            inner = getattr(layer, "inner_layer", layer)
            mlp_mod = getattr(inner, "mlp", None)
            has_flag = getattr(mlp_mod, "recompute_mlp_fc1_act", False)
            has_cfg = "mlp_fc1_act" in (layer_config.recompute_modules or ())
            if has_cfg and layer_config.recompute_granularity != "selective":
                raise ValueError(
                    f"HybridStack layer {idx} specifies 'mlp_fc1_act' in recompute_modules "
                    "without recompute_granularity='selective'."
                )
            if has_flag or has_cfg:
                fc1_layers.append((idx, layer_config, inner, mlp_mod))
        if not fc1_layers:
            return

        root = self.config
        unsupported = {
            "enable_mhc_connections": bool(root.enable_mhc_connections),
            "wide_residual": root.wide_residual is not None,
            f"cuda_graph_impl={root.cuda_graph_impl!r}": root.cuda_graph_impl != "none",
            "enable_cuda_graph": bool(root.enable_cuda_graph),
            "external_cuda_graph": bool(root.external_cuda_graph),
            "fine_grained_activation_offloading": bool(root.fine_grained_activation_offloading),
            "cpu_offloading": bool(root.cpu_offloading),
            "delay_wgrad_compute": bool(root.delay_wgrad_compute),
            "overlap_moe_expert_parallel_comm": bool(root.overlap_moe_expert_parallel_comm),
            "fp4": bool(root.fp4),
            "quant_recipe": root.quant_recipe is not None,
        }
        found = [name for name, bad in unsupported.items() if bad]
        if found:
            raise ValueError(
                "HybridStack root config conflicts with layer-local 'mlp_fc1_act' recomputation: "
                + ", ".join(found)
                + "."
            )
        if root.fp8:
            if root.fp8_recipe == "delayed":
                raise ValueError(
                    "Delayed scaling on HybridStack root config does not support layer-local "
                    "'mlp_fc1_act' recomputation."
                )
            if root.fp8_recipe not in ("tensorwise", "blockwise"):
                raise ValueError(
                    "HybridStack root fp8_recipe for layer-local 'mlp_fc1_act' currently supports "
                    f"only 'tensorwise' and 'blockwise', got {root.fp8_recipe!r}."
                )
            from megatron.core.utils import get_te_version, is_te_min_version

            if not is_te_min_version("2.6.0dev0"):
                raise ValueError(
                    "'mlp_fc1_act' recompute for fp8 needs transformer-engine>=2.6.0dev0, "
                    f"but your version is {get_te_version()}."
                )
            from megatron.core.extensions.transformer_engine import set_save_original_input

            for idx, _lc, inner, mlp_mod in fc1_layers:
                if getattr(mlp_mod, "recompute_mlp_fc1_act", False):
                    if not hasattr(mlp_mod.linear_fc2, "save_original_input"):
                        raise ValueError(
                            f"HybridStack layer {idx} 'mlp_fc1_act' with root fp8 requires a "
                            "Transformer Engine linear_fc2 backend exposing save_original_input."
                        )
                    set_save_original_input(mlp_mod.linear_fc2)
                    if getattr(inner, "recompute_pre_mlp_layernorm", False) and hasattr(
                        mlp_mod.linear_fc1, "save_original_input"
                    ):
                        set_save_original_input(mlp_mod.linear_fc1)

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
        The inference cache sizes every layer from these shapes, so all layers must agree.
        """
        shapes = first_layer_idx = None
        for layer_idx, (layer_config, layer) in enumerate(
            zip(self.layer_config_list, self.physical_layers(), strict=True)
        ):
            if type(layer_config) is layer_utils.MambaLayerConfig:
                layer_shapes = layer.mamba_state_shapes_per_request()
            elif type(layer_config) is layer_utils.GDNLayerConfig:
                layer_shapes = None
                if hasattr(layer, 'mamba_state_shapes_per_request'):
                    layer_shapes = layer.mamba_state_shapes_per_request()
                if layer_shapes is None:
                    layer_shapes = layer.self_attention.mamba_state_shapes_per_request()
            else:
                continue
            if shapes is None:
                shapes, first_layer_idx = layer_shapes, layer_idx
            elif layer_shapes != shapes:
                raise ValueError(
                    f"Recurrent layers must share one inference state shape; layer "
                    f"{first_layer_idx} has {shapes} but layer {layer_idx} has {layer_shapes}"
                )
        return shapes

    def _compute_mhc_block_end_plan(self) -> Tuple[bool, ...]:
        """Compute deterministic per-layer mHC recompute block boundaries."""
        return build_recompute_block_end_plan(len(self.layers), self.config.mhc_recompute_layer_num)

    def _build_mhc_recompute_layer_plan(
        self, use_mhc_recompute: bool
    ) -> Tuple[List[Optional[CheckpointWithoutOutputManager]], List[bool]]:
        """Build single-use recompute managers for this forward pass."""
        num_layers = len(self.layers)
        if not use_mhc_recompute or num_layers == 0:
            return [None] * num_layers, [False] * num_layers

        if self._mhc_block_end_plan is None:
            self._mhc_block_end_plan = self._compute_mhc_block_end_plan()
        block_ends = self._mhc_block_end_plan

        return build_recompute_layer_managers(block_ends), list(block_ends)

    @staticmethod
    def _finalize_mhc_recompute_layer(
        manager: Optional[CheckpointWithoutOutputManager], hidden_states: Tensor, is_block_end: bool
    ) -> None:
        """Finalize the current mHC recompute block when its last layer finishes."""
        finalize_recompute_block(manager, hidden_states, is_block_end)

    def _get_inner_quant_context(
        self, config: TransformerConfig, layer_number: int
    ) -> AbstractContextManager:
        """Apply HybridStack's precision policy to the physical layer."""
        if is_quantization_enabled(self.config) and not (
            self.config.fp8 and self.config.fp8_recipe == Fp8Recipe.delayed
        ):
            return get_quantization_context(config, layer_number)
        return nullcontext()

    def _prepare_layer_inputs(
        self,
        physical_idx: int,
        inputs: AuxInputs,
        mhc_manager: CheckpointWithoutOutputManager | None,
        *,
        is_shortcut: bool,
    ) -> AuxInputs:
        """Reuse HybridStack inputs unless a layer needs its own metadata or replay state."""
        metadata = inputs.packed_sequence_cp_metadata
        if physical_idx not in self._chunkwise_cp_layers:
            metadata = None
        if is_shortcut:
            # The pair resolves both physical layers' replay and precision contexts.
            return replace(
                inputs,
                packed_sequence_cp_metadata=metadata,
                quant_context_factory=self._get_inner_quant_context,
            )

        recompute = inputs.recompute
        plan = recompute.residual_stream_plan
        if plan or mhc_manager is not None:
            recompute = RecomputeInputs(
                residual_stream_context=plan[physical_idx] if plan else None,
                mhc_manager=mhc_manager,
            )
        elif metadata is inputs.packed_sequence_cp_metadata:
            return inputs
        return replace(inputs, packed_sequence_cp_metadata=metadata, recompute=recompute)

    def _apply_layer(
        self,
        index: int,
        hidden_states: Tensor,
        inputs: AuxInputs,
        mhc_manager: CheckpointWithoutOutputManager | None = None,
    ) -> Tensor:
        """Apply the same precision and residual policy in eager execution and checkpoint replay."""
        layer = self.layers[index]
        physical_idx = self._execution_layer_indices[index]
        is_shortcut = isinstance(layer, ShortcutMoEBlock)
        config = self.layer_config_list[physical_idx]
        quant = (
            nullcontext()
            if is_shortcut
            else self._get_inner_quant_context(config, layer.layer_number - 1)
        )
        with quant:
            if physical_idx in self._direct_custom_layers:
                output = layer_utils.invoke_custom_layer(layer, hidden_states, inputs)
            else:
                layer_inputs = self._prepare_layer_inputs(
                    physical_idx, inputs, mhc_manager, is_shortcut=is_shortcut
                )
                output, aux = layer.forward_interface(hidden_states, layer_inputs)
                assert aux.bias is None, "HybridStack requires complete residual layers"

        if not is_shortcut:
            observe_layer_residuals(layer, hidden_states, output)
        plan = inputs.recompute.residual_stream_plan
        if plan and self.config.residual_stream_recompute_num_layers != 1:
            last_idx = layer.moe_local_idx if is_shortcut else physical_idx
            context = plan[last_idx]
            if context is not None:
                context.finalize(output)
        return output

    def forward_interface(
        self, hidden_states: Tensor | WrappedTensor | None, aux_inputs: AuxInputs
    ) -> LayerOutput:
        """Expose the decoder's mHC streams to MTP without changing the main output."""
        # Transitional glue until HybridStack.forward accepts AuxInputs. Existing callers
        # use named arguments and MTP needs the optional residual streams in LayerAuxOutputs.
        output = self(
            hidden_states=hidden_states,
            attention_mask=aux_inputs.attention_mask,
            inference_context=aux_inputs.inference_context,
            rotary_pos_emb=aux_inputs.rotary.pos_emb,
            packed_seq_params=aux_inputs.packed_seq_params,
            padding_mask=aux_inputs.padding_mask,
            packed_seq_params_by_layout=aux_inputs.cp_layout.packed_seq_params_by_layout,
            cp_layout_plan=aux_inputs.cp_layout.plan,
            padding_mask_by_layout=aux_inputs.cp_layout.padding_mask_by_layout,
            input_ids=aux_inputs.input_ids,
        )
        if isinstance(output, tuple):
            hidden_states, mhc_multistream = output
            return hidden_states, LayerAuxOutputs(mhc_multistream=mhc_multistream)
        return output, LayerAuxOutputs()

    def forward(
        self,
        hidden_states: Union[Tensor, WrappedTensor],
        attention_mask: Tensor,
        inference_context: Optional[BaseInferenceContext] = None,
        rotary_pos_emb: Tensor | tuple[Tensor | None, Tensor | None] | None = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        padding_mask=None,
        padding_mask_by_layout: dict[CPLayout, Tensor | None] | None = None,
        packed_seq_params_by_layout: dict[CPLayout, PackedSeqParams | None] | None = None,
        cp_layout_plan: THDCPLayoutPlan | None = None,
        input_ids: Optional[Tensor] = None,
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
        Returns:
            Tensor: the output tensor.
        """

        inference_context = deprecate_inference_params(inference_context, inference_params)
        if self._has_custom_layers and (inference_context is not None or InferenceMode.is_active()):
            raise ValueError("Custom hybrid layers do not support inference contexts yet.")

        runtime_cp_group = resolve_cp_group(self.cp_group, packed_seq_params)
        assert runtime_cp_group is not None, "HybridStack requires a CP group"

        if (
            packed_seq_params is not None
            and packed_seq_params.cp_layout_views is None
            and packed_seq_params_by_layout is not None
            and cp_layout_plan is not None
        ):
            # Thin adapter for callers of the existing prebuilt stack-metadata API.
            packed_seq_params_by_layout = attach_cp_layout_views(
                packed_seq_params_by_layout, cp_layout_plan
            )
            packed_seq_params = packed_seq_params_by_layout[self.boundary_layout]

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

        if self.config.enable_mhc_connections and self.pre_process and not self.is_mtp_layer:
            hidden_states = HyperConnectionModule.input_expand(
                hidden_states, self.config.mhc_num_residual_streams
            )
        elif self.uses_wide_residual_stream and self.pre_process:
            hidden_states = expand_wide_residual_stream(
                hidden_states, self.config.wide_residual.num_streams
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
        use_outer_quantization_context = (
            self.config.fp8 and self.config.fp8_recipe == Fp8Recipe.delayed
        )
        outer_quantization_context = (
            get_quantization_context(self.config)
            if use_outer_quantization_context
            else nullcontext()
        )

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
        residual_stream_plan = (
            build_residual_stream_recompute_plan(
                self.num_layers_per_pipeline_rank,
                self.config.residual_stream_recompute_num_layers,
                atomic_layer_pairs=self._residual_stream_atomic_layer_pairs,
            )
            if use_residual_stream_recompute
            else ()
        )

        # Rebuild AuxInputs from named arguments until HybridStack.forward can attach
        # its local CP and recompute state directly to the incoming AuxInputs.
        inputs = AuxInputs(
            attention_mask=attention_mask,
            inference_context=inference_context,
            rotary=RotaryInputs(pos_emb=rotary_pos_emb),
            packed_seq_params=packed_seq_params,
            padding_mask=padding_mask,
            input_ids=input_ids,
            sequence_len_offset=sequence_len_offset,
            packed_sequence_cp_metadata=packed_sequence_cp_metadata,
            recompute=RecomputeInputs(residual_stream_plan=residual_stream_plan),
        )
        with outer_quantization_context:
            if self.config.recompute_granularity == "full" and self.training:
                if inference_context is not None:
                    raise ValueError(
                        "Full activation recomputation does not support inference_context."
                    )
                hidden_states = checkpointed_forward(self, hidden_states, aux_inputs=inputs)
            else:
                for index, manager in enumerate(mhc_layer_managers):
                    if manager is not None:
                        manager.is_last_layer_in_recompute_block = mhc_block_ends[index]
                    hidden_states = self._apply_layer(index, hidden_states, inputs, manager)
                    self._finalize_mhc_recompute_layer(
                        manager, hidden_states, mhc_block_ends[index]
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
                    sharded_offsets=sharded_offsets,
                    tp_group=self.tp_group,
                    dp_cp_group=metadata['dp_cp_group'],
                )
            )

        return sharded_state_dict


# Backward-compatible aliases
MambaStackSubmodules = HybridStackSubmodules
MambaStack = HybridStack
