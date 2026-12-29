# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import functools
import logging
from contextlib import nullcontext
from typing import Any, Callable, Literal, Optional, Sequence

import torch
from torch import Tensor

from megatron.core import tensor_parallel
from megatron.core.config_logger import has_config_logger_enabled, log_config_to_disk
from megatron.core.context_parallel import ContextParallelBatch, convert_cp_layout
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.models.common.embeddings.rotary_pos_embedding import (
    MultimodalRotaryEmbedding,
    RotaryEmbedding,
)
from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import YarnRotaryEmbedding
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.models.hybrid import HybridLayerEntry
from megatron.core.models.hybrid.layers import utils as layer_utils
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group, resolve_tp_cp_group
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.quantization.utils import get_quant_config_or_none
from megatron.core.tensor_observation import observe_tensor
from megatron.core.tensor_parallel import gather_from_sequence_parallel_region
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import InferenceCudaGraphScope, ModelType
from megatron.core.transformer.linear_cross_entropy import (
    LinearCrossEntropyModule,
    materialize_gtp_output_weight,
)
from megatron.core.transformer.loop.guards import uses_split_mtp_heads
from megatron.core.transformer.module import GraphableMegatronModule
from megatron.core.transformer.moe.paged_stash import paged_stash_init_chunk_handler
from megatron.core.transformer.mtp_sequence_roll import (
    MTPSequenceRollField,
    prepare_mtp_sequence_roll_context,
)
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlock,
    MultiTokenPredictionInputs,
    mtp_cp_layouts,
    mtp_on_this_rank,
    process_mtp_loss,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.utils import (
    WrappedTensor,
    deprecate_inference_params,
    get_pg_rank,
    is_using_quantization_scales,
    log_single_rank,
)

logger = logging.getLogger(__name__)


def _hybrid_logging_pg_kwargs(pg_collection: ProcessGroupCollection) -> dict:
    tp_group = getattr(pg_collection, 'tp', None)
    dp_cp_group = getattr(pg_collection, 'dp_cp', None)
    if (tp_group is None) != (dp_cp_group is None):
        raise ValueError(
            "pg_collection.tp and pg_collection.dp_cp must both be set or both be unset."
        )
    if tp_group is None:
        return {}
    return {'tp_group': tp_group, 'dp_cp_group': dp_cp_group}


def _loop_store_visit(kind: str):
    """Run the decorated ``HybridModel`` stage inside the loop parameter store's visit of segment
    ``kind`` when a store is installed on the model (``_loop_store_hook``, set by
    ``LoopParamStore.install``); without one the stage runs unchanged."""

    def decorate(method):
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            hook = getattr(self, "_loop_store_hook", None)
            if hook is None:
                return method(self, *args, **kwargs)
            with hook.visit(kind):
                return method(self, *args, **kwargs)

        return wrapper

    return decorate


def _get_hash_moe_layer_threshold(
    main_pattern: str | Sequence[HybridLayerEntry] | None, n_hash_layers: int
) -> int:
    """Convert a leading hash-MoE count to a global hybrid layer-number threshold."""
    if n_hash_layers <= 0:
        return 0

    from megatron.core.models.hybrid.hybrid_layer_allocation import PipelineSplit, Symbols
    from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig

    if isinstance(main_pattern, str) or main_pattern is None:
        global_layers = (main_pattern or '').replace(Symbols.PIPE, '')
    else:
        global_layers = [entry for entry in main_pattern if entry is not PipelineSplit]
    moe_layer_numbers = [
        layer_number
        for layer_number, layer_type in enumerate(global_layers, start=1)
        if layer_type == Symbols.MOE or type(layer_type) is MoELayerConfig
    ]
    if n_hash_layers > len(moe_layer_numbers):
        raise ValueError(
            f"moe_num_hash_layers={n_hash_layers} exceeds the {len(moe_layer_numbers)} "
            "MoE layers in the main hybrid architecture."
        )
    return moe_layer_numbers[n_hash_layers - 1]


def _validate_hash_moe_pipeline_placement(
    layer_type_list: Sequence[str | TransformerConfig],
    layer_offset: int,
    hash_moe_layer_threshold: int,
    pre_process: bool,
) -> None:
    """Reject local hash-MoE layers on a stage that does not own the token IDs."""
    if hash_moe_layer_threshold <= 0 or pre_process:
        return

    from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
    from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig

    local_hash_layer_numbers = [
        layer_offset + local_layer_number
        for local_layer_number, layer_type in enumerate(layer_type_list, start=1)
        if (layer_type == Symbols.MOE or type(layer_type) is MoELayerConfig)
        and layer_offset + local_layer_number <= hash_moe_layer_threshold
    ]
    if local_hash_layer_numbers:
        raise ValueError(
            "Currently, all hash MoE layers must be in the same pipeline/virtual-pipeline "
            "stage as the embedding because only that stage owns input_ids. This "
            f"non-embedding stage contains hash MoE layer(s) {local_hash_layer_numbers}."
        )


class HybridModel(LanguageModule, GraphableMegatronModule):
    """Hybrid language model.

    Args:
        config (TransformerConfig): Model config
        hybrid_stack_spec (ModuleSpec, optional): Legacy override for built-in layer construction.
            When omitted, use the standard Core stack; custom configs supply a layer_type class.
        vocab_size (int): Vocabulary size
        max_sequence_length (int): maximum size of sequence.
            This is used for positional embedding
        hybrid_layer_pattern (str): Unified hybrid layer pattern with optional MTP and
            pipeline stage boundaries.
            Format: "<main_pattern>/<mtp_pattern>/<mtp_pattern>/..."
            The main pattern may contain "|" to define pipeline stage boundaries.
            Examples:
                - "M*M*" -> main decoder only, no MTP
                - "M*M*/MM/MM" -> main="M*M*", mtp="MM", 2 depths
                - "M-M-|M-M*-|M-M-|M-M*-" -> 4 pipeline segments
        hybrid_attention_ratio (float, optional): Deprecated. Use hybrid_layer_pattern instead.
            If set to a value > 0.0 and hybrid_layer_pattern is None, a pattern will be
            generated from the ratio with a deprecation warning.
        hybrid_mlp_ratio (float, optional): Deprecated. Use hybrid_layer_pattern instead.
            If set to a value > 0.0 and hybrid_layer_pattern is None, a pattern will be
            generated from the ratio with a deprecation warning.
        hybrid_override_pattern (str, optional): Deprecated. Use hybrid_layer_pattern instead.
            If set and hybrid_layer_pattern is None, the value is copied to hybrid_layer_pattern
            with a deprecation warning.
        pre_process (bool, optional): Include embedding layer
            (used with pipeline parallelism). Defaults to True.
        post_process (bool, optional): Include an output layer (used with pipeline parallelism).
            Defaults to True.
        fp16_lm_cross_entropy (bool, optional): Defaults to False.
        logit_dtype (torch.dtype, optional): Dtype for the output-layer GEMM result.
            Defaults to None, which uses the hidden-state dtype.
        parallel_output (bool, optional): Do not gather the outputs, keep them split across tensor
            parallel ranks. Defaults to True.
        share_embeddings_and_output_weights (bool, optional): When True, input embeddings and
            output logit weights are shared. Defaults to False.
        position_embedding_type (Literal[learned_absolute,rope,mrope,yarn,none], optional):
            Position embedding type. Defaults to 'none'.
        rotary_percent (float, optional): Percent of rotary dimension to use for rotary position
            embeddings. Ignored unless position_embedding_type is 'rope'. Defaults to 1.0.
        rotary_base (int, optional): Base period for rotary position embeddings. Ignored unless
            position_embedding_type is 'rope'. Defaults to 10000.
        seq_len_interpolation_factor (Optional[float], optional): scale of linearly
            interpolating RoPE for longer sequences. The value must be a float larger than 1.0.
             Defaults to None.
        pg_collection (ProcessGroupCollection, optional): Model communication process groups.
        vp_stage (Optional[int], optional): Virtual pipeline stage index. Defaults to None.
        hybrid_layer_config_list (Sequence[HybridLayerEntry], optional): First-class
            decoder, pipeline-split, and MTP configuration sequence. Mutually exclusive with
            ``hybrid_layer_pattern`` and its deprecated alternatives. Defaults to None.
    """

    def __init__(
        self,
        config: TransformerConfig,
        hybrid_stack_spec: ModuleSpec | None = None,
        vocab_size: int | None = None,
        max_sequence_length: int | None = None,
        hybrid_layer_pattern: Optional[str] = None,
        hybrid_attention_ratio: Optional[float] = None,
        hybrid_mlp_ratio: Optional[float] = None,
        hybrid_override_pattern: Optional[str] = None,
        pre_process: bool = True,
        post_process: bool = True,
        fp16_lm_cross_entropy: bool = False,
        logit_dtype: Optional[torch.dtype] = None,
        parallel_output: bool = True,
        share_embeddings_and_output_weights: bool = False,
        # Mamba with no attention has no need for position embeddings, so none is default
        position_embedding_type: Literal[
            'learned_absolute', 'rope', 'mrope', 'yarn', 'none'
        ] = 'none',
        rotary_percent: float = 1.0,
        rotary_base: int = 10000,
        scatter_embedding_sequence_parallel: bool = True,
        seq_len_interpolation_factor: Optional[float] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        vp_stage: Optional[int] = None,
        hybrid_layer_config_list: Optional[Sequence[HybridLayerEntry]] = None,
    ) -> None:
        if vocab_size is None or max_sequence_length is None:
            raise ValueError("vocab_size and max_sequence_length must be provided.")
        if hybrid_stack_spec is None:
            # Resolve the existing built-in construction only at the model boundary. External
            # configs supply module classes directly, independently of this compatibility API.
            from megatron.core.models.hybrid.hybrid_layer_specs import (
                hybrid_stack_spec as default_hybrid_stack_spec,
            )

            hybrid_stack_spec = default_hybrid_stack_spec
        # Snapshot the container immediately. If the root config is also used as a layer entry,
        # detach it before applying model-level normalization so that entry remains caller-owned.
        hybrid_layer_config_list_snapshot = (
            tuple(hybrid_layer_config_list) if hybrid_layer_config_list is not None else None
        )
        if hybrid_layer_config_list_snapshot is not None and any(
            entry is config for entry in hybrid_layer_config_list_snapshot
        ):
            config = type(config).from_config(config)
        # Direct library callers need not set the training frontend's is_hybrid_model flag.
        if (
            config.enable_mhc_connections
            and config.pipeline_model_parallel_size > 1
            and config.overlap_moe_expert_parallel_comm
        ):
            raise NotImplementedError(
                "mHC HybridModel pipeline parallelism does not support "
                "overlap_moe_expert_parallel_comm. "
                "Use the ordinary pipeline schedule for multi-stream residuals."
            )
        super().__init__(config=config, pg_collection=pg_collection)
        if self.config.cross_entropy_mxfp8_grad:
            # Only GPTModel builds the MXFP8 LM head that takes an MXFP8 logits gradient.
            raise ValueError(
                "cross_entropy_mxfp8_grad requires GPTModel's MXFP8 LM head; "
                "HybridModel builds a BF16 LM head."
            )

        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        if self.config.use_mup and not getattr(HybridModel, "mup_warning_printed", False):
            log_single_rank(
                logger,
                logging.WARNING,
                "MuP for HybridModel is experimental and not fully validated yet.",
            )
            HybridModel.mup_warning_printed = True

        self.hybrid_stack_spec: ModuleSpec = hybrid_stack_spec
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.hybrid_layer_pattern = hybrid_layer_pattern
        self.hybrid_layer_config_list = hybrid_layer_config_list_snapshot
        self._has_custom_layers = any(
            layer_utils.get_custom_layer_type(entry) is not None
            for entry in (hybrid_layer_config_list_snapshot or ())
        )
        self.pre_process = pre_process
        self.post_process = post_process
        self.fp16_lm_cross_entropy = fp16_lm_cross_entropy
        self.logit_dtype = logit_dtype
        self.parallel_output = parallel_output
        self.share_embeddings_and_output_weights = share_embeddings_and_output_weights
        self.position_embedding_type = position_embedding_type
        self.vp_stage = vp_stage
        self.disable_param_offloading = True
        self._fused_mrope_available = False

        has_deprecated_ratio_input = (
            hybrid_attention_ratio is not None or hybrid_mlp_ratio is not None
        )
        has_deprecated_ratio = (
            hybrid_attention_ratio is not None and hybrid_attention_ratio > 0.0
        ) or (hybrid_mlp_ratio is not None and hybrid_mlp_ratio > 0.0)
        if self.hybrid_layer_config_list is not None and (
            hybrid_layer_pattern is not None
            or hybrid_override_pattern is not None
            or has_deprecated_ratio_input
        ):
            raise ValueError(
                "hybrid_layer_config_list is mutually exclusive with hybrid_layer_pattern, "
                "hybrid_override_pattern, hybrid_attention_ratio, and hybrid_mlp_ratio"
            )

        # Backward compatibility for deprecated hybrid parameters
        if hybrid_override_pattern is not None:
            if self.hybrid_layer_pattern is None:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    "hybrid_override_pattern has been deprecated. "
                    "Use hybrid_layer_pattern instead.",
                )
                self.hybrid_layer_pattern = hybrid_override_pattern
            else:
                raise ValueError(
                    "hybrid_override_pattern and hybrid_layer_pattern cannot both be set. "
                    "hybrid_override_pattern has been deprecated; use hybrid_layer_pattern instead."
                )
        if has_deprecated_ratio:
            if hybrid_layer_pattern is not None:
                raise ValueError(
                    "hybrid_layer_pattern cannot be used together with "
                    "hybrid_attention_ratio or hybrid_mlp_ratio. "
                    "These ratios have been deprecated; use hybrid_layer_pattern alone."
                )
            log_single_rank(
                logger,
                logging.WARNING,
                "hybrid_attention_ratio and hybrid_mlp_ratio have been deprecated. "
                "Use hybrid_layer_pattern instead.",
            )
            if self.hybrid_layer_pattern is None:
                from megatron.core.models.hybrid.hybrid_layer_allocation import pattern_from_ratios

                attn_ratio = hybrid_attention_ratio if hybrid_attention_ratio else 0.0
                mlp_ratio = hybrid_mlp_ratio if hybrid_mlp_ratio else 0.0
                self.hybrid_layer_pattern = pattern_from_ratios(
                    config.num_layers, attn_ratio, mlp_ratio
                )

        # Parse the selected first-class representation. The config-list path deliberately never
        # projects configs to symbols or synthesizes a pattern string.
        from megatron.core.models.hybrid.hybrid_layer_allocation import (
            PipelineSplit,
            parse_hybrid_layer_config_list,
            parse_hybrid_pattern,
            select_pipeline_segment,
            select_pipeline_segment_from_config_list,
        )

        self.mtp_pattern = None
        self.mtp_layer_config_list = None
        self._decoder_uses_mla = self.config.multi_latent_attention
        self._mtp_uses_mla = self.config.multi_latent_attention
        logging_pg_kwargs = _hybrid_logging_pg_kwargs(self.pg_collection)
        mtp_overlap_configs = (self.config,)
        if self.hybrid_layer_config_list is not None:
            if self.config.pipeline_model_parallel_layout is not None:
                raise ValueError(
                    "pipeline_model_parallel_layout cannot be used with "
                    "hybrid_layer_config_list; use PipelineSplit markers instead"
                )
            if (
                self.config.account_for_embedding_in_pipeline_split
                or self.config.account_for_loss_in_pipeline_split
            ):
                raise ValueError(
                    "account_for_embedding_in_pipeline_split and "
                    "account_for_loss_in_pipeline_split cannot be used with "
                    "hybrid_layer_config_list"
                )

            parsed_config_list = parse_hybrid_layer_config_list(
                self.hybrid_layer_config_list,
                expected_num_layers=self.config.num_layers,
                expected_mtp_num_layers=self.config.mtp_num_layers,
            )
            self.mtp_layer_config_list = parsed_config_list.mtp_layer_config_list
            self.mtp_num_depths = parsed_config_list.mtp_num_depths
            architecture_layer_configs = tuple(
                entry
                for entry in parsed_config_list.main_layer_config_list
                if entry is not PipelineSplit
            ) + (self.mtp_layer_config_list or ())
            layer_utils.validate_shared_rotary_config(
                architecture_layer_configs, self.config.kv_channels, self.position_embedding_type
            )
            if self.config.experimental_attention_variant_loss_scale_func is None:
                self.config.experimental_attention_variant_loss_scale_func = (
                    layer_utils.get_attention_variant_loss_scale_func(architecture_layer_configs)
                )
            hash_moe_layer_threshold = _get_hash_moe_layer_threshold(
                parsed_config_list.main_layer_config_list, self.config.moe_num_hash_layers
            )
            mla_config_types = {
                layer_utils.Symbols.LAYER_CONFIG_MAP[symbol]
                for symbol in layer_utils.Symbols.MLA_ATTENTION
            }
            self._decoder_uses_mla = any(
                type(entry) in mla_config_types
                for entry in parsed_config_list.main_layer_config_list
            )
            self._mtp_uses_mla = any(
                type(entry) in mla_config_types for entry in (self.mtp_layer_config_list or ())
            )
            from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig

            self.config._hybrid_has_moe_layers = any(
                type(entry) is MoELayerConfig for entry in architecture_layer_configs
            )
            if self.config.mtp_num_layers is None and self.mtp_num_depths > 0:
                self.config.mtp_num_layers = self.mtp_num_depths
            mtp_overlap_configs = (self.config, *architecture_layer_configs)
            self.config.is_hybrid_model = True

            layer_config_list, layer_offset = select_pipeline_segment_from_config_list(
                parsed_config_list,
                self.pg_collection.pp,
                vp_stage,
                virtual_pipeline_model_parallel_size=(
                    self.config.virtual_pipeline_model_parallel_size
                ),
                first_stage_layers=self.config.num_layers_in_first_pipeline_stage,
                last_stage_layers=self.config.num_layers_in_last_pipeline_stage,
                **logging_pg_kwargs,
            )
        else:
            parsed_pattern = parse_hybrid_pattern(self.hybrid_layer_pattern)
            self.mtp_pattern = parsed_pattern.mtp_pattern
            self.mtp_num_depths = parsed_pattern.mtp_num_depths
            hash_moe_layer_threshold = _get_hash_moe_layer_threshold(
                parsed_pattern.main_pattern, self.config.moe_num_hash_layers
            )
            if self.config.loop_architecture != "none":
                from megatron.core.transformer.loop.guards import (
                    is_ring_loop_config,
                    validate_hybrid_loop_pattern,
                    validate_ring_layout,
                )

                validate_hybrid_loop_pattern(
                    self.config, parsed_pattern.main_pattern or "", self.mtp_pattern
                )
                if is_ring_loop_config(self.config):
                    validate_ring_layout(
                        self.config, parsed_pattern.main_pattern or "", hash_moe_layer_threshold
                    )
            if self.mtp_num_depths > 0:
                if self.config.mtp_num_layers is None:
                    self.config.mtp_num_layers = self.mtp_num_depths
                elif self.config.mtp_num_layers != self.mtp_num_depths:
                    raise ValueError(
                        f"hybrid_layer_pattern defines {self.mtp_num_depths} MTP depths, "
                        f"but mtp_num_layers is {self.config.mtp_num_layers}"
                    )
            if (
                self.config.mtp_num_layers
                and self.mtp_num_depths == 0
                and self.config.mtp_hybrid_override_pattern is None
            ):
                raise ValueError(
                    "HybridModel has mtp_num_layers set but no MTP template. "
                    "Use hybrid_layer_pattern with '/' separators (e.g., 'M*M*/MM/MM') "
                    "or hybrid_layer_config_list with MTPSplit markers."
                )
            layer_config_list, layer_offset = select_pipeline_segment(
                parsed_pattern.main_pattern or '',
                self.config,
                self.pg_collection.pp,
                vp_stage,
                first_stage_layers=self.config.num_layers_in_first_pipeline_stage,
                last_stage_layers=self.config.num_layers_in_last_pipeline_stage,
                **logging_pg_kwargs,
            )

        # Validate the full architecture, including MTP heads on other pipeline stages.
        if self.config.mtp_kl_loss_weight > 0 and (
            self.config.mtp_num_layers is None or self.config.mtp_num_layers <= 0
        ):
            raise ValueError("MTP KL loss requires positive mtp_num_layers")
        if self.mtp_num_depths > 0 and any(
            getattr(layer_config, "overlap_moe_expert_parallel_comm", False)
            for layer_config in mtp_overlap_configs
        ):
            raise ValueError(
                "Hybrid MTP does not support overlap_moe_expert_parallel_comm because the "
                "overlap scheduler does not expand the nested HybridStack."
            )
        if self.config.freeze_base_model_for_mtp and self.mtp_num_depths < 1:
            raise ValueError(
                "freeze_base_model_for_mtp requires the HybridModel architecture "
                "to define at least one MTP head"
            )
        if self.mtp_num_depths > 0 and self.position_embedding_type not in (
            'rope',
            'none',
            'mrope',
        ):
            raise ValueError(
                "Multi-Token Prediction (MTP) is not supported with "
                f"{self.position_embedding_type} position embedding type. "
                "The supported position embedding types are rope, mrope and none."
            )
        if self.config.mtp_hsm and self.mtp_num_depths < 2:
            raise ValueError(
                "mtp_hsm=True requires at least two MTP heads in the HybridModel architecture."
            )

        if self.hybrid_layer_config_list is not None:
            # Synchronize model-global depths, including inferred MTP depth, on physical clones
            # only. Caller-owned configs can be reused in models with different depths.
            for layer_config in layer_config_list:
                layer_config.num_layers = self.config.num_layers
                layer_config.mtp_num_layers = self.config.mtp_num_layers
                layer_config.mtp_use_repeated_layer = self.config.mtp_use_repeated_layer

        # Determine if MTP is needed from either representation.
        self.mtp_process = (
            (self.mtp_pattern is not None or self.mtp_layer_config_list is not None)
            and self.mtp_num_depths > 0
            and mtp_on_this_rank(
                layout=self.config.pipeline_model_parallel_layout,
                mtp_num_layers=self.config.mtp_num_layers,
                ignore_virtual=False,
                vp_stage=self.vp_stage,
                pp_group=self.pg_collection.pp,
                vp_size=self.config.virtual_pipeline_model_parallel_size,
                shifted_heads=uses_split_mtp_heads(self.config),
                include_loss_stage=bool(getattr(self.config, "loop_ring_mtp_split_depth", 0)),
            )
        )
        list_section_needs_standard_rope = not self._decoder_uses_mla or (
            self.mtp_process and not self._mtp_uses_mla
        )

        if self.config.enable_mhc_connections and self.mtp_process and not self.post_process:
            raise ValueError(
                "mHC Hybrid MTP must run on the final post_process pipeline chunk. "
                "Standalone MTP stages do not preserve the multi-stream decoder contract."
            )

        # Validate TP communication overlap after determining whether this rank builds MTP,
        # before constructing the decoder or MTP modules.
        layer_utils.validate_tp_comm_overlap(self.config, '', has_mtp=self.mtp_process)

        _validate_hash_moe_pipeline_placement(
            layer_config_list, layer_offset, hash_moe_layer_threshold, self.pre_process
        )

        # megatron core pipelining currently depends on model type
        # TODO: remove this dependency ?
        self.model_type = ModelType.encoder_or_decoder

        if self.pre_process or self.mtp_process:
            self.embedding = LanguageModelEmbedding(
                config=self.config,
                vocab_size=self.vocab_size,
                max_sequence_length=self.max_sequence_length,
                position_embedding_type=position_embedding_type,
                scatter_to_sequence_parallel=scatter_embedding_sequence_parallel,
                tp_group=self.pg_collection.tp,
                pg_collection=self.pg_collection,
            )

        # MLA (also used by DeepSeek Sparse Attention) uses its own decoupled RoPE, therefore we do
        # not build standard RoPE here when using MLA.
        if self.position_embedding_type == 'rope' and (
            list_section_needs_standard_rope
            if self.hybrid_layer_config_list is not None
            else not self.config.multi_latent_attention
        ):
            self.rotary_pos_emb = RotaryEmbedding(
                kv_channels=self.config.kv_channels,
                rotary_percent=rotary_percent,
                seq_len_interpolation_factor=seq_len_interpolation_factor,
                rotary_base=rotary_base,
                use_cpu_initialization=self.config.use_cpu_initialization,
                cp_group=self.pg_collection.cp,
            )
        elif self.position_embedding_type == 'yarn' and (
            self.hybrid_layer_config_list is None or list_section_needs_standard_rope
        ):
            self.rotary_pos_emb = YarnRotaryEmbedding(
                kv_channels=self.config.kv_channels,
                rotary_percent=rotary_percent,
                seq_len_interpolation_factor=seq_len_interpolation_factor,
                rotary_base=rotary_base,
                scaling_factor=getattr(self.config, "yarn_rotary_scaling_factor"),
                original_max_position_embeddings=getattr(
                    self.config, "yarn_original_max_position_embeddings"
                ),
                beta_fast=getattr(self.config, "yarn_beta_fast"),
                beta_slow=getattr(self.config, "yarn_beta_slow"),
                mscale=getattr(self.config, "yarn_mscale"),
                mscale_all_dim=getattr(self.config, "yarn_mscale_all_dim"),
                correction_range_round_to_int=getattr(
                    self.config, "yarn_correction_range_round_to_int"
                ),
                use_cpu_initialization=self.config.use_cpu_initialization,
                cp_group=self.pg_collection.cp,
            )
        elif self.position_embedding_type == 'mrope' and not self.config.multi_latent_attention:
            self.rotary_pos_emb = MultimodalRotaryEmbedding(
                kv_channels=self.config.kv_channels,
                rotary_percent=rotary_percent,
                rotary_interleaved=self.config.rotary_interleaved,
                seq_len_interpolation_factor=seq_len_interpolation_factor,
                rotary_base=rotary_base,
                interleaved_mrope=self.config.mrope_interleaved,
                cp_group=self.pg_collection.cp,
            )
            self.mrope_section = self.config.mrope_section
            assert (
                self.mrope_section is not None
            ), "mrope require mrope_section setting, but we got None from TransformerConfig"
            if self.config.apply_rope_fusion and not self.config.rotary_interleaved:
                try:
                    from megatron.core.fusions.fused_mrope import is_fused_mrope_available

                    self._fused_mrope_available = is_fused_mrope_available()
                except ImportError:
                    self._fused_mrope_available = False
        self.decoder = build_module(
            hybrid_stack_spec,
            self.config,
            pre_process=self.pre_process,
            layer_config_list=layer_config_list,
            pp_layer_offset=layer_offset,
            vp_stage=self.vp_stage,
            post_process=(
                self.mtp_process and not self.post_process
                if uses_split_mtp_heads(config)
                else self.post_process
            ),
            dtype=config.params_dtype,
            pg_collection=self.pg_collection,
            hash_moe_layer_threshold=hash_moe_layer_threshold or None,
            name="decoder",
        )
        if self.config.loop_architecture != "none":
            from megatron.core.transformer.loop.guards import validate_loop_decoder

            # A loop config needs the loop decoder (e.g. loop_hybrid_stack_spec); the loop
            # decoder also reports the output layer and MTP FLOPs.
            validate_loop_decoder(self.config, self.decoder)
            self.decoder.set_loop_head_flops(self.vocab_size, self.mtp_pattern, self.mtp_num_depths)

        # MTP block - uses mtp_block_spec from hybrid_stack_spec.submodules
        if self.mtp_process:
            decoder_submodules = hybrid_stack_spec.submodules
            mtp_block_spec = decoder_submodules.mtp_block_spec
            assert mtp_block_spec is not None, (
                "MTP pattern specified but mtp_block_spec is None in hybrid_stack_spec.submodules. "
                "Ensure hybrid_stack_spec includes mtp_block_spec for MTP support."
            )
            if decoder_submodules.mtp_stack_submodules is not None:
                # Wide decoder specs provide separate ordinary-width layer recipes for MTP.
                mtp_stack_submodules = decoder_submodules.mtp_stack_submodules
            else:
                # Ordinary decoder specs can reuse their own layer recipes for MTP.
                mtp_stack_submodules = decoder_submodules

            self.mtp = MultiTokenPredictionBlock(
                config=self.config,
                spec=mtp_block_spec,
                pg_collection=self.pg_collection,
                vp_stage=self.vp_stage,
                mtp_layer_pattern=self.mtp_pattern,
                mtp_layer_config_list=self.mtp_layer_config_list,
                mtp_num_depths=self.mtp_num_depths,
                hybrid_submodules=mtp_stack_submodules,
                hash_moe_layer_threshold=hash_moe_layer_threshold or None,
                name="mtp",
            )
            if getattr(self.config, "loop_ring_mtp_split_depth", 0):
                from megatron.core.transformer.loop.mtp_replica import MTPPipelineReplica

                self.mtp_pipeline_replica = MTPPipelineReplica(self.mtp, self.pg_collection.pp)
            self._setup_mtp_cuda_graphs()

        # Output. LinearCrossEntropyModule is a ColumnParallelLinear that can also fuse the LM head
        # with the cross-entropy loss (`--cross-entropy-fusion-impl linear`), as in GPTModel.
        if post_process or (self.mtp_process and not uses_split_mtp_heads(config)):
            self.output_layer = LinearCrossEntropyModule(
                config.hidden_size,
                self.vocab_size,
                config=config,
                init_method=(
                    config.embedding_init_method
                    if config.use_mup and not self.share_embeddings_and_output_weights
                    else config.init_method
                ),
                bias=False,
                skip_bias_add=False,
                gather_output=not self.parallel_output,
                skip_weight_param_allocation=self.pre_process
                and self.share_embeddings_and_output_weights,
                tp_group=self.pg_collection.tp,
                output_dtype=self.logit_dtype,
                pg_collection=self.pg_collection,
            )

        if self.pre_process or self.post_process or self.mtp_process:
            self.setup_embeddings_and_output_layer()

        for name, module in self.named_modules():
            if hasattr(module, 'finish_init'):
                quant_config = get_quant_config_or_none(name, self.config.quant_recipe)
                module.finish_init(quant_config)

    def set_input_tensor(self, input_tensor: Tensor) -> None:
        """Sets input tensor to the model.

        See megatron.model.transformer.set_input_tensor()

        Args:
            input_tensor (Tensor): Sets the input tensor for the model.
        """
        # This is usually handled in schedules.py but some inference code still
        # gives us non-lists or None
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]

        assert len(input_tensor) == 1, 'input_tensor should only be length 1 for gpt/bert'
        self.decoder.set_input_tensor(input_tensor[0])

    # Per-call roles. A schedule that runs this built stage in several roles (the loop ring's
    # round views) sets ``self.decoder.call_roles`` (``HybridStackCallRoles``) around a call; the
    # roles can only switch built processing off. The forward path (``embed``, ``head_loss``)
    # reads these; construction, checkpointing and the embedding / output-weight bookkeeping read
    # the built flags, which never change.

    @property
    def call_pre_process(self) -> bool:
        """``pre_process`` of the current call: the embedding."""
        roles = getattr(self.decoder, "call_roles", None)
        return self.pre_process and (roles is None or roles.pre_process)

    @property
    def call_post_process(self) -> bool:
        """``post_process`` of the current call: the output layer and the loss."""
        roles = getattr(self.decoder, "call_roles", None)
        return self.post_process and (roles is None or roles.post_process)

    @property
    def call_mtp_process(self) -> bool:
        """``mtp_process`` of the current call: the MTP block and its loss."""
        roles = getattr(self.decoder, "call_roles", None)
        return self.mtp_process and (roles is None or roles.mtp_process)

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ):
        """``LanguageModule.sharded_state_dict``; with a loop parameter store installed
        (``_loop_store_hook``), built in the store's logical view so every stored weight is
        saved under its own key as row shards of the logical tensor
        (``megatron/core/transformer/loop/param_store_checkpoint.py``)."""
        store = self.__dict__.get("_loop_store_hook")
        if store is None:
            return super().sharded_state_dict(prefix, sharded_offsets, metadata)
        return store.logical_sharded_state_dict(
            self,
            lambda: super(HybridModel, self).sharded_state_dict(prefix, sharded_offsets, metadata),
            prefix=prefix,
        )

    def preprocess_for_fine_grained_offloading(self):
        """Preprocess for fine-grained activation offloading."""
        vp_size = self.config.virtual_pipeline_model_parallel_size
        vp_stage = self.vp_stage
        if getattr(self.config, "loop_schedule", None) == "ring":
            from megatron.core.transformer.loop.guards import fixed_glm_ring
            from megatron.core.transformer.loop.ring_pp import _ring_view_layout

            # The cache records virtual forward order and predicts the reverse
            # virtual backward order. Physical visits 0,1,1,2 must be queued
            # as four different views. Never modify the physical stage owner.
            role = getattr(self.decoder, "call_roles", None)
            lap = getattr(role, "lap", None)
            layout = _ring_view_layout(self.config, self.pg_collection.pp.rank())
            if not (
                fixed_glm_ring(self.config)
                and not getattr(self.config, "loop_ring_shifted_heads", False)
                and type(lap) is int
                and 0 <= lap < len(layout)
                and layout[lap] == (vp_stage, role.round)
            ):
                raise RuntimeError("Ring activation offload requires a matching fixed logical view")
            vp_size, vp_stage = len(layout), lap
        off_interface.init_chunk_handler(
            pp_rank=self.pg_collection.pp.rank(),
            vp_size=vp_size,
            vp_stage=vp_stage,
            min_offloaded_tensor_size=self.config.min_offloaded_tensor_size,
            delta_offload_bytes_across_pp_ranks=self.config.delta_offload_bytes_across_pp_ranks,
            activation_offload_fraction=self.config.activation_offload_fraction,
            max_inflight_offloads=self.config.fine_grained_offloading_max_inflight_offloads,
            buffer_size_gib=self.config.fine_grained_offloading_buffer_size_gib,
        )
        if self.disable_param_offloading:
            for param in self.decoder.parameters():
                off_interface.mark_not_offload(param)
            if self.mtp_process:
                for param in self.mtp.parameters():
                    off_interface.mark_not_offload(param)
            if self.post_process:
                for param in self.output_layer.parameters():
                    off_interface.mark_not_offload(param)
            self.disable_param_offloading = False

    def preprocess_for_paged_stash(self):
        """Preprocess for paged stash."""
        return paged_stash_init_chunk_handler(
            vp_size=self.config.virtual_pipeline_model_parallel_size, vp_stage=self.vp_stage
        )

    def _should_call_local_cudagraph(self, *args, **kwargs):
        """
        Check if we should call the local cudagraph path.
        """
        if (
            InferenceMode.is_active()
            and hasattr(self, 'cudagraph_manager')
            and (
                kwargs.get('inference_context') is not None
                or kwargs.get('inference_params') is not None
            )
            and self.config.inference_cuda_graph_scope == InferenceCudaGraphScope.block
        ):
            if kwargs['inference_context'].is_static_batching():
                using_cuda_graph = kwargs['inference_context'].is_decode_only()
            else:
                using_cuda_graph = kwargs['inference_context'].using_cuda_graph_this_step()

            if using_cuda_graph:
                return True
        return False

    def __call__(self, *args, **kwargs):
        if self._should_call_local_cudagraph(*args, **kwargs):
            return super().__call__(*args, **kwargs)[0]
        return super().__call__(*args, **kwargs)

    def create_mcore_cudagraph_manager(self, config):
        """
        Create the cudagraph manager for the full iteration inference scope
        """
        if config.inference_cuda_graph_scope == InferenceCudaGraphScope.block:
            from megatron.core.transformer.cuda_graphs import CudaGraphManager

            self.cudagraph_manager = CudaGraphManager(config)

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        attention_mask: Tensor,
        decoder_input: Tensor = None,
        labels: Tensor = None,
        inference_context: BaseInferenceContext = None,
        runtime_gather_output: Optional[bool] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        loss_mask: Optional[Tensor] = None,
        mtp_input_mask: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        padding_mask: Optional[Tensor] = None,
        compute_mtp_loss: bool = True,
        cp_batch: ContextParallelBatch | None = None,
        output_processor: Optional[Callable[..., Any]] = None,
        output_processor_context: Optional[Any] = None,
    ) -> Any:
        """Forward function of the Hybrid model. This function passes the input tensors
        through the embedding layer, and then the decoder and finally into the post
        processing layer (optional).

        It either returns the Loss values if labels are given or the final hidden units

        The stages are also callable on their own: in training, ``embed`` -> ``rope_ctx`` ->
        ``self.decoder`` -> ``head_loss`` computes what this forward computes (forward adds the
        offload / paged-stash preprocessing, the inference input wrap and the frozen-backbone
        context around the decoder).

        Args:
            compute_mtp_loss (bool): Whether to compute the non-inference MTP auxiliary
                objective. Disabling it skips the MTP branch while leaving its parameters
                loaded. This does not control speculative decoding. On post-process stages,
                ``labels`` still determine whether the model returns loss or logits.
                Defaults to True.
            cp_batch: Input tensors and packed metadata keyed by CP layout.
            output_processor (Callable, optional): Caller-provided post-decoder hook. When set,
                it receives the decoder output and output-layer/loss helpers, and its return
                value is returned directly. The default output projection, logits/loss
                computation, and inference postprocessing are skipped.
            output_processor_context (Any, optional): Opaque caller-owned context passed to
                ``output_processor`` as ``context``.
        """
        # If decoder_input is provided (not None), then input_ids and position_ids are ignored.
        # Otherwise, apply embedding layer on input_ids and position_ids to get decoder_input.

        if self.config.fine_grained_activation_offloading:
            self.preprocess_for_fine_grained_offloading()

        if self.config.moe_paged_stash:
            self.preprocess_for_paged_stash()

        inference_context = deprecate_inference_params(inference_context, inference_params)

        in_inference_mode = InferenceMode.is_active()
        if uses_split_mtp_heads(self.config) and (
            in_inference_mode or inference_context is not None or not compute_mtp_loss
        ):
            raise ValueError(
                "Rings with separate MTP and heads require a "
                "training or evaluation forward with MTP enabled"
            )
        if self._has_custom_layers and (inference_context is not None or in_inference_mode):
            raise ValueError("Custom hybrid layers do not support inference contexts yet.")

        if in_inference_mode:
            assert runtime_gather_output, "Inference must always gather TP logits"

        # Caller-supplied embeddings also feed the MTP block (the same object: embed() passes a
        # given decoder_input through untouched).
        mtp_decoder_input = decoder_input
        received_mtp = None
        if uses_split_mtp_heads(self.config) and self.call_post_process:
            received_mtp = self._receive_mtp_heads(
                input_ids=input_ids,
                position_ids=position_ids,
                labels=labels,
                loss_mask=loss_mask,
                mtp_input_mask=mtp_input_mask,
                packed_seq_params=packed_seq_params,
                cp_batch=cp_batch,
            )

        decoder_input, decoder_padding_mask, hash_input_ids = self.embed(
            input_ids,
            position_ids,
            decoder_input=decoder_input,
            padding_mask=padding_mask,
            inference_context=inference_context,
        )

        rotary_pos_emb = self.rope_ctx(
            decoder_input,
            position_ids,
            packed_seq_params=packed_seq_params,
            inference_context=inference_context,
        )

        # Wrap decoder_input to allow the decoder (HybridStack) to delete the
        # reference held by this caller function, enabling early garbage collection
        # for inference.
        if in_inference_mode:
            decoder_input = WrappedTensor(decoder_input)

        # The following assert will currently fail when running inference.
        # Commented out for now.
        # TODO (duncan/rwaleffe): (1) confirm that the externally-generated
        #   attention mask is not needed and is ignored by the model in
        #   inference mode, (2) reduce the size of the externally-generated
        #   attention mask to prevent CPU OOM (as we did for training), (3)
        #   force the attention mask passed to the model in inference mode to
        #   be None, so this assert will succeed.
        # assert attention_mask is None, "The attention mask is ignored and should be set to None"

        packed_seq_params_by_layout = (
            cp_batch.packed_seq_params_by_layout if cp_batch is not None else None
        )
        padding_mask_by_layout = None
        if cp_batch is not None:
            padding_mask_by_layout = {}
            for layout, layout_batch in cp_batch.batches_by_layout.items():
                layout_mask = layout_batch.get("padding_mask")
                # Batch views are CP-local, before SP. Each layout can have a
                # different padded length, so shard each mask independently.
                # Keep cp_batch unchanged for consumers that still need CP-only data.
                if layout_mask is not None and self.config.sequence_parallel:
                    layout_mask = (
                        tensor_parallel.scatter_to_sequence_parallel_region(
                            layout_mask.transpose(0, 1).contiguous(), group=self.pg_collection.tp
                        )
                        .transpose(0, 1)
                        .contiguous()
                    )
                padding_mask_by_layout[layout] = layout_mask
        cp_layout_plan = cp_batch.thd_plan if cp_batch is not None else None

        decoder_rotary_pos_emb = (
            None
            if self.hybrid_layer_config_list is not None and self._decoder_uses_mla
            else rotary_pos_emb
        )
        # Run decoder.
        backbone_context = (
            torch.no_grad()
            if self.config.freeze_base_model_for_mtp and self.training
            else nullcontext()
        )
        with backbone_context:
            decoder_output = self.decoder(
                hidden_states=decoder_input,
                attention_mask=attention_mask,
                inference_context=inference_context,
                rotary_pos_emb=decoder_rotary_pos_emb,
                packed_seq_params=packed_seq_params,
                padding_mask=decoder_padding_mask,
                padding_mask_by_layout=padding_mask_by_layout,
                packed_seq_params_by_layout=packed_seq_params_by_layout,
                cp_layout_plan=cp_layout_plan,
                input_ids=hash_input_ids,
            )
        mhc_multistream = None
        attn_res_sources = None
        if isinstance(decoder_output, tuple):
            if self.config.enable_attention_residuals:
                hidden_states, attn_res_sources = decoder_output
            else:
                hidden_states, mhc_multistream = decoder_output
        else:
            hidden_states = decoder_output

        head_context = nullcontext()
        # getattr: upstream unit tests drive forward() with stub configs that predate the loop.
        if getattr(self.config, "loop_architecture", "none") != "none":
            from megatron.core.transformer.experimental_attention_variant.dsa_masking import (
                indexer_loss_padding_mask,
            )

            # As the loop stack's layers: padded rows do not train the MTP layers' indexers
            # (the RSBF CODA item enters the same scope around head_loss).
            head_context = indexer_loss_padding_mask(padding_mask)
        with head_context:
            return self.head_loss(
                hidden_states,
                mhc_multistream,
                attn_res_sources=attn_res_sources,
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=labels,
                loss_mask=loss_mask,
                mtp_input_mask=mtp_input_mask,
                mtp_decoder_input=mtp_decoder_input,
                received_mtp=received_mtp,
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
                cp_batch=cp_batch,
                inference_context=inference_context,
                inference_params=inference_params,
                rotary_pos_emb=rotary_pos_emb,
                runtime_gather_output=runtime_gather_output,
                compute_mtp_loss=compute_mtp_loss,
                output_processor=output_processor,
                output_processor_context=output_processor_context,
                decoder_input=decoder_input,
            )

    def _receive_mtp_heads(
        self,
        *,
        input_ids,
        position_ids,
        labels,
        loss_mask,
        mtp_input_mask,
        packed_seq_params,
        cp_batch,
    ):
        """Unpack the MTP edge. Only the normalized trunk enters the empty loss-stage decoder."""
        packet = self.decoder.input_tensor
        states = 1 + self.config.mtp_num_layers
        split_depth = getattr(self.config, "loop_ring_mtp_split_depth", 0)
        if split_depth:
            width = (
                (1 + split_depth) * self.config.hidden_size
                + self.config.kv_lora_rank
                + self.config.qk_pos_emb_head_dim
            )
            if packet is None or packet.ndim != 3 or packet.size(-1) != width:
                raise ValueError("Invalid repeated-MTP prefix activation on the loss stage")
            trunk = packet[..., : self.config.hidden_size].contiguous()
        else:
            if packet is None or packet.ndim != 3 or packet.size(0) % states:
                raise ValueError(
                    f"Shifted MTP heads require {states} equal sequence-major activations"
                )
            trunk = packet.narrow(0, 0, packet.size(0) // states)
        boundary, attention = mtp_cp_layouts(self.config, cp_batch)
        cp_group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
        if cp_group.size() > 1 and boundary != attention:
            if cp_batch is None:
                raise ValueError("Split MTP with different CP layouts requires cp_batch")
            # The first row group is the live normalized trunk in the MTP layout.
            # Main CE consumes boundary-layout labels. TV and draft CE retain the
            # original packet and use the same attention-layout rows as the producer.
            trunk = convert_cp_layout(
                trunk,
                attention,
                boundary,
                cp_group,
                self.config.sequence_parallel,
                self.tp_group,
                resolve_tp_cp_group(
                    self.pg_collection.tp_cp,
                    packed_seq_params,
                    sequence_parallel=self.config.sequence_parallel,
                    tp_group=self.tp_group,
                ),
                cp_batch.thd_plan,
            )
            batch = cp_batch.get_batch(attention)
            input_ids, position_ids = batch["tokens"], batch["position_ids"]
            labels, loss_mask = batch["labels"], batch["loss_mask"]
            if mtp_input_mask is not None:
                mtp_input_mask = batch["mtp_input_mask"]
            packed_seq_params = cp_batch.get_packed_seq_params(attention)
        self.decoder.set_input_tensor(trunk)
        return packet, MultiTokenPredictionInputs(
            hidden_states=trunk,
            input_ids=input_ids,
            position_ids=position_ids,
            labels=labels,
            loss_mask=loss_mask,
            mtp_input_mask=mtp_input_mask,
            packed_seq_params=packed_seq_params,
            decoder_input=None,
            mhc_multistream=None,
        )

    def embed(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        *,
        decoder_input: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        inference_context: Optional[BaseInferenceContext] = None,
    ) -> tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        """Embed the input tokens for the decoder (the first stage of ``forward``).

        A given ``decoder_input`` is returned untouched (``input_ids`` then only feed hash
        routing). On a non-first pipeline stage (``call_pre_process`` off) the decoder reads its
        input from ``set_input_tensor`` and the returned ``decoder_input`` is None.

        Returns:
            ``(decoder_input, decoder_padding_mask, hash_input_ids)``: the decoder input
            (sequence-parallel scattered when SP is on), the padding mask aligned with it, and
            the token IDs for hash-routed MoE layers (None without hash layers).
        """
        in_inference_mode = InferenceMode.is_active()

        # Decoder embedding. Under sequence parallelism the decoder gets the padding mask scattered
        # along the sequence like its hidden states; the post-process keeps the caller's full-length
        # mask (the MTP rolls it alongside input_ids / position_ids, and MoE layers re-align it to
        # their hidden states themselves).
        decoder_padding_mask = padding_mask
        if decoder_input is not None:
            pass
        elif self.call_pre_process:
            if padding_mask is not None:
                assert padding_mask.shape == input_ids.shape, (
                    f"padding_mask shape {padding_mask.shape} does not match "
                    f"input_ids shape {input_ids.shape}"
                )
            # The loop parameter store binds the embedding around its lookup (only here: a
            # given decoder_input reads no weight).
            hook = getattr(self, "_loop_store_hook", None)
            with nullcontext() if hook is None else hook.visit("embed"):
                decoder_input = self.embedding(input_ids=input_ids, position_ids=position_ids)

            if self.config.sequence_parallel and not self.embedding.scatter_to_sequence_parallel:
                # The embedding skips SP scatter for models whose outer wrapper scatters instead
                # (e.g. VLM LMs); scatter here so a standalone LM forward isn't double-gathered.
                decoder_input = tensor_parallel.scatter_to_sequence_parallel_region(
                    decoder_input, group=self.pg_collection.tp
                )

            # Clear the outputs for padding tokens when using dynamic batching with
            # quantization scales to avoid corrupting amax calculations. Under sequence
            # parallelism, decoder_input holds this rank's shard of the tokens.
            if (
                in_inference_mode
                and inference_context is not None
                and inference_context.is_dynamic_batching()
                and is_using_quantization_scales(self.config)
            ):
                inference_context.zero_padding_tokens(
                    decoder_input,
                    sequence_parallel_rank=(
                        get_pg_rank(self.pg_collection.tp) if self.config.sequence_parallel else 0
                    ),
                )
            if padding_mask is not None and self.config.sequence_parallel:
                decoder_padding_mask = (
                    tensor_parallel.scatter_to_sequence_parallel_region(
                        padding_mask.transpose(0, 1).contiguous(), group=self.pg_collection.tp
                    )
                    .transpose(0, 1)
                    .contiguous()
                )
        else:
            # intermediate stage of pipeline
            # decoder will get hidden_states from encoder.input_tensor
            decoder_input = None

        # Hash routing consumes batch-major token IDs. Under sequence parallelism,
        # shard them with decoder activations so each TP rank hashes its local tokens.
        hash_input_ids = None
        if self.config.moe_num_hash_layers > 0 or self._has_custom_layers:
            hash_input_ids = input_ids
        if (
            self.config.sequence_parallel
            and decoder_input is not None
            and hash_input_ids is not None
            and hash_input_ids.shape[1] != decoder_input.shape[0]
        ):
            hash_input_ids = (
                tensor_parallel.scatter_to_sequence_parallel_region(
                    hash_input_ids.transpose(0, 1).contiguous(), group=self.pg_collection.tp
                )
                .transpose(0, 1)
                .contiguous()
            )

        # TODO: Apply the same later-stage SP mask alignment in GPTModel.
        # Later pipeline stages receive activations through set_input_tensor.
        decoder_reference = decoder_input
        if (
            decoder_padding_mask is not None
            and self.config.sequence_parallel
            and decoder_reference is None
        ):
            decoder_reference = self.decoder.input_tensor
        if (
            decoder_padding_mask is not None
            and self.config.sequence_parallel
            and decoder_reference is not None
            and decoder_padding_mask.shape[1] != decoder_reference.shape[0]
        ):
            decoder_padding_mask = (
                tensor_parallel.scatter_to_sequence_parallel_region(
                    decoder_padding_mask.transpose(0, 1).contiguous(), group=self.pg_collection.tp
                )
                .transpose(0, 1)
                .contiguous()
            )

        return decoder_input, decoder_padding_mask, hash_input_ids

    def rope_ctx(
        self,
        decoder_input: Optional[Tensor],
        position_ids: Optional[Tensor],
        *,
        packed_seq_params: Optional[PackedSeqParams] = None,
        inference_context: Optional[BaseInferenceContext] = None,
    ) -> Optional[Tensor]:
        """Build the model-level rotary embedding passed to the decoder and the MTP block.

        Returns None unless the model owns RoPE: ``rope`` / ``mrope`` without MLA, or ``yarn``
        (built even under MLA). MLA-style attention (including DSv4) applies RoPE internally.
        """
        in_inference_mode = InferenceMode.is_active()

        rotary_pos_emb = None
        # Model-level rotary_pos_emb is only for regular attention. Regular
        # attention uses the default zigzag CP RoPE layout; MLA/CSA/DSv4-style
        # variants must ignore this external RoPE and build/apply RoPE internally.
        if self.position_embedding_type == 'rope' and hasattr(self, 'rotary_pos_emb'):
            rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
                inference_context, self.decoder, decoder_input, self.config, packed_seq_params
            )
            rotary_pos_emb = self.rotary_pos_emb(
                rotary_seq_len,
                packed_seq=packed_seq_params is not None and packed_seq_params.qkv_format == 'thd',
                cp_group=packed_seq_params.cp_group if packed_seq_params is not None else None,
            )
        elif self.position_embedding_type == 'yarn' and hasattr(self, 'rotary_pos_emb'):
            rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
                inference_context, self.decoder, decoder_input, self.config, packed_seq_params
            )
            # YarnRotaryEmbedding.forward returns (emb, mscale); discard mscale here
            rotary_pos_emb, _ = self.rotary_pos_emb(
                rotary_seq_len,
                packed_seq=packed_seq_params is not None and packed_seq_params.qkv_format == 'thd',
                cp_group=packed_seq_params.cp_group if packed_seq_params is not None else None,
            )
        elif self.position_embedding_type == 'mrope' and not self.config.multi_latent_attention:
            if not in_inference_mode or not self.config.flash_decode:
                packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
                in_inference = in_inference_mode or inference_context is not None
                use_raw_mrope_freqs = (
                    self.config.apply_rope_fusion
                    and not self.config.rotary_interleaved
                    and not self.config.fused_single_qkv_rope
                    and not in_inference
                )
                use_fused_mrope = use_raw_mrope_freqs and self._fused_mrope_available
                rotary_pos_emb = self.rotary_pos_emb(
                    position_ids,
                    self.mrope_section,
                    cp_group=packed_seq_params.cp_group if packed_seq_params is not None else None,
                    return_raw_freqs=use_fused_mrope,
                    packed_seq=packed_seq,
                )
            else:
                raise NotImplementedError(
                    "Flash decoding uses precomputed cos and sin for RoPE, not implemented in "
                    "MultimodalRotaryEmbedding yet."
                )

        return rotary_pos_emb

    @_loop_store_visit("head")
    def head_loss(
        self,
        hidden_states: Tensor,
        mhc_multistream: Optional[Tensor],
        *,
        attn_res_sources: Optional[tuple[Tensor, ...]] = None,
        input_ids: Tensor,
        position_ids: Tensor,
        attention_mask: Optional[Tensor],
        labels: Optional[Tensor] = None,
        loss_mask: Optional[Tensor] = None,
        mtp_input_mask: Optional[Tensor] = None,
        mtp_decoder_input: Optional[Tensor] = None,
        received_mtp: Optional[tuple[Tensor, MultiTokenPredictionInputs]] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        padding_mask: Optional[Tensor] = None,
        cp_batch: ContextParallelBatch | None = None,
        inference_context: Optional[BaseInferenceContext] = None,
        inference_params: Optional[BaseInferenceContext] = None,
        rotary_pos_emb: Optional[Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
        compute_mtp_loss: bool = True,
        output_processor: Optional[Callable[..., Any]] = None,
        output_processor_context: Optional[Any] = None,
        decoder_input: Optional[Tensor] = None,
    ) -> Tensor:
        """Run the model head on the decoder output (the last stage of ``forward``).

        Runs the MTP block (fed the pre-contraction mHC streams when given), then the output
        layer and the language-model loss on post-process stages.

        Args:
            hidden_states: Decoder output.
            mhc_multistream: The decoder's pre-contraction mHC streams, or None.
            mtp_decoder_input: Caller-supplied precomputed embeddings for the MTP block, or
                None to embed ``input_ids`` / ``position_ids`` inside MTP.
            padding_mask: The caller's full-length padding mask (not the SP-scattered one).
            inference_params: Deprecated alias of ``inference_context``, forwarded to MTP as
                given.
            Other arguments are those of ``forward``.

        With a loop parameter store the whole head runs inside the store's head visit (the
        output layer, the MTP block and its embedding lookup).

        The MTP block and the output layer run as this call's roles say (``call_mtp_process``,
        ``call_post_process``: the built flags unless a schedule set per-call roles).

        Returns:
            The loss when ``labels`` are given on a post-process stage, the ``[b, s, v]``
            logits without labels, and the hidden states on other stages.
        """
        post_process = self.call_post_process
        mtp_process = self.call_mtp_process
        in_inference_mode = InferenceMode.is_active()
        packed_seq_params_by_layout = (
            cp_batch.packed_seq_params_by_layout if cp_batch is not None else None
        )
        cp_layout_plan = cp_batch.thd_plan if cp_batch is not None else None

        output_weight = None
        if self.share_embeddings_and_output_weights:
            output_weight = self.shared_embedding_or_output_weight()

        # Check if speculative decoding is active. When it is, MTP must be
        # computed *after* verification so that it is conditioned on verified
        # tokens rather than stale speculative tokens from the previous step.
        is_spec_decode = (
            in_inference_mode
            and inference_context is not None
            and inference_context.is_dynamic_batching()
            and inference_context.num_speculative_tokens > 0
        )
        mtp_cp_group = None
        sequence_roll_context = None
        mtp_forward_ran = (
            mtp_process and not (in_inference_mode or is_spec_decode) and compute_mtp_loss
        )
        mtp_hidden_states = hidden_states
        mtp_inputs = None
        if mtp_forward_ran:
            mtp_inputs = self.mtp.prepare_cp_layout(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden_states,
                decoder_input=mtp_decoder_input,
                mhc_multistream=mhc_multistream,
                attn_res_sources=attn_res_sources,
                labels=labels,
                loss_mask=loss_mask,
                padding_mask=padding_mask,
                mtp_input_mask=mtp_input_mask,
                packed_seq_params=packed_seq_params,
                cp_batch=cp_batch,
            )
            if mtp_inputs.decoder_input is None:
                assert mtp_inputs.input_ids is not None and mtp_inputs.position_ids is not None, (
                    "MTP requires both input_ids and position_ids when precomputed "
                    "decoder_input embeddings are not provided."
                )
        elif received_mtp is not None:
            mtp_hidden_states, mtp_inputs = received_mtp

        if mtp_inputs is not None:
            # Prepare only after converting to the MTP layout: prepared rows belong
            # to these token IDs and this packed metadata, not the decoder layout.
            mtp_cp_group = resolve_cp_group(self.pg_collection.cp, mtp_inputs.packed_seq_params)
            sequence_roll_tokens = (
                mtp_inputs.input_ids if mtp_inputs.input_ids is not None else mtp_inputs.labels
            )
            # Build layout-specific metadata once, then prepare every locally owned
            # MTP field for absolute sequence-roll access in one grouped operation.
            sequence_roll_context = prepare_mtp_sequence_roll_context(
                tensor=sequence_roll_tokens,
                cp_group=mtp_cp_group,
                packed_seq_params=mtp_inputs.packed_seq_params,
            )
            roll_padding_mask = mtp_inputs.padding_mask
            if (
                roll_padding_mask is not None
                and self.config.sequence_parallel
                and roll_padding_mask.shape != sequence_roll_tokens.shape
            ):
                roll_padding_mask = tensor_parallel.gather_from_sequence_parallel_region(
                    roll_padding_mask.transpose(0, 1).contiguous(),
                    tensor_parallel_output_grad=False,
                    group=self.tp_group,
                ).transpose(0, 1)
            # Absolute rows cover none of precomputed embeddings, a conditioning mask or
            # the contiguous attention CP layout; their consumers keep the cumulative roll.
            if (
                sequence_roll_context is not None
                and mtp_inputs.decoder_input is None
                and mtp_inputs.mtp_input_mask is None
                and getattr(self.config, "attention_cp_layout", None) != "contiguous"
            ):
                roll_position_ids = mtp_forward_ran and getattr(
                    self.embedding, "add_position_embedding", True
                )
                fields = []
                if mtp_inputs.input_ids is not None and (
                    mtp_forward_ran or mtp_inputs.labels is None
                ):
                    fields.append(MTPSequenceRollField("input_ids", mtp_inputs.input_ids, -1, 0, 0))
                if roll_position_ids and mtp_inputs.position_ids is not None:
                    fields.append(
                        MTPSequenceRollField("position_ids", mtp_inputs.position_ids, -1, 0, 0)
                    )
                if post_process and mtp_inputs.labels is not None:
                    fields.append(MTPSequenceRollField("labels", mtp_inputs.labels, -1, 0, 0))
                if post_process and mtp_inputs.loss_mask is not None:
                    fields.append(MTPSequenceRollField("loss_mask", mtp_inputs.loss_mask, -1, 0, 0))
                if roll_padding_mask is not None:
                    fields.append(
                        MTPSequenceRollField("padding_mask", roll_padding_mask, -1, 0, True)
                    )
                max_offset = self.config.mtp_num_layers + int(
                    post_process and mtp_inputs.labels is None
                )
                sequence_roll_context = sequence_roll_context.prepare_fields(
                    fields, max_offset=max_offset
                )
        if mtp_forward_ran:
            mtp_hidden_states = self.mtp(
                input_ids=mtp_inputs.input_ids,
                position_ids=mtp_inputs.position_ids,
                hidden_states=mtp_inputs.hidden_states,
                **({"prefix_packet": received_mtp[0]} if received_mtp is not None else {}),
                mhc_multistream=mtp_inputs.mhc_multistream,
                attn_res_sources=mtp_inputs.attn_res_sources,
                attention_mask=attention_mask,
                inference_params=inference_params,
                rotary_pos_emb=(
                    None
                    if self.hybrid_layer_config_list is not None and self._mtp_uses_mla
                    else rotary_pos_emb
                ),
                packed_seq_params=mtp_inputs.packed_seq_params,
                sequence_roll_context=sequence_roll_context,
                embedding=self.embedding,
                decoder_input=mtp_inputs.decoder_input,
                padding_mask=mtp_inputs.padding_mask,
                mtp_input_mask=mtp_inputs.mtp_input_mask,
                sequence_roll_padding_mask=roll_padding_mask,
                packed_seq_params_by_layout=packed_seq_params_by_layout,
                cp_layout_plan=cp_layout_plan,
            )

        if not post_process:
            return mtp_hidden_states if mtp_forward_ran else hidden_states

        if self.config.mtp_num_layers is not None and (mtp_process or received_mtp is not None):
            assert self.config.mtp_num_layers > 0
            if is_spec_decode:
                assert inference_context is not None
                if self.config.inference_cuda_graph_scope == InferenceCudaGraphScope.block:
                    # Block-scope CUDA graph mode: copy_() into the
                    # pre-allocated buffer so every graph replay writes to
                    # the same fixed GPU address regardless of batch size.
                    assert inference_context.mtp_decoder_hidden_states is not None
                    inference_context.mtp_decoder_hidden_states[: hidden_states.shape[0]].copy_(
                        hidden_states
                    )
                else:
                    # Non-block scope: direct assignment; the controller will set
                    # this back to None after reading to allow GC.
                    inference_context.mtp_decoder_hidden_states = hidden_states
            elif mtp_inputs is not None:
                # For RL (labels is None), process_mtp_loss derives labels from
                # input_ids to match the SFT label format.
                output_weight = materialize_gtp_output_weight(self.output_layer, output_weight)
                hidden_states = process_mtp_loss(
                    hidden_states=mtp_hidden_states,
                    labels=mtp_inputs.labels,
                    loss_mask=mtp_inputs.loss_mask,
                    output_layer=self.output_layer,
                    output_weight=output_weight,
                    is_training=self.training,
                    compute_language_model_loss=self.compute_language_model_loss,
                    config=self.config,
                    cp_group=mtp_cp_group,
                    tp_group=self.tp_group,
                    dp_cp_group=self.pg_collection.dp_cp,
                    sequence_roll_context=sequence_roll_context,
                    packed_seq_params=mtp_inputs.packed_seq_params,
                    scale_logits_fn=self._scale_logits if self.config.use_mup else None,
                    input_ids=mtp_inputs.input_ids,
                    mtp_input_mask=mtp_inputs.mtp_input_mask,
                    metric_avg_group=(
                        getattr(self.pg_collection, 'dp_cp_gtp_remat', None)
                        or self.pg_collection.dp_cp
                    ),
                    main_hidden_states=hidden_states,
                )
        # Give callers a post-decoder hook before the default output projection and loss path.
        if output_processor is not None:
            return output_processor(
                hidden_states=hidden_states,
                output_layer=self.output_layer,
                output_weight=output_weight,
                labels=labels,
                loss_mask=loss_mask,
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                decoder_input=decoder_input,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
                runtime_gather_output=runtime_gather_output,
                context=output_processor_context,
                compute_language_model_loss=self.compute_language_model_loss,
                scale_logits=self._scale_logits,
                config=self.config,
            )
        sequence_parallel_override = False
        if (
            in_inference_mode
            and inference_context is not None
            and inference_context.config.materialize_only_last_token_logits
        ):
            if inference_context.is_static_batching():
                hidden_states = hidden_states[-1:, :, :]
            else:
                if self.output_layer.sequence_parallel:
                    # Perform the sequence parallel gather here instead of after the output layer
                    # because we need to slice the last token logits from the full view of the
                    # packed logits across all requests.
                    hidden_states = gather_from_sequence_parallel_region(
                        hidden_states, group=self.pg_collection.tp
                    )
                    self.output_layer.sequence_parallel = False
                    sequence_parallel_override = True

                # Reshape [S, B, H] (with B=1) to [1, S, H] for logit extraction,
                # then back to [S', B, H] for the output layer.
                reshaped = hidden_states.squeeze(1).unsqueeze(0)
                hidden_states = inference_context.last_token_logits(reshaped).unsqueeze(1)

        if (
            labels is not None
            and not in_inference_mode
            and self.config.cross_entropy_loss_fusion
            and self.config.cross_entropy_fusion_impl == "linear"
        ):
            # Fused linear + cross-entropy (same branch as GPTModel.forward): the logits are never
            # materialised, so the loss comes straight out of the output layer and muP's output
            # scaling is applied to the layer input instead (the layer has no bias).
            return self.output_layer(
                self._scale_fused_cross_entropy_input(hidden_states),
                weight=output_weight,
                runtime_gather_output=runtime_gather_output,
                output_cross_entropy_loss=True,
                labels=labels,
            )

        # Inference consumes logits in fp32: emit them so when the head can, upcast otherwise.
        emit_fp32 = in_inference_mode and self.lm_head_can_emit_fp32
        logits, _ = self.output_layer(
            hidden_states,
            weight=output_weight,
            runtime_gather_output=runtime_gather_output,
            output_dtype=torch.float32 if emit_fp32 else None,
        )
        # Apply MuP output scaling to logits
        logits = self._scale_logits(logits)
        if in_inference_mode:
            logits = logits.float()
        # Dynamic inference under CUDA graphs: write the logits into the controller's
        # persistent buffer and return a view of it, so no graph pins its own copy.
        logits_buffer = getattr(inference_context, "logits_output_buffer", None)
        if logits_buffer is not None:
            buffer_rows = logits_buffer[0, : logits.shape[0]]
            buffer_rows.copy_(logits.squeeze(1))
            logits = buffer_rows.unsqueeze(1)
        gather_output = (
            self.output_layer.gather_output
            if runtime_gather_output is None
            else runtime_gather_output
        )
        observe_tensor(
            self.output_layer,
            "output_logits",
            "output_logits",
            logits,
            tp_shard_dim=None if gather_output else -1,
            sequence_dim=0,
            batch_dim=1,
        )

        # Restore sequence parallel execution to the output layer if necessary.
        if sequence_parallel_override:
            assert (
                in_inference_mode
                and inference_context.is_dynamic_batching()
                and inference_context.config.materialize_only_last_token_logits
            )
            self.output_layer.sequence_parallel = True

        if labels is None:
            # [s b h] => [b s h]
            return logits.transpose(0, 1).contiguous()

        loss = self.compute_language_model_loss(labels, logits)

        return loss
