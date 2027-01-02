# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import functools
import inspect
import logging
from collections import OrderedDict
from contextlib import nullcontext
from typing import Any, Callable, Dict, Literal, Optional

import torch
from torch import Tensor

from megatron.core import tensor_parallel
from megatron.core.config_logger import has_config_logger_enabled, log_config_to_disk
from megatron.core.context_parallel import ContextParallelBatch
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.extensions.transformer_engine import TELMHeadColumnParallelLinear
from megatron.core.fp8_utils import get_fp8_recipe, is_mxfp8_output_proj_active
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.common.embeddings import YarnRotaryEmbedding
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.models.common.embeddings.rotary_pos_embedding import (
    MultimodalRotaryEmbedding,
    RotaryEmbedding,
)
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.quantization.utils import get_quant_config_or_none
from megatron.core.tensor_observation import is_observing_tensor, observe_tensor
from megatron.core.tensor_parallel import gather_from_sequence_parallel_region
from megatron.core.transformer.chunk_cuda_graph import (
    ChunkCudaGraphPostProcessBlock,
    build_postprocess_block,
)
from megatron.core.transformer.enums import InferenceCudaGraphScope, LayerType, ModelType
from megatron.core.transformer.linear_cross_entropy import LinearCrossEntropyModule
from megatron.core.transformer.module import GraphableMegatronModule
from megatron.core.transformer.moe.paged_stash import paged_stash_init_chunk_handler
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlock,
    mtp_on_this_rank,
    prepare_mtp_sequence_roll_context,
    process_mtp_loss,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import (
    WrappedTensor,
    deprecate_inference_params,
    get_pg_rank,
    is_using_quantization_scales,
    log_single_rank,
)

logger = logging.getLogger(__name__)


def _cross_entropy_mxfp8_grad_format(config: TransformerConfig) -> str:
    """Return the MXFP8 gradient format ('e4m3' or 'e5m2') the MXFP8 LM head expects.

    Read from the recipe the LM head runs under (get_fp8_recipe, with fp8_recipe_attrs applied),
    so the cross entropy writes the gradient in the format the head's own quantization would use.
    """
    from transformer_engine.common.recipe import Format, MXFP8BlockScaling

    if not config.fp8 and getattr(config, "fp4", None):
        # An FP4 model has no FP8 recipe: its MXFP8 LM head runs under its own
        # MXFP8BlockScaling(fp8_format=E4M3) autocast, whose backward expects E4M3 gradients.
        return "e4m3"
    recipe = get_fp8_recipe(config)
    if not isinstance(recipe, MXFP8BlockScaling):
        raise ValueError(
            "cross_entropy_mxfp8_grad requires the LM head to run under an MXFP8 recipe, got "
            f"{type(recipe).__name__}."
        )
    backward_override = getattr(recipe, "backward_override", None)
    if backward_override is not None:
        # TE then runs the LM head backward in high precision, without an MXFP8 gradient.
        raise ValueError(
            "cross_entropy_mxfp8_grad requires an MXFP8 LM head backward, but the recipe sets "
            f"backward_override={backward_override!r}."
        )
    grad_formats = {Format.E4M3: "e4m3", Format.HYBRID: "e5m2"}
    if recipe.fp8_format not in grad_formats:
        raise ValueError(
            "cross_entropy_mxfp8_grad supports the E4M3 and HYBRID FP8 formats, got "
            f"{recipe.fp8_format}."
        )
    return grad_formats[recipe.fp8_format]


class GPTPostProcessBlock(ChunkCudaGraphPostProcessBlock):
    """``GPTModel._postprocess`` (MTP block, LM head, loss) as a chunk CUDA graph callable."""

    def eager_only_reason(self):
        """Also stay eager for the config logger, which dumps the logits of every forward."""
        if has_config_logger_enabled(self.config):
            return "config_logger_dir dumps the inputs and logits of every forward"
        return super().eager_only_reason()

    def forward(
        self,
        hidden_states,
        input_ids=None,
        position_ids=None,
        labels=None,
        loss_mask=None,
        attention_mask=None,
        packed_seq_params=None,
        padding_mask=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        mhc_multistream=None,
    ):
        """Run the owner's training post-process on the (static) graph inputs."""
        owner = self._owner
        return owner._postprocess(
            hidden_states=hidden_states,
            input_ids=input_ids,
            position_ids=position_ids,
            labels=labels,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            mtp_in_postprocess=owner.mtp_process,
            loss_mask=loss_mask,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            packed_seq_params=packed_seq_params,
            mhc_multistream=mhc_multistream,
        )


_MTP_CP_LAYOUT_MISMATCH_ERROR = (
    "GPTModel MTP requires its residual layout to match attention_cp_layout; "
    "use HybridModel for MTP across different CP layouts"
)


def _has_prebuilt_thd_cp_route(packed_seq_params) -> bool:
    """Return whether the producer prebuilt a THD CP route instead of CPLayoutViews."""
    return (
        packed_seq_params is not None
        and packed_seq_params.qkv_format == "thd"
        and getattr(packed_seq_params, "cp_layout_views", None) is None
        and getattr(packed_seq_params, "cp_partition_route", None) is not None
    )


def _packed_seq_local_cp_size(packed_seq_params, default_cp_size: int) -> int:
    """Return the CP size this microbatch is partitioned over.

    Dynamic CP names it per microbatch in ``local_cp_size``; a fixed-CP THD batch carries its
    CP group. Without either, the model's configured CP size applies.
    """
    if packed_seq_params is not None:
        local_cp_size = getattr(packed_seq_params, "local_cp_size", None)
        if local_cp_size is not None:
            return local_cp_size
        cp_group = getattr(packed_seq_params, "cp_group", None)
        if cp_group is not None:
            return cp_group.size()
    return default_cp_size


class GPTModel(LanguageModule, GraphableMegatronModule):
    """GPT Transformer language model.

    Args:
        config (TransformerConfig):
            Transformer config
        transformer_layer_spec (ModuleSpec):
            Specifies module to use for transformer layers
        vocab_size (int):
            Vocabulary size
        max_sequence_length (int):
            maximum size of sequence. This is used for positional embedding
        pre_process (bool, optional):
            Include embedding layer (used with pipeline parallelism). Defaults to True.
        post_process (bool, optional):
            Include an output layer (used with pipeline parallelism). Defaults to True.
        fp16_lm_cross_entropy (bool, optional):
            Defaults to False.
        logit_dtype (torch.dtype, optional):
            Dtype for the output-layer GEMM result. Defaults to None, which uses
            the hidden-state dtype.
        parallel_output (bool, optional):
            Do not gather the outputs, keep them split across tensor
            parallel ranks. Defaults to True.
        share_embeddings_and_output_weights (bool, optional):
            When True, input embeddings and output logit weights are shared. Defaults to False.
        position_embedding_type (Literal[learned_absolute,rope], optional):
            Position embedding type.. Defaults to 'learned_absolute'.
        rotary_percent (float, optional):
            Percent of rotary dimension to use for rotary position embeddings.
            Ignored unless position_embedding_type is 'rope'. Defaults to 1.0.
        rotary_base (int, optional):
            Base period for rotary position embeddings. Ignored unless
            position_embedding_type is 'rope'.
            Defaults to 10000.
        rope_scaling (bool, optional): Toggle RoPE scaling.
        rope_scaling_factor (float): RoPE scaling factor. Default 8.
        scatter_embedding_sequence_parallel (bool, optional):
            Whether embeddings should be scattered across sequence parallel
            region or not. Defaults to True.
        seq_len_interpolation_factor (Optional[float], optional):
            scale of linearly interpolating RoPE for longer sequences.
            The value must be a float larger than 1.0. Defaults to None.
        pg_collection (ProcessGroupCollection): Model communication process groups
    """

    def __init__(
        self,
        config: TransformerConfig,
        transformer_layer_spec: ModuleSpec,
        vocab_size: int,
        max_sequence_length: int,
        pre_process: bool = True,
        post_process: bool = True,
        fp16_lm_cross_entropy: bool = False,
        logit_dtype: Optional[torch.dtype] = None,
        parallel_output: bool = True,
        share_embeddings_and_output_weights: bool = False,
        position_embedding_type: Literal[
            'learned_absolute', 'rope', 'mrope', 'yarn', 'none'
        ] = 'learned_absolute',
        rotary_percent: float = 1.0,
        rotary_base: int = 10000,
        rope_scaling: bool = False,
        rope_scaling_factor: float = 8.0,
        scatter_embedding_sequence_parallel: bool = True,
        seq_len_interpolation_factor: Optional[float] = None,
        mtp_block_spec: Optional[ModuleSpec] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        vp_stage: Optional[int] = None,
    ) -> None:
        log_single_rank(
            logger,
            logging.WARNING,
            "GPTModel IS DEPRECATED. GPTModel is only accepting critical bug fixes, no new "
            "features. Please reference the migration guide "
            "`docs/user-guide/hybrid-model-migration.md` for details on how to use `HybridModel`",
        )
        layout = config.pipeline_model_parallel_layout
        if (
            config.enable_hyper_connections
            and config.mtp_num_layers
            and config.pipeline_model_parallel_size > 1
            and layout is not None
        ):
            for stage in layout.layout:
                for chunk in stage:
                    if LayerType.mtp in chunk and LayerType.decoder not in chunk:
                        raise ValueError(
                            "GPT mHC with pipeline parallelism requires MTP and the final "
                            "decoder layer in the same pipeline chunk; standalone MTP chunks "
                            "do not carry both contracted and multistream decoder outputs."
                        )
        mtp_cp_layout_mismatch = bool(
            config.mtp_num_layers
            and (config.context_parallel_size > 1 or config.dynamic_context_parallel)
            and config.global_cp_layout != config.attention_cp_layout
        )
        # Main's guard (#9599). Dev's producer-prebuilt THD partition routes convert inside
        # attention/GDN/KDA when linear_cp_layout is implicit, so only those batches may reach MTP
        # with mismatched layouts; _postprocess rejects every other batch.
        if mtp_cp_layout_mismatch and getattr(config, "_linear_cp_layout_explicit", True):
            raise ValueError(_MTP_CP_LAYOUT_MISMATCH_ERROR)
        if config.rmsnorm_impl != "te":
            raise ValueError("rmsnorm_impl='liger' is supported only by HybridModel.")
        if config.context_parallel_size > 1 and config.attention_cp_layout == "contiguous":
            raise ValueError("GPTModel does not support contiguous attention CP.")
        super().__init__(config=config, pg_collection=pg_collection)
        self._mtp_requires_prebuilt_thd_route = mtp_cp_layout_mismatch
        # MTP depth is model-wide; non-MTP pipeline stages still freeze their backbone.
        if self.config.mtp_kl_loss_weight > 0 and (
            self.config.mtp_num_layers is None or self.config.mtp_num_layers <= 0
        ):
            raise ValueError("MTP KL loss requires positive mtp_num_layers")
        if self.config.freeze_base_model_for_mtp and (
            self.config.mtp_num_layers is None or self.config.mtp_num_layers < 1
        ):
            raise ValueError("freeze_base_model_for_mtp requires mtp_num_layers >= 1.")
        if self.config.mtp_hsm and (
            self.config.mtp_num_layers is None or self.config.mtp_num_layers < 2
        ):
            raise ValueError("mtp_hsm=True requires mtp_num_layers >= 2.")
        if self.config.mtp_hybrid_override_pattern is not None:
            raise ValueError(
                "mtp_hybrid_override_pattern is not supported by GPTModel. "
                "For GPT models, define MTP layers through mtp_block_spec."
            )
        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        self.transformer_layer_spec: ModuleSpec = transformer_layer_spec
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.pre_process = pre_process
        self.post_process = post_process
        self.fp16_lm_cross_entropy = fp16_lm_cross_entropy
        self.logit_dtype = logit_dtype
        self.parallel_output = parallel_output
        self.share_embeddings_and_output_weights = share_embeddings_and_output_weights
        self.vp_stage = vp_stage
        self.disable_param_offloading = True

        if hasattr(self.config, 'position_embedding_type'):
            self.position_embedding_type = self.config.position_embedding_type
        else:
            self.position_embedding_type = position_embedding_type

        # megatron core pipelining currently depends on model type
        # TODO: remove this dependency ?
        self.model_type = ModelType.encoder_or_decoder

        # These 4 attributes are needed for TensorRT-LLM export.
        self.max_position_embeddings = max_sequence_length
        self.rotary_percent = rotary_percent

        if hasattr(self.config, 'rotary_base'):
            self.rotary_base = self.config.rotary_base
        else:
            self.rotary_base = rotary_base
        self.rotary_scaling = rope_scaling
        self.mtp_block_spec = mtp_block_spec
        self.mtp_process = mtp_block_spec is not None and mtp_on_this_rank(
            layout=self.config.pipeline_model_parallel_layout,
            mtp_num_layers=self.config.mtp_num_layers,
            ignore_virtual=False,
            vp_stage=vp_stage,
            pp_group=self.pg_collection.pp,
            vp_size=self.config.virtual_pipeline_model_parallel_size,
        )
        self._fused_mrope_available = False

        self.fuse_linear_cross_entropy = (
            self.config.cross_entropy_loss_fusion
            and self.config.cross_entropy_fusion_impl == "linear"
        )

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

        if self.position_embedding_type == 'rope' and not self.config.multi_latent_attention:
            self.rotary_pos_emb = RotaryEmbedding(
                kv_channels=self.config.kv_channels,
                rotary_percent=rotary_percent,
                rotary_interleaved=self.config.rotary_interleaved,
                seq_len_interpolation_factor=seq_len_interpolation_factor,
                rotary_base=rotary_base,
                rope_scaling=rope_scaling,
                rope_scaling_factor=rope_scaling_factor,
                use_cpu_initialization=self.config.use_cpu_initialization,
                cp_group=self.pg_collection.cp,
            )

        elif self.position_embedding_type == 'yarn' and not self.config.multi_latent_attention:
            self.rotary_pos_emb = YarnRotaryEmbedding(
                kv_channels=self.config.kv_channels,
                rotary_percent=rotary_percent,
                rotary_interleaved=self.config.rotary_interleaved,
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
                cp_group=self.cp_group,
            )
        elif self.position_embedding_type == 'mrope' and not self.config.multi_latent_attention:
            self.rotary_pos_emb = MultimodalRotaryEmbedding(
                kv_channels=self.config.kv_channels,
                rotary_percent=rotary_percent,
                rotary_interleaved=self.config.rotary_interleaved,
                seq_len_interpolation_factor=seq_len_interpolation_factor,
                rotary_base=rotary_base,
                cp_group=self.cp_group,
                interleaved_mrope=self.config.mrope_interleaved,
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

        # Cache for RoPE tensors which do not change between iterations.
        self.rotary_pos_emb_cache = {}

        # Transformer.
        self.decoder = TransformerBlock(
            config=self.config,
            spec=transformer_layer_spec,
            pre_process=self.pre_process,
            post_process=self.post_process,
            pg_collection=self.pg_collection,
            vp_stage=vp_stage,
            name="decoder" if self.config.quant_recipe is not None else None,
        )
        if hasattr(self, 'cudagraph_manager') and hasattr(self.decoder, 'cudagraph_manager'):
            del self.decoder.cudagraph_manager

        if self.mtp_process:
            self.mtp = MultiTokenPredictionBlock(
                config=self.config,
                spec=self.mtp_block_spec,
                vp_stage=vp_stage,
                pg_collection=self.pg_collection,
                name="mtp",
            )

            self._setup_mtp_cuda_graphs()

        # Output
        if self.post_process:

            if self.config.defer_embedding_wgrad_compute:
                # The embedding activation buffer preserves a reference to the input activations
                # of the final embedding projection layer GEMM. It will hold the activations for
                # all the micro-batches of a global batch for the last pipeline stage. Once we are
                # done with all the back props for all the microbatches for the last pipeline stage,
                # it will be in the pipeline flush stage. During this pipeline flush we use the
                # input activations stored in embedding activation buffer and gradient outputs
                # stored in gradient buffer to calculate the weight gradients for the embedding
                # final linear layer.
                self.embedding_activation_buffer = []
                self.grad_output_buffer = []
            else:
                self.embedding_activation_buffer = None
                self.grad_output_buffer = None

            output_layer_cls = (
                TELMHeadColumnParallelLinear
                if is_mxfp8_output_proj_active(config)
                else LinearCrossEntropyModule
            )
            self.output_layer = output_layer_cls(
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
                embedding_activation_buffer=self.embedding_activation_buffer,
                grad_output_buffer=self.grad_output_buffer,
                tp_group=self.pg_collection.tp,
                pg_collection=self.pg_collection,
                output_dtype=self.logit_dtype,
            )
            if config.cross_entropy_mxfp8_grad and isinstance(
                self.output_layer, TELMHeadColumnParallelLinear
            ):
                # The cross entropy returns the gradient of the logits in MXFP8, in the format
                # the LM head's recipe uses for gradients, and the MXFP8 LM head uses it without
                # quantizing. The MTP heads share this output layer and loss, so they get it too.
                grad_fp8_format = _cross_entropy_mxfp8_grad_format(config)
                if (
                    "grad_fp8_format"
                    not in inspect.signature(self.vocab_parallel_cross_entropy).parameters
                ):
                    raise ValueError(
                        "cross_entropy_mxfp8_grad needs Transformer Engine's fused cross "
                        "entropy, but the backend selected a cross entropy without an MXFP8 "
                        "gradient."
                    )
                self.vocab_parallel_cross_entropy = functools.partial(
                    self.vocab_parallel_cross_entropy, grad_fp8_format=grad_fp8_format
                )
            if self.mtp_process and hasattr(self.output_layer, 'is_first_microbatch'):
                # The LM head also projects every MTP depth: several calls per microbatch add
                # into the same main_grad. Transformer Engine writes over main_grad when it is
                # told the microbatch is the first one, so one of those calls would erase what
                # the others added.
                self.output_layer.is_repeated_layer = True

        if self.pre_process or self.post_process or self.mtp_process:
            self.setup_embeddings_and_output_layer()

        if has_config_logger_enabled(self.config):
            log_config_to_disk(
                self.config, self.state_dict(), prefix=f'{type(self).__name__}_init_ckpt'
            )
        for name, module in self.named_modules():
            if hasattr(module, 'finish_init'):
                quant_config = get_quant_config_or_none(name, self.config.quant_recipe)
                module.finish_init(quant_config)

        # Chunk CUDA graphs of packed-sequence (THD) runs also capture the post-process of the
        # last pipeline stage.
        self.postprocess_block = build_postprocess_block(self, GPTPostProcessBlock)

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

    def _preprocess(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        decoder_input: Tensor = None,
        inference_context: BaseInferenceContext = None,
        packed_seq_params: PackedSeqParams = None,
        padding_mask: Optional[Tensor] = None,
    ):
        """Preprocesses inputs for the transformer decoder.

        Applies embeddings to input tokens, or uses `decoder_input` from a previous
        pipeline stage. Also sets up rotary positional embeddings.
        """

        # If decoder_input is provided (not None), then input_ids and position_ids are ignored.
        # Otherwise, apply embedding layer on input_ids and position_ids to get decoder_input.

        in_inference_mode = InferenceMode.is_active()

        # Decoder embedding.
        if decoder_input is not None:
            pass
        elif self.pre_process:
            if padding_mask is not None:
                assert padding_mask.shape == input_ids.shape, (
                    f"padding_mask shape {padding_mask.shape} does not match "
                    f"input_ids shape {input_ids.shape}"
                )
            decoder_input = self.embedding(input_ids=input_ids, position_ids=position_ids)
            if self.config.sequence_parallel and not self.embedding.scatter_to_sequence_parallel:
                # The embedding skips SP scatter for models whose outer wrapper scatters instead
                # (e.g. VLM LMs); scatter here so a standalone LM forward isn't double-gathered.
                decoder_input = tensor_parallel.scatter_to_sequence_parallel_region(
                    decoder_input, group=self.pg_collection.tp
                )
            if padding_mask is not None and self.config.sequence_parallel:
                padding_mask = (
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

        # Rotary positional embeddings (embedding is None for PP intermediate devices)
        rotary_pos_emb = None
        rotary_pos_cos = None
        rotary_pos_sin = None
        # this is used to store combined cos/sin embeddings, exclusively for flash infer rope
        rotary_pos_cos_sin = None
        # Model-level rotary_pos_emb is only for regular attention. Regular
        # attention uses the default zigzag CP RoPE layout; MLA/CSA/DSv4-style
        # variants must ignore this external RoPE and build/apply RoPE internally.

        if self.position_embedding_type == 'rope' and not self.config.multi_latent_attention:
            use_flash_infer_fused_rope = (
                hasattr(inference_context, 'use_flashinfer_fused_rope')
                and inference_context.use_flashinfer_fused_rope
            )
            if (
                in_inference_mode
                and inference_context is not None
                and (self.config.flash_decode or use_flash_infer_fused_rope)
            ):
                assert (
                    not self.config.flash_decode
                ) or inference_context.is_static_batching(), (
                    "Flash decode is only applicable to static batching."
                )
                # Flash decoding uses precomputed cos and sin for RoPE
                if self.config.flash_decode:
                    rotary_pos_cos, rotary_pos_sin = self.rotary_pos_emb_cache.setdefault(
                        inference_context.max_sequence_length_for_model,
                        self.rotary_pos_emb.get_cos_sin(
                            inference_context.max_sequence_length_for_model
                        ),
                    )
                elif use_flash_infer_fused_rope:
                    assert not self.mtp_process, "MTP not tested with flashinfer_fused_rope"
                    rotary_pos_cos_sin = self.rotary_pos_emb_cache.setdefault(
                        inference_context.max_sequence_length_for_model,
                        torch.cat(
                            self.rotary_pos_emb.get_cos_sin(
                                inference_context.max_sequence_length_for_model
                            ),
                            -1,
                        ),
                    )
            else:
                rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
                    inference_context, self.decoder, decoder_input, self.config, packed_seq_params
                )
                rotary_pos_emb = self.rotary_pos_emb(
                    rotary_seq_len,
                    packed_seq=packed_seq_params is not None
                    and packed_seq_params.qkv_format == 'thd',
                    cp_group=packed_seq_params.cp_group if packed_seq_params is not None else None,
                )
        elif self.position_embedding_type == 'yarn' and not self.config.multi_latent_attention:
            if not InferenceMode.is_active() or not self.config.flash_decode:
                rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
                    inference_context, self.decoder, decoder_input, self.config, packed_seq_params
                )
                rotary_pos_emb, _ = self.rotary_pos_emb(
                    rotary_seq_len,
                    packed_seq=packed_seq_params is not None
                    and packed_seq_params.qkv_format == 'thd',
                    cp_group=packed_seq_params.cp_group if packed_seq_params is not None else None,
                )
            else:
                raise NotImplementedError(
                    "Flash decoding uses precomputed cos and sin for RoPE, not implemented in "
                    "YarnRotaryEmbedding yet."
                )
        elif self.position_embedding_type == 'mrope' and not self.config.multi_latent_attention:
            if not InferenceMode.is_active() or not self.config.flash_decode:
                packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
                # Inference indexes rotary_pos_emb as seq-major materialized embeddings.
                # Raw mRoPE freqs are axis-major and are only safe for the normal decoder path,
                # and fused_single_qkv_rope consumes the materialized embeddings instead. A
                # provided inference_context counts as inference even when the global
                # InferenceMode flag is not active.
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
                # Flash decoding uses precomputed cos and sin for RoPE
                raise NotImplementedError(
                    "Flash decoding uses precomputed cos and sin for RoPE, not implemented in "
                    "MultimodalRotaryEmbedding yet."
                )

        if (
            in_inference_mode
            and inference_context is not None
            and (self.config.cuda_graph_impl == "local" or self.config.flash_decode)
            and inference_context.is_static_batching()
        ):
            current_batch_size = input_ids.shape[0]
            sequence_len_offset = torch.tensor(
                [inference_context.sequence_len_offset] * current_batch_size,
                dtype=torch.int32,
                device=torch.cuda.current_device(),
            )
        else:
            sequence_len_offset = None

        if in_inference_mode:
            # Clear the outputs for padding tokens when using dynamic batching with
            # quantization scales to avoid corrupting amax calculations. Under sequence
            # parallelism, decoder_input holds this rank's shard of the tokens.
            if (
                decoder_input is not None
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

            # Wrap decoder_input to allow the decoder (TransformerBlock) to delete the
            # reference held by this caller function, enabling early garbage collection for
            # inference. Skip wrapping if decoder_input is logged after decoder completion.
            if not has_config_logger_enabled(self.config):
                decoder_input = WrappedTensor(decoder_input)

        preproc_output = (
            decoder_input,
            rotary_pos_emb,
            rotary_pos_cos,
            rotary_pos_sin,
            sequence_len_offset,
            padding_mask,
        )
        if rotary_pos_cos_sin is not None:
            # only in the case of flashinfer fused rope will we
            # return this extra tensor
            # this is for backwards compatibility with
            # legacy unit tests, which break if you
            # return a 7 tuple instead of 6.
            preproc_output += (rotary_pos_cos_sin,)

        return preproc_output

    def preprocess_for_fine_grained_offloading(self):
        """Preprocess for fine-grained activation offloading."""
        off_interface.init_chunk_handler(
            pp_rank=self.pg_collection.pp.rank(),
            vp_size=self.config.virtual_pipeline_model_parallel_size,
            vp_stage=self.vp_stage,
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
        packed_seq_params: PackedSeqParams = None,
        extra_block_kwargs: dict = None,
        runtime_gather_output: Optional[bool] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        loss_mask: Optional[Tensor] = None,
        mtp_input_mask: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        output_processor: Optional[Callable[..., Any]] = None,
        output_processor_context: Optional[Any] = None,
        cp_batch: Optional[ContextParallelBatch] = None,
    ) -> Any:
        """Forward function of the GPT Model This function passes the input tensors
        through the embedding layer, and then the decoder and finally into the post
        processing layer (optional).

        It either returns the Loss values if labels are given  or the final hidden units

        Args:
            runtime_gather_output (bool): Gather output at runtime. Default None means
                `parallel_output` arg in the constructor will be used.
            padding_mask (Tensor, optional): Padding mask for MoE routing.
                Shape [bsz, seq_length]. True = padding (exclude), False = valid (include).
                Only used for MoE layers to exclude padding tokens from routing computations.
            output_processor (Callable, optional): Custom postprocess hook that receives
                decoder hidden states and output-layer helpers, then returns the model output.
            output_processor_context (Any, optional): User-defined context object forwarded to
                `output_processor`.
            cp_batch (ContextParallelBatch, optional): Producer-owned layout views, as passed
                by MIMO. Input tensors must already use this batch's boundary layout.
        """
        if cp_batch is not None:
            if cp_batch.boundary_layout != self.config.global_cp_layout:
                raise ValueError("CP batch boundary must match global_cp_layout")
            cp_batch.prepare_module_layouts()
            packed_seq_params = cp_batch.get_packed_seq_params()
        if self.config.fine_grained_activation_offloading:
            self.preprocess_for_fine_grained_offloading()

        if self.config.moe_paged_stash:
            self.preprocess_for_paged_stash()

        inference_context = deprecate_inference_params(inference_context, inference_params)

        preproc_output = self._preprocess(
            input_ids=input_ids,
            position_ids=position_ids,
            decoder_input=decoder_input,
            inference_context=inference_context,
            packed_seq_params=packed_seq_params,
            padding_mask=padding_mask,
        )

        # Under sequence parallelism the pre-process scatters the padding mask along the sequence
        # for the decoder (whose hidden states are scattered). The post-process keeps the caller's
        # full-length mask: the MTP rolls it alongside input_ids / position_ids, and its MoE
        # layers re-align it to their hidden states themselves.
        (
            decoder_input,
            rotary_pos_emb,
            rotary_pos_cos,
            rotary_pos_sin,
            sequence_len_offset,
            decoder_padding_mask,
        ) = preproc_output[:6]

        rotary_pos_cos_sin = preproc_output[6] if len(preproc_output) == 7 else None

        # Pass input_ids to decoder for hash-based MoE routing
        decoder_extra_block_kwargs = dict(extra_block_kwargs or {})
        if self.config.moe_n_hash_layers > 0 and input_ids is not None:
            decoder_extra_block_kwargs['input_ids'] = input_ids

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
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                padding_mask=decoder_padding_mask,
                **decoder_extra_block_kwargs,
            )

        # Chunk-wise CUDA graphs with fine-grained offloading: the eager warm-up marks on the
        # microbatch's offload template where the decoder's groups end and where the forward's
        # groups end (a backward-time recompute appends its groups after that), so each captured
        # callable's keep-last policy covers its own range only. No-ops once the capture starts.
        mark_offload_group_ends = (
            getattr(self.config, "cuda_graph_impl", "none") == "chunk_wise"
            and getattr(self.config, "fine_grained_activation_offloading", False)
            and self.training
        )
        if mark_offload_group_ends:
            off_interface.mark_decoder_groups_end()

        # When mHC + MTP, the decoder returns (contracted, multi-stream); when
        # AttnRes + MTP, it returns (aggregated, depth-source tuple). MTP needs
        # the extra stream; lm_head needs the first element. mHC and AttnRes are
        # mutually exclusive, so the config disambiguates the second slot.
        mhc_multistream = None
        attn_res_sources = None
        if isinstance(decoder_output, tuple):
            if self.config.enable_attention_residuals:
                hidden_states, attn_res_sources = decoder_output
            else:
                # With mHC + MTP, preserve the pre-contraction streams for MTP on
                # the final decoder stage, including pipeline-parallel models.
                hidden_states, mhc_multistream = decoder_output
        else:
            hidden_states = decoder_output

        postprocess_block = getattr(self, 'postprocess_block', None)
        if (
            postprocess_block is not None
            and self.training
            and labels is not None
            and output_processor is None
            and not InferenceMode.is_active()
            # The captured post-process takes the tensors below only; a call that conditions
            # the MTP, the MTP layers or the LM head on anything else runs the eager one.
            and mtp_input_mask is None
            and runtime_gather_output is None
            and not extra_block_kwargs
            and sequence_len_offset is None
            # The config logger dumps decoder_input, which the block does not take.
            and not has_config_logger_enabled(self.config)
            # A graph cannot be replayed without a tensor it was captured with.
            and postprocess_block.receives_every_captured_input(
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params,
                input_ids=input_ids,
                position_ids=position_ids,
                padding_mask=padding_mask,
            )
        ):
            # Captured into / replayed from the chunk CUDA graphs.
            output = postprocess_block(
                hidden_states,
                input_ids=input_ids,
                position_ids=position_ids,
                labels=labels,
                loss_mask=loss_mask,
                attention_mask=attention_mask,
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                mhc_multistream=mhc_multistream,
            )
            if mark_offload_group_ends:
                off_interface.mark_forward_groups_end()
            return output

        if (
            self.post_process
            and self.training
            and getattr(self.config, "cuda_graph_impl", "none") == "chunk_wise"
            and getattr(self.config, "defer_embedding_wgrad_compute", False)
        ):
            # The eager LM head keeps its input of every microbatch until the schedule computes
            # the deferred weight gradient at the end of the step. A replayed decoder block
            # returns a static output buffer of its graph, which Transformer Engine lends to
            # later graphs once the block's backward has run: give the LM head its own tensor.
            # Only the stage that owns the LM head keeps anything.
            hidden_states = hidden_states.clone()

        output = self._postprocess(
            hidden_states=hidden_states,
            input_ids=input_ids,
            position_ids=position_ids,
            labels=labels,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            mtp_in_postprocess=self.mtp_process,
            loss_mask=loss_mask,
            mtp_input_mask=mtp_input_mask,
            decoder_input=decoder_input,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            inference_params=inference_params,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            runtime_gather_output=runtime_gather_output,
            extra_block_kwargs=extra_block_kwargs,
            inference_context=inference_context,
            mhc_multistream=mhc_multistream,
            attn_res_sources=attn_res_sources,
            output_processor=output_processor,
            output_processor_context=output_processor_context,
        )
        if mark_offload_group_ends:
            off_interface.mark_forward_groups_end()
        return output

    def _postprocess(
        self,
        hidden_states,
        input_ids,
        position_ids,
        labels,
        rotary_pos_emb,
        rotary_pos_cos,
        rotary_pos_sin,
        mtp_in_postprocess=None,
        loss_mask=None,
        mtp_input_mask=None,
        decoder_input=None,
        attention_mask=None,
        padding_mask=None,
        inference_params=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        runtime_gather_output=None,
        extra_block_kwargs=None,
        inference_context=None,
        mhc_multistream=None,
        attn_res_sources=None,
        output_processor=None,
        output_processor_context=None,
    ):
        """Postprocesses decoder hidden states to generate logits or compute loss.

        Applies Multi-Token Prediction if enabled, generates output logits through
        the output layer, and computes language model loss when labels are provided.
        """
        in_inference_mode = InferenceMode.is_active()
        if in_inference_mode:
            assert runtime_gather_output, "Inference must always gather TP logits"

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
        if (
            self.config.mtp_num_layers
            and (mtp_in_postprocess or self.post_process)
            and not (in_inference_mode or is_spec_decode)
        ):
            mtp_cp_group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
            # Build layout-specific metadata once, then fetch every locally owned
            # MTP field's compact successor rows in one grouped operation. The extra
            # row covers RL's initial label derivation before the per-layer rolls.
            sequence_roll_tokens = input_ids if input_ids is not None else labels
            sequence_roll_context = prepare_mtp_sequence_roll_context(
                tensor=sequence_roll_tokens,
                cp_group=mtp_cp_group,
                packed_seq_params=packed_seq_params,
            )
            if sequence_roll_context is not None:
                roll_position_ids = mtp_in_postprocess and getattr(
                    self.embedding, "add_position_embedding", True
                )
                roll_padding_mask = padding_mask if mtp_in_postprocess else None
                if (
                    roll_padding_mask is not None
                    and self.config.sequence_parallel
                    and roll_padding_mask.shape != sequence_roll_tokens.shape
                ):
                    roll_padding_mask = tensor_parallel.gather_from_sequence_parallel_region(
                        roll_padding_mask.transpose(0, 1).contiguous(),
                        tensor_parallel_output_grad=False,
                        group=self.pg_collection.tp,
                    ).transpose(0, 1)
                sequence_roll_context = sequence_roll_context.prefetch_halos(
                    width=self.config.mtp_num_layers + 1,
                    input_ids=(
                        input_ids
                        if mtp_in_postprocess or (self.post_process and labels is None)
                        else None
                    ),
                    position_ids=position_ids if roll_position_ids else None,
                    labels=labels if self.post_process else None,
                    loss_mask=loss_mask if self.post_process else None,
                    padding_mask=roll_padding_mask,
                    mtp_input_mask=mtp_input_mask if mtp_in_postprocess else None,
                )

        # logits and loss
        output_weight = None
        if self.share_embeddings_and_output_weights:
            output_weight = self.shared_embedding_or_output_weight()

        if mtp_in_postprocess and not (in_inference_mode or is_spec_decode):
            # A microbatch on a single CP rank (dynamic CP local_cp_size 1) has no CP layout,
            # so the producer builds no route for it and its residual cannot mismatch.
            if (
                self._mtp_requires_prebuilt_thd_route
                and _packed_seq_local_cp_size(packed_seq_params, self.config.context_parallel_size)
                > 1
                and not _has_prebuilt_thd_cp_route(packed_seq_params)
            ):
                raise ValueError(_MTP_CP_LAYOUT_MISMATCH_ERROR)
            hidden_states = self.mtp(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden_states,
                mhc_multistream=mhc_multistream,
                attn_res_sources=attn_res_sources,
                attention_mask=attention_mask,
                inference_params=None,  # MTP layers don't use KV cache
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                packed_seq_params=packed_seq_params,
                sequence_roll_context=sequence_roll_context,
                sequence_len_offset=sequence_len_offset,
                padding_mask=padding_mask,
                embedding=self.embedding,
                mtp_input_mask=mtp_input_mask,
                **(extra_block_kwargs or {}),
            )

        if not self.post_process:
            return hidden_states

        if self.config.mtp_num_layers:
            assert self.config.mtp_num_layers > 0
            if is_spec_decode:
                # Cache decoder hidden states for serial MTP computation
                # after speculative token verification.
                assert inference_context is not None
                if self.config.inference_cuda_graph_scope == InferenceCudaGraphScope.block:
                    assert inference_context.mtp_decoder_hidden_states is not None
                    inference_context.mtp_decoder_hidden_states[: hidden_states.shape[0]].copy_(
                        hidden_states
                    )
                else:
                    inference_context.mtp_decoder_hidden_states = hidden_states
            elif not in_inference_mode:
                # In training/eval, use the utility function for processing MTP loss/scaling.
                hidden_states = process_mtp_loss(
                    hidden_states=hidden_states,
                    labels=labels,
                    loss_mask=loss_mask,
                    output_layer=self.output_layer,
                    output_weight=output_weight,
                    is_training=self.training,
                    compute_language_model_loss=self.compute_language_model_loss,
                    config=self.config,
                    cp_group=mtp_cp_group,
                    tp_group=self.tp_group,
                    dp_cp_group=self.pg_collection.dp_cp,
                    packed_seq_params=packed_seq_params,
                    sequence_roll_context=sequence_roll_context,
                    scale_logits_fn=self._scale_logits if self.config.use_mup else None,
                    input_ids=input_ids,
                    mtp_input_mask=mtp_input_mask,
                    metric_avg_group=(
                        getattr(self.pg_collection, 'dp_cp_gtp_remat', None)
                        or self.pg_collection.dp_cp
                    ),
                )
        sequence_parallel_override = False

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
                # then back to [S’, B, H] for the output layer.
                reshaped = hidden_states.squeeze(1).unsqueeze(0)
                hidden_states = inference_context.last_token_logits(reshaped).unsqueeze(1)

        if (
            has_config_logger_enabled(self.config)
            or labels is None
            or is_observing_tensor("output_logits")
        ):
            # Inference consumes logits in fp32: emit them so when the head can, upcast otherwise.
            emit_fp32 = in_inference_mode and self.lm_head_can_emit_fp32
            logits, _ = self.output_layer(
                hidden_states,
                weight=output_weight,
                runtime_gather_output=runtime_gather_output,
                output_dtype=torch.float32 if emit_fp32 else None,
            )
        else:
            # Training with labels: the logits are produced (and muP-scaled) below, either by
            # the fused linear + cross-entropy kernel or by the output layer.
            logits = None

        if logits is not None:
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

        if has_config_logger_enabled(self.config):
            payload = OrderedDict(
                {
                    'input_ids': input_ids,
                    'position_ids': position_ids,
                    'attention_mask': attention_mask,
                    'decoder_input': decoder_input,
                    'logits': logits,
                }
            )
            log_config_to_disk(self.config, payload, prefix='input_and_logits')

        if labels is None:
            # [s b h] => [b s h]
            return logits.transpose(0, 1).contiguous()

        output_layer_kwargs = dict(
            weight=output_weight, runtime_gather_output=runtime_gather_output
        )
        if self.fuse_linear_cross_entropy:
            # The fused kernel never materialises the logits, so muP's output scaling goes on
            # the layer input (the layer has no bias).
            loss = self.output_layer(
                input_=self._scale_fused_cross_entropy_input(hidden_states),
                output_cross_entropy_loss=self.fuse_linear_cross_entropy,
                labels=labels,
                **output_layer_kwargs,
            )
        else:
            if logits is None:
                logits, _ = self.output_layer(input_=hidden_states, **output_layer_kwargs)
                logits = self._scale_logits(logits)
            loss = self.compute_language_model_loss(labels, logits)

        return loss

    def build_schedule_plan(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        attention_mask: Tensor,
        decoder_input: Tensor = None,
        labels: Tensor = None,
        inference_context: BaseInferenceContext = None,
        packed_seq_params: PackedSeqParams = None,
        extra_block_kwargs: dict = None,
        runtime_gather_output: Optional[bool] = None,
        inference_params: Optional[BaseInferenceContext] = None,
        loss_mask: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
        *,
        mtp_input_mask: Optional[Tensor] = None,
        output_processor: Optional[Callable[..., Any]] = None,
        output_processor_context: Optional[Any] = None,
    ):
        """Builds a computation schedule plan for the model.

        This function creates a schedule plan for a model chunk, including
        preprocessing, transformer layers, and postprocessing.
        The schedule plan is used to optimize computation and memory usage
        in distributed environments.

        Args:
            input_ids (Tensor): Input token IDs.
            position_ids (Tensor): Position IDs.
            attention_mask (Tensor): Attention mask.
            decoder_input (Tensor, optional): Decoder input tensor. Defaults to None.
            labels (Tensor, optional): Labels for loss computation. Defaults to None.
            inference_context (BaseInferenceContext, optional):
                Inference context. Defaults to None.
            packed_seq_params (PackedSeqParams, optional):
                Parameters for packed sequences. Defaults to None.
            extra_block_kwargs (dict, optional):
                Additional keyword arguments for blocks. Defaults to None.
            runtime_gather_output (Optional[bool], optional):
                Whether to gather output at runtime. Defaults to None.
            inference_params (InferenceParams, optional):
                Parameters for inference. Defaults to None.
            loss_mask (Optional[Tensor], optional): Loss mask. Defaults to None.
            padding_mask (Optional[Tensor], optional): Padding mask. Defaults to None.
            mtp_input_mask (Optional[Tensor], optional): Mask of valid MTP conditioning tokens.
            output_processor (Callable, optional): Custom postprocess hook to run in the
                schedule-plan postprocess node instead of the default logits/loss path.
            output_processor_context (Any, optional): User-defined context object forwarded to
                `output_processor`.

        Returns:
            TransformerModelChunkSchedulePlan: The model chunk schedule plan.
        """

        if self.config.fine_grained_activation_offloading:
            self.preprocess_for_fine_grained_offloading()
        if self.config.moe_paged_stash:
            self.preprocess_for_paged_stash()

        from ..common.model_chunk_schedule_plan import TransformerModelChunkSchedulePlan

        return TransformerModelChunkSchedulePlan(
            self,
            input_ids,
            position_ids,
            attention_mask,
            decoder_input,
            labels,
            packed_seq_params,
            extra_block_kwargs,
            runtime_gather_output,
            loss_mask,
            padding_mask,
            mtp_input_mask=mtp_input_mask,
            output_processor=output_processor,
            output_processor_context=output_processor_context,
        )

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[Dict] = None
    ) -> ShardedStateDict:
        """Sharded state dict implementation for GPTModel backward-compatibility.

        Removing extra state.
        Tie word embeddings and output layer in mtp process stage.

        Args:
            prefix (str): Module name prefix.
            sharded_offsets (tuple): PP related offsets, expected to be empty at this module level.
            metadata (Optional[Dict]): metadata controlling sharded state dict creation.

        Returns:
            ShardedStateDict: sharded state dict for the GPTModel
        """
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        output_layer_extra_state_key = f'{prefix}output_layer._extra_state'

        # Old GPT checkpoints only stored the output layer weight key. So we remove the
        # _extra_state key but check that it doesn't contain any data anyway
        output_extra_state = sharded_state_dict.pop(output_layer_extra_state_key, None)
        data = output_extra_state.data if output_extra_state is not None else None
        assert data is None or (
            data.numel() == 0 if isinstance(data, torch.Tensor) else not data
        ), f'Expected output layer extra state to be empty, got: {output_extra_state}'

        return sharded_state_dict
