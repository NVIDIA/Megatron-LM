# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import logging
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Literal, Sequence, override

import torch

from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.fsdp import mcore_adapter_v1
from megatron.core.enums import ModelType
from megatron.core.models.engram import (
    EngramConfig,
    apply_engram_to_hybrid_stack_spec,
    initialize_engram_parallel_state,
    initialize_engram_transports,
)
from megatron.core.models.hybrid import HybridLayerEntry
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_inference_stack_spec
from megatron.core.models.hybrid.hybrid_layer_specs import (
    hybrid_stack_spec as default_hybrid_stack_spec,
)
from megatron.core.models.hybrid.hybrid_layer_specs import (
    wide_residual_hybrid_inference_stack_spec,
    wide_residual_hybrid_stack_spec,
    with_norm_backend,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY, ModuleLayout
from megatron.core.models.mimo.model.base import MimoModel
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.post_training.modelopt.hybrid.model_specs import get_hybrid_stack_modelopt_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import Float16Module, MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import unwrap_model
from megatron.training.engram import validate_engram_training_config
from megatron.training.models.base import ModelBuilder, ModelConfig, compose_hooks
from megatron.training.models.dist_utils import unimodal_build_distributed_models
from megatron.training.models.transforms import ModelTransformConfig
from megatron.training.vocab_utils import calculate_padded_vocab_size

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class HybridModelConfig(ModelConfig):
    """Configuration for a Megatron Core Hybrid model.

    This is purely a configuration object. All model construction
    logic lives in ``HybridModelBuilder``.

    Contains a ``TransformerConfig`` alongside Hybrid-specific parameters. Attributes
    on the embedded ``transformer`` config are accessible directly on this object
    via ``__getattr__``/``__setattr__`` proxying.

    Supports hybrid architectures via either ``hybrid_layer_pattern`` or a
    first-class ``hybrid_layer_config_list``.

    Note:
        ``vocab_size`` must be set before passing this config to ``HybridModelBuilder``.
        ``hybrid_attention_ratio``,``hybrid_mlp_ratio``, and
        ``hybrid_override_pattern`` are deprecated and will be removed in a future release.
    """

    builder: ClassVar[str] = "megatron.training.models.hybrid.HybridModelBuilder"
    transformer: TransformerConfig
    engram_config: EngramConfig | None = None
    """Hashed n-gram memory (Engram / Qwen PLE) attached to the configured global layers.
    ``HybridModelBuilder`` validates it against ``transformer`` and sets
    ``transformer.engram_enabled`` when it builds a stage. With expert parallelism and no MoE
    experts, also pass ``engram_enabled=True`` to ``TransformerConfig``, which checks that
    combination before any builder runs."""
    fp16_lm_cross_entropy: bool = False
    logit_dtype: torch.dtype | None = None
    parallel_output: bool = True
    share_embeddings_and_output_weights: bool = False
    hybrid_attention_ratio: float = 0.0
    hybrid_mlp_ratio: float = 0.0
    hybrid_override_pattern: str | None = None
    hybrid_layer_pattern: str | None = None
    hybrid_layer_config_list: Sequence[HybridLayerEntry] | None = None
    """Python-defined layers and split markers, mutually exclusive with a pattern.

    Forwarded unchanged to Core and recorded in run-config metadata. Model construction
    still uses the supplied Python definition when resuming from a checkpoint.
    """
    seq_length: int = 8192
    """Learned position-table capacity and model metadata, passed as max_sequence_length;
    the launcher fills it from --max-position-embeddings. It does not limit RoPE inputs.
    Runtime buffers use ``transformer.max_seq_length_per_sample`` instead.
    """
    # HybridModel with no attention has no need for position embeddings, so none is default
    position_embedding_type: Literal["learned_absolute", "rope", "none"] = "none"
    rotary_percent: float = 1.0
    rotary_base: int = 10000
    seq_len_interpolation_factor: float | None = None
    make_vocab_size_divisible_by: int = 128
    hybrid_stack_spec: ModuleSpec | None = None
    vocab_size: int | None = None
    should_pad_vocab: bool = False

    tp_comm_overlap_cfg: str | dict[str, Any] | None = None
    """User-buffer settings, or their YAML path, when TP communication overlap is enabled."""

    ### ModelOpt ###
    transformations: ModelTransformConfig | None = None
    """Declarative ModelOpt options. The builder selects the ModelOpt layer spec from it; the
    training and inference entry points install the matching pre-wrap hooks
    (``megatron.post_training.model_hooks.modelopt_setup_hooks``)."""

    @property
    def mamba_stack_spec(self):
        """Deprecated alias for hybrid_stack_spec."""
        return self.hybrid_stack_spec

    @mamba_stack_spec.setter
    def mamba_stack_spec(self, value):
        self.hybrid_stack_spec = value

    @override
    def __getattr__(self, name: str, /) -> Any:
        # __getattr__ is only called when normal attribute lookup has already failed,
        # so use object.__getattribute__ to fetch `transformer` without recursing.
        try:
            transformer = object.__getattribute__(self, "transformer")
        except AttributeError:
            raise AttributeError(f"HybridModelConfig has no attribute '{name}'")
        if hasattr(transformer, name):
            return getattr(transformer, name)
        raise AttributeError(
            f"Neither HybridModelConfig nor TransformerConfig has any attribute '{name}'."
        )

    @override
    def __setattr__(self, name: str, value: Any, /) -> None:
        # Use object.__getattribute__ to avoid triggering __getattr__ while
        # `transformer` may not yet exist (e.g. during dataclass __init__).
        try:
            transformer = object.__getattribute__(self, "transformer")
        except AttributeError:
            # `transformer` not yet initialised; store the attribute on self.
            super().__setattr__(name, value)
            return
        if hasattr(transformer, name):
            setattr(transformer, name, value)
        else:
            super().__setattr__(name, value)

    def validate(self) -> None:
        """Check the ModelOpt transformations against the transformer implementation."""
        if self.transformations is not None:
            self.transformations.validate(self.transformer.transformer_impl)

    def finalize(self) -> None:
        """Finalize nested model settings before the run derives optimizer precision."""

        if hasattr(self.transformer, "finalize") and callable(self.transformer.finalize):
            self.transformer.finalize()


def hybrid_configured(model_config) -> bool:
    """Whether the run config identifies its language backbone as Hybrid."""
    from megatron.training.utils import is_hybrid_model

    return (
        isinstance(model_config, HybridModelConfig)
        or is_hybrid_model(model_config)
        or getattr(model_config, "hybrid_layer_config_list", None) is not None
    )


def _unwrap_for_model_inspection(chunk):
    """Reach the model inside the FSDP v1 wrapper that checkpoint I/O retains."""
    chunk = unwrap_model(chunk)
    if mcore_adapter_v1.HAVE_MEGATRON_FSDP and isinstance(chunk, mcore_adapter_v1.MegatronFSDP):
        return unwrap_model(chunk.module)
    return chunk


def get_hybrid_decoder(chunk) -> HybridModel | None:
    """Return the built Hybrid decoder, including one wrapped independently by MiMo."""
    chunk = _unwrap_for_model_inspection(chunk)
    if isinstance(chunk, HybridModel):
        return chunk
    decoder = _unwrap_for_model_inspection(getattr(chunk, "language_model", None))
    return decoder if isinstance(decoder, HybridModel) else None


def is_hybrid_encoder_stage(chunk, model_config) -> bool:
    """Identify an explicitly encoder-only stage of a Hybrid language backbone."""
    chunk = _unwrap_for_model_inspection(chunk)
    if not hasattr(chunk, "language_model") or chunk.language_model is not None:
        return False
    if isinstance(chunk, MimoModel):
        language_type = chunk.mimo_config.language_model_spec.module
        return (
            not chunk.role.has_language_module
            and isinstance(language_type, type)
            and issubclass(language_type, HybridModel)
        )
    return getattr(chunk, "add_decoder", None) is False and hybrid_configured(model_config)


def hybrid_metrics_group(chunk) -> tuple[torch.distributed.ProcessGroup | None, bool]:
    """Return the reduction group and whether this rank contributes decoder FLOPs."""
    chunk = _unwrap_for_model_inspection(chunk)
    pp_group = getattr(getattr(chunk, "pg_collection", None), "pp", None)
    if isinstance(chunk, MimoModel) and chunk.role.mode is ModuleLayout.NON_COLOCATED:
        # The encoder and language pipelines have disjoint groups. Sum one complete
        # language pipeline so every rank sees the same total without counting replicas.
        grid = chunk.mimo_config.module_to_grid_map[MIMO_LANGUAGE_MODULE_KEY]
        contributes = chunk.role.has_language_module and (
            torch.distributed.get_global_rank(pp_group, 0) == grid.rank_offset
        )
        return torch.distributed.group.WORLD, contributes
    return pp_group, True


def _check_modelopt_spec_supported(use_wide_residual: bool) -> None:
    if use_wide_residual:
        raise NotImplementedError(
            "wide_residual does not support ModelOpt HybridStack specs because they "
            "do not statically construct wide-residual layer classes."
        )


def resolve_hybrid_stack_spec(model_config: HybridModelConfig) -> ModuleSpec:
    """Return the configured stack spec, or the default one for the transformer config.

    ``rmsnorm_impl`` chooses the norm backend of the returned spec (``with_norm_backend``).
    """
    norm_backend = model_config.transformer.rmsnorm_impl
    if model_config.hybrid_stack_spec is not None:
        return with_norm_backend(model_config.hybrid_stack_spec, norm_backend)
    modelopt = model_config.transformations is not None or model_config.restore_modelopt_state
    if norm_backend != "te" and modelopt:
        raise ValueError("rmsnorm_impl='liger' is not supported by ModelOpt Hybrid specs.")
    use_wide_residual = model_config.transformer.wide_residual is not None
    if model_config.transformations is not None:
        _check_modelopt_spec_supported(use_wide_residual)
        options = model_config.transformations
        return get_hybrid_stack_modelopt_spec(
            remap_te_layernorm=not options.default_te_spec,
            use_default_te_spec=options.default_te_spec,
            moe_grouped_gemm=options.moe_grouped_gemm,
        )
    if model_config.transformer.transformer_impl == "inference_optimized":
        return (
            wide_residual_hybrid_inference_stack_spec
            if use_wide_residual
            else hybrid_inference_stack_spec
        )
    if model_config.restore_modelopt_state:
        # Megatron-Bridge compatibility only; Megatron-LM uses model_config.transformations above.
        # Keeps the unfused norm keys: Bridge loads without Megatron-LM's checkpoint key aliases.
        _check_modelopt_spec_supported(use_wide_residual)
        return get_hybrid_stack_modelopt_spec(local_core_attention=False, remap_te_layernorm=False)
    return with_norm_backend(
        wide_residual_hybrid_stack_spec if use_wide_residual else default_hybrid_stack_spec,
        norm_backend,
    )


class HybridModelBuilder(ModelBuilder[HybridModel, HybridModelConfig]):
    """Builder to construct Megatron Core Hybrid models.

    Example:
        >>> transformer_cfg = TransformerConfig(num_layers=32, hidden_size=4096, ...)
        >>> model_cfg = HybridModelConfig(transformer=transformer_cfg, vocab_size=32000, seq_length=2048, ...)
        >>>
        >>> # Single stage (e.g. inference)
        >>> model = HybridModelBuilder(model_cfg).build_model(pg_collection)
        >>>
        >>> # Distributed training
        >>> models = HybridModelBuilder(model_cfg).build_distributed_models(pg_collection)
    """

    def __init__(self, model_config: HybridModelConfig):
        super().__init__(model_config)

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> HybridModel:
        """Build a single ``MCoreHybridModel`` stage.

        Args:
            pg_collection: Process groups for distributed training
            pre_process: Include embedding layer
            post_process: Include output layer
            vp_stage: Virtual pipeline stage

        Returns:
            The constructed model

        A config-list architecture may use ``PipelineSplit`` markers with a
        matching preconfigured virtual-pipeline topology.
        """
        hybrid_layer_config_list = self._model_config.hybrid_layer_config_list
        if hybrid_layer_config_list is not None and (
            self._model_config.hybrid_override_pattern is not None
            or self._model_config.hybrid_attention_ratio != 0.0
            or self._model_config.hybrid_mlp_ratio != 0.0
        ):
            raise ValueError(
                "hybrid_layer_config_list is mutually exclusive with hybrid_override_pattern, "
                "hybrid_attention_ratio, and hybrid_mlp_ratio"
            )

        if self._model_config.engram_config is not None and (
            self._model_config.transformations is not None
            or self._model_config.restore_modelopt_state
        ):
            # Not validated: this builder would compose the memory into the ModelOpt stack spec
            # (the one of the transformations, or the one restore_modelopt_state selects) and
            # into a distillation teacher (a second copy of the tables), and the ModelOpt hooks
            # (state restore, QAD freeze, KD conversion) have never run with it.
            raise ValueError("Engram does not support ModelOpt model building.")
        hybrid_stack_spec = resolve_hybrid_stack_spec(self._model_config)

        assert (
            self._model_config.vocab_size is not None
        ), "vocab_size must be configured before calling build_model()"
        if self._model_config.should_pad_vocab:
            padded_vocab_size = calculate_padded_vocab_size(
                self._model_config.vocab_size,
                self._model_config.make_vocab_size_divisible_by,
                self._model_config.transformer.tensor_model_parallel_size,
            )
        else:
            padded_vocab_size = self._model_config.vocab_size

        engram_config = self._model_config.engram_config
        if engram_config is not None:
            transformer_config = self._model_config.transformer
            # Checked for every model config, before any layer is built: one assembled without
            # build_engram_config has not been through the startup validation, and the
            # padded vocabulary is only known here.
            validate_engram_training_config(engram_config, transformer_config, padded_vocab_size)
            # The stack spec carries the memory to every transformer layer type, and
            # TransformerLayer builds it only for the configured global layer numbers.
            hybrid_stack_spec = apply_engram_to_hybrid_stack_spec(
                hybrid_stack_spec,
                engram_config,
                self._model_config.hybrid_layer_pattern,
                transformer_config,
            )
            # The model, the training loop and the batch function hand the token IDs to the
            # memory only when this switch is set, and all of them read it from this config
            # object, which the model keeps as its own. Set it with the memory, so that they
            # agree with the layers built from the spec above; build_engram_config has
            # already done so, a config assembled without it may not have.
            transformer_config.engram_enabled = True

        pre_process = (
            pre_process if pre_process is not None else is_pp_first_stage(pg_collection.pp)
        )
        post_process = (
            post_process if post_process is not None else is_pp_last_stage(pg_collection.pp)
        )
        model = HybridModel(
            config=self._model_config.transformer,
            hybrid_stack_spec=hybrid_stack_spec,
            vocab_size=padded_vocab_size,
            max_sequence_length=self._model_config.seq_length,
            hybrid_layer_pattern=self._model_config.hybrid_layer_pattern,
            hybrid_layer_config_list=hybrid_layer_config_list,
            fp16_lm_cross_entropy=self._model_config.fp16_lm_cross_entropy,
            logit_dtype=self._model_config.logit_dtype,
            parallel_output=self._model_config.parallel_output,
            share_embeddings_and_output_weights=self._model_config.share_embeddings_and_output_weights,
            position_embedding_type=self._model_config.position_embedding_type,
            rotary_percent=self._model_config.rotary_percent,
            rotary_base=self._model_config.rotary_base,
            seq_len_interpolation_factor=self._model_config.seq_len_interpolation_factor,
            pre_process=pre_process,
            post_process=post_process,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
        )
        if hybrid_layer_config_list is not None:
            # Core validates the list, detaches any shared root config, and infers MTP depth.
            self._model_config.transformer = model.config
        return model

    def build_distributed_models(
        self,
        pg_collection: ProcessGroupCollection,
        ddp_config: DistributedDataParallelConfig | None = None,
        overlap_param_gather_with_optimizer_step: bool = False,
        use_megatron_fsdp: bool = False,
        use_torch_fsdp2: bool = False,
        wrap_with_ddp: bool = True,
        data_parallel_random_init: bool = False,
        mixed_precision_wrapper: (
            Callable[[Any, MegatronModule], MegatronModule] | None
        ) = Float16Module,
        model_type: ModelType = ModelType.encoder_or_decoder,
        use_layer_wise_distributed_optimizer: bool = False,
        layer_wise_param_layout: str = "padded",
        device: torch.device | str | None = None,
    ) -> list[HybridModel]:
        """Build model stages and wrap for distributed training.

        Args:
            pg_collection: Model communication process groups.
            ddp_config: DistributedDataParallel configuration
            overlap_param_gather_with_optimizer_step: Whether to overlap parameter
                gather with optimizer step.
            use_megatron_fsdp: Whether to use Megatron FSDP
            use_torch_fsdp2: Whether to use Torch FSDP 2.0
            wrap_with_ddp: Set to False to skip the DDP/FSDP wrapper.
            data_parallel_random_init: Whether to use data parallel random initialization
            device: Explicit final device, including for meta materialization; None keeps the default.
            mixed_precision_wrapper: Mixed precision wrapper, e.g. ``Float16Module``
            model_type: Deprecated flag, only used for backwards compatibility.
            use_layer_wise_distributed_optimizer: Whether the layerwise wiring runs.
            layer_wise_param_layout: See
                ``OptimizerConfig.layer_wise_param_layout``.

        Returns:
            List of model stages.
        """
        engram_config = self._model_config.engram_config
        if engram_config is not None:
            # Before any stage is built: build_model repeats these checks for its stage, with
            # the padded vocabulary, but only this entry point knows whether FSDP wraps them.
            validate_engram_training_config(
                engram_config,
                self._model_config.transformer,
                use_fsdp=use_megatron_fsdp or use_torch_fsdp2,
            )
        transformer_config = self._model_config.transformer
        # Collective over every rank, so it runs here and not in build_model: it creates the
        # sharded Engram table groups on the pg_collection that the model stages and DDP share.
        initialize_engram_parallel_state(pg_collection, self._model_config.engram_config)
        composed_pre_wrap_hook = compose_hooks(self._model_config.pre_wrap_hooks)
        model_list = unimodal_build_distributed_models(
            self.build_model,
            transformer_config,
            pg_collection,
            ddp_config,
            overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp,
            use_torch_fsdp2,
            wrap_with_ddp,
            data_parallel_random_init,
            mixed_precision_wrapper,
            composed_pre_wrap_hook,
            model_type,
            use_layer_wise_distributed_optimizer=use_layer_wise_distributed_optimizer,
            layer_wise_param_layout=layer_wise_param_layout,
            device=device,
        )
        # Collective over every rank as well, once DDP holds the tables in its buffers: creates
        # the symmetric transport of each row group with Engram tables and registers their
        # storage. Returns at once for NCCL lookups.
        initialize_engram_transports(model_list, pg_collection, self._model_config.engram_config)

        composed_post_wrap_hook = compose_hooks(self._model_config.post_wrap_hooks)
        _model = composed_post_wrap_hook(model_list)
        if _model is not None:
            model_list = _model
        else:
            logger.warning("Final post wrap hook returned None, skipping post wrap hooks.")

        return model_list
