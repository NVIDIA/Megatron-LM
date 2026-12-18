# Copyright (c) 2024-2026, NVIDIA CORPORATION. All rights reserved.

"""Derive stock GPT/Hybrid model configs for ModelOpt workflows from the CLI arguments.

ModelOpt runs use the regular ``GPTModelBuilder`` / ``HybridModelBuilder``. What is specific to
ModelOpt (layer-spec settings from the ``--export-*`` flags, the offline speculative-decoding
tweak, and the transformations that select the pre-wrap hooks in
``megatron.post_training.model_hooks``) is applied to a stock config by
``apply_modelopt_model_config``.
"""

import dataclasses
import logging
import os
import warnings
from argparse import Namespace

import yaml

from megatron.training.argument_utils import gpt_config_from_args, hybrid_config_from_args
from megatron.training.models.distillation import DistillationConfig, load_distillation_loss_yaml
from megatron.training.models.gpt import GPTModelConfig
from megatron.training.models.hybrid import HybridModelConfig
from megatron.training.models.transforms import ModelTransformConfig
from megatron.training.utils import is_hybrid_model
from megatron.training.vocab_utils import model_vocab_size

logger = logging.getLogger(__name__)


def distillation_config_from_args(
    args: Namespace, student_model_config: GPTModelConfig | HybridModelConfig
) -> DistillationConfig | None:
    """Build the run's ``DistillationConfig`` from ``--export-kd-*``, or ``None`` without KD.

    The teacher architecture is resolved here from the student's model config and the teacher
    YAML, and the ``--export-kd-cfg`` YAML is read into ``loss``, so the result is
    self-contained. Incompatible settings are rejected by the run container's validation.

    Args:
        args: The parsed arguments, including those from ``add_modelopt_args``.
        student_model_config: The student config, from ``modelopt_model_config_from_args``.
    """
    if not getattr(args, "export_kd_teacher_load", None):
        return None

    distillation = DistillationConfig(
        teacher_load=args.export_kd_teacher_load,
        teacher_ckpt_format=args.export_kd_teacher_ckpt_format,
        loss=load_distillation_loss_yaml(args.export_kd_cfg) if args.export_kd_cfg else {},
    )
    teacher_args = _load_teacher_model_config(
        args, args.export_kd_teacher_load, args.export_kd_teacher_model_config
    )
    teacher_transformations = student_model_config.transformations
    if teacher_transformations is not None:
        teacher_transformations = dataclasses.replace(
            teacher_transformations,
            qad_train_target=None,
            lsq_scale_lr=None,
        )
    if isinstance(student_model_config, HybridModelConfig):
        teacher_model = hybrid_config_from_args(teacher_args)
        teacher_model.hybrid_stack_spec = student_model_config.hybrid_stack_spec
    else:
        teacher_model = gpt_config_from_args(teacher_args)
        teacher_model.transformer_layer_spec = student_model_config.transformer_layer_spec
        teacher_model.mtp_layer_spec = student_model_config.mtp_layer_spec
    teacher_model.vocab_size = student_model_config.vocab_size
    teacher_model.should_pad_vocab = student_model_config.should_pad_vocab
    teacher_model.transformations = teacher_transformations
    distillation.teacher_model = teacher_model
    return distillation


def _load_teacher_model_config(
    args: Namespace, teacher_load: str, teacher_model_config: str | None = None
) -> Namespace:
    """Reads teacher config from a file.

    The config provided, either via ``teacher_model_config`` (``--export-kd-teacher-model-config``)
    or as ``model_config.yaml`` in the ``teacher_load`` checkpoint dir, should specify any model
    architecture settings which differ from the main student model's.
    The field names should match those returned by get_args() and not TransformerConfig.
    """
    if teacher_model_config is not None:
        config_path = teacher_model_config
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Teacher model-config file ({config_path}) not found.")
    else:
        config_path = os.path.join(teacher_load, "model_config.yaml")
        if not os.path.exists(config_path):
            logger.warning(
                "No teacher config provided via --export-kd-teacher-model-config nor found at"
                f" {teacher_load}/model_config.yaml. Assuming teacher model architecture same as student's."
            )  # Useful for cases like QAD
            config_path = None

    args_dict = vars(args).copy()

    if config_path is not None:
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}

        del args_dict["kv_channels"]  # not recalculated if present
        # Setting teacher Flextron fields to false if training with Flextron, can be overridden
        if "flextron" in args_dict:
            args_dict["flextron"] = False
        if "enable_router" in args_dict:
            args_dict["enable_router"] = False
        if "freeze_model" in args_dict:
            args_dict["freeze_model"] = False

        args_dict.update(config)

    # Backward compat: old checkpoints have hybrid_override_pattern but not hybrid_layer_pattern
    if (
        args_dict.get('hybrid_override_pattern') is not None
        and args_dict.get('hybrid_layer_pattern') is None
    ):
        args_dict['hybrid_layer_pattern'] = args_dict['hybrid_override_pattern']

    return Namespace(**args_dict)


# Values of the deprecated ``--export-model-type`` flag.
_EXPORT_MODEL_TYPES = {"GPTModel": "gpt", "HybridModel": "hybrid", "MambaModel": "hybrid"}


def _is_hybrid_from_args(args: Namespace) -> bool:
    """For callers without a fixed model type: hybrid iff ``--hybrid-layer-pattern`` is set.

    The deprecated ``--export-model-type`` still selects the type (e.g. for a pure-Mamba model
    without a layer pattern); ``_check_model_type`` warns about it.
    """
    flag = getattr(args, "export_model_type", None)
    if flag is not None:
        return _EXPORT_MODEL_TYPES[flag] == "hybrid"
    return is_hybrid_model(args)


def _check_model_type(model_config: GPTModelConfig | HybridModelConfig, args: Namespace) -> None:
    hybrid = isinstance(model_config, HybridModelConfig)
    flag = getattr(args, "export_model_type", None)
    if flag is not None:
        warnings.warn(
            "--export-model-type is deprecated: the model type now comes from the entry point "
            "(pretrain_gpt.py / pretrain_hybrid.py) or from --hybrid-layer-pattern.",
            FutureWarning,
            stacklevel=3,
        )
        if (_EXPORT_MODEL_TYPES[flag] == "hybrid") != hybrid:
            raise ValueError(
                f"--export-model-type {flag} conflicts with the {type(model_config).__name__}."
            )
    if not hybrid and is_hybrid_model(args):
        raise ValueError(
            "--hybrid-layer-pattern is set but the model config is a GPTModelConfig; "
            "use pretrain_hybrid.py."
        )


def modelopt_model_config_from_args(
    args: Namespace,
    *,
    disable_moe_grouped_gemm: bool = False,
    vocab_size_from_tokenizer: bool = True,
) -> GPTModelConfig | HybridModelConfig:
    """Build the GPT or Hybrid model config for ModelOpt, for callers without a fixed type.

    A model is hybrid iff ``--hybrid-layer-pattern`` is set. Entry points that build one kind
    of model call ``gpt_config_from_args`` / ``hybrid_config_from_args`` and then
    ``apply_modelopt_model_config`` instead.

    Args:
        args: The parsed arguments, including those from ``add_modelopt_args``.
        disable_moe_grouped_gemm: See ``apply_modelopt_model_config``.
        vocab_size_from_tokenizer: See ``gpt_config_from_args``.
    """
    # Reject this before the stock translators try to import a spec that ModelOpt cannot use.
    if args.spec is not None:
        raise ValueError("ModelOpt integration does not support custom args.spec.")
    config_from_args = hybrid_config_from_args if _is_hybrid_from_args(args) else gpt_config_from_args
    model_config = config_from_args(args, vocab_size_from_tokenizer=vocab_size_from_tokenizer)
    return apply_modelopt_model_config(
        model_config, args, disable_moe_grouped_gemm=disable_moe_grouped_gemm
    )


def apply_modelopt_model_config(
    model_config: GPTModelConfig | HybridModelConfig,
    args: Namespace,
    *,
    disable_moe_grouped_gemm: bool = False,
) -> GPTModelConfig | HybridModelConfig:
    """Set declarative ModelOpt construction and transformation options on a stock model config.

    Args:
        model_config: A config from ``gpt_config_from_args`` / ``hybrid_config_from_args``,
            updated in place.
        args: The parsed arguments, including those from ``add_modelopt_args``.
        disable_moe_grouped_gemm: Force the export spec to use SequentialMLP (per-expert
            linears) instead of the default TEGroupedMLP. Pruning sets this so
            ``mtp.prune`` can operate on individual expert linears; quantize / generate /
            finetune leave the default so MoE quantization (e.g. QuantTEGroupedMLP) works
            and TP+EP > 1 doesn't trip the QuantSequentialMLP unsupported-combo check.

    Returns:
        ``model_config``, to build with its regular builder (``config.get_builder_cls()``).
    """
    if args.spec is not None:
        raise ValueError("ModelOpt integration does not support custom args.spec.")
    _check_model_type(model_config, args)

    qad_train_target = getattr(args, 'qad_train_target', None)
    if getattr(args, "freeze_base_for_mtp", False):
        if qad_train_target not in (None, 'mtp'):
            raise ValueError(
                "--freeze-base-for-mtp is an alias for --qad-train-target mtp and "
                f"conflicts with --qad-train-target {qad_train_target}"
            )
        qad_train_target = 'mtp'
    is_offline = not isinstance(model_config, HybridModelConfig) and getattr(
        args, "export_offline_model", False
    )
    transforms = ModelTransformConfig(
        default_te_spec=getattr(args, "export_default_te_spec", False),
        force_local_attention=getattr(args, "export_force_local_attention", False),
        real_quant_cfg=getattr(args, "export_real_quant_cfg", "None"),
        moe_grouped_gemm=not disable_moe_grouped_gemm,
        qad_train_target=qad_train_target,
        lsq_scale_lr=getattr(args, "lsq_scale_lr", None),
        original_num_layers=model_config.transformer.num_layers if is_offline else None,
    )
    transforms.validate(model_config.transformer)
    if is_offline:
        transformer_config = model_config.transformer
        # Set num_layers to 0 for base model in offline mode; original_num_layers above
        # preserves the layer count for _set_default_aux_hidden_state_layers.
        transformer_config.num_layers = 0
        # SP is not used for offline
        # TODO: DSR1 MTP may require SP
        transformer_config.sequence_parallel = False
    model_config.transformations = transforms
    return model_config


# Settings a launch decides for a saved model config, as {config field: argument}. A torch_dist
# checkpoint loads at any parallel layout, so the saved config keeps only the architecture; the
# launch also decides the training-only execution features, whose saved values a new layout can
# reject (e.g. defer_embedding_wgrad_compute at PP 1, EP overlap at EP 1, stale derived shard and
# microbatch-group counts). A field the command line does not expose takes its default.
_LAUNCH_SETTINGS = {
    "tensor_model_parallel_size": "tensor_model_parallel_size",
    "pipeline_model_parallel_size": "pipeline_model_parallel_size",
    "virtual_pipeline_model_parallel_size": "virtual_pipeline_model_parallel_size",
    "context_parallel_size": "context_parallel_size",
    "expert_model_parallel_size": "expert_model_parallel_size",
    "expert_tensor_parallel_size": "expert_tensor_parallel_size",
    "sequence_parallel": "sequence_parallel",
    "pipeline_model_parallel_layout": "pipeline_model_parallel_layout",
    "num_layers_in_first_pipeline_stage": "decoder_first_pipeline_num_layers",
    "num_layers_in_last_pipeline_stage": "decoder_last_pipeline_num_layers",
    "account_for_embedding_in_pipeline_split": "account_for_embedding_in_pipeline_split",
    "account_for_loss_in_pipeline_split": "account_for_loss_in_pipeline_split",
    "init_model_with_meta_device": "init_model_with_meta_device",
    "use_cpu_initialization": "use_cpu_initialization",
    **{
        name: name
        for name in (
            "microbatch_group_size_per_vp_stage",
            "tensor_parallel_num_weight_shards",
            "expert_tensor_parallel_num_weight_shards",
            "gtp_weight_remat_size",
            "expert_gtp_weight_remat_size",
            "defer_embedding_wgrad_compute",
            "delay_wgrad_compute",
            "tp_comm_overlap",
            "overlap_moe_expert_parallel_comm",
            "overlap_dispatch_backward_with_experts_wgrad",
            "ep_overlap_early_attn_memory_release",
            "ep_overlap_unpaired_layer_post_process",
            "moe_virtual_expert_load_balance",
            "moe_training_matches_inference",
            "recompute_granularity",
            "recompute_method",
            "recompute_num_layers",
            "recompute_modules",
            "moe_layer_recompute",
            "distribute_saved_activations",
            "residual_stream_recompute_num_layers",
            "mhc_recompute_attn_cuda_graph_split",
            "cpu_offloading",
            "fine_grained_activation_offloading",
            "fine_grained_offloading_buffer_size_gib",
            "offload_modules",
            "dynamic_context_parallel",
            "sequence_packing_scheduler",
            "pad_packed_seq_alignment",
            "cuda_graph_impl",
            "cuda_graph_modules",
            "inference_cuda_graph_scope",
            "enable_cuda_graph",
            "external_cuda_graph",
            "cuda_graph_thd_max_packed_sequences",
        )
    },
}


def _launch_settings(args: Namespace, config) -> dict:
    """Return the launch's value for each launch setting, or the field default without a flag."""
    fields = {field.name: field for field in dataclasses.fields(config)}
    launch = {}
    for name, arg in _LAUNCH_SETTINGS.items():
        if hasattr(args, arg):
            launch[name] = getattr(args, arg)
        elif fields[name].default_factory is not dataclasses.MISSING:
            launch[name] = fields[name].default_factory()
        else:
            launch[name] = fields[name].default
    return launch


def _saved_model_config(args: Namespace) -> GPTModelConfig | HybridModelConfig | None:
    """Return the model config saved with the ``--load`` checkpoint, or ``None`` if it has none.

    Checkpoints saved by MLM with a run config hold ``run_config.yaml``; older ones, and
    checkpoints in other formats, are built from the command line instead.
    """
    if not getattr(args, "load", None):
        return None
    from megatron.bridge.conversion.checkpoint import load_model_config, resolve_checkpoint_path
    from megatron.training.checkpointing import get_checkpoint_name
    from megatron.training.utils.checkpoint_utils import get_checkpoint_run_config_filename

    step = getattr(args, "ckpt_step", None)
    if step is not None:
        path = get_checkpoint_name(args.load, step, False, return_base_dir=True)
    else:
        try:
            path = resolve_checkpoint_path(args.load)
        except ValueError:  # Not a torch_dist checkpoint, so it has no saved model config.
            return None
    if not os.path.isfile(get_checkpoint_run_config_filename(str(path))):
        return None
    model_config, _ = load_model_config(path)
    if not isinstance(model_config, (GPTModelConfig, HybridModelConfig)):
        raise TypeError(
            f"ModelOpt supports GPT and Hybrid checkpoints; {path} holds a "
            f"{type(model_config).__name__}"
        )
    from megatron.training.utils import print_rank_0

    print_rank_0(f"Building the model from the config saved in {path}")
    return model_config


def modelopt_inference_config_from_args(args: Namespace, *, disable_moe_grouped_gemm: bool = False):
    """Translate CLI once; build later from the populated inference run container.

    When the ``--load`` checkpoint holds a saved model config, the model keeps that
    architecture and takes its parallel layout, sequence length and initialization from
    the launch; otherwise the command line defines the model. Either way the requested
    ModelOpt settings are applied, and the model's vocabulary size, when known, sets the
    padded vocabulary instead of the tokenizer.
    """
    from megatron.training.argument_utils import inference_cfg_container_from_args

    if args.init_model_with_meta_device:
        args.use_cpu_initialization = True
    model_cfg = _saved_model_config(args)
    if model_cfg is None:
        model_cfg = modelopt_model_config_from_args(
            args, disable_moe_grouped_gemm=disable_moe_grouped_gemm, vocab_size_from_tokenizer=True
        )
        return inference_cfg_container_from_args(args, model_cfg=model_cfg)

    launch = _launch_settings(args, model_cfg.transformer)
    if launch["pipeline_model_parallel_size"] > 1 and model_cfg.transformer.pipeline_dtype is None:
        launch["pipeline_dtype"] = model_cfg.transformer.params_dtype
    launch["max_seq_length_per_sample"] = (
        getattr(args, "max_seq_length_per_sample", None) or args.seq_length
    )
    # Rerun the config's own validation and derivations for the new layout.
    model_cfg.transformer = dataclasses.replace(model_cfg.transformer, **launch)
    apply_modelopt_model_config(model_cfg, args, disable_moe_grouped_gemm=disable_moe_grouped_gemm)
    cfg = inference_cfg_container_from_args(args, model_cfg=model_cfg)
    if model_cfg.vocab_size is not None:
        cfg.tokenizer.padded_vocab_size = model_vocab_size(
            model_cfg.vocab_size,
            should_pad_vocab=model_cfg.should_pad_vocab,
            make_vocab_size_divisible_by=model_cfg.make_vocab_size_divisible_by,
            tensor_model_parallel_size=model_cfg.transformer.tensor_model_parallel_size,
        )
    return cfg


def build_inference_models(cfg, *, device: str = "cuda", mixed_precision: bool = True) -> list:
    """Build an inference container's model on the global MPU process groups, without DDP.

    The ModelOpt setup hooks run before the config's own hooks and restore the ModelOpt state
    from ``cfg.checkpoint``. They go on a copy, so ``cfg.model`` keeps only its own hooks.
    """
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.post_training.model_hooks import modelopt_setup_hooks

    model_config = cfg.model
    builder_cls = model_config.get_builder_cls()
    model_config = dataclasses.replace(
        model_config,
        pre_wrap_hooks=[
            *modelopt_setup_hooks(model_config, cfg.checkpoint),
            *model_config.pre_wrap_hooks,
        ],
    )
    kwargs = {} if mixed_precision else {"mixed_precision_wrapper": None}
    return builder_cls(model_config).build_distributed_models(
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        wrap_with_ddp=False,
        device=device,
        **kwargs,
    )
