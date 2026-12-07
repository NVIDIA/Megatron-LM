# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ast
import builtins
import copy
import dataclasses
import enum
import importlib
import inspect
import itertools
import json
import types
import typing
import warnings
from argparse import ArgumentParser, Namespace, _ArgumentGroup
from copy import deepcopy
from dataclasses import Field, fields
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.datasets.gpt_fim_dataset import GPTFIMDatasetConfig
from megatron.core.distributed import (
    DistributedDataParallelConfig,
    TorchFullyShardedDataParallelConfig,
)
from megatron.core.optimizer import OptimizerConfig
from megatron.core.transformer import TransformerConfig, WideResidualConfig
from megatron.core.transformer.spec_utils import ModuleSpec, import_module
from megatron.core.tuning import AutotunePolicy
from megatron.training.config import (
    CheckpointConfig,
    DataConfig,
    DataloaderConfig,
    DistributedInitConfig,
    FaultInjectorConfig,
    FaultToleranceConfig,
    InferenceConfigContainer,
    InferenceSetupConfig,
    LoggerConfig,
    LogitsLoadConfig,
    LogitsSaveConfig,
    MultiModalTokenizerConfig,
    OfflineDistillationConfig,
    PretrainConfigContainer,
    ProfilingConfig,
    RerunStateMachineConfig,
    RLConfig,
    RNGConfig,
    SchedulerConfig,
    StragglerDetectionConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)
from megatron.training.config.dataset_config import dataset_type_from_family
from megatron.training.datasets.sft_dataset import SFTDatasetConfig
from megatron.training.models import (
    BertModelConfig,
    GPTModelConfig,
    HybridModelConfig,
    LLaVAModelConfig,
    MimoBuildConfig,
    ModelConfig,
    T5ModelConfig,
)
from megatron.training.utils import warn_rank_0

# TODO: support arg renames


class TypeInferenceError(Exception):
    """Custom exception type to be conditionally handled by ArgumentGroupFactory."""

    pass


class ArgumentGroupFactory:
    """Utility that adds an argument group to an ArgumentParser based on the attributes of a dataclass.

    This utility uses dataclass metadata including type annotations and docstrings to automatically
        infer the type, default, and other argparse keyword arguments.

    You can override or supplement the automatically inferred argparse kwargs for any
        dataclass field by providing an "argparse_meta" key in the field's metadata dict.
        The value should be a dict of kwargs that will be passed to ArgumentParser.add_argument().
        These metadata kwargs take precedence over the automatically inferred values.

        Example:
            @dataclass
            class YourConfig:
                your_attribute: int | str | None = field(
                    default=None,
                    metadata={
                        "argparse_meta": {
                            "arg_names": ["--your-arg-name1", "--your-arg-name2"],
                            "type": str,
                            "nargs": "+",
                            "default": "foo",
                        }
                    },
                )

        In this example, inferring the type automatically would fail, as Unions are
        not supported. However the metadata is present, so that takes precedence.
        Any keyword arguments to `ArgumentParser.add_argument()` can be included in
        the "argparse_meta" dict, as well as "arg_names" for the argument flag name.

    This class can also be used as a base class and extended as needed to support dataclasses
        that require some customized or additional handling.

    Args:
        src_cfg_class: The source dataclass type (not instance) whose fields will be
            converted into command-line arguments. Each field's type annotation determines
            the argument type, default values become argument defaults, and field-level
            docstrings are extracted to populate argument help text.
        exclude: Optional list of attribute names from `src_cfg_class` to exclude from
            argument generation. Useful for omitting internal fields, computed properties,
            or attributes that should be configured through other means. If None, all
            dataclass fields will be converted to command-line arguments. Default: None.
        prefix: Optional prefix for every argument name and destination, for dataclasses
            whose attribute names are only unique within the dataclass. For example, the
            prefix 'triton_autotune' turns attribute `mode` into `--triton-autotune-mode`
            with destination `triton_autotune_mode`. Default: None.
    """

    def __init__(
        self, src_cfg_class: type, exclude: Optional[list[str]] = None, prefix: Optional[str] = None
    ) -> None:
        self.src_cfg_class = src_cfg_class
        self.field_docstrings = self._get_field_docstrings(src_cfg_class)
        self.exclude = set(exclude) if exclude is not None else set()
        self.prefix = prefix

    def _format_arg_name(self, config_attr_name: str, prefix: Optional[str] = None) -> str:
        """Convert dataclass name into appropriate argparse flag name.

        Args:
            config_attr_name: dataclass attribute name
            prefix: prefix string to add to the dataclass attribute name. e.g. 'no' for bool
                settings that are default True. A hyphen is added after the prefix. Default: None
        """
        arg_name = config_attr_name
        if prefix:
            arg_name = prefix + '_' + arg_name
        arg_name = "--" + arg_name.replace("_", "-")
        return arg_name

    def _get_enum_kwargs(self, config_type: enum.EnumMeta) -> dict[str, Any]:
        """Build kwargs for Enums.

        With these settings, the user must provide a valid enum value, e.g.
            'flash', for `AttnBackend.flash`.
        """

        def enum_type_handler(cli_arg):
            return config_type[cli_arg]

        return {"type": enum_type_handler, "choices": list(config_type)}

    def _extract_type(self, config_type: type) -> dict[str, Any]:
        """Determine the type, nargs, and choices settings for this argument.

        Args:
            config_type: attribute type from dataclass
        """
        origin = typing.get_origin(config_type)
        type_tuple = typing.get_args(config_type)

        if isinstance(config_type, type) and issubclass(config_type, enum.Enum):
            return self._get_enum_kwargs(config_type)

        # Primitive type
        if origin is None:
            return {"type": config_type}

        if origin in [types.UnionType, typing.Union]:
            # Optional may place None anywhere; multiple value types need CLI metadata.
            value_types = [value_type for value_type in type_tuple if value_type is not type(None)]
            if len(value_types) == 1:
                return self._extract_type(value_types[0])
            raise TypeInferenceError(f"Unions not supported by argparse: {config_type}")

        elif origin is list:
            if len(type_tuple) == 1:
                kwargs = self._extract_type(type_tuple[0])
                kwargs["nargs"] = "+"
                return kwargs
            else:
                raise TypeInferenceError(
                    f"Multi-type lists not supported by argparse: {config_type}"
                )

        elif origin is tuple and len(type_tuple) == 2 and type_tuple[1] is Ellipsis:
            # Variable-length tuple of one type, such as tuple[str, ...]
            kwargs = self._extract_type(type_tuple[0])
            kwargs["nargs"] = "+"
            return kwargs

        elif origin is typing.Literal:
            choices_types = [type(choice) for choice in type_tuple]
            assert all(
                [t == choices_types[0] for t in choices_types]
            ), "Type of each choice in a Literal type should all be the same."
            kwargs = {"type": choices_types[0], "choices": type_tuple}
            return kwargs
        else:
            raise TypeInferenceError(f"Unsupported type: {config_type}")

    def _build_argparse_kwargs_from_field(self, attribute: Field) -> dict[str, Any]:
        """Assemble kwargs for add_argument().

        Args:
            attribute: dataclass attribute
        """
        argparse_kwargs = {}
        name = attribute.name if self.prefix is None else f"{self.prefix}_{attribute.name}"
        argparse_kwargs["arg_names"] = [self._format_arg_name(name)]
        argparse_kwargs["dest"] = name
        argparse_kwargs["help"] = (
            self.field_docstrings[attribute.name] if attribute.name in self.field_docstrings else ""
        )

        # dataclasses specifies that both should not be set
        if isinstance(attribute.default, type(dataclasses.MISSING)):
            # dataclasses specified default_factory must be a zero-argument callable
            argparse_kwargs["default"] = attribute.default_factory()
        else:
            argparse_kwargs["default"] = attribute.default

        attr_argparse_meta = None
        if attribute.metadata != {} and "argparse_meta" in attribute.metadata:
            # save metadata here, but update at the end so the metadata has highest precedence
            attr_argparse_meta = attribute.metadata["argparse_meta"]

        # if we cannot infer the argparse type, all of this logic may fail. we try to defer
        # to the developer-specified metadata if present
        try:
            argparse_kwargs.update(self._extract_type(attribute.type))

            # use store_true or store_false action for enable/disable flags, which doesn't accept a 'type'
            if argparse_kwargs["type"] == bool:
                argparse_kwargs["action"] = (
                    "store_true" if attribute.default == False else "store_false"
                )
                argparse_kwargs.pop("type")

                # add '--no-*' and '--disable-*' prefix if this is a store_false argument
                if argparse_kwargs["action"] == "store_false":
                    argparse_kwargs["arg_names"] = [
                        self._format_arg_name(name, prefix="no"),
                        self._format_arg_name(name, prefix="disable"),
                    ]
        except TypeInferenceError as e:
            if attr_argparse_meta is None:
                raise e
            if "type" not in attr_argparse_meta:
                print(
                    f"WARNING: Inferring the appropriate argparse argument type from {self.src_cfg_class} "
                    f"failed for {attribute.name}: {attribute.type}.\n"
                    "Deferring to attribute metadata. If the metadata is incomplete, 'parser.add_argument()' may fail.\n"
                    f"Original failure: {e}"
                )

        # metadata provided by field takes precedence
        if attr_argparse_meta is not None:
            argparse_kwargs.update(attr_argparse_meta)

        return argparse_kwargs

    def build_group(self, parser: ArgumentParser, title: Optional[str] = None) -> _ArgumentGroup:
        """Entrypoint method that adds the argument group to the parser.

        Args:
            parser: The parser to add arguments to
            title: Title for the argument group
        """
        arg_group = parser.add_argument_group(title=title, description=self.src_cfg_class.__doc__)
        for attr in fields(self.src_cfg_class):
            if attr.name in self.exclude or attr.init is False:
                continue

            add_arg_kwargs = self._build_argparse_kwargs_from_field(attr)

            arg_names = add_arg_kwargs.pop("arg_names")
            arg_group.add_argument(*arg_names, **add_arg_kwargs)

        return arg_group

    def _get_field_docstrings(self, src_cfg_class: type) -> dict[str, str]:
        """Extract field-level docstrings from a dataclass by inspecting its AST.

        Recurses on parent classes of `src_cfg_class`.

        Args:
            src_cfg_class: Dataclass to get docstrings from.
        """
        source = inspect.getsource(src_cfg_class)
        tree = ast.parse(source)
        root_node = tree.body[0]

        assert isinstance(root_node, ast.ClassDef), "Provided object must be a class."

        field_docstrings = {}

        # Iterate over body of the dataclass using 2-width sliding window.
        # When 'a' is an assignment expression and 'b' is a constant, the window is
        # lined up with an attribute-docstring pair. The pair can be saved to our dict.
        for a, b in itertools.pairwise(root_node.body):
            a_cond = isinstance(a, ast.AnnAssign) and isinstance(a.target, ast.Name)
            b_cond = isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant)

            if a_cond and b_cond:
                # These should be guaranteed by typechecks above, but assert just in case
                assert isinstance(
                    a.target.id, str
                ), "Dataclass attribute not in the expected format. Name is not a string."
                assert isinstance(
                    b.value.value, str
                ), "Dataclass attribute docstring is not a string."

                # Formatting
                docstring = inspect.cleandoc(b.value.value)
                docstring = ' '.join(docstring.split())

                field_docstrings[a.target.id] = docstring

        # recurse on parent class
        base_classes = src_cfg_class.__bases__
        if len(base_classes) > 0:
            parent_class = base_classes[0]
            if parent_class.__name__ not in builtins.__dict__:
                field_docstrings.update(self._get_field_docstrings(base_classes[0]))

        return field_docstrings


def _mfsdp_v2_disables_pipeline_output_dealloc(args) -> bool:
    """Whether the pipeline-output pseudo-free must stay disabled for ``args``.

    Megatron-FSDP v2 registers a full-backward hook on every FSDP module, and
    PyTorch delivers ``grad_output`` to that hook by wrapping the module output
    in ``BackwardHookFunction``, whose forward returns its inputs. The pipeline
    stage output therefore becomes an autograd view of the module's own output,
    and ``deallocate_output_tensor()`` must not pseudo-free it: the base tensor
    owns the storage and keeps it alive, so the swap would reclaim no memory.
    Disable the optimization for this configuration instead of aborting on the
    view guard.
    """
    return bool(
        getattr(args, 'use_megatron_fsdp', False) and getattr(args, 'megatron_fsdp_version', 1) == 2
    )


def _wide_residual_config_from_args(args: Namespace) -> WideResidualConfig | None:
    """Build the optional nested wide-residual config from flat training arguments."""

    num_streams = getattr(args, 'wide_residual_num_streams', None)
    control_defaults = {
        'wide_residual_streamwise_sigmoid_init_scale': 0.01,
        'wide_residual_learned_retention': False,
        'wide_residual_retention_init': 0.999,
        'wide_residual_retention_max_forget': 0.10,
    }
    if num_streams is None:
        nondefault_controls = [
            name
            for name, default in control_defaults.items()
            if getattr(args, name, default) != default
        ]
        if nondefault_controls:
            options = ', '.join('--' + name.replace('_', '-') for name in nondefault_controls)
            raise ValueError(f'{options} require --wide-residual.')
        return None

    return WideResidualConfig(
        num_streams=num_streams,
        streamwise_sigmoid_init_scale=getattr(
            args, 'wide_residual_streamwise_sigmoid_init_scale', 0.01
        ),
        learned_retention=getattr(args, 'wide_residual_learned_retention', False),
        retention_init=getattr(args, 'wide_residual_retention_init', 0.999),
        retention_max_forget=getattr(args, 'wide_residual_retention_max_forget', 0.10),
    )


def uses_legacy_yaml(args: Namespace) -> bool:
    """Return whether arguments use the legacy nested YAML schema."""
    return getattr(args, "yaml_cfg", None) is not None and not getattr(
        args, "_yaml_cfg_as_args", False
    )


def _triton_autotune_config_from_args(args: Namespace) -> AutotunePolicy:
    """Build the Triton autotune policy from the ``--triton-autotune-*`` arguments.

    A legacy nested YAML configuration replaces those arguments and sets the same fields in
    an optional top-level ``triton_autotune`` section.
    """
    if not uses_legacy_yaml(args):
        return _default_config_from_args(AutotunePolicy, args, prefix='triton_autotune')
    # A YAML namespace only has the sections that the file sets.
    section = getattr(args, 'triton_autotune', None)
    if section is None:
        return AutotunePolicy()
    if isinstance(section, types.SimpleNamespace):
        section = vars(section)
    if not isinstance(section, dict):
        raise TypeError('The triton_autotune YAML section must be a mapping.')
    section = dict(section)
    if isinstance(section.get('block_sizes'), types.SimpleNamespace):
        section['block_sizes'] = vars(section['block_sizes'])
    # Null YAML values fall back to defaults, and unknown or mistyped keys raise.
    return AutotunePolicy.from_mapping(section)


def _model_rng_config(args: Namespace) -> RNGConfig:
    """Use parsed RNG inputs only during bootstrap, before a run config exists."""
    from megatron.training.global_vars import get_run_config, is_run_config_initialized

    if is_run_config_initialized():
        cfg = get_run_config()
        return cfg.rng
    return _default_config_from_args(RNGConfig, args)


def core_transformer_config_from_args(args, config_class=None):
    """Build a transformer config from normalized arguments."""
    from megatron.core.activations import squared_relu
    from megatron.core.fusions.fused_bias_geglu import quick_gelu
    from megatron.core.quantization.utils import (
        kitchen_quantization_recipe_config,
        load_quantization_recipe,
    )
    from megatron.core.transformer import MLATransformerConfig
    from megatron.core.transformer.heterogeneous.heterogeneous_config import (
        HeterogeneousTransformerConfig,
    )

    # Config class.
    config_class = config_class or TransformerConfig

    if args.multi_latent_attention:
        config_class = MLATransformerConfig

    if args.heterogeneous_layers_config_path is not None:
        assert (
            not args.multi_latent_attention
        ), "Multi latent attention with heterogeneous layers is not supported."
        config_class = HeterogeneousTransformerConfig

    # Translate args to core transformer configuration
    kw_args = {}
    for f in dataclasses.fields(config_class):
        if hasattr(args, f.name):
            kw_args[f.name] = getattr(args, f.name)
    # Keep the physical row/pack bound separate from the dataset's truncation limit.
    # Existing scripts specifying only --seq-length retain their original execution width.
    if kw_args.get('max_seq_length_per_sample') is None:
        kw_args['max_seq_length_per_sample'] = args.seq_length
    kw_args['persist_layer_norm'] = not args.no_persist_layer_norm
    kw_args['deallocate_pipeline_outputs'] = not _mfsdp_v2_disables_pipeline_output_dealloc(args)
    kw_args['pipeline_dtype'] = args.params_dtype
    kw_args['batch_p2p_comm'] = not args.overlap_p2p_comm
    kw_args['num_moe_experts'] = args.num_experts
    if kw_args.get('hash_moe_vocab_size') is None:
        kw_args['hash_moe_vocab_size'] = args.vocab_size
    kw_args['rotary_interleaved'] = args.rotary_interleaved
    kw_args['num_layers_in_first_pipeline_stage'] = args.decoder_first_pipeline_num_layers
    kw_args['num_layers_in_last_pipeline_stage'] = args.decoder_last_pipeline_num_layers
    kw_args['fp8_param'] = args.fp8_param_gather
    kw_args['fp4_param'] = args.fp4_param_gather
    if args.swiglu:
        kw_args['activation_func'] = F.silu
        kw_args['gated_linear_unit'] = True
        kw_args['bias_activation_fusion'] = args.bias_swiglu_fusion
    else:
        kw_args['bias_activation_fusion'] = args.bias_gelu_fusion
    if args.squared_relu:
        assert not args.swiglu
        kw_args['activation_func'] = squared_relu
    elif args.quick_geglu:
        assert not args.swiglu
        kw_args['gated_linear_unit'] = True
        kw_args['activation_func'] = quick_gelu
    if args.init_method_xavier_uniform:
        kw_args['init_method'] = torch.nn.init.xavier_uniform_
        kw_args['scaled_init_method'] = torch.nn.init.xavier_uniform_
    if args.group_query_attention:
        kw_args['num_query_groups'] = args.num_query_groups
    else:
        kw_args['num_query_groups'] = None
    kw_args['config_logger_dir'] = args.config_logger_dir
    if args.rope_type is None:
        # Pop 'rope_type' to let the config class use the default value.
        kw_args.pop('rope_type', None)
    else:
        assert (
            args.multi_latent_attention or args.rope_type == 'rope'
        ), f'Common attention only support rope_type="rope", but got {args.rope_type}.'

    if len(args.cp_comm_type) == 1:
        kw_args['cp_comm_type'] = args.cp_comm_type[0]
    if args.hybrid_layer_pattern is not None:
        kw_args['is_hybrid_model'] = True
        from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols

        pattern = args.hybrid_layer_pattern
        has_dsv4_attention = any(
            symbol in pattern for symbol in (Symbols.WINDOW, Symbols.CSA, Symbols.HCA)
        )
        variant = getattr(args, 'experimental_attention_variant', None)
        if has_dsv4_attention:
            if variant not in (None, 'dsv4_hybrid'):
                raise ValueError(
                    "Hybrid C/H/W attention requires experimental_attention_variant='dsv4_hybrid', "
                    f"got {variant!r} for pattern {pattern!r}."
                )
            kw_args['experimental_attention_variant'] = 'dsv4_hybrid'
        elif variant is None and Symbols.DS_ATTENTION in pattern:
            kw_args['experimental_attention_variant'] = 'dsa'

        from megatron.training.models.deepseek_v4 import normalize_dsv4_hybrid_csa_compress_ratios

        normalize_dsv4_hybrid_csa_compress_ratios(args, kw_args, pattern)

    kw_args['inference_sampling_seed'] = args.seed

    # handle quantization config
    # NOTE: Kitchen arguments are only added to the namespace when
    # Kitchen library is available.
    if hasattr(args, "kitchen_config_file") and args.kitchen_config_file is not None:
        kw_args['use_kitchen'] = True
        kw_args['quant_recipe'] = load_quantization_recipe(args.kitchen_config_file)
    elif hasattr(args, 'kitchen_recipe_number') and args.kitchen_recipe_number is not None:
        kw_args['use_kitchen'] = True
        kw_args['quant_recipe'] = kitchen_quantization_recipe_config(args.kitchen_recipe_number)

    kw_args['moe_latent_size'] = args.moe_latent_size

    wide_residual = _wide_residual_config_from_args(args)
    if wide_residual is not None or 'wide_residual' not in kw_args:
        kw_args['wide_residual'] = wide_residual

    if args.te_precision_config_file:
        assert not 'quant_recipe' in kw_args, "Quantization recipe already configured."
        # TODO(kwyss): Prohibit fp8_params or fp4_params with this flexibility
        kw_args['quant_recipe'] = load_quantization_recipe(args.te_precision_config_file)

    if hasattr(args, "use_kitchen_attention"):
        kw_args['use_kitchen_attention'] = args.use_kitchen_attention
    if hasattr(args, "kitchen_attention_backend"):
        kw_args['kitchen_attention_backend'] = args.kitchen_attention_backend

    # Build config.
    config = config_class(**kw_args)

    _apply_yarn_config_from_args(config, args)
    _model_rng_config(args).finalize_model_config(config)

    # Return config.
    return config


def _apply_yarn_config_from_args(config, args) -> None:
    """Populate ``config.yarn_*`` attributes from args for non-MLA YaRN models.

    GPTModel's ``yarn`` branch and ``yarn_rotary_pos_embedding`` read these as
    dynamic attributes off the config (``getattr(config, "yarn_rotary_scaling_factor")``
    etc.) with no default, so the attributes must exist whenever
    ``position_embedding_type == 'yarn'``. The CLI exposes some of these without a
    ``yarn_`` prefix (``--rotary-scaling-factor``, ``--mscale``, ``--mscale-all-dim``),
    so the mapping is explicit. Pre-existing values on ``config`` (e.g. from YAML or a
    ModelOpt GPT-OSS builder) are preserved. Defaults mirror ``YarnRotaryEmbedding``.
    """
    if getattr(args, 'position_embedding_type', None) != 'yarn':
        return
    if getattr(args, 'multi_latent_attention', False):
        # MLATransformerConfig declares the unprefixed YaRN fields and its
        # attention path consumes them directly; do not shadow them here.
        return

    def _set(attr: str, value, default) -> None:
        if hasattr(config, attr):
            return
        setattr(config, attr, value if value is not None else default)

    _set('yarn_rotary_scaling_factor', args.rotary_scaling_factor, 1.0)
    _set('yarn_original_max_position_embeddings', args.yarn_original_max_position_embeddings, 4096)
    _set('yarn_beta_fast', args.yarn_beta_fast, 32.0)
    _set('yarn_beta_slow', args.yarn_beta_slow, 1.0)
    _set('yarn_mscale', args.mscale, 1.0)
    _set('yarn_mscale_all_dim', args.mscale_all_dim, 0.0)
    _set('yarn_correction_range_round_to_int', args.yarn_correction_range_round_to_int, True)


def _default_config_from_args(
    cls: type, args: Namespace, return_instance: bool = True, prefix: Optional[str] = None
) -> Any:
    """Create a config dataclass from the appropriate values in the `args` Namespace.

    This is generic, i.e. it will work if dataclass attribute names map 1-to-1 with
    names in `args`. Some classes might require additional logic. `prefix` matches
    arguments added by an `ArgumentGroupFactory` with the same prefix.
    """
    kwargs = {}
    for f in fields(cls):
        name = f.name if prefix is None else f"{prefix}_{f.name}"
        if f.init and hasattr(args, name):
            kwargs[f.name] = getattr(args, name)

    if return_instance:
        return cls(**kwargs)
    else:
        return kwargs


def resolve_tokenizer_vocab_size(cfg: PretrainConfigContainer | InferenceConfigContainer) -> None:
    """Bind tokenizer-derived vocabulary after runtime tokenizer construction.

    Final padded_vocab_size value is resolved by tokenizer initialization,
        and updated on cfg.tokenizer. including any CLI/checkpoint override.
        None is valid only when the model does not require a tokenizer-derived size.

    Args:
        cfg: Previously constructed run configuration. Explicit model
            vocabulary is preserved; only unresolved model sizes are bound.

    Raises:
        ValueError: A model's vocabulary remains unresolved.
    """
    padded_vocab_size = cfg.tokenizer.padded_vocab_size
    if cfg.model is not None and hasattr(cfg.model, "vocab_size") and cfg.model.vocab_size is None:
        if padded_vocab_size is None:
            raise ValueError('Model vocabulary must be resolved before model construction')
        cfg.model.vocab_size = padded_vocab_size
        cfg.model.should_pad_vocab = False


def dit_data_config_from_args(args):
    """Build a train-only raw dataset from one native --data-path root."""
    from megatron.training.config.dit import DiTDataConfig

    if args.mock_data:
        raise ValueError("DiT does not support --mock-data; provide --data-path")
    if args.full_validation:
        raise ValueError("DiT does not support --full-validation; set --eval-iters 0")
    if args.eval_iters:
        raise ValueError("Cached DiT data supports training only; set --eval-iters 0")
    if any(
        getattr(args, name, None) is not None
        for name in (
            "data_args_path",
            "train_data_path",
            "valid_data_path",
            "test_data_path",
            "per_split_data_args_path",
            "per_dataset_sequences_path",
        )
    ):
        raise ValueError(
            "DiT requires one --data-path root; alternate data sources are unsupported"
        )
    if args.split.replace(" ", "") != "1,0,0":
        raise ValueError("DiT supports training only; use --split 1,0,0")
    if (
        not isinstance(args.data_path, (list, tuple))
        or len(args.data_path) != 1
        or not isinstance(args.data_path[0], str)
        or not args.data_path[0].strip()
    ):
        raise ValueError("DiT requires exactly one nonempty root in --data-path")
    return DiTDataConfig(dataloader=dataloader_config_from_args(args), path=args.data_path[0])


def dit_noise_config_from_args(args):
    """Build timestep sampling and modality shifts independently of data geometry."""
    from megatron.core.models.dit.noise import DiTNoiseConfig

    return DiTNoiseConfig(
        timestep_distribution=args.dit_timestep_distribution,
        logit_mean=args.dit_logit_mean,
        logit_std=args.dit_logit_std,
        video_shift=args.dit_video_shift,
        audio_shift=args.dit_audio_shift,
    )


def dit_training_config_from_args(args):
    """Collect native loop settings and the DiT noise policy into the train section."""
    from megatron.training.config.dit import DiTTrainingConfig

    kwargs = _default_config_from_args(DiTTrainingConfig, args, return_instance=False)
    kwargs["noise"] = dit_noise_config_from_args(args)
    return DiTTrainingConfig(**kwargs)


def dit_config_from_args(args):
    """Construct model architecture/spec settings and check the FSDP runtime contract."""
    from megatron.training.models.dit import DiTModelConfig

    if args.use_torch_fsdp2:
        raise ValueError("DiT uses native Megatron-FSDP v2")
    if args.use_megatron_fsdp:
        if args.megatron_fsdp_version != 2 or args.ckpt_format != "fsdp_dtensor":
            raise ValueError("DiT MFSDP requires version 2 and --ckpt-format fsdp_dtensor")
    if (
        not isinstance(args.spec, (list, tuple))
        or len(args.spec) != 2
        or any(not isinstance(value, str) or not value for value in args.spec)
    ):
        raise ValueError("--spec must name MODULE FACTORY for a DiT module specification")
    transformer = core_transformer_config_from_args(args)
    model_spec = import_module(args.spec)
    metadata = getattr(model_spec, "metainfo", {})
    config_factory = metadata.get("config_factory") if isinstance(metadata, dict) else None
    if not callable(config_factory):
        raise ValueError("DiT --spec must provide metainfo['config_factory']")
    dit = config_factory(args, transformer)
    model = DiTModelConfig(
        transformer=transformer, dit=dit, model_spec=model_spec, seq_length=args.seq_length
    )
    model.validate()
    return model


def gpt_config_from_args(
    args: Namespace,
    config: TransformerConfig | None = None,
    model_config_cls: type = GPTModelConfig,
    *,
    vocab_size_from_tokenizer: bool = True,
) -> Any:
    """Create a GPTModelConfig (or a compatible subclass) from the `args` Namespace.

    `model_config_cls` lets callers reuse this same arg-derivation logic for
    subclasses that only override metadata (e.g. `builder`) and add no new fields,
    such as `ModelOptModelConfig`.

    ``vocab_size_from_tokenizer`` uses the tokenizer-derived padded vocabulary
    when padding is enabled. A size already resolved by CLI/checkpoint arguments
    takes precedence. Otherwise the vocabulary is bound during runtime setup.
    Set this to False to explicitly convert a raw ``args.vocab_size`` without
    waiting for tokenizer initialization.
    """
    assert issubclass(model_config_cls, GPTModelConfig)

    kwargs = {}
    if config is None:
        if uses_legacy_yaml(args):
            from megatron.training.yaml_arguments import core_transformer_config_from_yaml

            transformer_cfg = core_transformer_config_from_yaml(args, "language_model")
        else:
            transformer_cfg = core_transformer_config_from_args(args)
    else:
        transformer_cfg = config
    kwargs["transformer"] = transformer_cfg

    kwargs["tp_comm_overlap_cfg"] = getattr(args, "tp_comm_overlap_cfg", None)
    if args.spec is not None:
        kwargs["transformer_layer_spec"] = import_module(args.spec)

    kwargs["fp16_lm_cross_entropy"] = args.fp16_lm_cross_entropy
    kwargs["logit_dtype"] = getattr(args, "logit_dtype", None)
    kwargs["position_embedding_type"] = args.position_embedding_type
    kwargs["rotary_percent"] = args.rotary_percent
    kwargs["rotary_base"] = args.rotary_base
    kwargs["make_vocab_size_divisible_by"] = args.make_vocab_size_divisible_by
    kwargs["rope_scaling"] = args.use_rope_scaling
    kwargs["rope_scaling_factor"] = args.rope_scaling_factor

    kwargs["seq_len_interpolation_factor"] = args.rotary_seq_len_interpolation_factor
    kwargs["seq_length"] = args.max_position_embeddings
    kwargs["share_embeddings_and_output_weights"] = not args.untie_embeddings_and_output_weights

    # GPTModelConfig supports either automatically padding vocab size or using exact provided
    # vocab size via "should_pad_vocab" to support loading third-party checkpoints. Here,
    # that is just mapped to settings in args appropriately.
    padded_vocab_size = getattr(args, "padded_vocab_size", None)
    if padded_vocab_size is not None:
        kwargs["vocab_size"] = padded_vocab_size
        kwargs["should_pad_vocab"] = False
    else:
        if not (vocab_size_from_tokenizer and args.pad_vocab_size):
            assert (
                args.vocab_size is not None
            ), "Either --padded-vocab-size or --vocab-size must be specified."
        # With padding enabled, legacy tokenizer setup derives the model's
        # vocabulary from the tokenizer, even if --vocab-size was supplied.
        kwargs["vocab_size"] = (
            None if vocab_size_from_tokenizer and args.pad_vocab_size else args.vocab_size
        )
        kwargs["should_pad_vocab"] = True

    return model_config_cls(**kwargs)


def _hybrid_inference_stack_spec(spec: list[str], wide_residual: bool) -> ModuleSpec | None:
    """Return the inference_optimized counterpart of a HybridStack training --spec.

    Checkpoints record their training spec, which --use-checkpoint-args restores; its inference
    sibling keeps the layer types, e.g. gated_delta_product_stack_spec ->
    wide_residual_gated_delta_product_inference_stack_spec (GDP rather than Mamba). Aliases such
    as gdp_stack_spec resolve through the spec object they name. Returns None if the module
    defines no counterpart.
    """
    if len(spec) != 2:
        raise ValueError(f"--spec must name a module and a spec, got {spec}.")
    base_path, name = spec
    training_spec = import_module((base_path, name))
    module = importlib.import_module(base_path)
    # dir() and getattr() rather than vars(): a deprecated import path (megatron.core.ops._compat)
    # serves its names, private ones included, through module __getattr__, which answers no
    # dunder names.
    module_specs = {
        spec: getattr(module, spec)
        for spec in dir(module)
        if not (spec.startswith("__") and spec.endswith("__"))
    }
    aliases = sorted({alias for alias, value in module_specs.items() if value is training_spec})
    for alias in aliases or [name]:
        stem = alias.removeprefix("wide_residual_").replace("_inference_", "_")
        if not stem.endswith("_stack_spec"):
            continue
        candidate = stem.removesuffix("_stack_spec") + "_inference_stack_spec"
        if wide_residual:
            candidate = "wide_residual_" + candidate
        if isinstance(module_specs.get(candidate), ModuleSpec):
            return module_specs[candidate]
    return None


def hybrid_config_from_args(
    args: Namespace,
    config: TransformerConfig | None = None,
    model_config_cls: type = HybridModelConfig,
    *,
    vocab_size_from_tokenizer: bool = True,
) -> Any:
    """Create a HybridModelConfig (or a compatible subclass) from the `args` Namespace.

    `model_config_cls` lets callers reuse this same arg-derivation logic for
    subclasses that only override metadata (e.g. `builder`) and add no new fields,
    such as `ModelOptHybridModelConfig`.

    Vocabulary resolution follows ``gpt_config_from_args``: tokenizer-derived
    vocabulary is the default when padding is enabled, and an already resolved
    padded size takes precedence. Set ``vocab_size_from_tokenizer=False`` for
    explicit raw-vocabulary conversion without tokenizer initialization.
    """
    assert issubclass(model_config_cls, HybridModelConfig)

    kwargs = {}
    if config is None:
        transformer_cfg = core_transformer_config_from_args(args)
    else:
        transformer_cfg = config
    kwargs["transformer"] = transformer_cfg

    kwargs["tp_comm_overlap_cfg"] = getattr(args, "tp_comm_overlap_cfg", None)
    if transformer_cfg.transformer_impl == "inference_optimized":
        assert (
            not transformer_cfg.inference_fuse_tp_communication
        ), "inference_fuse_tp_communication is not supported for HybridModel"
        if args.spec is not None:
            hybrid_stack_spec = _hybrid_inference_stack_spec(
                args.spec, wide_residual=transformer_cfg.wide_residual is not None
            )
            if hybrid_stack_spec is None:
                warnings.warn(
                    f"No inference_optimized counterpart of --spec {args.spec}; using the "
                    "default hybrid inference stack spec."
                )
            else:
                kwargs["hybrid_stack_spec"] = hybrid_stack_spec
    elif args.spec is not None:
        hybrid_stack_spec = import_module(args.spec)
        if not isinstance(hybrid_stack_spec, ModuleSpec):
            raise TypeError("--spec must refer to a static ModuleSpec for HybridModel.")
        kwargs["hybrid_stack_spec"] = hybrid_stack_spec

    kwargs["fp16_lm_cross_entropy"] = args.fp16_lm_cross_entropy
    kwargs["logit_dtype"] = getattr(args, "logit_dtype", None)
    kwargs["hybrid_layer_pattern"] = args.hybrid_layer_pattern
    kwargs["position_embedding_type"] = args.position_embedding_type
    kwargs["rotary_percent"] = args.rotary_percent
    kwargs["rotary_base"] = args.rotary_base
    kwargs["make_vocab_size_divisible_by"] = args.make_vocab_size_divisible_by

    kwargs["seq_len_interpolation_factor"] = args.rotary_seq_len_interpolation_factor
    kwargs["seq_length"] = args.max_position_embeddings
    kwargs["share_embeddings_and_output_weights"] = not args.untie_embeddings_and_output_weights

    # HybridModelConfig supports either automatically padding vocab size or using exact provided
    # vocab size via "should_pad_vocab" to support loading third-party checkpoints. Here,
    # that is just mapped to settings in args appropriately.
    padded_vocab_size = getattr(args, "padded_vocab_size", None)
    if padded_vocab_size is not None:
        kwargs["vocab_size"] = padded_vocab_size
        kwargs["should_pad_vocab"] = False
    else:
        if not (vocab_size_from_tokenizer and args.pad_vocab_size):
            assert (
                args.vocab_size is not None
            ), "Either --padded-vocab-size or --vocab-size must be specified."
        kwargs["vocab_size"] = (
            None if vocab_size_from_tokenizer and args.pad_vocab_size else args.vocab_size
        )
        kwargs["should_pad_vocab"] = True

    return model_config_cls(**kwargs)


def tokenizer_config_from_args(args: Namespace) -> TokenizerConfig:
    if hasattr(args, "image_tag_type"):
        return _default_config_from_args(MultiModalTokenizerConfig, args)
    else:
        return _default_config_from_args(TokenizerConfig, args)


def profiling_config_from_args(args: Namespace) -> ProfilingConfig:
    """Normalize legacy CLI/YAML profiling inputs at the configuration boundary."""
    # Legacy args retain these fields temporarily during the training-loop refactor;
    # ProfilingConfig is authoritative after construction.
    kwargs = _default_config_from_args(ProfilingConfig, args, return_instance=False)
    # The legacy CLI uses --profile as a master switch and selects one backend.
    if hasattr(args, "profile"):
        use_pytorch = kwargs.get("use_pytorch_profiler", False)
        kwargs["use_nsys_profiler"] = args.profile and not use_pytorch
        kwargs["use_pytorch_profiler"] = args.profile and use_pytorch
    return ProfilingConfig(**deepcopy(kwargs))


def model_config_from_args(
    args: Namespace,
    *,
    model_config_cls: (
        type[ModelConfig | BertModelConfig | T5ModelConfig | LLaVAModelConfig | MimoBuildConfig]
        | None
    ) = None,
) -> ModelConfig | BertModelConfig | T5ModelConfig | LLaVAModelConfig | MimoBuildConfig:
    """Build a model-family config at the CLI boundary.

    BERT, T5, LLaVA, and MIMO applications select their config class explicitly.
    Decoder-only callers use the existing GPT/Hybrid adapters. Model construction
    remains independent: an explicit provider callback is retained by pretrain.
    Add a dedicated <model>_config_from_args adapter for model-specific handling;
    keep the shared field mapping below independent of individual model families.
    """
    if model_config_cls is None:
        model_config_cls = (
            HybridModelConfig
            if getattr(args, "hybrid_layer_pattern", None) is not None
            else GPTModelConfig
        )
    if issubclass(model_config_cls, GPTModelConfig):
        return gpt_config_from_args(args, model_config_cls=model_config_cls)
    if issubclass(model_config_cls, HybridModelConfig):
        return hybrid_config_from_args(args, model_config_cls=model_config_cls)
    if issubclass(model_config_cls, BertModelConfig):
        return bert_config_from_args(args, model_config_cls=model_config_cls)
    if issubclass(model_config_cls, T5ModelConfig):
        return t5_config_from_args(args, model_config_cls=model_config_cls)
    if issubclass(model_config_cls, LLaVAModelConfig):
        return llava_config_from_args(args, model_config_cls=model_config_cls)
    return model_config_cls(**_model_config_kwargs_from_args(args, model_config_cls))


def t5_config_from_args(
    args: Namespace, model_config_cls: type[T5ModelConfig] = T5ModelConfig
) -> T5ModelConfig:
    """Resolve the T5 execution width from the encoder and decoder widths at the CLI boundary."""
    kwargs = _model_config_kwargs_from_args(args, model_config_cls)
    if getattr(args, "max_seq_length_per_sample", None) is None:
        lengths = [
            length
            for length in (args.encoder_seq_length, args.decoder_seq_length)
            if length is not None
        ]
        if lengths:
            kwargs["transformer"].max_seq_length_per_sample = max(lengths)
    return model_config_cls(**kwargs)


def llava_config_from_args(
    args: Namespace, model_config_cls: type[LLaVAModelConfig] = LLaVAModelConfig
) -> LLaVAModelConfig:
    """Legacy VLM launchers name the language execution width --decoder-seq-length."""
    kwargs = _model_config_kwargs_from_args(args, model_config_cls)
    if (
        getattr(args, "max_seq_length_per_sample", None) is None
        and args.decoder_seq_length is not None
    ):
        kwargs["transformer"].max_seq_length_per_sample = args.decoder_seq_length
    return model_config_cls(**kwargs)


def bert_config_from_args(
    args: Namespace, model_config_cls: type[BertModelConfig] = BertModelConfig
) -> BertModelConfig:
    """Resolve the BERT layer spec and shared model fields at the CLI boundary."""
    from megatron.core.models.bert.bert_layer_specs import bert_layer_local_spec

    kwargs = _model_config_kwargs_from_args(args, model_config_cls)
    if args.spec is not None:
        kwargs["transformer_layer_spec"] = (
            bert_layer_local_spec if args.spec[0] == "local" else import_module(args.spec)
        )
    bound = kwargs["transformer"].max_seq_length_per_sample
    if args.seq_length is not None and bound != args.seq_length:
        raise ValueError(
            "The BERT callback emits fixed-width rows: --max-seq-length-per-sample "
            "must equal --seq-length"
        )
    return model_config_cls(**kwargs)


def _model_config_kwargs_from_args(args: Namespace, model_config_cls: type) -> dict[str, Any]:
    """Map common CLI fields without applying model-specific policies."""
    if uses_legacy_yaml(args):
        from megatron.training.yaml_arguments import core_transformer_config_from_yaml

        transformer = core_transformer_config_from_yaml(args, "language_model")
    else:
        transformer = core_transformer_config_from_args(args)
    vocab_size = getattr(args, "padded_vocab_size", None)
    if vocab_size is None and not args.pad_vocab_size:
        vocab_size = args.vocab_size
    kwargs = _default_config_from_args(model_config_cls, args, return_instance=False)
    aliases = dict(
        transformer=transformer,
        seq_length=args.max_position_embeddings,
        vocab_size=vocab_size,
        should_pad_vocab=False,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        rope_scaling=args.use_rope_scaling,
        seq_len_interpolation_factor=args.rotary_seq_len_interpolation_factor,
        img_h=getattr(args, "img_h", getattr(args, "image_size", 224)),
        img_w=getattr(args, "img_w", getattr(args, "image_size", 224)),
        drop_vision_class_token=getattr(args, "disable_vision_class_token", False),
        freeze_language_model=getattr(args, "freeze_LM", False),
        freeze_vision_model=getattr(args, "freeze_ViT", False),
    )
    model_fields = {f.name for f in fields(model_config_cls) if f.init}
    kwargs.update({name: value for name, value in aliases.items() if name in model_fields})
    return kwargs


def checkpoint_config_from_args(args: Namespace) -> CheckpointConfig:
    """Build the checkpoint section from the argparse namespace.

    One translation for the training container, the inference container and the parse-time base
    load of ``--use-checkpoint-args``. The four ``--no-*`` flags and the two ``ckpt_fully_parallel_*``
    dests are folded here; a namespace without them (an args-only entry point) keeps the field
    defaults. The CLI alias wins over a same-named field when a namespace carries both.
    """
    kwargs = _default_config_from_args(CheckpointConfig, args, return_instance=False)
    for name in ("save_optim", "save_rng", "load_optim", "load_rng"):
        if hasattr(args, f"no_{name}"):
            kwargs[name] = not getattr(args, f"no_{name}")
    for name in ("fully_parallel_save", "fully_parallel_load"):
        if hasattr(args, f"ckpt_{name}"):
            kwargs[name] = getattr(args, f"ckpt_{name}")
    return CheckpointConfig(**kwargs)


def project_checkpoint_policy(
    args: Namespace, checkpoint: CheckpointConfig, **overrides: Any
) -> Namespace:
    """The inverse of ``checkpoint_config_from_args``: a shallow copy of ``args`` whose
    checkpoint-owned names reflect ``checkpoint``, with ``overrides`` (field name to value) in
    place of the section's values: the directory and format of a conversion save.

    Used for the argument namespace persisted in a checkpoint, so that saved arguments describe
    the policy that produced the file; neither the live namespace nor the section is written.

    This reverse projection exists for two reasons, and goes when they do: six argument dests
    differ from their field names (the ``--no-*`` flags and the ``ckpt_fully_parallel_*`` dests),
    and checkpoints still persist ``args``, which this loader (for checkpoints without a saved
    section), older trees and Megatron-Bridge's compatibility reader consult.
    """
    missing = object()
    aliased_fields = frozenset(
        (
            "save_optim",
            "save_rng",
            "load_optim",
            "load_rng",
            "fully_parallel_save",
            "fully_parallel_load",
        )
    )
    unknown = set(overrides) - {item.name for item in fields(CheckpointConfig)}
    if unknown:
        raise TypeError(f"not checkpoint fields: {sorted(unknown)}")
    values = {item.name: getattr(checkpoint, item.name) for item in fields(CheckpointConfig)}
    values.update(overrides)
    projected = copy.copy(args)
    defaults = {item.name: item.default for item in fields(CheckpointConfig)}
    for item in fields(CheckpointConfig):
        value = values[item.name]
        if item.name in aliased_fields:
            # A namespace built in Python may carry the canonical name; it follows the policy.
            # The CLI spellings are handled below.
            if hasattr(args, item.name):
                setattr(projected, item.name, value)
            continue
        # A field with no CLI flag (most_recent_k) is added only when it departs from its default.
        if hasattr(args, item.name) or value != item.default:
            setattr(projected, item.name, value)
    # An alias that already agrees with the policy keeps its spelling (an unset store_true flag
    # is None, not False), so a CLI run's saved arguments are byte-identical to the parsed ones.
    # A namespace with neither spelling gets the alias when the value departs from the default,
    # which is what the factory would otherwise reconstruct.
    for name in ("save_optim", "save_rng", "load_optim", "load_rng"):
        alias, value = f"no_{name}", values[name]
        if hasattr(args, alias):
            if bool(getattr(args, alias)) != (not value):
                setattr(projected, alias, not value)
        elif not hasattr(args, name) and value != defaults[name]:
            setattr(projected, alias, not value)
    for name in ("fully_parallel_save", "fully_parallel_load"):
        alias, value = f"ckpt_{name}", values[name]
        if hasattr(args, alias):
            if getattr(args, alias) != value:
                setattr(projected, alias, value)
        elif not hasattr(args, name) and value != defaults[name]:
            setattr(projected, alias, value)
    use_dist_ckpt = values["ckpt_format"] != "torch"
    if getattr(args, "use_dist_ckpt", missing) != use_dist_ckpt:
        projected.use_dist_ckpt = use_dist_ckpt
    return projected


# args attribute -> Megatron Core GPTDatasetConfig field, as the legacy entry-point factories read
# them. The fields the container writes (layout, validation flags) are listed separately.
_DATASET_FIELD_SOURCES = {
    "random_seed": "seed",
    "sequence_length": "seq_length",
    "split": "split",
    "num_dataset_builder_threads": "num_dataset_builder_threads",
    "path_to_cache": "data_cache_path",
    "mmap_bin_files": "mmap_bin_files",
    "reset_position_ids": "reset_position_ids",
    "reset_attention_mask": "reset_attention_mask",
    "eod_mask_loss": "eod_mask_loss",
    "create_attention_mask": "create_attention_mask_in_dataloader",
    "object_storage_cache_path": "object_storage_cache_path",
    "mid_level_dataset_surplus": "mid_level_dataset_surplus",
    "allow_ambiguous_pad_tokens": "allow_ambiguous_pad_tokens",
    "fast_cache_load": "dataloader_fast_cache_load",
    "defer_npy_index_mmap": "dataloader_defer_npy_index_mmap",
    "inter_document_masking": "dataloader_inter_document_masking",
    "sft_mock_dataset_config_json": "sft_mock_dataset_config_json",
    "varlen_mock_dataset_config_json": "varlen_mock_dataset_config_json",
    "varlen_sbhd_validation": "varlen_sbhd_validation",
}


def requested_dataset_family(args: Namespace) -> str:
    """The dataset family the legacy flags select: --sft, else --use-varlen-dataset, else
    --fim-data, else gpt, the precedence of the legacy providers. --sft with --use-varlen-dataset
    is rejected as ``validate_args`` rejects it; several family flags warn which one wins."""
    selected = [
        family
        for family, flag in (("sft", "sft"), ("varlen", "use_varlen_dataset"), ("fim", "fim_data"))
        if getattr(args, flag, False)
    ]
    if "sft" in selected and "varlen" in selected:
        raise ValueError(
            "--use-varlen-dataset and --sft are mutually exclusive; both select the "
            "packed-sequence dataset family. Pick one."
        )
    if len(selected) > 1:
        warn_rank_0(f"{selected} were all requested; '{selected[0]}' wins, as in the providers.")
    return selected[0] if selected else "gpt"


def _resolve_data_sources(args: Namespace):
    """``(blend, blend_per_split, sequences_per_dataset)`` from the legacy path arguments.

    ``--mock-data`` next to a file-backed source is rejected here: ``validate_args`` counts only the
    inline path spellings, and no entry point could build that combination.
    """
    from megatron.training.utils import get_blend_and_blend_per_split

    file_backed = (
        getattr(args, "data_args_path", None) is not None
        or getattr(args, "per_split_data_args_path", None) is not None
    )
    if getattr(args, "mock_data", False) and file_backed:
        raise ValueError("A single data source must be provided in training mode, else None")
    blend, blend_per_split = get_blend_and_blend_per_split(args)
    sequences_per_dataset = None
    path = getattr(args, "per_dataset_sequences_path", None)
    if path is not None:
        with open(path, "r") as f:
            sequences_per_dataset = json.load(f)
    return blend, blend_per_split, sequences_per_dataset


def gpt_data_config_from_args(args: Namespace) -> DataConfig:
    """Build ``cfg.data`` for a GPT entry point from the legacy arguments.

    One factory for ``pretrain_gpt.py``, ``pretrain_hybrid.py``, ``pretrain_hybrid_flex.py`` and
    ``tools/prepare_cache.py``: every data argument is forwarded to the dataset config. The data
    paths are resolved into ``blend`` / ``blend_per_split``, the sequences file into
    ``sequences_per_dataset``, the five ``--fim-*-token`` flags into ``fim_extra_tokens``, and the
    dataset class follows the family flags with the legacy precedence (``--sft``, else
    ``--use-varlen-dataset``, else ``--fim-data``, else gpt; ``--mock-data`` selects the family's
    mock class); with no data source and no ``--mock-data`` the mock class is selected where the
    family has one (with a warning), as Megatron-Bridge does. What an entry point cannot build it
    rejects itself (``pretrain_hybrid_flex.py``: varlen; the cache tool: mock, sft and fim).

    ``random_seed`` is the section's own setting, filled from ``--seed`` and saved with the section
    (independent of ``cfg.rng.seed`` after construction, as in Megatron-Bridge). The layout and
    validation fields the container writes at ``finalize()`` (``CONTAINER_WRITTEN_FIELDS``) are left
    unset. Offline cache preparation supplies its target layout locally in ``tools/prepare_cache.py``.
    The returned config has no tokenizer: ``DataConfig.bind_tokenizer`` binds the run's and runs
    Megatron Core's ``validate()``.
    """
    family = requested_dataset_family(args)
    blend, blend_per_split, sequences_per_dataset = _resolve_data_sources(args)
    has_source = blend is not None or (blend_per_split is not None and any(blend_per_split))
    mock_requested = bool(getattr(args, "mock_data", False))
    dataset_type = dataset_type_from_family(family, mock=False)
    if mock_requested or not has_source:
        mock_class = dataset_type_from_family(family, mock=True)
        if mock_class is not None:
            dataset_type = mock_class
            if not mock_requested:
                warn_rank_0(
                    f"No data source is declared; building the mock {family} dataset "
                    f"({mock_class.__name__})."
                )
        # Otherwise (fim) the real class stays and DataConfig.validate() reports the missing source.

    config_cls = {
        "gpt": GPTDatasetConfig,
        "fim": GPTFIMDatasetConfig,
        "sft": SFTDatasetConfig,
        "varlen": GPTDatasetConfig,
    }[family]
    kwargs: dict[str, Any] = {
        field_name: deepcopy(getattr(args, source))
        for field_name, source in _DATASET_FIELD_SOURCES.items()
    }
    kwargs["blend"] = blend
    kwargs["blend_per_split"] = blend_per_split
    kwargs["sequences_per_dataset"] = sequences_per_dataset
    if family == "sft":
        kwargs["sft_loss_log_mode"] = args.sft_loss_log_mode
    if family == "fim":
        kwargs.update(
            fim_rate=args.fim_rate,
            fim_spm_rate=args.fim_spm_rate,
            fim_extra_tokens={
                "prefix": args.fim_prefix_token,
                "middle": args.fim_middle_token,
                "suffix": args.fim_suffix_token,
                "pad": args.fim_pad_token,
                "eod": args.fim_eod_token,
            },
            fim_split_sample=args.fim_split_sample,
            fim_fragment_rate=args.fim_fragment_rate,
            fim_no_prefix=args.fim_no_prefix,
        )
        dataset = GPTFIMDatasetConfig(**kwargs)
    else:
        dataset = config_cls(**kwargs)
    return DataConfig(
        dataset=dataset, dataloader=dataloader_config_from_args(args), dataset_type=dataset_type
    )


def dataloader_config_from_args(args: Namespace) -> DataloaderConfig:
    """Loader settings from the legacy arguments (every entry point carries them)."""
    return deepcopy(_default_config_from_args(DataloaderConfig, args))


def get_megatron_ddp_config(
    args: Namespace, *, use_torch_fsdp2: bool
) -> DistributedDataParallelConfig:
    """Return an MCore DDPConfig from the argparse arguments."""

    if use_torch_fsdp2:
        reshard_after_forward = getattr(args, "torch_fsdp2_reshard_after_forward", True)
        return TorchFullyShardedDataParallelConfig(
            reshard_after_forward=reshard_after_forward,
            fp8_param_gather=getattr(args, "fp8_param_gather", False),
            fp4_param_gather=getattr(args, "fp4_param_gather", False),
        )
    else:
        kwargs = {}
        for f in dataclasses.fields(DistributedDataParallelConfig):
            if hasattr(args, f.name):
                kwargs[f.name] = getattr(args, f.name)
        # Expert wgrad overlap delays TE's expert weight gradients to backward_dw().
        # Enable DDP's module hooks so they clear param.grad before the next iteration.
        if getattr(args, "overlap_dispatch_backward_with_experts_wgrad", False):
            kwargs["delay_wgrad_compute"] = True
        kwargs["grad_reduce_in_fp32"] = args.accumulate_allreduce_grads_in_fp32
        kwargs["check_for_nan_in_grad"] = args.check_for_nan_in_loss_and_grad
        kwargs["check_for_large_grads"] = args.check_for_large_grads
        kwargs["num_buckets"] = args.ddp_num_buckets
        kwargs["bucket_size"] = args.ddp_bucket_size
        kwargs["pad_buckets_for_high_nccl_busbw"] = args.ddp_pad_buckets_for_high_nccl_busbw
        kwargs["reduce_scatter_with_fp32_accumulation"] = (
            args.ddp_reduce_scatter_with_fp32_accumulation
        )
        kwargs["param_name_patterns_for_fp32_local_accumulation"] = tuple(
            args.ddp_param_name_patterns_for_fp32_local_accumulation
        )
        kwargs["average_in_collective"] = args.ddp_average_in_collective
        # Megatron-FSDP arguments.
        kwargs["megatron_fsdp_main_params_dtype"] = args.megatron_fsdp_main_params_dtype
        kwargs["megatron_fsdp_main_grads_dtype"] = args.megatron_fsdp_main_grads_dtype
        kwargs["megatron_fsdp_grad_comm_dtype"] = args.megatron_fsdp_grad_comm_dtype
        if args.use_megatron_fsdp and args.megatron_fsdp_version == 1:
            kwargs["megatron_fsdp_use_decoupled_grad"] = args.use_precision_aware_optimizer
        if args.use_megatron_fsdp and args.cuda_graph_impl != "none":
            # Run Megatron-FSDP in CUDA graph-safe mode. Avoids some graph-unsafe host-side
            # operations (such as pointer dereferencing) that can break CUDA graph replay.
            kwargs["megatron_fsdp_cuda_graph_mode"] = True
            if args.cuda_graph_impl == "full_iteration":
                # When using full-iteration CUDA graphs, Megatron-FSDP should not AG parameters
                # during start_param_sync(), which is called during the DistOpt.step(). This
                # causes an error when we wait() on a CUDA kernel launched in a stream beyond
                # the scope of the full-iter / FWD-BWD CUDA graph capture.
                kwargs["fsdp_all_gather_in_start_param_sync"] = False

        return DistributedDataParallelConfig(**kwargs)


def fault_tolerance_config_from_args(args: Namespace) -> FaultToleranceConfig:
    """Collect the flat legacy CLI settings into the FT section and optional injector."""
    config = _default_config_from_args(FaultToleranceConfig, args)
    injector = _default_config_from_args(FaultInjectorConfig, args)
    if any(getattr(injector, f.name) is not None for f in fields(FaultInjectorConfig)):
        config.fault_injector = injector
    return config


def offline_distillation_config_from_args(args: Namespace) -> OfflineDistillationConfig | None:
    """Translate the ``--logits-save-*`` / ``--logits-load-*`` flags into the run's section."""
    teacher_save = None
    student_load = None
    if getattr(args, "logits_save_directory", None) is not None:
        teacher_save = _default_config_from_args(LogitsSaveConfig, args, prefix="logits_save")
    if getattr(args, "logits_load_directory", None) is not None:
        student_load = _default_config_from_args(LogitsLoadConfig, args, prefix="logits_load")
    if teacher_save is None and student_load is None:
        return None
    config = OfflineDistillationConfig(teacher_save=teacher_save, student_load=student_load)
    config.validate()
    return config


def pretrain_cfg_container_from_args(
    args: Namespace,
    model_cfg=None,
    *,
    data_cfg: DataConfig | None = None,
    train_cfg: TrainingConfig | None = None,
) -> PretrainConfigContainer:
    """Build a PretrainConfigContainer from the argparse arguments.

    ``data_cfg`` is the ``data`` section; the GPT entry points pass
    ``gpt_data_config_from_args(args)``. Without it the section carries the loader
    settings only, for entry points whose datasets are built by their own callbacks (nothing
    dataset-related is validated, bound or read for them). A supplied train_cfg
    provides a specialized training section; otherwise TrainingConfig is built.
    """
    if data_cfg is None:
        data_cfg = DataConfig(dataloader=dataloader_config_from_args(args))

    if model_cfg is None:
        model_cfg = model_config_from_args(args)

    rerunsm_kwargs = _default_config_from_args(RerunStateMachineConfig, args, return_instance=False)
    rerunsm_kwargs["check_for_nan_in_loss"] = args.check_for_nan_in_loss_and_grad
    # Preserve the legacy CLI spelling; native configs use Core's canonical mode.
    if rerunsm_kwargs.get("rerun_mode") == "report_stats":
        warn_rank_0(
            "Prefer --rerun-mode report_determinism_stats over --rerun-mode report_stats "
            "for consistency with the naming in cfg.rerun_state_machine."
        )
        rerunsm_kwargs["rerun_mode"] = "report_determinism_stats"

    optim_cfg = _default_config_from_args(OptimizerConfig, args)
    ddp_config = get_megatron_ddp_config(
        args, use_torch_fsdp2=getattr(args, "use_torch_fsdp2", False)
    )

    training = (
        train_cfg if train_cfg is not None else _default_config_from_args(TrainingConfig, args)
    )
    if not getattr(args, "vision_pretraining", False):
        training.vision_pretraining_type = None

    cfg = PretrainConfigContainer(
        train=training,
        validation=_default_config_from_args(ValidationConfig, args),
        model=model_cfg,
        optimizer=optim_cfg,
        scheduler=_default_config_from_args(SchedulerConfig, args),
        data=data_cfg,
        ddp=ddp_config,
        dist=deepcopy(_default_config_from_args(DistributedInitConfig, args)),
        rng=_default_config_from_args(RNGConfig, args),
        logger=deepcopy(_default_config_from_args(LoggerConfig, args)),
        checkpoint=checkpoint_config_from_args(args),
        profiling=profiling_config_from_args(args),
        tokenizer=tokenizer_config_from_args(args),
        rl=_default_config_from_args(RLConfig, args),
        rerun_state_machine=RerunStateMachineConfig(**rerunsm_kwargs),
        straggler=_default_config_from_args(StragglerDetectionConfig, args),
        fault_tolerance=fault_tolerance_config_from_args(args),
        offline_distillation=offline_distillation_config_from_args(args),
    )

    return cfg


def inference_cfg_from_args(args: Namespace) -> InferenceSetupConfig:
    """Build an InferenceSetupConfig from the argparse arguments.

    InferenceSetupConfig field names map one-to-one onto the argparse ``dest`` names produced
    by ``_add_inference_args``, so this is a direct copy of the relevant values from ``args``.

    This builds the declarative/serializable inference config. To obtain the runtime engine
    config (``megatron.core.inference.config.InferenceConfig``), call
    ``inference_cfg_from_args(args).to_inference_config(model, ...)``.
    """
    return _default_config_from_args(InferenceSetupConfig, args)


def inference_cfg_container_from_args(
    args: Namespace, model_cfg=None, *, build_model_config: bool = True
) -> InferenceConfigContainer:
    """Build an InferenceConfigContainer from the argparse arguments.

    This mirrors ``pretrain_cfg_container_from_args`` but assembles only the configs that
    inference needs (no optimizer, scheduler, training, validation, DDP,
    rerun, or straggler configs). It is intended to be passed to ``initialize_megatron`` from inference entry points.

    Args:
        args: Parsed and validated argparse namespace (e.g. from ``parse_and_validate_args``).
        model_cfg: Optional pre-built model config. If None, a model config is constructed from
            ``args`` (a HybridModelConfig when ``--hybrid-layer-pattern`` is set, otherwise a
            GPTModelConfig).
        build_model_config: If False, leave model_cfg=None until the caller resolves
            its model inputs. Application-specific families pass model_cfg explicitly.
    """
    if model_cfg is None and build_model_config:
        model_cfg = model_config_from_args(args)

    cfg = InferenceConfigContainer(
        model=model_cfg,
        checkpoint=checkpoint_config_from_args(args),
        inference=inference_cfg_from_args(args),
        dist=deepcopy(_default_config_from_args(DistributedInitConfig, args)),
        rng=_default_config_from_args(RNGConfig, args),
        tokenizer=tokenizer_config_from_args(args),
        logger=deepcopy(_default_config_from_args(LoggerConfig, args)),
        profiling=profiling_config_from_args(args),
    )

    return cfg
