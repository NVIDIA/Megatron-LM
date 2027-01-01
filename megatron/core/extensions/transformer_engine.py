# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from __future__ import annotations

import copy
import dataclasses
import enum
import functools
import importlib
import inspect
import io
import os
import pickle
import re
import warnings
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, cast

import torch
import torch.nn.functional as F
from packaging.version import Version as PkgVersion
from torch import Tensor
from torch.nn.parameter import Parameter
from typing_extensions import override

from megatron.core.activation_policy.recompute.checkpointing import activation_recompute_context
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedStateDict
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.extensions.te_quantization import get_cached_custom_recipe
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.ops.collectives.ordered_reduce import use_ordered_tp_reduce
from megatron.core.ops.linear.ordered import tp_shard_row_linear
from megatron.core.ops.norm.torch_norm import LayerNormInterface
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.parallel_state import (
    TeardownStage,
    get_amax_reduction_group,
    get_context_parallel_group,
    get_hierarchical_context_parallel_groups,
    get_tensor_model_parallel_group,
    model_parallel_is_initialized,
    register_model_parallel_teardown,
)
from megatron.core.process_groups_config import (
    ProcessGroupCollection,
    amax_reduction_group,
    resolve_gtp_remat_group,
    warn_global_process_group_fallback,
)
from megatron.core.quantization.quant_config import QuantizationConfig
from megatron.core.quantization.utils import get_quant_config_or_none
from megatron.core.tensor_observation import suspend_tensor_observations
from megatron.core.tensor_parallel.layers import (
    _initialize_affine_weight_cpu,
    set_tensor_model_parallel_attributes,
)
from megatron.core.tensor_parallel.mappings import (
    gather_from_tensor_model_parallel_region,
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.tensor_parallel.random import (
    get_cuda_rng_tracker,
    get_data_parallel_rng_tracker_name,
    get_expert_parallel_rng_tracker_name,
)
from megatron.core.tensor_parallel.utils import divide
from megatron.core.transformer.custom_layers import batch_invariant_kernels as bi_kernels
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.module import is_first_microbatch_tracked
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import (
    check_te_flash_attention_4_window,
    ensure_metadata_has_dp_cp_group,
    is_layer_window_attention,
    make_sharded_tensors_for_checkpoint,
)
from megatron.core.typed_torch import copy_signature
from megatron.core.utils import (
    get_pg_rank,
    get_pg_size,
    get_te_version,
    get_tensor_model_parallel_group_if_none,
    is_te_min_version,
    is_torch_min_version,
)

# Token alignment required by TE's grouped-tensor and fused grouped-MLP kernels.
TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT = 256

try:
    import transformer_engine as te
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager, fp8_autocast, fp8_model_init

    try:
        from transformer_engine.pytorch.utils import mark_grouped_tensor as _te_mark_grouped_tensor
    except ImportError:
        _te_mark_grouped_tensor = None

    HAVE_TE = True
except ImportError:
    _te_mark_grouped_tensor = None
    if TYPE_CHECKING:
        # For type checking, treat transformer_engine as always available.
        import transformer_engine as te
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager, fp8_autocast

        HAVE_TE = True
    else:
        from unittest.mock import MagicMock

        te = MagicMock()
        HAVE_TE = False


def _get_te_linear_attention() -> type[torch.nn.Module] | None:
    """Return TE's GatedDeltaNetAttention (Gated DeltaNet) module, if available."""
    if not HAVE_TE:
        return None
    try:
        te_pytorch = importlib.import_module("transformer_engine.pytorch")
        importlib.import_module("transformer_engine.pytorch.attention.linear_attention.gdn")
        return te_pytorch.GatedDeltaNetAttention
    except (AttributeError, ImportError):
        return None


_TE_LINEAR_ATTENTION = _get_te_linear_attention()
HAVE_TE_GDN = _TE_LINEAR_ATTENTION is not None

_TE_CONFIG_TYPE_KEY = "transformer_engine_config_type"
_EXPERT_PARAMETER_NAME_PATTERN = re.compile(r"(weight|bias)\d*")


def _te_autocast_depth() -> int:
    """Return the nesting depth of Transformer Engine autocast contexts."""
    if is_te_min_version("2.15.0"):
        return FP8GlobalStateManager.quantization_state.autocast_depth
    if is_te_min_version("2.9.0"):
        return FP8GlobalStateManager.AUTOCAST_DEPTH
    return FP8GlobalStateManager.FP8_AUTOCAST_DEPTH


def _check_te_autocast_exited() -> None:
    """Refuse model-parallel teardown inside a Transformer Engine autocast context.

    On exit, an open context can reduce FP8 scaling statistics over its process group,
    which teardown destroys, and it reads the global state that teardown resets. A
    negative depth is accepted: in-process restart with NVIDIA Resiliency Extension
    resets TE before the interrupted main thread unwinds its autocast, whose exit then
    decrements the reset depth below zero.
    """
    if _te_autocast_depth() > 0:
        raise RuntimeError("Exit Transformer Engine autocast before destroying model parallelism.")


def _reset_te_global_state() -> None:
    """Drop TE's FP8 reduction groups and per-model tensor caches."""
    FP8GlobalStateManager.reset()


if HAVE_TE:
    register_model_parallel_teardown(TeardownStage.VALIDATE, _check_te_autocast_exited)
    register_model_parallel_teardown(TeardownStage.RESET_STATE, _reset_te_global_state)


def mark_grouped_tensor(*tensors: torch.Tensor | None) -> None:
    """Mark dynamic grouped tensors through TE, ignoring absent optional operands."""
    tensors_to_mark = tuple(tensor for tensor in tensors if tensor is not None)
    if not tensors_to_mark:
        return
    if _te_mark_grouped_tensor is None:
        raise RuntimeError(
            "Paged stashing requires Transformer Engine's mark_grouped_tensor utility."
        )
    _te_mark_grouped_tensor(*tensors_to_mark)


def is_grouped_tensor_marked(tensor: Any) -> bool:
    """Return whether a tensor carries Transformer Engine's grouped-tensor marker."""
    return hasattr(tensor, "grouped_tensor_scale_inv")


def propagate_te_grouped_tensor_marker(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Preserve TE's grouped-tensor marker across view/cast operations."""
    if is_grouped_tensor_marked(source):
        mark_grouped_tensor(target)
    return target


def _set_expert_parameter_attributes(
    module: torch.nn.Module, parallel_mode: Optional[str], use_expert_pgs: bool
) -> None:
    """Set process-group and tensor-partition metadata on an expert TE module.

    ``allreduce=False`` selects the expert topology, including EDP for gradient reduction.

    Weights and biases, including TEGroupedLinear's numbered parameters, are also marked as
    TP-partitioned according to ``parallel_mode``; row-parallel biases remain replicated.

    Any parameter which is partitioned along TP or ETP is marked with ``tensor_model_parallel``,
    which ensures that all shards contribute to the gradient norm.

    Args:
        module: Transformer Engine module whose direct parameters should be marked.
        parallel_mode: Tensor-parallel mode used by the module (``"column"``, ``"row"``, or None).
        use_expert_pgs: Whether to use EP/ETP/EGTP/EDP process groups instead of TP/CP/GTP/DP.
    """
    for name, param in module.named_parameters(recurse=False):
        param.allreduce = not use_expert_pgs

        name_match = _EXPERT_PARAMETER_NAME_PATTERN.fullmatch(name)
        parameter_kind = name_match.group(1) if name_match else None
        is_weight = parameter_kind == "weight"
        is_bias = parameter_kind == "bias"
        is_partitioned = parallel_mode in ("column", "row") and (
            is_weight or (parallel_mode == "column" and is_bias)
        )
        if is_weight or is_bias:
            param.tensor_model_parallel = is_partitioned
        if is_partitioned:
            param.partition_dim = 1 if parallel_mode == "row" else 0
            param.partition_stride = 1


class TransformerEngineConfigType(enum.Enum):
    """Configuration object types in config dictionary"""

    TEQuantizationParams = "TEQuantizationParams"


@dataclasses.dataclass
class TEQuantizationRecipe:
    """Class to capture options for opening an autocast context in forward"""

    fp8_quantization_recipe: Optional[Fp8Recipe] = None
    """
    An FP8 quantization override if the module should use FP8.
    If no FP8 or FP4 quantization is configured, the recipe is execution
    in high-precision (BF16).
    """
    fp4_quantization_recipe: Optional[Fp4Recipe] = None
    """
    An FP4 quantization override if the module should use FP4.
    If no FP8 or FP4 quantization is configured, the recipe is execution
    in high-precision (BF16).
    """

    recipe_attrs: Optional[Dict[str, Any]] = None
    """Attributes to set in the TE quantization recipe class."""
    custom_recipe_factory: Optional[str] = None
    """The path to a custom recipe factory if a custom Fp4 or Fp8 recipe is configured"""
    fp8_format: str = "e4m3"
    """A format to select from an FP8Recipe"""
    override_quantized_autocast: bool = True
    """
    If the quantization autocast context for a targeted module is enabled,
    whether to override it and change (or disable) the quantization recipe.
    """
    override_nonquantized_autocast: bool = False
    """
    If the quantization autocast context for a targeted module is not enabled,
    whether to override it and enable a quantization recipe.
    """
    tp_only_amax_red: bool = False
    """
    If an amax reduction is applicable, such as in per-tensor quantization recipe,
    whether to reduce only along TP groups.
    """
    inherit_model_init_context: bool = False
    """
    Whether parameter storage should always inherit the enclosing model-init context.
    Inference-optimized modules with matching global and per-module MXFP8 policies
    also inherit automatically when no storage or inheritance option is specified.
    """
    fp8_param: bool = False
    """
    Whether to cast initialized parameters to FP8. Defaults to BF16 storage unless
    ``inherit_model_init_context`` is enabled explicitly or resolved for inference.
    """
    fp4_param: bool = False
    """
    If cast the initialized parameters to fp4 precision and all-gather weights in FP4.
    """
    param_storage_follows_model_init: bool = False
    """
    With ``fp8_param`` or ``fp4_param``: store the parameters in this recipe's format only when
    the enclosing model-init context stores quantized parameters, and in high precision
    otherwise. A global policy that keeps some layers' parameters in high precision (such as
    ``first_last_layers_bf16``) then stays in control of whether a module stores quantized
    parameters, while this recipe chooses their format. For example, the non-expert linears of
    an FP4 model can store MXFP8 parameters without giving the BF16 first and last layers MXFP8
    parameters.
    """

    @classmethod
    def parse_from_config(
        cls, quant_config: Dict[Any, Any], *, auto_inherit_model_init_context: bool = False
    ) -> "TEQuantizationRecipe":
        """
        Parse config from quantization dictionary.
        """
        if quant_config.get("inherit_model_init_context", False) and any(
            field in quant_config
            for field in ("fp8_param", "fp4_param", "param_storage_follows_model_init")
        ):
            raise ValueError(
                "inherit_model_init_context cannot be combined with fp8_param, fp4_param or "
                "param_storage_follows_model_init."
            )
        kwargs = {}
        class_keys = cls.get_config_keys()
        for field in class_keys:
            if field in quant_config:
                kwargs[field] = quant_config[field]
        for field in quant_config:
            if field not in class_keys:
                raise ValueError(f"Field '{field}' not valid for this configuration.")
        # Resolve inference defaults while omission is still distinguishable from
        # explicit false. Only modify the constructor kwargs, not the shared recipe.
        if (
            auto_inherit_model_init_context
            and quant_config.get("fp8_quantization_recipe") == Fp8Recipe.mxfp8
            and not any(
                field in quant_config
                for field in ("fp8_param", "fp4_param", "inherit_model_init_context")
            )
        ):
            kwargs["inherit_model_init_context"] = True
        instance = TEQuantizationRecipe(**kwargs)
        if not isinstance(instance.fp8_param, bool):
            raise ValueError("fp8_param must be a bool (true or false).")
        if not isinstance(instance.param_storage_follows_model_init, bool):
            raise ValueError("param_storage_follows_model_init must be a bool (true or false).")
        if instance.fp8_quantization_recipe == Fp8Recipe.delayed:
            raise ValueError("Delayed scaling not in scope of te per-module quantization config.")
        if (
            instance.fp8_quantization_recipe is not None
            and instance.fp4_quantization_recipe is not None
        ):
            raise ValueError("fp8 and fp4 quantization settings are mutually exclusive.")
        if (
            instance.fp8_quantization_recipe == Fp8Recipe.custom
            or instance.fp4_quantization_recipe == Fp4Recipe.custom
        ):
            if instance.custom_recipe_factory is None:
                raise ValueError("custom fp8 or fp4 recipe requires custom_recipe_factory")
            if instance.fp8_param or instance.fp4_param:
                raise ValueError(
                    "Per-module custom recipes do not yet support quantized parameter storage."
                )
        return instance

    @classmethod
    def get_config_keys(cls) -> Set[str]:
        """Get expected keys from the dataclass fields."""
        return {field.name for field in dataclasses.fields(cls)}


@dataclasses.dataclass
class TEQuantizationParams:
    """Class to capture precision options for training and evaluation."""

    training_recipe: TEQuantizationRecipe
    """Precision override for when self.training is True"""
    evaluation_recipe: Optional[TEQuantizationRecipe]
    """
    Precision override for when self.training is False.
    If None, training_recipe is used.
    """

    @staticmethod
    def parse_from_config(
        quant_config: QuantizationConfig, *, model_config: TransformerConfig | None = None
    ) -> "TEQuantizationParams":
        """Parses quantization config for a layer or throw an error."""
        config = quant_config.config
        # Training retains its existing BF16 storage default. The optimized
        # inference backend needs MXFP8 storage to select its MXFP8 kernels.
        auto_inherit_model_init_context = (
            model_config is not None
            and model_config.transformer_impl == "inference_optimized"
            and bool(model_config.fp8)
            and model_config.fp8_recipe == Fp8Recipe.mxfp8
            and model_config.fp8_param
        )
        try:
            config_type = TransformerEngineConfigType(config[_TE_CONFIG_TYPE_KEY])
        except KeyError:
            raise ValueError(
                f"TransformerEngine config dictionary must have '{_TE_CONFIG_TYPE_KEY}' key."
            )
        except ValueError:
            raise ValueError(f"Unsupported config type '{config[_TE_CONFIG_TYPE_KEY]}'.")

        if config_type == TransformerEngineConfigType.TEQuantizationParams:
            if 'training_recipe' not in config.keys():
                raise ValueError(
                    "TransformerEngine config dictionary must have 'training_recipe' key"
                )
            training_recipe = TEQuantizationRecipe.parse_from_config(
                config['training_recipe'],
                auto_inherit_model_init_context=auto_inherit_model_init_context,
            )
            if 'evaluation_recipe' not in config.keys():
                evaluation_recipe = None
                assert len(config.keys()) == 2
            else:
                evaluation_recipe = TEQuantizationRecipe.parse_from_config(
                    config['evaluation_recipe'],
                    auto_inherit_model_init_context=auto_inherit_model_init_context,
                )
                assert len(config.keys()) == 3
            return TEQuantizationParams(
                training_recipe=training_recipe, evaluation_recipe=evaluation_recipe
            )
        else:
            raise NotImplementedError(f"Unhandled configuration type {config_type}")


def _is_te_custom_recipe(recipe) -> bool:
    """Return whether ``recipe`` is a Transformer Engine ``CustomRecipe`` instance."""
    custom_recipe_cls = getattr(te.common.recipe, "CustomRecipe", None) if HAVE_TE else None
    return custom_recipe_cls is not None and isinstance(recipe, custom_recipe_cls)


def _te_custom_recipe_has_delayed_state(fp8_meta) -> bool:
    """Whether a custom recipe's factory actually produced delayed-scaling quantizer state."""
    try:
        from transformer_engine.pytorch.module.base import _has_delayed_scaling_state
    except ImportError:
        # Older TE cannot report this; assume stateless rather than warn on every save.
        return False
    try:
        return bool(_has_delayed_scaling_state(fp8_meta))
    except Exception:  # pylint: disable=broad-except
        return False


def _raise_if_custom_recipe_delayed_state(fp8_meta, module_name: Optional[str]) -> None:
    """Reject delayed-scaling state from a custom recipe on a grouped linear.

    Grouped linears are checkpointed per GEMM, and that split cannot carry a custom recipe's
    delayed-scaling amax history and scales. Saving would silently restart them on resume, so
    fail as soon as the factory has produced such state, before any checkpoint is written.
    """
    if not _is_te_custom_recipe(fp8_meta.get("recipe")):
        return
    if not _te_custom_recipe_has_delayed_state(fp8_meta):
        return
    where = f" '{module_name}'" if module_name else ""
    raise RuntimeError(
        f"The custom recipe's quantizer factory returned delayed-scaling quantizers for grouped "
        f"linear{where}. Their amax history and scales cannot be saved in per-expert "
        "checkpoints, so resuming would silently restart them. Return stateless quantizers "
        "(current scaling, MXFP8, block scaling or NVFP4) for grouped/MoE layers."
    )


def _is_per_module_custom_recipe(qrecipe: TEQuantizationRecipe) -> bool:
    return (
        qrecipe.fp8_quantization_recipe == Fp8Recipe.custom
        or qrecipe.fp4_quantization_recipe == Fp4Recipe.custom
    )


def _get_fp8_model_init_for_quant_recipe(qrecipe: TEQuantizationRecipe):
    if qrecipe.inherit_model_init_context:
        if _is_per_module_custom_recipe(qrecipe) and FP8GlobalStateManager.with_fp8_parameters():
            # parse_from_config() rejects fp8_param/fp4_param for per-module custom recipes,
            # but inheriting would allocate the weight with the enclosing quantized storage
            # and its quantizer anyway. Check the storage actually inherited here, so BF16
            # regions (e.g. first/last BF16 layers) inside a quantized-storage model still work.
            raise ValueError(
                "Per-module custom recipes do not yet support quantized parameter storage, "
                "but this module sets inherit_model_init_context while the enclosing model "
                "stores parameters in a quantized format (e.g. --fp8-param). Remove "
                "inherit_model_init_context for this module or disable quantized storage."
            )
        # Preserve both the enclosing recipe and whether storage is enabled. In
        # particular, this lets the global first/last-layer BF16 policy remain in
        # control while a per-module recipe changes execution precision.
        return nullcontext()
    custom_recipe = False
    if qrecipe.fp8_quantization_recipe is None and qrecipe.fp4_quantization_recipe is None:
        enabled = False
        quant_recipe = None
    elif qrecipe.fp8_quantization_recipe is not None:
        enabled = bool(qrecipe.fp8_param)
        if qrecipe.fp8_format == "e4m3":
            fp8_format = te.common.recipe.Format.E4M3
        elif qrecipe.fp8_format == "hybrid":
            fp8_format = te.common.recipe.Format.HYBRID
        else:
            raise ValueError(f"Unhandled fp8_format {qrecipe.fp8_format}")

        if qrecipe.fp8_quantization_recipe == Fp8Recipe.custom:
            custom_recipe = True
            assert qrecipe.custom_recipe_factory is not None
            quant_recipe = get_cached_custom_recipe(qrecipe, qrecipe.custom_recipe_factory)
        elif qrecipe.fp8_quantization_recipe == Fp8Recipe.tensorwise:
            quant_recipe = te.common.recipe.Float8CurrentScaling(fp8_format=fp8_format)
        elif qrecipe.fp8_quantization_recipe == Fp8Recipe.blockwise:
            quant_recipe = te.common.recipe.Float8BlockScaling(fp8_format=fp8_format)
        elif qrecipe.fp8_quantization_recipe == Fp8Recipe.mxfp8:
            quant_recipe = te.common.recipe.MXFP8BlockScaling(fp8_format=fp8_format)
        else:
            raise ValueError(f"Unhandled fp8 recipe: {qrecipe.fp8_quantization_recipe}")
    else:
        # Fp4 configured.
        enabled = qrecipe.fp4_param
        if qrecipe.fp4_quantization_recipe == Fp4Recipe.custom:
            custom_recipe = True
            assert qrecipe.custom_recipe_factory is not None
            quant_recipe = get_cached_custom_recipe(qrecipe, qrecipe.custom_recipe_factory)
        elif qrecipe.fp4_quantization_recipe == Fp4Recipe.nvfp4:
            quant_recipe = te.common.recipe.NVFP4BlockScaling()
        else:
            raise ValueError(f"Unhandled fp4 recipe: {qrecipe.fp4_quantization_recipe}")

    # Set recipe attrs
    if quant_recipe is not None and qrecipe.recipe_attrs is not None:
        for key, val in qrecipe.recipe_attrs.items():
            setattr(quant_recipe, key, val)

    if qrecipe.param_storage_follows_model_init and not FP8GlobalStateManager.with_fp8_parameters():
        # Evaluated while the module is constructed, inside the enclosing model-init context.
        enabled = False

    context_args = {
        "enabled": enabled,
        "recipe": quant_recipe,
        "preserve_high_precision_init_val": torch.is_grad_enabled(),
    }
    if custom_recipe:
        return te.pytorch.quantized_model_init(**context_args)
    return fp8_model_init(**context_args)


def _get_fp8_model_init_for_quant_params(qparams: TEQuantizationParams | None, training: bool):
    if qparams is None:
        return nullcontext()
    elif not training and qparams.evaluation_recipe is not None:
        qrecipe = qparams.evaluation_recipe
    else:
        qrecipe = qparams.training_recipe

    return _get_fp8_model_init_for_quant_recipe(qrecipe)


def _get_fp8_autocast_for_quant_recipe(
    qrecipe: TEQuantizationRecipe, *, pg_collection: Optional[ProcessGroupCollection] = None
):
    """Return the autocast context that applies a per-module quantization recipe.

    Args:
        qrecipe: Recipe of the module.
        pg_collection: Process groups of the model that owns the module. A quantized autocast
            reduces amaxes over ``amax_reduction_group(pg_collection, qrecipe.tp_only_amax_red)``.
            When omitted, it uses the global amax reduction group of ``parallel_state`` if model
            parallelism is initialized, and passes no group otherwise.
    """
    if FP8GlobalStateManager.is_fp8_enabled():
        if not qrecipe.override_quantized_autocast:
            return nullcontext()
    else:
        if not qrecipe.override_nonquantized_autocast:
            return nullcontext()

    if qrecipe.fp8_quantization_recipe is None and qrecipe.fp4_quantization_recipe is None:
        # Force BF16 for this layer and override autocast
        return fp8_autocast(enabled=False)
    else:
        if pg_collection is not None:
            amax_group = amax_reduction_group(pg_collection, qrecipe.tp_only_amax_red)
        elif model_parallel_is_initialized():
            amax_group = get_amax_reduction_group(
                with_context_parallel=True, tp_only_amax_red=qrecipe.tp_only_amax_red
            )
        else:
            amax_group = None
        custom_recipe = (
            qrecipe.fp8_quantization_recipe == Fp8Recipe.custom
            or qrecipe.fp4_quantization_recipe == Fp4Recipe.custom
        )
        if custom_recipe:
            assert qrecipe.custom_recipe_factory is not None
            quant_recipe = get_cached_custom_recipe(qrecipe, qrecipe.custom_recipe_factory)
        elif qrecipe.fp8_quantization_recipe is not None:
            if qrecipe.fp8_format == "e4m3":
                fp8_format = te.common.recipe.Format.E4M3
            elif qrecipe.fp8_format == "hybrid":
                fp8_format = te.common.recipe.Format.HYBRID
            else:
                raise ValueError(f"Unhandled fp8_format {qrecipe.fp8_format}")

            if qrecipe.fp8_quantization_recipe == Fp8Recipe.tensorwise:
                quant_recipe = te.common.recipe.Float8CurrentScaling(fp8_format=fp8_format)
            elif qrecipe.fp8_quantization_recipe == Fp8Recipe.blockwise:
                quant_recipe = te.common.recipe.Float8BlockScaling(fp8_format=fp8_format)
            elif qrecipe.fp8_quantization_recipe == Fp8Recipe.mxfp8:
                quant_recipe = te.common.recipe.MXFP8BlockScaling(fp8_format=fp8_format)
            else:
                raise ValueError(f"Unhandled fp8 recipe: {qrecipe.fp8_quantization_recipe}")
        else:
            # Fp4 configured.
            if qrecipe.fp4_quantization_recipe == Fp4Recipe.nvfp4:
                quant_recipe = te.common.recipe.NVFP4BlockScaling()
            else:
                raise ValueError(f"Unhandled fp4 recipe: {qrecipe.fp4_quantization_recipe}")

        # Set recipe attrs
        if quant_recipe is not None and qrecipe.recipe_attrs is not None:
            for key, val in qrecipe.recipe_attrs.items():
                setattr(quant_recipe, key, val)

        if custom_recipe:
            return te.pytorch.autocast(
                enabled=True, recipe=quant_recipe, amax_reduction_group=amax_group
            )
        return fp8_autocast(enabled=True, fp8_recipe=quant_recipe, fp8_group=amax_group)


def _get_fp8_autocast_recipe_for_quant_params(
    qparams: TEQuantizationParams | None, training: bool
) -> TEQuantizationRecipe | None:
    """Return the active module override, or None when it inherits the surrounding context.

    Resolve this before entering any module-specific context. In particular, op-fuser callers
    need to compare both linears' overrides against the same surrounding autocast state.
    """
    if qparams is None:
        return None
    elif not training and qparams.evaluation_recipe is not None:
        recipe = qparams.evaluation_recipe
    else:
        recipe = qparams.training_recipe
    if FP8GlobalStateManager.is_fp8_enabled():
        return recipe if recipe.override_quantized_autocast else None
    return recipe if recipe.override_nonquantized_autocast else None


def _get_fused_linears_quant_recipe(linear_fc1, linear_fc2, what: str):
    """Precision override recipe (or None) for a fused op sequence running linear_fc1 and
    linear_fc2.

    Op-fuser paths call the TE ops directly, so they must apply the linears' quant_recipe
    override themselves. Resolve it from the linears' current train/eval mode; the whole sequence
    runs under one recipe, so both linears must resolve to the same override.
    """
    fc1_recipe = _get_fp8_autocast_recipe_for_quant_params(
        getattr(linear_fc1, "te_quant_params", None), linear_fc1.training
    )
    fc2_recipe = _get_fp8_autocast_recipe_for_quant_params(
        getattr(linear_fc2, "te_quant_params", None), linear_fc2.training
    )
    if fc1_recipe != fc2_recipe:
        raise ValueError(
            f"{what} requires the same precision override for linear_fc1 and linear_fc2. "
            "Apply the override to both linears."
        )
    return fc1_recipe


def _get_fused_linears_quant_context(linear_fc1, linear_fc2, what: str):
    """Context applying :func:`_get_fused_linears_quant_recipe` (nullcontext without one)."""
    recipe = _get_fused_linears_quant_recipe(linear_fc1, linear_fc2, what)
    return nullcontext() if recipe is None else _get_fp8_autocast_for_quant_recipe(recipe)


def _get_fp8_autocast_for_quant_params(
    qparams: TEQuantizationParams | None,
    training: bool,
    *,
    pg_collection: Optional[ProcessGroupCollection] = None,
):
    """Return the autocast context for the training or evaluation recipe in ``qparams``.

    Args:
        qparams: Per-module quantization parameters, or None if the module has none.
        training: Whether the module is in training mode.
        pg_collection: Process groups of the model that owns the module; see
            ``_get_fp8_autocast_for_quant_recipe``.
    """
    recipe = _get_fp8_autocast_recipe_for_quant_params(qparams, training)
    if recipe is None:
        return nullcontext()
    return _get_fp8_autocast_for_quant_recipe(recipe, pg_collection=pg_collection)


def _get_should_context_be_quantized_recipe(
    qrecipe: TEQuantizationRecipe, is_original_context_quantized: bool
):
    if is_original_context_quantized:
        if not qrecipe.override_quantized_autocast:
            return is_original_context_quantized
    else:
        if not qrecipe.override_nonquantized_autocast:
            return is_original_context_quantized
    if qrecipe.fp8_quantization_recipe is None and qrecipe.fp4_quantization_recipe is None:
        # Force BF16 for this layer and override autocast
        return False
    else:
        return True


def _get_should_context_be_quantized_params(
    qparams: TEQuantizationParams | None, training: bool, is_context_quantized: bool
):
    if qparams is None:
        return is_context_quantized
    elif not training and qparams.evaluation_recipe is not None:
        return _get_should_context_be_quantized_recipe(
            qparams.evaluation_recipe, is_context_quantized
        )
    else:
        return _get_should_context_be_quantized_recipe(
            qparams.training_recipe, is_context_quantized
        )


def _check_batch_invariant_gemm_precision(module) -> None:
    """Reject a dense TE module whose per-module precision is FP8 or FP4 under the triton
    batch-invariant backend, which replaces TE's dense GEMM with a BF16 kernel.

    TransformerConfig rejects a global FP8/FP4 recipe; a quant_recipe resolves per module.
    """
    config = module.config
    if not (
        config.batch_invariant_mode
        and config.batch_invariant_backend == "triton"
        and config.transformer_impl == "transformer_engine"
    ):
        return
    if any(
        _get_should_context_be_quantized_params(module.te_quant_params, training, False)
        for training in (True, False)
    ):
        raise ValueError(
            "batch_invariant_backend='triton' runs TE's dense GEMMs on a BF16 batch-invariant "
            "kernel and does not support the FP8/FP4 precision quant_recipe gives this "
            "module; use batch_invariant_backend='te_native'."
        )


def _resolve_is_first_microbatch(module) -> Optional[bool]:
    """The value to pass TE, or ``None`` meaning "no opinion, just accumulate".

    A ``True`` tells TE the gradient is fresh, so backward writes over ``main_grad`` instead of
    adding into it. Pass the flag on only when it can be trusted.
    """
    if (
        module.disable_parameter_transpose_cache
        or not is_first_microbatch_tracked(module.config)
        or getattr(module, 'is_repeated_layer', False)
    ):
        return None
    return module.is_first_microbatch


def _get_extra_te_kwargs(config: TransformerConfig):
    extra_transformer_engine_kwargs = {"params_dtype": config.params_dtype}

    if is_te_min_version("0.12.0"):
        if config.use_cpu_initialization:
            extra_transformer_engine_kwargs["device"] = "cpu"
        elif config.init_model_with_meta_device:
            extra_transformer_engine_kwargs["device"] = "meta"
        else:
            extra_transformer_engine_kwargs["device"] = torch.cuda.current_device()
    return extra_transformer_engine_kwargs


@functools.lru_cache(maxsize=None)
def _te_constructor_accepts_name(te_class: type) -> bool:
    """Whether a Transformer Engine module constructor accepts a ``name`` argument."""
    try:
        return "name" in inspect.signature(te_class.__init__).parameters
    except (TypeError, ValueError):
        return False


def _te_name_kwarg(
    te_class: type, name: Optional[str], config: TransformerConfig
) -> Dict[str, str]:
    """Return the ``name`` kwarg for a TE constructor when the installed TE accepts it.

    MCore uses ``name`` for its own per-module quantization matcher on every supported TE
    version, but only recent TE takes it as a constructor argument and exposes it to a custom
    recipe's quantizer factory as ``QuantizerRole.name``. Older TE raises ``TypeError`` on the
    keyword, so BF16 and built-in FP8/FP4 runs simply omit it. A ``--custom-recipe`` factory
    may select quantizers by module name, so dropping the name there would silently apply the
    wrong policy; raise instead. The deprecated ``--fp8-recipe custom`` / ``--fp4-recipe custom``
    factories never received module names, so they keep working on older TE without them.
    """
    if name is None:
        return {}
    if _te_constructor_accepts_name(te_class):
        return {"name": name}
    if config.custom_recipe is not None:
        raise RuntimeError(
            f"Transformer Engine {get_te_version()} does not accept a 'name' argument in "
            f"{te_class.__name__}, so a custom recipe's quantizer factory cannot select "
            "quantizers by module name. Upgrade Transformer Engine to use a custom recipe."
        )
    return {}


def has_bf16_tp_comm_layers(config: TransformerConfig) -> bool:
    """Return whether an FP8 model has BF16 layers that need BF16 TP communication user buffers."""
    bf16_first_last_layers = config.first_last_layers_bf16 and (
        config.num_layers_at_start_in_bf16 > 0 or config.num_layers_at_end_in_bf16 > 0
    )
    bf16_mtp = config.keep_mtp_in_bf16 and bool(config.mtp_num_layers)
    return config.fp8 is not None and (bf16_first_last_layers or bf16_mtp)


def _use_tp_comm_overlap(
    config: TransformerConfig,
    tp_comm_buffer_name: Optional[str],
    quant_config: Optional[QuantizationConfig] = None,
) -> bool:
    """Return whether a TE linear layer overlaps its TP communication with its GEMM.

    Transformer Engine registers user buffers for a fixed set of names only, and they do not
    support FP4 or blockwise FP8. A layer with another name or one of these precisions runs
    without overlap. So does a layer that ``quant_config`` keeps in BF16 when the FP8 model
    registers no BF16 buffers. All layers share ``config``, so it is not modified.
    """
    if not config.tp_comm_overlap:
        return False
    if quant_config is not None and config.fp8 is not None:
        recipe = TEQuantizationParams.parse_from_config(
            quant_config, model_config=config
        ).training_recipe
        bf16_layer = (
            recipe.fp8_quantization_recipe is None and recipe.fp4_quantization_recipe is None
        )
        if bf16_layer and not (is_te_min_version("2.7.0") and has_bf16_tp_comm_layers(config)):
            warnings.warn(
                "The FP8 model registers no BF16 user buffers for a layer its quantization recipe "
                "keeps in BF16. Disabling TP communication overlap for this layer."
            )
            return False
    if config.fp4 is not None or (
        config.fp8 is not None and config.fp8_recipe == Fp8Recipe.blockwise
    ):
        warnings.warn(
            "Transformer Engine user buffers do not support FP4 or blockwise FP8. "
            "Disabling TP communication overlap for this layer."
        )
        return False
    if tp_comm_buffer_name and tp_comm_buffer_name not in ["qkv", "proj", "fc1", "fc2"]:
        warnings.warn(
            f"The user buffer name {tp_comm_buffer_name} is not supported in "
            "Transformer Engine. Disabling TP communication overlap "
            "for this layer."
        )
        return False
    return True


def condition_init_method(config, init_method):
    """Condition TE init_method on config.perform_initialization."""
    return init_method if config.perform_initialization else (lambda w: None)


def get_te_weight_local_shape(weight: torch.Tensor) -> tuple[int, ...]:
    """Logical weight shape after TP, before GTP weight sharding."""
    return tuple(getattr(weight, "_unsharded_shape", weight.shape))


def _gtp_pre_init(
    module,
    output_size,
    gtp_remat_group,
    extra_kwargs,
    *,
    is_expert=False,
    rng_via_kwarg=True,
    out_split_size=1,
):
    """Pre-shard ``out_features`` so plain TE builds this rank's shard; route init to a per-rank
    RNG region (``rng_via_kwarg=False`` for LayerNormLinear). Returns ``(out_features, gtp_ctx)``.

    ``out_split_size`` is the factor TE further splits ``out_features`` by AFTER GTP (=tp_size for
    column-parallel, else 1). GTP pads the per-TP slice (``output_size // out_split_size``) so each
    rank's final shard stays alignment-divisible. Padding the full ``out_features`` would leave the
    post-TP-split shard mis-aligned (MXFP8 needs dims divisible by 32).
    """
    from megatron.core.tensor_parallel.gtp_api import gtp_remat_shard_dim0
    from megatron.core.tensor_parallel.random import get_gtp_remat_rng_tracker_name

    assert (
        output_size % out_split_size == 0
    ), f"_gtp_pre_init: output_size={output_size} not divisible by out_split_size={out_split_size}"
    per_rank, pad_length = gtp_remat_shard_dim0(output_size // out_split_size, gtp_remat_group)
    shard_out = per_rank * out_split_size
    gtp_ctx = (gtp_remat_group, pad_length, output_size)

    tracker_name = get_gtp_remat_rng_tracker_name(is_expert=is_expert)
    if rng_via_kwarg:
        extra_kwargs["rng_tracker_name"] = tracker_name
    else:
        module.rng_tracker_name = tracker_name
    return shard_out, gtp_ctx


def _gtp_attach_post_init(module, gtp_ctx, is_grouped=False, replica_group=None):
    """Attach the GTP surface to a pre-sharded TE module's weights and restore logical out_features.

    ``is_grouped=True`` for GroupedLinear (per-expert weight0..N, coalesced AG via weight_list).
    ``replica_group`` is the caller's gtp_remat-excluded DP x CP group, stamped on each weight for
    distributed checkpointing (see ``gtp_replica_rank``).
    """
    from megatron.core.tensor_parallel.gtp_api import attach_gtp_to_presharded_module

    gtp_remat_group, pad_length, logical_out_features = gtp_ctx
    # Restore the LOGICAL out_features (the sharded value was only needed to size the weight in
    # super().__init__): downstream code reads it, e.g. the grouped-MLP fusion gate checks
    # fc1.out_features == 2 * fc2.in_features (a shard-sized fc1 would silently disable fusion).
    module.out_features = logical_out_features
    attach_gtp_to_presharded_module(
        module, gtp_remat_group, pad_length, is_grouped=is_grouped, replica_group=replica_group
    )


@contextmanager
def _init_gtp_remat_context(
    module,
    output_size,
    gtp_remat_group,
    extra_kwargs,
    *,
    is_expert=False,
    is_grouped=False,
    rng_via_kwarg=True,
    out_split_size=1,
    replica_group=None,
):
    """Wrap a plain TE constructor: yield out_features for ``super().__init__`` (pre-sharded under
    GTP), then attach GTP wiring on exit (skipped if construction raises, so it can't half-init).

    ``out_split_size`` = tp_size TE splits ``out_features`` by after GTP (column-parallel), else 1.
    ``replica_group`` = the caller's gtp_remat-excluded DP x CP group (checkpoint writer election).
    """
    if gtp_remat_group is None or gtp_remat_group.size() <= 1:
        yield output_size
        return
    out_features, gtp_ctx = _gtp_pre_init(
        module,
        output_size,
        gtp_remat_group,
        extra_kwargs,
        is_expert=is_expert,
        rng_via_kwarg=rng_via_kwarg,
        out_split_size=out_split_size,
    )
    yield out_features
    _gtp_attach_post_init(module, gtp_ctx, is_grouped=is_grouped, replica_group=replica_group)


def split_te_layernorm_column_parallel_linear(
    fused_layer,
    config,
    init_method: Optional[callable] = None,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """
    Split a TELayerNormColumnParallelLinear into separate TENorm and TEColumnParallelLinear layers.

    Args:
        fused_layer: The fused TELayerNormColumnParallelLinear layer to split
        config: TransformerConfig to use for creating the new layers
        init_method: Initialization method for the linear layer (optional)
        tp_group: Tensor parallel group (optional)

    Returns:
        A tuple of (TENorm, TEColumnParallelLinear) with weights copied from the fused layer
    """

    # Extract dimensions from the fused layer
    in_features = fused_layer.in_features
    out_features = fused_layer.out_features * fused_layer.tp_size

    # Create the norm layer
    norm_layer = TENorm(config=config, hidden_size=in_features, eps=fused_layer.eps).to(
        device=fused_layer.weight.device
    )

    with torch.no_grad():
        # Copy layer norm weight
        norm_layer.weight.copy_(fused_layer.layer_norm_weight)

        # Copy layer norm bias if it exists
        if hasattr(norm_layer, 'bias') and hasattr(fused_layer, 'layer_norm_bias'):
            if fused_layer.layer_norm_bias is not None:
                norm_layer.bias.copy_(fused_layer.layer_norm_bias)

    # Create the column parallel linear layer
    linear_layer = TEColumnParallelLinear(
        input_size=in_features,
        output_size=out_features,
        config=config,
        init_method=init_method or (lambda x: None),  # Dummy init since we'll copy weights
        gather_output=False,
        bias=fused_layer.use_bias,
        skip_bias_add=fused_layer.te_return_bias,
        is_expert=False,
        tp_comm_buffer_name=fused_layer.ub_name,
        tp_group=tp_group or fused_layer.tp_group,
    ).to(device=fused_layer.weight.device)

    with torch.no_grad():
        # Copy weight
        linear_layer.weight.copy_(fused_layer.weight)

        # Copy bias if it exists
        if fused_layer.use_bias and hasattr(fused_layer, 'bias'):
            linear_layer.bias.copy_(fused_layer.bias)

    # TODO(Peter): Do we need this
    # Copy FP8 metadata if applicable
    if hasattr(fused_layer, 'fp8_meta') and fused_layer.fp8_meta is not None:
        if hasattr(linear_layer, 'fp8_meta'):
            # Copy FP8 scaling factors and other metadata
            for key in fused_layer.fp8_meta:
                if key in linear_layer.fp8_meta:
                    if isinstance(fused_layer.fp8_meta[key], dict):
                        for subkey in fused_layer.fp8_meta[key]:
                            if subkey in linear_layer.fp8_meta[key]:
                                linear_layer.fp8_meta[key][subkey] = fused_layer.fp8_meta[key][
                                    subkey
                                ]
                    else:
                        linear_layer.fp8_meta[key] = fused_layer.fp8_meta[key]

    # Set the same configuration flags
    linear_layer.sequence_parallel = fused_layer.sequence_parallel
    linear_layer.is_first_microbatch = fused_layer.is_first_microbatch
    linear_layer.disable_parameter_transpose_cache = fused_layer.disable_parameter_transpose_cache

    return norm_layer, linear_layer


if HAVE_TE and is_te_min_version("1.13.0"):

    class TEActivationOp:
        """
        A conditional wrapper to initialize an instance of Transformer-Engine's activation
        function operators (e.g. Silu, SwiGLU, etc)
        """

        def __new__(cls, config: TransformerConfig):

            layer_type = None
            if config.gated_linear_unit:
                if config.activation_func == F.silu:
                    layer_type = te.pytorch.ops.SwiGLU
                elif config.activation_func == F.gelu:
                    layer_type = te.pytorch.ops.GEGLU
                elif config.activation_func == F.relu:
                    layer_type = te.pytorch.ops.ReGLU
            else:
                if config.activation_func == F.gelu:
                    layer_type = te.pytorch.ops.GELU
                elif config.activation_func == F.relu:
                    layer_type = te.pytorch.ops.ReLU
                elif config.activation_func == F.silu:
                    if not is_te_min_version("2.8.0"):
                        raise NotImplementedError(
                            "SiLU activation requires Transformer Engine 2.8+"
                        )
                    layer_type = te.pytorch.ops.SiLU
            if layer_type is None:
                raise Exception(
                    'Only SwiGLU, GEGLU, ReGLU, GELU, ReLU, SiLU are supported by '
                    'transformer engine. Please set use_te_activation_func=False'
                )
            activation_func_kwargs = {}
            if config.activation_func_fp8_input_store:
                activation_func_kwargs["cache_quantized_input"] = True
            layer = layer_type(**activation_func_kwargs)
            return layer

else:
    TEActivationOp = None


if HAVE_TE and is_te_min_version("1.13.0"):

    class TEFusedOpsMixin:
        """Shared lifecycle helpers for modules backed by TE fused ops.

        Requirements and assumptions:
        - The mixin must appear before the concrete module class in the MRO.
        - Subclasses must call ``super().__init__`` so the mixin can initialize
          the unregistered fused-ops cache.
        - Subclasses must implement ``_make_fused_impl`` and return a
          ``te.pytorch.ops.Sequential`` whose parameters alias parameters owned
          by the registered MCore/TE modules.
        - The fused implementation is built lazily on first forward, after the
          concrete module has created its submodules and parameters.
        - The fused implementation must not be registered as a PyTorch
          submodule, because checkpointing and optimizer state should continue
          to use the original module hierarchy as the source of truth.
        - The fused implementation is an unregistered execution view over
          registered source modules and parameters.
        - Hooks on the wrapper itself are handled by its normal
          ``Module.__call__``.
        - Forward hooks on descendant source modules are best-effort emulated
          on the unregistered execution views. Hooks that modify tensors are
          unsupported because TE fused ops do not expose intermediate tensors.
        - The descendant module set is captured when the fused implementation
          is built. Pre-forward hooks on those descendants are resolved
          dynamically because DDP may change them after construction;
          post-forward hooks are captured at build time. Descendant backward
          hooks are unsupported and validated at build time.
        - Call ``_reset_fused_impl`` before the next forward after replacing
          source modules, changing descendant module membership or descendant
          post-forward hooks, or changing config that affects TE ops.
        """

        _fused_impl: Optional[Tuple[te.pytorch.ops.Sequential]]

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._fused_impl = None

        def _make_fused_impl(self) -> te.pytorch.ops.Sequential:
            """Construct the fused implementation."""
            raise NotImplementedError

        def _get_fused_impl(self) -> te.pytorch.ops.Sequential:
            """Return the lazily-built fused implementation.

            This owns cache initialization and hook registration for all fused
            wrappers. The fused implementation is stored in a tuple so PyTorch
            does not register the TE ops graph as a submodule with duplicate
            parameters.
            """
            if self._fused_impl is None:
                fused_impl = self._make_fused_impl()
                self._register_hooks_on_fused_impl(fused_impl)
                self._fused_impl = (fused_impl,)
            return self._fused_impl[0]

        def _reset_fused_impl(self) -> None:
            """Discard the cached unregistered fused implementation.

            This is intended for tests and for internal use after replacing
            source modules, changing descendant module membership, changing
            config that affects TE ops, or changing descendant post-forward
            hooks. Pre-forward-hook mutations on existing descendants are
            observed dynamically and do not require a reset. Descendant
            backward hooks remain unsupported; reset after adding one to rerun
            validation.
            """
            self._fused_impl = None

        def _register_forward_pre_hooks_on_fused_impl(
            self, fused_impl: torch.nn.Module, source_submodules: Sequence[torch.nn.Module]
        ) -> None:
            """Forward current source-submodule pre-hooks at an execution boundary."""

            source_submodules = tuple(source_submodules)
            if not source_submodules:
                return
            source_submodule_ids = [id(submodule) for submodule in source_submodules]
            if len(source_submodule_ids) != len(set(source_submodule_ids)):
                raise ValueError("Pre-forward hook sources must not contain duplicates")
            descendant_ids = {
                id(submodule) for submodule in self.modules() if submodule is not self
            }
            if any(submodule_id not in descendant_ids for submodule_id in source_submodule_ids):
                raise ValueError("Pre-forward hook sources must be descendants of the wrapper")

            module_name = self.__class__.__name__
            distributed_data_parallel = None
            warned_non_ddp_hooks = set()

            def forward_pre_hook(module, *_) -> None:
                # DDP may disable its parameter-gather hooks for the first iteration and
                # re-enable them after this fused implementation has been cached. Read the
                # current hook registries on every invocation instead of capturing a stale
                # construction-time snapshot.
                nonlocal distributed_data_parallel
                for submodule in source_submodules:
                    hooks_with_kwargs = submodule._forward_pre_hooks_with_kwargs
                    for hook_id, hook in list(submodule._forward_pre_hooks.items()):
                        if distributed_data_parallel is None:
                            from megatron.core.distributed import (
                                distributed_data_parallel as ddp_module,
                            )

                            distributed_data_parallel = ddp_module
                        hook_key = (id(submodule), hook_id)
                        if (
                            inspect.getmodule(hook) != distributed_data_parallel
                            and hook_key not in warned_non_ddp_hooks
                        ):
                            warnings.warn(
                                f"{module_name} module has a submodule with a pre-forward hook. "
                                f"{module_name} module does not expose intermediate tensors, "
                                "so the hook may have incorrect behavior if it attempts to "
                                "access the input tensor."
                            )
                            warned_non_ddp_hooks.add(hook_key)
                        with_kwargs = hook_id in hooks_with_kwargs
                        if with_kwargs:
                            ret = hook(submodule, (), {})
                        else:
                            ret = hook(submodule, ())
                        if ret is not None:
                            raise RuntimeError(
                                f"{module_name} module does not expose intermediate tensors, "
                                "but submodule has pre-forward hook that modifies input tensor."
                            )

            # Install the pre-hook forwarder even when source hook registries are currently
            # empty. DDP changes their contents throughout the training lifecycle.
            fused_impl.register_forward_pre_hook(forward_pre_hook)

        def _register_hooks_on_fused_impl(
            self,
            fused_impl: torch.nn.Module,
            *,
            pre_forward_submodules: Optional[Sequence[torch.nn.Module]] = None,
        ) -> None:
            """Attempt to emulate submodule callback hooks.

            This is not always possible because Transformer Engine's
            op fuser does not expose intermediate tensors. Depending
            on what kernel fusions the op fuser chooses, the
            intermediate tensors may not even exist. Hooks that modify
            tensors will result in incorrect behavior.

            ``pre_forward_submodules`` selects the descendants whose current
            pre-hooks run at this execution boundary. By default, all skipped
            descendants are selected. Backward validation and post-hook
            forwarding always cover all skipped descendants.
            """

            module_name = self.__class__.__name__

            # Hooks on the wrapper itself are executed by its normal Module.__call__.
            # Cache only the descendants whose calls the fused implementation skips.
            skipped_submodules = tuple(
                submodule for submodule in self.modules() if submodule is not self
            )
            for submodule in skipped_submodules:
                if submodule._backward_pre_hooks:
                    raise RuntimeError(
                        f"{module_name} module does not support submodules with pre-backward hooks"
                    )
                if submodule._backward_hooks:
                    raise RuntimeError(
                        f"{module_name} module does not support submodules with post-backward hooks"
                    )

            if not skipped_submodules:
                return

            if pre_forward_submodules is None:
                pre_forward_submodules = skipped_submodules
            else:
                pre_forward_submodules = tuple(pre_forward_submodules)

            # DDP pre-forward hooks are safe since they do not interact with input tensors.
            self._register_forward_pre_hooks_on_fused_impl(fused_impl, pre_forward_submodules)

            # Post-forward hooks
            forward_post_hooks = []
            for submodule in skipped_submodules:
                hooks_with_kwargs = submodule._forward_hooks_with_kwargs
                for hook_id, hook in submodule._forward_hooks.items():
                    forward_post_hooks.append((submodule, hook, hook_id in hooks_with_kwargs))
            if forward_post_hooks:
                warnings.warn(
                    f"{module_name} module has a submodule with a post-forward hook. "
                    f"{module_name} module does not expose intermediate tensors, "
                    "so the hook may have incorrect behavior if it attempts to "
                    "access the input or output tensors."
                )

                def forward_post_hook(module, *_) -> None:
                    for submodule, hook, with_kwargs in forward_post_hooks:
                        if with_kwargs:
                            ret = hook(submodule, (), {}, None)
                        else:
                            ret = hook(submodule, (), None)
                        if ret is not None:
                            raise RuntimeError(
                                f"{module_name} module does not expose intermediate tensors, "
                                "but submodule has post-forward hook that modifies output tensor."
                            )

                fused_impl.register_forward_hook(forward_post_hook)

    def _te_ops_has_nested_attr(module: torch.nn.Module, attr_name: str) -> bool:
        """Return whether an adapter input exposes a possibly-nested attribute."""
        current: Any = module
        for part in attr_name.split("."):
            if not hasattr(current, part):
                return False
            current = getattr(current, part)
        return True

    def _validate_te_ops_adapter_module(
        module: torch.nn.Module, module_name: str, required_attrs: Sequence[str]
    ) -> None:
        """Validate that a module has the MCore/TE wrapper attributes needed by an adapter."""
        missing_attrs = [
            attr for attr in required_attrs if not _te_ops_has_nested_attr(module, attr)
        ]
        if missing_attrs:
            raise ValueError(
                f"{module_name} must be a Megatron Core Transformer Engine wrapper, "
                f"but got {module.__class__.__name__} with missing required attributes: "
                f"{', '.join(missing_attrs)}."
            )

    def _get_te_ops_tensor_parallel_context(
        tp_group: Optional[torch.distributed.ProcessGroup],
    ) -> Tuple[int, Optional[torch.distributed.ProcessGroup]]:
        """Return tensor-parallel world size and group for TE ops.

        Args:
            tp_group: Tensor-parallel group of the module that the TE ops implement.

        Returns:
            The size of ``tp_group``, and ``tp_group`` if that size is greater than 1, else None.
        """
        tp_world_size = get_pg_size(tp_group)
        if tp_world_size == 1:
            tp_group = None
        return tp_world_size, tp_group

    def _get_te_ops_rng_state_tracker_function() -> Optional[Callable]:
        """Return the CUDA RNG tracker function if it is initialized."""
        if get_cuda_rng_tracker().is_initialized():
            return get_cuda_rng_tracker
        return None

    def _make_te_ops_rmsnorm_from_te_rmsnorm(
        module: torch.nn.Module, module_name: str
    ) -> te.pytorch.ops.RMSNorm:
        """Construct a TE RMSNorm op that aliases an existing TE RMSNorm module."""
        _validate_te_ops_adapter_module(
            module, module_name, ("eps", "weight", "zero_centered_gamma")
        )

        kwargs = {
            "eps": module.eps,
            "device": "meta",
            "dtype": module.weight.dtype,
            "zero_centered_gamma": module.zero_centered_gamma,
        }
        if hasattr(module, '_sm_margins'):
            kwargs["sm_margin"] = module._sm_margins

        op = te.pytorch.ops.RMSNorm(module.weight.shape, **kwargs)
        op.weight = module.weight
        return op

    def _make_te_ops_norm_from_mcore_te_layernorm_linear(
        module: torch.nn.Module, module_name: str
    ) -> te.pytorch.ops.FusibleOperation:
        """Construct a TE norm op that aliases a Megatron TE LayerNormLinear wrapper."""
        _validate_te_ops_adapter_module(
            module,
            module_name,
            (
                "eps",
                "layer_norm_bias",
                "layer_norm_weight",
                "normalization",
                "weight",
                "zero_centered_gamma",
            ),
        )

        norm_type = module.normalization
        norm_shape = module.weight.size(1)
        kwargs = {
            "eps": module.eps,
            "device": "meta",
            "dtype": module.layer_norm_weight.dtype,
            "zero_centered_gamma": module.zero_centered_gamma,
        }

        if norm_type == "LayerNorm":
            op = te.pytorch.ops.LayerNorm(norm_shape, **kwargs)
            op.weight = module.layer_norm_weight
            op.bias = module.layer_norm_bias
        elif norm_type == "RMSNorm":
            op = te.pytorch.ops.RMSNorm(norm_shape, **kwargs)
            op.weight = module.layer_norm_weight
        else:
            raise ValueError(f"Unsupported normalization ({norm_type})")
        return op

    def _make_te_ops_basic_linear_from_mcore_te_linear(
        module: torch.nn.Module,
        *,
        module_name: str,
        output_features: Optional[int] = None,
        tensor_parallel_mode: Optional[str] = None,
        tensor_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
        sequence_parallel: Optional[bool] = None,
        rng_state_tracker_function: Optional[Callable] = None,
    ) -> te.pytorch.ops.BasicLinear:
        """Construct a TE BasicLinear op that aliases a Megatron TE linear wrapper."""
        _validate_te_ops_adapter_module(
            module,
            module_name,
            ("config.tp_comm_overlap", "fuse_wgrad_accumulation", "ub_name", "weight"),
        )

        weight = module.weight
        userbuffers_options = None
        if module.config.tp_comm_overlap and module.ub_name is not None:
            userbuffers_options = {"comm_name": module.ub_name}
        if output_features is None:
            output_features = weight.size(0)
        if sequence_parallel is None:
            sequence_parallel = False

        op = te.pytorch.ops.BasicLinear(
            weight.size(1),
            output_features,
            device="meta",
            dtype=weight.dtype,
            tensor_parallel_mode=tensor_parallel_mode,
            tensor_parallel_group=tensor_parallel_group,
            sequence_parallel=sequence_parallel,
            rng_state_tracker_function=rng_state_tracker_function,
            accumulate_into_main_grad=module.fuse_wgrad_accumulation,
            userbuffers_options=userbuffers_options,
        )
        # BasicLinear does not expose a constructor name argument, but it does
        # read ``self.name`` before materializing custom quantizers on forward.
        op.name = getattr(module, "name", None)
        op.weight = weight
        return op

    def _make_te_ops_bias_from_tensor(
        bias: Optional[torch.Tensor],
    ) -> Optional[te.pytorch.ops.Bias]:
        """Construct a TE Bias op that aliases an existing bias tensor."""
        if isinstance(bias, torch.Tensor) and bias.numel() == 0:
            bias = None
        if bias is None:
            return None

        op = te.pytorch.ops.Bias(bias.numel(), device="meta", dtype=bias.dtype)
        op.bias = bias
        return op

    def _make_te_ops_activation(
        activation_func: Callable, gated_linear_unit: bool, cache_quantized_input: bool
    ) -> te.pytorch.ops.FusibleOperation:
        """Construct a TE activation op."""
        op_type = None
        if (activation_func, gated_linear_unit) == (F.gelu, False):
            op_type = te.pytorch.ops.GELU
        elif (activation_func, gated_linear_unit) == (F.gelu, True):
            op_type = te.pytorch.ops.GEGLU
        elif (activation_func, gated_linear_unit) == (F.silu, False):
            if not is_te_min_version("2.8.0"):
                raise NotImplementedError("SiLU activation requires Transformer Engine 2.8+")
            op_type = te.pytorch.ops.SiLU
        elif (activation_func, gated_linear_unit) == (F.silu, True):
            op_type = te.pytorch.ops.SwiGLU
        elif (activation_func, gated_linear_unit) == (F.relu, False):
            op_type = te.pytorch.ops.ReLU
        elif (activation_func, gated_linear_unit) == (F.relu, True):
            op_type = te.pytorch.ops.ReGLU

        if op_type is None:
            raise NotImplementedError(
                "Transformer Engine operation-based API does not support "
                f"activation_func={activation_func}, "
                f"gated_linear_unit={gated_linear_unit}"
            )

        kwargs = {}
        if is_te_min_version("2.3"):
            kwargs["cache_quantized_input"] = cache_quantized_input
        return op_type(**kwargs)

    class TEFusedResidualRMSNorm(TEFusedOpsMixin, te.pytorch.RMSNorm):
        """
        RMSNorm with fused residual output for Megatron Core.

        Inherits from te.pytorch.RMSNorm to maintain all parameter management,
        checkpoint compatibility, and Megatron-specific features. Creates a fused
        implementation using TE's ops API that shares the base class parameters.

        The fused implementation uses:
        - MakeExtraOutput: Forks the residual connection
        - RMSNorm: Normalizes the main path

        Forward pass returns: (normalized_output, residual)
        """

        def _make_fused_impl(self) -> te.pytorch.ops.Sequential:
            """
            Construct fused ops pipeline that shares parameters with base RMSNorm.

            Creates MakeExtraOutput + RMSNorm ops, where the RMSNorm op shares
            the weight parameter with self.weight from the base class.
            """

            fused_impl = te.pytorch.ops.Sequential()

            # Op 1: MakeExtraOutput - forks the residual
            fused_impl.append(te.pytorch.ops.MakeExtraOutput())

            # Op 2: RMSNorm - shares weight parameter with self
            fused_impl.append(
                _make_te_ops_rmsnorm_from_te_rmsnorm(self, module_name=self.__class__.__name__)
            )

            return fused_impl

        def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Forward pass with fused residual output.

            Args:
                hidden_states: Input tensor [s, b, h]

            Returns:
                Tuple of (normalized_output, residual), both [s, b, h]

            Note:
                Sequential.forward() automatically returns (output, extra_outputs...)
                when MakeExtraOutput is present, so we don't need manual unpacking.
            """

            # Apply fused implementation
            # Sequential returns (normalized_output, residual) automatically
            return self._get_fused_impl()(hidden_states)

else:
    TEFusedResidualRMSNorm = None  # type: ignore[assignment, misc]


class TENorm:
    """A conditional wrapper to initialize an instance of
    Transformer-Engine's `LayerNorm` or `RMSNorm` based on input.

    Residual fusion is a two-level opt-in mechanism:

    1. Global capability: config.fused_residual_rmsnorm must be True (enables the feature)
    2. Local intent: has_residual=True must be passed at build site (declares this specific
       norm is followed by a residual connection)

    Fusion only happens when BOTH conditions are met.

    """

    # TODO should we ditch normalization config and just use spec to choose LayerNorm vs RMSNorm?
    def __new__(
        cls,
        config: TransformerConfig,
        hidden_size: int,
        eps: float = 1e-5,
        has_residual: bool = False,
    ):
        if not HAVE_TE:
            raise ImportError(
                "Transformer Engine is not installed. "
                "Please install it with `pip install transformer-engine`."
            )

        use_fused_residual = config.fused_residual_rmsnorm and has_residual
        if use_fused_residual and config.normalization != "RMSNorm":
            raise ValueError("Fused residual is only supported " "for RMSNorm normalization")

        if config.normalization == "LayerNorm":
            norm_module = te.pytorch.LayerNorm
        elif config.normalization == "RMSNorm":
            assert hasattr(
                te.pytorch, "RMSNorm"
            ), "Transformer-Engine >= v0.11 required to use this feature"
            if use_fused_residual:
                assert (
                    TEFusedResidualRMSNorm is not None
                ), "TEFusedResidualRMSNorm requires Transformer-Engine >= v1.13.0"
                norm_module = TEFusedResidualRMSNorm
            else:
                norm_module = te.pytorch.RMSNorm
        else:
            raise Exception("Only LayerNorm and RMSNorm are currently supported")

        instance = norm_module(
            normalized_shape=hidden_size,
            eps=eps,
            sequence_parallel=config.sequence_parallel,
            zero_centered_gamma=config.layernorm_zero_centered_gamma,
            **_get_extra_te_kwargs(config),
        )

        if config.normalization == "RMSNorm":
            instance.weight.is_rmsnorm_weight = True
        instance.returns_residual = use_fused_residual
        return cast(LayerNormInterface, instance)


class _BITPForward(enum.Enum):
    """How a row-parallel TELinear does its forward TP reduction (see TELinear.__init__)."""

    TE = enum.auto()  # TE's linear and reduction (stock; also batch-invariant at TP <= 2)
    ORDERED_REDUCE = enum.auto()  # TE's local GEMM, then Megatron's ordered reduction
    SHARD_GEMMS = enum.auto()  # Megatron's shard GEMMs and shard-order reduction


class TELinear(te.pytorch.Linear):
    """Wrapper for the Transformer-Engine's `Linear` layer.

    Note that if Megatron's parallel_state has not been initialized
    yet, the tp_group passed to TE will be None and must be set later
    via set_tensor_parallel_group().

    parallel_mode currently supports 3 different values:
        - "column": Split the weight matrix along output dimension (used in TEColumnParallelLinear)
        - "row": Split the weight matrix along input dimension (used in TERowParallelLinear)
        - "duplicated": No tensor parallelism and weight is duplicated across TP ranks
        - Note: For expert linear layers, we will disable communication logic here
                as TP communication is handled in token_dispatcher.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        parallel_mode: Optional[str],
        config: TransformerConfig,
        init_method: Callable,
        bias: bool,
        skip_bias_add: bool,
        skip_weight_param_allocation: bool,
        tp_comm_buffer_name: Optional[str] = None,
        is_expert: bool = False,
        symmetric_ar_type: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: str | None = None,
        gtp_remat_group: Optional[torch.distributed.ProcessGroup] = None,
        gtp_replica_group: Optional[torch.distributed.ProcessGroup] = None,
    ):
        """
        Args:
            name (str | None): module instance name passed top-down from its paranet module
        """
        if not HAVE_TE:
            raise ImportError(
                "Transformer Engine is not installed. "
                "Please install it with `pip install transformer-engine`."
            )

        self.config = config

        # TE returns a zero length Tensor when bias=False and
        # return_bias=True, but we prefer None.  So in that case we
        # tell TE to not return the bias, and return None
        # ourselves. This way our forward always returns two values
        # and we don't have to deal with the zero length Tensor.
        self.te_return_bias = skip_bias_add and bias
        self.is_first_microbatch = True
        self.disable_parameter_transpose_cache = self.config.disable_parameter_transpose_cache
        self.symmetric_ar_type = symmetric_ar_type
        if skip_weight_param_allocation:
            raise ValueError(
                "Transformer Engine linear layers do not support skip_weight_param_allocation"
            )

        extra_kwargs = _get_extra_te_kwargs(config)

        if self.config.delay_wgrad_compute:
            if is_te_min_version("2.3.0"):
                extra_kwargs["delay_wgrad_compute"] = self.config.delay_wgrad_compute
            else:
                raise RuntimeError("Only TE with version >=2.3.0 supports delay_wgrad_compute now.")

        quant_config = get_quant_config_or_none(name, config.quant_recipe)
        tp_comm_overlap = _use_tp_comm_overlap(self.config, tp_comm_buffer_name, quant_config)

        if is_te_min_version("0.8.0"):
            if tp_comm_overlap and parallel_mode != "duplicated":
                if is_te_min_version("1.5.0"):
                    # Use old overlap flags if they were supplied instead
                    extra_kwargs["ub_overlap_ag"] = (
                        self.config.tp_comm_overlap_ag
                        if hasattr(self.config, "tp_comm_overlap_ag")
                        else self.config.tp_comm_split_ag or self.config.tp_comm_atomic_ag
                    )
                    extra_kwargs["ub_overlap_rs"] = (
                        self.config.tp_comm_overlap_rs
                        if hasattr(self.config, "tp_comm_overlap_rs")
                        else self.config.tp_comm_split_rs or self.config.tp_comm_atomic_rs
                    )
                    # Disable ub overlap for experts.
                    if is_expert:
                        extra_kwargs["ub_overlap_ag"] = False
                        extra_kwargs["ub_overlap_rs"] = False
                else:
                    extra_kwargs["ub_split_ag"] = self.config.tp_comm_split_ag
                    extra_kwargs["ub_atomic_gemm_ag"] = self.config.tp_comm_atomic_ag
                    extra_kwargs["ub_split_rs"] = self.config.tp_comm_split_rs
                    extra_kwargs["ub_atomic_gemm_rs"] = self.config.tp_comm_atomic_rs
                    # Disable ub overlap for experts.
                    if is_expert:
                        extra_kwargs["ub_split_ag"] = False
                        extra_kwargs["ub_atomic_gemm_ag"] = False
                        extra_kwargs["ub_split_rs"] = False
                        extra_kwargs["ub_atomic_gemm_rs"] = False
                if is_te_min_version("1.0.0", check_equality=False):
                    assert (
                        tp_comm_buffer_name is not None
                    ), "Buffer name should be set to configure communication overlap settings"
                    extra_kwargs["ub_name"] = tp_comm_buffer_name

        if symmetric_ar_type is not None:
            assert is_torch_min_version("2.7.0a0"), "Must have at least torch version 2.7 or higher"
            assert is_te_min_version("2.3.0") or get_te_version() == PkgVersion(
                "2.3.0.dev0+39c0e70"
            ), "Must have at least TE version 2.3 or higher to use symmetric memory all reduce"
            extra_kwargs["symmetric_ar_type"] = symmetric_ar_type
        if parallel_mode == "duplicated":
            assert tp_group is None, "duplicated linear should not have tp_group set"
            tp_size = 1
        else:
            tp_size = get_pg_size(tp_group)

        self.expert_parallel = self.config.expert_model_parallel_size > 1
        use_expert_pgs = is_expert and (
            self.expert_parallel
            or self.config.expert_tensor_parallel_size != self.config.tensor_model_parallel_size
            or self.config.expert_gtp_weight_remat_size != self.config.gtp_weight_remat_size
        )
        if is_expert:
            rng_tracker_name = get_expert_parallel_rng_tracker_name()
        else:
            if parallel_mode == "duplicated":
                rng_tracker_name = get_data_parallel_rng_tracker_name()
            else:
                rng_tracker_name = None
        if is_te_min_version("1.7.0"):
            extra_kwargs["rng_tracker_name"] = rng_tracker_name

        te_parallel_mode = parallel_mode
        tp_group_for_te = tp_group
        if parallel_mode == "duplicated":
            # Handle non-parallel case
            tp_group_for_te = None
            tp_size = 1
            explicit_expert_comm = False
            te_parallel_mode = None
        else:
            # Disable communications in TE when using TP or EP by
            explicit_expert_comm = is_expert and (tp_size > 1 or self.expert_parallel)

            if explicit_expert_comm:
                if parallel_mode == "column":
                    output_size = divide(output_size, tp_size)
                elif parallel_mode == "row":
                    input_size = divide(input_size, tp_size)
                te_parallel_mode = None
                tp_size = 1
                tp_group_for_te = None

        # Batch-invariant row-parallel forward (ops/linear/ordered.py):
        # - SHARD_GEMMS (batch_invariant_tp_shards > TP): the K dim is cut into fixed shards and
        #   forward() computes this rank's shard GEMMs and folds all shards in order, so the bits
        #   do not depend on the TP size (the backward stays the stock row-parallel one).
        # - ORDERED_REDUCE (TP >= 3): NCCL's summation order for an element depends on where it
        #   sits in the message, so TE runs the local GEMM only and Megatron reduces with the
        #   fixed rank-order sum. TP = 2 is a single commutative addition and stays in TE.
        tp_shards = self.config.batch_invariant_tp_shards
        bi_row = parallel_mode == "row" and not is_expert and self.config.batch_invariant_mode
        self._bi_tp_local_shards = divide(tp_shards, tp_size) if bi_row and tp_shards else 1
        if self._bi_tp_local_shards > 1:
            self._bi_tp_forward = _BITPForward.SHARD_GEMMS
        elif bi_row and tp_size >= 3:
            self._bi_tp_forward = _BITPForward.ORDERED_REDUCE
        else:
            self._bi_tp_forward = _BITPForward.TE
        # Set by a caller that runs the TP communication itself (shared-expert overlap): the
        # forward then returns this rank's partial and the caller reduces it.
        self.bi_tp_reduce_by_caller = False
        if self._bi_tp_forward is not _BITPForward.TE:
            input_size = divide(input_size, tp_size)
            te_parallel_mode = None
            tp_size = 1
            tp_group_for_te = None
            # TE runs the local GEMM only (or nothing, with shard GEMMs): it must not reduce
            # (userbuffers / symmetric all-reduce) nor add the bias before the reduction; the
            # bias is added after it in forward().
            extra_kwargs.pop("symmetric_ar_type", None)
            for key in ("ub_overlap_rs", "ub_overlap_ag", "ub_split_rs", "ub_atomic_gemm_rs"):
                if key in extra_kwargs:
                    extra_kwargs[key] = False

        self.te_quant_params: Optional[TEQuantizationParams] = None
        # Global name used to pick the per-module recipe; the model's later finish_init()
        # pass reuses it because named_modules() paths restart on every pipeline stage.
        self.quant_module_name = name
        self.finish_init(quant_config)
        init_quant_context = _get_fp8_model_init_for_quant_params(
            self.te_quant_params, torch.is_grad_enabled()
        )
        init_gtp_remat_context = _init_gtp_remat_context(
            self,
            output_size,
            gtp_remat_group,
            extra_kwargs,
            is_expert=is_expert,
            out_split_size=tp_size if te_parallel_mode == "column" else 1,
            replica_group=gtp_replica_group,
        )

        with init_quant_context, init_gtp_remat_context as output_size:
            super().__init__(
                in_features=input_size,
                out_features=output_size,
                sequence_parallel=self.config.sequence_parallel,
                fuse_wgrad_accumulation=self.config.gradient_accumulation_fusion,
                # Pass None if not initialized for backward compatibility with the ckpt converter.
                tp_group=tp_group_for_te if torch.distributed.is_initialized() else None,
                tp_size=tp_size,
                get_rng_state_tracker=(
                    get_cuda_rng_tracker if get_cuda_rng_tracker().is_initialized() else None
                ),
                init_method=condition_init_method(config, init_method),
                bias=bias,
                return_bias=self.te_return_bias
                or (self._bi_tp_forward is _BITPForward.ORDERED_REDUCE and bias),
                parallel_mode=te_parallel_mode,
                **_te_name_kwarg(te.pytorch.Linear, name, config),
                **extra_kwargs,
            )

        if is_expert:
            _set_expert_parameter_attributes(self, parallel_mode, use_expert_pgs)
        else:
            for param in self.parameters():
                # Reduce the gradient on DP group
                setattr(param, "allreduce", True)
                if parallel_mode == "duplicated":
                    # Reduce the gradient further on the TP group since the weight is
                    # duplicated across TP ranks
                    setattr(param, "sequence_parallel", self.config.sequence_parallel)
                    # Mark as NOT tensor parallel since weight is duplicated
                    setattr(param, "tensor_model_parallel", False)

        tp_group = get_tensor_model_parallel_group_if_none(tp_group, is_expert=is_expert)
        self._tp_group = tp_group

    def _set_bi_row_parallel_attributes(self):
        """Restore row-parallel parameter metadata on a layer built with TE parallel_mode=None.

        TE marks a parallel_mode=None weight as split along dim 0; the weight is the dim-1
        shard of a row-parallel layer. The bias is replicated, and under sequence
        parallelism its gradient is reduced over TP like the one TE's row mode marks.
        """
        self.weight.tensor_model_parallel = True
        self.weight.partition_dim = 1
        self.weight.partition_stride = 1
        if self.use_bias:
            self.bias.tensor_model_parallel = False
            self.bias.sequence_parallel = self.config.sequence_parallel

    def reset_parameters(self, defer_init=False):
        """Reset parameters (keeping the row-parallel metadata, see above)."""
        super().reset_parameters(defer_init=defer_init)
        if self._bi_tp_forward is not _BITPForward.TE and not defer_init:
            self._set_bi_row_parallel_attributes()

    def _bi_tp_can_direct(self) -> bool:
        """Whether this execution mode can use direct-output TE GEMMs and stock TP backward.

        MXFP8 compute keeps TE's quantizers and autograd, then reduces its BF16 partials
        through the ordered collective fallback. The direct path accepts unquantized GEMMs.
        """
        return (
            self._bi_tp_forward is _BITPForward.ORDERED_REDUCE
            and not self.config.cpu_offloading
            and not self.config.delay_wgrad_compute
            and (
                not bi_kernels.is_batch_invariant_mode_enabled()
                or bi_kernels.get_batch_invariant_backend() == "te_native"
            )
            and not self.bi_tp_reduce_by_caller
            and _resolve_is_first_microbatch(self) is None
            and not getattr(self.weight, "overwrite_main_grad", False)
            and not getattr(self, "is_fsdp2", False)
            and self.te_quant_params is None
            and not self.config.fp8_param
            and not self.config.fp4_param
            and not FP8GlobalStateManager.is_fp8_enabled()
        )

    def _bi_tp_reduce(self, out):
        """Batch-invariant forward TP reduction of the local GEMM output (see __init__).

        Called from forward() in ORDERED_REDUCE mode (TP >= 3): the ordered
        reduce-scatter (SP) or all-reduce of ``mappings.py``, then the bias.
        """
        bias = None
        if self.use_bias:
            out, bias = out
        if self.config.sequence_parallel:
            out = reduce_scatter_to_sequence_parallel_region(
                out, group=self._tp_group, ordered=use_ordered_tp_reduce(self._tp_group, out.dtype)
            )
        else:
            out = reduce_from_tensor_model_parallel_region(
                out, group=self._tp_group, ordered=use_ordered_tp_reduce(self._tp_group, out.dtype)
            )
        return self._bi_finish_bias(out, bias)

    def _bi_finish_bias(self, out, bias):
        """Return the bias (te_return_bias) or add it once, after the TP reduction.

        As stock row-parallel TE does; shared by _bi_tp_reduce and _bi_tp_row_forward.
        """
        if self.te_return_bias or bias is None:
            return out, bias
        return out + bias, None

    def _bi_tp_row_forward(self, x):
        """Local or fixed-shard GEMMs into symmetric scratch, followed by ordered pull.

        The one-partial path uses TE GEMMs for forward and backward; fixed shards keep
        their existing batched GEMM definition. Unavailable scratch falls back to all-to-all.
        """
        out = tp_shard_row_linear(
            x,
            self.weight,
            self._tp_group,
            self._bi_tp_local_shards,
            self.config.sequence_parallel,
            wgrad_into_main_grad=self.config.gradient_accumulation_fusion,
            use_te_gemm=self._bi_tp_forward is _BITPForward.ORDERED_REDUCE,
        )
        return self._bi_finish_bias(out, self.bias if self.use_bias else None)

    def finish_init(self, quantization_config: QuantizationConfig):
        """Post-init of quantization override"""
        if quantization_config is None:
            self.te_quant_params = None
        else:
            self.te_quant_params = TEQuantizationParams.parse_from_config(
                quantization_config, model_config=self.config
            )
        _check_batch_invariant_gemm_precision(self)

    def will_execute_quantized(self, is_context_quantized: bool) -> bool:
        """Returns whether the module is configured to execute quantized."""
        return _get_should_context_be_quantized_params(
            self.te_quant_params, self.training, is_context_quantized
        )

    def _te_forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run TE's linear; inference padding wraps this before any caller-side TP reduction."""
        _is_first_microbatch = _resolve_is_first_microbatch(self)
        quant_context = _get_fp8_autocast_for_quant_params(self.te_quant_params, self.training)

        with quant_context:
            out = super().forward(x, is_first_microbatch=_is_first_microbatch)
        self.is_first_microbatch = False
        return out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward."""
        if self._bi_tp_forward is _BITPForward.SHARD_GEMMS:
            return self._bi_tp_row_forward(x)
        if (
            self._bi_tp_can_direct()
            and x.dtype in (torch.bfloat16, torch.float32)
            and self.weight.dtype == x.dtype
            and not torch.is_autocast_enabled()
        ):
            return self._bi_tp_row_forward(x)
        out = self._te_forward(x)

        if self._bi_tp_forward is _BITPForward.ORDERED_REDUCE:
            if self.bi_tp_reduce_by_caller:
                assert not self.use_bias, "the caller-side TP reduction does not add the bias"
                return out, None
            return self._bi_tp_reduce(out)

        # TE only returns a tuple when return_bias is True, otherwise
        # it returns a single Tensor, we always want to return two
        # values regardless of the arguments.
        if self.te_return_bias:
            return out
        return out, None

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Replicate cross TP/DP."""

        # Provide the dist-ckpt support when TELinear is directly used
        # It can only happen with duplicated parallel mode
        assert (
            self.parallel_mode is None
        ), "TELinear sharded_state_dict can only be used with duplicated parallel mode"
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            None,
            sharded_offsets,
            tp_group=self._tp_group,
            dp_cp_group=metadata["dp_cp_group"],
        )

    def backward_dw(self):
        """Compute weight gradients during the backward pass if delay_wgrad_compute is enabled."""
        if self.config.delay_wgrad_compute:
            super().backward_dw()


class TELayerNormColumnParallelLinear(te.pytorch.LayerNormLinear):
    """Wrapper for the Transformer-Engine's `LayerNormLinear` layer
    that combines layernorm and linear layers."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: TransformerConfig,
        init_method: Callable,
        gather_output: bool,
        bias: bool,
        skip_bias_add: bool,
        is_expert: bool,
        skip_weight_param_allocation: bool = False,
        tp_comm_buffer_name: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        stride: int = 1,
        name: str | None = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        """
        Args:
            name (str | None): module instance name passed top-down from its paranet module
            pg_collection (ProcessGroupCollection | None): process groups used by this layer.
                Falls back to the MPU global process groups when not given.
        """
        if not HAVE_TE:
            raise ImportError(
                "Transformer Engine is not installed. "
                "Please install it with `pip install transformer-engine`."
            )

        self.config = config

        if gather_output:
            raise ValueError("Transformer Engine linear layers do not support gather_output = True")

        if is_expert:
            raise ValueError("Transformer Engine linear layers do not yet support MoE")

        if skip_weight_param_allocation:
            raise ValueError(
                "Transformer Engine linear layers do not support skip_weight_param_allocation"
            )

        # TODO: For backward compatibility, remove in v0.15.
        tp_group = get_tensor_model_parallel_group_if_none(tp_group, is_expert=is_expert)
        self._tp_group = tp_group

        # TE returns a zero length Tensor when bias=False and
        # return_bias=True, but we prefer None.  So in that case we
        # tell TE to not return the bias, and return None
        # ourselves. This way our forward always returns two values
        # and we don't have to deal with the zero length Tensor.
        self.te_return_bias = skip_bias_add and bias
        self.is_first_microbatch = True
        self.disable_parameter_transpose_cache = self.config.disable_parameter_transpose_cache
        extra_kwargs = _get_extra_te_kwargs(config)
        self.tp_size = get_pg_size(tp_group)
        self.tp_rank = get_pg_rank(tp_group)

        if self.config.delay_wgrad_compute:
            if is_te_min_version("2.3.0"):
                extra_kwargs["delay_wgrad_compute"] = self.config.delay_wgrad_compute
            else:
                raise RuntimeError("Only TE with version >=2.3.0 supports delay_wgrad_compute now.")

        # Only Transformer-Engine version >= 0.11.0 supports `RMSNorm`
        if is_te_min_version("0.11.0"):
            extra_kwargs["normalization"] = self.config.normalization
        elif self.config.normalization != "LayerNorm":
            te_version = get_te_version()
            raise ValueError(
                f"Transformer Engine v{te_version} does not support {self.config.normalization}."
            )

        quant_config = get_quant_config_or_none(name, config.quant_recipe)
        if is_te_min_version("0.8.0"):
            if _use_tp_comm_overlap(self.config, tp_comm_buffer_name, quant_config):
                extra_kwargs["ub_bulk_wgrad"] = self.config.tp_comm_bulk_wgrad
                if self.config.delay_wgrad_compute and self.config.tp_comm_bulk_wgrad:
                    warnings.warn(
                        "Transformer Engine does not support bulk wgrad overlap with "
                        "delay_wgrad_compute. Disabling tp_comm_bulk_wgrad for this layer."
                    )
                    extra_kwargs["ub_bulk_wgrad"] = False
                extra_kwargs["ub_bulk_dgrad"] = self.config.tp_comm_bulk_dgrad
                if is_te_min_version("1.5.0", check_equality=False):
                    # Use old overlap flags if they were supplied instead
                    extra_kwargs["ub_overlap_ag"] = (
                        self.config.tp_comm_overlap_ag
                        if hasattr(self.config, "tp_comm_overlap_ag")
                        else self.config.tp_comm_split_ag or self.config.tp_comm_atomic_ag
                    )
                    if is_te_min_version("1.6.0.dev0", check_equality=False):
                        extra_kwargs["ub_overlap_rs_dgrad"] = (
                            self.config.tp_comm_overlap_rs_dgrad
                            if hasattr(self.config, "tp_comm_overlap_rs_dgrad")
                            else False
                        )
                    if tp_comm_buffer_name == "qkv" and self.config.tp_comm_overlap_disable_qkv:
                        extra_kwargs["ub_overlap_ag"] = False
                        extra_kwargs["ub_overlap_rs_dgrad"] = False

                    if tp_comm_buffer_name == "fc1" and self.config.tp_comm_overlap_disable_fc1:
                        extra_kwargs["ub_overlap_ag"] = False
                        extra_kwargs["ub_overlap_rs_dgrad"] = False
                else:
                    extra_kwargs["ub_atomic_gemm_ag"] = self.config.tp_comm_atomic_ag
                    extra_kwargs["ub_split_ag"] = self.config.tp_comm_split_ag
                if is_te_min_version("1.0.0", check_equality=False):
                    assert (
                        tp_comm_buffer_name is not None
                    ), "Buffer name should be set to configure communication overlap settings"
                    extra_kwargs["ub_name"] = tp_comm_buffer_name

        if self.config.symmetric_ar_type is not None:
            assert is_torch_min_version("2.7.0a0"), "Must have at least torch version 2.7 or higher"
            assert is_te_min_version("2.3.0") or get_te_version() == PkgVersion(
                "2.3.0.dev0+39c0e70"
            ), "Must have at least TE version 2.3 or higher to use symmetric memory all reduce"
            extra_kwargs["symmetric_ar_type"] = self.config.symmetric_ar_type

        gtp_remat_group = resolve_gtp_remat_group(pg_collection, is_expert)
        self.stride = stride

        self.te_quant_params: Optional[TEQuantizationParams] = None
        # Global name used to pick the per-module recipe; the model's later finish_init()
        # pass reuses it because named_modules() paths restart on every pipeline stage.
        self.quant_module_name = name
        self.finish_init(quant_config)
        init_quant_context = _get_fp8_model_init_for_quant_params(
            self.te_quant_params, torch.is_grad_enabled()
        )
        # Yield a separate gtp_output_size: the logical output_size is reused below for cpu-init
        # (divide(output_size, tp_size)), so it must stay unsharded.
        # rng_via_kwarg=False: TE's LayerNormLinear constructor has no rng_tracker_name kwarg.
        init_gtp_remat_context = _init_gtp_remat_context(
            self,
            output_size,
            gtp_remat_group,
            extra_kwargs,
            rng_via_kwarg=False,
            out_split_size=self.tp_size,
            replica_group=getattr(pg_collection, "dp_cp", None),
        )

        with init_quant_context, init_gtp_remat_context as gtp_output_size:
            super().__init__(
                in_features=input_size,
                out_features=gtp_output_size,
                eps=self.config.layernorm_epsilon,
                sequence_parallel=self.config.sequence_parallel,
                fuse_wgrad_accumulation=self.config.gradient_accumulation_fusion,
                tp_group=tp_group if torch.distributed.is_initialized() else None,
                tp_size=self.config.tensor_model_parallel_size,
                get_rng_state_tracker=(
                    get_cuda_rng_tracker if get_cuda_rng_tracker().is_initialized() else None
                ),
                init_method=(
                    condition_init_method(config, init_method)
                    if not config.use_cpu_initialization
                    else lambda w: None
                ),
                bias=bias,
                return_bias=self.te_return_bias,
                parallel_mode="column",
                return_layernorm_output=False,
                zero_centered_gamma=self.config.layernorm_zero_centered_gamma,
                **_te_name_kwarg(te.pytorch.LayerNormLinear, name, config),
                **extra_kwargs,
            )

        if self.config.normalization == "RMSNorm":
            self.layer_norm_weight.is_rmsnorm_weight = True

        # Set proper partition_stride
        setattr(self.weight, 'partition_stride', stride)
        if bias and hasattr(self, 'bias') and self.bias is not None:
            setattr(self.bias, 'partition_stride', stride)

        if config.use_cpu_initialization:
            output_size_per_partition = divide(output_size, self.tp_size)
            _ = _initialize_affine_weight_cpu(
                self.weight,
                output_size,
                input_size,
                output_size_per_partition,
                0,
                init_method=condition_init_method(config, init_method),
                stride=stride,
                return_master_weight=False,
                rank=self.tp_rank,
                world_size=self.tp_size,
                skip_set_tensor_parallel_attributes=True,
            )
            if bias:
                self.bias = Parameter(
                    torch.empty(output_size_per_partition, dtype=config.params_dtype)
                )
                set_tensor_model_parallel_attributes(self.bias, True, 0, stride)
                with torch.no_grad():
                    self.bias.zero_()
                setattr(self.bias, "allreduce", True)

    def finish_init(self, quantization_config: QuantizationConfig):
        """Post-init of quantization override"""
        if quantization_config is None:
            self.te_quant_params = None
        else:
            self.te_quant_params = TEQuantizationParams.parse_from_config(
                quantization_config, model_config=self.config
            )
        _check_batch_invariant_gemm_precision(self)

    def will_execute_quantized(self, is_context_quantized: bool) -> bool:
        """Returns whether the module is configured to execute quantized."""
        return _get_should_context_be_quantized_params(
            self.te_quant_params, self.training, is_context_quantized
        )

    def forward(self, x):
        """Forward."""
        _is_first_microbatch = _resolve_is_first_microbatch(self)
        quant_context = _get_fp8_autocast_for_quant_params(self.te_quant_params, self.training)

        # FP32 residual connections pass the FP32 residual stream into this fused module, but
        # TE LayerNormLinear requires its input dtype to match its BF16/FP16 parameters outside
        # torch.autocast. Tensor.to() is out-of-place, so this only narrows the local norm/linear
        # input; the residual tensor retained by TransformerLayer remains FP32.
        if x.dtype != self.layer_norm_weight.dtype:
            x = x.to(self.layer_norm_weight.dtype)

        with quant_context:
            out = super().forward(x, is_first_microbatch=_is_first_microbatch)

        self.is_first_microbatch = False

        # TE only returns a tuple when return_bias is True, otherwise
        # it returns a single Tensor, we always want to return two
        # values regardless of the arguments.
        if self.te_return_bias:
            return out
        return out, None

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 0, bias sharded"""
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            {"weight": 0, "bias": 0},
            sharded_offsets,
            tp_group=self._tp_group,
            dp_cp_group=metadata["dp_cp_group"],
        )

    @override
    def extra_repr(self) -> str:
        """Extra context to add to the module's string representation."""
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.use_bias}, "
            f"TP={self.tp_size}"
            + (
                f", GTP_remat={self.weight.gtp_remat_size}"
                if getattr(self.weight, "gtp_remat_size", None) is not None
                else ""
            )
        )

    def backward_dw(self):
        """Compute weight gradients during the backward pass if delay_wgrad_compute is enabled."""
        if self.config.delay_wgrad_compute:
            super().backward_dw()


class TEColumnParallelLinear(TELinear):
    """Wrapper for the Transformer-Engine's `Linear` layer
    but specialized similar to megatron's `ColumnParallelLinear` layer."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: TransformerConfig,
        init_method: Callable,
        gather_output: bool,
        bias: bool,
        skip_bias_add: bool,
        is_expert: bool,
        skip_weight_param_allocation: bool = False,
        tp_comm_buffer_name: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        stride: int = 1,
        name: str | None = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        """
        Args:
            name (str | None): module instance name passed top-down from its paranet module
            pg_collection (ProcessGroupCollection | None): process groups used by this layer.
                Falls back to the MPU global process groups when not given.
        """
        if not HAVE_TE:
            raise ImportError(
                "Transformer Engine is not installed. "
                "Please install it with `pip install transformer-engine`."
            )

        if gather_output:
            raise ValueError("Transformer Engine linear layers do not support gather_output = True")
        tp_group = get_tensor_model_parallel_group_if_none(tp_group, is_expert=is_expert)
        self._tp_group = tp_group
        world_size = get_pg_size(tp_group)
        rank = get_pg_rank(tp_group)
        self.stride = stride
        gtp_remat_group = resolve_gtp_remat_group(pg_collection, is_expert)

        super().__init__(
            input_size=input_size,
            output_size=output_size,
            parallel_mode="column",
            config=config,
            init_method=(
                condition_init_method(config, init_method)
                if not config.use_cpu_initialization
                else lambda w: None
            ),
            bias=bias,
            skip_bias_add=skip_bias_add,
            is_expert=is_expert,
            skip_weight_param_allocation=skip_weight_param_allocation,
            tp_comm_buffer_name=tp_comm_buffer_name,
            symmetric_ar_type=config.symmetric_ar_type,
            tp_group=tp_group,
            name=name,
            gtp_remat_group=gtp_remat_group,
            gtp_replica_group=getattr(pg_collection, "expt_dp" if is_expert else "dp_cp", None),
        )

        # Set proper partition_stride
        setattr(self.weight, 'partition_stride', stride)
        if bias and hasattr(self, 'bias') and self.bias is not None:
            setattr(self.bias, 'partition_stride', stride)

        if config.use_cpu_initialization:
            output_size_per_partition = divide(output_size, world_size)
            _ = _initialize_affine_weight_cpu(
                self.weight,
                output_size,
                input_size,
                output_size_per_partition,
                0,
                init_method=condition_init_method(config, init_method),
                stride=stride,
                return_master_weight=False,
                rank=rank,
                world_size=world_size,
                skip_set_tensor_parallel_attributes=True,
            )
            if bias:
                self.bias = Parameter(
                    torch.empty(output_size_per_partition, dtype=config.params_dtype)
                )
                set_tensor_model_parallel_attributes(self.bias, True, 0, stride)
                with torch.no_grad():
                    self.bias.zero_()
                setattr(self.bias, "allreduce", True)

        if is_expert:
            use_expert_pgs = (
                config.expert_model_parallel_size > 1
                or config.expert_tensor_parallel_size != config.tensor_model_parallel_size
                or config.expert_gtp_weight_remat_size != config.gtp_weight_remat_size
            )
            _set_expert_parameter_attributes(self, "column", use_expert_pgs)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 0, bias sharded"""
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            {"weight": 0, "bias": 0},
            sharded_offsets,
            tp_group=self._tp_group,
            dp_cp_group=metadata["dp_cp_group"],
        )

    @override
    def extra_repr(self) -> str:
        """Extra context to add to the module's string representation."""
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.use_bias}, "
            f"TP={self.tp_size}"
            + (
                f", GTP_remat={self.weight.gtp_remat_size}"
                if getattr(self.weight, "gtp_remat_size", None) is not None
                else ""
            )
        )

    def backward_dw(self):
        """Compute weight gradients during the backward pass if delay_wgrad_compute is enabled."""
        if self.config.delay_wgrad_compute:
            super().backward_dw()


class TELMHeadColumnParallelLinear(TEColumnParallelLinear):
    """Wrapper for ``TEColumnParallelLinear`` used as the LM-head output projection under MXFP8.

    Drop-in replacement for the ``tensor_parallel.ColumnParallelLinear`` LM head:
    ``delay_wgrad_compute`` is forced off to mirror its no-op ``backward_dw``,
    and ``get/set_extra_state`` match the bf16 LM head's state-dict shim. The
    LM-head kwargs ``keep_master_weight_for_test``, ``skip_weight_param_allocation``,
    ``defer_embedding_wgrad_compute`` buffers, ``disable_grad_reduce``, and ``output_dtype`` are
    accepted to preserve the ``ColumnParallelLinear`` signature but currently
    raise when set non-default — TE will not support them natively, so they
    would have to be implemented in this subclass, which has not been done yet.

    Active only when ``fp8_output_proj=True`` with ``fp8_recipe='mxfp8'``, or with an FP4 model,
    whose LM head runs under its own MXFP8 autocast.
    """

    def __init__(
        self,
        input_size,
        output_size,
        *,
        config,
        init_method,
        bias=True,
        gather_output=False,
        stride=1,
        keep_master_weight_for_test=False,
        skip_bias_add=False,
        skip_weight_param_allocation: bool = False,
        embedding_activation_buffer=None,
        grad_output_buffer=None,
        is_expert: bool = False,
        tp_comm_buffer_name: Optional[str] = None,
        disable_grad_reduce: bool = False,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        output_dtype: Optional[torch.dtype] = None,
    ):
        from megatron.core.fp8_utils import is_mxfp8_output_proj_active

        if not is_mxfp8_output_proj_active(config):
            raise RuntimeError(
                "TELMHeadColumnParallelLinear is only valid when fp8_output_proj=True, with "
                "fp8=True and fp8_recipe='mxfp8' or with fp4."
            )
        if keep_master_weight_for_test:
            raise ValueError("TE output projection does not support keep_master_weight_for_test.")
        if skip_weight_param_allocation:
            raise ValueError("TE output projection does not support skip_weight_param_allocation.")
        if embedding_activation_buffer is not None or grad_output_buffer is not None:
            raise ValueError(
                "TE MXFP8 output projection does not support defer_embedding_wgrad_compute."
            )
        if disable_grad_reduce:
            raise ValueError("TE output projection does not support disable_grad_reduce.")
        if output_dtype is not None:
            raise ValueError("TE MXFP8 output projection does not support output_dtype.")

        te_config = copy.copy(config)
        # Match ColumnParallelLinear.backward_dw's no-op so the LM head keeps
        # the same wgrad-timing behavior it had before this subclass existed.
        te_config.delay_wgrad_compute = False
        # Transformer Engine has no user buffer for the vocabulary projection.
        te_config.tp_comm_overlap = False

        super().__init__(
            input_size=input_size,
            output_size=output_size,
            config=te_config,
            init_method=init_method,
            gather_output=False,
            bias=bias,
            skip_bias_add=skip_bias_add,
            is_expert=is_expert,
            skip_weight_param_allocation=skip_weight_param_allocation,
            tp_comm_buffer_name=tp_comm_buffer_name,
            tp_group=tp_group,
            pg_collection=pg_collection,
            stride=stride,
        )

        self.input_size = input_size
        self.output_size = output_size
        self.output_size_per_partition = divide(output_size, self.tp_size)
        self.gather_output = gather_output
        self.skip_bias_add = skip_bias_add
        self.embedding_activation_buffer = None
        self.grad_output_buffer = None
        self.disable_grad_reduce = False
        self.tp_group = self._tp_group

        self._register_load_state_dict_pre_hook(
            lambda state_dict, prefix, *args, **kwargs: state_dict.setdefault(
                f"{prefix}_extra_state"
            )
        )

    def get_extra_state(self):
        """Return None to match ``ColumnParallelLinear``'s no-extra-state shim.

        Keeps the LM-head state dict compatible across the bf16 / MXFP8 swap.
        """
        return None

    def set_extra_state(self, state):
        """No-op to match ``ColumnParallelLinear.set_extra_state`` (ignored)."""
        return

    def forward(
        self,
        input_: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
        output_dtype: Optional[torch.dtype] = None,
    ):
        """Run TE MXFP8 output projection. Returns ``(output, bias)``."""
        # The MXFP8 output projection is FP8/FP4-only; validation rejects custom recipes.
        from megatron.core.fp8_utils import get_fp8_context  # noqa: TID251

        if weight is not None and weight is not self.weight:
            raise RuntimeError("TE MXFP8 output projection does not support runtime weight.")
        if output_dtype is not None and output_dtype != input_.dtype:
            raise ValueError("TE MXFP8 output projection does not support output_dtype.")

        if self.config.fp4:
            # An FP4 model has no FP8 context: run the LM head under its own MXFP8 autocast.
            # MXFP8 needs no amax reduction, so no group is passed.
            lm_head_context = fp8_autocast(
                enabled=True,
                fp8_recipe=te.common.recipe.MXFP8BlockScaling(
                    fp8_format=te.common.recipe.Format.E4M3
                ),
            )
        else:
            lm_head_context = get_fp8_context(self.config)
        with lm_head_context:
            torch.cuda.nvtx.range_push("mxfp8_output_proj_telinear")
            try:
                output_parallel, output_bias = super().forward(input_)
            finally:
                torch.cuda.nvtx.range_pop()

        gather_output = self.gather_output
        if runtime_gather_output is not None:
            gather_output = runtime_gather_output
        if gather_output:
            output = gather_from_tensor_model_parallel_region(output_parallel, group=self.tp_group)
        else:
            output = output_parallel
        return output, output_bias


class TERowParallelLinear(TELinear):
    """Wrapper for the Transformer-Engine's `Linear` layer
    but specialized similar to megatron's `RowParallelLinear` layer."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: TransformerConfig,
        init_method: Callable,
        bias: bool,
        input_is_parallel: bool,
        skip_bias_add: bool,
        is_expert: bool,
        tp_comm_buffer_name: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: str | None = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        """
        Args:
            name (str | None): module instance name passed top-down from its paranet module
            pg_collection (ProcessGroupCollection | None): process groups used by this layer.
                Falls back to the MPU global process groups when not given.
        """
        if not HAVE_TE:
            raise ImportError(
                "Transformer Engine is not installed. "
                "Please install it with `pip install transformer-engine`."
            )

        if not input_is_parallel:
            raise ValueError(
                "Transformer Engine linear layers do not support input_is_parallel = False"
            )
        tp_group = get_tensor_model_parallel_group_if_none(tp_group, is_expert=is_expert)
        self._tp_group = tp_group
        gtp_remat_group = resolve_gtp_remat_group(pg_collection, is_expert)

        super().__init__(
            input_size=input_size,
            output_size=output_size,
            parallel_mode="row",
            config=config,
            init_method=(
                condition_init_method(config, init_method)
                if not config.use_cpu_initialization
                else lambda w: None
            ),
            bias=bias,
            skip_bias_add=skip_bias_add,
            skip_weight_param_allocation=False,
            # We don't currently use this for row parallel layers # pylint: disable=line-too-long
            is_expert=is_expert,
            tp_comm_buffer_name=tp_comm_buffer_name,
            symmetric_ar_type=config.symmetric_ar_type,
            tp_group=tp_group,
            name=name,
            gtp_remat_group=gtp_remat_group,
            gtp_replica_group=getattr(pg_collection, "expt_dp" if is_expert else "dp_cp", None),
        )
        if config.use_cpu_initialization:
            world_size = get_pg_size(tp_group)
            rank = get_pg_rank(tp_group)
            input_size_per_partition = divide(input_size, world_size)
            self.master_weight = _initialize_affine_weight_cpu(
                self.weight,
                output_size,
                input_size,
                input_size_per_partition,
                1,
                init_method=condition_init_method(config, init_method),
                stride=1,
                return_master_weight=False,
                params_dtype=config.params_dtype,
                rank=rank,
                world_size=world_size,
                skip_set_tensor_parallel_attributes=True,
            )
            if bias:
                self.bias = Parameter(torch.empty(output_size, dtype=config.params_dtype))
                # Always initialize bias to zero.
                with torch.no_grad():
                    self.bias.zero_()
                setattr(self.bias, "allreduce", True)
                setattr(self.bias, "sequence_parallel", config.sequence_parallel)

        if is_expert:
            use_expert_pgs = (
                config.expert_model_parallel_size > 1
                or config.expert_tensor_parallel_size != config.tensor_model_parallel_size
                or config.expert_gtp_weight_remat_size != config.gtp_weight_remat_size
            )
            _set_expert_parameter_attributes(self, "row", use_expert_pgs)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 1, bias not sharded"""
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            {"weight": 1},
            sharded_offsets,
            tp_group=self._tp_group,
            dp_cp_group=metadata["dp_cp_group"],
        )

    @override
    def extra_repr(self) -> str:
        """Extra context to add to the module's string representation."""
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.use_bias}, "
            f"TP={self.tp_size}"
            + (
                f", GTP_remat={self.weight.gtp_remat_size}"
                if getattr(self.weight, "gtp_remat_size", None) is not None
                else ""
            )
        )

    def backward_dw(self):
        """Compute weight gradients during the backward pass if delay_wgrad_compute is enabled."""
        if self.config.delay_wgrad_compute:
            super().backward_dw()


class TEGatedDeltaNetAttention(torch.nn.Module):
    """Adapt Megatron GDN kernel inputs to Transformer Engine's GatedDeltaNetAttention."""

    def __init__(
        self, num_attention_heads: int, qk_head_dim: int, value_head_dim: int, layer_number: int
    ) -> None:
        super().__init__()
        if not HAVE_TE_GDN:
            raise ImportError("Transformer Engine GatedDeltaNetAttention (GDN) is not available.")
        self.num_attention_heads = num_attention_heads
        self.qk_head_dim = qk_head_dim
        self.value_head_dim = value_head_dim
        self.layer_number = layer_number
        self.te_attention = self._make_te_attention(num_attention_heads)
        # TE GDN has no parameters. Keep runtime variants outside module registration
        # so selecting another head count does not change checkpoint state.
        self._runtime_attentions: dict[int, torch.nn.Module] = {}

    def _make_te_attention(self, num_attention_heads: int) -> torch.nn.Module:
        """Build a TE adapter whose head geometry remains fixed across forwards."""
        assert _TE_LINEAR_ATTENTION is not None
        attention = _TE_LINEAR_ATTENTION(
            num_attention_heads=num_attention_heads,
            kv_channels=(self.qk_head_dim, self.value_head_dim),
            qkv_format="bshd",
            layer_number=self.layer_number,
        )
        assert not any(True for _ in attention.parameters()) and not any(
            True for _ in attention.buffers()
        ), "TE GDN runtime variants are cached outside module registration and must be stateless"
        return attention

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run TE GDN through the FLA-compatible Megatron kernel interface."""
        del kwargs

        runtime_heads = q.shape[-2]
        attention = self.te_attention
        if runtime_heads != self.num_attention_heads:
            if runtime_heads not in self._runtime_attentions:
                self._runtime_attentions[runtime_heads] = self._make_te_attention(runtime_heads)
            attention = self._runtime_attentions[runtime_heads]
            attention.train(self.training)

        batch, sequence = q.shape[:2]
        qkv_format = "bshd"
        if cu_seqlens is not None:
            qkv_format = "thd"
            q, k, v = (tensor.reshape(-1, *tensor.shape[2:]) for tensor in (q, k, v))
            g, beta = (tensor.reshape(-1, tensor.shape[-1]) for tensor in (g, beta))

        result = attention(
            q,
            k,
            v,
            qkv_format=qkv_format,
            cu_seqlens=cu_seqlens,
            g=g.float(),
            beta=beta.float(),
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if output_final_state:
            output, final_state = result
        else:
            output = result
            final_state = None

        output = output.reshape(batch, sequence, -1, self.value_head_dim)
        return output, final_state


# Some patched TE builds expose a `softcap` kwarg on DotProductAttention without bumping the TE
# version number, so we probe the signature once instead of gating on is_te_min_version().
_te_dpa_supports_softcap = (
    "softcap" in inspect.signature(te.pytorch.DotProductAttention.__init__).parameters
)
_te_dpa_supports_no_load_balance = (
    hasattr(getattr(te.pytorch, "CPLoadBalancingStrategy", None), "NO_LOAD_BALANCE")
    and "load_balancing_strategy"
    in inspect.signature(te.pytorch.DotProductAttention.set_context_parallel_group).parameters
)


def _packed_view_strides(view: Tensor, count: int, interleave_dim: int) -> Tuple[int, ...]:
    """Strides of one of ``count`` views interleaved at ``interleave_dim`` (-3 or -2) of a dense
    buffer, e.g. q of a dense ``[s, b, h, 3, d]`` buffer for ``count=3, interleave_dim=-2``."""
    shape = list(view.shape)
    shape.insert(view.dim() + interleave_dim + 1, count)
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    del strides[view.dim() + interleave_dim + 1]
    return tuple(strides)


def _te_reads_as_packed(views: Tuple[Tensor, ...], offset: int) -> bool:
    """Whether TE's ``get_qkv_layout`` takes ``views`` (q, k, v or k, v) for one packed buffer at
    storage offset ``offset``, and its fused backend then reads each view with its own strides."""
    heads, dim = views[0].shape[-2:]
    # TE tries the interleave before the heads (sb3hd, sbhd_sb2hd) first, then the one after them
    # (sbh3d, sbhd_sbh2d), and takes the first whose storage offsets match.
    for interleave_dim, step in ((-3, heads * dim), (-2, dim)):
        if all(view.storage_offset() == offset + i * step for i, view in enumerate(views)):
            # Size-1 dims are never stepped along, so their strides do not matter.
            return all(
                size == 1 or stride == packed_stride
                for view in views
                for size, stride, packed_stride in zip(
                    view.shape,
                    view.stride(),
                    _packed_view_strides(view, len(views), interleave_dim),
                )
            )
    return False


def _dense_unpacked_qkv(query: Tensor, key: Tensor, value: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Return q, k and v in the memory layouts TE's DotProductAttention reads them with.

    TE derives a qkv_layout from the inputs' storages, offsets and strides (``get_qkv_layout``),
    and its fused (cuDNN) backend reads every tensor with the strides of that layout, not with
    the tensor's own. Views that share one storage at the offsets of a packed layout (q, k and v:
    ``sb3hd``, ``sbh3d``; k and v: ``sbhd_sb2hd``, ``sbhd_sbh2d``) are read as views of a dense
    packed buffer. Every other tensor is read as dense in its format (``sbhd``, ``bshd`` or
    ``thd``). So a strided view that is not packed (static inference's query split off the fused
    QKV projection, a batch slice of the static KV cache), or a view of a packed buffer that is
    not dense, would be read wrongly. This mirrors TE's detection: dense tensors and the packed
    views TE reads correctly (training's fused QKV, cross-attention's fused KV) are passed as
    they are, and every other input is made contiguous. It reads only host-side metadata.
    """
    if query.is_contiguous() and key.is_contiguous() and value.is_contiguous():
        return query, key, value
    # Local import: fp8_utils imports this module.
    from megatron.core.fp8_utils import is_float8tensor

    if any(is_float8tensor(t) for t in (query, key, value)):
        # TE detects the layout of quantized q/k/v from their data, not from these wrappers.
        return query, key, value
    q_storage, k_storage, v_storage = (t.untyped_storage().data_ptr() for t in (query, key, value))
    shared = q_storage == k_storage == v_storage
    if (
        shared
        and query.shape == key.shape == value.shape
        and query.stride() == key.stride() == value.stride()
        and _te_reads_as_packed((query, key, value), offset=0)
    ):
        return query, key, value
    if not query.is_contiguous():
        query = query.contiguous()
        shared = False
    if (
        k_storage == v_storage
        and key.shape[:-1] == value.shape[:-1]
        and [s / key.shape[-1] for s in key.stride()[:-1]]
        == [s / value.shape[-1] for s in value.stride()[:-1]]
        and _te_reads_as_packed((key, value), offset=query.numel() if shared else 0)
    ):
        return query, key, value
    return query, key.contiguous(), value.contiguous()


class TEDotProductAttention(te.pytorch.DotProductAttention):
    """Wrapper for the Transformer-Engine's `DotProductAttention` layer
    that also has "flash attention" enabled.

    Note that if no pg_collection is passed and Megatron's parallel_state has
    not been initialized yet, the tp_group and cp_group passed to TE will be
    None and must be set later via set_tensor_parallel_group() and
    set_context_parallel_group(). A pg_collection that is passed must hold the
    context-parallel group when context_parallel_size > 1.
    """

    cp_stream: torch.cuda.Stream = None

    def __init__(
        self,
        config: TransformerConfig,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: Optional[float] = None,
        softmax_scale: Optional[float] = None,
        k_channels: Optional[int] = None,
        v_channels: Optional[int] = None,
        num_splits: Optional[int] = None,
        cp_comm_type: Optional[str] = "p2p",
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: str | None = None,
    ):
        if not HAVE_TE:
            raise ImportError(
                "Transformer Engine is not installed. "
                "Please install it with `pip install transformer-engine`."
            )
        # Refuse, before building anything, a TE/FlashAttention-4 pairing that would zero this
        # layer's causal attention. Checked here, where TE attention is built, and not from the
        # config: the layer spec, not config.transformer_impl, decides whether TE attention runs.
        check_te_flash_attention_4_window(config, attn_mask_type, layer_number)

        self.config = config
        self.te_forward_mask_type = False
        self.qkv_format: str = "sbhd"
        # Default to 1 split when batch-invariant mode is enabled, unless explicitly overridden
        self.num_splits: Optional[int] = (
            1 if (num_splits is None and self.config.batch_invariant_mode) else num_splits
        )

        if self.config.apply_query_key_layer_scaling != bool(
            int(os.getenv("NVTE_APPLY_QK_LAYER_SCALING", "0"))
        ):
            raise ValueError(
                f"apply_query_key_layer_scaling is {self.config.apply_query_key_layer_scaling} "
                f"but environment variable NVTE_APPLY_QK_LAYER_SCALING is "
                f"{os.getenv('NVTE_APPLY_QK_LAYER_SCALING')}. Transformer Engine does not support "
                f"setting query key layer scaling via argument, so these two must match."
            )

        extra_kwargs: dict[str, Any] = {}
        if is_te_min_version("0.11.0"):
            extra_kwargs["num_gqa_groups"] = self.config.num_query_groups
        elif self.config.num_query_groups != self.config.num_attention_heads:
            raise ValueError(
                f"Transformer Engine v{get_te_version()} does not support Grouped Query Attention, "
                f"use a newer version of Transformer Engine. "
                f"(num_query_groups ({self.config.num_query_groups}) != "
                f"num_attention_heads ({self.config.num_attention_heads}))"
            )

        if pg_collection is None:
            warn_global_process_group_fallback(type(self).__name__)
            pg_collection = ProcessGroupCollection(
                tp=get_tensor_model_parallel_group(check_initialized=False),
                cp=get_context_parallel_group(check_initialized=False),
                hcp=get_hierarchical_context_parallel_groups(check_initialized=False),
            )
        else:
            # ProcessGroupCollection returns None for a group that was never set, so a hasattr
            # check cannot detect a missing one. cp is only read when context parallelism is on.
            groups = vars(pg_collection)
            if groups.get("tp") is None:
                raise ValueError("TEDotProductAttention pg_collection must have a tp process group")
            if groups.get("cp") is None and self.config.context_parallel_size > 1:
                raise ValueError(
                    "TEDotProductAttention pg_collection must have a cp process group when "
                    "context_parallel_size > 1"
                )
        self._tp_group = pg_collection.tp

        if is_te_min_version("0.10.0"):
            extra_kwargs["attention_type"] = attention_type
            # older version don't need attention_type

        if is_te_min_version("0.12.0", check_equality=False):
            self.te_forward_mask_type = True

        # Batch-invariant CP is TE's all-gather CP: each local query chunk runs one FA4 call
        # (num_splits=1) on the gathered K/V prefix, the same per-row computation as at CP=1.
        if self.config.batch_invariant_mode and self.config.context_parallel_size > 1:
            assert cp_comm_type == "all_gather", (
                "Batch-invariant context parallelism supports only cp_comm_type='all_gather', "
                f"got {cp_comm_type!r}."
            )
            assert is_te_min_version("2.20.0"), (
                "Batch-invariant all-gather context parallelism needs FlashAttention 4 in TE's "
                f"context-parallel attention (Transformer-Engine >= 2.20.0), found "
                f"v{get_te_version()}."
            )
            assert self.config.flash_attention_version == 4, (
                "Batch-invariant all-gather context parallelism supports only "
                f"flash_attention_version=4, got {self.config.flash_attention_version}."
            )
            assert (
                self.config.softmax_type == "vanilla"
            ), "Batch-invariant context parallelism supports only softmax_type='vanilla'."
            assert not (self.config.qk_clip or self.config.log_max_attention_logit), (
                "Batch-invariant context parallelism does not support qk_clip or "
                "log_max_attention_logit."
            )

        # This check is important as CP config can be disabled while having a valid CP group
        # Example - Disabling CP for encoder while a valid CP group exists for decoder
        if self.config.context_parallel_size > 1:
            assert is_te_min_version(
                "1.0.0"
            ), "Only Transformer-Engine version >= 1.0.0 supports context parallelism!"
            if getattr(TEDotProductAttention, "cp_stream") is None:
                TEDotProductAttention.cp_stream = torch.cuda.Stream()
            extra_kwargs["cp_group"] = pg_collection.cp
            extra_kwargs["cp_global_ranks"] = torch.distributed.get_process_group_ranks(
                pg_collection.cp
            )
            extra_kwargs["cp_stream"] = TEDotProductAttention.cp_stream
            if is_te_min_version("1.10.0"):
                if cp_comm_type is None:
                    extra_kwargs["cp_comm_type"] = "p2p"
                elif cp_comm_type == "a2a+p2p":
                    assert is_te_min_version("1.12.0"), (
                        f"Transformer-Engine v{get_te_version()} must be >= 1.12.0 to support"
                        "hierarchical cp commucation."
                    )
                    extra_kwargs["cp_comm_type"] = "a2a+p2p"
                    # The global-group fallbacks and use_mpu_process_groups() carry hcp; a
                    # collection built for another grid must set it.
                    if vars(pg_collection).get("hcp") is None:
                        raise ValueError(
                            "TEDotProductAttention with cp_comm_type='a2a+p2p' requires "
                            "pg_collection.hcp (the hierarchical context-parallel groups)"
                        )
                    extra_kwargs["cp_group"] = pg_collection.hcp
                else:
                    extra_kwargs["cp_comm_type"] = cp_comm_type

        if self.config.deterministic_mode:
            if int(os.getenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")) != 0:
                raise RuntimeError(
                    "deterministic_mode is on and we are using DotProductAttention from "
                    "Transformer Engine, but NVTE_ALLOW_NONDETERMINISTIC_ALGO is not 0. "
                    f"Currently set to: {os.getenv('NVTE_ALLOW_NONDETERMINISTIC_ALGO', 'not set')}."
                )

        if is_layer_window_attention(
            config.window_size, config.window_attn_skip_freq, layer_number
        ):
            # Check version
            assert is_te_min_version("1.2.0"), (
                f"Transformer-Engine v{get_te_version()} must be >= 1.2.0 to support"
                "sliding window attention."
            )
            extra_kwargs["window_size"] = config.window_size

        if is_te_min_version("1.10.0"):
            # TE 1.10.0 introduces the ability to set the different k and v channels
            kv_channels = (
                (k_channels, v_channels)
                if k_channels is not None and v_channels is not None
                else self.config.kv_channels
            )
            extra_kwargs["softmax_scale"] = softmax_scale
        else:
            kv_channels = self.config.kv_channels

        if self.config.softmax_type != "vanilla":
            assert is_te_min_version("2.8.0"), (
                f"Transformer-Engine v{get_te_version()} must be >= 2.8.0 to support"
                "`softmax_type`."
            )
            extra_kwargs["softmax_type"] = self.config.softmax_type

        if self.config.attn_logit_softcapping is not None:
            assert _te_dpa_supports_softcap, (
                f"Transformer-Engine v{get_te_version()} does not expose a `softcap` argument on "
                "DotProductAttention, so `attn_logit_softcapping` cannot be used. Install a TE "
                "build with softcap support or unset `attn_logit_softcapping`."
            )
            extra_kwargs["softcap"] = self.config.attn_logit_softcapping

        self.kept_packed_seq_params = set(
            field.name for field in dataclasses.fields(PackedSeqParams)
        )

        if get_te_version() < PkgVersion("1.3.0"):
            # TE 1.3.0 introduces precomputing max_seqlen to remove unnecessary kernels and D2H
            # copies (#555)
            # These two arguments did not exist prior to 1.3.0
            self.kept_packed_seq_params.discard("max_seqlen_q")
            self.kept_packed_seq_params.discard("max_seqlen_kv")

        if get_te_version() < PkgVersion("1.10.0"):
            # TE 1.8.0 introduces cu_seqlens_padded which is the cu_seqlens with paddings counted
            # in each individual sequence in THD format dataset
            # These two arguments did not exist prior to 1.8.0. Full support added in 1.10.0 (#1012)
            self.kept_packed_seq_params.discard("cu_seqlens_q_padded")
            self.kept_packed_seq_params.discard("cu_seqlens_kv_padded")

        # total_tokens and seq_idx are only for Mamba and should not be forwarded to TE attention.
        # tokens_per_sample is only for MoE sequence-level aux loss reshaping.
        self.kept_packed_seq_params.discard("total_tokens")
        self.kept_packed_seq_params.discard("seq_idx")
        self.kept_packed_seq_params.discard("tokens_per_sample")
        self.kept_packed_seq_params.discard("cp_scatter_cache")
        self.kept_packed_seq_params.discard("cp_partition_mode")
        self.kept_packed_seq_params.discard("cp_layout_views")
        # Runtime groups belong to MCore layout conversion and CP binding, not TE's forward API.
        self.kept_packed_seq_params.difference_update({"cp_group", "local_cp_size", "tp_cp_group"})

        if get_te_version() < PkgVersion("2.2.0"):
            self.kept_packed_seq_params.discard("pad_between_seqs")

        if config.qk_clip or config.log_max_attention_logit:
            # qk-clip is only supported in TE 2.9.0 and later
            assert is_te_min_version("2.9.0"), "qk-clip is only supported in TE 2.9.0 and later"

            # TE 2.9.0 introduces return_max_logit for qk-clip getting the max attention logits
            extra_kwargs["return_max_logit"] = True
            self.current_max_attn_logits = None

        super().__init__(
            num_attention_heads=self.config.num_attention_heads,
            kv_channels=kv_channels,
            attention_dropout=(
                self.config.attention_dropout if attention_dropout is None else attention_dropout
            ),
            attn_mask_type=attn_mask_type.name,
            sequence_parallel=self.config.sequence_parallel,
            tp_size=self.config.tensor_model_parallel_size,
            get_rng_state_tracker=(
                get_cuda_rng_tracker if get_cuda_rng_tracker().is_initialized() else None
            ),
            tp_group=pg_collection.tp,
            layer_number=layer_number,
            **_te_name_kwarg(te.pytorch.DotProductAttention, name, config),
            **extra_kwargs,
        )

        # TE creates a head-sharded learnable softmax_offset but does not mark it TP.
        # Mark it so clip-norm includes every rank's sink grads. The helper asserts
        # that TE has not already set the tensor-parallel attributes.
        if self.config.softmax_type == "learnable":
            set_tensor_model_parallel_attributes(self.softmax_offset, True, 0, 1)

        if self.config.attention_cp_layout == "contiguous":
            self.fused_attention.register_forward_hook(
                self._make_fused_cp_grad_contiguous, with_kwargs=True
            )
            cp_comm_type = cp_comm_type or self.cp_comm_type
            cp_groups = self.cp_group if isinstance(self.cp_group, list) else [self.cp_group]
            if any(get_pg_size(group) > 1 for group in cp_groups):
                if cp_comm_type != "all_gather":
                    raise ValueError("Contiguous attention CP requires cp_comm_type='all_gather'.")
                if not _te_dpa_supports_no_load_balance:
                    raise RuntimeError(
                        "Contiguous attention CP requires a Transformer Engine build with "
                        "CPLoadBalancingStrategy.NO_LOAD_BALANCE support."
                    )
                if self.attention_type != "self":
                    raise ValueError("Contiguous attention CP only supports self-attention.")
            self.set_context_parallel_group(
                self.cp_group, self.cp_global_ranks, self.cp_stream, cp_comm_type
            )

    @staticmethod
    def _make_fused_cp_grad_contiguous(_module, _inputs, kwargs, output):
        """Work around TE's fused THD all-gather backward ignoring gradient strides."""
        if (
            kwargs.get("qkv_layout", "").startswith("t")
            and kwargs.get("cp_comm_type") == "all_gather"
            and get_pg_size(kwargs.get("cp_group")) > 1
        ):
            output = output[0] if isinstance(output, tuple) else output
            if output.requires_grad:
                output.register_hook(lambda grad: grad.contiguous())

    def set_context_parallel_group(
        self, cp_group, cp_global_ranks, cp_stream, cp_comm_type="p2p", load_balancing_strategy=None
    ):
        """Keep TE's partition strategy consistent when a caller rebinds the CP group."""
        cp_groups = cp_group if isinstance(cp_group, list) else [cp_group]
        if self.config.attention_cp_layout == "contiguous" and any(
            get_pg_size(group) > 1 for group in cp_groups
        ):
            load_balancing_strategy = te.pytorch.CPLoadBalancingStrategy.NO_LOAD_BALANCE
        kwargs = {}
        if load_balancing_strategy is not None:
            kwargs["load_balancing_strategy"] = load_balancing_strategy
        super().set_context_parallel_group(
            cp_group, cp_global_ranks, cp_stream, cp_comm_type, **kwargs
        )

    @contextmanager
    def _temporary_runtime_context_parallel_group(
        self, packed_seq_params: Optional[PackedSeqParams]
    ):
        """Bind TE to one microbatch's CP group and restore it on every exit path."""
        if packed_seq_params is None or packed_seq_params.local_cp_size is None:
            yield
            return

        runtime_cp_group = resolve_cp_group(self.cp_group, packed_seq_params)
        assert runtime_cp_group is not None
        original_cp_group = self.cp_group
        original_cp_global_ranks = self.cp_global_ranks

        try:
            if runtime_cp_group.size() == 1:
                # Dynamic CP metadata retains the singleton group, while TE
                # must see CP disabled for this microbatch.
                self.set_context_parallel_group(None, None, None, self.cp_comm_type)
            else:
                if TEDotProductAttention.cp_stream is None:
                    TEDotProductAttention.cp_stream = torch.cuda.Stream()
                self.set_context_parallel_group(
                    runtime_cp_group,
                    torch.distributed.get_process_group_ranks(runtime_cp_group),
                    TEDotProductAttention.cp_stream,
                    self.cp_comm_type,
                )
            yield
        finally:
            if original_cp_group is None or original_cp_group.size() == 1:
                self.set_context_parallel_group(None, None, None, self.cp_comm_type)
            else:
                self.set_context_parallel_group(
                    original_cp_group,
                    original_cp_global_ranks,
                    TEDotProductAttention.cp_stream,
                    self.cp_comm_type,
                )

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Optional[Tensor],
        attn_mask_type: AttnMaskType,
        attention_bias: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        num_splits: Optional[int] = None,
        bf16_backward: Optional[bool] = None,
    ) -> torch.Tensor:
        """Forward."""
        with self._temporary_runtime_context_parallel_group(packed_seq_params):
            return self._forward(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                num_splits=num_splits,
                bf16_backward=bf16_backward,
            )

    def _forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Optional[Tensor],
        attn_mask_type: AttnMaskType,
        attention_bias: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        num_splits: Optional[int] = None,
        bf16_backward: Optional[bool] = None,
    ) -> torch.Tensor:
        """Run TE attention after the runtime CP binding has been installed."""
        query, key, value = _dense_unpacked_qkv(query, key, value)

        # Default to constructor-provided num_splits unless explicitly overridden
        if num_splits is None:
            num_splits = self.num_splits
        if num_splits is not None:
            assert is_te_min_version("2.10.0"), (
                f"Transformer-Engine v{get_te_version()} must be >= 2.10.0 to support" "num_splits."
            )

        packed_seq_kwargs = (
            {key: getattr(packed_seq_params, key) for key in self.kept_packed_seq_params}
            if packed_seq_params is not None
            else {}
        )
        qkv_format = packed_seq_kwargs.get('qkv_format', self.qkv_format)

        if self.config.attention_cp_layout == "contiguous" and get_pg_size(self.cp_group) > 1:
            if attention_bias is not None:
                raise ValueError("Contiguous attention CP does not support attention bias.")
            if qkv_format == "sbhd":
                if attn_mask_type != AttnMaskType.causal:
                    raise ValueError(
                        "Padded contiguous attention CP requires THD sequence metadata."
                    )
                # Adapt dense inputs to the THD format required by TE's no-load-balance CP.
                from transformer_engine.pytorch.attention.dot_product_attention.utils import (
                    get_full_cu_seqlens,
                )

                seq_length = query.size(0) * self.cp_group.size()
                cu_seqlens = get_full_cu_seqlens(1, seq_length, query.device)
                sample_params = PackedSeqParams(
                    qkv_format="thd",
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_kv=cu_seqlens,
                    cu_seqlens_q_padded=cu_seqlens,
                    cu_seqlens_kv_padded=cu_seqlens,
                    max_seqlen_q=seq_length,
                    max_seqlen_kv=seq_length,
                    pad_between_seqs=False,
                )
                outputs = [
                    self._forward(
                        q.contiguous(),
                        k.contiguous(),
                        v.contiguous(),
                        None,
                        attn_mask_type,
                        packed_seq_params=sample_params,
                        num_splits=num_splits,
                        bf16_backward=bf16_backward,
                    )
                    for q, k, v in zip(query.unbind(1), key.unbind(1), value.unbind(1))
                ]
                return outputs[0].unsqueeze(1) if len(outputs) == 1 else torch.stack(outputs, dim=1)
            if qkv_format != "thd":
                raise ValueError("Contiguous attention CP requires SBHD or THD input.")

        attention_bias_kwargs = {}
        if attention_bias is not None:
            assert is_te_min_version("1.2.0"), (
                f"Transformer-Engine v{get_te_version()} must be >= 1.2.0 to support"
                "`attention_bias`."
            )
            attention_bias_kwargs = dict(
                core_attention_bias_type="post_scale_bias", core_attention_bias=attention_bias
            )

        if attn_mask_type == AttnMaskType.no_mask and self.config.window_size is not None:
            if (qkv_format == "bshd" and query.size(1) == 1) or (
                qkv_format == "sbhd" and query.size(0) == 1
            ):
                #  need to change mask type for SWA inference decode stage.
                attn_mask_type = AttnMaskType.causal_bottom_right
        if self.te_forward_mask_type:
            if qkv_format == "thd" and is_te_min_version("1.7.0"):
                # thd format uses flash attention with cuDNN kernel which requires is_padding=True,
                # so the only acceptable mask types are `padding_causal` and `padding`. These do not
                # necessarily indicate there are padded tokens in the sequence.
                if attn_mask_type == AttnMaskType.causal:
                    attn_mask_type = AttnMaskType.padding_causal
                elif attn_mask_type == AttnMaskType.no_mask:
                    attn_mask_type = AttnMaskType.padding
            _fa_kwargs = dict(
                attn_mask_type=attn_mask_type.name, **attention_bias_kwargs, **packed_seq_kwargs
            )
            if num_splits is not None:
                _fa_kwargs["num_splits"] = num_splits
            if bf16_backward is not None:
                _fa_kwargs["bf16_backward"] = bf16_backward

            core_attn_out = super().forward(query, key, value, attention_mask, **_fa_kwargs)

            if self.config.qk_clip or self.config.log_max_attention_logit:
                # qk-clip is only supported in TE 2.9.0 and later
                assert is_te_min_version("2.9.0"), "qk-clip is only supported in TE 2.9.0 and later"

                # Update Q K outside of TE Attention API
                core_attn_out, batch_max_attention_logits = core_attn_out

                # The max attention logit is only used as a statistic for qk-clip
                # and logging, so it never needs gradients. Detach it from the
                # autograd graph, otherwise accumulating it into
                # current_max_attn_logits keeps every batch's attention forward
                # graph alive and leaks memory (most visibly when only
                # log_max_attention_logit is set and clip_qk() never resets it).
                batch_max_attention_logits = batch_max_attention_logits.detach()

                # Update QK_Clip balancing eta
                if self.current_max_attn_logits is None:
                    self.current_max_attn_logits = batch_max_attention_logits
                else:
                    self.current_max_attn_logits = torch.max(
                        self.current_max_attn_logits, batch_max_attention_logits
                    )

        else:
            _fa_kwargs = dict(**attention_bias_kwargs, **packed_seq_kwargs)
            if num_splits is not None:
                _fa_kwargs["num_splits"] = num_splits
            if bf16_backward is not None:
                _fa_kwargs["bf16_backward"] = bf16_backward
            core_attn_out = super().forward(query, key, value, attention_mask, **_fa_kwargs)

        return core_attn_out

    def sharded_state_dict(
        self,
        prefix: str = '',
        sharded_offsets: Tuple[Tuple[int, int, int]] = (),
        metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        """Sharded state dict for the learnable softmax offset parameter"""
        if self.config.softmax_type == "learnable":
            state_dict = self.state_dict(prefix="", keep_vars=True)
        else:
            state_dict = {}
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            {'softmax_offset': 0},
            sharded_offsets,
            tp_group=self._tp_group,
            dp_cp_group=metadata["dp_cp_group"],
        )


if HAVE_TE and is_te_min_version("1.9.0.dev0"):

    _TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR = (
        "use_grouped_tensor" in inspect.signature(te.pytorch.GroupedLinear.__init__).parameters
    )

    class TEGroupedLinear(te.pytorch.GroupedLinear):
        """
        Wrapper for the Transformer-Engine's `GroupedLinear` layer.

        Note that if Megatron's parallel_state has not been initialized
        yet, the tp_group passed to TE will be None and must be set later
        via set_tensor_parallel_group().
        """

        def __init__(
            self,
            num_gemms: int,
            input_size: int,
            output_size: int,
            *,
            num_virtual_experts: int = 0,
            parallel_mode: Optional[str],
            config: ModelParallelConfig,
            init_method: Callable,
            bias: bool,
            skip_bias_add: bool,
            is_expert: bool = False,
            tp_comm_buffer_name: Optional[str] = None,
            pg_collection: Optional[ProcessGroupCollection] = None,
            name: str | None = None,
        ):
            """
            Args:
                num_gemms (int): number of owned experts to initialize and checkpoint.
                num_virtual_experts (int): additional runtime GEMM slots with unregistered weights.
                name (str | None): module instance name passed top-down from its paranet module
            """
            self.config = config
            if num_virtual_experts < 0:
                raise ValueError("num_virtual_experts must be nonnegative.")
            self.num_virtual_experts = num_virtual_experts

            # TE returns a zero length Tensor when bias=False and
            # return_bias=True, but we prefer None.  So in that case we
            # tell TE to not return the bias, and return None
            # ourselves. This way our forward always returns two values
            # and we don't have to deal with the zero length Tensor.
            self.te_return_bias = skip_bias_add and bias
            self.is_first_microbatch = True
            self.disable_parameter_transpose_cache = self.config.disable_parameter_transpose_cache

            extra_kwargs = _get_extra_te_kwargs(config)

            self.delay_wgrad_compute = (
                self.config.delay_wgrad_compute
                or self.config.overlap_dispatch_backward_with_experts_wgrad
            )
            if self.delay_wgrad_compute:
                if is_te_min_version("2.3.0"):
                    extra_kwargs["delay_wgrad_compute"] = True
                else:
                    raise RuntimeError(
                        "Only TE with version >=2.3.0 supports delay_wgrad_compute now."
                    )

            extra_kwargs["ub_name"] = tp_comm_buffer_name

            self.expert_parallel = self.config.expert_model_parallel_size > 1
            use_expert_pgs = is_expert and (
                self.expert_parallel
                or self.config.expert_tensor_parallel_size != self.config.tensor_model_parallel_size
                or self.config.expert_gtp_weight_remat_size != self.config.gtp_weight_remat_size
            )
            if is_expert:
                extra_kwargs["rng_tracker_name"] = get_expert_parallel_rng_tracker_name()

            # The comms between TP and EP group is explicitly handled by MoE token dispatcher.
            # So we disable comms by making TE agnostic of model parallel.
            if pg_collection is None:
                warn_global_process_group_fallback(type(self).__name__)
                pg_collection = ProcessGroupCollection.use_mpu_process_groups()
            self._pg_collection = pg_collection
            assert is_expert, "TEGroupedLinear only supports expert parallelism"
            tp_group = pg_collection.expt_tp
            self._tp_group = tp_group
            tp_size = get_pg_size(tp_group)
            tp_group_for_te = tp_group
            gtp_remat_group = pg_collection.expt_gtp_remat
            # TE finalizes GTP-sharded weight gradients inside backward, so their GEMM cannot
            # be deferred: TE >= 2.21 raises there, and older TE finalized unwritten buffers.
            if (
                self.delay_wgrad_compute
                and gtp_remat_group is not None
                and gtp_remat_group.size() > 1
            ):
                raise ValueError(
                    "delay_wgrad_compute and overlap_dispatch_backward_with_experts_wgrad are "
                    "not supported with GTP-sharded grouped expert weights. Disable them or "
                    "expert GTP weight sharding."
                )

            self.explicit_expert_comm = is_expert and (tp_size > 1 or self.expert_parallel)

            # Save original parallel_mode before clearing it for explicit_expert_comm.
            # When explicit_expert_comm is True, Megatron handles TP communication externally
            # and passes parallel_mode=None to TE. This causes TE to set partition_dim=0 on
            # all weights (its default for non-parallel mode). We need to fix this after init
            # so that refit/resharding can correctly identify which dimension is TP-partitioned.
            original_parallel_mode = parallel_mode

            if self.explicit_expert_comm:
                if parallel_mode == "column":
                    output_size = divide(output_size, tp_size)
                elif parallel_mode == "row":
                    input_size = divide(input_size, tp_size)
                parallel_mode = None
                tp_size = 1
                tp_group_for_te = None

            if is_te_min_version("2.14.0"):
                # Some TE 2.14 builds predate these keyword arguments. Cache the
                # installed constructor signature instead of relying on the version alone.
                global _TE_GROUPED_LINEAR_INIT_PARAMS
                try:
                    grouped_linear_init_params = _TE_GROUPED_LINEAR_INIT_PARAMS
                except NameError:
                    grouped_linear_init_params = _TE_GROUPED_LINEAR_INIT_PARAMS = set(
                        inspect.signature(te.pytorch.GroupedLinear.__init__).parameters
                    )
                if "single_grouped_weight" in grouped_linear_init_params:
                    extra_kwargs["single_grouped_weight"] = getattr(
                        config, "moe_single_grouped_weight", False
                    )
                if "single_grouped_bias" in grouped_linear_init_params:
                    extra_kwargs["single_grouped_bias"] = getattr(
                        config, "moe_single_grouped_bias", False
                    )

            if _TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR:
                extra_kwargs["use_grouped_tensor"] = config.moe_use_grouped_tensor
            elif config.moe_use_grouped_tensor and not config.use_transformer_engine_op_fuser:
                raise RuntimeError(
                    "moe_use_grouped_tensor=True requires a Transformer Engine GroupedLinear "
                    "that exposes the use_grouped_tensor argument."
                )

            self.te_quant_params: Optional[TEQuantizationParams] = None
            # Global name used to pick the per-module recipe; the model's later finish_init()
            # pass reuses it because named_modules() paths restart on every pipeline stage.
            self.quant_module_name = name
            quant_config = get_quant_config_or_none(name, config.quant_recipe)
            self.finish_init(quant_config)
            init_quant_context = _get_fp8_model_init_for_quant_params(
                self.te_quant_params, torch.is_grad_enabled()
            )
            init_gtp_remat_context = _init_gtp_remat_context(
                self,
                output_size,
                gtp_remat_group,
                extra_kwargs,
                is_expert=True,
                is_grouped=True,
                out_split_size=tp_size if parallel_mode == "column" else 1,
                replica_group=getattr(pg_collection, "expt_dp", None),
            )

            with init_quant_context, init_gtp_remat_context as output_size:
                super().__init__(
                    num_gemms=num_gemms + num_virtual_experts,
                    in_features=input_size,
                    out_features=output_size,
                    sequence_parallel=self.config.sequence_parallel,
                    fuse_wgrad_accumulation=self.config.gradient_accumulation_fusion,
                    tp_group=tp_group_for_te if torch.distributed.is_initialized() else None,
                    tp_size=tp_size,
                    get_rng_state_tracker=(
                        get_cuda_rng_tracker if get_cuda_rng_tracker().is_initialized() else None
                    ),
                    init_method=condition_init_method(config, init_method),
                    bias=bias,
                    return_bias=self.te_return_bias,
                    parallel_mode=parallel_mode,
                    **_te_name_kwarg(te.pytorch.GroupedLinear, name, config),
                    **extra_kwargs,
                )

            _set_expert_parameter_attributes(self, original_parallel_mode, use_expert_pgs)

            self._register_load_state_dict_pre_hook(
                type(self)._normalize_grouped_parameter_keys, with_module=True
            )

            def merge_extra_states(
                self,
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            ):
                """
                Merge multiple "_extra_state" into one.
                """
                self.init_fp8_metadata(num_gemms=self.num_gemms)
                # When resume training, loading ckpt is out of fp8_autocast context.
                # So we need to manually detect from the state_dict.
                fp8_checkpoint = any("_extra_state" in str(key) for key in state_dict.keys())

                if not fp8_checkpoint:
                    return

                try:
                    state_list = [
                        state_dict.pop(f"{prefix}_extra_state{i}") for i in range(1, self.num_gemms)
                    ]
                except KeyError:
                    # "_extra_state{i}" only exists for dist-ckpt. Return for torch native ckpt.
                    return

                # Early return conditions:
                # 1. Empty state_dict
                # 2. Empty state_list
                # 3. _extra_state is None
                # 4. _extra_state does not contain any information
                if (
                    not state_dict
                    or not state_list
                    or state_dict.get(f"{prefix}_extra_state") is None
                    or self._decode_extra_state(state_dict[f"{prefix}_extra_state"]) is None
                ):
                    return

                state_list = [state_dict.pop(f"{prefix}_extra_state")] + state_list
                state_list = [self._decode_extra_state(state) for state in state_list]
                extra_fp8_variables = state_list[0]["extra_fp8_variables"]
                extra_fp8_variables["num_gemms"] = self.num_gemms
                extra_state = {"extra_fp8_variables": extra_fp8_variables}
                # TE 2.0 adds recipe in extra_state
                if is_te_min_version("2.0.0"):
                    self.fp8_meta["recipe"] = state_list[0]["recipe"]
                    extra_state["recipe"] = self.fp8_meta["recipe"]
                # Only delayed scaling has global fp8 meta tensors. We're not using
                # self.fp8_meta["recipe"].delayed() because it's available in TE 2.0 and later.
                if isinstance(self.fp8_meta["recipe"], te.common.recipe.DelayedScaling):
                    extra_state.update(
                        {
                            "scale_fwd": torch.cat(
                                [state["scale_fwd"].view(-1, 1) for state in state_list], dim=1
                            ).view(-1),
                            "amax_history_fwd": torch.cat(
                                [state["amax_history_fwd"].view(-1, 1) for state in state_list],
                                dim=1,
                            ).view(self.fp8_meta["recipe"].amax_history_len, -1),
                            "scale_bwd": torch.cat(
                                [state["scale_bwd"].view(-1, 1) for state in state_list], dim=1
                            ).view(-1),
                            "amax_history_bwd": torch.cat(
                                [state["amax_history_bwd"].view(-1, 1) for state in state_list],
                                dim=1,
                            ).view(self.fp8_meta["recipe"].amax_history_len, -1),
                        }
                    )
                    # TE 2.0 removes scale_inv_fwd and scale_inv_bwd
                    if not is_te_min_version("2.0.0"):
                        extra_state.update(
                            {
                                "scale_inv_fwd": torch.cat(
                                    [state["scale_inv_fwd"].view(-1, 1) for state in state_list],
                                    dim=1,
                                ).view(-1),
                                "scale_inv_bwd": torch.cat(
                                    [state["scale_inv_bwd"].view(-1, 1) for state in state_list],
                                    dim=1,
                                ).view(-1),
                            }
                        )
                state_dict[f"{prefix}_extra_state"] = self._encode_extra_state(extra_state)

            self._register_load_state_dict_pre_hook(merge_extra_states, with_module=True)

        def _normalize_grouped_parameter_keys(
            self,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        ):
            """Make grouped checkpoint keys compatible across parameter layouts.

            Registered as a load_state_dict pre-hook to bridge checkpoints saved
            in one layout (single grouped tensor vs per-GEMM indexed tensors)
            and a model expecting the other.
            """

            def maybe_remap_param(param_name: str, single_grouped: bool) -> None:
                grouped_key = f"{prefix}{param_name}"
                indexed_keys = [
                    f"{prefix}{param_name}{gemm_idx}" for gemm_idx in range(self.num_gemms)
                ]
                has_grouped_key = grouped_key in state_dict
                has_any_indexed_key = any(key in state_dict for key in indexed_keys)
                has_all_indexed_keys = all(key in state_dict for key in indexed_keys)

                if single_grouped:
                    if has_grouped_key or not has_all_indexed_keys:
                        return
                    state_dict[grouped_key] = torch.stack(
                        [state_dict.pop(key) for key in indexed_keys], dim=0
                    )
                else:
                    if has_any_indexed_key or not has_grouped_key:
                        return
                    split_tensors = self._split_grouped_checkpoint_tensor(
                        state_dict.pop(grouped_key), grouped_key
                    )
                    for gemm_idx, tensor in enumerate(split_tensors):
                        state_dict[f"{prefix}{param_name}{gemm_idx}"] = tensor

            maybe_remap_param("weight", getattr(self, "single_grouped_weight", False))
            if self.use_bias:
                maybe_remap_param("bias", getattr(self, "single_grouped_bias", False))

        def _split_grouped_checkpoint_tensor(
            self, tensor: torch.Tensor, checkpoint_key: str
        ) -> list[torch.Tensor]:
            """Split grouped checkpoint tensor into one tensor per GEMM."""
            if hasattr(tensor, "split_into_quantized_tensors") and callable(
                tensor.split_into_quantized_tensors
            ):
                grouped_tensors = getattr(tensor, "quantized_tensors", None)
                if grouped_tensors is None:
                    grouped_tensors = tensor.split_into_quantized_tensors()
                if len(grouped_tensors) != self.num_gemms:
                    raise RuntimeError(
                        f"Grouped checkpoint tensor {checkpoint_key} has {len(grouped_tensors)} "
                        f"groups, expected {self.num_gemms}."
                    )
                return list(grouped_tensors)
            if tensor.ndim > 0 and tensor.shape[0] == self.num_gemms:
                return list(tensor.unbind(dim=0))
            if tensor.ndim > 0 and tensor.shape[0] % self.num_gemms == 0:
                return list(torch.chunk(tensor, self.num_gemms, dim=0))
            raise RuntimeError(
                f"Cannot split checkpoint tensor {checkpoint_key} with shape {tuple(tensor.shape)} "
                f"into {self.num_gemms} GEMM shards."
            )

        def finish_init(self, quantization_config: QuantizationConfig):
            """Post-init of quantization override"""
            if quantization_config is None:
                self.te_quant_params = None
            else:
                self.te_quant_params = TEQuantizationParams.parse_from_config(
                    quantization_config, model_config=self.config
                )

        def reset_parameters(self, defer_init=False):
            """Override TE's reset_parameters to remove virtual weights before initialization.

            TE constructs every GEMM's weight before calling this method. Drop virtual
            placeholders before delegating to TE so they neither enter the model tree nor
            consume RNG values.
            """
            for index in range(self.num_gemms - self.num_virtual_experts, self.num_gemms):
                self.register_parameter(f"weight{index}", None)
                self.param_init_meta.pop(f"weight{index}", None)
            super().reset_parameters(defer_init=defer_init)

        def will_execute_quantized(self, is_context_quantized: bool) -> bool:
            """Returns whether the module is configured to execute quantized."""
            return _get_should_context_be_quantized_params(
                self.te_quant_params, self.training, is_context_quantized
            )

        def forward(self, x, m_splits):
            """Forward."""
            if self.num_virtual_experts:
                # Virtual slot contents may change between microbatches; TE must not cache their
                # quantized weights based on the owned experts' first-microbatch marker.
                _is_first_microbatch = None
            else:
                _is_first_microbatch = _resolve_is_first_microbatch(self)
            quant_context = _get_fp8_autocast_for_quant_params(self.te_quant_params, self.training)

            with quant_context:
                out = super().forward(x, m_splits, is_first_microbatch=_is_first_microbatch)
            self.is_first_microbatch = False
            # Fail on the first step rather than at the first checkpoint. Backward-only delayed
            # state appears after the first backward and is caught on the next forward.
            _raise_if_custom_recipe_delayed_state(self.fp8_meta, self.quant_module_name)

            # TE only returns a tuple when return_bias is True, otherwise
            # it returns a single Tensor, we always want to return two
            # values regardless of the arguments.
            if self.te_return_bias:
                return out
            return out, None

        def _encode_extra_state(self, state):
            # TE 2.0 changed the format of extra_state to be a byte tensor
            if is_te_min_version("2.0.0"):
                torch.cuda.synchronize()
                state_serialized = bytearray(pickle.dumps(state))
                state_serialized = torch.frombuffer(state_serialized, dtype=torch.uint8)
            else:
                state_serialized = io.BytesIO()
                torch.save(state, state_serialized)
            return state_serialized

        def _decode_extra_state(self, state):
            from megatron.core.safe_globals import SafeUnpickler

            if isinstance(state, torch.Tensor):
                # No FP8 is indicated by an empty tensor we don't need to unpickle.
                if state.numel() == 0:
                    return
                return SafeUnpickler(io.BytesIO(state.detach().cpu().numpy().tobytes())).load()
            elif isinstance(state, io.BytesIO):
                state.seek(0)
                return torch.load(state, map_location="cuda")
            else:
                raise RuntimeError("Unsupported checkpoint format.")

        def _split_extra_state(self, state):
            fp8_checkpoint = self.fp8_meta["fp8_checkpoint"] or self.fp8 or self.fp8_calibration

            if not fp8_checkpoint:
                return [state] * self.num_gemms

            if _is_te_custom_recipe(self.fp8_meta.get("recipe")):
                # TE serializes the recipe object itself into the extra state, exactly as it
                # does for the built-in recipes. Splitting that payload per GEMM requires
                # decoding it, and MCore's own ``SafeUnpickler`` (megatron/core/safe_globals.py)
                # allowlists the five built-in TE recipe classes but not ``CustomRecipe``,
                # because decoding one would also have to resolve its arbitrary quantizer
                # factory callable. Store an empty per-GEMM extra state instead.
                #
                # An empty payload is the correct, lossless result for a stateless factory
                # (mxfp8, current scaling, block scaling, nvfp4), which is what TE itself
                # stores for the equivalent built-in recipes. Delayed-scaling state cannot be
                # represented here; forward() already rejects it, and this guards the save.
                _raise_if_custom_recipe_delayed_state(
                    self.fp8_meta, getattr(self, "quant_module_name", None)
                )
                return [torch.empty(0, dtype=torch.uint8)] * self.num_gemms

            state = self._decode_extra_state(state)
            if state is None:
                return [torch.empty(0, dtype=torch.uint8)] * self.num_gemms
            extra_states = []
            extra_fp8_variables = state["extra_fp8_variables"]
            extra_fp8_variables["num_gemms"] = 1
            for gemm_idx in range(self.num_gemms):
                tmp_state = {"extra_fp8_variables": extra_fp8_variables}
                # TE 2.0 adds recipe in extra_state
                if is_te_min_version("2.0.0"):
                    tmp_state["recipe"] = state["recipe"]
                # Only delayed scaling has global fp8 meta tensors. We're not using
                # self.fp8_meta["recipe"].delayed() because it's available in TE 2.0 and later.
                if isinstance(self.fp8_meta["recipe"], te.common.recipe.DelayedScaling):
                    tmp_state.update(
                        {
                            "scale_fwd": state["scale_fwd"].view(3, -1)[:, gemm_idx],
                            "amax_history_fwd": state["amax_history_fwd"].view(
                                self.fp8_meta["recipe"].amax_history_len, 3, -1
                            )[:, :, gemm_idx],
                            "scale_bwd": state["scale_bwd"].view(2, -1)[:, gemm_idx],
                            "amax_history_bwd": state["amax_history_bwd"].view(
                                self.fp8_meta["recipe"].amax_history_len, 2, -1
                            )[:, :, gemm_idx],
                        }
                    )
                    # TE 2.0 removes scale_inv_fwd and scale_inv_bwd
                    if not is_te_min_version("2.0.0"):
                        tmp_state.update(
                            {
                                "scale_inv_fwd": state["scale_inv_fwd"].view(3, -1)[:, gemm_idx],
                                "scale_inv_bwd": state["scale_inv_bwd"].view(2, -1)[:, gemm_idx],
                            }
                        )
                extra_states.append(self._encode_extra_state(tmp_state))
            return extra_states

        def _sharded_state_dict_grouped(
            self, tp_axis_map, prefix="", sharded_offsets=(), metadata=None
        ):
            """
            prefix should be module_name to make keys identical to sequetial ones.
            """
            singleton_local_shards = (metadata or {}).get('singleton_local_shards', False)
            checkpoint_gemms = self.num_gemms - self.num_virtual_experts
            sharded_state_dict = {}
            full_state_dict = self.state_dict(prefix="", keep_vars=True)
            grouped_split_cache = {}

            def get_gemm_tensor(param_name: str, gemm_idx: int) -> torch.Tensor:
                indexed_name = f"{param_name}{gemm_idx}"
                if indexed_name in full_state_dict:
                    return full_state_dict[indexed_name]
                if param_name not in full_state_dict:
                    raise KeyError(indexed_name)
                if param_name not in grouped_split_cache:
                    grouped_split_cache[param_name] = self._split_grouped_checkpoint_tensor(
                        full_state_dict[param_name], param_name
                    )
                grouped_splits = grouped_split_cache[param_name]
                return grouped_splits[gemm_idx]

            num_global_experts = get_pg_size(self._pg_collection.ep) * checkpoint_gemms
            local_expert_indices_offset = get_pg_rank(self._pg_collection.ep) * checkpoint_gemms
            ep_axis = len(sharded_offsets)
            extra_states = self._split_extra_state(full_state_dict["_extra_state"])
            for gemm_idx in range(checkpoint_gemms):
                global_expert_idx = local_expert_indices_offset + gemm_idx
                state_dict = {
                    f"{gemm_idx}.weight": get_gemm_tensor("weight", gemm_idx),
                    f"{gemm_idx}._extra_state": extra_states[gemm_idx],
                }
                if self.use_bias:
                    state_dict[f"{gemm_idx}.bias"] = get_gemm_tensor("bias", gemm_idx)
                if singleton_local_shards:
                    expert_prefix = f"{global_expert_idx}.{prefix}"
                    new_sharded_offsets = sharded_offsets
                else:
                    expert_prefix = prefix
                    new_sharded_offsets = (
                        *sharded_offsets,
                        (ep_axis, global_expert_idx, num_global_experts),
                    )
                sub_sd = make_sharded_tensors_for_checkpoint(
                    state_dict,
                    '',
                    tp_axis_map,
                    new_sharded_offsets,
                    tp_group=self._tp_group,
                    dp_cp_group=metadata["dp_cp_group"],
                )
                # Remove expert layers indexing from sharded keys
                replace_prefix_for_sharding(sub_sd, f"{gemm_idx}.", expert_prefix)
                sharded_state_dict.update(
                    {
                        f"{prefix}_extra_state{'' if gemm_idx == 0 else gemm_idx}": sub_sd[
                            f"{gemm_idx}._extra_state"
                        ]
                    }
                )
                # Empty local shards (e.g. GTP whole_matrix) are omitted from sub_sd.
                if f"{gemm_idx}.weight" in sub_sd:
                    sharded_state_dict[f"{prefix}weight{gemm_idx}"] = sub_sd[f"{gemm_idx}.weight"]
                if self.use_bias:
                    sharded_state_dict[f"{prefix}bias{gemm_idx}"] = sub_sd[f"{gemm_idx}.bias"]
            # Set the expert-DP replica_id, picking the group by what EGTP_remat does to each entry:
            #   - _extra_state ShardedObject: REPLICATED across EGTP_remat → need distinct ids
            #     to avoid duplicate-writer collisions → use the full ``expt_dp_gtp_remat``.
            #   - weight ShardedTensor: SHARDED across EGTP_remat (distinct) → not replicas →
            #     elect the writer over the replicate group ``expt_dp``.
            # EGTP_remat=1: the two groups coincide, so this is a no-op.
            for k, sh_ten in sharded_state_dict.items():
                replica_id = sh_ten.replica_id
                assert (
                    len(replica_id) == 3
                ), f"Expected replica_id for {k} to be in (PP, TP, DP) format, got: {replica_id}"
                if getattr(sh_ten, "is_data_parallel_fully_shard", False):
                    edp_replica_id = 0
                elif isinstance(sh_ten, ShardedObject):
                    edp_replica_id = get_pg_rank(self._pg_collection.expt_dp_gtp_remat)
                else:
                    edp_replica_id = get_pg_rank(self._pg_collection.expt_dp)
                sh_ten.replica_id = (*replica_id[:2], edp_replica_id)
            return sharded_state_dict

        def backward_dw(self):
            """
            Compute weight gradients during the backward pass
            if delay_wgrad_compute is enabled.
            """
            if self.delay_wgrad_compute:
                super().backward_dw()

        def __repr__(self):
            gtp_remat = getattr(getattr(self, "weight0", None), "gtp_remat_size", None)
            gtp_str = f", GTP_remat={gtp_remat}" if gtp_remat is not None else ""
            return (
                f"{type(self).__name__}(per expert(["
                f"in={self.in_features}, out={self.out_features}]) "
                f"X num_gemms={self.num_gemms}, "
                f"bias={self.use_bias}, TP={self.tp_size}"
                f"{gtp_str})"
            )

    class TEColumnParallelGroupedLinear(TEGroupedLinear):
        """
        Wrapper for the Transformer-Engine's `GroupedLinear` layer but specialized
        to column-parallel style.
        """

        def __init__(
            self,
            num_gemms: int,
            input_size: int,
            output_size: int,
            *,
            num_virtual_experts: int = 0,
            config: ModelParallelConfig,
            init_method: Callable,
            bias: bool,
            skip_bias_add: bool,
            is_expert: bool,
            tp_comm_buffer_name: Optional[str] = None,
            pg_collection: Optional[ProcessGroupCollection] = None,
            name: str | None = None,
        ):
            """
            Args:
                name (str | None): module instance name passed top-down from its paranet module
            """
            super().__init__(
                num_gemms=num_gemms,
                input_size=input_size,
                output_size=output_size,
                num_virtual_experts=num_virtual_experts,
                parallel_mode="column",
                config=config,
                init_method=condition_init_method(config, init_method),
                bias=bias,
                skip_bias_add=skip_bias_add,
                is_expert=is_expert,
                tp_comm_buffer_name=tp_comm_buffer_name,
                pg_collection=pg_collection,
                name=name,
            )

        def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
            """
            For each gemm, sharding along axis 0, bias sharded.
            Assume sharded_offsets[-1] is the expert parallel offset.
            """
            tp_axis_map = {}
            for gemm_idx in range(self.num_gemms):
                tp_axis_map.update({f"{gemm_idx}.weight": 0, f"{gemm_idx}.bias": 0})
            return super()._sharded_state_dict_grouped(
                tp_axis_map, prefix, sharded_offsets, metadata
            )

    class TERowParallelGroupedLinear(TEGroupedLinear):
        """
        Wrapper for the Transformer-Engine's `GroupedLinear` layer but specialized
        to row-parallel style.
        """

        def __init__(
            self,
            num_gemms: int,
            input_size: int,
            output_size: int,
            *,
            num_virtual_experts: int = 0,
            config: ModelParallelConfig,
            init_method: Callable,
            bias: bool,
            skip_bias_add: bool,
            is_expert: bool,
            tp_comm_buffer_name: Optional[str] = None,
            pg_collection: Optional[ProcessGroupCollection] = None,
            name: str | None = None,
        ):
            """
            Args:
                name (str | None): module instance name passed top-down from its paranet module
            """
            super().__init__(
                num_gemms=num_gemms,
                input_size=input_size,
                output_size=output_size,
                num_virtual_experts=num_virtual_experts,
                parallel_mode="row",
                config=config,
                init_method=condition_init_method(config, init_method),
                bias=bias,
                skip_bias_add=skip_bias_add,
                is_expert=is_expert,
                tp_comm_buffer_name=tp_comm_buffer_name,
                pg_collection=pg_collection,
                name=name,
            )

        def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
            """
            For each gemm, sharding along axis 1, bias not sharded.
            Assume sharded_offsets[-1] is the expert parallel offset.
            """
            tp_axis_map = {f"{gemm_idx}.weight": 1 for gemm_idx in range(self.num_gemms)}
            return super()._sharded_state_dict_grouped(
                tp_axis_map, prefix, sharded_offsets, metadata
            )

else:
    _TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR = False
    TEGroupedLinear = None  # type: ignore[assignment, misc]
    TEColumnParallelGroupedLinear = None  # type: ignore[assignment, misc]
    TERowParallelGroupedLinear = None  # type: ignore[assignment, misc]


if HAVE_TE and is_te_min_version("1.13.0"):

    class TEFusedMLP(TEFusedOpsMixin, MLP):
        """MLP wrapper using Transformer Engine's operation-based API."""

        @copy_signature(MLP.__init__)
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

        def _make_fused_impl(self) -> te.pytorch.ops.Sequential:
            """Construct fused module matching MLP."""

            # Container for fusible ops
            fused_impl = te.pytorch.ops.Sequential()

            # The ops alias FC1's and FC2's weights, which MLP shards over self.tp_group.
            tp_world_size, tp_group = _get_te_ops_tensor_parallel_context(self.tp_group)
            rng_state_tracker_function = _get_te_ops_rng_state_tracker_function()

            # Check submodule types
            if not isinstance(self.linear_fc1, TELayerNormColumnParallelLinear):
                raise ValueError(
                    f"{self.__class__.__name__} expects FC1 to be "
                    "Megatron Core TELayerNormColumnParallelLinear, but found "
                    f"{self.linear_fc1.__class__.__name__}."
                )
            if not isinstance(self.linear_fc2, TERowParallelLinear):
                raise ValueError(
                    f"{self.__class__.__name__} expects FC2 to be "
                    "Megatron Core TERowParallelLinear, but found "
                    f"{self.linear_fc2.__class__.__name__}."
                )

            fused_impl.append(
                _make_te_ops_norm_from_mcore_te_layernorm_linear(
                    self.linear_fc1, module_name="linear_fc1"
                )
            )

            # FC1 linear op
            weight = self.linear_fc1.weight
            fused_impl.append(
                _make_te_ops_basic_linear_from_mcore_te_linear(
                    self.linear_fc1,
                    module_name="linear_fc1",
                    output_features=weight.size(0) * tp_world_size,
                    tensor_parallel_mode="column" if tp_world_size > 1 else None,
                    tensor_parallel_group=tp_group,
                    sequence_parallel=self.linear_fc1.sequence_parallel,
                    rng_state_tracker_function=rng_state_tracker_function,
                )
            )

            # FC1 bias op
            op = _make_te_ops_bias_from_tensor(self.linear_fc1.bias)
            if op is not None:
                fused_impl.append(op)

            # Activation op. With use_te_activation_func, the spec's TEActivationOp has
            # already built a TE op (e.g. te.pytorch.ops.SwiGLU); use it as is.
            if isinstance(self.activation_func, te.pytorch.ops.FusibleOperation):
                op = self.activation_func
            else:
                op = _make_te_ops_activation(
                    self.activation_func,
                    self.config.gated_linear_unit,
                    self.config.activation_func_fp8_input_store,
                )
            fused_impl.append(op)

            # FC2 linear op
            fused_impl.append(
                _make_te_ops_basic_linear_from_mcore_te_linear(
                    self.linear_fc2,
                    module_name="linear_fc2",
                    rng_state_tracker_function=rng_state_tracker_function,
                )
            )
            if tp_world_size > 1:
                if self.linear_fc2.sequence_parallel:
                    fused_impl.append(te.pytorch.ops.ReduceScatter(tp_group))
                else:
                    fused_impl.append(te.pytorch.ops.AllReduce(tp_group))

            # FC2 bias op
            if not self.linear_fc2.te_return_bias:
                op = _make_te_ops_bias_from_tensor(self.linear_fc2.bias)
                if op is not None:
                    fused_impl.append(op)

            return fused_impl

        def forward(self, hidden_states: torch.Tensor, **kwargs) -> Tuple[Tensor, Optional[Tensor]]:
            """Forward."""

            from megatron.core.transformer.peft.wrappers import AdapterWrapper

            # Whole-MLP fusion bypasses the projections' forward methods and their adapters.
            if any(
                isinstance(layer, AdapterWrapper) for layer in (self.linear_fc1, self.linear_fc2)
            ):
                return MLP.forward(self, hidden_states, **kwargs)

            # The fused ops bypass the linear wrappers' forward, which would apply a quant_recipe
            # override; apply it here for the whole sequence (it must match for both linears).
            quant_context = _get_fused_linears_quant_context(
                self.linear_fc1, self.linear_fc2, f"{self.__class__.__name__}"
            )

            # Apply fused impl
            with quant_context:
                out = self._get_fused_impl()(hidden_states)

            # Return bias tensor if requested
            bias = None
            if self.linear_fc2.te_return_bias:
                bias = self.linear_fc2.bias
                if isinstance(bias, torch.Tensor) and bias.numel() == 0:
                    bias = None

            return out, bias

        @classmethod
        def as_mlp_submodule(
            cls,
            submodules: MLPSubmodules,
            config: TransformerConfig,
            pg_collection: ProcessGroupCollection,
            is_mtp_layer: bool,
            is_expert: bool = False,
            input_size: int | None = None,
            ffn_hidden_size: int | None = None,
            name: str | None = None,
            hash_moe_layer_threshold: int | None = None,
        ) -> MLP:
            """Helper function to build an MLP as a TransformerLayer's mlp submodule."""
            del is_mtp_layer
            if hash_moe_layer_threshold is not None and hash_moe_layer_threshold > 0:
                raise ValueError("Dense MLP does not support hash MoE routing.")
            assert hasattr(
                pg_collection, 'tp'
            ), 'TP process group is required for TEFusedMLP in TransformerLayer'
            return cls(
                config=config,
                submodules=submodules,
                tp_group=pg_collection.tp,
                is_expert=is_expert,
                input_size=input_size,
                ffn_hidden_size=ffn_hidden_size,
                name=name,
            )

    class TEFusedMLPWithGroupedLinear(TEFusedMLP):
        """Dense MLP using fused grouped GEMM with one group.

        The TE op fuser selects cuDNN BF16, MXFP8, or NVFP4 kernels on SM100+
        for the GroupedLinear -> ScaledSwiGLU -> GroupedLinear sequence.
        FC1 weights use the configured canonical or interleave32 layout.
        """

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._norm_seq: Optional[Tuple[te.pytorch.ops.Sequential]] = None
            if not is_te_min_version("2.14.0"):
                raise RuntimeError(
                    f"{self.__class__.__name__} requires Transformer Engine >= 2.14.0 "
                    "(needs pytorch.ops.GroupedLinear and pytorch.ops.ScaledSwiGLU)"
                )
            if self.config.add_bias_linear:
                raise ValueError(
                    f"{self.__class__.__name__} does not support add_bias_linear=True; "
                    "the CuTeGEMM fused kernel requires bias-free linear layers."
                )
            if self.config.activation_func != F.silu or not self.config.gated_linear_unit:
                raise ValueError(
                    f"{self.__class__.__name__} requires SwiGLU activation "
                    "(activation_func=F.silu, gated_linear_unit=True) "
                    "for the CuTeGEMM fused kernel, but got "
                    f"activation_func={self.config.activation_func}, "
                    f"gated_linear_unit={self.config.gated_linear_unit}."
                )
            interleave = self.config.mlp_glu_interleave_size
            if self.config.tensor_model_parallel_size == 1 and interleave is not None:
                ffn_size = get_te_weight_local_shape(self.linear_fc2.weight)[1]
                if ffn_size % interleave:
                    raise ValueError(
                        f"{self.__class__.__name__} requires mlp_glu_interleave_size to divide "
                        f"the FFN size, but got {interleave} for an FFN size of {ffn_size}."
                    )
            self._grouped_linear_kwargs = {}
            if "split_alignment" in inspect.signature(te.pytorch.ops.GroupedLinear).parameters:
                self._grouped_linear_kwargs["split_alignment"] = (
                    TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT
                )

        def _reset_fused_impl(self) -> None:
            """Discard both cached execution views."""
            super()._reset_fused_impl()
            self._norm_seq = None

        def _make_fused_impl(self) -> te.pytorch.ops.Sequential:
            """Construct fused module with GroupedLinear(num_groups=1) + ScaledSwiGLU."""

            tp_world_size = get_pg_size(self.tp_group)
            if tp_world_size > 1:
                return super()._make_fused_impl()

            fused_impl = te.pytorch.ops.Sequential()

            # RNG state
            rng_state_tracker_function = None
            if get_cuda_rng_tracker().is_initialized():
                rng_state_tracker_function = get_cuda_rng_tracker

            # Check submodule types (same as TEFusedMLP)
            if not isinstance(self.linear_fc1, te.pytorch.LayerNormLinear):
                raise ValueError(
                    f"{self.__class__.__name__} expects FC1 to be "
                    "Transformer Engine LayerNormLinear, but found "
                    f"{self.linear_fc1.__class__.__name__}."
                )
            if not isinstance(self.linear_fc2, te.pytorch.Linear):
                raise ValueError(
                    f"{self.__class__.__name__} expects FC2 to be "
                    "Transformer Engine Linear, but found "
                    f"{self.linear_fc2.__class__.__name__}."
                )

            # Norm op (same as TEFusedMLP)
            norm_type = self.linear_fc1.normalization
            norm_shape = get_te_weight_local_shape(self.linear_fc1.weight)[1]
            kwargs = {
                "eps": self.linear_fc1.eps,
                "device": "meta",
                "dtype": self.linear_fc1.layer_norm_weight.dtype,
                "zero_centered_gamma": self.linear_fc1.zero_centered_gamma,
            }
            op = None
            if norm_type == "LayerNorm":
                op = te.pytorch.ops.LayerNorm(norm_shape, **kwargs)
                op.weight = self.linear_fc1.layer_norm_weight
                op.bias = self.linear_fc1.layer_norm_bias
            elif norm_type == "RMSNorm":
                op = te.pytorch.ops.RMSNorm(norm_shape, **kwargs)
                op.weight = self.linear_fc1.layer_norm_weight
            else:
                raise ValueError(f"Unsupported normalization ({norm_type})")
            # Store norm in a separate Sequential applied OUTSIDE the MXFP8 autocast
            # in forward(). Running norm inside MXFP8 context corrupts the saved rstd
            # used in RMSNorm backward, causing gradient amplification up to 10^6.
            # Wrapped in tuple to avoid nn.Module submodule registration (which would
            # duplicate the shared norm weight in state_dict/parameters).
            norm_seq = te.pytorch.ops.Sequential()
            norm_seq.append(op)
            self._norm_seq = (norm_seq,)

            # FC1: GroupedLinear(num_groups=1) instead of BasicLinear
            weight = self.linear_fc1.weight
            fc1_shape = get_te_weight_local_shape(weight)
            op = te.pytorch.ops.GroupedLinear(
                num_groups=1,
                in_features=fc1_shape[1],
                out_features=fc1_shape[0] * tp_world_size,
                device="meta",
                dtype=weight.dtype,
                bias=False,
                rng_state_tracker_function=rng_state_tracker_function,
                accumulate_into_main_grad=self.linear_fc1.fuse_wgrad_accumulation,
                **self._grouped_linear_kwargs,
            )
            op.weight0 = weight
            fused_impl.append(op)

            # Interpret the existing FC1 parameter rows in the selected runtime layout.
            # Changing this option does not permute parameters or optimizer state here.
            activation_op = te.pytorch.ops.ScaledSwiGLU(
                glu_interleave_size=self.config.mlp_glu_interleave_size
            )
            # Dense MLPs are not router-gated and do not need probability gradients.
            activation_op._grouped_mlp_unit_activation_scale = True
            fused_impl.append(activation_op)

            # FC2: GroupedLinear(num_groups=1) instead of BasicLinear
            weight = self.linear_fc2.weight
            fc2_shape = get_te_weight_local_shape(weight)
            op = te.pytorch.ops.GroupedLinear(
                num_groups=1,
                in_features=fc2_shape[1],
                out_features=fc2_shape[0],
                device="meta",
                dtype=weight.dtype,
                bias=False,
                rng_state_tracker_function=rng_state_tracker_function,
                accumulate_into_main_grad=self.linear_fc2.fuse_wgrad_accumulation,
                **self._grouped_linear_kwargs,
            )
            op.weight0 = weight
            fused_impl.append(op)

            return fused_impl

        def _register_hooks_on_fused_impl(
            self,
            fused_impl: torch.nn.Module,
            *,
            pre_forward_submodules: Optional[Sequence[torch.nn.Module]] = None,
        ) -> None:
            """Register hook forwarding for the grouped and normalization boundaries."""

            if get_pg_size(self.tp_group) > 1:
                super()._register_hooks_on_fused_impl(
                    fused_impl, pre_forward_submodules=pre_forward_submodules
                )
                return
            if pre_forward_submodules is not None:
                raise ValueError("Grouped MLP pre-forward hook phases are selected internally")

            if self._norm_seq is None:
                raise RuntimeError("Grouped MLP normalization sequence has not been built")

            # DDP's parameter-gather hook on FC1 must run before the separate norm
            # sequence reads FC1's aliased normalization parameters. Keep FC1's
            # subtree out of the main fused boundary so every source hook runs once.
            fc1_submodules = tuple(self.linear_fc1.modules())
            fc1_submodule_ids = {id(submodule) for submodule in fc1_submodules}
            remaining_submodules = tuple(
                submodule
                for submodule in self.modules()
                if submodule is not self and id(submodule) not in fc1_submodule_ids
            )
            super()._register_hooks_on_fused_impl(
                fused_impl, pre_forward_submodules=remaining_submodules
            )
            self._register_forward_pre_hooks_on_fused_impl(self._norm_seq[0], fc1_submodules)

        def forward(self, hidden_states: torch.Tensor, **kwargs) -> Tuple[Tensor, Optional[Tensor]]:
            """Forward pass using GroupedLinear(num_groups=1) + ScaledSwiGLU."""

            if get_pg_size(self.tp_group) > 1:
                return super().forward(hidden_states, **kwargs)

            from megatron.core.transformer.peft.wrappers import AdapterWrapper

            if any(
                isinstance(layer, AdapterWrapper) for layer in (self.linear_fc1, self.linear_fc2)
            ):
                return MLP.forward(self, hidden_states, **kwargs)

            orig_shape = hidden_states.shape
            hidden_size = hidden_states.size(-1)
            hidden_states_2d = hidden_states.view(-1, hidden_size)
            total_tokens = hidden_states_2d.size(0)
            if total_tokens % TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT != 0:
                raise ValueError(
                    f"{self.__class__.__name__} requires the flattened token count to be "
                    f"divisible by {TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT} for grouped MLP "
                    f"fusion, but got {total_tokens}. "
                    "Inputs must already be aligned; this module does not pad them."
                )

            tokens_per_expert = torch.full(
                (1,), total_tokens, dtype=torch.long, device=hidden_states.device
            )
            scales = torch.ones(
                total_tokens, device=hidden_states.device, dtype=hidden_states.dtype
            )

            # Cache the model's compute recipe; retain the explicit legacy FP4 override.
            if not hasattr(self, '_recipe'):
                if os.getenv("FP4_RECIPE", "") == "nvfp4":
                    self._recipe = te.common.recipe.NVFP4BlockScaling()
                elif os.getenv("FP4_RECIPE", "") == "nvfp4_ue5m3":

                    def make_nvfp4_ue5m3_quantizer(role):
                        """Retain the legacy UE5M3 recipe independently of the weight layout."""
                        tensor_type = getattr(role, "tensor_type", None) or "input"
                        with_rht = tensor_type in ("input", "grad_output")
                        return te.pytorch.NVFP4Quantizer(
                            scale_dtype=te.pytorch.DType.kFloat8UE5M3,
                            with_rht=with_rht,
                            with_post_rht_amax=with_rht,
                            with_2d_quantization=tensor_type == "weight",
                            stochastic_rounding=False,
                            with_random_sign_mask=False,
                            disable_second_level_scale=tensor_type == "input",
                        )

                    self._recipe = te.common.recipe.CustomRecipe(
                        qfactory=make_nvfp4_ue5m3_quantizer
                    )
                    self._recipe.enable_cutedsl_fused_grouped_mlp = True
                else:
                    # Recipe helpers import TE linear wrappers, so keep this import lazy.
                    from megatron.core.extensions.te_quantization import get_te_quantization_recipe

                    # FP8, FP4 or custom recipe; None when quantization is disabled.
                    self._recipe = get_te_quantization_recipe(self.config)
            recipe = self._recipe

            if self._fused_impl is None:
                # The ops alias existing parameters, just like routed experts. Compute
                # precision must not force a different parameter initialization/storage mode.
                fused_impl = self._make_fused_impl()
                self._register_hooks_on_fused_impl(fused_impl)
                self._fused_impl = (fused_impl,)

            # Apply norm in BF16 OUTSIDE the MXFP8 autocast to preserve the rstd
            # tensor used by RMSNorm backward (running it inside causes up to 10^6
            # gradient amplification, and causes convergence issues).
            normed = self._norm_seq[0](hidden_states_2d)

            with te.pytorch.autocast(enabled=recipe is not None, recipe=recipe):
                with _get_fused_linears_quant_context(
                    self.linear_fc1, self.linear_fc2, self.__class__.__name__
                ):
                    out = self._fused_impl[0](normed, tokens_per_expert, scales, tokens_per_expert)

            out = out.view(*orig_shape[:-1], out.size(-1))

            bias = None
            if self.linear_fc2.te_return_bias:
                bias = self.linear_fc2.bias
                if isinstance(bias, torch.Tensor) and bias.numel() == 0:
                    bias = None

            return out, bias

else:
    TEFusedMLP = None  # type: ignore[assignment, misc]
    TEFusedMLPWithGroupedLinear = None  # type: ignore[assignment, misc]


class TEDelayedScaling(te.common.recipe.DelayedScaling):
    """
    Wrapper for the Transformer-Engine's `DelayedScaling` layer.
    """

    def __init__(
        self,
        config: ModelParallelConfig,
        fp8_format: int,
        override_linear_precision: tuple = (False, False, False),
    ):
        if not HAVE_TE:
            raise ImportError(
                "Transformer Engine is not installed. "
                "Please install it with `pip install transformer-engine`."
            )

        extra_kwargs = _get_extra_te_kwargs(config)
        if is_te_min_version("1.6.0.dev0"):
            extra_kwargs["fp8_dpa"] = config.fp8_dot_product_attention
            extra_kwargs["fp8_mha"] = config.fp8_multi_head_attention
        if get_te_version() < PkgVersion("1.8.0"):
            extra_kwargs["interval"] = config.fp8_interval
        elif config.fp8_interval != 1:
            warnings.warn("fp8_interval is deprecated and ignored from Transformer-Engine v1.8.0.")

        super().__init__(
            margin=config.fp8_margin,
            fp8_format=fp8_format,
            amax_compute_algo=config.fp8_amax_compute_algo,
            amax_history_len=config.fp8_amax_history_len,
            override_linear_precision=override_linear_precision,
            **extra_kwargs,
        )


class TECudaRNGStatesTracker(te.pytorch.distributed.CudaRNGStatesTracker):
    """Wraps TransformerEngine's CudaRNGStatesTracker so that it is
    interchangeable with Megatron's RNG tracker"""

    def __init__(self, is_inference_rng_tracker=False):
        if not HAVE_TE:
            raise ImportError(
                "Transformer Engine is not installed. "
                "Please install it with `pip install transformer-engine`."
            )

        super().__init__()
        self.reset()
        self.is_inference_rng_tracker = is_inference_rng_tracker

    def is_initialized(self):
        """Checks if the internal RNG state has been set with set_states()."""
        return self._is_initialized

    def reset(self):
        """Reset the internal RNG state."""
        super().reset()
        self._is_initialized = False

    def set_states(self, states):
        """Set the internal RNG state."""
        super().set_states(states)
        self._is_initialized = True

    def add(self, name, seed):
        """Track the rng state."""
        super().add(name, seed)
        self._is_initialized = True


def te_checkpoint(
    forward_func, distribute_saved_activations, get_rng_state_tracker, tp_group, *args, **kwargs
):
    """Checkpointing with Transformer-Engine."""
    if not HAVE_TE:
        raise ImportError(
            "Transformer Engine is not installed. "
            "Please install it with `pip install transformer-engine`."
        )

    from transformer_engine.pytorch.distributed import checkpoint

    initial_forward = True

    def forward_func_without_recomputed_observations(*forward_args, **forward_kwargs):
        nonlocal initial_forward
        if initial_forward:
            initial_forward = False
            return forward_func(*forward_args, **forward_kwargs)

        # Preserve MCore's replay marker even if a nested checkpoint clears TE's phase flag.
        with activation_recompute_context(), suspend_tensor_observations():
            return forward_func(*forward_args, **forward_kwargs)

    if is_te_min_version("1.5.0"):
        return checkpoint(
            forward_func_without_recomputed_observations,
            *args,
            distribute_saved_activations=distribute_saved_activations,
            get_rng_state_tracker=get_rng_state_tracker,
            tp_group=tp_group,
            **kwargs,
        )
    else:
        return checkpoint(
            forward_func_without_recomputed_observations,
            distribute_saved_activations,
            get_rng_state_tracker,
            tp_group,
            *args,
        )


try:
    from transformer_engine.pytorch.attention import _SplitAlongDim

    SplitAlongDim = _SplitAlongDim.apply

except ImportError:
    SplitAlongDim = None

try:
    from transformer_engine.pytorch.cpu_offload import (
        get_cpu_offload_context as _get_cpu_offload_context,
    )

    def get_cpu_offload_context(
        enabled,
        num_layers,
        model_layers,
        activation_offloading,
        weight_offloading,
        double_buffering,
        retain_pinned_cpu_buffers,
    ):
        """Get CPU offload context and sync function."""
        if is_te_min_version("2.10.0"):
            # TE 2.10+ supports retain_pinned_cpu_buffers
            context, sync_func = _get_cpu_offload_context(
                enabled,
                num_layers,
                model_layers,
                activation_offloading,
                weight_offloading,
                double_buffering,
                retain_pinned_cpu_buffers=retain_pinned_cpu_buffers,
            )
        elif is_te_min_version("2.5.0"):
            # TE 2.5-2.9 supports double_buffering but not retain_pinned_cpu_buffers
            context, sync_func = _get_cpu_offload_context(
                enabled,
                num_layers,
                model_layers,
                activation_offloading,
                weight_offloading,
                double_buffering,
            )
        elif is_te_min_version("1.10.0.dev0"):
            context, sync_func = _get_cpu_offload_context(
                enabled, num_layers, model_layers, activation_offloading, weight_offloading
            )
        else:
            context, sync_func = _get_cpu_offload_context(
                enabled, num_layers, activation_offloading, weight_offloading
            )

        return context, sync_func

except ImportError:
    get_cpu_offload_context = None  # type: ignore[assignment, misc]

try:
    if HAVE_TE and is_te_min_version("2.3.0"):
        from transformer_engine.pytorch.attention.rope import apply_rotary_pos_emb
    else:
        from transformer_engine.pytorch.attention import apply_rotary_pos_emb

    def fused_apply_rotary_pos_emb(
        t: torch.Tensor,
        freqs: torch.Tensor,
        transpose_output_memory: bool = False,
        interleaved: bool = False,
    ) -> torch.Tensor:
        """Apply rotary positional embedding to input tensor T in `sbhd` format."""
        if transpose_output_memory:
            warnings.warn(
                "transpose_output_memory is not supported by TE's fused RoPE and will be ignored."
            )
        if is_te_min_version("2.3.0"):
            return apply_rotary_pos_emb(
                t, freqs, tensor_format="sbhd", interleaved=interleaved, fused=True
            )
        else:
            if interleaved:
                raise ValueError("Only TE >= 2.3.0 supports interleaved fused RoPE.")

            return apply_rotary_pos_emb(t, freqs, tensor_format="sbhd", fused=True)

    def fused_apply_rotary_pos_emb_thd(
        t: torch.Tensor,
        cu_seqlens: torch.Tensor,
        freqs: torch.Tensor,
        cp_size: int = 1,
        cp_rank: int = 0,
        interleaved: bool = False,
    ) -> torch.Tensor:
        """
        Apply rotary positional embedding to input tensor T in `thd` format with CP support.
        """
        if interleaved:
            assert is_te_min_version("2.3.0"), "Only TE >= 2.3.0 supports interleaved fused RoPE."

        if is_te_min_version("2.3.0", check_equality=True):
            return apply_rotary_pos_emb(
                t,
                freqs,
                tensor_format="thd",
                fused=True,
                cu_seqlens=cu_seqlens,
                cp_size=cp_size,
                cp_rank=cp_rank,
                interleaved=interleaved,
            )
        elif is_te_min_version("1.12.0", check_equality=True):
            return apply_rotary_pos_emb(
                t,
                freqs,
                tensor_format="thd",
                fused=True,
                cu_seqlens=cu_seqlens,
                cp_size=cp_size,
                cp_rank=cp_rank,
            )
        else:
            assert cp_size == 1, "Only TE >= 1.12 supports RoPE fusion for THD format with CP."
            return apply_rotary_pos_emb(
                t, freqs, tensor_format="thd", fused=True, cu_seqlens=cu_seqlens
            )

except ImportError:
    pass

try:
    from transformer_engine.pytorch import Fp8Padding, Fp8Unpadding  # pylint: disable=unused-import

except ImportError:
    Fp8Padding = None
    Fp8Unpadding = None

try:
    from transformer_engine.pytorch.permutation import (
        moe_permute,
        moe_permute_with_probs,
        moe_sort_chunks_by_index,
        moe_sort_chunks_by_index_with_probs,
        moe_unpermute,
    )

    fused_permute = moe_permute
    fused_permute_with_probs = moe_permute_with_probs
    fused_sort_chunks_by_index = moe_sort_chunks_by_index
    fused_sort_chunks_by_index_with_probs = moe_sort_chunks_by_index_with_probs
    fused_unpermute = moe_unpermute

except ImportError:
    fused_permute = None
    fused_permute_with_probs = None
    fused_sort_chunks_by_index = None
    fused_sort_chunks_by_index_with_probs = None
    fused_unpermute = None

try:
    from transformer_engine.pytorch.permutation import moe_permute_and_pad_with_probs

    fused_permute_and_pad_with_probs = moe_permute_and_pad_with_probs

except ImportError:
    fused_permute_and_pad_with_probs = None

try:
    from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy

    _TE_SUPPORTS_CG_CAPTURABLE = is_te_min_version("2.7.0")
    _TE_FUSED_PARALLEL_CE_OVERWRITE_INPUT = (
        "overwrite_input" in inspect.signature(parallel_cross_entropy).parameters
    )
    _TE_FUSED_PARALLEL_CE_RETURN_ARGMAX = (
        "return_argmax" in inspect.signature(parallel_cross_entropy).parameters
    )
    _TE_FUSED_PARALLEL_CE_GRAD_QUANTIZER = (
        "grad_quantizer" in inspect.signature(parallel_cross_entropy).parameters
    )
    current_te_version = get_te_version()

    def te_parallel_cross_entropy(
        logits: torch.Tensor,
        labels: torch.Tensor,
        tp_group: torch.distributed.ProcessGroup,
        is_cg_capturable: bool = False,
        overwrite_input: bool = True,
        return_argmax: bool = False,
        grad_fp8_format: Optional[str] = None,
    ):
        """Wrapper function for TE's Cross Entropy Loss kernel

        With ``return_argmax``, returns ``(loss, argmax)``: the argmax of each row over the full
        vocabulary, found by the loss kernel, or None if this TE version cannot return it.

        With ``grad_fp8_format`` ('e4m3' or 'e5m2'), backward returns the gradient of the logits
        as an MXFP8 tensor in that format, for an MXFP8 LM head.
        """
        parallel_cross_entropy_kwargs = {
            "label_smoothing": 0.0,
            "reduce_loss": False,
            "dist_process_group": tp_group,
        }
        if _TE_FUSED_PARALLEL_CE_OVERWRITE_INPUT:
            # TransformerEngine will reuse the input buffer for dgrad if overwrite_input=True.
            # Supported after https://github.com/NVIDIA/TransformerEngine/pull/3273.
            parallel_cross_entropy_kwargs["overwrite_input"] = overwrite_input
        if _TE_SUPPORTS_CG_CAPTURABLE:
            # Use the CUDA graph-capturable version of the loss function.
            parallel_cross_entropy_kwargs["is_cg_capturable"] = is_cg_capturable
            # According to TE CrossEntropyFunction, ignore_idx defaults to -100
            parallel_cross_entropy_kwargs["ignore_idx"] = -100
        if grad_fp8_format is not None:
            parallel_cross_entropy_kwargs["grad_quantizer"] = _mxfp8_grad_quantizer(grad_fp8_format)
        if return_argmax:
            if not _TE_FUSED_PARALLEL_CE_RETURN_ARGMAX:
                return parallel_cross_entropy(logits, labels, **parallel_cross_entropy_kwargs), None
            parallel_cross_entropy_kwargs["return_argmax"] = True
        return parallel_cross_entropy(logits, labels, **parallel_cross_entropy_kwargs)

    @functools.lru_cache(maxsize=None)
    def _mxfp8_grad_quantizer(grad_fp8_format: str):
        """MXFP8 quantizer (row-wise and column-wise) for the gradient of the logits."""
        if not _TE_FUSED_PARALLEL_CE_GRAD_QUANTIZER:
            raise RuntimeError(
                "An MXFP8 cross entropy gradient (cross_entropy_mxfp8_grad) requires a "
                "Transformer Engine whose parallel_cross_entropy accepts grad_quantizer."
            )
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

        fp8_dtypes = {"e4m3": te.pytorch.DType.kFloat8E4M3, "e5m2": te.pytorch.DType.kFloat8E5M2}
        if grad_fp8_format not in fp8_dtypes:
            raise ValueError(f"grad_fp8_format must be 'e4m3' or 'e5m2', got {grad_fp8_format!r}")
        return MXFP8Quantizer(fp8_dtypes[grad_fp8_format], rowwise=True, columnwise=True)

except ImportError:
    te_parallel_cross_entropy = None  # type: ignore[assignment, misc]


def te_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    tp_group: torch.distributed.ProcessGroup | None = None,
    *,
    cuda_graph_capturable: bool = False,
    overwrite_input: bool = True,
    return_argmax: bool = False,
    grad_fp8_format: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Adapt TE cross entropy to the backend target signature and required label stride.

    With ``return_argmax``, returns ``(loss, argmax)`` as ``te_parallel_cross_entropy`` does.
    With ``grad_fp8_format``, backward returns an MXFP8 gradient of the logits, as
    ``te_parallel_cross_entropy`` does.
    """
    if te_parallel_cross_entropy is None:
        raise RuntimeError("Trying to use a TE block when it's not present.")
    labels = torch.as_strided(labels, labels.size(), (labels.size()[1], 1))
    return te_parallel_cross_entropy(
        logits,
        labels,
        tp_group,
        cuda_graph_capturable,
        overwrite_input=overwrite_input,
        return_argmax=return_argmax,
        grad_fp8_format=grad_fp8_format,
    )


try:
    from transformer_engine.pytorch.cpp_extensions import general_gemm

    try:
        from transformer_engine.pytorch.module.base import get_workspace

        _get_workspace = get_workspace
    except ImportError:
        _get_workspace = None

    def te_general_gemm(
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: Optional[torch.dtype] = None,
        layout: str = "TN",
        out: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        grad: bool = False,
        accumulate: bool = False,
    ) -> List[torch.Tensor]:
        """
        Wrapper for TE's general_gemm function.
        It supports fp32, bf16, fp16, and fp8 GEMMs with TN, NN, and NT layouts.
        The output dtype can be specified by `out_dtype`.
        Note: not all combinations of these settings are supported. If not supported,
        cublaslt will throw an error.

        ``accumulate=True`` makes the epilogue add into ``out`` instead of overwriting it, so a
        caller that drives the same output buffer through several GEMMs gets the sum without a
        separate accumulator. ``out`` must then already hold the running value.
        """
        kwargs = dict(
            out_dtype=out_dtype,
            quantization_params=None,
            gelu=None,
            gelu_in=None,
            accumulate=accumulate,
            layout=layout,
            out=out,
            bias=bias,
            grad=grad,
            ub=None,
            ub_type=None,
            extra_output=None,
            bulk_overlap=False,
        )
        if _get_workspace is not None:
            kwargs["workspace"] = _get_workspace()
        return general_gemm(A, B, **kwargs)

except ImportError:
    te_general_gemm = None  # type: ignore[assignment, misc]


if HAVE_TE and is_te_min_version("2.7.0.dev"):
    from transformer_engine.pytorch.router import (  # pylint: disable=unused-import
        fused_compute_score_for_moe_aux_loss,
        fused_moe_aux_loss,
        fused_topk_with_score_function,
    )

    # TE >= 2.21 no longer validates QB bin bounds and keeps this marker only as a deprecated no-op.
    mark_qb_bin_bounds_validated = None
    if not is_te_min_version("2.21.0"):
        try:
            from transformer_engine.pytorch.router import (  # pylint: disable=unused-import
                mark_qb_bin_bounds_validated,
            )
        except ImportError:
            pass

    try:
        _fused_topk_sig = inspect.signature(fused_topk_with_score_function)
        fused_topk_with_score_function_supports_qb = {
            "qb_histogram",
            "qb_bin_bounds",
            "qb_histogram_mode",
        }.issubset(_fused_topk_sig.parameters)
        fused_topk_with_score_function_supports_topk_indices = (
            "topk_indices" in _fused_topk_sig.parameters
        )
        del _fused_topk_sig
    except (TypeError, ValueError):
        fused_topk_with_score_function_supports_qb = False
        fused_topk_with_score_function_supports_topk_indices = False

else:
    fused_topk_with_score_function = None
    fused_compute_score_for_moe_aux_loss = None
    fused_moe_aux_loss = None
    fused_topk_with_score_function_supports_qb = False
    mark_qb_bin_bounds_validated = None
    fused_topk_with_score_function_supports_topk_indices = False


@lru_cache(maxsize=1)
def te_supports_deterministic_moe_aux_loss() -> bool:
    """Whether the installed TE aux-loss API accepts a deterministic execution request."""
    if fused_moe_aux_loss is None:
        return False
    try:
        parameter = inspect.signature(fused_moe_aux_loss).parameters.get("deterministic")
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def set_save_original_input(module):
    """
    Set the module to save the original input tensors.

    Some transformer-engine modules would save the quantized tensors by default in fp8 training.
    This method is used to set these modules to save the original input tensors directly.

    This can save the memory usage in some FP8 training scenarios, such as the attn linear_proj and
    the shared experts.
    The output-discarding recompute method also relies on this.
    """
    if hasattr(module, 'save_original_input'):
        module.save_original_input = True
    else:
        raise ValueError(
            "set_save_original_input is only needed on transformer-engine modules that save "
            "quantized tensors by default. It needs transformer-engine>=2.6.0dev0."
        )


try:
    # pylint: disable=unused-import
    from transformer_engine.pytorch import cpu_offload_v1 as cpu_offload
except ImportError:
    try:
        from transformer_engine.pytorch import cpu_offload
    except ImportError:
        cpu_offload = None
try:
    # pylint: disable=unused-import
    from transformer_engine.pytorch.float8_tensor import Float8Tensor
except ImportError:
    Float8Tensor = None
