# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Utilities for transformer layers."""

import functools
import gc
import logging
import os
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Optional, Tuple, Union

import torch
from packaging.version import Version as PkgVersion

from megatron.core import parallel_state, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedStateDict, StateDict
from megatron.core.jit import jit_fuser
from megatron.core.transformer.enums import AttnBackend, AttnMaskType
from megatron.core.utils import (
    get_fa_version,
    get_pg_rank,
    get_te_version,
    get_tensor_model_parallel_group_if_none,
    is_fa_min_version,
    make_sharded_tensor_for_checkpoint,
    make_tp_sharded_tensor_for_checkpoint,
)

if TYPE_CHECKING:
    from megatron.core.transformer import TransformerConfig

logger = logging.getLogger(__name__)

# Transformer Engine before 2.21 hands FlashAttention-4 the window (-1, 0) for every causal mask,
# with -1 meaning unbounded. flash-attn-4 4.0.0b30 and later read -1 as a literal offset, so that
# window is empty and causal attention on TE's FlashAttention-4 backend returns zeros. TE 2.21
# passes FlashAttention-4 None instead (TransformerEngine PRs #3532 and #3540).
_TE_FA4_WINDOW_FIXED_VERSION = "2.21.0"
_FA4_LITERAL_WINDOW_VERSION = "4.0.0b30"


def check_te_flash_attention_4_window(
    config: 'TransformerConfig', attn_mask_type: AttnMaskType, layer_number: int
) -> None:
    """Refuse a TE attention layer whose causal attention TE would run on an FA4 it cannot drive.

    TEDotProductAttention calls this as it is built, after set_attention_backend has set TE's
    attention environment for the model. TE can select its FlashAttention-4 backend when
    FlashAttention and its version 4 are enabled, on SM90 or newer. TE passes FlashAttention-4
    the -1 left bound for a causal mask unless the layer has a sliding window with a bounded left
    edge; other masks get (-1, -1), which FA4 reads as no window. A no_mask layer counts as
    causal when config.window_size is set, because TEDotProductAttention._forward runs it as
    causal_bottom_right for single-token decode.
    """
    causal = "causal" in attn_mask_type.name or (
        attn_mask_type == AttnMaskType.no_mask and config.window_size is not None
    )
    if not causal:
        return
    if (
        is_layer_window_attention(config.window_size, config.window_attn_skip_freq, layer_number)
        and config.window_size[0] >= 0
    ):
        return
    if not int(os.getenv("NVTE_FLASH_ATTN", "1")) or not int(os.getenv("NVTE_FLASH_ATTN_V4", "1")):
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        return
    if get_te_version() >= PkgVersion(_TE_FA4_WINDOW_FIXED_VERSION):
        return
    if not is_fa_min_version(_FA4_LITERAL_WINDOW_VERSION, family=4):
        return
    raise RuntimeError(
        f"Transformer Engine {get_te_version()} cannot run causal attention on flash-attn-4 "
        f"{get_fa_version(family=4)}: Transformer Engine before "
        f"{_TE_FA4_WINDOW_FIXED_VERSION} passes FlashAttention-4 -1 for an unbounded window, "
        "which flash-attn-4 "
        f"{_FA4_LITERAL_WINDOW_VERSION} and later read as a literal offset, so causal attention "
        f"on its FlashAttention-4 backend would return zeros (layer {layer_number}, "
        f"{attn_mask_type.name} mask). Install Transformer Engine >= "
        f"{_TE_FA4_WINDOW_FIXED_VERSION} (as Megatron's lock does) or flash-attn-4 "
        f"<{_FA4_LITERAL_WINDOW_VERSION}, or choose an attention backend that keeps Transformer "
        "Engine off FlashAttention-4 (attention_backend fused or unfused, or another "
        "flash_attention_version)."
    )


def set_attention_backend(config: 'TransformerConfig') -> None:
    """Configure Transformer Engine attention backends from a transformer config."""
    attention_backend = config.attention_backend
    if isinstance(attention_backend, str):
        try:
            attention_backend = AttnBackend[attention_backend]
        except KeyError as exc:
            choices = ", ".join(backend.name for backend in AttnBackend)
            raise ValueError(
                f"Unknown attention backend {attention_backend!r}; expected one of: {choices}"
            ) from exc

    if config.batch_invariant_mode:
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            assert_te_supports_batch_invariant_attention,
        )

        assert_te_supports_batch_invariant_attention()

    def check_and_set_env_variable(
        env_variable_name: str, expected_value: int, attn_type: AttnBackend
    ) -> None:
        current_value = os.getenv(env_variable_name)
        assert current_value is None or current_value == str(expected_value), (
            f'{env_variable_name} is set to {current_value}, but attention_backend='
            f'{attn_type.name!r} and flash_attention_version='
            f'{config.flash_attention_version!r} require {expected_value}. Transformer Engine '
            'attention backend and FlashAttention version controls are process-wide; all models '
            'constructed in one process must use compatible settings. Unset the NVTE attention '
            'environment variables before model construction to let the configs set them.'
        )
        os.environ[env_variable_name] = str(expected_value)

    backend_flags = {
        AttnBackend.local: (0, 0, 0),
        AttnBackend.flash: (1, 0, 0),
        AttnBackend.fused: (0, 1, 0),
        AttnBackend.unfused: (0, 0, 1),
        AttnBackend.auto: (1, 1, 1),
    }
    flash, fused, unfused = backend_flags[attention_backend]
    check_and_set_env_variable('NVTE_FLASH_ATTN', flash, attention_backend)
    check_and_set_env_variable('NVTE_FUSED_ATTN', fused, attention_backend)
    check_and_set_env_variable('NVTE_UNFUSED_ATTN', unfused, attention_backend)

    if config.flash_attention_version is not None:
        for version in (2, 3, 4):
            check_and_set_env_variable(
                f'NVTE_FLASH_ATTN_V{version}',
                int(version == config.flash_attention_version),
                attention_backend,
            )


def get_linear_layer(rows, columns, init_method, perform_initialization=True):
    """Simple linear layer with weight initialization."""
    layer = torch.nn.Linear(rows, columns)
    if perform_initialization:  # Take from modelparallel config
        init_method(layer.weight)
    with torch.no_grad():
        layer.bias.zero_()
    return layer


def get_default_causal_mask(sq: int) -> torch.Tensor:
    """Return the causal upper triangular mask for softmax input."""
    return torch.triu(torch.ones(sq, sq, device="cuda"), diagonal=1).bool()


def get_sliding_window_causal_mask(sq, skv, window_size):
    """Create the equivalent attention mask for SWA in [sq, skv] shape"""
    m = torch.ones(sq, skv, dtype=torch.bool, device="cuda")
    mu = torch.triu(m, diagonal=skv - sq - window_size[0])
    ml = torch.tril(mu, diagonal=skv - sq + window_size[1])
    ml = ~ml

    return ml


# pylint: disable=missing-function-docstring
def attention_mask_func(attention_scores, attention_mask):
    attention_scores.masked_fill_(attention_mask, -10000.0)
    return attention_scores


@jit_fuser
def gelu_impl(x):
    """OpenAI's gelu implementation."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x)))


# pylint: disable=missing-function-docstring
def openai_gelu(x):
    return gelu_impl(x)


# This is actually Python equivalent of torch.nn.functional.gelu(), also with
# type hints for ONNX exporter
# pylint: disable=missing-function-docstring
@jit_fuser
def erf_gelu(x):
    return (
        x * 0.5 * (torch.erf(x / 1.41421).to(dtype=x.dtype) + torch.ones_like(x).to(dtype=x.dtype))
    )


@torch.no_grad()
def cat_with_oom_fallback(sub_state_dict):
    """Merge sharded tensor pieces, falling back to CPU if device-side cat OOMs."""
    try:
        return torch.cat(sub_state_dict)
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        logger.warning(
            f"CUDA OutOfMemoryError encountered during tensors merging."
            f" Switching to CPU merge. (Error: {e})"
        )
        merged_sub_state_dict = torch.cat([t.cpu() for t in sub_state_dict])
        gc.collect()
        torch.cuda.empty_cache()
        return merged_sub_state_dict


def make_sharded_tensors_for_checkpoint(
    state_dict: StateDict,
    prefix: str,
    tensor_parallel_layers_axis_map: Optional[Dict[str, int]] = None,
    sharded_offsets: Iterable[Tuple[int, int, int]] = (),
    extra_state_suffix: str = '_extra_state',
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """Wraps tensors from transformer layers with ShardedTensor or ShardedObject.

    For a given `state_dict`, wraps:
    - all _extra_states with ShardedObject
    - all tensors specified in tensor_parallel_layers_axis_map with TP and DP sharded ShardedTensor
    - other values with DP sharded ShardedTensor

    Args:
        state_dict (StateDict): state_dict to convert
        prefix (str): prefix appended to keys in final state dict
        tensor_parallel_layers_axis_map (Dict[str, int], optional): dict mapping layer
            names to the axis for TP sharding
        sharded_offsets (Iterable[Tuple[int, int, int]], optional): sharding already
            applied (e.g. PP related), passed along to ShardedTensor
        extra_state_suffix (str, default = '_extra_state'): layers with this
            suffix will be wrapped with ShardedObject instead of ShardedTensor.
        tp_group (Optional[torch.distributed.ProcessGroup], optional): tensor parallel group.
            If None, defaults to parallel_state.get_tensor_model_parallel_group()
        dp_cp_group (Optional[torch.distributed.ProcessGroup], optional): data parallel group
            with context parallel. If None, defaults to
            parallel_state.get_data_parallel_group(with_context_parallel=True)

    """

    if tensor_parallel_layers_axis_map is None:
        tensor_parallel_layers_axis_map = {}

    if tp_group is None and dp_cp_group is None:
        tp_group = get_tensor_model_parallel_group_if_none(tp_group)
        dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)

    # GTP-sharded weights need the GTP axis layered onto the TP/DP offsets. The GTP helper
    # is a no-op for non-GTP state_dicts, but importing it eagerly would be circular, so
    # gate on HAVE_GTP and the presence of a GTP param before delegating.
    from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

    if HAVE_GTP:
        from megatron.core.tensor_parallel.gtp_api import (
            is_gtp_param,
            make_sharded_tensors_for_checkpoint_with_gtp_remat,
        )

        if any(is_gtp_param(t) for t in state_dict.values()):
            return make_sharded_tensors_for_checkpoint_with_gtp_remat(
                state_dict,
                prefix,
                tensor_parallel_layers_axis_map,
                sharded_offsets,
                extra_state_suffix=extra_state_suffix,
                tp_group=tp_group,
                dp_cp_group=dp_cp_group,
            )

    sharded_state_dict = {}
    for layer_name in state_dict.keys():
        tensor = state_dict[layer_name]
        layer_key = f'{prefix}{layer_name}'

        if layer_name.endswith(extra_state_suffix):
            # Compute replica_id when groups are provided
            replica_id = (0, get_pg_rank(tp_group), get_pg_rank(dp_cp_group))

            sharded_state_dict[layer_key] = make_sharded_object_for_checkpoint(
                tensor, layer_key, sharded_offsets, replica_id=replica_id
            )

        elif layer_name in tensor_parallel_layers_axis_map:
            tp_axis = tensor_parallel_layers_axis_map[layer_name]
            sharded_state_dict[layer_key] = make_tp_sharded_tensor_for_checkpoint(
                tensor,
                layer_key,
                tp_axis,
                prepend_offsets=sharded_offsets,
                tp_group=tp_group,
                dp_cp_group=dp_cp_group,
            )

        else:
            sharded_state_dict[layer_key] = make_sharded_tensor_for_checkpoint(
                tensor,
                layer_key,
                prepend_offsets=sharded_offsets,
                tp_group=tp_group,
                dp_cp_group=dp_cp_group,
            )

    return sharded_state_dict


def make_sharded_object_for_checkpoint(
    obj: Any,
    key: str,
    sharded_offsets: Iterable[Tuple[int, int, int]] = (),
    replica_id: Union[None, int, Tuple[int, ...]] = None,
    **kwargs,
):
    """Helper for instantiating a non-sharded ShardedObject (replicated across TP and DP group).

    Args:
        obj (object): any object to be sharded
        key (str): unique identifier of the object
        sharded_offsets (Iterable[Tuple[int, int, int]]): offsets normally
            prepended to ShardedTensors, will be used as global offsets for
            ShardedObject
        replica_id (Union[None, int, Tuple[int, ...]]): replica id
    """
    if replica_id is None:
        replica_id = (
            0,
            parallel_state.get_tensor_model_parallel_rank(),
            parallel_state.get_data_parallel_rank(with_context_parallel=True),
        )

    return ShardedObject(key, obj, *_get_extra_state_offsets(sharded_offsets), replica_id, **kwargs)


def _get_extra_state_offsets(
    sharded_offsets: Iterable[Tuple[int, int, int]],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Turns ShardedTensor offsets into offsets suitable for ShardedObject."""
    if sharded_offsets:
        sharded_offsets = sorted(sharded_offsets, key=itemgetter(0))  # sort by axis
        axis, extra_state_offset, extra_state_shape = zip(*sharded_offsets)
        assert list(axis) == list(
            range(len(axis))
        ), f'Expected contiguous axis for offsets: {sharded_offsets}'
    else:
        extra_state_shape = (1,)
        extra_state_offset = (0,)
    return extra_state_shape, extra_state_offset


def ensure_metadata_has_dp_cp_group(metadata: Optional[dict]) -> dict:
    """Ensure `metadata` is a dict containing `dp_cp_group` entry.

    If `metadata` is None, a new dict is returned with `dp_cp_group` set.
    If `metadata` is a dict and missing `dp_cp_group`, it is updated in-place.
    Otherwise, asserts that `dp_cp_group` exists.
    """
    if metadata is None:
        return {'dp_cp_group': parallel_state.get_data_parallel_group(with_context_parallel=True)}
    assert isinstance(metadata, dict), "metadata must be a dict with dp_cp_group as key"
    if 'dp_cp_group' not in metadata:
        metadata['dp_cp_group'] = parallel_state.get_data_parallel_group(with_context_parallel=True)
    return metadata


def sharded_state_dict_default(
    module: torch.nn.Module,
    prefix: str = '',
    sharded_offsets: Tuple[Tuple[int, int, int]] = (),
    metadata: Optional[dict] = None,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
) -> ShardedStateDict:
    """Provides implementation for sharded_state_dict method for non-MegatronModules.

    Tries to call `module.sharded_state_dict` when possible,
    otherwise uses regular state dict and assumes tensors are replicated across TP and DP.

    `keep_vars=True` is passed to module.state_dict so that optimizer states
    can be sharded later on.

    Args:
        module (torch.nn.Module): module which sharded state dict we want to obtain
        prefix (str): prefix for the state dict keys
        sharded_offsets (Tuple[Tuple[int, int, int]], optional): sharding already
            applied (e.g. PP related) by sup-modules. Passed along to ShardedTensor
        metadata (dict, optional): metadata passed to module sharded_state_dict method
        tp_group (Optional[torch.distributed.ProcessGroup], optional): tensor parallel group.
            If None, defaults to parallel_state.get_tensor_model_parallel_group()

    Returns:
        dict: dictionary of state dict keys mapped to ShardedTensors
    """

    # Guard for cases metadata is not provided
    metadata = ensure_metadata_has_dp_cp_group(metadata)

    if hasattr(module, 'sharded_state_dict'):
        module_sharded_sd = module.sharded_state_dict(
            prefix=prefix, sharded_offsets=sharded_offsets, metadata=metadata
        )
    else:
        module_sd = module.state_dict(prefix='', keep_vars=True)
        module_sharded_sd = make_sharded_tensors_for_checkpoint(
            module_sd,
            prefix,
            {},
            sharded_offsets,
            tp_group=tp_group,
            dp_cp_group=metadata['dp_cp_group'],
        )
    return module_sharded_sd


# Initialize cache for sequence parallel modules
_sequence_parallel_attr_cache = None


def set_model_config_attribute(model: Any, attribute: str, value: Any) -> None:
    """Set a config attribute on a model and all distinct child-module configs.

    Some models give individual layers separate config objects. Runtime model-wide
    toggles must update those configs just as they did when every layer shared the
    model's root config.

    Args:
        model: Model whose configs should be updated.
        attribute: Config attribute to set.
        value: Value to assign. The same value object is assigned to every config.
    """
    root_config = model.config
    setattr(root_config, attribute, value)
    updated_config_ids = {id(root_config)}

    module_root = model
    visited_wrapper_ids = set()
    while not isinstance(module_root, torch.nn.Module) or not hasattr(module_root, "_modules"):
        visited_wrapper_ids.add(id(module_root))
        module_root = getattr(module_root, "module", None)
        if module_root is None or id(module_root) in visited_wrapper_ids:
            return

    for module in module_root.modules():
        config = getattr(module, "config", None)
        if (
            config is not None
            and id(config) not in updated_config_ids
            and hasattr(config, attribute)
        ):
            setattr(config, attribute, value)
            updated_config_ids.add(id(config))


def _init_sequence_parallel_cache(model, exclude_modules):
    """
    Initialize the cache of modules with sequence parallel attributes.
    Only needs to be called once, subsequent calls have no effect.

    Args:
        model: model to change sequence parallelism attributes
        exclude_modules: Modules to exclude from changing sequence parallelism
    """
    global _sequence_parallel_attr_cache
    model_id = id(model)
    if _sequence_parallel_attr_cache is not None and model_id in _sequence_parallel_attr_cache:
        return  # Cache already initialized

    # Attributes for sequence parallel
    sequence_parallel_attrs = [
        "sequence_parallel",
        "scatter_to_sequence_parallel",
        "reduce_scatter_embeddings",
    ]

    if model.position_embedding_type == "learned_absolute":
        sequence_parallel_attrs.remove("reduce_scatter_embeddings")

    # Initialize dictionary to hold attributes -> list of modules
    if _sequence_parallel_attr_cache is None:
        _sequence_parallel_attr_cache = {}
    _sequence_parallel_attr_cache[model_id] = {attr: [] for attr in sequence_parallel_attrs}

    # Get the model
    model_modules = model

    # Recursive function to find all modules with our target attributes
    def find_modules_with_attrs(module):
        if exclude_modules is None or module not in exclude_modules:
            # Check if this module has any of our target attributes
            for attr in sequence_parallel_attrs:
                if hasattr(module, attr):
                    _sequence_parallel_attr_cache[model_id][attr].append(module)

            # Check all children modules recursively
            for child in module._modules.values():
                if child is not None:
                    find_modules_with_attrs(child)

    # Start the search from each major component
    find_modules_with_attrs(model_modules)


def set_model_to_sequence_parallel(model, set_to=False, exclude_modules=None):
    """
    Set sequence parallel attributes for the model.

    Args:
        set_to: Value to set for sequence_parallel attributes
        exclude_modules: Modules to exclude from changing sequence parallelism
    """
    global _sequence_parallel_attr_cache
    model_id = id(model)

    # Initialize cache if needed
    if _sequence_parallel_attr_cache is None or model_id not in _sequence_parallel_attr_cache:
        _init_sequence_parallel_cache(model, exclude_modules)

    set_model_config_attribute(model, "sequence_parallel", set_to)

    # Set all cached attributes to desired value
    for attr, modules in _sequence_parallel_attr_cache[model_id].items():
        for module in modules:
            setattr(module, attr, set_to)


# Initialize cache for modules
cuda_graph_attr_cache = None


def init_cuda_graph_cache(model):
    """
    Initialize the cache of modules for cuda graphs
    """
    global cuda_graph_attr_cache
    model_id = id(model)
    if cuda_graph_attr_cache is not None and model_id in cuda_graph_attr_cache:
        return  # Cache already initialized

    cuda_graph_attrs = ["cuda_graph_impl", "flash_decode", "cudagraph_manager"]

    # Special case handling for activation recomputation
    if model.config.recompute_granularity is not None:
        cuda_graph_attrs.append("recompute_granularity")

    # Initialize dictionary to hold attributes -> list of modules
    if cuda_graph_attr_cache is None:
        cuda_graph_attr_cache = {}

    cuda_graph_attr_cache[model_id] = {attr: [] for attr in cuda_graph_attrs}

    # Get the model
    model_modules = model

    # Recursive function to find all modules with our target attributes
    def find_modules_with_attrs(module):
        # Check if this module has any of our target attributes
        for attr in ["cuda_graph_impl", "flash_decode"]:
            if hasattr(module, attr) and isinstance(getattr(module, attr), bool):
                cuda_graph_attr_cache[model_id][attr].append(module)

            # Check for config variables
            if hasattr(module, "config"):
                if hasattr(module.config, attr):
                    cuda_graph_attr_cache[model_id][attr].append(module.config)

        # Specific caching for cuda graph managers
        if hasattr(module, "cudagraph_manager"):
            cuda_graph_attr_cache[model_id]["cudagraph_manager"].append(
                [module, module.cudagraph_manager]
            )

        # Specific caching for recompute granularity
        if hasattr(module, "recompute_granularity"):
            cuda_graph_attr_cache[model_id]["recompute_granularity"].append(
                [module, module.recompute_granularity]
            )

        # Check all children modules recursively
        for child in module._modules.values():
            if child is not None:
                find_modules_with_attrs(child)

    # Start the search from each major component
    find_modules_with_attrs(model_modules)


def toggle_cuda_graphs(model, set_to="none"):
    """
    Toggle CUDA graph-related attributes for the model and its modules.

    Args:
        set_to (str): Value to set for CUDA graph-related attributes.
    """
    global cuda_graph_attr_cache
    model_id = id(model)

    # Initialize cache if needed
    if cuda_graph_attr_cache is None or model_id not in cuda_graph_attr_cache:
        init_cuda_graph_cache(model)

    assert set_to in ["none", "local"], f"Invalid CUDA graph implementation: {set_to}"
    set_model_config_attribute(model, "cuda_graph_impl", set_to)

    # Collect all modules that have any of the CUDA graph attributes
    for attribute, modules in cuda_graph_attr_cache[model_id].items():
        if attribute == "cuda_graph_impl":
            for module in modules:
                setattr(module, attribute, set_to)
        elif attribute == "recompute_granularity":
            for module in modules:
                if set_to == "local":
                    # If we are turning on cuda graphs we need to turn of activation recomputation
                    setattr(module[0], attribute, None)
                else:
                    # If we are turning off cuda graphs we can set it to the cached value
                    setattr(module[0], attribute, module[1])
        # Cuda Graph manager case
        elif attribute == "cudagraph_manager":
            for module in modules:
                if set_to == "local":
                    # If we are not resetting cuda graphs we set it to its cached cuda graph
                    setattr(module[0], attribute, module[1])
                else:
                    for module in modules:
                        # If we are deleting the cuda graph, we delete its attribute
                        if hasattr(module[0], "cudagraph_manager"):
                            delattr(module[0], "cudagraph_manager")


def transition_moe_cudagraphs(model, scope: str):
    """
    Switch MoE layers to the given cudagraph scope. Flips between 'partial' and 'full'.

    Args:
        model: The model with MoE layers which will be transitioned.
        scope: 'partial' for training (router + postprocess captured, expert dispatch eager)
               or 'full' for inference (full-layer graph capture).
    """
    from megatron.core.transformer.transformer_layer import MoETransformerLayer

    for module in model.modules():
        if isinstance(module, MoETransformerLayer):
            module.transition_cudagraph_scope(scope)


def capped_causal_attention_fraction(
    total_real_tokens: float, seqlen_squared_sum: float, max_keys: Optional[int]
) -> float:
    """Fraction of causal pairs retained when each query attends to at most max_keys.

    Integrate min(position, max_keys) using the same continuous L²/2 convention
    as dense attention. For packed batches, individual lengths are unavailable,
    so evaluate the fraction at the token-weighted mean length, sum(L²) / sum(L).
    """
    if not max_keys or total_real_tokens <= 0 or seqlen_squared_sum <= 0:
        return 1.0
    mean_length = seqlen_squared_sum / total_real_tokens
    effective_keys = min(max_keys, mean_length)
    attended = effective_keys * (1 - effective_keys / (2 * mean_length))
    return attended / (mean_length / 2)


def causal_window_max_keys(config, layer_number: Optional[int]) -> Optional[int]:
    """Maximum past keys plus the current key for a constructed layer's causal window."""
    window = getattr(config, "window_size", None)
    if layer_number is not None and window and window[0] >= 0:
        if is_layer_window_attention(window, config.window_attn_skip_freq, layer_number):
            return window[0] + 1
    return None


def is_layer_window_attention(
    window_size: Optional[Tuple[int, int]], window_attn_skip_freq: int | list, layer_number: int
) -> bool:
    # layer_number is 1-indexed
    if not window_size:
        return False
    if window_attn_skip_freq is None:
        return True
    if isinstance(window_attn_skip_freq, int):
        return layer_number % window_attn_skip_freq != 0
    if isinstance(window_attn_skip_freq, list):
        return bool(window_attn_skip_freq[layer_number - 1])

    raise ValueError(
        f"Invalid `window_attn_skip_freq`: {type(window_attn_skip_freq)}, "
        f"{window_attn_skip_freq}"
    )


def use_te_checkpoint(config: 'TransformerConfig') -> bool:
    """Whether activation checkpointing goes through Transformer Engine's ``checkpoint``.

    Quantized (FP8/FP4) recompute of the MLP / MoE / MTP regions uses TE's checkpoint
    (``precision_aware_checkpoint``). Chunk-wise Transformer Engine CUDA graphs
    (``cuda_graph_impl == "chunk_wise"``) use it for every precision: the captured block contains
    the checkpointed forward and its recompute as one unit, whereas ``tensor_parallel.checkpoint``
    runs the function without a checkpoint node while a graph is warmed up or captured, which
    would keep every activation of the block alive inside the graph.

    TE's checkpoint does not skip graph warm-up / capture and restores graph-safe RNG states from
    live handles (no rewind), so paths that must work with per-layer graphs and dropout keep
    Megatron's ``tensor_parallel.checkpoint`` outside chunk-wise graphs; see
    ``use_te_checkpoint_for_core_attention``.
    """
    if config.fp8 or config.fp4:
        return True
    return getattr(config, "cuda_graph_impl", "none") == "chunk_wise"


def use_te_checkpoint_for_core_attention(config: 'TransformerConfig') -> bool:
    """Whether the selective core-attention recompute goes through TE's ``checkpoint``.

    Only under chunk-wise CUDA graphs, where the recompute has to be captured with the block.
    Everywhere else the core attention keeps ``tensor_parallel.checkpoint`` for every precision:
    it records and re-enters the FP8/FP4 autocast of the forward, it skips itself while a
    per-layer graph is warmed up or captured (TE's checkpoint would raise in the local warm-up's
    ``torch.autograd.grad`` and capture a second recompute), and it clones the graph-safe RNG
    states before the recompute so attention dropout draws the forward's mask again (TE's
    checkpoint restores from live generator handles, a no-op with ``te_rng_tracker``).
    """
    return getattr(config, "cuda_graph_impl", "none") == "chunk_wise"


def core_attention_checkpoint(
    function: Callable[..., Any],
    config: 'TransformerConfig',
    tp_group: Optional[torch.distributed.ProcessGroup],
    /,
    *args: Any,
) -> Any:
    """Checkpoint the core attention with the implementation chunk-wise graphs need.

    See ``use_te_checkpoint_for_core_attention``; ``distribute_saved_activations`` is always
    False here, as it was for the core attention before.
    """
    if use_te_checkpoint_for_core_attention(config):
        from megatron.core.extensions.transformer_engine import te_checkpoint

        return te_checkpoint(
            function, False, tensor_parallel.random.get_cuda_rng_tracker, tp_group, *args
        )
    return tensor_parallel.checkpoint(function, False, *args)


def precision_aware_checkpoint(
    function: Callable[..., Any],
    config: 'TransformerConfig',
    tp_group: Optional[torch.distributed.ProcessGroup],
    /,
    *args: Any,
    distribute_saved_activations: bool = False,
    **kwargs: Any,
) -> Any:
    """Activation-checkpoint ``function`` with the implementation its precision requires.

    FP8 and FP4 recompute must go through Transformer Engine's checkpoint, because FP4 is
    also implemented with TE's ``fp8_autocast`` (see ``fp4_utils.get_fp4_context``); so does
    every precision inside chunk-wise CUDA graphs (see ``use_te_checkpoint``). Other
    configurations use ``tensor_parallel.checkpoint``.

    Args:
        function: Callable to checkpoint.
        config: Transformer config whose ``fp8``, ``fp4`` and ``cuda_graph_impl`` fields select
            the implementation.
        tp_group: Tensor-parallel group for Transformer Engine's checkpoint.
        *args: Positional arguments for ``function``.
        distribute_saved_activations: Passed through to the checkpoint implementation.
        **kwargs: Keyword arguments for ``function``.

    Returns:
        The output of ``function``.
    """
    if use_te_checkpoint(config):
        # Imported lazily to avoid a circular import.
        from megatron.core.extensions.transformer_engine import te_checkpoint

        return te_checkpoint(
            function,
            distribute_saved_activations,
            tensor_parallel.random.get_cuda_rng_tracker,
            tp_group,
            *args,
            **kwargs,
        )
    if kwargs:
        function = functools.partial(function, **kwargs)
    return tensor_parallel.checkpoint(
        function, distribute_saved_activations, *args, tp_group=tp_group
    )
