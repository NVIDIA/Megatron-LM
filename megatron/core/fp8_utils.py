# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

"""Utility functions related to FP8 that are used throughout Megatron core"""

import importlib
import weakref
from contextlib import nullcontext
from functools import wraps
from typing import List, Optional, Union

import torch

from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.ops.collectives.ordered_reduce import use_ordered_tp_reduce
from megatron.core.tensor_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    gather_from_sequence_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import get_te_version, is_te_min_version

# Check if Transformer Engine is installed
HAVE_TE = False
try:
    import transformer_engine  # pylint: disable=W0611

    HAVE_TE = True
except (ImportError, ModuleNotFoundError):
    # Transformer Engine not found
    pass


try:
    from packaging.version import Version as PkgVersion

    HAVE_PACKAGING = True
except ImportError:
    HAVE_PACKAGING = False

# Check if Transformer Engine has class for fp8 tensors.
HAVE_TE_FP8_TENSOR_CLASS = False
if HAVE_TE:
    if is_te_min_version("2.0"):
        # In TE2.x, QuantizedTensor is the base class for all different type of fp8 tensors,
        # including fp8 tensor for delayed scaling, current scaling and mxfp8, etc.
        from transformer_engine.pytorch.tensor import QuantizedTensor as FP8_TENSOR_CLASS
    else:
        from transformer_engine.pytorch.float8_tensor import Float8Tensor as FP8_TENSOR_CLASS

    HAVE_TE_FP8_TENSOR_CLASS = True
else:
    HAVE_TE_FP8_TENSOR_CLASS = False
    FP8_TENSOR_CLASS = None

# Check if Transformer Engine has MXFP8Tensor class

try:
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor

    HAVE_TE_MXFP8TENSOR = True
except (ImportError, ModuleNotFoundError):
    # MXFP8Tensor not found
    HAVE_TE_MXFP8TENSOR = False

try:
    from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockwiseQTensor

    HAVE_TE_BLOCKWISE_FP8TENSOR = True
except (ImportError, ModuleNotFoundError):
    HAVE_TE_BLOCKWISE_FP8TENSOR = False

try:
    from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor

    HAVE_TE_GROUPED_TENSOR_CLASS = True
except (ImportError, ModuleNotFoundError):
    GroupedTensor = None
    HAVE_TE_GROUPED_TENSOR_CLASS = False

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TELayerNormColumnParallelLinear,
        TELinear,
        TERowParallelLinear,
        check_te_group_quantize_support,
        te_group_quantize_,
    )

    TE_LINEAR_TYPES = (
        TELinear,
        TEColumnParallelLinear,
        TERowParallelLinear,
        TELayerNormColumnParallelLinear,
    )
else:
    TE_LINEAR_TYPES = ()
    check_te_group_quantize_support = None
    te_group_quantize_ = None

try:
    from megatron.core.extensions.transformer_engine import Fp8Padding, Fp8Unpadding
except ImportError:
    Fp8Padding = None
    Fp8Unpadding = None

try:
    from transformer_engine.pytorch.tensor.utils import (
        post_all_gather_processing as te_post_all_gather_processing,
    )
except ImportError:
    te_post_all_gather_processing = None


def _unwrap_parameter_data(tensor: torch.Tensor) -> torch.Tensor:
    """Return underlying tensor data when PyTorch wraps a tensor subclass as a Parameter."""
    if HAVE_TE_GROUPED_TENSOR_CLASS and isinstance(tensor, GroupedTensor):
        # TE GroupedTensor stores its real payload in Python-side metadata fields
        # such as rowwise_data/scale_inv. PyTorch marks tensor-subclass parameters
        # as Parameters, so tensor.data would create a detached wrapper copy. Return
        # the live wrapper so storage metadata mutations update the module parameter.
        return tensor
    return tensor.data if isinstance(tensor, torch.nn.Parameter) else tensor


def _is_instance_or_param_data(tensor: torch.Tensor, tensor_class: type) -> bool:
    """Check a tensor subclass, including when wrapped by torch.nn.Parameter."""
    return isinstance(tensor, tensor_class) or isinstance(
        _unwrap_parameter_data(tensor), tensor_class
    )


def is_float8tensor(tensor: torch.Tensor) -> bool:
    """Check if a tensor is a Transformer Engine Float8Tensor.

    Note that in TE2.x, in order to support more recipes, the design of the fp8 tensor class has
    changed. Now Float8Tensor is only used for current scaling and delayed scaling. And mxfp8
    and blockwise scaling have their own fp8 tensor classes. These different fp8 tensor classes
    are both inherited from QuantizedTensor. So, for TE1.x, FP8_TENSOR_CLASS is Float8Tensor,
    and for TE2.x, FP8_TENSOR_CLASS is QuantizedTensor.
    """
    return HAVE_TE_FP8_TENSOR_CLASS and _is_instance_or_param_data(tensor, FP8_TENSOR_CLASS)


def is_mxfp8tensor(tensor: torch.Tensor) -> bool:
    """Check if a tensor is a Transformer Engine MXFP8Tensor"""
    return HAVE_TE_MXFP8TENSOR and _is_instance_or_param_data(tensor, MXFP8Tensor)


def is_blockwise_float8tensor(tensor: torch.Tensor) -> bool:
    """Check if a tensor is a Transformer Engine Float8BlockwiseQTensor."""
    return HAVE_TE_BLOCKWISE_FP8TENSOR and _is_instance_or_param_data(
        tensor, Float8BlockwiseQTensor
    )


def requantize_whole_params_from_high_precision(
    params: List[torch.Tensor], srcs: List[torch.Tensor]
) -> None:
    """Requantize whole values into MXFP8 (including grouped) or blockwise FP8 params.

    Used by compact LayerWise gathers and local master-to-model copies that stage
    whole BF16 parameters from FP32 masters. Every rank, owner included, requantizes
    the same values, so all replicas hold identical quantized data.
    Blockwise FP8 columnwise data is recreated after the copy.

    Raises:
        TypeError: For storage outside this BF16 publication path's supported recipes
            (MXFP8 and plain blockwise FP8).
    """
    for param in params:
        if not (
            is_mxfp8tensor(param)
            or is_grouped_mxfp8tensor(param)
            or is_blockwise_float8tensor(param)
        ):
            raise TypeError(
                "Whole-parameter requantization supports MXFP8 and plain blockwise FP8 "
                f"parameters only, got {type(_unwrap_parameter_data(param)).__name__}."
            )
    copy_tensors_to_quantized_params(params, srcs)
    post_all_gather_processing(params)


def get_high_precision_storage_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return live high-precision storage without detaching a GroupedTensor wrapper.

    Quantized parameters require their recipe's publication path instead of a raw copy.
    """
    if is_grouped_tensor(tensor):
        if is_grouped_tensor_with_quantized_storage(tensor):
            raise ValueError("Quantized grouped parameters have no high-precision storage view.")
        storage = _unwrap_parameter_data(tensor).rowwise_data
        if storage.device != tensor.device:
            raise RuntimeError(
                "GroupedTensor backing storage and parameter are on different devices. "
                "Initialize grouped weights directly on CUDA (use_cpu_initialization=False); "
                "this Transformer Engine build does not migrate grouped storage with .cuda()."
            )
        return storage.view(tensor.shape)
    if is_float8tensor(tensor):
        raise ValueError("Quantized parameters have no high-precision storage view.")
    return tensor.data


def is_grouped_tensor(tensor: torch.Tensor) -> bool:
    """Check if a tensor is a Transformer Engine GroupedTensor."""
    return HAVE_TE_GROUPED_TENSOR_CLASS and _is_instance_or_param_data(tensor, GroupedTensor)


def is_grouped_tensor_with_quantized_storage(tensor: torch.Tensor) -> bool:
    """Check if a Transformer Engine GroupedTensor owns quantized primary storage."""
    tensor = _unwrap_parameter_data(tensor)
    if not is_grouped_tensor(tensor):
        return False
    rowwise_data = getattr(tensor, "rowwise_data", None)
    return rowwise_data is not None and rowwise_data.dtype == torch.uint8


def _get_grouped_quantized_recipe(tensor: torch.Tensor):
    """Return TE recipe for grouped quantized storage, or None if unavailable."""
    tensor = _unwrap_parameter_data(tensor)
    if not is_grouped_tensor_with_quantized_storage(tensor):
        return None

    quantizer = getattr(tensor, "quantizer", None)
    if quantizer is None or not hasattr(quantizer, "_get_compatible_recipe"):
        return None
    return quantizer._get_compatible_recipe()


def is_grouped_mxfp8tensor(tensor: torch.Tensor) -> bool:
    """Check if a TE GroupedTensor stores MXFP8 member tensors."""
    if not HAVE_TE_MXFP8TENSOR:
        return False
    recipe = _get_grouped_quantized_recipe(tensor)
    return recipe is not None and hasattr(recipe, "mxfp8") and recipe.mxfp8()


def get_grouped_quantized_members(
    tensor: torch.Tensor, *, create_if_missing: bool = False
) -> List[torch.Tensor]:
    """Return cached per-member views for a grouped quantized tensor."""
    grouped_tensor = _unwrap_parameter_data(tensor)
    if not is_grouped_tensor_with_quantized_storage(grouped_tensor):
        raise ValueError("get_grouped_quantized_members expects grouped quantized storage.")

    return get_grouped_tensor_members(grouped_tensor, create_if_missing=create_if_missing)


def get_grouped_tensor_members(
    tensor: torch.Tensor, *, create_if_missing: bool = False
) -> List[torch.Tensor]:
    """Return cached per-member views for a high-precision or quantized GroupedTensor.

    Transformer Engine uses ``quantized_tensors`` and
    ``split_into_quantized_tensors`` for these members even when the grouped
    storage is high precision. Keep that upstream cache convention so TE and
    MCore share the same stable member views.
    """
    grouped_tensor = _unwrap_parameter_data(tensor)
    if not is_grouped_tensor(grouped_tensor):
        raise ValueError("get_grouped_tensor_members expects a TE GroupedTensor.")

    members = getattr(grouped_tensor, "quantized_tensors", None)
    if members is None:
        if not create_if_missing:
            raise RuntimeError(
                "Grouped parameter is missing cached member tensors. "
                "Create them outside the training critical path."
            )
        members = grouped_tensor.split_into_quantized_tensors()
        grouped_tensor.quantized_tensors = members
    return members


def validate_grouped_mxfp8_weight_shape(shape, *, param_name: str = "weight") -> None:
    """Reject unsupported grouped MXFP8 shapes before allocating TE storage."""
    shape = tuple(shape)
    if (
        len(shape) != 3
        or not 1 <= shape[0] <= 64
        or shape[1] <= 0
        or shape[2] <= 0
        or shape[1] % 128
        or shape[2] % 128
    ):
        raise ValueError(
            f"{param_name}: grouped MXFP8 updates require uniform [E, N, K] weights "
            f"with 1 <= E <= 64 and positive N and K divisible by 128; got {shape}."
        )


def prepare_grouped_mxfp8_weight_(param: torch.Tensor, *, param_name: str = "weight") -> None:
    """Validate unswizzled grouped MXFP8 storage and cache its member views.

    Call during model/optimizer initialization, before CUDA graph capture. Both
    payloads and their scales must already exist. Persistent scales stay unswizzled
    for direct dequantization; TE prepares temporary swizzled scales at GEMM time.
    Preparation does not transform data or replace any backing storage.
    """
    dst = _unwrap_parameter_data(param)
    if not is_grouped_mxfp8tensor(dst):
        raise TypeError(f"{param_name}: expected a grouped MXFP8 weight.")
    check_te_group_quantize_support()
    validate_grouped_mxfp8_weight_shape(dst.shape, param_name=param_name)
    if not dst.all_same_shape():
        raise ValueError(f"{param_name}: grouped MXFP8 updates require uniform member shapes.")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{param_name}: prepare grouped MXFP8 storage before CUDA graph capture."
        )
    if dst._with_gemm_swizzled_scales:
        raise ValueError(f"{param_name}: grouped MXFP8 primary weights require unswizzled scales.")
    fields = ("rowwise_data", "columnwise_data", "scale_inv", "columnwise_scale_inv")
    expected_sizes = (dst.numel(), dst.numel(), dst.numel() // 32, dst.numel() // 32)
    for field, expected_size in zip(fields, expected_sizes):
        value = getattr(dst, field, None)
        if (
            value is None
            or value.dtype != torch.uint8
            or not value.is_cuda
            or value.device != dst.device
            or not value.is_contiguous()
            or value.numel() != expected_size
        ):
            raise RuntimeError(
                f"{param_name}: grouped MXFP8 {field} must be allocated on the weight's CUDA "
                f"device with {expected_size} contiguous bytes. Initialize weights on CUDA "
                "with both rowwise and columnwise storage."
            )
    get_grouped_quantized_members(dst, create_if_missing=True)
    dst._mcore_grouped_mxfp8_weight_prepared = True


def update_grouped_mxfp8_weight_(param: torch.Tensor, src_bf16: torch.Tensor) -> None:
    """Publish whole BF16 values with one TE grouped quantization dispatch.

    The prepared destination owns both rowwise and columnwise storage with
    unswizzled scales. TE's ``output=`` path writes into these existing buffers,
    even when forward has changed the shared quantizer to rowwise-only usage.
    """
    dst = _unwrap_parameter_data(param)
    if not getattr(dst, "_mcore_grouped_mxfp8_weight_prepared", False):
        raise RuntimeError(
            "Grouped MXFP8 weight is not prepared; call prepare_grouped_mxfp8_weight_ "
            "during initialization, before parameter publication or CUDA graph capture."
        )
    if (
        src_bf16.dtype != torch.bfloat16
        or src_bf16.device != dst.device
        or not src_bf16.is_contiguous()
        or src_bf16.numel() != dst.numel()
    ):
        raise ValueError(
            "Grouped MXFP8 publication requires a contiguous BF16 source on the weight's "
            "device containing the complete parameter."
        )
    te_group_quantize_(src_bf16.view(-1, dst.shape[-1]), dst)


def copy_tensor_to_quantized_param(param: torch.Tensor, src: torch.Tensor) -> None:
    """Copy high-precision values into TE quantized parameter storage."""
    dst = _unwrap_parameter_data(param)

    if is_grouped_mxfp8tensor(dst):
        update_grouped_mxfp8_weight_(dst, src)
        return

    if is_grouped_tensor_with_quantized_storage(dst):
        if src.numel() != dst.numel():
            raise ValueError(
                "Grouped quantized parameter copy size mismatch: "
                f"src numel={src.numel()}, dst numel={dst.numel()}"
            )
        if not dst.all_same_shape():
            raise NotImplementedError(
                "Copying into grouped quantized parameters requires uniform member shapes."
            )

        # Grouped quantized tensors cannot use GroupedTensor.copy_ here because
        # the generic grouped path can rebuild member tensors through
        # split_into_quantized_tensors(), which is not graph safe. Update cached
        # member tensors in place instead.
        quantized_members = get_grouped_quantized_members(dst)
        src_members = src.view(dst.shape).unbind(dim=0)
        if len(src_members) != len(quantized_members):
            raise RuntimeError(
                "Grouped quantized parameter member count mismatch: "
                f"src members={len(src_members)}, dst members={len(quantized_members)}"
            )

        for src_member, dst_member in zip(src_members, quantized_members):
            # The member owns its in-place quantizer and allocated layouts. The parent's
            # quantizer can be reconfigured by forward (e.g. rowwise-only during eval).
            dst_member.quantize_(src_member)
        return

    # Plain TE quantized tensors override copy_ to requantize into their
    # backing storage.
    dst.copy_(src.view(dst.shape))


def copy_tensors_to_quantized_params(params: List[torch.Tensor], srcs: List[torch.Tensor]) -> None:
    """List form of :func:`copy_tensor_to_quantized_param`, for a whole bucket of params.

    Plain parameters call their quantizer directly, avoiding ``copy_`` tensor-subclass
    dispatch. Each grouped MXFP8 parent uses one in-place grouped cast. These updates also
    run inside the forward pass when all-gather reuses the gradient buffer.

    Args:
        params: quantized model params to write into.
        srcs: high-precision source values, one per param, in the same order.
    """
    if len(params) == 0:
        return

    srcs_to_cast = []
    dsts_to_cast = []
    quantizers = []
    for param, src in zip(params, srcs):
        dst = _unwrap_parameter_data(param)
        quantizer = (
            None
            if is_grouped_tensor_with_quantized_storage(dst)
            else getattr(dst, "_quantizer", None)
        )
        if quantizer is None:
            # Grouped storage uses its dedicated whole-weight dispatch. A missing
            # plain-tensor quantizer is also handled by the single-param path.
            copy_tensor_to_quantized_param(param, src)
            continue
        srcs_to_cast.append(src.view(dst.shape))
        dsts_to_cast.append(dst)
        quantizers.append(quantizer)

    # Equivalent to dst.copy_(src), but entered directly instead of via the aten::copy_ op,
    # QuantizedTensor.__torch_dispatch__ (type and usage checks) and dst.quantize_(src).
    for src, quantizer, dst in zip(srcs_to_cast, quantizers, dsts_to_cast):
        quantizer.update_quantized(src, dst)


def modify_grouped_tensor_rowwise_storage(tensor: torch.Tensor, new_storage: torch.Tensor) -> None:
    """Replace a high-precision Transformer Engine GroupedTensor's rowwise storage."""
    tensor = _unwrap_parameter_data(tensor)
    if not is_grouped_tensor(tensor):
        raise ValueError("modify_grouped_tensor_rowwise_storage expects a GroupedTensor.")
    if is_grouped_tensor_with_quantized_storage(tensor):
        raise ValueError(
            "modify_grouped_tensor_rowwise_storage only supports high-precision GroupedTensor "
            "storage. Quantized grouped storage also owns scale buffers."
        )

    old_rowwise_data = getattr(tensor, "rowwise_data", None)
    if old_rowwise_data is None:
        raise RuntimeError("GroupedTensor is missing rowwise_data.")

    new_storage = new_storage.view(-1)
    if old_rowwise_data.numel() != new_storage.numel():
        raise ValueError(
            "GroupedTensor backing storage size mismatch: "
            f"old numel={old_rowwise_data.numel()}, new numel={new_storage.numel()}"
        )
    if old_rowwise_data.dtype != new_storage.dtype:
        raise ValueError(
            "GroupedTensor backing storage dtype mismatch: "
            f"old dtype={old_rowwise_data.dtype}, new dtype={new_storage.dtype}"
        )

    new_storage.detach().copy_(old_rowwise_data)
    tensor.rowwise_data = new_storage
    tensor.columnwise_data = None
    tensor.quantized_tensors = None
    del old_rowwise_data


def dequantize_fp8_tensor(fp8_tensor: torch.Tensor) -> torch.Tensor:
    """Dequantize a fp8 tensor to a higher precision tensor."""
    if is_te_min_version("2.0"):
        return fp8_tensor.dequantize()
    else:
        return fp8_tensor.from_float8()


def _resolve_callable_from_python_import_path(dotted_path: str):
    """Resolve a Python import path like 'pkg.mod.func' to a callable.

    Raises ValueError with clear message on failure.
    """
    if not isinstance(dotted_path, str) or not dotted_path:
        raise ValueError(
            "fp8_quantizer_factory must be a non-empty string with format 'pkg.mod.func'."
        )

    parts = dotted_path.rsplit(".", 1)
    if len(parts) == 1:
        raise ValueError(f"Invalid fp8_quantizer_factory '{dotted_path}'. Expected 'pkg.mod.func'.")
    module_path, attr = parts[0], parts[1]

    try:
        mod = importlib.import_module(module_path)
    except Exception as exc:
        raise ValueError(
            f"Failed to import module '{module_path}' for fp8_quantizer_factory: {exc}"
        ) from exc

    fn = getattr(mod, attr, None)
    if fn is None:
        raise ValueError(
            f"Attribute '{attr}' not found in module '{module_path}' for fp8_quantizer_factory."
        )
    if not callable(fn):
        raise ValueError(
            f"Resolved attribute '{module_path}.{attr}' is not callable for fp8_quantizer_factory."
        )
    return fn


def _get_custom_recipe(quantizer_factory_python_path: str) -> Union[Fp8Recipe, Fp4Recipe]:
    quantizer_factory = _resolve_callable_from_python_import_path(quantizer_factory_python_path)
    try:
        custom_recipe = transformer_engine.common.recipe.CustomRecipe(qfactory=quantizer_factory)
    except AttributeError:
        raise ValueError("""CustomRecipe recipe is not available in this version of 
            Transformer Engine. Please make sure you are using TE version 
            >= 2.9.0.dev0.""")
    return custom_recipe


def get_fp8_align_size(fp8_recipe: Fp8Recipe) -> int:
    """Get the alignment size required for fp8 GEMM."""
    if fp8_recipe == Fp8Recipe.mxfp8:
        return 32
    else:
        return 16


def is_column_parallel_linear(module):
    """Returns whether the given module is a ColumnParallelLinear layer."""
    if HAVE_TE and (
        isinstance(module, TEColumnParallelLinear)
        or isinstance(module, TELayerNormColumnParallelLinear)
    ):
        return True
    elif isinstance(module, ColumnParallelLinear):
        return True
    return False


def is_row_parallel_linear(module):
    """Returns whether the given module is a RowParallelLinear layer."""
    if HAVE_TE and isinstance(module, TERowParallelLinear):
        return True
    elif isinstance(module, RowParallelLinear):
        return True
    return False


"""
The code below abstracts the functionalities needed for implementing "--fp8-param-gather" into
several functions. It provides different implementations for each function based on different
versions of TE, ensuring compatibility across various TE versions.

Currently, there are three functions:
    - modify_underlying_storage
        This function is used in DDP to place all parameters into a contiguous buffer. For
        non-fp8 tensors, replacing their data is simple, just using code like
        "tensor.data = new_data". However, for fp8 tensors, their raw data is not stored in the
        ".data" attribute, and it varies with different TE versions and different recipes. This
        function provides a unified interface to replace the underlying storage of a fp8 tensor.
    - quantize_param_shard
        This function is used in dist-opt to cast fp32 main params to fp8 params. For non-fp8
        params, this casting is as simple as "bf16_params.copy_(fp32_main_params)"; but for fp8
        params, the casting logic varies with different TE versions and different recipes. This
        function provides a unified interface to cast fp32 main params to fp8 params, and also
        updates the necessary attributes (like amax, scale, scale_inv or transpose cache) of the
        fp8 model params.
    - correct_amax_history_if_needed
        This function is used to correct the amax history of fp8 tensors. In TE1.x, some inplace
        copy operations will write unwanted values to the amax_history of fp8 tensors. This function
        corrects the amax_history back. For TE2.x, it's an empty function.
        Only useful for delayed scaling.
"""
if HAVE_TE and is_te_min_version("2.2"):
    # Supported TE versions: 2.2+
    from transformer_engine.pytorch.tensor import QuantizedTensor

    def _modify_underlying_storage_impl(
        fp8_tensor: QuantizedTensor, new_raw_data: torch.Tensor
    ) -> None:
        from transformer_engine.pytorch.tensor.utils import replace_raw_data

        replace_raw_data(fp8_tensor, new_raw_data)

    def _quantize_param_shard_impl(
        model_params: List[QuantizedTensor],
        main_params: List[torch.Tensor],
        start_offsets: List[int],
        data_parallel_group: torch.distributed.ProcessGroup,
        fsdp_shard_model_params: Optional[List[torch.Tensor]] = None,
    ) -> None:
        if len(model_params) == 0:
            return

        from transformer_engine.pytorch.tensor.utils import cast_master_weights_to_fp8

        args = [model_params, main_params, start_offsets, data_parallel_group]
        if fsdp_shard_model_params is not None:
            if not HAVE_PACKAGING:
                raise ImportError(
                    "packaging not found, please install it with `pip install packaging`"
                )
            if get_te_version() == PkgVersion("2.3.0.dev0+5fdd7bb") or is_te_min_version("2.3.0"):
                args.append(fsdp_shard_model_params)
            else:
                raise NotImplementedError(
                    f"FSDP with --fp8-param-gather is not supported in TE v{get_te_version()}"
                )

        # For newer TE versions (i.e., have post_all_gather_processing function), we keep the
        # columnwise data and manually call post_all_gather_processing after all-gather, this
        # makes fp8 params compatible with CUDA graph.
        kwargs = {}
        if te_post_all_gather_processing is not None:
            kwargs["manual_post_all_gather_processing"] = True

        cast_master_weights_to_fp8(*args, **kwargs)

    def _correct_amax_history_if_needed_impl(model: List[torch.nn.Module]) -> None:
        pass

elif HAVE_TE and is_te_min_version("2.0"):
    # Supported TE versions: 2.0
    from transformer_engine.pytorch.tensor import QuantizedTensor
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor

    def _modify_underlying_storage_impl(
        fp8_tensor: QuantizedTensor, new_raw_data: torch.Tensor
    ) -> None:
        old_raw_data = fp8_tensor._data
        assert old_raw_data.dtype == new_raw_data.dtype
        new_raw_data.detach().copy_(old_raw_data)
        fp8_tensor._data = new_raw_data
        del old_raw_data

    def _quantize_param_shard_impl(
        model_params: List[QuantizedTensor],
        main_params: List[torch.Tensor],
        start_offsets: List[int],
        data_parallel_group: torch.distributed.ProcessGroup,
        fsdp_shard_model_params: Optional[List[torch.Tensor]] = None,
    ) -> None:
        # Avoid circular import
        from megatron.core.optimizer.optimizer import _multi_tensor_copy_this_to_that

        if len(model_params) == 0:
            return

        if fsdp_shard_model_params is None:
            fsdp_shard_model_params = [None] * len(model_params)

        for model_param, main_param, start_offset, fsdp_shard_model_param in zip(
            model_params, main_params, start_offsets, fsdp_shard_model_params
        ):
            if main_param is None:
                continue

            if fsdp_shard_model_param is not None:
                shard_model_param = fsdp_shard_model_param
            else:
                shard_model_param = model_param._data.view(-1)[
                    start_offset : start_offset + main_param.numel()
                ]

            quantizer = model_param._quantizer
            # When not using --fp8-param-gather, the main_param (fp32) is first cast to bf16/fp16,
            # and then cast to fp8 during forward.
            # Although it's not necessary when --fp8-param-gather is enabled, we still keep this
            # logic to keep numerical consistency. So here cast the main_param to model_param.dtype.
            main_param = main_param.to(model_param.dtype)
            out = Float8Tensor(
                shape=main_param.size(),
                dtype=model_param.dtype,
                requires_grad=False,
                data=shard_model_param,
                fp8_scale_inv=model_param._scale_inv,
                fp8_dtype=model_param._fp8_dtype,
                quantizer=quantizer,
            )
            quantizer.update_quantized(main_param, out)

        amaxes = []
        scales = []
        scale_invs = []
        for model_param in model_params:
            quantizer = model_param._quantizer
            amaxes.append(quantizer.amax.view(1))
            scales.append(quantizer.scale.view(1))
            scale_invs.append(model_param._scale_inv.view(1))
            model_param._reset_caches()

        dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device="cuda")

        # Update scaling factors.
        packed_scales = torch.empty(len(scales), dtype=torch.float32, device=scales[0].device)
        packed_scale_views = [packed_scales[i].view(1) for i in range(len(scales))]
        _multi_tensor_copy_this_to_that(scales, packed_scale_views, dummy_overflow_buf)
        torch.reciprocal(packed_scales, out=packed_scales)
        _multi_tensor_copy_this_to_that(packed_scale_views, scale_invs, dummy_overflow_buf)

        # Reduce amaxes.
        # Note: Assume each param has a separate amax.
        packed_amaxes = torch.empty(len(amaxes), dtype=torch.float32, device=amaxes[0].device)
        packed_amax_views = [packed_amaxes[i].view(1) for i in range(len(amaxes))]
        _multi_tensor_copy_this_to_that(amaxes, packed_amax_views, dummy_overflow_buf)
        torch.distributed.all_reduce(
            packed_amaxes, op=torch.distributed.ReduceOp.MAX, group=data_parallel_group
        )
        _multi_tensor_copy_this_to_that(packed_amax_views, amaxes, dummy_overflow_buf)

    def _correct_amax_history_if_needed_impl(model: List[torch.nn.Module]) -> None:
        pass

elif HAVE_TE and is_te_min_version("1.0"):
    # Supported TE versions: 1.0 - 1.14
    from transformer_engine.pytorch.cpp_extensions import cast_to_fp8
    from transformer_engine.pytorch.float8_tensor import Float8Tensor

    def _modify_underlying_storage_impl(tensor: Float8Tensor, new_raw_data: torch.Tensor) -> None:
        old_raw_data = tensor._data
        assert old_raw_data.dtype == new_raw_data.dtype
        new_raw_data.detach().copy_(old_raw_data)
        tensor._data = new_raw_data
        del old_raw_data

    def _quantize_param_shard_impl(
        model_params: List[Float8Tensor],
        main_params: List[torch.Tensor],
        start_offsets: List[int],
        data_parallel_group: torch.distributed.ProcessGroup,
        fsdp_shard_model_params: Optional[List[torch.Tensor]] = None,
    ) -> None:
        # Avoid circular import
        from megatron.core.optimizer.optimizer import _multi_tensor_copy_this_to_that

        if len(model_params) == 0:
            return

        if fsdp_shard_model_params is None:
            fsdp_shard_model_params = [None] * len(model_params)

        for model_param, main_param, start_offset, fsdp_shard_model_param in zip(
            model_params, main_params, start_offsets, fsdp_shard_model_params
        ):
            if main_param is None:
                continue

            if fsdp_shard_model_param is not None:
                shard_model_param = fsdp_shard_model_param
            else:
                shard_model_param = model_param._data.view(-1)[
                    start_offset : start_offset + main_param.numel()
                ]

            # When not using --fp8-param-gather, the main_param (fp32) is first cast to bf16/fp16,
            # and then cast to fp8 during forward.
            # Although it's not necessary when --fp8-param-gather is enabled, we still keep this
            # logic to keep numerical consistency. So here cast the main_param to model_param.dtype.
            main_param = main_param.to(model_param.dtype)
            cast_to_fp8(
                main_param.view(1, -1),
                model_param._fp8_meta["scaling_fwd"],
                model_param._fp8_meta_index,
                model_param._fp8_dtype,
                out=shard_model_param.view(1, -1),
            )

        amaxes = []
        scales = []
        scale_invs = []
        for model_param in model_params:
            fp8_meta = model_param._fp8_meta["scaling_fwd"]
            fp8_meta_index = model_param._fp8_meta_index
            amaxes.append(fp8_meta.amax_history[0][fp8_meta_index].view(1))
            scales.append(fp8_meta.scale[fp8_meta_index].view(1))
            scale_invs.append(model_param._scale_inv.view(1))
            model_param._reset_caches()

        dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device="cuda")

        # Update scaling factors.
        packed_scales = torch.empty(len(scales), dtype=torch.float32, device=scales[0].device)
        packed_scale_views = [packed_scales[i].view(1) for i in range(len(scales))]
        _multi_tensor_copy_this_to_that(scales, packed_scale_views, dummy_overflow_buf)
        torch.reciprocal(packed_scales, out=packed_scales)
        _multi_tensor_copy_this_to_that(packed_scale_views, scale_invs, dummy_overflow_buf)

        # Reduce amaxes.
        # Note: Assume each param has a separate amax.
        packed_amaxes = torch.empty(len(amaxes), dtype=torch.float32, device=amaxes[0].device)
        packed_amax_views = [packed_amaxes[i].view(1) for i in range(len(amaxes))]
        _multi_tensor_copy_this_to_that(amaxes, packed_amax_views, dummy_overflow_buf)
        torch.distributed.all_reduce(
            packed_amaxes, op=torch.distributed.ReduceOp.MAX, group=data_parallel_group
        )
        _multi_tensor_copy_this_to_that(packed_amax_views, amaxes, dummy_overflow_buf)

    def _correct_amax_history_if_needed_impl(model: List[torch.nn.Module]) -> None:
        for model_module in model:
            for param in model_module.parameters():
                if is_float8tensor(param) and param._fp8_meta is not None:
                    fp8_meta = param._fp8_meta["scaling_fwd"]
                    fp8_meta_index = param._fp8_meta_index
                    if hasattr(param, "get_high_precision_init_val"):
                        fp8_meta.amax_history[0][fp8_meta_index].copy_(
                            param.get_high_precision_init_val().abs().max()
                        )
                    else:
                        fp8_meta.amax_history[0][fp8_meta_index] = 0

else:
    # Fallback impl if TE version is invalid or TE is not installed.
    def _modify_underlying_storage_impl(*args, **kwargs):
        raise RuntimeError("Invalid Transformer Engine version for FP8 distributed optimizer")

    def _quantize_param_shard_impl(model_params, *args, **kwargs):
        if len(model_params) == 0:
            return
        else:
            # If TE is not installed, there shouldn't be any fp8 params.
            raise RuntimeError("Invalid Transformer Engine version for FP8 distributed optimizer")

    def _correct_amax_history_if_needed_impl(*args, **kwargs):
        # If TE is not installed, we are definitely not using fp8 for training, so no correction
        # is needed.
        pass


# Interface Function
def modify_underlying_storage(tensor: torch.Tensor, new_raw_data: torch.Tensor):
    """Replace the underlying raw data of a tensor with new data."""
    _modify_underlying_storage_impl(tensor, new_raw_data)


# Interface Function
def quantize_param_shard(
    model_params, main_params, start_offsets, data_parallel_group, fsdp_shard_model_params=None
):
    """Cast shard fp32 main params to fp8 model params."""
    _quantize_param_shard_impl(
        model_params, main_params, start_offsets, data_parallel_group, fsdp_shard_model_params
    )


# Interface Function
def correct_amax_history_if_needed(model: List[torch.nn.Module]):
    """Correct the amax history of fp8 tensors when it's necessary (i.e., in TE1.x)."""
    _correct_amax_history_if_needed_impl(model)


def post_all_gather_processing(model_params):
    """
    Post-processing after all-gather for weights in distributed optimizer.
    - tensorwise: may need to create a transposed view to match backend GEMM.
    - blockwise: create column-wise storage.
    """
    if not isinstance(model_params, list):
        model_params = [model_params]

    expanded_model_params = []
    for param in model_params:
        if is_grouped_tensor_with_quantized_storage(param):
            expanded_model_params.extend(get_grouped_quantized_members(param))
        else:
            expanded_model_params.append(param)

    if te_post_all_gather_processing is not None:
        te_post_all_gather_processing(expanded_model_params)
    else:
        # If the TE version is old and does not have post_all_gather_processing function, this is
        # a no-op, and the transpose/columnwise data will be created in the next forward pass.
        pass


def is_first_last_bf16_layer(config: TransformerConfig, layer_no: int):
    """Check if the layer is in bf16."""
    num_bf16_layers_at_start = (
        config.num_layers_at_start_in_bf16 if config.first_last_layers_bf16 else 0
    )
    num_bf16_layers_at_end = (
        config.num_layers_at_end_in_bf16 if config.first_last_layers_bf16 else 0
    )
    # Since layer_no is a global layer index, additional checks on whether
    # we are in the first or last pipeline-parallel rank are not needed.
    is_first_layer = layer_no < num_bf16_layers_at_start
    is_last_layer = layer_no >= config.num_layers - num_bf16_layers_at_end

    if layer_no >= 0 and config.first_last_layers_bf16 and (is_first_layer or is_last_layer):
        return True
    else:
        return False


def is_mxfp8_output_proj_active(config) -> bool:
    """Return True when the LM-head output projection should run under MXFP8.

    Active when ``fp8_output_proj=True`` and Transformer Engine is installed, with either
    ``fp8=True`` and ``fp8_recipe='mxfp8'``, or an FP4 model (``fp4`` set), whose LM head then
    runs under its own MXFP8 autocast.
    """
    if not HAVE_TE:
        return False
    if not getattr(config, "fp8_output_proj", False):
        return False
    if getattr(config, "fp4", None):
        return True
    if not getattr(config, "fp8", False):
        return False

    fp8_recipe = getattr(config, "fp8_recipe", None)
    recipe_value = getattr(fp8_recipe, "value", fp8_recipe)
    return str(recipe_value).lower() == "mxfp8" or str(fp8_recipe).lower().endswith(".mxfp8")


if HAVE_TE:
    from megatron.core import parallel_state
    from megatron.core.extensions.transformer_engine import TEDelayedScaling

    def get_fp8_recipe(config: TransformerConfig):
        """Return fp8 recipe.

        Arguments:
            config (TransformerConfig): Configuration object.

        Returns:
            FP8 recipe.
        """
        if config.fp8 == "e4m3":
            fp8_format = transformer_engine.common.recipe.Format.E4M3
        elif config.fp8 == "hybrid":
            fp8_format = transformer_engine.common.recipe.Format.HYBRID
        else:
            raise ValueError("E4M3 and HYBRID are the only supported FP8 formats.")

        # Select fp8 recipe (TE version >= 2.1.0).
        fp8_recipe = None
        if is_te_min_version("2.1.0"):
            if config.fp8_recipe == Fp8Recipe.delayed:
                fp8_recipe = TEDelayedScaling(
                    config=config,
                    fp8_format=fp8_format,
                    override_linear_precision=(False, False, not config.fp8_wgrad),
                )
            elif config.fp8_recipe == Fp8Recipe.tensorwise and is_te_min_version("2.2.0.dev0"):
                fp8_recipe = transformer_engine.common.recipe.Float8CurrentScaling(
                    fp8_format=fp8_format, fp8_dpa=config.fp8_dot_product_attention
                )
            elif config.fp8_recipe == Fp8Recipe.blockwise and is_te_min_version("2.3.0.dev0"):
                fp8_recipe = transformer_engine.common.recipe.Float8BlockScaling(
                    fp8_format=fp8_format
                )
            elif config.fp8_recipe == Fp8Recipe.mxfp8:
                fp8_recipe = transformer_engine.common.recipe.MXFP8BlockScaling(
                    fp8_format=fp8_format, fp8_dpa=config.fp8_dot_product_attention
                )
            elif config.fp8_recipe == Fp8Recipe.custom:
                assert config.fp8_quantizer_factory is not None
                fp8_recipe = _get_custom_recipe(config.fp8_quantizer_factory)
            else:
                raise ValueError(
                    "Float8CurrentScaling, MXFP8BlockScaling, Float8BlockwiseScaling and "
                    "DelayedScaling are the only supported FP8 recipes. Please also make sure "
                    "you are using a compatible TE version."
                )
        else:
            # Assert that the user is using delayed scaling.
            assert config.fp8_recipe == Fp8Recipe.delayed, (
                "Please make sure to use TransformerEngine version >= 2.2.0.dev0 for "
                "Float8CurrentScaling, >= 2.1.0 for MXFP8BlockScaling, and >= 2.3.0.dev0 for "
                "Float8BlockScaling."
            )
            fp8_recipe = TEDelayedScaling(
                config=config,
                fp8_format=fp8_format,
                override_linear_precision=(False, False, not config.fp8_wgrad),
            )

        # Set recipe attrs
        if fp8_recipe is not None and config.fp8_recipe_attrs is not None:
            for key, val in config.fp8_recipe_attrs.items():
                setattr(fp8_recipe, key, val)

        return fp8_recipe

    def get_fp8_recipe_for_a2a(a2a_dtype: str):
        """Return the fp8 recipe for quantizing an MoE dispatch/combine (a2a) payload over
        the wire, or None for a high-precision wire.

        Dedicated helper rather than get_fp8_recipe: the wire payload is E4M3
        activations/activation-grads in both directions, independent of the compute recipe
        (whose format selection and compute-only knobs like fp8_dpa do not apply to a
        communication payload).

        Arguments:
            a2a_dtype (str): Wire dtype, 'bf16' (returns None), 'mxfp8' or 'nvfp4'.
        """
        if a2a_dtype == 'bf16':
            return None
        if a2a_dtype == 'mxfp8':
            return transformer_engine.common.recipe.MXFP8BlockScaling(
                fp8_format=transformer_engine.common.recipe.Format.E4M3
            )
        if a2a_dtype == 'nvfp4':
            return transformer_engine.common.recipe.NVFP4BlockScaling()
        raise ValueError(f"Unsupported a2a wire dtype: {a2a_dtype!r}.")

    def get_fp8_context(config: TransformerConfig, layer_no: int = -1, is_init: bool = False):
        """Return fp8 context manager.

        Arguments:
            config (TransformerConfig): Configuration object.
            layer_no (int): *Global* layer index (including layers on other
                pipeline-parallel ranks).
            is_init (bool): Whether the context is fp8_model_init (True) or fp8_autocast (False).

        Returns:
            FP8 context.
            If layer_no < 0, we return a fp8 context for all layers regardless of layer_no.
            We return nullcontext() when: a) not using fp8 to train, b) layer_no is a layer
            that needs to be trained in bf16.
        """

        need_fp8_context = config.fp8 if not is_init else config.fp8_param

        if not need_fp8_context or is_first_last_bf16_layer(config, layer_no):
            # bf16 training or bf16 layer in fp8 training
            fp8_context = nullcontext()
        else:
            # fp8 training and this layer_no is in fp8
            fp8_recipe = get_fp8_recipe(config)

            fp8_group = None
            if parallel_state.model_parallel_is_initialized():
                fp8_group = parallel_state.get_amax_reduction_group(
                    with_context_parallel=True, tp_only_amax_red=config.tp_only_amax_red
                )

            if not is_init:
                fp8_context = transformer_engine.pytorch.fp8_autocast(
                    enabled=True, fp8_recipe=fp8_recipe, fp8_group=fp8_group
                )
            else:
                import inspect

                context_args = {"enabled": True}
                # Check if fp8_model_init supports setting recipe
                if "recipe" in (
                    inspect.signature(transformer_engine.pytorch.fp8_model_init).parameters
                ):
                    context_args["recipe"] = fp8_recipe
                # Check if fp8_model_init supports preserve_high_precision_init_val
                if "preserve_high_precision_init_val" in (
                    inspect.signature(transformer_engine.pytorch.fp8_model_init).parameters
                ):
                    context_args["preserve_high_precision_init_val"] = torch.is_grad_enabled()
                fp8_context = transformer_engine.pytorch.fp8_model_init(**context_args)

            # First / last layer in bf16 isn't supported with delayed scaling since it
            # requires entering/exiting fp8 context per layer, causing incorrect amax
            # reduction behavior.
            assert not (
                config.first_last_layers_bf16 and isinstance(fp8_recipe, TEDelayedScaling)
            ), "Delayed scaling does not support first / last layer in BF16."

        return fp8_context

    def get_fp8_disabled_context(config: TransformerConfig, is_init: bool = False):
        """Return a context manager that disables TE quantization.

        Use this around submodule construction or execution that must stay in a higher
        precision while its enclosing module uses an FP8 or FP4 context.

        Args:
            config: Transformer configuration that controls quantization.
            is_init: Whether to disable the parameter-initialization context instead of
                the forward autocast context.

        Returns:
            A disabled TE quantization context when quantization is active, otherwise a
            no-op context.
        """
        if is_init:
            if not (config.fp8_param or config.fp4_param):
                return nullcontext()
            return transformer_engine.pytorch.fp8_model_init(enabled=False)
        if not (config.fp8 or config.fp4):
            return nullcontext()
        return transformer_engine.pytorch.fp8_autocast(enabled=False)

else:

    def get_fp8_recipe(config: TransformerConfig):
        """Returns None since TE is not available."""
        return None

    def get_fp8_recipe_for_a2a(a2a_dtype: str):
        """Raises for a quantized wire dtype since TE is not available."""
        if a2a_dtype == 'bf16':
            return None
        raise RuntimeError(
            f"a2a wire dtype {a2a_dtype!r} requires TransformerEngine, which is not available."
        )

    def get_fp8_context(config: TransformerConfig, layer_no: int = -1, is_init: bool = False):
        """Returns dummy fp8 context manager since TE is not available."""
        return nullcontext()

    def get_fp8_disabled_context(config: TransformerConfig, is_init: bool = False):
        """Return a no-op context manager since TE is not available."""
        return nullcontext()


if HAVE_TE:
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    # Modules that have been wrapped for inference for fp8
    _fp8_inference_wrapped_modules = weakref.WeakSet()

    def _wrap_te_linear_for_padding(module: torch.nn.Module):
        """Wrap a TE linear module to automatically pad sequences for FP8 inference.

        Modifies the module's forward method to:
        1. Pad input sequences to FP8 alignment requirements
        2. Run the original forward pass
        3. Unpad outputs to original sequence length

        Args:
            module: A Transformer Engine linear layer (TELinear, TEColumnParallelLinear, etc.)
        """
        if module in _fp8_inference_wrapped_modules:
            return
        _pad_func = Fp8Padding(1)
        _unpad_func = Fp8Unpadding(1)

        # Ordered TP reductions must see the unpadded local GEMM output.
        wrap_te_forward = type(module).forward is TELinear.forward
        original_forward = module._te_forward if wrap_te_forward else module.forward

        @wraps(original_forward)
        def padded_forward(input_tensor, *args, **kwargs):
            is_context_quantized = FP8GlobalStateManager.is_fp8_enabled()
            if hasattr(module, "will_execute_quantized"):
                module_uses_quant = module.will_execute_quantized(is_context_quantized)
            else:
                module_uses_quant = is_context_quantized
            # Only do padding for fp8 if we are in fp8 or fp4 context
            if not module_uses_quant:
                return original_forward(input_tensor, *args, **kwargs)

            # With sequence parallelism we need to all-gather before padding
            # and reduce-scatter after unpadding
            if is_sequence_parallel := getattr(module, "sequence_parallel", False):
                if is_column_parallel_linear(module):
                    input_tensor = gather_from_sequence_parallel_region(
                        input_tensor, group=module.tp_group
                    )

                # Disable sequence parallelism on the module because we are handling the
                # all-gather and reduce-scatter externally
                module.sequence_parallel = False

            seq_len, batch_size, hidden_size = input_tensor.shape
            # Reshape to (S, B*H) to pad sequence dimension
            input_2d = input_tensor.reshape(seq_len, -1)
            # Pad the sequence dimension
            padded_input_2d, _ = _pad_func(input_2d, [seq_len])
            padded_seq_len = padded_input_2d.shape[0]

            # Reshape back to (padded_S, B, H)
            padded_input_3d = padded_input_2d.view(padded_seq_len, batch_size, hidden_size)
            output = original_forward(padded_input_3d, *args, **kwargs)

            # Handle output
            if isinstance(output, tuple):
                output_tensor = output[0]
                other_outputs = output[1:]
            else:
                output_tensor = output
                other_outputs = ()

            # Unpad output - reshape to 2D, unpad, reshape back
            _, _, output_hidden_size = output_tensor.shape
            output_2d = output_tensor.reshape(padded_seq_len, -1)
            unpadded_output_2d = _unpad_func(output_2d, [seq_len])
            unpadded_output = unpadded_output_2d.reshape(seq_len, batch_size, output_hidden_size)

            if is_sequence_parallel:
                # Reduce-scatter after unpadding
                if is_row_parallel_linear(module):
                    unpadded_output = reduce_scatter_to_sequence_parallel_region(
                        unpadded_output,
                        group=module.tp_group,
                        ordered=use_ordered_tp_reduce(module.tp_group, unpadded_output.dtype),
                    )

                # Reset sequence parallelism flag on the module
                module.sequence_parallel = True

            if other_outputs:
                return (unpadded_output,) + other_outputs
            else:
                return unpadded_output

        if wrap_te_forward:
            module._te_forward = padded_forward
        else:
            module.forward = padded_forward
        _fp8_inference_wrapped_modules.add(module)

    def is_wrapped_for_fp8_inference(module: torch.nn.Module) -> bool:
        """Whether prepare_model_for_fp8_inference padded this module's sequence dim (dim 0)."""
        return module in _fp8_inference_wrapped_modules

    def prepare_model_for_fp8_inference(model):
        """Prepare a model for FP8 inference by wrapping TE linear layers with padding support.

        FP8 TE Gemms have specific shape requirements. This function wraps all Transformer
        Engine linear layers in the model to automatically pad/unpad sequences during inference.

        Args:
            model (model (GPTModel): Model containing TE linear layers.

        Returns:
            GPTModel: The same model with wrapped linear layers (modified in-place).

        """
        assert Fp8Padding and Fp8Unpadding, "TE version does not have FP8 padding functions"
        # Find and wrap all TE linear layers
        for module in model.modules():
            if isinstance(module, TE_LINEAR_TYPES):
                _wrap_te_linear_for_padding(module)

        return model

else:

    def is_wrapped_for_fp8_inference(module: torch.nn.Module) -> bool:
        """Without TE no module is wrapped for FP8 inference."""
        return False

    def prepare_model_for_fp8_inference(model):
        """If trys using prepare_model_for_fp8_inference without TE we error"""
        raise RuntimeError(
            "prepare_model_for_fp8_inference requires Transformer Engine to be installed. "
            "Please install transformer-engine to use FP8 inference."
        )
