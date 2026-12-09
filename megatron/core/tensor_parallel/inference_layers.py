# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import dataclasses
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Optional, Tuple, Union

import torch
import torch.distributed as dist

from megatron.core.enums import Fp8Recipe
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TELayerNormColumnParallelLinear,
    TELinear,
    TEQuantizationParams,
    TERowParallelLinear,
)
from megatron.core.inference.communication.torch_symm_triton import (
    are_tensors_nvls_eligible,
    fused_multimem_rs_add_norm_ag,
    multimem_all_gather,
    multimem_reduce_scatter,
)
from megatron.core.inference.quantization.mxfp8_quantize import MXFP8_BLOCK_SIZE
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.inference.quantization.utils import MCORE_MXFP8_DEFERRED_ATTR, mm_mxfp8
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.ops.collectives.ordered_reduce import (
    ordered_reduce_scatter_shards,
    symm_ordered_reduce_scatter,
    symm_ordered_reduce_scatter_shards,
    use_ordered_tp_reduce,
)
from megatron.core.ops.linear.ordered import row_parallel_shard_partials
from megatron.core.process_groups_config import ProcessGroupCollection, resolve_gtp_remat_group
from megatron.core.quantization.utils import get_quant_config_or_none
from megatron.core.tensor_parallel.mappings import (
    gather_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    get_batch_invariant_backend,
    is_batch_invariant_mode_enabled,
    rmsnorm_batch_invariant,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import get_tensor_model_parallel_group_if_none

try:
    import transformer_engine.pytorch.cpp_extensions as tex
    from transformer_engine.pytorch.constants import TE_DType
    from transformer_engine.pytorch.distributed import (
        gather_along_first_dim,
        reduce_scatter_along_first_dim,
    )
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager, fp8_model_init

    HAVE_TE = True
except ImportError:
    HAVE_TE = False


def _te_rms_norm_kernel(x: torch.Tensor, weight: torch.Tensor, eps: float):
    # Use the same RMSNorm kernel as the training recompute.
    if is_batch_invariant_mode_enabled() and get_batch_invariant_backend() != "te_native":
        # te_native keeps the native TE RMSNorm: the 64-multiple alignment
        # discipline holds its M%32 reduction bit-class constant, so kernel
        # substitution is unnecessary (and native is faster).
        return rmsnorm_batch_invariant(x, weight, eps).to(x.dtype)
    x_shape = x.shape
    x = x.view(-1, x.size(-1))
    out, _, _ = tex.rmsnorm_fwd(
        x, weight, eps, None, None, TE_DType[x.dtype], 16, False  # sm-margin  # zero centered gamma
    )
    out = out.view(*x_shape[:-1], -1)
    return out.to(x.dtype)


# Set while an inference linear whose weight TE cannot store in MXFP8 runs its TE constructor;
# see _DeferredMXFP8StorageMixin.
_BUILD_WEIGHT_IN_HIGH_PRECISION: ContextVar[bool] = ContextVar(
    "inference_linear_build_weight_in_high_precision", default=False
)


def _stores_mxfp8_params(config: TransformerConfig, name: Optional[str]) -> bool:
    """Return whether TE would store a linear's parameters in MXFP8 under the current context.

    Resolves the module's storage policy the way the TE wrapper's constructor does
    (``_get_fp8_model_init_for_quant_params``): a per-module precision recipe that sets a
    storage option overrides the enclosing model-init context, which otherwise decides.
    Only called with an MXFP8 recipe, so an enclosing context that stores quantized
    parameters stores MXFP8 (``get_fp8_context(config, is_init=True)``).
    """
    enclosing = FP8GlobalStateManager.with_fp8_parameters()
    quant_config = get_quant_config_or_none(name, config.quant_recipe)
    if quant_config is None:
        return enclosing
    qparams = TEQuantizationParams.parse_from_config(quant_config, model_config=config)
    recipe = qparams.training_recipe
    if not torch.is_grad_enabled() and qparams.evaluation_recipe is not None:
        recipe = qparams.evaluation_recipe
    if recipe.inherit_model_init_context:
        return enclosing
    if recipe.fp8_quantization_recipe != Fp8Recipe.mxfp8 or not recipe.fp8_param:
        return False
    return enclosing or not recipe.param_storage_follows_model_init


def _resolve_unaligned_mxfp8_storage(
    config: TransformerConfig,
    name: Optional[str],
    input_size: int,
    output_size: int,
    parallel_mode: Optional[str],
    tp_group: Optional[torch.distributed.ProcessGroup],
    is_expert: bool,
) -> Tuple[bool, bool]:
    """Decide how to build a linear whose local weight TE may not be able to store in MXFP8.

    TE MXFP8 parameter storage needs both local weight dimensions to be multiples of the
    MXFP8 block (32). A tensor-parallel shard of a fused projection need not be: an SSM
    in_proj of 18528 rows gives 4632 rows per rank at TP4 and 2316 at TP8. If the module's
    storage policy (global or per-module) selects MXFP8 for such a weight, it is built in high
    precision instead and, when MCore MXFP8 can hold it, marked so that
    ``quantize_model_to_mxfp8`` quantizes it to MCore MXFP8 storage (row-padded for the GEMM)
    after the checkpoint loads. MCore MXFP8 only blocks the input dimension, so that one must
    still be a multiple of 32.

    Args:
        config: The module's config.
        name: The module's name, used to match the per-module precision recipe.
        input_size: Global input size of the linear.
        output_size: Global output size of the linear.
        parallel_mode: "column" or "row" when the weight is tensor-parallel sharded.
        tp_group: Tensor-parallel group, or None for the default group.
        is_expert: Whether the linear belongs to an expert.

    Returns:
        Whether to build the weight in high precision, and whether to mark it for MCore
        MXFP8 quantization at load time.
    """
    # Not gated on config.fp8: a block kept out of FP8 (keep_mtp_in_bf16 clears it on a copy
    # of the config) still stores MXFP8 parameters where a per-module recipe sets fp8_param.
    if not (HAVE_TE and config.fp8_recipe == Fp8Recipe.mxfp8):
        return False, False
    out_features, in_features = output_size, input_size
    if parallel_mode in ("column", "row"):
        tp_size = dist.get_world_size(
            get_tensor_model_parallel_group_if_none(tp_group, is_expert=is_expert)
        )
        if parallel_mode == "column":
            out_features //= tp_size
        else:
            in_features //= tp_size
    if out_features % MXFP8_BLOCK_SIZE == 0 and in_features % MXFP8_BLOCK_SIZE == 0:
        return False, False
    if not _stores_mxfp8_params(config, name):
        return False, False
    return True, in_features % MXFP8_BLOCK_SIZE == 0


def _with_inherited_param_storage(qparams: TEQuantizationParams) -> TEQuantizationParams:
    """Copy precision params whose recipes take parameter storage from the model-init context."""

    def inherit(recipe):
        if recipe is None:
            return None
        return dataclasses.replace(
            recipe,
            inherit_model_init_context=True,
            fp8_param=False,
            fp4_param=False,
            param_storage_follows_model_init=False,
        )

    return TEQuantizationParams(
        training_recipe=inherit(qparams.training_recipe),
        evaluation_recipe=inherit(qparams.evaluation_recipe),
    )


class _DeferredMXFP8StorageMixin:
    """Builds an inference linear in high precision when TE cannot store its weight in MXFP8.

    The TE wrapper's constructor enters the per-module recipe's own model-init context, which
    would re-enable MXFP8 storage under an enclosing disabled context. While such a weight is
    built, ``finish_init`` therefore has the module's recipe inherit parameter storage from
    the enclosing context; the recipe the wrapper parsed is restored after construction.
    """

    def finish_init(self, quantization_config):
        """Parse the per-module precision recipe; see the class docstring."""
        super().finish_init(quantization_config)
        if _BUILD_WEIGHT_IN_HIGH_PRECISION.get() and self.te_quant_params is not None:
            self._policy_te_quant_params = self.te_quant_params
            self.te_quant_params = _with_inherited_param_storage(self.te_quant_params)

    @contextmanager
    def _mxfp8_storage_policy(
        self,
        config: TransformerConfig,
        name: Optional[str],
        input_size: int,
        output_size: int,
        parallel_mode: Optional[str],
        tp_group: Optional[torch.distributed.ProcessGroup],
        is_expert: bool,
    ):
        """Context for the TE constructor; see ``_resolve_unaligned_mxfp8_storage``."""
        high_precision, defer = _resolve_unaligned_mxfp8_storage(
            config, name, input_size, output_size, parallel_mode, tp_group, is_expert
        )
        if not high_precision:
            yield
            return
        token = _BUILD_WEIGHT_IN_HIGH_PRECISION.set(True)
        try:
            with fp8_model_init(enabled=False):
                yield
        finally:
            _BUILD_WEIGHT_IN_HIGH_PRECISION.reset(token)
        if hasattr(self, "_policy_te_quant_params"):
            self.te_quant_params = self._policy_te_quant_params
            del self._policy_te_quant_params
        if defer and getattr(self, "weight", None) is not None:
            setattr(self.weight, MCORE_MXFP8_DEFERRED_ATTR, True)


def _apply_linear(
    x: torch.Tensor,
    weight: Union[torch.Tensor, MXFP8Tensor],
    config: TransformerConfig,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Helper to apply either MXFP8 or standard GEMM based on the configuration.
    """
    kwargs = {"out": out} if out is not None else {}
    if isinstance(weight, MXFP8Tensor):
        return mm_mxfp8(x, weight, **kwargs)
    return torch.matmul(x, weight.t(), **kwargs)


class InferenceLinear(_DeferredMXFP8StorageMixin, TELinear):
    """Inference optimized version of TELinear."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        parallel_mode: Optional[str],
        config: ModelParallelConfig,
        init_method: Callable,
        bias: bool,
        skip_bias_add: bool,
        skip_weight_param_allocation: bool,
        tp_comm_buffer_name: Optional[str] = None,
        is_expert: bool = False,
        symmetric_ar_type: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: str | None = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        assert HAVE_TE, "--transformer-impl=inference_optimized requires transformer engine"
        with self._mxfp8_storage_policy(
            config, name, input_size, output_size, parallel_mode, tp_group, is_expert
        ):
            super().__init__(
                input_size,
                output_size,
                parallel_mode=parallel_mode,
                config=config,
                init_method=init_method,
                bias=bias,
                skip_bias_add=skip_bias_add,
                skip_weight_param_allocation=skip_weight_param_allocation,
                tp_comm_buffer_name=tp_comm_buffer_name,
                is_expert=is_expert,
                symmetric_ar_type=symmetric_ar_type,
                tp_group=tp_group,
                name=name,
                # TELinear takes the resolved group rather than the collection.
                gtp_remat_group=resolve_gtp_remat_group(pg_collection, is_expert),
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """Forward pass."""
        if self.training:
            return super().forward(x)

        x = _apply_linear(x, self.weight, self.config)
        return x, None


class InferenceLayerNormColumnParallelLinear(
    _DeferredMXFP8StorageMixin, TELayerNormColumnParallelLinear
):
    """
    Inference optimized version of TELayerNormColumnParallelLinear.
    """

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
        stride: int = 1,
        skip_weight_param_allocation: bool = False,
        tp_comm_buffer_name: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: str | None = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        assert HAVE_TE, "--transformer-impl=inference_optimized requires transformer engine"
        with self._mxfp8_storage_policy(
            config, name, input_size, output_size, "column", tp_group, is_expert
        ):
            super().__init__(
                input_size,
                output_size,
                config=config,
                init_method=init_method,
                gather_output=gather_output,
                bias=bias,
                skip_bias_add=skip_bias_add,
                is_expert=is_expert,
                stride=stride,
                skip_weight_param_allocation=skip_weight_param_allocation,
                tp_comm_buffer_name=tp_comm_buffer_name,
                tp_group=tp_group,
                name=name,
                pg_collection=pg_collection,
            )
        self.tp_group = get_tensor_model_parallel_group_if_none(tp_group, is_expert=is_expert)
        self.tp_size = dist.get_world_size(self.tp_group)

        assert (
            output_size % self.tp_size == 0
        ), f"output_size ({output_size}) must be divisible by tp_size ({self.tp_size})"

        self.eps = config.layernorm_epsilon

        if self.tp_size > 1:
            assert (
                config.sequence_parallel
            ), "--transformer-impl=inference_optimized requires --sequence-parallel"

        self.triton_nvls_kernels_allowed = not config.inference_disable_triton_nvls_kernels

        # Explicit toggle for the pre-all-gather buffer-reuse barrier. Left False by
        # default; a caller sets it True when this layer's input all-gather directly
        # follows another all-gather on the shared symmetric buffer with no
        # reduce-scatter in between (e.g. the MTP eh_proj projection).
        self.barrier_before_all_gather = False

        # Boolean to be toggled externally for skipping norm and all-gather.
        # This is used when enabling fused reduce-scatter + add + rms-norm + all-gather
        # in tensor parallelism. In this case, the preceeding RowParallelLinear layer
        # has already applied the rms-norm and all-gather.
        self.skip_norm_and_all_gather = False

    def set_barrier_before_all_gather(self, value: bool = True) -> None:
        """Request a barrier before this layer's input all-gather reuses the buffer.

        Set by callers whose op sequence places another all-gather on the shared
        symmetric buffer immediately before this layer's all-gather (e.g. the MTP
        eh_proj projection), so the kernel synchronizes ranks before overwriting.
        """
        self.barrier_before_all_gather = value

    def _maybe_allocate_symmetric_buffer(self, x: torch.Tensor):
        """
        Attempt to allocate symmetric memory buffer for all-gather.
        """
        symm_mem_buffer_dims = list(x.size())
        symm_mem_buffer_dims[0] *= self.tp_size
        buf = SymmetricMemoryManager.get_buffer("tp", process_group=self.tp_group)
        symm_mem_buffer = buf.maybe_get_tensor(symm_mem_buffer_dims, dtype=x.dtype)
        return symm_mem_buffer

    def _all_gather(self, x: torch.Tensor, symm_mem_buffer: dict) -> None:
        """
        Attempt an NVLS all-gather into symmetric memory. If not possible,
        revert to torch dist (NCCL) all-gather.
        """
        if self.tp_size == 1:
            return x

        # Check input only: if input is 16-byte divisible, the output
        # (world_size * input) is too.
        can_use_nvls = (
            self.triton_nvls_kernels_allowed
            and are_tensors_nvls_eligible(x)
            and symm_mem_buffer["handle"] is not None
        )
        if can_use_nvls:
            # do multimem all gather; barrier before reusing the buffer only when this
            # all-gather follows another all-gather on it (see barrier_before_all_gather).
            multimem_all_gather(
                symm_mem_buffer["tensor"],
                x,
                symm_mem_buffer["handle"],
                barrier_before=self.barrier_before_all_gather,
            )
            return symm_mem_buffer["tensor"]
        else:
            # revert to torch dist (NCCL) all gather
            x, _ = gather_along_first_dim(x, process_group=self.tp_group)
            return x

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Forward pass.
        """
        # Necessary conditions to ensure we are executing the fused rs-add-rmsnorm-ag
        # in the preceeding RowParallelLinear layer.
        # 1. skip_norm_and_all_gather is True
        # 2. tp_size > 1
        # 3. enough symmetric memory is available - if available it already has the output

        if self.training:
            return super().forward(x)

        # Mirrors TELayerNormColumnParallelLinear's input cast: an fp32 residual stream reaches this
        # fused norm + linear as fp32, and the norm and GEMM run in the parameter dtype.
        if x.dtype != self.layer_norm_weight.dtype:
            x = x.to(self.layer_norm_weight.dtype)

        if self.tp_size == 1:
            x = _te_rms_norm_kernel(x=x, weight=self.layer_norm_weight, eps=self.eps)
            x = _apply_linear(x, self.weight, self.config)
            return x, None

        symm_mem_buffer = self._maybe_allocate_symmetric_buffer(x)
        is_in_fused_mode = (
            self.skip_norm_and_all_gather
            and self.tp_size > 1
            and symm_mem_buffer["handle"] is not None
        )
        if is_in_fused_mode:
            x = symm_mem_buffer["tensor"]
        else:
            x = _te_rms_norm_kernel(x=x, weight=self.layer_norm_weight, eps=self.eps)
            x = self._all_gather(x, symm_mem_buffer)

        x = _apply_linear(x, self.weight, self.config)

        return x, None


class InferenceColumnParallelLinear(_DeferredMXFP8StorageMixin, TEColumnParallelLinear):
    """
    Inference optimized version of TEColumnParallelLinear.
    """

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
        stride: int = 1,
        skip_weight_param_allocation: bool = False,
        tp_comm_buffer_name: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: str | None = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        assert HAVE_TE, "--transformer-impl=inference_optimized requires transformer engine"
        with self._mxfp8_storage_policy(
            config, name, input_size, output_size, "column", tp_group, is_expert
        ):
            super().__init__(
                input_size,
                output_size,
                config=config,
                init_method=init_method,
                gather_output=gather_output,
                bias=bias,
                skip_bias_add=skip_bias_add,
                is_expert=is_expert,
                stride=stride,
                skip_weight_param_allocation=skip_weight_param_allocation,
                tp_comm_buffer_name=tp_comm_buffer_name,
                tp_group=tp_group,
                name=name,
                pg_collection=pg_collection,
            )
        self.tp_group = get_tensor_model_parallel_group_if_none(tp_group, is_expert=is_expert)
        self.tp_size = dist.get_world_size(self.tp_group)

        assert (
            output_size % self.tp_size == 0
        ), f"output_size ({output_size}) must be divisible by tp_size ({self.tp_size})"

        if self.tp_size > 1:
            assert (
                config.sequence_parallel
            ), "--transformer-impl=inference_optimized requires --sequence-parallel"

        self.triton_nvls_kernels_allowed = not config.inference_disable_triton_nvls_kernels

        # Explicit toggle for the pre-all-gather buffer-reuse barrier. Left False by
        # default; a caller sets it True when this layer's input all-gather directly
        # follows another all-gather on the shared symmetric buffer with no
        # reduce-scatter in between (e.g. the MTP eh_proj projection).
        self.barrier_before_all_gather = False

    def set_barrier_before_all_gather(self, value: bool = True) -> None:
        """Request a barrier before this layer's input all-gather reuses the buffer.

        Set by callers whose op sequence places another all-gather on the shared
        symmetric buffer immediately before this layer's all-gather (e.g. the MTP
        eh_proj projection), so the kernel synchronizes ranks before overwriting.
        """
        self.barrier_before_all_gather = value

    def _maybe_allocate_symmetric_buffer(self, x: torch.Tensor):
        """
        Attempt to allocate symmetric memory buffer for all-gather.
        """
        symm_mem_buffer_dims = list(x.size())
        symm_mem_buffer_dims[0] *= self.tp_size
        buf = SymmetricMemoryManager.get_buffer("tp", process_group=self.tp_group)
        symm_mem_buffer = buf.maybe_get_tensor(symm_mem_buffer_dims, dtype=x.dtype)
        return symm_mem_buffer

    def _all_gather(self, x: torch.Tensor, symm_mem_buffer: dict) -> None:
        """
        Attempt an NVLS all-gather into symmetric memory. If not possible,
        revert to torch dist (NCCL) all-gather.
        """
        if self.tp_size == 1:
            return x

        can_use_nvls = (
            self.triton_nvls_kernels_allowed
            and are_tensors_nvls_eligible(x)
            and symm_mem_buffer["handle"] is not None
        )
        if can_use_nvls:
            # Barrier before reusing the buffer only when this all-gather follows
            # another all-gather on it (see barrier_before_all_gather).
            multimem_all_gather(
                symm_mem_buffer["tensor"],
                x,
                symm_mem_buffer["handle"],
                barrier_before=self.barrier_before_all_gather,
            )
            return symm_mem_buffer["tensor"]
        else:
            x, _ = gather_along_first_dim(x, process_group=self.tp_group)
            return x

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Forward pass.
        """
        if self.training:
            return super().forward(x)

        if self.tp_size == 1:
            x = _apply_linear(x, self.weight, self.config)
            return x, None

        symm_mem_buffer = self._maybe_allocate_symmetric_buffer(x)
        x = self._all_gather(x, symm_mem_buffer)
        x = _apply_linear(x, self.weight, self.config)

        return x, None


class InferenceRowParallelLinear(_DeferredMXFP8StorageMixin, TERowParallelLinear):
    """
    Inference optimized version of TERowParallelLinear.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: ModelParallelConfig,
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
        assert HAVE_TE, "--transformer-impl=inference_optimized requires transformer engine"
        with self._mxfp8_storage_policy(
            config, name, input_size, output_size, "row", tp_group, is_expert
        ):
            super().__init__(
                input_size,
                output_size,
                config=config,
                init_method=init_method,
                bias=bias,
                input_is_parallel=input_is_parallel,
                skip_bias_add=skip_bias_add,
                is_expert=is_expert,
                tp_comm_buffer_name=tp_comm_buffer_name,
                tp_group=tp_group,
                name=name,
                pg_collection=pg_collection,
            )
        self.tp_group = get_tensor_model_parallel_group_if_none(tp_group, is_expert=is_expert)
        self.tp_size = dist.get_world_size(self.tp_group)
        assert (
            input_size % self.tp_size == 0
        ), f"input_size ({input_size}) must be divisible by tp_size ({self.tp_size})"

        if self.tp_size > 1:
            assert (
                config.sequence_parallel
            ), "--transformer-impl=inference_optimized requires --sequence-parallel"

        self.triton_nvls_kernels_allowed = not getattr(
            config, 'inference_disable_triton_nvls_kernels', False
        )

        # Placeholder for next layer norm weights for fused
        # reduce-scatter + add + rms-norm + all-gather
        self.next_layer_norm_weights = None
        self.config = config

    def _matmul_reduce_scatter(self, x, residual=None):
        """
        Multiplies x by the weight matrix and performs a reduce-scatter.
        It will first try to write the matmul output to symmetric memory
        and perform an NVLS multicast reduce-scatter. If that is not possible,
        it will revert to torch.dist (NCCL) reduce-scatter.
        """
        use_mxfp8 = isinstance(self.weight, MXFP8Tensor)
        if self._bi_tp_local_shards > 1 or use_ordered_tp_reduce(self.tp_group, x.dtype):
            return self._matmul_shards_reduce(x, use_mxfp8)
        symm_mem_buffer_dims = list(x.size())
        if use_mxfp8:
            # Remove seq_len dimension for MXFP8 (mm_mxfp8 squeezes internally)
            del symm_mem_buffer_dims[1]
        symm_mem_buffer_dims[-1] = self.weight.size(0)
        buf = SymmetricMemoryManager.get_buffer("tp", process_group=self.tp_group)
        symm_mem_buffer = buf.maybe_get_tensor(symm_mem_buffer_dims, dtype=x.dtype)

        # RS requires bf16 (hardware multimem reduce is bf16-only).
        # Check the matmul output shape: if it is NVLS-eligible, the RS output
        # (world_size times smaller on dim 0) is too.
        # TP sequence-parallel RS: use NCCL in batch-invariant mode to match
        # the training reduction path (TP <= 2 here; TP >= 3 returned above).
        # This does not affect MoE EP NVLS.
        can_use_nvls = (
            self.triton_nvls_kernels_allowed
            and x.dtype == torch.bfloat16
            and are_tensors_nvls_eligible(x)
            and symm_mem_buffer["handle"] is not None
            and not is_batch_invariant_mode_enabled()
        )

        if can_use_nvls:
            # Write output of matmul directly onto the symmetric memory buffer

            x = _apply_linear(x, self.weight, self.config, out=symm_mem_buffer["tensor"])

            # perform nvls reduce-scatter
            if self.next_layer_norm_weights is None:
                output_dims = list(x.size())
                output_dims[0] = x.size(0) // self.tp_size
                output = torch.empty(output_dims, dtype=x.dtype, device=x.device)
                multimem_reduce_scatter(output, x, symm_mem_buffer["handle"])
                return output
            else:
                assert hasattr(self, "residual"), (
                    "For fused reduce-scatter + add + rms-norm + all-gather, "
                    "residual must be set via _set_residual()"
                )
                residual = self.residual
                fused_multimem_rs_add_norm_ag(
                    residual,
                    symm_mem_buffer["tensor"],
                    symm_mem_buffer["handle"],
                    residual,
                    self.next_layer_norm_weights,
                    self.config.layernorm_epsilon,
                )
                # 1. Residual has the output of the reduce-scatter + residual add
                #    Care must be taken in the model definition, so as to not apply the
                #    residual again.
                # 2. The output of the full reduce-scatter + add + rms-norm + all-gather is
                #    written into symm_mem_buffer["tensor"] and will be accessible there.
                return residual
        else:
            # revert to torch dist (NCCL) reduce-scatter
            x = _apply_linear(x, self.weight, self.config)
            x, _ = reduce_scatter_along_first_dim(x, tp_group=self.tp_group)
        return x

    def _matmul_shards_reduce(self, x, use_mxfp8):
        """Compute canonical shard partials once and reduce them in global order.

        One local partial keeps the native/quantized GEMM; several use a strided
        batched GEMM. TP1 only folds its local partials.
        """
        c = self._bi_tp_local_shards
        assert c == 1 or not use_mxfp8, "MXFP8 with multiple local TP shards is not supported"
        out, handle = None, None
        if self.tp_size > 1 and self.triton_nvls_kernels_allowed:
            buf = SymmetricMemoryManager.get_buffer("tp", process_group=self.tp_group)
            dims = [c, *x.shape[:-1], self.weight.size(0)]
            if use_mxfp8:
                del dims[2]  # mm_mxfp8 returns [tokens, hidden], without the batch axis.
            symm = buf.maybe_get_tensor(dims, dtype=x.dtype)
            assert (
                buf.symm_mem_hdl is None or symm["tensor"] is not None
            ), "TP scratch exceeds the inference context's max_tokens bound"
            out, handle = symm["tensor"], symm["handle"]
        if c == 1:
            parts = _apply_linear(
                x, self.weight, self.config, out=out[0] if out is not None else None
            ).unsqueeze(0)
        else:
            parts = row_parallel_shard_partials(x, self.weight, c, out=out)
        if handle is not None:
            return symm_ordered_reduce_scatter_shards(parts, handle)
        # Preserve the explicitly disabled/unavailable peer-access backend, using
        # the same GEMM rather than a second allocation-size fallback path.
        return ordered_reduce_scatter_shards(parts, self.tp_group)

    def _set_next_layer_norm_weights(self, weights: torch.Tensor):
        """
        Set next layer norm weights for fused reduce-scatter + add + rms-norm + all-gather.
        """
        self.next_layer_norm_weights = weights

    def _set_residual(self, residual: torch.Tensor):
        """
        Set residual for fused reduce-scatter + add + rms-norm + all-gather.
        """
        self.residual = residual

    def forward(
        self, x: torch.Tensor, residual: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, None]:
        """
        Forward pass.
        """
        if self.training:
            return super().forward(x)

        if self.tp_size == 1:
            if self._bi_tp_local_shards > 1:
                return self._matmul_shards_reduce(x, isinstance(self.weight, MXFP8Tensor)), None
            x = _apply_linear(x, self.weight, self.config)
            return x, None
        else:
            x = self._matmul_reduce_scatter(x)
            return x, None


def is_inference_column_parallel_linear(module) -> bool:
    """Whether ``module`` is an inference-optimized column-parallel linear.

    These are the layers that perform a symmetric-memory all-gather and therefore
    expose ``set_barrier_before_all_gather``. Returns ``False`` for anything else
    (including ``None`` and non-inference linear implementations).
    """
    return isinstance(
        module, (InferenceColumnParallelLinear, InferenceLayerNormColumnParallelLinear)
    )


def inference_all_gather_from_tensor_model_parallel_region(
    x: torch.Tensor,
    tp_group: torch.distributed.ProcessGroup,
    config: TransformerConfig,
    barrier_before: bool = False,
) -> torch.Tensor:
    """NVLS-optimized all-gather along the last dimension, with NCCL fallback.

    Replaces `gather_from_tensor_model_parallel_region` in inference paths
    where autograd is not needed and NVLS symmetric-memory is available.

    The NVLS path performs a flat all-gather into symmetric memory (concatenating
    along dim-0), then rearranges the result to the last dimension — the same
    semantics as `_gather_along_last_dim` but using hardware multicast when
    possible.

    ``barrier_before`` is forwarded to `multimem_all_gather`: pass ``True`` when
    this all-gather directly follows another all-gather on the shared symmetric
    buffer so it barriers before overwriting the previous contents.
    """
    tp_size = dist.get_world_size(tp_group)
    if tp_size == 1:
        return x

    triton_nvls_kernels_allowed = not getattr(
        config, 'inference_disable_triton_nvls_kernels', False
    )

    if triton_nvls_kernels_allowed and SymmetricMemoryManager.is_initialized("tp"):
        ag_buffer_dims = list(x.size())
        ag_buffer_dims[0] *= tp_size
        buf = SymmetricMemoryManager.get_buffer("tp", process_group=tp_group)
        symm_mem_buffer = buf.maybe_get_tensor(ag_buffer_dims, dtype=x.dtype)

        if are_tensors_nvls_eligible(x) and symm_mem_buffer["handle"] is not None:
            multimem_all_gather(
                symm_mem_buffer["tensor"],
                x,
                symm_mem_buffer["handle"],
                barrier_before=barrier_before,
            )
            tensor_list = symm_mem_buffer["tensor"].chunk(tp_size, dim=0)
            return torch.cat(tensor_list, dim=-1).contiguous()

    return gather_from_tensor_model_parallel_region(x, group=tp_group)


def inference_reduce_scatter_to_sequence_parallel_region(
    x: torch.Tensor, tp_group: torch.distributed.ProcessGroup, config: TransformerConfig
) -> torch.Tensor:
    """NVLS-optimized reduce-scatter along the first dimension, with NCCL fallback.

    Replaces `reduce_scatter_to_sequence_parallel_region` in inference paths
    where autograd is not needed and NVLS symmetric-memory is available.

    ``x`` may be a non-contiguous view (e.g. the embedding's [b, s, h] -> [s, b, h]
    transpose): the symmetric-memory paths copy it into the buffer in the target layout,
    so the caller needs no separate ``.contiguous()`` copy.
    """
    # TODO(ksanthanam): Refactor InferenceRowParallelLinear._matmul_reduce_scatter
    # to use this function for its non-fused NVLS reduce-scatter path.
    tp_size = dist.get_world_size(tp_group)
    if tp_size == 1:
        return x

    triton_nvls_kernels_allowed = not getattr(
        config, 'inference_disable_triton_nvls_kernels', False
    )

    if use_ordered_tp_reduce(tp_group, x.dtype):
        # Batch-invariant mode at TP >= 3: fixed rank-order sum, same bits as training.
        if triton_nvls_kernels_allowed and SymmetricMemoryManager.is_initialized("tp"):
            buf = SymmetricMemoryManager.get_buffer("tp", process_group=tp_group)
            symm_mem_buffer = buf.maybe_get_tensor(list(x.size()), dtype=x.dtype)
            if symm_mem_buffer["handle"] is not None:
                symm_mem_buffer["tensor"].copy_(x)
                return symm_ordered_reduce_scatter(
                    symm_mem_buffer["tensor"], symm_mem_buffer["handle"]
                )
        return reduce_scatter_to_sequence_parallel_region(
            x.contiguous(), group=tp_group, ordered=True
        )

    # TP sequence-parallel RS: use NCCL in batch-invariant mode to match
    # training (TP <= 2 here). This does not affect MoE EP NVLS.
    if (
        triton_nvls_kernels_allowed
        and SymmetricMemoryManager.is_initialized("tp")
        and not is_batch_invariant_mode_enabled()
    ):
        buf = SymmetricMemoryManager.get_buffer("tp", process_group=tp_group)
        symm_mem_buffer = buf.maybe_get_tensor(list(x.size()), dtype=x.dtype)

        if (
            x.dtype == torch.bfloat16
            and are_tensors_nvls_eligible(x)
            and symm_mem_buffer["handle"] is not None
        ):
            symm_mem_buffer["tensor"].copy_(x)
            output_dims = list(x.size())
            output_dims[0] = x.size(0) // tp_size
            output = torch.empty(output_dims, dtype=x.dtype, device=x.device)
            multimem_reduce_scatter(output, symm_mem_buffer["tensor"], symm_mem_buffer["handle"])
            return output

    return reduce_scatter_to_sequence_parallel_region(x.contiguous(), group=tp_group)
