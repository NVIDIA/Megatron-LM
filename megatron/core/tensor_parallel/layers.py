# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Parts of the code here are adapted from PyTorch
# repo: https://github.com/pytorch/pytorch
from __future__ import annotations

import logging
import os
import warnings
from functools import partial
from typing import Any, Callable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from typing_extensions import override

from megatron.core.inference.utils import InferenceMode
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.ops.collectives.ordered_reduce import use_ordered_tp_reduce
from megatron.core.parallel_state import (
    get_expert_gtp_weight_remat_rank,
    get_global_memory_buffer,
    get_gtp_weight_remat_rank,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from megatron.core.process_groups_config import ProcessGroupCollection, resolve_gtp_remat_group
from megatron.core.utils import (
    divide,
    get_pg_rank,
    get_pg_size,
    get_tensor_model_parallel_group_if_none,
    is_torch_min_version,
    log_single_rank,
    make_tp_sharded_tensor_for_checkpoint,
    prepare_input_tensors_for_wgrad_compute,
)

from ..dist_checkpointing.mapping import ShardedStateDict
from ..transformer.utils import make_sharded_tensors_for_checkpoint
from .mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region,
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
    scatter_to_tensor_model_parallel_region,
)
from .random import get_cuda_rng_tracker, get_expert_parallel_rng_tracker_name
from .utils import VocabUtility

logger = logging.getLogger(__name__)

_grad_accum_fusion_available = True
try:
    import fused_weight_gradient_mlp_cuda
except ImportError:
    _grad_accum_fusion_available = False

try:
    import transformer_engine  # pylint: disable=unused-import

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

_MODEL_PARALLEL_ATTRIBUTE_DEFAULTS = {
    "expert_tp": False,
    "is_qkv": False,
    "qkv_split_shapes": None,
    "tensor_model_parallel": False,
    "partition_dim": -1,
    "partition_stride": 1,
}

try:
    if is_torch_min_version("2.4.0a0"):
        custom_fwd = partial(torch.amp.custom_fwd, device_type="cuda")
        custom_bwd = partial(torch.amp.custom_bwd, device_type="cuda")
    else:
        custom_fwd = torch.cuda.amp.custom_fwd
        custom_bwd = torch.cuda.amp.custom_bwd
except:
    custom_fwd = torch.cuda.amp.custom_fwd
    custom_bwd = torch.cuda.amp.custom_bwd

try:
    if is_torch_min_version("1.13.0"):
        dist_all_gather_func = torch.distributed.all_gather_into_tensor
        dist_reduce_scatter_func = torch.distributed.reduce_scatter_tensor
    else:
        dist_all_gather_func = torch.distributed._all_gather_base
        dist_reduce_scatter_func = torch.distributed._reduce_scatter_base
except:
    dist_all_gather_func = torch.distributed._all_gather_base
    dist_reduce_scatter_func = torch.distributed._reduce_scatter_base


def param_is_not_tensor_parallel_duplicate(param, tp_group=None, expert_tp_group=None):
    """Return whether a parameter contributes to a unique model-parallel shard.

    Parameters reduced over expert data parallel groups use the expert tensor-parallel
    group for duplicate filtering. Other parameters use the regular tensor-parallel group.
    """
    if hasattr(param, "tensor_model_parallel") and param.tensor_model_parallel:
        return True
    # allreduce=False marks parameters using the expert topology, so filter duplicates over ETP.
    if not getattr(param, "allreduce", True) and expert_tp_group is not None:
        tp_group = expert_tp_group
    # Prefer provided tp_group when available (new explicit path).
    if tp_group is not None:
        return tp_group.rank() == 0
    # Fallback to legacy global state (back-compat).
    return get_tensor_model_parallel_rank() == 0


def copy_gtp_attributes(destination, source):
    """Copy GTP metadata onto a param view/copy (e.g. an optimizer's master or shard param):
    dedup tags for ``param_is_not_gtp_duplicate``, the checkpoint replica group, and
    ``pad_length``/``group`` for ``gtp_local_pad_zero_count``. The latter two must both be
    present or padding exclusion silently returns 0."""
    for attr in ("is_gtp_weight_remat", "allreduce", "gtp_replica_group", "pad_length", "group"):
        if hasattr(source, attr):
            setattr(destination, attr, getattr(source, attr))


def param_is_not_gtp_duplicate(param, gtp_group=None, expert_gtp_group=None):
    """True if the param's grad is counted once across the GTP_remat/EGTP_remat axis.

    GTP_remat/EGTP_remat shards are unique per peer (kept); replicated params counted only on
    rank 0 of the gtp_remat/egtp_remat axis (else counted N times). When GTP_remat is off rank is 0,
    so every param is kept.

    Pass the group that owns the param's GTP axis. The MPU fallback below is only correct for
    callers whose axis is the global one: a module carrying its own grid (MIMO builds every
    module's ``gtp_remat`` group in its HyperCommGrid and never initializes the MPU globals)
    reads rank 0 on every rank there, which keeps every replicated param on every peer.
    """
    if getattr(param, "is_gtp_weight_remat", False):
        return True
    is_expert = not getattr(param, "allreduce", True)
    group = expert_gtp_group if is_expert else gtp_group
    # Prefer provided group when available (new explicit path).
    if group is not None:
        return group.rank() == 0
    # Fallback to legacy global state (back-compat).
    if is_expert:
        return get_expert_gtp_weight_remat_rank() == 0
    return get_gtp_weight_remat_rank() == 0


def gtp_local_pad_zero_count(gtp_shard, range_start, range_end):
    """Count structural GTP alignment-padding elements in
    ``gtp_shard.view(-1)[range_start:range_end]`` (see ``_gtp_slice_one_param``).

    Padding is a contiguous suffix of the *unsharded* padded buffer (``shard_dim0 *
    group.size()`` rows), sliced evenly across the GTP group. It usually lands entirely in the
    last rank's shard, but when ``pad_length`` exceeds one shard's own row count (small ``dim0``
    relative to ``pad_for_alignment * gtp_remat_size``) it spills backward from the tail into
    lower-numbered ranks' shards too. Computed via each rank's row offset in the unsharded
    buffer -- not special-cased to the last rank -- so both cases come out correct.

    Args:
        gtp_shard: This rank's local GTP shard (carries ``pad_length``/``group``).
        range_start: Start offset, in ``gtp_shard.view(-1)`` flat-index units, of the
            fragment being queried.
        range_end: End offset (exclusive) of that fragment. Pass ``0, gtp_shard.numel()``
            for the whole shard (e.g. ``LayerWiseDistributedOptimizer``, which never
            byte-slices); ``DistributedOptimizer`` passes the DP-optimizer-state
            fragment's own ``[param_range.start, param_range.end)`` instead, since a
            fragment only covers part of the shard.
    """
    # No padding on this weight at all -> nothing to exclude.
    pad_length = getattr(gtp_shard, "pad_length", 0)
    if not pad_length:
        return 0
    # Not a GTP shard (or GTP off) -> no group to compute a row offset against.
    group = getattr(gtp_shard, "group", None)
    if group is None:
        return 0

    # Reconstruct the *unsharded* padded buffer this shard came from, and where in it
    # the real (non-padding) data ends. Padding is always a contiguous suffix of this
    # buffer (see _gtp_slice_one_param), so everything from unsharded_real_dim0 onward
    # is padding.
    shard_dim0 = gtp_shard.shape[0]
    unsharded_padded_dim0 = shard_dim0 * group.size()
    unsharded_real_dim0 = unsharded_padded_dim0 - pad_length

    # Locate this rank's shard within that unsharded buffer, and convert the row-based
    # padding boundary into flat-index units (one row = elems_per_row elements) so it's
    # comparable against range_start/range_end.
    elems_per_row = gtp_shard.numel() // shard_dim0
    shard_row_start = group.rank() * shard_dim0
    pad_start_in_shard = max(0, unsharded_real_dim0 - shard_row_start) * elems_per_row

    # Overlap of the queried [range_start, range_end) fragment with [pad_start_in_shard, end).
    # A whole-shard query only needs "does this shard have padding", but DistributedOptimizer's
    # DP-wide bucket split doesn't respect shard boundaries, so a fragment can start/end
    # anywhere -- entirely before the padding, straddling it, or entirely inside it.
    # max(0, ...) at the end handles a fragment that ends before padding starts.
    overlap_start = max(range_start, pad_start_in_shard)
    return max(0, range_end - overlap_start)


def set_tensor_model_parallel_attributes(tensor, is_parallel, dim, stride):
    """Sets tp attributes to tensor"""
    # Make sure the attributes are not set.
    for attribute in _MODEL_PARALLEL_ATTRIBUTE_DEFAULTS:
        assert not hasattr(tensor, attribute)
    # Set the attributes.
    setattr(tensor, "tensor_model_parallel", is_parallel)
    setattr(tensor, "partition_dim", dim)
    setattr(tensor, "partition_stride", stride)


def set_defaults_if_not_set_tensor_model_parallel_attributes(tensor):
    """Set default model parallel attributes if not set explicitly already."""

    def maybe_set(attribute, value):
        if not hasattr(tensor, attribute):
            setattr(tensor, attribute, value)

    for attribute in _MODEL_PARALLEL_ATTRIBUTE_DEFAULTS:
        maybe_set(attribute, _MODEL_PARALLEL_ATTRIBUTE_DEFAULTS[attribute])


def copy_tensor_model_parallel_attributes(destination_tensor, source_tensor):
    """Copy model parallel attributes from one tensor to another."""

    def maybe_copy(attribute):
        if hasattr(source_tensor, attribute):
            setattr(destination_tensor, attribute, getattr(source_tensor, attribute))

    for attribute in _MODEL_PARALLEL_ATTRIBUTE_DEFAULTS:
        maybe_copy(attribute)


def _initialize_affine_weight_gpu(weight, init_method, partition_dim, stride=1, is_expert=False):
    """Initialize affine weight for model parallel on GPU."""

    set_tensor_model_parallel_attributes(
        tensor=weight, is_parallel=True, dim=partition_dim, stride=stride
    )

    if not is_expert:
        with get_cuda_rng_tracker().fork():
            init_method(weight)
    else:
        with get_cuda_rng_tracker().fork(get_expert_parallel_rng_tracker_name()):
            init_method(weight)


def _initialize_affine_weight_cpu(
    weight,
    output_size,
    input_size,
    per_partition_size,
    partition_dim,
    init_method,
    stride=1,
    return_master_weight=False,
    *,
    params_dtype=torch.float32,
    rank=None,
    world_size=None,
    skip_set_tensor_parallel_attributes=False,
):
    """Initialize affine weight for model parallel.

    Build the master weight on all processes and scatter
    the relevant chunk. A ``weight`` that is already GTP_remat-sharded is sliced down to this
    rank's GTP rows as well, so the initialization matches a run with GTP off."""

    if not skip_set_tensor_parallel_attributes:
        set_tensor_model_parallel_attributes(
            tensor=weight, is_parallel=True, dim=partition_dim, stride=stride
        )

    # Initialize master weight
    master_weight = torch.empty(output_size, input_size, dtype=torch.float, requires_grad=False)
    init_method(master_weight)
    master_weight = master_weight.to(dtype=params_dtype)
    # Split and copy
    per_partition_per_stride_size = divide(per_partition_size, stride)
    weight_list = torch.split(master_weight, per_partition_per_stride_size, dim=partition_dim)
    if rank is None:
        rank = get_tensor_model_parallel_rank()
        world_size = get_tensor_model_parallel_world_size()
    my_weight_list = weight_list[rank::world_size]

    with torch.no_grad():
        # all tensors must live on the same device
        cpu_weight = torch.cat(my_weight_list, dim=partition_dim).to_dense()
        if getattr(weight, "gtp_remat_size", 1) > 1:
            from megatron.core.tensor_parallel.gtp_api import gtp_remat_slice_rows

            cpu_weight = gtp_remat_slice_rows(cpu_weight, weight.group)
        weight.data.copy_(cpu_weight)
        # Quantized (FP8/FP4) primary weights snapshot their values at construction, before CPU
        # init writes the real ones. The distributed optimizer seeds its master params from that
        # snapshot, so it must be refreshed or training starts from uninitialized memory.
        high_precision_init_val = getattr(weight, "_high_precision_init_val", None)
        if high_precision_init_val is not None:
            high_precision_init_val.copy_(cpu_weight)
    if return_master_weight:
        return master_weight
    return None


class EmbeddingWithGradAccumulationFusion(torch.autograd.Function):
    """``F.embedding`` whose backward adds the weight gradient into ``weight.main_grad``.

    The embedding counterpart of the linear layers' ``gradient_accumulation_fusion``: the
    backward accumulates into ``main_grad``, sets ``grad_added_to_main_grad`` and returns None
    for the weight gradient. The DDP hook still runs and adds nothing. ``main_grad`` gets
    the values PyTorch's embedding backward followed by ``main_grad.add_`` gives it; when
    ``can_accumulate_embedding_wgrad`` allows, only the rows of the tokens that occur are
    touched instead of a dense ``[num_embeddings, hidden]`` gradient being built and added.
    """

    @staticmethod
    def forward(ctx, ids, weight):
        """Embedding lookup."""
        ctx.save_for_backward(ids)
        ctx.weight = weight
        return F.embedding(ids, weight)

    @staticmethod
    def backward(ctx, grad_output):
        """Add the weight gradient into main_grad."""
        from megatron.core.fusions.fused_embedding_wgrad import (
            accumulate_embedding_wgrad,
            can_accumulate_embedding_wgrad,
        )

        (ids,) = ctx.saved_tensors
        weight = ctx.weight
        main_grad = weight.main_grad
        if can_accumulate_embedding_wgrad(ids, grad_output, main_grad):
            accumulate_embedding_wgrad(ids, grad_output, main_grad)
        else:
            main_grad.add_(
                torch.ops.aten.embedding_dense_backward(
                    grad_output, ids, weight.shape[0], -1, False
                )
            )
        weight.grad_added_to_main_grad = True
        return None, None


class VocabParallelEmbedding(torch.nn.Module):
    """Embedding parallelized in the vocabulary dimension.

    This is mainly adapted from torch.nn.Embedding and all the default
    values are kept.

    Args:
        num_embeddings: vocabulary size.
        embedding_dim: size of hidden state.
        reduce_scatter_embeddings: Decides whether to perform ReduceScatter after embedding lookup

    Keyword Args:
        config: A megatron.core.ModelParallelConfig object
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        init_method: Callable,
        reduce_scatter_embeddings: bool = False,
        config: ModelParallelConfig,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        super(VocabParallelEmbedding, self).__init__()
        # Keep the input dimensions.
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.reduce_scatter_embeddings = reduce_scatter_embeddings
        self.tp_group = tp_group

        self.tp_group = get_tensor_model_parallel_group_if_none(self.tp_group)

        self.vocab_start_index, self.vocab_end_index = (
            VocabUtility.vocab_range_from_global_vocab_size(
                self.num_embeddings, get_pg_rank(self.tp_group), get_pg_size(self.tp_group)
            )
        )
        self.num_embeddings_per_partition = self.vocab_end_index - self.vocab_start_index
        self.deterministic_mode = config.deterministic_mode
        self.config = config

        self.use_inference_optimized_reduce_scatter = (
            getattr(config, 'transformer_impl', None) == 'inference_optimized'
        )

        # Allocate weights and initialize.
        if config.use_cpu_initialization:
            self.weight = Parameter(
                torch.empty(
                    self.num_embeddings_per_partition, self.embedding_dim, dtype=config.params_dtype
                )
            )
            if config.perform_initialization:
                _initialize_affine_weight_cpu(
                    self.weight,
                    self.num_embeddings,
                    self.embedding_dim,
                    self.num_embeddings_per_partition,
                    0,
                    init_method,
                    params_dtype=config.params_dtype,
                    rank=get_pg_rank(self.tp_group),
                    world_size=get_pg_size(self.tp_group),
                )
            else:
                set_tensor_model_parallel_attributes(
                    tensor=self.weight, is_parallel=True, dim=0, stride=1
                )
        else:
            self.weight = Parameter(
                torch.empty(
                    self.num_embeddings_per_partition,
                    self.embedding_dim,
                    device=torch.cuda.current_device(),
                    dtype=config.params_dtype,
                )
            )
            if config.perform_initialization:
                _initialize_affine_weight_gpu(self.weight, init_method, partition_dim=0, stride=1)
            else:
                set_tensor_model_parallel_attributes(
                    tensor=self.weight, is_parallel=True, dim=0, stride=1
                )

        self.gtp_remat_size = 1
        gtp_remat_group = resolve_gtp_remat_group(pg_collection, is_expert=False)
        if gtp_remat_group is not None and gtp_remat_group.size() > 1:
            from megatron.core.tensor_parallel.gtp_api import wrap_module_params_gtp

            wrap_module_params_gtp(
                self,
                ["weight"],
                gtp_remat_group,
                replica_group=getattr(pg_collection, "dp_cp", None),
            )
            self.gtp_remat_size = gtp_remat_group.size()
            # Nothing prefetches embedding — it is head of the UNGRAPHED
            # chain in fwd, and its bwd bypasses all_gather_and_prefetch_bwd
            # via GTPEmbeddingWeight.backward.
            self.weight._need_weight_prefetch = False

    def _fuse_wgrad_accumulation(self, weight: torch.Tensor) -> bool:
        """Whether the backward adds the weight gradient into ``main_grad`` itself.

        With ``gradient_accumulation_fusion``, for a weight whose ``main_grad`` is owned by
        Megatron's DDP (not Megatron-FSDP, GTP or ``zero_out_wgrad``, which mixes the gradients
        of a weight shared on one stage through ``param.grad``).
        """
        return (
            self.config.gradient_accumulation_fusion
            and weight is self.weight
            and weight.requires_grad
            and torch.is_grad_enabled()
            and hasattr(weight, "main_grad")
            and hasattr(weight, "grad_added_to_main_grad")
            and not getattr(weight, "zero_out_wgrad", False)
            and not hasattr(weight, "__fsdp_param__")
        )

    def forward(self, input_):
        """Forward.

        Args:
            input_ (torch.Tensor): Input tensor.
        """
        if self.tp_group.size() > 1:
            # Build the mask.
            input_mask = (input_ < self.vocab_start_index) | (input_ >= self.vocab_end_index)
            # Mask the input.
            masked_input = input_.clone() - self.vocab_start_index
            masked_input[input_mask] = 0
        else:
            masked_input = input_

        weight = self.weight
        if self.gtp_remat_size > 1:
            from megatron.core.tensor_parallel.gtp_api import GTPEmbeddingWeight

            weight = GTPEmbeddingWeight.apply(self.weight)

        # Get the embeddings.
        if self.deterministic_mode:
            output_parallel = weight[masked_input]
        elif self._fuse_wgrad_accumulation(weight):
            output_parallel = EmbeddingWithGradAccumulationFusion.apply(masked_input, weight)
        else:
            # F.embedding currently has a non-deterministic backward function
            output_parallel = F.embedding(masked_input, weight)
        # Mask the output embedding.
        if self.tp_group.size() > 1:
            output_parallel[input_mask, :] = 0.0

        if self.reduce_scatter_embeddings:
            # Data format change to avoid explicit tranposes : [b s h] --> [s b h].
            output_parallel = output_parallel.transpose(0, 1)
            if self.use_inference_optimized_reduce_scatter and InferenceMode.is_active():
                # Deferred to avoid circular import: inference_layers → TE → layers.
                from .inference_layers import inference_reduce_scatter_to_sequence_parallel_region

                # Passes the transposed view: the symmetric-memory paths copy it into their
                # buffer in [s b h] layout directly, without a separate contiguous copy.
                output = inference_reduce_scatter_to_sequence_parallel_region(
                    output_parallel, self.tp_group, self.config
                )
            else:
                output = reduce_scatter_to_sequence_parallel_region(
                    output_parallel.contiguous(),
                    group=self.tp_group,
                    ordered=use_ordered_tp_reduce(self.tp_group, output_parallel.dtype),
                )
        elif self.tp_group.size() > 1:
            # Reduce across all the model parallel GPUs.
            output = reduce_from_tensor_model_parallel_region(
                output_parallel,
                group=self.tp_group,
                ordered=use_ordered_tp_reduce(self.tp_group, output_parallel.dtype),
            )
        else:
            output = output_parallel
        return output

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: Tuple[Tuple[int, int, int]] = (),
        metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        """Non-default implementation for embeddings due to `allow_shape_mismatch` param"""
        state_dict = self.state_dict(prefix="", keep_vars=True)

        weight_prefix = f"{prefix}weight"
        return {
            weight_prefix: make_tp_sharded_tensor_for_checkpoint(
                tensor=state_dict["weight"],
                key=weight_prefix,
                allow_shape_mismatch=True,
                prepend_offsets=sharded_offsets,
                tp_group=self.tp_group,
                dp_cp_group=metadata["dp_cp_group"],
            )
        }


class LinearWithFrozenWeight(torch.autograd.Function):
    """Linear operator that does not calculate gradient for weight.
    This op and LinearWithGradAccumulationAndAsyncCommunication performs
    mathematically-identical forward and DGRAD.

    Conceptually this op is the same as torch.nn.functional.linear with
    weight.requires_grad==False, but in experiments they are not identical
    mathematically."""

    @staticmethod
    @custom_fwd
    def forward(ctx, input, weight, bias, allreduce_dgrad, tp_group, output_dtype):
        """Forward with frozen weight."""
        ctx.save_for_backward(weight)
        ctx.allreduce_dgrad = allreduce_dgrad
        ctx.tp_group = tp_group
        ctx.input_dtype = input.dtype
        return _linear_forward(input, weight, bias, output_dtype)

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_output):
        """Backward with frozen weight."""
        (weight,) = ctx.saved_tensors
        grad_output = grad_output.to(ctx.input_dtype)
        if grad_output.dim() > 2:
            # Work around PyTorch matmul not folding some size-1 leading dims to mm.
            # Remove this once https://github.com/pytorch/pytorch/issues/186148 is fixed.
            grad_output_2d = grad_output.reshape(-1, grad_output.size(-1))
            grad_input = grad_output_2d.matmul(weight)
            grad_input = grad_input.reshape(*grad_output.shape[:-1], weight.size(1))
        else:
            grad_input = grad_output.matmul(weight)

        if ctx.allreduce_dgrad:
            # All-reduce. Note: here async and sync are effectively the same.
            torch.distributed.all_reduce(grad_input, group=ctx.tp_group)

        return grad_input, None, None, None, None, None


def _linear_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    output_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    """Run a linear GEMM with an optional output dtype distinct from its input dtype."""
    if output_dtype is None or output_dtype == input.dtype:
        output = torch.matmul(input, weight.t())
        if bias is not None:
            output = output + bias
        return output

    # Deferred to avoid a circular import: transformer_engine imports tensor-parallel layers.
    from megatron.core.extensions.transformer_engine import te_general_gemm

    if te_general_gemm is None:
        raise RuntimeError(
            "A mixed-precision linear output requires Transformer Engine general_gemm."
        )

    input_shape = input.shape
    input_2d = input.reshape(-1, input_shape[-1])
    output = torch.empty(
        (*input_shape[:-1], weight.size(0)), dtype=output_dtype, device=input.device
    )
    # Cross entropy transforms FP32 logits in place. Have TE write through a 2-D view of
    # the final-shaped allocation, then return the owning tensor rather than that view.
    # cuBLASLt reads the bias in the output dtype, and TE >= 2.21 rejects any other bias dtype.
    te_general_gemm(
        weight,
        input_2d,
        out_dtype=output_dtype,
        layout="TN",
        out=output.view(-1, weight.size(0)),
        bias=None if bias is None else bias.to(output_dtype),
    )
    return output


def linear_with_frozen_weight(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    gradient_accumulation_fusion: bool,
    allreduce_dgrad: bool,
    sequence_parallel: bool,
    tp_group: Optional[torch.distributed.ProcessGroup],
    grad_output_buffer: Optional[List[torch.Tensor]] = None,
    wgrad_deferral_limit: None = None,
    gtp_remat_size: int = 1,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Linear layer execution with weight.requires_grad == False.

    This function handles linear layers with weight frozen (untrainable).
    In the forward, it only saves weight and does not save input activations.
    In the backward, it does not perform weight gradient calculation, or
    weight gradient allreduce.

    Args:

    input (torch.Tensor required): input like torch.nn.functional.linear

    weight (torch.Tensor required): weight like torch.nn.functional.linear

    bias (torch.Tensor optional): bias like torch.nn.functional.linear

    gradient_accumulation_fusion (bool required): dummy argument, used to
    keep the API unified between all forward implementation functions.

    allreduce_dgrad (bool, required): Do the allreduce of input gradients.
        Here, async and sync allreduce are the same. If sequence_parallel is
        True, this must be False, as no all reduce is performed.

    sequence_parallel (bool required): Indicates that sequence
        parallelism is used and thus in the forward pass the input is
        all gathered, and the backward pass the input gradients are
        reduce scattered.

    tp_group (torch.distributed.ProcessGroup): The process group to use for tensor
                                                       parallel operations.

    grad_output_buffer (List[torch.Tensor] optional): dummy argument, used to
    keep the API unified between all forward implementation functions.

    wgrad_deferral_limit (int optional): dummy argument, used to
    keep the API unified between all forward implementation functions.

    gtp_remat_size (int): GTP shard count. When > 1 the weight is GTP-sharded and must be
    all-gathered to its full shape before the matmul, mirroring the trainable path.
    Defaults to 1 (no-op) for the common non-GTP / non-sharded case.

    output_dtype (torch.dtype optional): Optional GEMM output dtype. A dtype different from
        the input dtype requires Transformer Engine ``general_gemm``.
    """

    assert grad_output_buffer is None, (
        "grad_output_buffer kwarg is only supported with "
        "linear_with_grad_accumulation_and_async_allreduce"
    )

    assert wgrad_deferral_limit is None, (
        "This arg is only supported with " "linear_with_grad_accumulation_and_async_allreduce"
    )

    tp_group = get_tensor_model_parallel_group_if_none(tp_group)

    if sequence_parallel:
        input = gather_from_sequence_parallel_region(
            input, tensor_parallel_output_grad=True, group=tp_group
        )
    else:
        input = input

    if gtp_remat_size > 1:
        weight = weight.all_gather_and_prefetch(fwd=True)

    args = [input, weight, bias, allreduce_dgrad, tp_group, output_dtype]

    return LinearWithFrozenWeight.apply(*args)


def _wgrad_gemm(out, grad_output, total_input, accumulate=False):
    """Weight-gradient GEMM into ``out``, which may be wider than the inputs (bf16 -> fp32).

    ``accumulate=True`` adds into ``out`` rather than overwriting it, which lets a weight that is
    consumed several times in one backward build its total wgrad in place -- no second buffer, and
    the first consume (``accumulate=False``) doubles as the zero-fill.

    Returns ``out``, filled with the weight gradient.
    """
    # Import here to avoid circular import
    from megatron.core.extensions.transformer_engine import te_general_gemm

    if te_general_gemm is not None:
        # torch.matmul cannot widen via out=, so TE's GEMM does the mixed-precision output.
        te_general_gemm(
            total_input,
            grad_output,
            out_dtype=out.dtype,
            layout="NT",
            out=out,
            grad=True,
            accumulate=accumulate,
        )
    elif accumulate:
        # matmul rejects an out= of a different dtype, so land in the compute dtype and add.
        out.add_(grad_output.t().matmul(total_input))
    else:
        # matmul rejects an out= of a different dtype, so land in the compute dtype and cast.
        out.copy_(grad_output.t().matmul(total_input))
    return out


class LinearWithGradAccumulationAndAsyncCommunication(torch.autograd.Function):
    """See linear_with_grad_accumulation_and_async_allreduce"""

    @staticmethod
    @custom_fwd
    def forward(
        ctx,
        input,
        weight,
        bias,
        gradient_accumulation_fusion,
        allreduce_dgrad,
        sequence_parallel,
        grad_output_buffer,
        wgrad_deferral_limit,
        tp_group,
        gtp_remat_size,
        output_dtype,
    ):
        """Forward."""
        if gradient_accumulation_fusion and hasattr(weight, "main_grad"):
            main_grad = weight.main_grad
        else:
            main_grad = None
        ctx.save_for_backward(input, weight)

        if gtp_remat_size > 1:
            weight = weight.all_gather_and_prefetch(fwd=True)

        # We can't save main_grad in save_for_backward as this module would be
        # reused across layers like MTP logits. So, to prevent in-place modification
        # checks we save the tensor in ctx.
        ctx.main_grad = main_grad
        ctx.use_bias = bias is not None
        ctx.gradient_accumulation_fusion = gradient_accumulation_fusion
        ctx.allreduce_dgrad = allreduce_dgrad
        ctx.sequence_parallel = sequence_parallel
        ctx.wgrad_deferral_limit = wgrad_deferral_limit
        ctx.grad_output_buffer = grad_output_buffer
        ctx.tp_group = tp_group
        ctx.gtp_remat_size = gtp_remat_size
        ctx.input_dtype = input.dtype

        if sequence_parallel:
            dim_size = list(input.size())
            dim_size[0] = dim_size[0] * tp_group.size()

            all_gather_buffer = get_global_memory_buffer().get_tensor(dim_size, input.dtype, "mpu")
            dist_all_gather_func(all_gather_buffer, input, group=tp_group)
            total_input = all_gather_buffer
        else:
            total_input = input

        return _linear_forward(total_input, weight, bias, output_dtype)

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_output):
        """Backward."""
        input, weight = ctx.saved_tensors
        main_grad = ctx.main_grad
        use_bias = ctx.use_bias
        # TE owns only the forward GEMM here; Megatron retains the backward contract.
        # Cast dY to the input dtype to match the legacy FP32-logit-cast backward path.
        grad_output = grad_output.to(ctx.input_dtype)

        # GTP: re-gather weight for dgrad
        if ctx.gtp_remat_size > 1:
            sharded_weight = weight
            weight = sharded_weight.all_gather_and_prefetch_bwd()
            ctx.gradient_accumulation_fusion = False

        grad_output_buffer = ctx.grad_output_buffer
        wgrad_deferral_limit = ctx.wgrad_deferral_limit
        handle = None
        tp_group = ctx.tp_group

        if ctx.gradient_accumulation_fusion:
            weight.main_grad = main_grad

        wgrad_compute = True
        if grad_output_buffer is not None:
            if wgrad_deferral_limit == 0 or len(grad_output_buffer) < wgrad_deferral_limit:
                grad_output_buffer.append(grad_output)
                wgrad_compute = False

        if wgrad_compute:
            if ctx.sequence_parallel:
                dim_size = list(input.size())
                dim_size[0] = dim_size[0] * tp_group.size()

                all_gather_buffer = get_global_memory_buffer().get_tensor(
                    dim_size, input.dtype, "mpu"
                )
                handle = dist_all_gather_func(
                    all_gather_buffer, input, group=tp_group, async_op=True
                )

                # Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
                # gather is scheduled before the input gradient computation
                total_input = all_gather_buffer
            else:
                total_input = input
        grad_input = grad_output.matmul(weight)

        if ctx.sequence_parallel and wgrad_compute:
            # pylint: disable=possibly-used-before-assignment
            handle.wait()

        if wgrad_compute:
            grad_output, total_input = prepare_input_tensors_for_wgrad_compute(
                grad_output, total_input
            )

        if ctx.allreduce_dgrad:
            # Asynchronous all-reduce
            handle = torch.distributed.all_reduce(grad_input, group=tp_group, async_op=True)
            # Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
            # all-reduce is scheduled before the weight gradient computation

        if ctx.sequence_parallel:
            assert not ctx.allreduce_dgrad
            dim_size = list(input.size())
            sub_grad_input = torch.empty(
                dim_size, dtype=input.dtype, device=torch.cuda.current_device(), requires_grad=False
            )
            # reduce_scatter
            handle = dist_reduce_scatter_func(
                sub_grad_input, grad_input, group=tp_group, async_op=True
            )
            # Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
            # reduce scatter is scheduled before the weight gradient computation

        if ctx.gradient_accumulation_fusion:
            if wgrad_compute:
                # In case of Megatron-FSDP, need to create main grad buffers in-place
                if hasattr(weight, "__fsdp_param__"):
                    weight.main_grad = weight.get_main_grad()
                    _wgrad_gemm(weight.main_grad, grad_output, total_input)
                else:
                    if weight.main_grad.dtype == torch.float32:
                        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(
                            total_input, grad_output, weight.main_grad
                        )
                    elif weight.main_grad.dtype in (torch.float16, torch.bfloat16):
                        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16(
                            total_input, grad_output, weight.main_grad
                        )
                    else:
                        raise RuntimeError(
                            "Unsupported gradient type for gradient accumulation fusion"
                        )

            if hasattr(weight, "grad_added_to_main_grad"):
                weight.grad_added_to_main_grad = True
                grad_weight = None
            else:
                grad_weight = None
        elif ctx.gtp_remat_size > 1 and sharded_weight.main_grad.dtype != total_input.dtype:
            # Fusion is off for GTP (main_grad is SHARDED, the GEMM output is not), so the wgrad
            # takes three hops, and get_wgrad_tensor() types it from main_grad:
            #
            #                                          epilogue     RS       accum
            #   --accumulate-allreduce-grads-in-fp32     fp32  --->  fp32 --->  fp32   <- here
            #   --grad-reduce-in-bf16                    bf16  --->  bf16 --->  bf16   <- else
            #
            # This branch widens the epilogue to main_grad's dtype, so the RS no longer rounds
            # across ranks before the fp32 accum sees the value.
            wgrad_buf = sharded_weight.get_wgrad_tensor()
            grad_weight = _wgrad_gemm(
                wgrad_buf,
                grad_output,
                total_input,
                accumulate=sharded_weight.record_wgrad_consume(wgrad_buf),
            )
        else:
            if ctx.gtp_remat_size > 1 and sharded_weight.use_zero_copy_wgrad(grad_output.dtype):
                # GTP: write the wgrad straight into the reduce-scatter send buffer.
                grad_weight = sharded_weight.get_wgrad_tensor()
                # Consume the flag here too or this path never collapses; keep plain matmul
                # otherwise, so the kernel is unchanged for every other GTP weight.
                if sharded_weight.record_wgrad_consume(grad_weight):
                    _wgrad_gemm(grad_weight, grad_output, total_input, accumulate=True)
                else:
                    torch.matmul(grad_output.t(), total_input, out=grad_weight)
            else:
                grad_weight = grad_output.t().matmul(total_input)
        grad_bias = grad_output.sum(dim=0) if use_bias else None

        # GTP: reduce-scatter wgrad
        if ctx.gtp_remat_size > 1 and grad_weight is not None:
            grad_weight = sharded_weight.wgrad_reduce_scatter(grad_weight)

        if ctx.sequence_parallel:
            handle.wait()
            # Need to return None's as gradient has to flow for all the input arguments
            # provided during forward
            return (
                sub_grad_input,
                grad_weight,
                grad_bias,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        if ctx.allreduce_dgrad:
            handle.wait()

        return grad_input, grad_weight, grad_bias, None, None, None, None, None, None, None, None


def linear_with_grad_accumulation_and_async_allreduce(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    gradient_accumulation_fusion: bool,
    allreduce_dgrad: bool,
    sequence_parallel: bool,
    grad_output_buffer: Optional[List[torch.Tensor]] = None,
    wgrad_deferral_limit: Optional[int] = 0,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    gtp_remat_size: int = 1,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Linear layer execution with asynchronous communication and
    gradient accumulation fusion in backprop.

    This has the option to accumulate the result of backprop
    calculation into an existing gradient buffer, preventing the need
    to do an additional addition kernel after the gradient
    calculation.

    Additionally, the tensor parallel all reduce of the input
    gradients can be done asynchronously with the calculation of
    the weight gradients.

    In the case of sequence parallelism, the reduce scatter of the
    input gradients is done asynchronously with the calculation of the
    weight gradients.

    Use of this module requires that the environment variable
    CUDA_DEVICE_MAX_CONNECTIONS=1. There are a few collective
    operations, noted in the code, that should be scheduled before
    compute kernels to overlap the communication with the computation,
    which is necessary for a speedup but not for correctness so that
    ordering isn't imposed by the scheduler. Setting
    CUDA_DEVICE_MAX_CONNECTIONS=1 forces the kernels to be scheduled
    in the order they are called.

    Args:
        input (torch.Tensor required): input like torch.nn.functional.linear

        weight (torch.Tensor required): weight like torch.nn.functional.linear

        bias (torch.Tensor optional): bias like torch.nn.functional.linear

        gradient_accumulation_fusion (bool required): Perform the gradient
            accumulation fusion, requires the custom CUDA extension
            fused_weight_gradient_mlp_cuda module. To use
            gradient_accumulation_fusion you must install APEX with
            --cpp_ext and --cuda_ext. For example: "pip install
            --global-option=\"--cpp_ext\" --global-option=\"--cuda_ext .\"
            " Note that the extension requires CUDA>=11. Otherwise, you
            must turn off gradient accumulation fusion."

        allreduce_dgrad (bool required): Do the allreduce of input gradients.
            The allreduce is done asynchronously with the computation of weight
            gradients. If sequence_parallel is True, this must be
            False, as no all reduce is performed.

        sequence_parallel (bool required): Indicates that sequence
            parallelism is used and thus in the forward pass the input is
            all gathered, and the backward pass the input gradients are
            reduce scattered.

        tp_group (torch.distributed.ProcessGroup required): The process group to use for tensor
                                                   parallel operations.

        grad_output_buffer (List[torch.Tensor] optional): Buffer used to save
            output gradients when embedding table wgrad compute is deferred.
            Defaults to None.

        wgrad_deferral_limit (int optional): Limit on the number of
            micro-batches for which embedding weight gradient GEMM should be
            deferred. Disable by setting this to 0. Defaults to 0.

        output_dtype (torch.dtype optional): Optional GEMM output dtype. A dtype different from
            the input dtype requires Transformer Engine ``general_gemm``.
    """

    tp_group = get_tensor_model_parallel_group_if_none(tp_group)

    args = [
        input,
        weight,
        bias,
        gradient_accumulation_fusion,
        allreduce_dgrad,
        sequence_parallel,
        grad_output_buffer,
        wgrad_deferral_limit,
        tp_group,
        gtp_remat_size,
        output_dtype,
    ]

    if not linear_with_grad_accumulation_and_async_allreduce.warned:
        if os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") != "1":
            if sequence_parallel:
                warnings.warn(
                    "When using sequence parallelism it is recommended to set the "
                    "environment variable CUDA_DEVICE_MAX_CONNECTIONS to 1 for "
                    "maximum speedup"
                )
                linear_with_grad_accumulation_and_async_allreduce.warned = True

            if allreduce_dgrad:
                warnings.warn(
                    "When using async grad allreduce it is recommended to set the "
                    "environment variable CUDA_DEVICE_MAX_CONNECTIONS to 1 for "
                    "maximum speedup"
                )
                linear_with_grad_accumulation_and_async_allreduce.warned = True

    if gtp_remat_size > 1 and weight.requires_grad:
        weight.record_wgrad_forward()
    return LinearWithGradAccumulationAndAsyncCommunication.apply(*args)


linear_with_grad_accumulation_and_async_allreduce.warned = False


_lm_head_chunking_messages = set()


def log_lm_head_chunking_once(message: str) -> None:
    """Say once whether, and if not why not, an LM head runs chunked.

    ``lm_head_loss_num_chunks`` is validated when the config is built, but some conditions are
    only known at run time; without this a head that fell back would be indistinguishable in
    the log from one that is chunked.
    """
    if message not in _lm_head_chunking_messages:
        _lm_head_chunking_messages.add(message)
        log_single_rank(logger, logging.INFO, message)


def lm_head_chunk_bounds(seq_len: int, num_chunks: int) -> List[Tuple[int, int]]:
    """Split ``range(seq_len)`` into at most ``num_chunks`` contiguous [start, end) slices."""
    num_chunks = max(1, min(num_chunks, seq_len))
    step = -(-seq_len // num_chunks)
    return [(start, min(start + step, seq_len)) for start in range(0, seq_len, step)]


class LinearCrossEntropyChunked(torch.autograd.Function):
    """Output projection fused with its loss, projected one sequence chunk at a time.

    The plain path materialises the logits of the whole sequence, [s, b, vocab], and their
    gradient. Here the weight is obtained once, exactly as in
    ``LinearWithGradAccumulationAndAsyncCommunication.forward``, and each chunk of the sequence
    is then projected, scored by ``chunk_loss_fn`` and differentiated back to its logits before
    the next chunk is projected. The logits therefore only ever exist for one chunk. Their
    gradient is kept for the whole sequence, in the input dtype, and backward hands it to the
    unchanged linear backward as its ``grad_output``. So the weight is gathered once per
    direction and the weight gradient is computed and accumulated by a single backward call,
    as for the plain path. For a frozen weight, each logits gradient is instead projected back
    to the hidden dimension immediately. Only that input gradient is retained, without the
    weight or input activations. Its tensor-parallel reduction still runs during backward.
    Sequence-parallel communication wraps this function, as for the plain frozen head.

    The gradient to the logits is computed during forward, so the gradient of the final loss
    with respect to the returned per-token loss must be known there: ``upstream``. Backward
    checks the gradient that arrives against it.
    """

    # Verify the first few backward calls outside CUDA graph capture, then stop: the comparison
    # synchronises with the GPU.
    checks_left = 8

    @staticmethod
    @custom_fwd
    def forward(
        ctx,
        input,
        weight,
        bias,
        gradient_accumulation_fusion,
        allreduce_dgrad,
        sequence_parallel,
        tp_group,
        gtp_remat_size,
        output_dtype,
        upstream,
        chunk_loss_fn,
        num_chunks,
    ):
        """Return the per-token loss, [b, s].

        With sequence parallelism ``input`` is this rank's slice of the sequence. It is gathered
        once, as in the plain forward, and the chunks run over the gathered sequence, so ``s`` and
        the chunk bounds refer to the full sequence, like the labels do.

        Args beyond the plain linear's:
            upstream: Gradient of the final loss w.r.t. the returned loss, [b, s]. None when no
                gradient is needed (evaluation): the chunks are then only scored.
            chunk_loss_fn: ``(logits, start, end) -> loss``, with logits [end - start, b, vocab]
                and loss [b, end - start].
            num_chunks: Number of sequence chunks.
        """
        # Same bookkeeping as LinearWithGradAccumulationAndAsyncCommunication.forward, whose
        # backward this function reuses.
        ctx.frozen_weight = not weight.requires_grad
        if not ctx.frozen_weight and gradient_accumulation_fusion and hasattr(weight, "main_grad"):
            main_grad = weight.main_grad
        else:
            main_grad = None
        if not ctx.frozen_weight:
            ctx.save_for_backward(input, weight)

        if gtp_remat_size > 1:
            weight = weight.all_gather_and_prefetch(fwd=True)

        ctx.main_grad = main_grad
        ctx.use_bias = bias is not None
        ctx.gradient_accumulation_fusion = gradient_accumulation_fusion
        ctx.allreduce_dgrad = allreduce_dgrad
        ctx.sequence_parallel = sequence_parallel
        ctx.wgrad_deferral_limit = None
        ctx.grad_output_buffer = None
        ctx.tp_group = tp_group
        ctx.gtp_remat_size = gtp_remat_size
        ctx.input_dtype = input.dtype

        if sequence_parallel:
            dim_size = list(input.size())
            dim_size[0] = dim_size[0] * tp_group.size()
            total_input = get_global_memory_buffer().get_tensor(dim_size, input.dtype, "mpu")
            dist_all_gather_func(total_input, input, group=tp_group)
        else:
            total_input = input

        if (
            ctx.frozen_weight
            and (output_dtype is None or output_dtype == input.dtype)
            and input.dtype != torch.float64
            and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and torch.is_autocast_enabled(input.device.type)
        ):
            # Autocast does not cache frozen weights. Reuse its GEMM dtype across
            # this call's chunks, without retaining a cast after the forward.
            # Mixed-output TE GEMMs must keep their original operands.
            weight = weight.to(torch.get_autocast_dtype(input.device.type))

        losses = []
        dlogits = None
        grad_input = None
        for start, end in lm_head_chunk_bounds(total_input.shape[0], num_chunks):
            logits = _linear_forward(total_input[start:end], weight, bias, output_dtype)
            if upstream is None:
                losses.append(chunk_loss_fn(logits, start, end))
                continue
            with torch.enable_grad():
                logits.requires_grad_(True)
                loss = chunk_loss_fn(logits, start, end)
                (grad,) = torch.autograd.grad(loss, logits, upstream[:, start:end].to(loss.dtype))
            if ctx.frozen_weight:
                if grad_input is None:
                    grad_input = torch.empty(
                        total_input.shape, dtype=input.dtype, device=input.device
                    )
                # Match LinearWithFrozenWeight: round the logits derivative before the GEMM.
                # Compute while the forward's weight is available, so backward needs neither
                # the weight nor a full sequence-by-vocabulary derivative allocation.
                # An out= GEMM would bypass autocast, unlike the ordinary frozen backward.
                grad_input[start:end].view(-1, weight.size(1)).copy_(
                    grad.to(input.dtype).reshape(-1, grad.size(-1)).matmul(weight)
                )
            else:
                if dlogits is None:
                    dlogits = torch.empty(
                        (total_input.shape[0], *grad.shape[1:]),
                        dtype=input.dtype,
                        device=grad.device,
                    )
                # Casts to the input dtype, which the linear backward would otherwise do itself.
                dlogits[start:end].copy_(grad)
            losses.append(loss.detach())
            del logits, loss, grad

        # Not through save_for_backward: these are dropped as soon as backward has read them,
        # rather than when the graph is freed.
        ctx.dlogits = dlogits
        ctx.grad_input = grad_input
        ctx.upstream = upstream
        return torch.cat(losses, dim=1)

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_loss):
        """Return the precomputed frozen dX, or run the plain trainable linear backward."""
        dlogits, upstream = ctx.dlogits, ctx.upstream
        grad_input = ctx.grad_input
        ctx.dlogits = None
        ctx.grad_input = None
        ctx.upstream = None
        if dlogits is None and grad_input is None:
            raise RuntimeError("LinearCrossEntropyChunked: backward without a forward gradient.")
        cls = LinearCrossEntropyChunked
        if cls.checks_left > 0 and not torch.cuda.is_current_stream_capturing():
            cls.checks_left -= 1
            if not torch.allclose(grad_loss.to(upstream.dtype), upstream, rtol=1e-4, atol=0.0):
                raise RuntimeError(
                    "Chunked LM head: the gradient that reached the per-token loss differs from "
                    "the one its forward used. The loss is not reduced the way the chunked head "
                    "assumes; set lm_head_loss_num_chunks back to 1."
                )
        if ctx.frozen_weight:
            if ctx.allreduce_dgrad:
                torch.distributed.all_reduce(grad_input, group=ctx.tp_group)
            grad_weight, grad_bias = None, None
        else:
            grad_input, grad_weight, grad_bias, *_ = (
                LinearWithGradAccumulationAndAsyncCommunication.backward(ctx, dlogits)
            )
        return (grad_input, grad_weight, grad_bias) + (None,) * 9


class ColumnParallelLinear(torch.nn.Module):
    """Linear layer with column parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along
    its second dimension as A = [A_1, ..., A_p].

    Args:
        input_size:
            first dimension of matrix A.
        output_size:
            second dimension of matrix A.
        bias:
            If true, add bias
        gather_output:
            If true, call all-gather on output and make Y available to all GPUs,
            otherwise, every GPU will have its output which is Y_i = XA_i
        init_method:
            method to initialize weights. Note that bias is always set to zero.
        stride:
            For the strided linear layers.
        keep_master_weight_for_test:
            This was added for testing and should be set to False. It
            returns the master weights used for initialization.
        skip_bias_add:
            If True, do not add the bias term, instead return it to be added by the
            caller. This enables performance optimizations where bias can be fused with other
            elementwise operations.
        skip_weight_param_allocation:
            If True, weight parameter is not allocated and must be passed
            as a keyword argument `weight` during the forward pass. Note that this does not
            affect bias, which will be allocated if bias is True. Defaults to False.
        embedding_activation_buffer:
            This buffer holds the input activations of the final embedding
            linear layer on the last pipeline stage when defer_embedding_wgrad_compute is enabled.
        grad_output_buffer:
            This buffer holds the gradient outputs of the final embedding linear
            layer on the last pipeline stage when defer_embedding_wgrad_compute is enabled.
        is_expert:
            If True, the layer is treated as an MoE expert layer.
        config:
            ModelParallelConfig object
        tp_comm_buffer_name:
            Communication buffer name is not used in non-Transformer-Engine modules.
        disable_grad_reduce:
            If True, reduction of output gradients across tensor-parallel ranks
            will be disabled. Defaults to False. This feature is used by Lora Adapter in Nemo to
            delay and fuse reduction along with other gradients for performance optimization.
        output_dtype:
            Optional dtype for the GEMM output. When it differs from the input dtype,
            Transformer Engine ``general_gemm`` is used.
        pg_collection:
            Optional process group collection. Used to resolve the generalized tensor
            parallel remat group; falls back to the global parallel state when omitted.
    """

    def __init__(
        self,
        input_size,
        output_size,
        *,
        config: ModelParallelConfig,
        init_method: Callable,
        bias=True,
        gather_output=False,
        stride=1,
        keep_master_weight_for_test=False,
        skip_bias_add=False,
        skip_weight_param_allocation: bool = False,
        embedding_activation_buffer: Optional[List[torch.Tensor]] = None,
        grad_output_buffer: Optional[List[torch.Tensor]] = None,
        is_expert: bool = False,
        tp_comm_buffer_name: Optional[str] = None,  # Not used
        disable_grad_reduce: bool = False,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: str | None = None,
        output_dtype: Optional[torch.dtype] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        super(ColumnParallelLinear, self).__init__()

        # Keep input parameters
        self.input_size = input_size
        self.output_size = output_size
        self.gather_output = gather_output
        # Divide the weight matrix along the last dimension.
        self.skip_bias_add = skip_bias_add
        self.is_expert = is_expert
        self.expert_parallel = config.expert_model_parallel_size > 1
        self.embedding_activation_buffer = embedding_activation_buffer
        self.grad_output_buffer = grad_output_buffer
        self.config = config
        self.disable_grad_reduce = disable_grad_reduce
        self.tp_group = tp_group
        self.output_dtype = output_dtype

        self.tp_group = get_tensor_model_parallel_group_if_none(
            self.tp_group, is_expert=self.is_expert
        )
        world_size = get_pg_size(self.tp_group)
        rank = get_pg_rank(self.tp_group)
        self.explicit_expert_comm = self.is_expert and (world_size > 1 or self.expert_parallel)
        use_expert_pgs = self.is_expert and (
            self.expert_parallel
            or self.config.expert_tensor_parallel_size != self.config.tensor_model_parallel_size
            or self.config.expert_gtp_weight_remat_size != self.config.gtp_weight_remat_size
        )
        self.output_size_per_partition = divide(output_size, world_size)

        # Parameters.
        # Note: torch.nn.functional.linear performs XA^T + b and as a result
        # we allocate the transpose.
        # Initialize weight.
        if not skip_weight_param_allocation:
            if config.use_cpu_initialization:
                self.weight = Parameter(
                    torch.empty(
                        self.output_size_per_partition, self.input_size, dtype=config.params_dtype
                    )
                )
                if config.perform_initialization:
                    self.master_weight = _initialize_affine_weight_cpu(
                        self.weight,
                        self.output_size,
                        self.input_size,
                        self.output_size_per_partition,
                        0,
                        init_method,
                        stride=stride,
                        return_master_weight=keep_master_weight_for_test,
                        rank=rank,
                        world_size=world_size,
                    )
                else:
                    set_tensor_model_parallel_attributes(
                        tensor=self.weight, is_parallel=True, dim=0, stride=stride
                    )
            else:
                self.weight = Parameter(
                    torch.empty(
                        self.output_size_per_partition,
                        self.input_size,
                        device=torch.cuda.current_device(),
                        dtype=config.params_dtype,
                    )
                )
                if config.perform_initialization:
                    _initialize_affine_weight_gpu(
                        self.weight,
                        init_method,
                        partition_dim=0,
                        stride=stride,
                        is_expert=self.is_expert,
                    )
                else:
                    set_tensor_model_parallel_attributes(
                        tensor=self.weight, is_parallel=True, dim=0, stride=stride
                    )

            setattr(self.weight, "allreduce", not use_expert_pgs)
        else:
            self.weight = None

        self.gtp_remat_size = 1
        gtp_remat_group = resolve_gtp_remat_group(pg_collection, self.is_expert)
        if gtp_remat_group is not None and gtp_remat_group.size() > 1:
            from megatron.core.tensor_parallel.gtp_api import wrap_module_params_gtp

            wrap_module_params_gtp(
                self,
                ["weight"],
                gtp_remat_group,
                # Expert weights replicate over EXPERT dp; dense over dp_cp.
                replica_group=getattr(
                    pg_collection, "expt_dp" if self.is_expert else "dp_cp", None
                ),
            )
            self.gtp_remat_size = gtp_remat_group.size()

        if bias:
            if config.use_cpu_initialization:
                self.bias = Parameter(
                    torch.empty(self.output_size_per_partition, dtype=config.params_dtype)
                )
            else:
                self.bias = Parameter(
                    torch.empty(
                        self.output_size_per_partition,
                        device=torch.cuda.current_device(),
                        dtype=config.params_dtype,
                    )
                )
            set_tensor_model_parallel_attributes(self.bias, True, 0, stride)
            if config.perform_initialization:
                # Always initialize bias to zero.
                with torch.no_grad():
                    self.bias.zero_()
            setattr(self.bias, "allreduce", not use_expert_pgs)
        else:
            self.register_parameter("bias", None)

        self.use_inference_optimized_all_gather = (
            getattr(config, 'transformer_impl', None) == 'inference_optimized'
        )

        self.sequence_parallel = config.sequence_parallel
        if self.sequence_parallel and world_size <= 1:
            warnings.warn(
                "`sequence_parallel` is set to `True`, but tensor model parallel size "
                f"is {world_size}. Disabling sequence parallel."
            )
            self.sequence_parallel = False

        self.allreduce_dgrad = (
            world_size > 1 and not self.sequence_parallel and not self.disable_grad_reduce
        )

        if config.gradient_accumulation_fusion and not _grad_accum_fusion_available:
            raise RuntimeError(
                "ColumnParallelLinear was called with gradient_accumulation_fusion set "
                "to True but the custom CUDA extension fused_weight_gradient_mlp_cuda "
                "module is not found. To use gradient_accumulation_fusion you must "
                "install APEX with --cpp_ext and --cuda_ext. For example: "
                'pip install --global-option="--cpp_ext" --global-option="--cuda_ext ." '
                "Note that the extension requires CUDA>=11. Otherwise, you must turn off "
                "gradient accumulation fusion."
            )
        self.gradient_accumulation_fusion = config.gradient_accumulation_fusion

        if self.allreduce_dgrad and self.sequence_parallel:
            raise RuntimeError(
                "`allreduce_dgrad` and `sequence_parallel` cannot be enabled at the same time."
            )

        # Hook adding a default empty _extra_state for state dict
        self._register_load_state_dict_pre_hook(
            lambda state_dict, prefix, *args, **kwargs: state_dict.setdefault(
                f"{prefix}_extra_state"
            )
        )

    def _forward_impl(self, input, weight, *args, **kwargs):
        if not weight.requires_grad:
            return linear_with_frozen_weight(input, weight, *args, **kwargs)
        else:
            return linear_with_grad_accumulation_and_async_allreduce(input, weight, *args, **kwargs)

    def supports_chunked_loss(
        self, weight: Optional[torch.Tensor] = None, runtime_gather_output: Optional[bool] = None
    ) -> bool:
        """Whether ``forward_chunked_loss`` covers this layer's configuration."""
        weight = self.weight if weight is None else weight
        gather_output = (
            self.gather_output if runtime_gather_output is None else runtime_gather_output
        )
        offloading = self.config._cpu_offloading_context
        return (
            weight is not None
            # Frozen heads only prepare dX, without differentiating bias.
            # Keep GTP's gathered-weight lifetime on its existing plain path.
            and (
                weight.requires_grad
                or (self.gtp_remat_size == 1 and (self.bias is None or self.skip_bias_add))
            )
            and not self.explicit_expert_comm
            and not self.config.defer_embedding_wgrad_compute
            and not (offloading is not None and offloading.inside_context)
            # The loss is not a vocabulary partition that could be gathered.
            and not (gather_output and self.tp_group.size() > 1)
            # A forward hook is given this layer's output and may need the logits (cached-logits
            # distillation and logits saving do); the chunked head would hand it the loss.
            and not self._forward_hooks
            and not torch.nn.modules.module._global_forward_hooks
        )

    def forward_chunked_loss(
        self,
        input_: torch.Tensor,
        chunk_loss_fn: Callable[[torch.Tensor, int, int], torch.Tensor],
        upstream: Optional[torch.Tensor],
        num_chunks: int,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project ``input_`` and score it with ``chunk_loss_fn`` one sequence chunk at a time.

        Equivalent to ``chunk_loss_fn(self.forward(input_)[0], 0, s)`` for a loss that treats
        every token independently, without materialising the logits of the whole sequence. See
        ``LinearCrossEntropyChunked`` for the arguments. Requires ``supports_chunked_loss``.
        Under sequence parallelism ``input_`` is the local slice, and the chunk bounds and the
        returned loss cover the full sequence.

        Dispatches through ``__call__``, like the plain projection, so the layer's forward
        pre-hooks run: the wait on an overlapped parameter all-gather and FSDP's parameter
        unshard are such hooks, and the weight is not current before them.

        Returns:
            The per-token loss, [b, s].
        """
        return self(input_, weight=weight, chunked_loss=(chunk_loss_fn, upstream, num_chunks))

    def _forward_chunked_loss(
        self,
        input_: torch.Tensor,
        weight: torch.Tensor,
        chunk_loss_fn: Callable[[torch.Tensor, int, int], torch.Tensor],
        upstream: Optional[torch.Tensor],
        num_chunks: int,
    ) -> torch.Tensor:
        """``forward`` for a chunked loss; see ``forward_chunked_loss``."""
        assert self.supports_chunked_loss(weight, runtime_gather_output=False)
        bias = self.bias if not self.skip_bias_add else None
        if self.allreduce_dgrad or self.sequence_parallel or self.disable_grad_reduce:
            input_parallel = input_
        else:
            input_parallel = copy_to_tensor_model_parallel_region(input_, group=self.tp_group)
        sequence_parallel = self.sequence_parallel
        if not weight.requires_grad and sequence_parallel:
            # The frozen backward needs no input activations. Let the existing gather's
            # autograd node reduce-scatter dX, exactly as linear_with_frozen_weight does.
            input_parallel = gather_from_sequence_parallel_region(
                input_parallel, tensor_parallel_output_grad=True, group=self.tp_group
            )
            sequence_parallel = False
        if self.gtp_remat_size > 1:
            # One use of the weight and one backward, however many chunks: count it the way
            # linear_with_grad_accumulation_and_async_allreduce does for the plain head, or
            # GTP's gradient accumulation sees a backward without its forward.
            weight.record_wgrad_forward()
        return LinearCrossEntropyChunked.apply(
            input_parallel,
            weight,
            bias,
            self.gradient_accumulation_fusion,
            self.allreduce_dgrad,
            sequence_parallel,
            self.tp_group,
            self.gtp_remat_size,
            self.output_dtype,
            upstream,
            chunk_loss_fn,
            num_chunks,
        )

    def forward(
        self,
        input_: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
        inference_tp_ag_barrier: bool = False,
        output_dtype: Optional[torch.dtype] = None,
        chunked_loss: Optional[tuple] = None,
    ) -> Union[Tuple[torch.Tensor, Optional[torch.Tensor]], torch.Tensor]:
        """Forward of ColumnParallelLinear

        Args:
            input_:
                3D tensor whose order of dimension is [sequence, batch, hidden]
            weight (optional):
                weight tensor to use, compulsory when skip_weight_param_allocation is True.
            runtime_gather_output (bool): Gather output at runtime. Default None means
                `gather_output` arg in the constructor will be used.
            inference_tp_ag_barrier (bool): Synchronizes consecutive AG launched via
                ``multimem_all_gather`` for ``megatron.core.inference`` to prevent
                AG multicast from overwriting the symmetric buffers before TP ranks
                can copy-out the previous AG output. For more information, refer to
                ``barrier_before`` in ``multimem_all_gather``
                (``megatron.core.inference.communication.torch_symm_triton.collectives``).
            output_dtype (torch.dtype, optional): GEMM output dtype for this call.
                Default None means the `output_dtype` arg in the constructor will be used.
            chunked_loss (tuple, optional): ``(chunk_loss_fn, upstream, num_chunks)``, set by
                ``forward_chunked_loss`` only. The projection is then fused with its loss and
                the per-token loss is returned in place of the logits.

        Returns:
            - output
            - bias

            With ``chunked_loss``, the per-token loss, [b, s], alone.

        """
        if weight is None:
            if self.weight is None:
                raise RuntimeError(
                    "weight was not supplied to ColumnParallelLinear forward pass "
                    "and skip_weight_param_allocation is True."
                )
            weight = self.weight
        else:
            # Check the weight passed in is the correct shape
            expected_shape = (self.output_size_per_partition, self.input_size)
            # Deferred to break the tensor_parallel package import cycle (gtp_api ->
            # generalized_tensor_parallelism -> tensor_parallel/__init__ -> layers).
            from megatron.core.tensor_parallel.gtp_api import is_gtp_param

            if weight.shape != expected_shape and not is_gtp_param(weight):
                raise RuntimeError(
                    f"supplied weight's shape is {tuple(weight.shape)}, "
                    f"not {expected_shape} as expected"
                )

        if chunked_loss is not None:
            return self._forward_chunked_loss(input_, weight, *chunked_loss)

        bias = self.bias if not self.skip_bias_add else None

        if (
            self.allreduce_dgrad
            or self.sequence_parallel
            or self.explicit_expert_comm
            or self.disable_grad_reduce
        ):
            input_parallel = input_
        else:
            input_parallel = copy_to_tensor_model_parallel_region(input_, group=self.tp_group)

        if self.config.defer_embedding_wgrad_compute:
            if (
                self.config.wgrad_deferral_limit == 0
                or len(self.embedding_activation_buffer) < self.config.wgrad_deferral_limit
            ):
                self.embedding_activation_buffer.append(input_parallel)

        # Matrix multiply.
        allreduce_dgrad = False if self.explicit_expert_comm else self.allreduce_dgrad

        if self.config._cpu_offloading_context is not None:
            if self.config._cpu_offloading_context.inside_context is True:
                if not HAVE_TE:
                    assert (
                        self.config.cpu_offloading is False
                    ), "CPU Offloading cannot be enabled while TE is not present"
                else:
                    input_parallel.activation_offloading = self.config.cpu_offloading_activations

        output_parallel = self._forward_impl(
            input=input_parallel,
            weight=weight,
            bias=bias,
            gradient_accumulation_fusion=self.gradient_accumulation_fusion,
            allreduce_dgrad=allreduce_dgrad,
            sequence_parallel=False if self.explicit_expert_comm else self.sequence_parallel,
            grad_output_buffer=(
                self.grad_output_buffer if self.config.defer_embedding_wgrad_compute else None
            ),
            wgrad_deferral_limit=(
                self.config.wgrad_deferral_limit
                if self.config.defer_embedding_wgrad_compute
                else None
            ),
            tp_group=self.tp_group,
            gtp_remat_size=self.gtp_remat_size,
            output_dtype=self.output_dtype if output_dtype is None else output_dtype,
        )

        gather_output = self.gather_output
        # Use the runtime gather output if it's set explicitly.
        if runtime_gather_output is not None:
            gather_output = runtime_gather_output

        if gather_output:
            output = self.gather_tensor_parallel_output(
                output_parallel, barrier_before=inference_tp_ag_barrier
            )
        else:
            output = output_parallel
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias

    def gather_tensor_parallel_output(
        self, output_parallel: torch.Tensor, barrier_before: bool = False
    ) -> torch.Tensor:
        """All-gather a partitioned output along the last dimension.

        Args:
            output_parallel: This rank's partition of the output, [..., output_size_per_partition].
            barrier_before: Barrier before the inference-optimized all-gather overwrites the
                shared symmetric buffer. Set it when this gather directly follows another
                all-gather on that buffer. Ignored by the default NCCL all-gather.

        Returns:
            The gathered output, [..., output_size].
        """
        if self.use_inference_optimized_all_gather and InferenceMode.is_active():
            # Deferred to avoid circular import: inference_layers → TE → layers.
            from .inference_layers import inference_all_gather_from_tensor_model_parallel_region

            return inference_all_gather_from_tensor_model_parallel_region(
                output_parallel, self.tp_group, self.config, barrier_before=barrier_before
            )
        return gather_from_tensor_model_parallel_region(output_parallel, group=self.tp_group)

    def backward_dw(self) -> None:
        """Compute weight gradients during the backward pass if delay_wgrad_compute is enabled.

        Not supported - does nothing.
        """
        pass

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 0, bias sharded"""
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            {"weight": 0, "bias": 0},
            sharded_offsets,
            tp_group=self.tp_group,
            dp_cp_group=metadata['dp_cp_group'],
        )

    def set_extra_state(self, state: Any):
        """Extra state is ignored"""

    def get_extra_state(self) -> None:
        """Keep compatibility with TE state dict."""
        return None

    @override
    def extra_repr(self) -> str:
        """Extra context to add to the module's string representation."""
        tp = self.output_size // self.output_size_per_partition
        use_bias = self.bias is not None
        return (
            f"in_features={self.input_size}, "
            f"out_features={self.output_size}, "
            f"bias={use_bias}, "
            f"TP={tp}"
        )


class RowParallelLinear(torch.nn.Module):
    """Linear layer with row parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along its first dimension and X
    along its second dimension. A = transpose([A_1 .. A_p]) X = [X_1, ..., X_p]

    Args:
        input_size:
            first dimension of matrix A.
        output_size:
            second dimension of matrix A.
        bias:
            If true, add bias. Note that bias is not parallelized.
        input_is_parallel:
            If true, we assume that the input is already split across the GPUs
            and we do not split again.
        init_method:
            method to initialize weights. Note that bias is always set to zero.
        stride:
            For the strided linear layers.
        keep_master_weight_for_test:
            This was added for testing and should be set to False. It returns the master weights
            used for initialization.
        skip_bias_add:
            If True, do not add the bias term, instead return it to be added by the
            caller. This enables performance optimizations where bias can be fused with other
            elementwise operations.
        is_expert:
            If True, the layer is treated as an MoE expert layer
        tp_comm_buffer_name:
            Communication buffer name. Not used in non-Transformer-Engine modules.
        config:
            ModelParallelConfig object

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
        stride: int = 1,
        keep_master_weight_for_test: bool = False,
        is_expert: bool = False,
        tp_comm_buffer_name: str | None = None,  # Not used
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: str | None = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        super(RowParallelLinear, self).__init__()

        # Keep input parameters
        self.input_size = input_size
        self.output_size = output_size
        self.input_is_parallel = input_is_parallel
        self.skip_bias_add = skip_bias_add
        self.config = config
        self.is_expert = is_expert
        self.expert_parallel = config.expert_model_parallel_size > 1
        self.gradient_accumulation_fusion = config.gradient_accumulation_fusion
        self.sequence_parallel = config.sequence_parallel
        self.tp_group = tp_group

        if self.sequence_parallel and not self.input_is_parallel:
            raise RuntimeError("To enable `sequence_parallel`, `input_is_parallel` must be `True`")

        # Divide the weight matrix along the last dimension.
        self.tp_group = get_tensor_model_parallel_group_if_none(
            self.tp_group, is_expert=self.is_expert
        )

        world_size = get_pg_size(self.tp_group)
        rank = get_pg_rank(self.tp_group)
        self.explicit_expert_comm = self.is_expert and (world_size > 1 or self.expert_parallel)

        self.input_size_per_partition = divide(input_size, world_size)

        # Parameters.
        # Note: torch.nn.functional.linear performs XA^T + b and as a result
        # we allocate the transpose.
        # Initialize weight.
        if config.use_cpu_initialization:
            self.weight = Parameter(
                torch.empty(
                    self.output_size, self.input_size_per_partition, dtype=config.params_dtype
                )
            )
            if config.perform_initialization:
                self.master_weight = _initialize_affine_weight_cpu(
                    self.weight,
                    self.output_size,
                    self.input_size,
                    self.input_size_per_partition,
                    1,
                    init_method,
                    stride=stride,
                    return_master_weight=keep_master_weight_for_test,
                    params_dtype=config.params_dtype,
                    rank=rank,
                    world_size=world_size,
                )
            else:
                set_tensor_model_parallel_attributes(
                    tensor=self.weight, is_parallel=True, dim=1, stride=stride
                )
        else:
            self.weight = Parameter(
                torch.empty(
                    self.output_size,
                    self.input_size_per_partition,
                    device=torch.cuda.current_device(),
                    dtype=config.params_dtype,
                )
            )
            if config.perform_initialization:
                _initialize_affine_weight_gpu(
                    self.weight,
                    init_method,
                    partition_dim=1,
                    stride=stride,
                    is_expert=self.is_expert,
                )
            else:
                set_tensor_model_parallel_attributes(
                    tensor=self.weight, is_parallel=True, dim=1, stride=stride
                )
        use_expert_pgs = self.is_expert and (
            self.expert_parallel
            or self.config.expert_tensor_parallel_size != self.config.tensor_model_parallel_size
            or self.config.expert_gtp_weight_remat_size != self.config.gtp_weight_remat_size
        )
        setattr(self.weight, "allreduce", not use_expert_pgs)

        self.gtp_remat_size = 1
        gtp_remat_group = resolve_gtp_remat_group(pg_collection, self.is_expert)
        if gtp_remat_group is not None and gtp_remat_group.size() > 1:
            from megatron.core.tensor_parallel.gtp_api import wrap_module_params_gtp

            wrap_module_params_gtp(
                self,
                ["weight"],
                gtp_remat_group,
                # Expert weights replicate over EXPERT dp; dense over dp_cp.
                replica_group=getattr(
                    pg_collection, "expt_dp" if self.is_expert else "dp_cp", None
                ),
            )
            self.gtp_remat_size = gtp_remat_group.size()

        if bias:
            if config.use_cpu_initialization:
                self.bias = Parameter(torch.empty(self.output_size, dtype=config.params_dtype))
            else:
                self.bias = Parameter(
                    torch.empty(
                        self.output_size,
                        device=torch.cuda.current_device(),
                        dtype=config.params_dtype,
                    )
                )

            if config.perform_initialization:
                # Always initialize bias to zero.
                with torch.no_grad():
                    self.bias.zero_()
            setattr(self.bias, "allreduce", not use_expert_pgs)
            setattr(self.bias, "sequence_parallel", self.sequence_parallel)
        else:
            self.register_parameter("bias", None)

        # Hook adding a default empty _extra_state for state dict
        self._register_load_state_dict_pre_hook(
            lambda state_dict, prefix, *args, **kwargs: state_dict.setdefault(
                f"{prefix}_extra_state"
            )
        )

    def _forward_impl(self, input, weight, *args, **kwargs):
        if not weight.requires_grad:
            return linear_with_frozen_weight(input, weight, *args, **kwargs)
        else:
            return linear_with_grad_accumulation_and_async_allreduce(input, weight, *args, **kwargs)

    def forward(self, input_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward of RowParallelLinear

        Args:
            input_: 3D tensor whose order of dimension is [sequence, batch, hidden]

        Returns:
            - output
            - bias
        """

        # Set up backprop all-reduce.
        if self.input_is_parallel:
            input_parallel = input_
        else:
            assert not self.sequence_parallel
            input_parallel = scatter_to_tensor_model_parallel_region(input_, group=self.tp_group)
        # Matrix multiply.
        allreduce_dgrad = False

        if self.config._cpu_offloading_context is not None:
            if self.config._cpu_offloading_context.inside_context is True:
                if not HAVE_TE:
                    assert (
                        self.config.cpu_offloading is False
                    ), "CPU Offloading cannot be enabled while TE is not present"
                else:
                    input_parallel.activation_offloading = self.config.cpu_offloading_activations

        output_parallel = self._forward_impl(
            input=input_parallel,
            weight=self.weight,
            bias=None,
            gradient_accumulation_fusion=self.gradient_accumulation_fusion,
            allreduce_dgrad=allreduce_dgrad,
            sequence_parallel=False,
            tp_group=None,
            grad_output_buffer=None,
            gtp_remat_size=self.gtp_remat_size,
        )

        # All-reduce across all the partitions.
        if self.explicit_expert_comm:
            assert self.skip_bias_add
            output_ = output_parallel
        elif self.sequence_parallel:
            output_ = reduce_scatter_to_sequence_parallel_region(
                output_parallel,
                group=self.tp_group,
                ordered=use_ordered_tp_reduce(self.tp_group, output_parallel.dtype),
            )
        else:
            output_ = reduce_from_tensor_model_parallel_region(
                output_parallel,
                group=self.tp_group,
                ordered=use_ordered_tp_reduce(self.tp_group, output_parallel.dtype),
            )
        if not self.skip_bias_add:
            output = (output_ + self.bias) if self.bias is not None else output_
            output_bias = None
        else:
            output = output_
            output_bias = self.bias
        return output, output_bias

    def backward_dw(self) -> None:
        """Compute weight gradients during the backward pass if delay_wgrad_compute is enabled.

        Not supported - does nothing.
        """
        pass

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 1, bias not sharded"""
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            {"weight": 1},
            sharded_offsets,
            tp_group=self.tp_group,
            dp_cp_group=metadata['dp_cp_group'],
        )

    def set_extra_state(self, state: Any):
        """Extra state is ignored"""

    def get_extra_state(self) -> None:
        """Keep compatibility with TE state dict."""
        return None

    @override
    def extra_repr(self) -> str:
        """Extra context to add to the module's string representation."""
        tp = self.input_size // self.input_size_per_partition
        use_bias = self.bias is not None
        return (
            f"in_features={self.input_size}, "
            f"out_features={self.output_size}, "
            f"bias={use_bias}, "
            f"TP={tp}"
        )
