# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# TODO: Split this file into smaller files.

import copy
import dataclasses
import functools
import gc
import hashlib
import inspect
import logging
import math
import operator
import traceback
import warnings
from collections import defaultdict, namedtuple
from contextlib import ExitStack, nullcontext
from enum import Enum
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Set, Tuple, cast

import torch
from torch.distributed import _coalescing_manager
from torch.distributed.tensor import DTensor, Replicate, Shard

from .mixed_precision import (
    MixedPrecisionPolicy,
    fp8_discard_transpose_cache,
    fp8_get_raw_data,
    fp8_need_transpose_data,
    fp8_need_transpose_data_for_meta_device_init,
    fp8_quantize,
    fp8_set_raw_data,
    get_quantized_model_init_context_cls,
    is_blockwise_float8tensor,
    is_float8tensor,
    is_te_min_version,
)
from .uneven_dtensor import update_uneven_dtensor_chunk_metadata, validate_uneven_dtensor
from .utils import (
    _MODEL_PARALLEL_RNG_TRACKER_NAME,
    FSDPDistributedIndex,
    all_sharding_strategies_in,
    get_global_memory_buffer,
    get_mcore_tensor_parallel_partition_dim,
    get_sharding_strategies_in_use,
    get_sharding_strategy,
    is_mcore_tensor_parallel_duplicated,
    log_single_rank,
    safe_get_rank,
    using_tensor_parallel,
)

logger = logging.getLogger(__name__)


def _same_tensor_view(a: Optional[torch.Tensor], b: torch.Tensor) -> bool:
    if a is None:
        return False
    return (
        a.data_ptr() == b.data_ptr()
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.storage_offset() == b.storage_offset()
    )


try:
    # Default to Megatron-LM FW.
    from megatron.core.distributed.distributed_data_parallel_config import (
        DistributedDataParallelConfig,
    )
    from megatron.core.tensor_parallel import get_cuda_rng_tracker
    from megatron.core.utils import is_submodule

    HAVE_MCORE = True
    logger.info("Detected Megatron Core, using Megatron-FSDP with Megatron.")

except ImportError:
    # Megatron-LM is not installed, use Megatron-FSDP as a standalone module.
    from .distributed_data_parallel_config import DistributedDataParallelConfig
    from .utils import get_cuda_rng_tracker, is_submodule

    HAVE_MCORE = False
    logger.info("Megatron Core is not installed, Megatron-FSDP will run without Megatron Core.")

try:
    from transformer_engine.pytorch.module.base import TransformerEngineBaseModule

    HAVE_TE = True
except Exception:
    HAVE_TE = False

NCCL_ALLOCATOR = None

try:
    # Try to import the MCore NCCL nccl_allocator first.
    # If it fails, try to import the APEX NCCL nccl_allocator.
    import megatron.core.nccl_allocator as nccl_allocator

    NCCL_ALLOCATOR = "MCORE"
except ImportError:
    try:
        import apex.contrib.nccl_allocator as nccl_allocator

        NCCL_ALLOCATOR = "APEX"
    except ImportError:
        nccl_allocator = None

NCCL_MEMORY_POOL = None


def _mem_pool_registration_signature(pool) -> Tuple[int, ...]:
    """Return segment sizes in the order used by ProcessGroupNCCL registration.

    ProcessGroupNCCL sorts a memory-pool snapshot by ``registration_counter``
    and collectively registers every segment in that order.  A different
    number or ordering of segment sizes across ranks can therefore deadlock
    ``register_mem_pool`` before NCCL has a chance to report a useful error.
    Addresses are intentionally excluded: each rank owns a different local
    address, while collective registration requires the segment layout to
    match.
    """
    snapshot = list(pool.snapshot())

    def registration_order(item):
        index, segment = item
        return (segment.get("registration_counter", index), index)

    ordered_segments = sorted(enumerate(snapshot), key=registration_order)
    return tuple(int(segment["total_size"]) for _, segment in ordered_segments)


def _p_assert(cond: Any, s: str, raise_assertion_error: bool = True) -> None:
    """Alternate to ``assert`` when in the backward context to print the error
    message ``s`` since otherwise, it is swallowed.
    """
    if not cond:
        logger.error(s)
        logger.error(''.join(traceback.format_stack()))
        if raise_assertion_error:
            raise AssertionError(s)


def _alloc_storage(tensor: torch.Tensor, size: torch.Size) -> None:
    """
    Allocate storage for ``tensor`` with the given size.

    Returns:
        bool: ``True`` if this method allocated storage and ``False`` if the
        storage was already allocated.
    """
    with torch.no_grad():
        if not torch.distributed._functional_collectives.is_torchdynamo_compiling():
            already_allocated = tensor._typed_storage()._size() == size.numel()
            if not already_allocated:
                tensor_storage_size = tensor._typed_storage()._size()
                _p_assert(
                    tensor_storage_size == 0,
                    "Tensor storage should have been resized to be 0 but got PLACEHOLDEr",
                )
                tensor._typed_storage()._resize_(size.numel())


def _free_storage(tensor: torch.Tensor):
    """
    Frees the underlying storage of ``tensor``.

    Returns:
        bool: ``True`` if the method freed the storage and ``False`` if the
        storage was already freed.
    """
    with torch.no_grad():
        if not torch.distributed._functional_collectives.is_torchdynamo_compiling():
            already_freed = tensor._typed_storage()._size() == 0
            if not already_freed:
                _p_assert(
                    tensor.storage_offset() == 0,
                    "Freeing a tensor's storage is unsafe when it is not the sole occupant\n"
                    f"storage offset: {tensor.storage_offset()}\n"
                    f"storage size: {tensor._typed_storage()._size()}\n"
                    f"tensor shape: {tensor.shape}",
                )
                tensor._typed_storage()._resize_(0)


def _materialize_meta_tensors(module: torch.nn.Module, device: torch.device) -> None:
    """Replace ``module``'s own meta parameters and buffers with uninitialized tensors on
    ``device``, leaving its tensors that are already on a device unchanged.
    """

    def materialize(tensor: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(tensor, device=device) if tensor.is_meta else tensor

    module._apply(materialize, recurse=False)


TensorItemIndex = namedtuple(
    "TensorItemIndex", ["global_data_index", "size", "item_id", "bucket_id", "shape"]
)
BucketIndex = namedtuple("BucketIndex", ["bucket_id", "global_data_index", "size", "items"])
ShardBucketIndex = namedtuple(
    "ShardBucketIndex",
    ["bucket_id", "global_data_index", "local_data_index", "bucket_data_index", "size"],
)


class MultiGroupUBRAllocator:
    """
    A custom allocator class that registers a single memory pool with multiple different
    communication groups, which is not natively supported by apex's nccl_allocator.

    This is particularly useful for Mixture of Experts (MoE) models where:
    - Non-expert parameters/gradients use the data-parallel + context-parallel group (dp_cp_group)
    - Expert parameters/gradients use the expert-parallel + data-parallel group (ep_dp_group)

    Since Megatron-Core FSDP uses a contiguous single tensor for the entire model's parameters, we
    need to register the same memory pool with both communication groups to enable nccl algorithms
    that is relying on the user buffer registration for both expert and non-expert parameters.

    Implementation:
        It uses apex nccl_allocator internally to create a Tensor using ncclMemAlloc
        and register to the `group` and then registers the Mempool also for the `additional_group`

    Example:
        ```
        import apex.contrib.nccl_allocator as nccl_allocator
        nccl_allocator.init()
        pool = nccl_allocator.create_nccl_mem_pool()
        group_1 = torch.distributed.new_group(ranks=[0, 1, 2, 3, 4, 5, 6, 7], backend="nccl")
        group_2 = torch.distributed.new_group(ranks=[0, 2, 4, 6], backend="nccl")
        with MultiGroupUBRAllocator(pool, groups=[group_1, group_2]):
            a = torch.zeros(1024, dtype=torch.float32, device="cuda")
            b = torch.zeros(1024, dtype=torch.float32, device="cuda")
        ```
    """

    def __init__(self, pool, groups):  # torch.cuda.MemPool  # torch.distributed.ProcessGroup
        self.pool = pool
        self.groups = groups
        self.mem_allocator = nccl_allocator.nccl_mem(self.pool, group=self.groups[0])
        assert len(self.groups) > 1, "MultiGroupUBRAllocator requires at least two groups"

    def __enter__(self):
        for group in self.groups[1:]:
            backend = group._get_backend(torch.device("cuda", torch.cuda.current_device()))
            try:
                # Since the registration is done in mempool granularity, we need to deregister
                # the tensors in the mempool and re-register the mempool including the newly created
                # tensors after the context is exited.
                backend.deregister_mem_pool(self.pool)
            except RuntimeError:
                pass
        self.mem_allocator.__enter__()

    def __exit__(self, *args):
        self.mem_allocator.__exit__(*args)
        for group in self.groups[1:]:
            backend = group._get_backend(torch.device("cuda", torch.cuda.current_device()))
            log_single_rank(
                logger,
                logging.INFO,
                f"[MultiGroupUBRAllocator] Registering mem pool to group {group}, "
                f"group.group_desc:{group.group_desc}",
            )
            backend.register_mem_pool(self.pool)


@dataclasses.dataclass
class BucketingPolicy:
    """
    A policy for bucketing in Fully Sharded Data Parallel (FSDP) training.

    Attributes:
        suggested_bucket_size (int): The suggested size of each bucket in num of elements.
        fsdp_unit_modules (list): A list of module classes that are treated as a
            single unit for FSDP bucketing.
        data_parallel_sharding_strategy (str): The strategy used for sharding
            data parallel modules. Applies to non-expert parameters only when
            expert_data_parallel_sharding_strategy is set.
        expert_data_parallel_sharding_strategy (Optional[str]): The strategy used for
            sharding expert parameters. When None, data_parallel_sharding_strategy
            applies to every parameter.

    Note:
        This policy is used to configure the bucketing behavior in FSDP training.
    """

    suggested_bucket_size: Optional[int] = 40_000_000
    fsdp_unit_modules: List[torch.nn.Module] = dataclasses.field(default_factory=list)
    data_parallel_sharding_strategy: str = "no_shard"
    expert_data_parallel_sharding_strategy: Optional[str] = None


class BufferDistribution(NamedTuple):
    """Which of the three DP-Shard buffers a sharding strategy distributes across ranks."""

    model_weight: bool
    main_weight: bool
    grad: bool


def _buffer_distribution_for_strategy(sharding_strategy: str) -> BufferDistribution:
    """Map a sharding strategy onto which of the three DP-Shard buffers are distributed."""
    if sharding_strategy == "no_shard":
        return BufferDistribution(model_weight=False, main_weight=False, grad=False)
    if sharding_strategy == "optim":
        return BufferDistribution(model_weight=False, main_weight=True, grad=False)
    if sharding_strategy == "optim_grads":
        return BufferDistribution(model_weight=False, main_weight=True, grad=True)
    if sharding_strategy == "optim_grads_params":
        return BufferDistribution(model_weight=True, main_weight=True, grad=True)
    raise ValueError(f"Invalid data_parallel_sharding_strategy: {sharding_strategy}")


def _pad(number_to_be_padded: int, divisor: int) -> int:
    return int(math.ceil(number_to_be_padded / divisor) * divisor)


def build_data_parallel_buffer_index(
    elements: List[torch.Size],
    data_parallel_rank: int,
    data_parallel_world_size: int,
    is_data_distributed: bool,
    ddp_config: DistributedDataParallelConfig,
    bucket_id: int = 0,
    chunk_size_factor: int = 1,
) -> Tuple[List[tuple], BucketIndex, ShardBucketIndex]:
    """
    Assuming that all input tensor elements contiguously compose a global
    buffer, give the index range of every tensor, the bucket in the buffer,
    and the (distributed) shard within the bucket. Note that the global bucket
    buffer is only temporarily allocated, but is abstractly tracked via indices
    deduced from the number of raw parameters assigned to this buffer / bucket.

    Args:
        elements (List[torch.Size]): List of input tensor.
        data_parallel_rank (int): Rank of the current process in the data parallel group.
        data_parallel_world_size (int): World size of the data parallel group.
        bucket_id (int, optional): The id of the bucket. Defaults to 0.

    Returns:
        Tuple[Dict[int, TensorItemIndex], BucketIndex, ShardBucketIndex]: The index
            range of every tensor, every bucket and every in bucket local buffer.
    """

    def _pad_if_needed(data_index: int) -> int:
        # Padded whenever any parameter class is sharded. Over-padding an unsharded
        # buffer only costs a few elements, and this index is built before the
        # buffer knows which parameter class it holds.
        if not all_sharding_strategies_in(ddp_config, ["no_shard"]):
            return _pad(data_index, data_parallel_world_size * chunk_size_factor)
        return data_index

    def add_item(item_id, item, offset, item_index_map):
        # The item index map contains information on where each parameter item will
        # be stored in the tensor data buffer in a bucket.
        item_index_map[item_id] = TensorItemIndex(
            # Global data index of the starting idx of this parameter
            # = running global data index + updated bucket size - the parameter size.
            global_data_index=offset,
            # Number of tensor elements in the parameter.
            size=item.numel(),
            # Index of the parameter to be buffered in the list of parameter shapes.
            item_id=item_id,
            # ID of the bucket that this parameter belongs to.
            bucket_id=bucket_id,
            # Shape of the parameter.
            shape=item,
        )

    fragment_items = []
    regular_items = []
    for item_id, item in enumerate(elements):
        if item.numel() < chunk_size_factor:
            fragment_items.append((item_id, item))
        else:
            item[1:].numel()
            regular_items.append((item_id, item))

    # Sort the fragments so that items with larger sizes come first.
    # When filling the remaining space, prioritize placing the larger fragments first.
    sorted(fragment_items, key=lambda id_item: -id_item[1].numel())

    # For all bucket parameters, add information on the parameter to the item index map,
    # and add the size of the parameter to the bucket.
    item_index_map = {}
    data_index = 0
    while len(regular_items) > 0:
        item_id, item = regular_items.pop(0)
        add_item(item_id, item, data_index, item_index_map)
        if item.numel() % chunk_size_factor == 0:
            data_index += item.numel()
            continue

        gap_offset = data_index + item.numel()
        data_index += (item.numel() // chunk_size_factor + 1) * chunk_size_factor
        remain = item.numel() % chunk_size_factor
        space = chunk_size_factor - remain
        found_rhs = False
        for id_rhs in regular_items[:]:
            rhs_id, rhs = id_rhs
            if rhs.numel() % chunk_size_factor == 0:
                continue
            rhs_remain = rhs.numel() % chunk_size_factor
            if remain + rhs_remain <= chunk_size_factor:
                found_rhs = True
                regular_items.remove(id_rhs)
                break

        # If a item is found to have remnants, then the remnants of the two
        # items are placed in one "grid".
        if found_rhs:
            add_item(rhs_id, rhs, data_index - rhs_remain, item_index_map)
            space -= rhs_remain
            data_index += rhs.numel() // chunk_size_factor * chunk_size_factor

        # Try adding the fragments into the gaps
        for id_frag in fragment_items[:]:
            frag_id, frag = id_frag
            if frag.numel() > space:
                continue
            add_item(frag_id, frag, gap_offset, item_index_map)
            space -= frag.numel()
            gap_offset += frag.numel()
            fragment_items.remove(id_frag)

    for frag_id, frag in fragment_items:
        add_item(frag_id, frag, data_index, item_index_map)
        data_index += frag.numel()

    # Bucket index contains information on what tensor items are in this bucket.
    bucket_index = BucketIndex(
        bucket_id=bucket_id,
        global_data_index=0,
        size=_pad_if_needed(data_index),
        items=list(item_index_map.values()),
    )

    # Sharded bucket index contains local bucket shard information.
    shard_bucket_index = _get_dp_buffer_shard_bucket_index(
        bucket_index, is_data_distributed, data_parallel_world_size, data_parallel_rank
    )

    # Return the tensor item index map in the buffer,
    # the bucket index with information on what items this bucket contains,
    # and the sharded bucket index.
    return item_index_map, bucket_index, shard_bucket_index


def _get_dp_buffer_shard_bucket_index(
    bucket_index: BucketIndex,
    is_data_distributed: bool,
    data_parallel_world_size: int,
    data_parallel_rank: int,
) -> ShardBucketIndex:
    """
    Build the data parallel buffer shard bucket index from the bucket index.

    Args:
        bucket_index (BucketIndex): The bucket index containing information on the
            items in the bucket.
        is_data_distributed (bool): Whether the data is distributed across multiple
            processes.
        data_parallel_world_size (int): The world size of the data parallel group.
        data_parallel_rank (int): The rank of the current process in the data parallel group.

    Returns:
        ShardBucketIndex: The shard bucket index containing information on the
            location and size of the buffer shard in the global bucket.
    """
    # Calculate the shard size and the starting index of this shard in the global bucket.
    # Each rank / process will have a different shard size and starting index regardless
    # of whether the buffer is sharded or not, i.e. a "virtual shard" for unsharded buffers.
    shard_size = bucket_index.size // data_parallel_world_size
    bucket_data_index = shard_size * data_parallel_rank

    # Calculate the global data index of the starting index of this shard in the global bucket.
    global_data_index = bucket_index.global_data_index + bucket_data_index

    if is_data_distributed:
        # Sharded Data Buffer - This index stores the location (start) and size (end) of the
        # buffer shard in the global bucket.
        shard_bucket_index = ShardBucketIndex(
            bucket_id=bucket_index.bucket_id,
            # Location of the buffer shard in the global bucket.
            global_data_index=global_data_index,
            # When the buffer is sharded, the local index of the data in this shard starts at 0.
            local_data_index=0,
            # Location of the buffer shard relative to the global starting index of the bucket.
            bucket_data_index=bucket_data_index,
            size=shard_size,  # Size of the bucket shard.
        )
    else:
        # Virtual sharding for bijections with other sharded buffers. But the buffer
        # itself is not actually sharded and contains the entire global bucket.
        shard_bucket_index = ShardBucketIndex(
            bucket_id=bucket_index.bucket_id,
            global_data_index=global_data_index,
            # When the buffer is not sharded, the local index of the data in this
            # "virtual" shard begins at the location of the buffer shard in the
            # global bucket, because the entire bucket is stored in this buffer.
            local_data_index=global_data_index,
            bucket_data_index=bucket_data_index,
            size=shard_size,
        )
    return shard_bucket_index


@dataclasses.dataclass
class Bucket:
    """
    A container for holding data in Fully Sharded Data Parallel (FSDP) training.

    Attributes:
        data (torch.Tensor): A tensor containing the data elements
            grouped together in a bucket.
            used to synchronize data operations.

    Note:
        Buckets are used to optimize communication in FSDP training by
            grouping small tensors together.
    """

    data: torch.Tensor


class TemporaryBucketAllocator:
    """
    A utility class for managing temporary buckets (buffers) used in FSDP
    operations like parameters unshard and gradients reduction.

    This allocator handles the dynamic allocation and deallocation of temporary memory buffers
    needed during FSDP (Fully Sharded Data Parallel) operations, particularly for parameters
    unshard and gradients reduction. It helps optimize memory usage by allowing temporary
    buckets to be released when no longer needed.

    Key Features:
        - Dynamic allocation of temporary buckets for FSDP operations
        - Memory-efficient management of temporary buffers
        - Support for both parameters unshard and gradients reduction operations
        - Automatic cleanup of unused buckets to save memory

    Usage:
        ```python
        # Create an allocator instance
        allocator = TemporaryBucketAllocator(name="gpt_parameters")

        # Allocate a temporary bucket
        temp_bucket = allocator.allocate(size=1024, dtype=torch.float32)

        # Use the temporary bucket for FSDP operations
        # ... perform all-gather or reduce-scatter ...

        # Free the bucket when done
        allocator.free(temp_bucket)
        ```

    Note:
        It's important to release temporary buckets after use to prevent memory leaks
        and optimize memory usage during training.
    """

    def __init__(self):
        self.buckets = {}

    def allocate(
        self,
        bucket_id: int,
        size: int,
        dtype: torch.dtype,
        device: torch.device,
        mem_alloc_context: Optional[Callable] = None,
        strict_assignments: bool = True,
    ) -> Bucket:
        """
        allocate a temporary bucket.
        """
        if bucket_id not in self.buckets:
            self.buckets[bucket_id] = Bucket(data=torch.empty(size, dtype=dtype, device=device))
        return self.buckets[bucket_id]

    def free(self, bucket_id: int):
        """
        free a temporary bucket.
        """
        if bucket_id in self.buckets:
            _free_storage(self.buckets[bucket_id].data)
            del self.buckets[bucket_id]

    def can_allocate(
        self, bucket_ids: List[int], releasable_bucket_ids: Optional[set[int]] = None
    ) -> bool:
        """Return whether ``bucket_ids`` fit after releasing the supplied buckets."""
        return True


class StorageResizeBasedBucketAllocator(TemporaryBucketAllocator):
    """
    A specialized temporary bucket allocator that resizes the storage of temporary buckets
    based on the required size.
    """

    def __init__(self):
        super().__init__()

    def allocate(
        self,
        bucket_id: int,
        size: int,
        dtype: torch.dtype,
        device: torch.device,
        mem_alloc_context: Optional[Callable] = None,
        strict_assignments: bool = True,
    ) -> Bucket:
        """
        allocate a temporary bucket.
        """
        if bucket_id not in self.buckets:
            self.buckets[bucket_id] = Bucket(data=torch.empty(size, dtype=dtype, device=device))
        bucket = self.buckets[bucket_id]
        _alloc_storage(bucket.data, torch.Size([size]))
        return bucket

    def free(self, bucket_id: int):
        """
        free a temporary bucket.
        """
        if bucket_id in self.buckets:
            _free_storage(self.buckets[bucket_id].data)


class RotaryBucketAllocator(TemporaryBucketAllocator):
    """A specialized temporary bucket allocator that implements a circular buffer recycling strategy
    to minimize memory fragmentation in FSDP operations.

    RotaryBucketAllocator extends TemporaryBucketAllocator by maintaining a limited pool of
    pre-allocated buffers that are reused in a circular manner. This approach helps prevent
    memory fragmentation that typically occurs with frequent allocation and deallocation of
    temporary buffers during FSDP operations.

    Key Features:
        - Circular buffer recycling strategy for memory efficiency
        - Reduced memory fragmentation compared to dynamic allocation
        - Pre-allocated buffer pool for faster access
        - Automatic buffer reuse without explicit deallocation

    Usage:
        ```python
        # Create a rotary allocator
        allocator = RotaryBucketAllocator(name="gpt_parameters")

        # Get a temporary buffer from the pool
        temp_bucket = allocator.allocate(dtype=torch.float32)

        # Use the temporary bucket for FSDP operations
        # ... perform all-gather or reduce-scatter ...

        # Free the bucket when done, make it in idle buffer pool
        allocator.free(temp_bucket)
        ```
    """

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.num_global_buffer = 0
        self.idle_buffer = []  # [buffer_id]
        self.using_buffer = {}  # {bucket_id: buffer_id}

    def allocate(
        self,
        bucket_id: int,
        size: int,
        dtype: torch.dtype,
        device: torch.device,
        mem_alloc_context: Optional[Callable] = None,
        strict_assignments: bool = True,
    ) -> Bucket:
        """
        allocate a temporary bucket.
        """

        def _get_global_buffer(buffer_id: int):
            return get_global_memory_buffer().get_tensor(
                [size],
                dtype=dtype,
                name=self._get_gbuf_name(buffer_id),
                mem_alloc_context=mem_alloc_context,
            )

        if bucket_id in self.using_buffer:
            buffer_id = self.using_buffer[bucket_id]
            return Bucket(data=_get_global_buffer(buffer_id))

        if len(self.idle_buffer) == 0:
            # allocate new buffer
            buffer_id = self.num_global_buffer
            self.num_global_buffer += 1
            self.idle_buffer.append(buffer_id)

        buffer_id = self.idle_buffer.pop(0)
        self.using_buffer[bucket_id] = buffer_id
        return Bucket(data=_get_global_buffer(buffer_id))

    def _get_gbuf_name(self, buffer_id: int):
        return f"{self.name}_{buffer_id}"

    def free(self, bucket_id: int):
        """
        free a temporary bucket.
        """
        if bucket_id in self.using_buffer:
            buffer_id = self.using_buffer.pop(bucket_id)
            self.idle_buffer.append(buffer_id)


class FixedPoolAllocator(TemporaryBucketAllocator):
    """
    A specialized temporary bucket allocator that implements a buffer recycling strategy
    to minimize memory fragmentation in FSDP operations.

    This allocator maintains a fixed pool of pre-allocated buffers, reusing them
    to reduce the overhead and fragmentation caused by frequent allocation and
    deallocation of temporary buffers during FSDP operations.
    """

    def __init__(
        self,
        name: str,
        fsdp_param_groups: List["ParameterGroup"],
        size: int = 2,
        dtype_fn: Callable[["ParameterGroup"], torch.dtype] = operator.attrgetter("dtype"),
        fallback_to_persistent_buffer: bool = False,
    ):
        self.name = name
        self.fsdp_param_groups = fsdp_param_groups
        self.size = size  # Number of buffers in the pool (default is 2 for double buffering)
        self.allocation_tracker = {}  # tracking the global buffer allocation status
        self.dtype_fn = dtype_fn

        # Build a mapping from FSDP unit id to its associated bucket ids.
        fsdp_unit_buckets = defaultdict(dict)
        for bucket_id, param_group in enumerate(fsdp_param_groups):
            if param_group.fsdp_unit_id is None:
                continue
            bucket_offset = len(fsdp_unit_buckets[param_group.fsdp_unit_id])
            fsdp_unit_buckets[param_group.fsdp_unit_id][bucket_id] = (-1, bucket_offset)
        self.fsdp_unit_buckets = fsdp_unit_buckets

        # Identify the largest group of FSDP units that share the same buffer storage.
        fsdp_units_to_double_buffer = []
        for fsdp_unit_id, bucket_ids in fsdp_unit_buckets.items():
            same_storage_fsdp_units = []
            for i in fsdp_unit_buckets:
                if self._is_two_bucket_group_equal(fsdp_unit_buckets[i], bucket_ids.keys()):
                    same_storage_fsdp_units.append(i)
            # Track the largest group of FSDP units sharing the same buffer storage
            if len(same_storage_fsdp_units) > len(fsdp_units_to_double_buffer):
                fsdp_units_to_double_buffer = same_storage_fsdp_units

        # --- Fixed Pool Buffering Check ---
        # Ensure there is at least one group of FSDP units eligible for fixed pool buffering.
        # If not, the allocator cannot provide its intended memory recycling benefits.
        assert (
            len(fsdp_units_to_double_buffer) > 0
        ), "Found no FSDP units to use fixed-size buffering"
        self.fsdp_double_buffer_units = fsdp_units_to_double_buffer
        for bucket_id, param_group in enumerate(fsdp_param_groups):
            if (
                param_group.fsdp_unit_id is None
                or param_group.fsdp_unit_id not in self.fsdp_double_buffer_units
            ):
                log_single_rank(
                    logger,
                    logging.INFO,
                    (
                        f"FSDP Unit ID {param_group.fsdp_unit_id} is not symmetrical to "
                        f"the FixedPoolAlloc double buffer units: {self.fsdp_double_buffer_units}"
                    ),
                )
                if fallback_to_persistent_buffer is False:
                    log_single_rank(
                        logger,
                        logging.INFO,
                        "Will fallback to dynamic memory allocator, NCCL UBR not supported.",
                    )
                else:
                    log_single_rank(
                        logger,
                        logging.INFO,
                        (
                            "Will be persistently allocated. If the memory budget is tight, "
                            "set fsdp_db_use_persist_buf_on_alloc_fail=False."
                        ),
                    )

        # Initialize buffer group status.
        # Each buffer group represents a set of buffers associated with an FSDP unit's bucket group.
        self.idle_buffer = []  # List of available (buf_group_id, offset) tuples.
        self.using_buffer = {}  # Map from bucket_id to (buf_group_id, offset) in use.

        # Populate the idle buffer pool with all buffer group and bucket offset combinations.
        for buf_group_id in range(self.size):  # Iterate over each buffer group in the pool.
            num_bucket = len(self.fsdp_unit_buckets[self.fsdp_double_buffer_units[0]])
            for bucket_offset in range(num_bucket):
                self.idle_buffer.append((buf_group_id, bucket_offset))

        # Fallback allocator used if the fixed pool allocator cannot fulfill a request.
        self.fallback_to_persistent_buffer = fallback_to_persistent_buffer
        self.backup_allocator = StorageResizeBasedBucketAllocator()

    def _is_two_bucket_group_equal(self, group_a, group_b):
        # Check if two bucket groups are equivalent in dtype and size.
        if len(group_a) != len(group_b):
            return False

        for a, b in zip(group_a, group_b):
            pg_a = self.fsdp_param_groups[a]
            pg_b = self.fsdp_param_groups[b]
            a_size = sum(p.numel() for p in pg_a.params)
            b_size = sum(p.numel() for p in pg_b.params)
            if self.dtype_fn(pg_a) != self.dtype_fn(pg_b) or a_size != b_size:
                return False
        return True

    def can_allocate(
        self, bucket_ids: List[int], releasable_bucket_ids: Optional[set[int]] = None
    ) -> bool:
        """Return whether the requested buckets fit in the fixed pool."""
        releasable_bucket_ids = releasable_bucket_ids or set()
        available_by_offset = defaultdict(int)
        for _, bucket_offset in self.idle_buffer:
            available_by_offset[bucket_offset] += 1
        for bucket_id in releasable_bucket_ids:
            if bucket_id in self.using_buffer:
                _, bucket_offset = self.using_buffer[bucket_id]
                available_by_offset[bucket_offset] += 1

        required_by_offset = defaultdict(int)
        for bucket_id in set(bucket_ids):
            fsdp_unit_id = self.fsdp_param_groups[bucket_id].fsdp_unit_id
            if fsdp_unit_id not in self.fsdp_double_buffer_units or (
                bucket_id in self.using_buffer and bucket_id not in releasable_bucket_ids
            ):
                continue
            _, bucket_offset = self.fsdp_unit_buckets[fsdp_unit_id][bucket_id]
            required_by_offset[bucket_offset] += 1
        return all(
            required <= available_by_offset[bucket_offset]
            for bucket_offset, required in required_by_offset.items()
        )

    def allocate(
        self,
        bucket_id: int,
        size: int,
        dtype: torch.dtype,
        device: torch.device,
        mem_alloc_context: Optional[Callable] = None,
        strict_assignments: bool = True,
    ) -> Bucket:
        """
        Allocate a temporary bucket from the symmetric buffer pool.

        Only FSDP units selected for double-buffering will allocate
        from the pool of double buffers. The most frequently appearing
        FSDP unit modules with a symmetric dtype and size are chosen.

        Other units will either be dynamically allocated, or allocated
        persistently if fallback_to_persistent_buffer=True.

        If strict_assignments=True, this allocator will track a buffer
        and bucket offset, and subsequently attempt to re-allocate the
        same buffer for every bucket ID. Otherwise, it will warn the
        user that a different buffer will be allocated for the bucket.
        """
        fsdp_unit_id = self.fsdp_param_groups[bucket_id].fsdp_unit_id
        if fsdp_unit_id in self.fsdp_double_buffer_units:
            # Try to allocate from the buffer pool.
            buffer_offset, bucket_offset = self.fsdp_unit_buckets[fsdp_unit_id][bucket_id]
            buffer_name = None
            if bucket_id in self.using_buffer:
                # If this bucket is already using a buffer, reuse it.
                buf_group_id, bucket_offset = self.using_buffer[bucket_id]
                buffer_name = self._get_gbuf_name(buf_group_id, bucket_offset)
            elif (
                strict_assignments
                and buffer_offset >= 0
                and (buffer_offset, bucket_offset) in self.idle_buffer
            ):
                # Able to allocate the planned buffer for this bucket.
                self.using_buffer[bucket_id] = (buffer_offset, bucket_offset)
                buffer_name = self._get_gbuf_name(buffer_offset, bucket_offset)
                self.idle_buffer.remove((buffer_offset, bucket_offset))
            else:
                # If we failed to allocate a planned buffer, then warn the user!
                if strict_assignments and buffer_offset >= 0:
                    log_single_rank(
                        logger,
                        logging.INFO,
                        f"[FixedPool][{self.name}] Failed to allocate Bucket {bucket_id} to "
                        f"FixedPool Buffer {buffer_offset}. Looking for new buffer...",
                    )
                # Otherwise, find an available buffer group for this bucket offset.
                for buf_group_id in range(self.size):
                    if (buf_group_id, bucket_offset) in self.idle_buffer:
                        self.using_buffer[bucket_id] = (buf_group_id, bucket_offset)
                        buffer_name = self._get_gbuf_name(buf_group_id, bucket_offset)
                        self.idle_buffer.remove((buf_group_id, bucket_offset))
                        if strict_assignments and buffer_offset < 0:
                            # Save the exact buffer that this bucket should reside in!
                            # Future allocations should try to use this buffer if possible.
                            self.fsdp_unit_buckets[fsdp_unit_id][bucket_id] = (
                                buf_group_id,
                                bucket_offset,
                            )
                            log_single_rank(
                                logger,
                                logging.INFO,
                                f"[FixedPool][{self.name}] Assigned Bucket {bucket_id} "
                                f"to FixedPool Buffer {buf_group_id}.",
                            )
                        break

            assert buffer_name is not None, (
                f"[FSDP][Rank {torch.distributed.get_rank()}][{self.name}] "
                f"No buffer found for bucket_id: {bucket_id}, fsdp_unit_id: {fsdp_unit_id}, "
                f"bucket_offset: {bucket_offset} \n"
                f"current using_buffer: {self.using_buffer} \n"
                f"current idle_buffer: {self.idle_buffer}"
            )
        elif self.fallback_to_persistent_buffer is True:
            buffer_name = f"{self.name}_not_fit_in_fixed_pool_{bucket_id}_{size}_{dtype}_{device}"
        else:
            # If the bucket is not eligible for fixed pool buffering, or no buffer is available,
            # fall back to dynamic allocation via the backup allocator. This means that we
            # will do dynamic memory allocation.
            logging.debug("[FSDP] Using backup allocator for %s %s", bucket_id, fsdp_unit_id)
            return self.backup_allocator.allocate(
                bucket_id=bucket_id, size=size, dtype=dtype, device=device
            )

        # Use buffer_name to get memory from global memory.
        if mem_alloc_context is not None and mem_alloc_context != nullcontext:
            # Check if a new buffer allocation is required
            if (
                self.allocation_tracker.get((buffer_name, dtype), None) is None
                or self.allocation_tracker[(buffer_name, dtype)] < size
            ):
                # Requires synchronization for new buffer allocation
                self.allocation_tracker[(buffer_name, dtype)] = size
                torch.cuda.synchronize()
        return Bucket(
            data=get_global_memory_buffer().get_tensor(
                [size], dtype=dtype, name=buffer_name, mem_alloc_context=mem_alloc_context
            )
        )

    def _get_gbuf_name(self, buf_group_id: int, bucket_index: int):
        return f"{self.name}_{buf_group_id}_{bucket_index}"

    def free(self, bucket_id: int):
        """
        Free a temporary bucket.
        """
        fsdp_unit_id = self.fsdp_param_groups[bucket_id].fsdp_unit_id
        if fsdp_unit_id in self.fsdp_double_buffer_units:
            if bucket_id not in self.using_buffer:
                # This bucket is not allocated by fixed pool allocator.
                return
            # Return the buffer to the idle pool.
            self.idle_buffer.append(self.using_buffer[bucket_id])
            del self.using_buffer[bucket_id]
            return
        if self.fallback_to_persistent_buffer is False:
            # If not managed by fixed pool allocator, delegate to the backup allocator.
            logging.debug(
                "[FSDP] Free from the backup allocator for %s %s", bucket_id, fsdp_unit_id
            )
            self.backup_allocator.free(bucket_id)


class MaxPoolAllocator(TemporaryBucketAllocator):
    """
    A specialized temporary bucket allocator that implements a buffer recycling strategy
    to minimize memory fragmentation in FSDP operations.

    This allocator maintains a fixed pool of pre-allocated buffers, reusing them
    to reduce the overhead and fragmentation caused by frequent allocation and
    deallocation of temporary buffers during FSDP operations.

    For every parameter group / bucket, the maximum storage required across all FSDP units
    is pre-computed to recycle buffers across different FSDP units. To efficiently allocate
    buckets, size maxima are stratified by dtype, and FSDP unit bucket assignments are
    sorted such that the smallest bucket is assigned to the smallest buffer in the pool.
    """

    def __init__(
        self,
        name: str,
        fsdp_param_groups: List["ParameterGroup"],
        size: int = 2,
        dtype_fn: Callable[["ParameterGroup"], torch.dtype] = operator.attrgetter("dtype"),
        fallback_to_persistent_buffer: bool = False,
    ):
        self.name = name
        self.fsdp_param_groups = fsdp_param_groups
        self.size = size  # Number of buffers in the pool (default is 2 for double buffering)
        self.allocation_tracker = {}  # tracking the global buffer allocation status
        self.bucket_alloc_index = {}  # map bucket ID to offset
        self.max_dtype_bucket_sizes = {}  # dtype -> [bucket sizes from smallest to largest]
        self.dtype_fn = dtype_fn

        # Build a mapping from FSDP unit id to its associated bucket ids.
        fsdp_unit_buckets = defaultdict(list)
        for bucket_id, param_group in enumerate(self.fsdp_param_groups):
            # Filter out FSDP non-units. Only FSDP units can be double-buffered.
            if param_group.fsdp_unit_id is None:
                continue
            fsdp_unit_buckets[param_group.fsdp_unit_id].append(bucket_id)
        self.fsdp_unit_buckets = fsdp_unit_buckets

        # Asymmetrical Max-Pool Double Buffers
        self._build_fixed_max_pool()

        # --- Fixed Pool Buffering Check ---
        # Ensure there is at least one group of FSDP units eligible for fixed pool buffering.
        # If not, the allocator cannot provide its intended memory recycling benefits.
        self.fsdp_double_buffer_units = list(self.fsdp_unit_buckets.keys())
        assert (
            len(self.fsdp_double_buffer_units) > 0
        ), "Found no FSDP units to use max-sized buffering."
        if any(pg.fsdp_unit_id is None for pg in self.fsdp_param_groups):
            log_single_rank(
                logger,
                logging.INFO,
                "[MaxPoolAllocator] Non-unit FSDP modules will not be double-buffered.",
            )
            if fallback_to_persistent_buffer is False:
                log_single_rank(
                    logger,
                    logging.INFO,
                    "Will fallback to dynamic memory allocator, NCCL UBR not supported.",
                )
            else:
                log_single_rank(
                    logger,
                    logging.INFO,
                    (
                        "Will be persistently allocated. If the memory budget is tight, "
                        "set fsdp_db_use_persist_buf_on_alloc_fail=False."
                    ),
                )

        # Initialize buffer group status.
        # Each buffer group represents a set of buffers associated with an FSDP unit's bucket group.
        self.idle_buffer = []  # List of available (buf_group_id, dtype, offset) tuples.
        self.using_buffer = {}  # Map from bucket_id to (buf_group_id, dtype, offset) in use.

        # Populate the idle buffer pool with all buffer group and bucket offset combinations.
        for buf_group_id in range(self.size):  # Iterate over each buffer group in the pool.
            for dtype, bucket_sizes in self.max_dtype_bucket_sizes.items():
                for bucket_offset in range(len(bucket_sizes)):
                    self.idle_buffer.append((buf_group_id, dtype, bucket_offset))

        # Fallback allocator used if the fixed pool allocator cannot fulfill a request.
        self.fallback_to_persistent_buffer = fallback_to_persistent_buffer
        self.backup_allocator = StorageResizeBasedBucketAllocator()

    def _build_fixed_max_pool(self):
        """
        Compute the maximum double-buffer pool required to support all FSDP units.
        """
        # For every FSDP unit, track the size of every bucket of every dtype to
        # construct the maximum number of buckets of maximum size for each dtype.
        dtype_max_bucket_id = {}
        for fsdp_unit_id, fsdp_unit_bucket_ids in self.fsdp_unit_buckets.items():
            unit_dtype_bucket_sizes = {}
            for bucket_id in fsdp_unit_bucket_ids:
                # Get the parameter group dtype and size.
                pg = self.fsdp_param_groups[bucket_id]
                num_group_elements = sum(p.numel() for p in pg.params)
                bucket_dtype = self.dtype_fn(pg)
                dtype_bucket_sizes = unit_dtype_bucket_sizes.setdefault(bucket_dtype, [])
                dtype_bucket_sizes.append(
                    (num_group_elements, bucket_id)  # For immediate assignment later.
                )
            for dtype, bucket_sizes in unit_dtype_bucket_sizes.items():
                # Sort bucket sizes for each dtype category from largest to smallest.
                bucket_sizes.sort(reverse=True)
                # Get maximum dtype bucket sizes.
                if dtype == "float8":
                    # Map to actual dtype, which is uint8.
                    dtype = torch.uint8
                max_bucket_sizes = self.max_dtype_bucket_sizes.setdefault(dtype, [])
                max_bucket_ids = dtype_max_bucket_id.setdefault(dtype, [])
                # If more buckets are needed for this unit, extend the pool with 0's.
                if len(bucket_sizes) > len(max_bucket_sizes):
                    extend_len = len(bucket_sizes) - len(max_bucket_sizes)
                    max_bucket_sizes.extend([0] * extend_len)
                    max_bucket_ids.extend([-1] * extend_len)
                # Update maximum bucket pool from largest to smallest.
                # Assign FSDP unit bucket ID's to the pool, as subsequent units
                # can only increase the length and bucket sizes of the offsets
                # registered to this dtype in the pool.
                for bucket_size_id, (bucket_offset, max_offset_size) in zip(
                    bucket_sizes,
                    # Find the largest buckets we have in the pool that
                    # can support this entire FSDP unit.
                    list(enumerate(max_bucket_sizes))[0 : len(bucket_sizes)],
                ):
                    # Update max bucket size at this offset.
                    bucket_size, bucket_id = bucket_size_id
                    if bucket_size > max_offset_size:
                        max_bucket_sizes[bucket_offset] = bucket_size
                        # Track which bucket IDs define the maxima.
                        max_bucket_ids[bucket_offset] = (fsdp_unit_id, bucket_id)
                    # Assign bucket ID to this offset for this dtype,
                    # to recycle the appropriate buffer.
                    self.bucket_alloc_index[bucket_id] = (-1, bucket_offset)

        # Log the max pool bucket sizes and bucket IDs responsible.
        for dtype, bucket_sizes in self.max_dtype_bucket_sizes.items():
            max_bucket_ids = dtype_max_bucket_id[dtype]
            log_single_rank(
                logger,
                logging.INFO,
                (
                    f"[MaxPoolAllocator][{self.name}][Buffers={self.size}][{dtype}] \n"
                    f"\tBucket Sizes: {bucket_sizes} / Max (Unit, Bucket): {max_bucket_ids}"
                ),
            )

    def can_allocate(
        self, bucket_ids: List[int], releasable_bucket_ids: Optional[set[int]] = None
    ) -> bool:
        """Return whether the requested buckets fit in the max-sized pool."""
        releasable_bucket_ids = releasable_bucket_ids or set()
        available_by_slot = defaultdict(int)
        for _, dtype, bucket_offset in self.idle_buffer:
            available_by_slot[(dtype, bucket_offset)] += 1
        for bucket_id in releasable_bucket_ids:
            if bucket_id in self.using_buffer:
                _, dtype, bucket_offset = self.using_buffer[bucket_id]
                available_by_slot[(dtype, bucket_offset)] += 1

        required_by_slot = defaultdict(int)
        for bucket_id in set(bucket_ids):
            fsdp_unit_id = self.fsdp_param_groups[bucket_id].fsdp_unit_id
            if fsdp_unit_id is None or (
                bucket_id in self.using_buffer and bucket_id not in releasable_bucket_ids
            ):
                continue
            _, bucket_offset = self.bucket_alloc_index[bucket_id]
            dtype = self.dtype_fn(self.fsdp_param_groups[bucket_id])
            if dtype == "float8":
                dtype = torch.uint8
            required_by_slot[(dtype, bucket_offset)] += 1
        return all(
            required <= available_by_slot[slot] for slot, required in required_by_slot.items()
        )

    def materialization_requirements(
        self, bucket_specs: Dict[int, Tuple[int, torch.dtype]]
    ) -> Dict[Tuple[torch.dtype, int], int]:
        """Return the maximum exact runtime size required by each pool slot."""
        required_slot_sizes = {}
        for bucket_id, (size, dtype) in bucket_specs.items():
            if self.fsdp_param_groups[bucket_id].fsdp_unit_id is None:
                continue
            _, bucket_offset = self.bucket_alloc_index[bucket_id]
            if dtype == "float8":
                dtype = torch.uint8
            slot = (dtype, bucket_offset)
            required_slot_sizes[slot] = max(size, required_slot_sizes.get(slot, 0))
        return required_slot_sizes

    def materialization_requests(
        self, bucket_specs: Dict[int, Tuple[int, torch.dtype]]
    ) -> List[Tuple[int, torch.dtype, str]]:
        """Return every backing tensor required to materialize this pool.

        The returned requests are independent of parameter-group traversal order,
        allowing callers to merge requests from multiple MaxPool allocators into
        one globally ordered NCCL memory-pool allocation plan.
        """
        required_slot_sizes = self.materialization_requirements(bucket_specs)
        requests = []
        for buf_group_id in range(self.size):
            for (dtype, bucket_offset), size in required_slot_sizes.items():
                requests.append(
                    (size, dtype, self._get_gbuf_name(buf_group_id, dtype, bucket_offset))
                )
        return requests

    def record_materialized(self, size: int, dtype: torch.dtype, buffer_name: str) -> None:
        """Record a backing tensor materialized by a shared allocation plan."""
        self.allocation_tracker[(buffer_name, dtype)] = size

    def materialize(
        self,
        bucket_specs: Dict[int, Tuple[int, torch.dtype]],
        mem_alloc_context: Optional[Callable] = None,
    ) -> None:
        """Allocate every runtime-reachable pool slot in a deterministic order.

        Manual NCCL memory-pool registration sorts segments by PyTorch's global
        allocation counter. If the first allocation of a MaxPool slot happens
        from overlapping FSDP streams, that order can differ across ranks even
        when the final segment sizes are identical. Pre-materializing the slots
        before training gives every rank the same registration order and keeps
        the first 1F1B/CUDA-graph iteration allocation-free.

        ``bucket_specs`` uses the exact padded ``DataParallelBuffer`` sizes,
        rather than the unpadded parameter counts used for capacity planning.
        """
        total_bytes = 0
        requests = self.materialization_requests(bucket_specs)
        for size, dtype, buffer_name in sorted(
            requests,
            key=lambda item: (
                item[0] * torch.empty((), dtype=item[1]).element_size(),
                str(item[1]),
                item[2],
            ),
        ):
            materialized_buffer = get_global_memory_buffer().get_tensor(
                [size], dtype=dtype, name=buffer_name, mem_alloc_context=mem_alloc_context
            )
            self.record_materialized(size, dtype, buffer_name)
            total_bytes += size * materialized_buffer.element_size()

        torch.cuda.synchronize()
        log_single_rank(
            logger,
            logging.INFO,
            f"[MaxPoolAllocator][{self.name}] Materialized {len(requests)} buffers "
            f"({total_bytes} bytes) for manual NCCL registration.",
        )

    def allocate(
        self,
        bucket_id: int,
        size: int,
        dtype: torch.dtype,
        device: torch.device,
        mem_alloc_context: Optional[Callable] = None,
        strict_assignments: bool = True,
    ) -> Bucket:
        """
        Allocate a bucket from the FSDP unit maximum pool managed by this allocator.

        Args:
            bucket_id (int): ID of the bucket to allocate memory for.
                During initialization, this bucket is assigned to an
                offset that can support this bucket's size. If strict
                assignment is active, then this allocator will attempt
                to allocate the same buffer to this bucket as well to
                induce persistent memory allocation for CUDA Graphs.
            size (int):
                Number of elements to allocate a buffer for.
            dtype (torch.dtype):
                The data-type of the allocated buffer.
            device (torch.device):
                The device to allocate the memory on.
            mem_alloc_context (Callable):
                Allocation context manager, such as the NCCL allocator
                context manager for NCCL UBR.
            strict_assignments (bool):
                If set, then try to use previously allocated buffers
                for the bucket ID when using double-buffer allocators.
                Otherwise, warn the user that a different buffer will
                be assigned to support the bucket.
        """
        fsdp_unit_id = self.fsdp_param_groups[bucket_id].fsdp_unit_id
        if fsdp_unit_id is not None:
            # Try to allocate from the buffer pool.
            buffer_offset, bucket_offset = self.bucket_alloc_index[bucket_id]
            buffer_name = None
            if bucket_id in self.using_buffer:
                # If this bucket is already using a buffer, reuse it.
                buf_group_id, buffer_dtype, bucket_offset = self.using_buffer[bucket_id]
                assert buffer_dtype == dtype, (
                    f"[MaxPoolAllocator] Requested allocation dtype ({dtype}) does not "
                    f"match pre-allocated buffer dtype ({buffer_dtype})!"
                )
                buffer_name = self._get_gbuf_name(buf_group_id, dtype, bucket_offset)
            elif (
                strict_assignments
                and buffer_offset >= 0
                and (buffer_offset, dtype, bucket_offset) in self.idle_buffer
            ):
                # Able to allocate the planned buffer for this bucket.
                self.using_buffer[bucket_id] = (buffer_offset, dtype, bucket_offset)
                buffer_name = self._get_gbuf_name(buffer_offset, dtype, bucket_offset)
                self.idle_buffer.remove((buffer_offset, dtype, bucket_offset))
            else:
                # If we failed to allocate a planned buffer, then warn the user!
                if strict_assignments and buffer_offset >= 0:
                    log_single_rank(
                        logger,
                        logging.INFO,
                        f"[MaxPool][{self.name}] Failed to allocate Bucket {bucket_id} to "
                        f"MaxPool Buffer {buffer_offset}. Looking for new buffer...",
                    )
                # Otherwise, find an available buffer group for this bucket offset.
                for buf_group_id in range(self.size):
                    if (buf_group_id, dtype, bucket_offset) in self.idle_buffer:
                        self.using_buffer[bucket_id] = (buf_group_id, dtype, bucket_offset)
                        buffer_name = self._get_gbuf_name(buf_group_id, dtype, bucket_offset)
                        self.idle_buffer.remove((buf_group_id, dtype, bucket_offset))
                        if strict_assignments and buffer_offset < 0:
                            # Save the exact buffer that this bucket should reside in!
                            # Future allocations should try to use this buffer if possible.
                            self.bucket_alloc_index[bucket_id] = (buf_group_id, bucket_offset)
                            log_single_rank(
                                logger,
                                logging.INFO,
                                f"[MaxPool][{self.name}] Assigned Bucket {bucket_id} "
                                f"to MaxPool Buffer {buf_group_id}.",
                            )
                        break

            assert buffer_name is not None, (
                f"[FSDP][Rank {torch.distributed.get_rank()}][{self.name}] "
                f"No buffer found for Bucket ID {bucket_id} & FSDP Unit ID {fsdp_unit_id} "
                f"(Bucket Index / Offset: {bucket_offset}) \n"
                f"Bucket dtype: {dtype} \n"
                f"Reserved Buffers: {self.using_buffer} \n"
                f"Available Buffers: {self.idle_buffer}"
            )
        elif self.fallback_to_persistent_buffer is True:
            buffer_name = f"{self.name}_not_fit_in_fixed_pool_{bucket_id}_{size}_{dtype}_{device}"
        else:
            # If the bucket is not eligible for fixed pool buffering, or no buffer is available,
            # fall back to dynamic allocation via the backup allocator. This means that we
            # will do dynamic memory allocation.
            logging.debug(
                "[MaxPoolAllocator] Using backup allocator for Bucket ID %s in FSDP Unit %s.",
                bucket_id,
                fsdp_unit_id,
            )
            return self.backup_allocator.allocate(
                bucket_id=bucket_id, size=size, dtype=dtype, device=device
            )

        # Use buffer_name to get memory from global memory.
        if mem_alloc_context is not None and mem_alloc_context != nullcontext:
            # Check if a new buffer allocation is required. Mirror the logic in
            # GlobalMemoryBuffer.get_tensor() to ensure MALLOC synchronization.
            if (
                self.allocation_tracker.get((buffer_name, dtype), None) is None
                or self.allocation_tracker[(buffer_name, dtype)] < size
            ):
                # Requires synchronization for new buffer allocation
                self.allocation_tracker[(buffer_name, dtype)] = size
                torch.cuda.synchronize()
        return Bucket(
            data=get_global_memory_buffer().get_tensor(
                [size], dtype=dtype, name=buffer_name, mem_alloc_context=mem_alloc_context
            )
        )

    def _get_gbuf_name(self, buf_group_id: int, dtype: torch.dtype, bucket_index: int):
        return f"{self.name}_{buf_group_id}_{dtype}_{bucket_index}"

    def free(self, bucket_id: int):
        """
        Free a temporary bucket.
        """
        fsdp_unit_id = self.fsdp_param_groups[bucket_id].fsdp_unit_id
        if fsdp_unit_id is not None:
            if bucket_id not in self.using_buffer:
                # This bucket is already deallocated.
                return
            # Return the buffer to the idle pool.
            self.idle_buffer.append(self.using_buffer[bucket_id])
            del self.using_buffer[bucket_id]
            return
        if self.fallback_to_persistent_buffer is False:
            # If not persistent, free the storage allocated by the backup allocator.
            logging.debug(
                "[MaxPoolAllocator] Free backup allocation for Bucket ID %s in FSDP Unit %s.",
                bucket_id,
                fsdp_unit_id,
            )
            self.backup_allocator.free(bucket_id)


class DataParallelBuffer:
    """
    A class that manages the data parallel buffer for Fully Sharded Data Parallel (FSDP) training.
    It has two operating modes given a bucket of module parameters:

        - Sharded: The bucket is sharded across the data parallel group, and each
            rank will manage a shard of the bucket that is persistently stored in this buffer.
        - Unsharded: The bucket is not sharded, and the entire bucket is persistently
            stored in this buffer. Virtual shards of this unsharded buffer can be
            retrieved from each rank when needed.

    This design supports interoperability of sharded and unsharded buffers,
    e.g. optim and optim_grads,
    where buffers associated with sharded parameters can be utilized with buffers
    associated with unsharded parameters through the use of "virtual" or rank-specific
    shards for the unsharded buffers.
    """

    def __init__(
        self,
        ddp_config: DistributedDataParallelConfig,
        params: List[torch.nn.Parameter],
        is_data_distributed: bool,
        bucket_id: int,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        data_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
        dp_rank: Optional[int] = None,
        temporary_bucket_allocator: Optional[TemporaryBucketAllocator] = None,
        is_transpose_buffer: bool = False,
        gradient_scaling_factor: Optional[float] = None,
        chunk_size_factor: int = 1,
        mem_alloc_context: Optional[Callable] = None,
        item_index_map: Optional[Dict[int, TensorItemIndex]] = None,
        bucket_index: Optional[BucketIndex] = None,
        shard_bucket_index: Optional[ShardBucketIndex] = None,
    ) -> None:
        self.ddp_config = ddp_config
        self.params = params
        _param_dtype = {p.dtype for p in self.params}

        assert len(_param_dtype) == 1, f"params have different dtypes: {_param_dtype}"
        self.is_data_distributed = is_data_distributed
        self.bucket_id = bucket_id
        self.dtype = dtype if dtype else next(iter(_param_dtype))
        self.device = device
        self.data_parallel_group = data_parallel_group
        # NOTE: Specifying dp_rank is a tricky thing. Currently, only full-shard
        # hybrid FSDP needs to do this to set dp rank that is different from the group rank.
        if dp_rank is not None:
            self.dp_rank = dp_rank
        else:
            self.dp_rank = torch.distributed.get_rank(data_parallel_group)
        self.dp_world_size = torch.distributed.get_world_size(data_parallel_group)
        self.temporary_bucket_allocator = (
            temporary_bucket_allocator if temporary_bucket_allocator else TemporaryBucketAllocator()
        )
        # Stream that allocated the temporary bucket, if one is allocated.
        self.bucket_allocation_stream = None
        self.is_transpose_buffer = is_transpose_buffer
        self.gradient_scaling_factor = gradient_scaling_factor
        self.mem_alloc_context = mem_alloc_context if mem_alloc_context else nullcontext
        self.chunk_size_factor = chunk_size_factor

        # Setup the item index map, bucket index, and shard bucket index from
        # the provided arguments, or build them if not provided.
        if item_index_map or bucket_index or shard_bucket_index:
            assert (
                item_index_map is not None
            ), "item_index_map must be provided if bucket_index or shard_bucket_index is provided"
            assert (
                bucket_index is not None
            ), "bucket_index must be provided if item_index_map or shard_bucket_index is provided"
            assert (
                shard_bucket_index is not None
            ), "shard_bucket_index must be provided if item_index_map or bucket_index is provided"
            self.item_index_map = item_index_map
            self.bucket_index = bucket_index
            self.shard_bucket_index = shard_bucket_index
        else:
            # Build the data parallel buffer index, which contains information
            # on where each parameter / gradient tensor will be stored in this
            # distributed buffer.
            self.item_index_map, self.bucket_index, self.shard_bucket_index = (
                build_data_parallel_buffer_index(
                    [to_local_if_dtensor(p).shape for p in self.params],
                    self.dp_rank,
                    self.dp_world_size,
                    is_data_distributed,
                    ddp_config,
                    bucket_id=bucket_id,
                    chunk_size_factor=chunk_size_factor,
                )
            )

        self.data_size = (
            self.bucket_index.size if not is_data_distributed else self.shard_bucket_index.size
        )

        # Count all parameters in this buffer and store their enumerated index.
        self.param_idx = {p: i for i, p in enumerate(self.params)}
        self.cache_param_bucket_views = ddp_config.megatron_fsdp_cache_param_bucket_views
        self._param_bucket_view_cache = {}

    def init_data(self, data: torch.Tensor):
        """Allocate a buffer Tensor to persistently store the data for this
        (shard of) the buffer.
        """
        assert data.dtype == self.dtype, f"Data type mismatch: {data.dtype} != {self.dtype}"
        assert (
            data.numel() == self.data_size
        ), f"Data size mismatch: {data.numel()} != {self.data_size}"
        self.data = data

    def fetch_bucket(
        self,
        dtype: Optional[torch.dtype] = None,
        set_param_data: bool = False,
        strict_assignments: bool = True,
    ) -> Bucket:
        """
        Fetch a communication buffer for data-parallel operations. If the buffer
        is not distributed and doesn't have a custom data-type, the local un-sharded
        buffer data will be returned. Otherwise, an un-sharded bucket is allocated.

        The size of the bucket is defined by the `DataParallelBuffer` instance.

        Args:
            dtype (Optional[torch.dtype]): The data type of the tensor
                to fetch a buffer for. Defaults to None.
            set_param_data (bool):
                Attach the allocated data to the parameters managed by
                this buffer. Required for all allocators that generate
                new pointers to the allocated data.
            strict_assignments (bool):
                If set, then try to use previously allocated buffers
                for the bucket ID when using double-buffer allocators.
                Otherwise, warn the user that a different buffer will
                be assigned to support the bucket.

        Returns:
            Bucket: The communication buffer for the specified data type.
        """
        if dtype is None:
            dtype = self.dtype

        if not self.is_data_distributed and dtype == self.dtype:
            # Use pre-allocated un-sharded bucket data as the communication buffer.
            bucket_index = self.bucket_index
            bucket = Bucket(
                data=self.data[
                    bucket_index.global_data_index : bucket_index.global_data_index
                    + bucket_index.size
                ]
            )
        else:
            # Sharded or dtype-custom buffers require un-sharded bucket allocation.
            bucket = self.allocate_bucket_storage(
                dtype=dtype, device=self.device, strict_assignments=strict_assignments
            )

        # Need to set parameter data after resize model weight buffer data-storage.
        if set_param_data:
            self.set_param_data_from_bucket(bucket)
        return bucket

    def _bucket_view_cache_key(self, bucket: Bucket):
        return (
            bucket.data.data_ptr(),
            bucket.data.numel(),
            bucket.data.dtype,
            str(bucket.data.device),
            self.is_transpose_buffer,
        )

    def _build_param_bucket_view_entries(self, bucket: Bucket):
        entries = []
        for p in self.params:
            item_id = self.param_idx[p]
            p = to_local_if_dtensor(p)
            data = self.get_item_from_bucket(bucket, item_id).view(p.shape)
            entries.append((p, data, is_float8tensor(p)))
        return entries

    def set_param_data_from_bucket(self, bucket: Bucket) -> None:
        """Attach module parameter tensors to their views in an all-gather bucket."""
        if not self.cache_param_bucket_views:
            for p in self.params:
                item_id = self.param_idx[p]
                p = to_local_if_dtensor(p)
                data = self.get_item_from_bucket(bucket, item_id).view(p.shape)
                if is_float8tensor(p):
                    fp8_set_raw_data(p, data, self.is_transpose_buffer)
                else:
                    p.data = data
            return

        cache_key = self._bucket_view_cache_key(bucket)
        entries = self._param_bucket_view_cache.get(cache_key)
        if entries is None:
            entries = self._build_param_bucket_view_entries(bucket)
            self._param_bucket_view_cache[cache_key] = entries

        for p, data, is_fp8 in entries:
            if is_fp8:
                old_data = fp8_get_raw_data(p, self.is_transpose_buffer)
                if _same_tensor_view(old_data, data):
                    continue
                fp8_set_raw_data(p, data, self.is_transpose_buffer)
            else:
                if _same_tensor_view(p.data, data):
                    continue
                p.data = data

    def allocate_bucket_storage(
        self,
        shard: bool = False,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        init_values: Optional[torch.Tensor] = None,
        strict_assignments: bool = True,
    ) -> Bucket:
        """
        Allocate a temporary flat communication buffer using the cached
        allocator associated with this DataParallelBuffer. If no bucket
        corresponding to the Bucket ID of this DataParallelBuffer has
        been allocated yet, an empty Tensor will be allocated.

        Can allocate sharded or un-sharded buckets.

        Optionally, if init_values is provided, the flattened values of
        the init_values will be copied into the newly-allocated storage.

        Args:
            shard (bool):
                Whether to allocate a sharded or un-sharded bucket with
                sizes defined by this DataParallelBuffer.
            dtype (Optional[torch.dtype]):
                Data-type of the allocated bucket.
            device (Optional[torch.device]):
                Device of the allocated bucket.
            init_values (Optional[torch.Tensor]):
                If provided, the allocated storage will be initialized
                to the values of this (flattened) Tensor.
            strict_assignments (bool):
                If set, then try to use previously allocated buffers
                for the bucket ID when using double-buffer allocators.
                Otherwise, warn the user that a different buffer will
                be assigned to support the bucket.

        Returns:
            Bucket: The communication buffer for the specified data type.
        """
        # Default to buffer data-type.
        if dtype is None:
            dtype = self.dtype
        if device is None:
            device = self.device
        if self.bucket_allocation_stream is None:
            self.bucket_allocation_stream = torch.cuda.current_stream()
        # Allocate temporary storage using standardized sizes.
        alloc_size = self.shard_bucket_index.size if shard else self.bucket_index.size
        bucket = self.temporary_bucket_allocator.allocate(
            bucket_id=self.bucket_index.bucket_id,
            size=alloc_size,
            dtype=dtype,
            device=device,
            mem_alloc_context=self.mem_alloc_context,
            strict_assignments=strict_assignments,
        )
        # Copy Tensor values into Bucket data.
        if init_values is not None:
            assert bucket.data.shape == init_values.flatten().shape, (
                "[allocate_bucket_storage] Size mismatch between allocated bucket "
                f"({bucket.data.shape}) and init_values ({init_values.shape})!"
            )
            bucket.data.detach().copy_(init_values.flatten())
        return bucket

    def free_bucket_storage(self):
        """
        Release the storage of a temporarily-allocated communication bucket.
        """
        self.temporary_bucket_allocator.free(self.bucket_index.bucket_id)
        self.bucket_allocation_stream = None

    def reset_param_main_grad(self):
        """
        Dereference param.main_grad for grad buckets managed by this buffer.
        """
        # Reset the main grad tensor to None to release the memory.
        for param in self.params:
            if hasattr(param, "main_grad"):
                param.main_grad = None

    def _get_item_slice_in_shard(self, item_id: int) -> Tuple[int, int]:
        """
        Return the coordinates of the slice of the item that is contained
        in this buffer shard. In other words, this returns the coordinates
        of all of the data in this item that is stored in this shard.

        Maps to the global coordinates of the item in the bucket when added to
        the starting coordinate of the item in the bucket, and maps to the local
        coordinates of the item in the shard when added to the difference between
        the starting coordinate of the item and the starting coordinate of the
        shard in the global bucket (i.e. mapping from item coordinates to global
        coordinates to shard coordinates).
        """
        item_index = self.item_index_map[item_id]
        shard_bucket_index = self.shard_bucket_index

        # Define the boundaries of the item in the global buffer,
        # as well as the boundaries of the shard in the buffer.
        # The tensor and shard boundaries may not align, so we
        # need to find their intersection, i.e. the slice of the
        # item that is contained in this shard.
        item_global_start = item_index.global_data_index
        item_global_end = item_index.global_data_index + item_index.size
        shard_bucket_start = shard_bucket_index.global_data_index
        shard_bucket_end = shard_bucket_index.global_data_index + shard_bucket_index.size

        # If the item is not in the shard, return 0, 0.
        if item_global_start > shard_bucket_end or item_global_end < shard_bucket_start:
            return (0, 0)

        # Find the slice of the item that is contained in this buffer shard relative
        # to the starting index of the item in the global bucket. If the item starts
        # before the shard, then the offset to reach the start of the slice of the item
        # in the shard from the starting index of the item is the difference between
        # the start of the shard and the start of the item. Otherwise, the offset is 0,
        # because the start of the item is within the shard.
        start = max(item_global_start, shard_bucket_start) - item_global_start
        # If the item ends after the shard, then the offset to reach the end of the
        # slice of the item in the shard from the starting index of the item is the
        # difference between the end of the shard and the start of the item. Otherwise,
        # the offset is just the size of the item, because the end of the item is
        # contained within the shard.
        end = min(item_global_end, shard_bucket_end) - item_global_start

        # Return the boundaries of the item in the shard relative to the global
        # start of the item.
        return (start, end)

    def locate_item_in_global_item(self, item_id: int) -> Tuple[int, int]:
        """
        Return the coordinates of the slice of the item that is contained
        in this buffer shard. In other words, this returns the coordinates
        of all of the data in this item that is stored in this shard.

        Helper function that adds a shortcut when the buffer is not sharded,
        in which case we don't need to compute the item-shard intersection,
        and can simply return the coordinates of the entire item.
        """
        item_index = self.item_index_map[item_id]
        if not self.is_data_distributed:
            # Buffer is not sharded, so we don't need to compute item-shard intersection.
            return (0, item_index.size)

        # Get item-shard intersection, and return item coordinates!
        slice_start, slice_end = self._get_item_slice_in_shard(item_id)
        if slice_start == slice_end:
            return (0, 0)
        return (slice_start, slice_end)

    def locate_item_shard_in_global_item(self, item_id: int) -> Tuple[int, int]:
        """
        Return the coordinates, relative to the start of the item, of the slice that
        `get_item(item_id, only_shard=True)` hands out.

        Unlike `locate_item_in_global_item`, this always resolves the item-shard intersection. An
        unsharded buffer still hands out a "virtual shard" of the item when a buffer sharing its
        data is sharded, and in that case the coordinates of the whole item do not describe the
        slice that was handed out.
        """
        return self._get_item_slice_in_shard(item_id)

    def _get_item_local_shard_index(self, item_id: int) -> Tuple[int, int]:
        """
        Return the local coordinates of the slice of this buffer's shard that
        contains the item with the given ID. In other words, this returns the
        coordinates of all of the data in this shard associated with the item.

        Maps to the global coordinates of the item in the bucket when added to
        the starting coordinate of the shard in the global bucket, and maps to
        the coordinates of the item contained in the shard when added to the
        difference between the starting coordinate of the shard and the starting
        coordinate of the item in the global bucket (i.e. mapping from shard
        coordinates to global coordinates to item coordinates).
        """
        # Get the coordinates of the slice of the item that is contained in this shard.
        slice_start, slice_end = self._get_item_slice_in_shard(item_id)
        if slice_start == slice_end:
            # The item does not intersect this shard.
            return (0, 0)

        item_index = self.item_index_map[item_id]
        shard_bucket_index = self.shard_bucket_index

        """
        Compute the offset that maps the coordinates of the slice of the item in
        this shard to the local coordinates of the slice of this shard that contains
        the item, for retrieval of the item's data stored in this shard.
            - If distributed, then evaluates to item_start - shard_start
                (because shard_local_data_index = 0).
            - If not distributed, then evaluates to item_start (because
                shard_local_data_index = shard_global_data_index).
                This maps the coordinates of the slice of the item in this shard to
                the global coordinates of the slice of the item in the bucket because
                the unsharded buffer entirely backs the global bucket.
        """
        offset = (
            item_index.global_data_index
            - shard_bucket_index.global_data_index
            + shard_bucket_index.local_data_index
        )

        # Return the local coordinates of the slice of the item contained in this
        # (sharded or unsharded) buffer.
        return (offset + slice_start, offset + slice_end)

    def _get_item_local_index(self, item_id: int) -> Tuple[int, int]:
        """
        Return the local coordinates of the slice of this buffer's data that
        contains the item with the given ID.
        """
        if not self.is_data_distributed:
            # Return the boundary indices of the item in the bucket buffer.
            # Shortcut case where the buffer / bucket is not sharded, so we
            # can retrieve the untruncated item tensor from the buffer without
            # calculating the intersection of the item and the shard.
            item_index = self.item_index_map[item_id]
            # Note: Buffer coordinates = bucket coordinates when the buffer is not sharded.
            return (item_index.global_data_index, item_index.global_data_index + item_index.size)
        # Otherwise, return the local coordinates of the slice of this
        # buffer's shard that intersects the specified item tensor.
        return self._get_item_local_shard_index(item_id)

    def set_item(self, item_id: int, item_data: torch.Tensor) -> None:
        """
        Update a Tensor item managed by the `DataParallelBuffer` instance,
        i.e. store (a shard of) the Tensor in this buffer's datastore.

        The storage of the item is mapped to the communication bucket.
        This method updates the item data and ensures consistency with the bucket.

        Args:
            item_id (int): The ID of the tensor item to update.
            item_data (torch.Tensor): The new data for the tensor item.

        Returns:
            None
        """
        # When fully sharded, we need to get the slice of the item to be stored in this shard.
        # Otherwise, we can just flatten the entire item since this buffer contains
        # the entire bucket.
        if is_float8tensor(item_data):
            item_data = fp8_get_raw_data(item_data, self.is_transpose_buffer)

        if self.is_data_distributed:
            # Get the coordinates of the slice of the item that is contained in this shard.
            slice_start, slice_end = self._get_item_slice_in_shard(item_id)
            # Flatten the item data and get the slice of the item to place in the shard.
            item_data = item_data.flatten()[slice_start:slice_end]
        # Get the local coordinates of the slice of this buffer's shard that
        # intersects the specified item tensor.
        local_index_start, local_index_end = self._get_item_local_index(item_id)
        # Copy the slice of the item associated with this sharded buffer into the
        # slice of this buffer's shard that intersects the specified item tensor.
        shard = self.data[local_index_start:local_index_end]
        if shard.numel() > 0:
            shard.data.copy_(item_data.flatten())

    def get_item(self, item_id: int, only_shard: bool = False) -> torch.Tensor:
        """
        Retrieve a tensor item managed by the `DataParallelBuffer` instance,
        i.e. get all the item data stored in this sharded or unsharded buffer.

        The storage of the item is mapped to the communication bucket.
        If `only_shard` is True, returns only the shard of the item corresponding
            to the current process / rank, a "virtual shard" for unsharded buffers.
        Otherwise, returns the entire item, which could be a bucket shard or bucket.

        Args:
            item_id (int): The ID of the tensor item to retrieve.
            only_shard (bool, optional): Whether to return only the shard of the
                item. Defaults to False.

        Returns:
            torch.Tensor: The retrieved tensor item.
        """
        if only_shard:
            # Get segment of the item saved in the shard associated with this rank.
            # Used in situations where the buffer is unsharded but another buffer
            # associated with this buffer's data is sharded, so you need to retrieve
            # a "virtual shard" of the item corresponding to this process / rank
            # from this unsharded buffer.
            start, end = self._get_item_local_shard_index(item_id)
        else:
            # Retrieve all item data stored in this buffer. Buffer could be sharded or unsharded.
            # When sharded, return the intersection of the item and the bucket shard
            # stored in this buffer.
            # When unsharded, return the entire item in the unsharded bucket stored in this buffer.
            start, end = self._get_item_local_index(item_id)

        return self.data[start:end]

    def get_item_from_bucket(self, bucket: Bucket, item_id: int):
        """
        Get Tensor item data from the given bucket specified by the item ID.
        """
        item_index = self.item_index_map[item_id]
        bucket_index = self.bucket_index
        start_index = item_index.global_data_index - bucket_index.global_data_index
        end_index = start_index + item_index.size
        item = bucket.data[start_index:end_index]
        return item

    def get_shard_from_bucket(self, bucket: Bucket):
        """
        Get the shard from the provided bucket associated with the sharding strategy of this buffer.
        """
        shard_bucket_index = self.shard_bucket_index
        offset = shard_bucket_index.bucket_data_index
        shard_size = shard_bucket_index.size
        shard = bucket.data[offset : offset + shard_size]
        return shard

    def get_shard_from_local_buffer(self) -> torch.Tensor:
        """
        Get the shard or virtual shard of the data persistently stored in this buffer.
        """
        index = self.shard_bucket_index
        # If the buffer is sharded, return the shard stored in this buffer.
        # Otherwise, return the virtual shard of the bucket associated with this buffer,
        # corresponding to the process / rank of this buffer.
        return self.data[index.local_data_index : index.local_data_index + index.size]


@dataclasses.dataclass
class ParameterGroup:
    """
    Represents a group of model parameters along with metadata for managing
    data-parallel training in PyTorch.

    This class encapsulates a list of parameters and associated information
    such as data type, gradient requirements, and references to buffers used
    in distributed training contexts.

    Attributes:
        params (List[torch.nn.Parameter]):
            The list of model parameters grouped together.
        dtype (Optional[torch.dtype]):
            The desired data type for the parameters.
        grad_dtype (Optional[torch.dtype]):
            The desired data type for the weight gradients.
        is_expert_param (bool):
            Indicates if this group contains expert parameters
            (e.g., in mixture-of-experts).
        requires_grad (Optional[bool]):
            Specifies if gradients should be computed for these parameters.
        fsdp_unit_id (Optional[int]):
            Identifier for Fully Sharded Data Parallel (FSDP) unit grouping.
        chunk_size_factor (int):
            Factor determining chunk size for grouped parameter processing.
        sharding_strategy (Optional[str]):
            The DP-Shard sharding strategy applied to this group, resolved from the
            bucketing policy according to is_expert_param. Set once the bucket groups
            are final, and is the authoritative strategy for every buffer, gradient
            reduction and parameter (un)shard decision made on behalf of this group.
        model_weight_buffer (Optional[DataParallelBuffer]):
            Buffer used to store model weights for data-parallel operations.
        transpose_weight_buffer (Optional[DataParallelBuffer]):
            Buffer used to store transpose weights for data-parallel operations.
        main_weight_buffer (Optional[DataParallelBuffer]):
            Buffer used to store main model weights for data-parallel operations.
        main_grad_buffer (Optional[DataParallelBuffer]):
            Buffer used to store main gradients for data-parallel operations.
        hfsdp_helper_wbuf (Optional[DataParallelBuffer]):
            Inner-DP helper buffer that owns persistent HFSDP parameter shards.
            Created only when Hybrid FSDP (optimizer-state) full sharding is enabled.
        hfsdp_helper_wtbuf (Optional[DataParallelBuffer]):
            Inner-DP helper buffer that stores transpose weights for FP8/MXFP8.
            Created only when Hybrid FSDP (optimizer-state) full sharding is enabled.
        hfsdp_helper_gbuf (Optional[DataParallelBuffer]):
            Inner-DP helper buffer that owns persistent HFSDP gradient shards.
            Created only when Hybrid FSDP (optimizer-state) full sharding is enabled.
        hsdp_comm_gbuf (Optional[DataParallelBuffer]):
            Extra buffer to allocate buffers that enable custom gradient
            communication data-types when using HSDP or HFSDP only.
            Only allocates memory when `MixedPrecisionPolicy.grad_comm_dtype`
            is set to a non-`None` `torch.dtype`. Contains no local data.
    """

    params: List[torch.nn.Parameter]
    dtype: Optional[torch.dtype] = None
    grad_dtype: Optional[torch.dtype] = None
    is_expert_param: bool = False
    requires_grad: Optional[bool] = None
    fsdp_unit_id: Optional[int] = None
    chunk_size_factor: int = 1
    sharding_strategy: Optional[str] = None
    model_weight_buffer: Optional[DataParallelBuffer] = None
    transpose_weight_buffer: Optional[DataParallelBuffer] = None
    main_weight_buffer: Optional[DataParallelBuffer] = None
    main_grad_buffer: Optional[DataParallelBuffer] = None
    hfsdp_helper_wbuf: Optional[DataParallelBuffer] = None
    hfsdp_helper_wtbuf: Optional[DataParallelBuffer] = None
    hfsdp_helper_gbuf: Optional[DataParallelBuffer] = None
    hsdp_comm_gbuf: Optional[DataParallelBuffer] = None

    def has_sharded_model_weights(self) -> bool:
        """
        Whether this group's model weights are sharded, and therefore have to be
        all-gathered before use and released afterwards. Groups that hold unsharded
        weights own their storage persistently and are never re-gathered.
        """
        wbuf = self.model_weight_buffer
        return wbuf is not None and wbuf.is_data_distributed


def _get_parameter_groups(
    module: torch.nn.Module,
    policy: BucketingPolicy,
    meta_device_init_fp8_params: dict,
    bucket_group_by_fsdp_unit: bool = True,
):
    """
    Get the parameter group for the given module and parameters.

    Args:
        module (torch.nn.Module): The module whose parameters are to be grouped
            and flattened.
        policy (BucketingPolicy): The bucketing policy.
        meta_device_init_fp8_params (dict): A dictionary mapping parameter names to
            a boolean indicating whether the parameter is initialized on the meta device.
        bucket_group_by_fsdp_unit (bool): Whether to group buckets by FSDP unit.

    Returns:
        Tuple[List[ParameterGroup], Dict[torch.nn.Parameter, int], Dict[int, List[int]]]:
            - The list of parameter groups.
            - The mapping from parameters to their bucket group ID.
            - The mapping from bucket ID to the full group of bucket IDs that are
                NCCL-aggregated with this bucket ID.
    """

    # Step 0: Register new FSDP unit modules.
    param_to_name = {p: name for name, p in module.named_parameters()}
    # fsdp_units is a list of lists of parameter names, one list per FSDP unit module.
    fsdp_units = []
    if policy.fsdp_unit_modules:
        fsdp_modules = []
        # Loop through all sub-modules of the module.
        for m in module.modules():
            # Skip nested FSDP module, i.e. FSDP modules already have their
            # sub-module parameters registered.
            if any(is_submodule(module, fsdp_module) for fsdp_module in fsdp_modules):
                continue
            # If the sub-module is a FSDP unit module, add its parameter (names)
            # to the list of FSDP units.
            if isinstance(m, tuple(policy.fsdp_unit_modules)):
                fsdp_units.append([param_to_name[p] for p in m.parameters()])
                fsdp_modules.append(m)

    def _does_param_require_new_bucket(param):
        """
        Split shared embedding parameters into separate bucket if using distributed
        optimizer that makes use of reduce-scatters instead of all-reduces.
        This ensures that the first and last pipeline stage partition optimizer state
        for the shared embedding parameters the same way across DP replicas, allowing
        the DP reduce-scatter to be before the embedding all-reduce.
        """
        return (
            getattr(param, "shared_embedding", False)
            and policy.data_parallel_sharding_strategy != "no_shard"
        )

    is_expert_parameter = lambda n, p: ".experts." in n

    def _should_split_from_grouped_expert_bucket(
        is_expert_param: bool,
        param: torch.nn.Parameter,
        param_chunk_size_factor: int,
        chunk_size_factor: int,
        same_factor_params: List[torch.nn.Parameter],
    ) -> bool:
        """
        Split grouped expert (>=3D) tensors with heterogeneous chunk size
        factors into separate buckets to avoid LCM-inflated bucket alignment
        padding.
        """
        # Non-expert groups keep the original LCM/fragment merge.
        if not is_expert_param:
            return False
        # Param already aligns with bucket chunk size factor (always true for
        # the first param after sort); no split needed.
        if param_chunk_size_factor == chunk_size_factor:
            return False
        return to_local_if_dtensor(param).dim() >= 3 or any(
            to_local_if_dtensor(p).dim() >= 3 for p in same_factor_params
        )

    # Step 1: Group the parameters according to their execution order and attributes.
    # FSDP unit module parameters are split into multiple parameter sub-groups.
    # All parameters in the module are assigned a parameter group, even non-FSDP modules.
    parameter_groups = []
    for name, param in module.named_parameters():
        # We need this information to correctly dynamically allocate Tensors!
        is_fp8 = is_float8tensor(param)
        is_fp8_meta_device_init = meta_device_init_fp8_params.get(name, (False, False))[0]
        param_attrs = dict(
            dtype="float8" if (is_fp8 or is_fp8_meta_device_init) else param.dtype,
            is_expert_param=is_expert_parameter(name, param),
            requires_grad=param.requires_grad,
            fsdp_unit_id=None,
        )

        # For all the new FSDP unit parameters collected, assign an ID number
        # associated with which unit module the parameter belongs to.
        for fsdp_unit_id, fsdp_unit in enumerate(fsdp_units):
            if name in fsdp_unit:
                param_attrs["fsdp_unit_id"] = fsdp_unit_id
                break

        found_group = False
        # Check if the parameter already belongs to a group.
        for param_group in parameter_groups:
            group_attrs = {
                key: value for key, value in param_group.__dict__.items() if key in param_attrs
            }
            # Parameters are grouped by their attributes and FSDP unit module ID.
            if group_attrs == param_attrs:
                param_group.params.append(param)
                found_group = True
                break

        # If the parameter does not belong to any group, create a new group for it.
        if not found_group:
            parameter_groups.append(ParameterGroup([param], **param_attrs))

    # Step 2: Bucket the parameters based on the guide bucket size.
    # Parameter groups can be split into multiple buckets based on bucket size.
    suggested_bucket_size = policy.suggested_bucket_size
    bucket_groups = []
    for group in parameter_groups:
        bucket = []

        # Bucket attributes.
        basic_attrs = {
            key: value
            for key, value in group.__dict__.items()
            if key in ["dtype", "is_expert_param", "requires_grad", "fsdp_unit_id"]
        }
        for param in group.params:
            if _does_param_require_new_bucket(param):
                # We may share the embedding model weight and the final output layer,
                # which will cause the gradient of this parameter to be generated twice.
                # To reduce and identify both gradients of these parameters, create a new
                # bucket for every instance of these parameters in our parameter groups.
                if len(bucket) > 0:
                    # Append the current bucket to the list of bucket groups.
                    bucket_groups.append(ParameterGroup(bucket, **basic_attrs))
                # Create a new bucket for the parameter.
                bucket_groups.append(ParameterGroup([param], **basic_attrs))
                bucket = []
                continue

            # Append the parameter to the current bucket.
            bucket.append(param)
            # If the current bucket has reached the suggested bucket size,
            # append the bucket as a parameter group to the list of bucket groups
            # and create a new bucket. Used to control the size of parameter
            # groups that are not members of FSDP unit modules.
            if (
                group.fsdp_unit_id is None
                and suggested_bucket_size
                and sum([to_local_if_dtensor(p).shape.numel() for p in bucket])
                >= suggested_bucket_size
            ):
                # Create a new parameter group from a subset of the original
                # parameter group's parameters.
                bucket_groups.append(ParameterGroup(bucket, **basic_attrs))
                bucket = []
                continue

        # Append the parameter group bucket to the list of bucket groups.
        if bucket:
            bucket_groups.append(ParameterGroup(bucket, **basic_attrs))

    # Step 3: Split parameter groups to meet communication segmentation requirements.
    new_bucket_groups = []
    for group in bucket_groups:
        params = sorted(
            group.params, key=lambda p: to_local_if_dtensor(p).shape[1:].numel(), reverse=True
        )
        while len(params) > 0:
            chunk_size_factor = to_local_if_dtensor(params[0]).shape[1:].numel()
            same_factor_params = []
            remaining_params = []
            for param in params:
                param_shape = to_local_if_dtensor(param).shape
                param_chunk_size_factor = param_shape[1:].numel()
                if _should_split_from_grouped_expert_bucket(
                    group.is_expert_param,
                    param,
                    param_chunk_size_factor,
                    chunk_size_factor,
                    same_factor_params,
                ):
                    remaining_params.append(param)
                    continue
                if (
                    param_chunk_size_factor == chunk_size_factor
                    or (
                        chunk_size_factor % param_chunk_size_factor == 0
                        and param_shape.numel() % chunk_size_factor == 0
                    )
                    or (param_shape.numel() < chunk_size_factor)
                ):
                    same_factor_params.append(param)
                else:
                    # Defer to a later group rather than widening this group's factor to the LCM.
                    # Buckets are padded to a multiple of data_parallel_world_size *
                    # chunk_size_factor, so folding incompatible row sizes into one group makes the
                    # factor grow multiplicatively and the padding grow with it. For DeepSeek-V3
                    # row sizes 18432, 16384 and 7168 the LCM is 1032192, which at 512-way data
                    # parallelism pads a single bucket by up to 528M elements.
                    remaining_params.append(param)
            # Create a new parameter group with the same chunk size factor.
            new_bucket_groups.append(
                ParameterGroup(
                    same_factor_params,
                    dtype=group.dtype,
                    is_expert_param=group.is_expert_param,
                    requires_grad=group.requires_grad,
                    fsdp_unit_id=group.fsdp_unit_id,
                    chunk_size_factor=chunk_size_factor,
                )
            )
            params = remaining_params
    bucket_groups = new_bucket_groups

    # Resolve the sharding strategy per group now that the groups are final. Expert and
    # non-expert parameters never share a group, so a group has exactly one strategy.
    for group in bucket_groups:
        group.sharding_strategy = get_sharding_strategy(policy, group.is_expert_param)

    # Map each parameter to its bucket group ID.
    param_to_param_group = {}
    for group_id, group in enumerate(bucket_groups):
        for param in group.params:
            param_to_param_group[param] = group_id

    # Step 4: Generate the groups of collective buckets, where each group aggregates
    # the collectives per FSDP unit. This improves performance by reducing
    # the number of collective calls and increasing per-collective efficiency.
    bucket_to_bucket_group = {}
    # This initializes the mapping from bucket ID to the full group of bucket IDs
    # that are associated with this bucket ID.
    for bucket_id in range(len(bucket_groups)):
        # Every bucket group associated with a bucket ID should contain the bucket ID.
        bucket_to_bucket_group[bucket_id] = [bucket_id]

    # Set aggregate buckets by FSDP units, i.e. buckets pertaining to the same
    # FSDP unit module and are either expert or non-expert parameters should
    # end up in the same bucket group for NCCL.
    # Non-FSDP unit module parameters will be assigned to the identity bucket group.
    if bucket_group_by_fsdp_unit:
        bucket_group_map = {}

        # Assign bucket IDs to bucket groups from the same FSDP unit module.
        for bucket_id, param_group in enumerate(bucket_groups):
            if param_group.fsdp_unit_id is None:
                # Ignore parameter groups without FSDP unit IDs.
                # These come from the parameter group processing loop
                # which loops over all module parameters and groups by
                # everything else if the fsdp_unit_id is not set.
                continue
            # Create an FSDP unit ID sub-classified by expert / non-expert parameters.
            # Then index this pair in bucket_group_map.
            id = (param_group.fsdp_unit_id, param_group.is_expert_param)
            if id not in bucket_group_map:
                bucket_group_map[id] = []
            bucket_group_map[id].append(bucket_id)

        # For each aggregated bucket group based on FSDP unit module and parameter type,
        # overwrite the previously initialized bucket group associated with the bucket ID.
        for bucket_group in bucket_group_map.values():
            for bucket_id in bucket_group:
                bucket_to_bucket_group[bucket_id] = bucket_group

    # Return the full list of split bucket / parameter groups, the mapping from
    # parameters to their bucket group ID, and the mapping from bucket ID to the
    # full group of bucket IDs that are NCCL-aggregated with this bucket ID.
    return (bucket_groups, param_to_param_group, bucket_to_bucket_group)


class ParamAndGradBuffer:
    """A class that manages parameter grouping, buffer allocation, and
    communication operations for data-parallel distributed training.

    This class provides functionality to:
    1.  Group parameters based on their data types and communication group sizes.
    2.  Create contiguous buffers for model weights, gradients, and high-precision
        main weights.
    3.  Handle parameter unsharding, gradient reduction, and weight
        synchronization operations.

    Key Features:
        - Efficient parameter grouping based on data types and communication patterns
        - Memory-efficient contiguous buffer allocation
        - Support for mixed-precision training with main weights
        - Distributed operations including parameters all-gather and gradients
            reduce-scatter/all-reduce
        - Synchronized weight updates between model and main weights

    Note:
        This class is designed for distributed training scenarios where efficient
        parameter management and communication are crucial for performance.

    Args:
        ddp_config (DistributedDataParallelConfig): The distributed data parallel
            configuration.
        module (torch.nn.Module): The module whose parameters are to be grouped
            and flatten.
        bucketing_policy (BucketingPolicy): The bucketing policy.
        dist_index (FSDPDistributedIndex): FSDPDistributedIndex object containing references
            to the process groups and device meshes used by Megatron-FSDP.
        mixed_precision_policy (megatron_fsdp.MixedPrecisionPolicy): Configuration for
            mixed-precision customization of compute and communications in Megatron-FSDP.
        gradient_scaling_factor (Optional[float]): The gradient scaling factor.
        expert_gradient_scaling_factor (Optional[float]): The expert gradient
            scaling factor.
        device (torch.device): The parameter and gradient buffer device.
        only_create_grad_buffer_and_main_weight_buffer_for_param_requires_grad (bool):
            Whether to only create the gradient buffer and main weight buffer
            for parameters that require gradients. Default is True.
    """

    def __init__(
        self,
        ddp_config: DistributedDataParallelConfig,
        module: torch.nn.Module,
        bucketing_policy: BucketingPolicy,
        dist_index: FSDPDistributedIndex,
        mixed_precision_policy: MixedPrecisionPolicy = MixedPrecisionPolicy(),
        gradient_scaling_factor: Optional[float] = None,
        expert_gradient_scaling_factor: Optional[float] = None,
        device: torch.device = torch.device("cuda"),
        only_create_grad_buffer_and_main_weight_buffer_for_param_requires_grad: bool = True,
        reset_parameters_for_meta_device_init_module: bool = False,
    ):
        # Ensure consistent data parallel sharding settings across configurations
        # This assignment aligns the 'bucketing_policy' setting with the 'ddp_config'
        bucketing_policy.data_parallel_sharding_strategy = (
            ddp_config.data_parallel_sharding_strategy
        )
        bucketing_policy.expert_data_parallel_sharding_strategy = (
            ddp_config.expert_data_parallel_sharding_strategy
        )

        self.ddp_config = ddp_config
        self.use_decoupled_grad = ddp_config.megatron_fsdp_use_decoupled_grad
        self.module = module
        self.bucketing_policy = bucketing_policy
        self.param_to_name = {p: name for name, p in self.module.named_parameters()}
        self.mp_policy = mixed_precision_policy
        self.dist_index = dist_index
        self.params = list(module.parameters())
        self.gradient_scaling_factor = gradient_scaling_factor
        self.expert_gradient_scaling_factor = expert_gradient_scaling_factor
        self.device = device
        self.only_create_grad_buffer_and_main_weight_buffer_for_param_requires_grad = (
            only_create_grad_buffer_and_main_weight_buffer_for_param_requires_grad
        )
        self.reset_parameters_for_meta_device_init_module = (
            reset_parameters_for_meta_device_init_module
        )
        self.ubr_groups = None
        self.already_registered = False
        # Buckets whose main gradient shard has been reduced over DP-Outer since the gradient
        # buffers were last zeroed.
        self.outer_fsdp_group_reduced_buckets: Set[int] = set()
        # User buffer registration related settings
        if self.ddp_config.nccl_ub:
            assert nccl_allocator is not None, (
                "To use user buffer registration, "
                "either requires megatron.core.nccl_allocator or apex.contrib.nccl_allocator"
            )
            # Since the user buffer registration requires (non-dynamic) persistent memory,
            # it always uses fsdp double buffer.
            self.ddp_config.fsdp_double_buffer = True
            # Initialize the NCCL memory pool.
            global NCCL_MEMORY_POOL
            # Initialize NCCL allocator runtime if available
            nccl_allocator.init()
            NCCL_MEMORY_POOL = nccl_allocator.create_nccl_mem_pool(
                symmetric=not self.ddp_config.disable_symmetric_registration
            )
            log_single_rank(
                logger,
                logging.INFO,
                f"[Rank {torch.distributed.get_rank()}] Created NCCL memory pool for "
                "UserBuffer Registration",
            )
            log_single_rank(
                logger,
                logging.INFO,
                f"[Rank {torch.distributed.get_rank()}] FSDP double buffer is enabled.",
            )
            # Select the communicator groups to register FSDP buffers.
            self.ubr_groups = [self.dist_index.get_fsdp_group(is_expert_parallel=False)]
            if self.dist_index.get_fsdp_group(is_expert_parallel=True) is not None:
                # Expert-DP group when using EP
                self.ubr_groups.append(self.dist_index.get_fsdp_group(is_expert_parallel=True))
            if (
                self.dist_index.get_fsdp_group(
                    is_expert_parallel=False, independent_all_gather=True
                )
                is not None
            ):
                # All-gather group used when overlapping all-gather and gradient reduction.
                self.ubr_groups.append(
                    self.dist_index.get_fsdp_group(
                        is_expert_parallel=False, independent_all_gather=True
                    )
                )
            if (
                self.dist_index.get_fsdp_group(is_expert_parallel=True, independent_all_gather=True)
                is not None
            ):
                # Expert all-gather group used when overlapping all-gather and gradient reduction.
                self.ubr_groups.append(
                    self.dist_index.get_fsdp_group(
                        is_expert_parallel=True, independent_all_gather=True
                    )
                )
            if self.dist_index.get_outer_fsdp_group() is not None:
                # Outer/Inter-FSDP group when using hybrid FSDP (IB domain, registered last).
                self.ubr_groups.append(self.dist_index.get_outer_fsdp_group())

            log_single_rank(
                logger,
                logging.INFO,
                f"[ParamAndGradBuffer] FSDP UBRegistration Groups ({len(self.ubr_groups)}):",
            )
            # All ranks in each group must participate in the collective to avoid deadlock.
            for i, group in enumerate(self.ubr_groups):
                log_single_rank(
                    logger,
                    logging.INFO,
                    f"Group [{i+1}/{len(self.ubr_groups)}] "
                    f"group.group_desc: {group.group_desc}, group.size(): {group.size()}",
                )
                torch.distributed.barrier(group=group, async_op=False)
                log_single_rank(
                    logger,
                    logging.INFO,
                    f"Call Success with the group [{i+1}/{len(self.ubr_groups)}] "
                    f"group.group_desc: {group.group_desc}",
                )
            # Call barrier from the global communitcator group
            torch.distributed.barrier(async_op=False)
            log_single_rank(logger, logging.INFO, "Call Success with the global communicator group")

        # If using nccl_ub, it returns a function that registers buffers to the NCCL memory pool
        # Buffer is registered to data_parallel_group and expert_data_parallel_group if it exists
        # In the case of not using nccl_ub, it returns a nullcontext
        self.mem_alloc_context = self.get_mem_alloc_context(
            groups=self.ubr_groups, symmetric=not self.ddp_config.disable_symmetric_registration
        )

        # Mark FP8 params. If TransformerEngine is not installed, we can skip this.
        meta_device_init_fp8_params = {}
        if reset_parameters_for_meta_device_init_module and HAVE_TE:
            for m in module.modules():
                if not isinstance(m, TransformerEngineBaseModule):
                    continue
                for name, param in m.named_parameters(recurse=False):
                    # The fp8 param initialized from the meta device may NOT be
                    # an fp8 tensor, according to the internal logic of the TE
                    # to determine whether this parameter is fp8 or not.
                    fp8_meta_index = m.param_init_meta[name].fp8_meta_index
                    if m.primary_weights_in_fp8 and fp8_meta_index is not None:
                        meta_device_init_fp8_params[self.param_to_name[param]] = (
                            True,
                            fp8_need_transpose_data_for_meta_device_init(m),
                        )

        # Get the parameter groups.
        self.parameter_groups, self.param_to_param_group, self.bucket_to_bucket_group = (
            _get_parameter_groups(module, bucketing_policy, meta_device_init_fp8_params)
        )
        self._init_each_parameter_group_buffers(meta_device_init_fp8_params)
        self._init_distributed_params()

        # Initialize the optimizer named parameters.
        self.optimizer_named_parameters = self._init_optimizer_named_parameters()

        self._log_parameter_groups()

    def get_mem_alloc_context(self, groups=None, symmetric=True):
        """
        Get the memory allocation context for the parameter and gradient buffers.
        """
        if self.ddp_config.nccl_ub:
            assert nccl_allocator is not None, (
                "To use user buffer registration, "
                "either requires megatron.core.nccl_allocator or apex.contrib.nccl_allocator"
            )
            global NCCL_MEMORY_POOL
            if groups is None:
                # data parallel group is a default group for user buffer registration
                groups = [self.dist_index.get_fsdp_group(is_expert_parallel=False)]

            if NCCL_ALLOCATOR == "MCORE":
                if self.ddp_config.fsdp_manual_registration:
                    return functools.partial(
                        nccl_allocator.MemPoolAllocatorWithoutRegistration, NCCL_MEMORY_POOL
                    )
                if len(groups) == 1:
                    # register buffers to the default group directly using nccl memory allocator
                    mem_alloc_context = functools.partial(
                        nccl_allocator.nccl_mem,
                        NCCL_MEMORY_POOL,
                        group=groups[0],
                        symmetric=symmetric,
                    )
                else:
                    mem_alloc_context = functools.partial(
                        nccl_allocator.MultiGroupMemPoolAllocator,
                        NCCL_MEMORY_POOL,
                        groups=groups,
                        symmetric=symmetric,
                    )
            elif NCCL_ALLOCATOR == "APEX":
                if self.ddp_config.fsdp_manual_registration:
                    logging.warning(
                        "FSDP manual registration is not supported for APEX NCCL allocator."
                        "falling back to default registration. "
                        "Please use Megatron Core NCCL allocator for manual registration."
                    )
                if symmetric:
                    logging.warning(
                        "Symmetric registration is not supported for APEX NCCL allocator."
                        "falling back to non-symmetric registration. "
                        "Please use Megatron Core NCCL allocator for symmetric registration."
                    )

                if len(groups) == 1:
                    # register buffers to the default group directly using nccl memory allocator
                    mem_alloc_context = functools.partial(
                        nccl_allocator.nccl_mem, NCCL_MEMORY_POOL, group=groups[0]
                    )
                else:
                    # Supports multiple groups registration for APEX NCCL allocator.
                    mem_alloc_context = functools.partial(
                        MultiGroupUBRAllocator, NCCL_MEMORY_POOL, groups=groups
                    )
            else:
                raise ValueError(f"Invalid NCCL allocator: {NCCL_ALLOCATOR}")
            return mem_alloc_context
        else:
            return nullcontext

    def manual_buffer_registration(self):
        """
        Manually register the FSDP communication buffers to NCCL user buffer.
        """
        assert self.ddp_config.nccl_ub, "NCCL UBR is not enabled"
        assert self.ddp_config.fsdp_double_buffer, "FSDP double buffer is not enabled"
        assert self.ddp_config.fsdp_manual_registration, "FSDP manual registration is not enabled"
        assert not self.already_registered, "Mem pool is already registered"

        self.already_registered = True

        global NCCL_MEMORY_POOL
        torch.cuda.synchronize()
        torch.distributed.barrier(async_op=False)
        torch.cuda.synchronize()

        # register_mem_pool performs one collective registration per pool
        # segment. Validate that every communicator sees the same segment-size
        # sequence first, otherwise a rank that has fewer or differently sized
        # segments can leave its peers blocked inside ProcessGroupNCCL forever.
        pool_signature = _mem_pool_registration_signature(NCCL_MEMORY_POOL)
        registration_errors = []
        for group in self.ubr_groups:
            group_signatures = [None] * torch.distributed.get_world_size(group)
            torch.distributed.all_gather_object(group_signatures, pool_signature, group=group)
            reference_signature = group_signatures[0]
            if any(signature != reference_signature for signature in group_signatures[1:]):
                group_ranks = torch.distributed.get_process_group_ranks(group)
                signature_groups = defaultdict(list)
                for rank, signature in zip(group_ranks, group_signatures):
                    signature_groups[signature].append(rank)
                summary = []
                for signature, ranks in signature_groups.items():
                    first_difference = next(
                        (
                            index
                            for index, (reference_size, size) in enumerate(
                                zip(reference_signature, signature)
                            )
                            if reference_size != size
                        ),
                        None,
                    )
                    if first_difference is None and len(signature) != len(reference_signature):
                        first_difference = min(len(signature), len(reference_signature))
                    window_start = max(0, (first_difference or 0) - 2)
                    window_end = min(len(signature), (first_difference or 0) + 3)
                    signature_bytes = ",".join(map(str, signature)).encode()
                    summary.append(
                        {
                            "rank_count": len(ranks),
                            "first_ranks": ranks[:8],
                            "segments": len(signature),
                            "total_bytes": sum(signature),
                            "sha256": hashlib.sha256(signature_bytes).hexdigest()[:12],
                            "first_difference": first_difference,
                            "sizes_near_difference": signature[window_start:window_end],
                        }
                    )
                registration_errors.append(f"{group.group_desc} (size={group.size()}): {summary}")

        # Synchronize the validation outcome globally so no rank enters NCCL
        # registration while another rank is already raising an exception.
        has_registration_error = torch.tensor(
            [bool(registration_errors)], dtype=torch.int32, device=torch.cuda.current_device()
        )
        torch.distributed.all_reduce(has_registration_error, op=torch.distributed.ReduceOp.MAX)
        if has_registration_error.item():
            group_leader_ranks = {
                torch.distributed.get_process_group_ranks(group)[0] for group in self.ubr_groups
            }
            if registration_errors and torch.distributed.get_rank() in group_leader_ranks:
                logger.error(
                    "[MCORE][FSDP][Manual REG] NCCL memory-pool layout mismatch: %s",
                    " | ".join(registration_errors),
                )
            raise RuntimeError(
                "NCCL memory-pool segment layout differs across an FSDP registration group. "
                "See the rank-local mismatch log for segment details."
            )

        log_single_rank(
            logger,
            logging.INFO,
            f"[MCORE][FSDP][Manual REG] Validated {len(pool_signature)} pool segments "
            f"({sum(pool_signature)} bytes) across all registration groups.",
        )

        for group in self.ubr_groups:
            log_single_rank(
                logger,
                logging.INFO,
                f"[MCORE][FSDP][Manual REG] Registering mem pool to group {group},"
                f"group.group_desc:{group.group_desc}, group.size(): {group.size()}",
            )
            nccl_allocator.register_mem_pool(
                NCCL_MEMORY_POOL,
                group,
                symmetric=not self.ddp_config.disable_symmetric_registration,
            )
            log_single_rank(
                logger,
                logging.INFO,
                f"[MCORE][FSDP][Manual REG] Registered mem pool to group {group},"
                f"group.group_desc:{group.group_desc}, group.size(): {group.size()}",
            )

    def _log_parameter_groups(self):
        """Compact log of FSDP parameter groups and their parameters."""
        if not logger.isEnabledFor(logging.INFO) or safe_get_rank() != 0:
            return

        def _bytes_to_mb(bytes_val: int) -> str:
            return f"{bytes_val / 1_000_000:.2f} MB"

        bucket_groups = self.parameter_groups
        param_to_name = self.param_to_name
        total_padded_bytes = 0
        total_comm_bytes = 0
        log_lines = [f"Number of FSDP Parameter Groups: {len(bucket_groups)}"]

        for idx, group in enumerate(bucket_groups):
            numel = sum(to_local_if_dtensor(p).shape.numel() for p in group.params)
            buffers = {
                "weight": group.model_weight_buffer,
                "transpose_weight": group.transpose_weight_buffer,
                "main_weight": group.main_weight_buffer,
                "grad": group.main_grad_buffer,
            }
            group_padded = 0
            group_comm = 0
            buf_flags = []
            for k, buf in buffers.items():
                if buf:
                    elem_size = _dtype_size(buf.dtype)
                    group_padded += (buf.bucket_index.size - numel) * elem_size
                    group_comm += buf.bucket_index.size * elem_size
                    buf_flags.append(k)
            total_padded_bytes += group_padded
            total_comm_bytes += group_comm

            # One-line summary for the group
            log_lines.append(
                f"[FSDP_UNIT {group.fsdp_unit_id}] Group {idx}: elems={numel} dtype={group.dtype} "
                f"bufs={','.join(buf_flags) or 'None'} pad={_bytes_to_mb(group_padded)}"
            )
            # List parameters below
            for param in group.params:
                log_lines.append(f"\t{param_to_name[param]} {tuple(param.shape)}")

        # Add summary
        log_lines.append(
            f"Total comm: {_bytes_to_mb(total_comm_bytes)}, "
            f"Total pad: {_bytes_to_mb(total_padded_bytes)}"
        )

        logger.info("\n".join(log_lines))

    def _resolve_group_grad_dtype(
        self, group: "ParameterGroup", meta_device_init_fp8_params: Dict[str, Tuple[bool, bool]]
    ) -> torch.dtype:
        """Resolve the main gradient dtype for a parameter group."""
        if self.mp_policy.main_grads_dtype is not None:
            # Custom gradient accumulation precision.
            return self.mp_policy.main_grads_dtype
        is_fp8 = isinstance(group.dtype, str) and group.dtype == "float8"
        # BF16 for FP8 parameters, otherwise grad.dtype == param.dtype.
        return torch.bfloat16 if is_fp8 else group.dtype

    def _take_ubr_persistent_data(
        self, buffer: DataParallelBuffer, size: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """Consume canonically preallocated UBR storage, or allocate normally."""
        persistent_data = getattr(self, "_ubr_persistent_data", None)
        if persistent_data is None:
            return torch.empty(size, dtype=dtype, device=self.device)

        data = persistent_data.pop(id(buffer))
        assert data.numel() == size, f"Preallocated UBR size mismatch: {data.numel()} != {size}"
        assert data.dtype == dtype, f"Preallocated UBR dtype mismatch: {data.dtype} != {dtype}"
        return data

    def _init_each_parameter_group_buffers(self, meta_device_init_fp8_params):
        """
        Initialize the buffers for each parameter group.
        """
        # FSDP Sharding Strategy: no-shard, optim, optim_grads, optim_grads_params.
        # Raise on an unrecognized strategy before any buffer is allocated. Which buffers
        # each strategy distributes is resolved per parameter group in the loop below.
        for strategy in get_sharding_strategies_in_use(self.ddp_config):
            _buffer_distribution_for_strategy(strategy)

        """
        Hybrid FSDP (HFSDP) helper buffers for outer-DP optimizer-state sharding.

        Design goal
        ==========
        This design extends Megatron-FSDP's Hybrid / Fully Sharded Data Parallelism
        to support *outer* data-parallel (DP) optimizer-state sharding, without
        complicating the per-rank model weight / grad views that are used by the
        forward and backward passes.

        Core idea
        ==========
        We introduce two(or three) persistent helper buffers:

        - `hfsdp_helper_wbuf`: stores the *true* persistent parameter payload
            in the inner-DP layout (Inner-DP param buffer).
        - `hfsdp_helper_gbuf`: stores the *true* persistent gradient payload
            in the inner-DP layout (Inner-DP grad buffer).
        - `hfsdp_helper_wtbuf`: (optional) stores transpose weights in the inner-DP
            layout for FP8 parameters that require transposition for efficient
            mixed-precision matmuls.

        These buffers own the real storage for parameters and gradients that
        participate in HFSDP sharding. The existing model `weight` buffer and
        `gradient` buffer are simplified to be pure "data-parallel buffers"
        defined only over the DP dimension, and can alias (view into) the
        helper buffers. In other words:

        - Helper buffers: inner-DP-aware, persistent, sharded storage.
        - Model buffers: outer-DP-oriented data-parallel views used for compute,
            and to give the optimizer access to the relevant shards of the helper
            buffers when needed.

        By separating **storage** (helper buffers) from **compute views**
        (model buffers), we can:

        - Keep the model-side DP buffers conceptually simple (they do not need to
            encode Inner-DP vs Outer-DP tiling).
        - Implement fully sharded optimizer states over the DP mesh by sharding
            optimizer states consistently with the model buffers and helper buffers.
        - Control when and how data is synchronized between inner and outer DP
            dimensions on each iteration.

        Data flow per iteration
        =======================
        Compared to the usual Hybrid FSDP data flow (where the last micro-batch
        backward issues a DP all-reduce on gradients), this design explicitly
        uses parameter all-gather and gradient reduce-scatter between the DP and
        inner-DP layouts:

        1. Parameters:
            - Persistent parameter shards live in `hfsdp_helper_wbuf` in inner-DP
                layout.
            - At the beginning of each iteration (before the first micro-batch
                forward), we all-gather DP-sharded parameters to form the inner-DP
                parameter shards in `hfsdp_helper_wbuf`, following the standard
                Hybrid FSDP pattern of making shards "bigger" for compute.
            - The model weight buffer is set up as a DP-only view on top of
                these inner-DP shards. It does not own persistent storage.

        2. Gradients:
            - During backward for each micro-batch, gradients are accumulated into
                the `hfsdp_helper_gbuf` in inner-DP layout.
            - On the last micro-batch backward of the iteration, instead of a DP
                all-reduce, we perform a reduce-scatter that maps the DP gradient
                layout back into outer-DP gradient shards. It reads the helper buffer
                it writes into, so a bucket reduced again in that backward reduce-scatters
                only its new gradient and adds it.
            - Because the model gradient buffer is a view of `hfsdp_helper_gbuf`
                in the current design, the reduced / scattered results effectively
                update both the helper buffer and the model-gradient-buffer view.
            - The optimizer then reads gradients from model-gradient-buffer view
                (DP layout) to perform the update.

        3. Optimizer states:
            - Optimizer states are constructed and kept sharded in the same DP /
                inner-DP pattern as the helper buffers and their model-buffer views.
            - Because parameters and gradients are stored persistently in helper
                buffers and are sharded over DP, the optimizer only ever touches
                fully sharded tensors. This enables *fully sharded* optimizer
                states on the DP group (outer-DP sharding in HFSDP).
            - After the optimizer step, updated parameter shards remain in
                `hfsdp_helper_wbuf`. At the beginning of the next iteration, the
                usual all-gather path re-exposes these updated outer-DP shards
                through the model weight buffer.

        Implementation details
        ======================
        - `hfsdp_helper_wbuf` / `hfsdp_helper_gbuf` (and optionally
            `hfsdp_helper_wtbuf`) are allocated as the canonical storage for all
            HFSDP-managed parameters / gradients. They encode the inner-DP
            partitioning and are aligned with the DP device mesh used for HFSDP
            optimizer sharding.

        - The existing Megatron-FSDP weight and grad buffers are repurposed as
            *outer-DP data-parallel buffers*. They:
            - Have a shape / layout that only reflects the DP dimension.
            - Implemented as views into the helper buffers to avoid extra copies.
            - Serve as the interface tensors that the optimizer code reads from
                and writes to.

        - Synchronization between helper buffers and model buffers is explicit:
            - "param sync" path:
                - At initialization and at the beginning of each iteration, parameters
                are exposed to the model buffer by all-gathering DP-sharded
                parameters into inner-DP shards in `hfsdp_helper_wbuf` and then
                viewing them through the model weight buffer.
            - "grad sync" path:
                - At the last micro-batch backward, we reduce-scatter gradients from
                the inner-DP layout into model gradient buffer as DP shards. Because
                the model gradient buffer is a view of `hfsdp_helper_gbuf`, the
                reduced results are immediately visible through the model gradient buffer
                as well.

        - Outer-DP optimizer-state sharding:
            - Optimizer state tensors are allocated with the same sharding pattern
                as the model buffers along the DP dimension. Each rank only owns the
                local shard of:
                * its parameters (from `model weight buffer`),
                * its gradients (from `model gradient buffer`),
                * and the corresponding optimizer states.
            - This is conceptually similar to ZeRO-style optimizer sharding, but
                implemented on top of Megatron-FSDP's buffer / device-mesh abstractions,
                using the helper buffers as the single source of truth for persistent
                data.

        Notes for maintainers
        =====================
        - When adding new parameters to HFSDP, register them with the helper
            buffers first. The model weight / grad DP buffers should be treated as
            *views* for compute, not as owners of persistent storage.

        - When changing the DP mesh, inner/outer-DP dimension mapping, or the
            sharding strategy, verify that:
            - The helper buffer partitioning matches the intended HFSDP sharding
                (inner-DP).
            - The optimizer state partitioning is kept consistent with the model
                weight and gradient buffer sharding.
            - The synchronization paths correctly map between inner-DP layout
                (helper buffers) and DP-only layout (model buffers), including the
                parameter all-gather at the beginning of the iteration and the
                gradient reduce-scatter on the last micro-batch backward.

        - Any logic that assumes the model weight or gradient buffers own
            persistent data should be updated to read/write from the helper
            buffers instead. The model buffers are intentionally simplified to
            keep the HFSDP optimizer sharding logic centralized in the helper
            layer.
        """
        should_create_hfsdp_helper_buffers = (
            self.dist_index.use_hybrid_fsdp
            and self.ddp_config.outer_dp_sharding_strategy != "no_shard"
        )
        # DP-Outer sharding indexes every DP-wide shard by logical hybrid rank, so all of the
        # buffers it touches are communicated through a DP-Shard helper (created per buffer
        # below) rather than on the hybrid group directly. Weights may be replicated on
        # DP-Shard: such a group reassembles the whole bucket from the DP-wide shards.
        #
        # Gradients may not: DP-Outer reduction reduce-scatters the DP-Shard gradient shard
        # into the DP-wide main gradient shard, which needs a gradient buffer that is sharded
        # on DP-Shard. Strategies that replicate gradients have no such shard to feed it.
        if should_create_hfsdp_helper_buffers:
            unsupported = [
                s
                for s in get_sharding_strategies_in_use(self.ddp_config)
                if s in ("no_shard", "optim")
            ]
            if unsupported:
                # Defense in depth: fully_shard() rejects the same configuration first, so this
                # is only reachable by constructing the buffer directly.
                raise NotImplementedError(  # pragma: no cover
                    "[Megatron-FSDP] DP-Outer sharding requires a DP-Shard strategy that shards "
                    f"gradients (optim_grads or optim_grads_params), but got {unsupported}.\n"
                    "Megatron-FSDP DP-Shard Strategy: "
                    f"{self.ddp_config.data_parallel_sharding_strategy}\nMegatron-FSDP "
                    "DP-Shard Expert Strategy: "
                    f"{self.ddp_config.expert_data_parallel_sharding_strategy}\nMegatron-FSDP "
                    f"DP-Outer Strategy: {self.ddp_config.outer_dp_sharding_strategy}"
                )

        if self.ddp_config.nccl_ub:
            assert self.ddp_config.fsdp_double_buffer, (
                "NCCL UB is only supported with FSDP double buffer. "
                "Please set fsdp_double_buffer=True in the ddp config."
            )

        # Set ParameterGroup.grad_dtype.
        for group in self.parameter_groups:
            group.grad_dtype = self._resolve_group_grad_dtype(group, meta_device_init_fp8_params)

        if self.ddp_config.gradient_reduce_div_fusion:
            # PyTorch uses the first bucket's ReduceOp for the entire coalesced call.
            # Mixing BF16 (pre-scaled SUM) with other dtypes (PREMUL_SUM) is unsafe.
            requires_grad_only = (
                self.only_create_grad_buffer_and_main_weight_buffer_for_param_requires_grad
            )
            for bucket_id, bucket_group in self.bucket_to_bucket_group.items():
                if bucket_id != bucket_group[0]:
                    continue
                grad_comm_dtypes = {
                    self.mp_policy.grad_comm_dtype or self.parameter_groups[i].grad_dtype
                    for i in bucket_group
                    if self.parameter_groups[i].requires_grad or not requires_grad_only
                }
                if len(grad_comm_dtypes) > 1:
                    raise ValueError(
                        "[Megatron-FSDP] gradient_reduce_div_fusion=True is not supported with "
                        "mixed gradient communication dtypes in a coalesced bucket group "
                        f"({', '.join(sorted(str(dtype) for dtype in grad_comm_dtypes))}). "
                        "Set gradient_reduce_div_fusion=False "
                        "(--no-gradient-reduce-div-fusion) or use a single grad_comm_dtype."
                    )

        if self.ddp_config.fsdp_double_buffer and len(self.bucketing_policy.fsdp_unit_modules) > 0:
            # Persistent communication-buffer pooling. The default pool size is two,
            # while combined 1F1B overlap may require a third concurrently-live unit.
            ub_buffer_num = self.ddp_config.fsdp_buffer_count
            # Double Buffer Allocator Choice
            FIXED_POOL_ALLOC_TYPE = (
                MaxPoolAllocator
                if self.ddp_config.megatron_fsdp_max_pool_double_buffer
                else FixedPoolAllocator
            )
            self.weight_alloc = FIXED_POOL_ALLOC_TYPE(
                name="fsdp_params",
                fsdp_param_groups=self.parameter_groups,
                size=ub_buffer_num,
                fallback_to_persistent_buffer=self.ddp_config.fsdp_db_use_persist_buf_on_alloc_fail,
            )
            self.transpose_weight_alloc = FIXED_POOL_ALLOC_TYPE(
                name="fsdp_fp8_transpose_params",
                fsdp_param_groups=self.parameter_groups,
                size=ub_buffer_num,
                fallback_to_persistent_buffer=self.ddp_config.fsdp_db_use_persist_buf_on_alloc_fail,
            )
            # Resolve gradient bucket dtype used for MaxPoolAllocator bucket allocation
            # planning and FixedPoolAllocator unit symmetries. Falls back to each
            # parameter group's main `grad_dtype` when no comm-dtype override is set.
            grad_comm_dtype = self.mp_policy.grad_comm_dtype
            if grad_comm_dtype is not None:
                grad_dtype_fn = lambda pg: grad_comm_dtype  # noqa: E731
            else:
                grad_dtype_fn = operator.attrgetter("grad_dtype")
            self.main_grad_alloc = FIXED_POOL_ALLOC_TYPE(
                name="fsdp_grads",
                fsdp_param_groups=self.parameter_groups,
                size=ub_buffer_num,
                dtype_fn=grad_dtype_fn,
                fallback_to_persistent_buffer=(
                    self.ddp_config.fsdp_db_use_persist_buf_on_alloc_fail
                ),
            )
            if self.dist_index.use_hybrid_fsdp:
                # Only required for custom communication dtype buffer allocation
                # to leverage NCCL UBR for high-precision gradient reduction with
                # low-precision gradient communication over DP-Outer for H(F)SDP.
                # Otherwise, this allocator will never be used.
                self.hsdp_grad_comm_alloc = FIXED_POOL_ALLOC_TYPE(
                    name="hsdp_grad_comm",
                    fsdp_param_groups=self.parameter_groups,
                    size=ub_buffer_num,
                    dtype_fn=grad_dtype_fn,
                    fallback_to_persistent_buffer=(
                        self.ddp_config.fsdp_db_use_persist_buf_on_alloc_fail
                    ),
                )
            self.double_buf_units = self.weight_alloc.fsdp_double_buffer_units
        else:
            self.weight_alloc = StorageResizeBasedBucketAllocator()
            self.transpose_weight_alloc = StorageResizeBasedBucketAllocator()
            self.main_grad_alloc = None
            if self.dist_index.use_hybrid_fsdp:
                # Only required for custom communication dtype buffer allocation
                # for low-precision gradient communication over DP-Outer for H(F)SDP.
                # Otherwise, this allocator will never be used.
                self.hsdp_grad_comm_alloc = None
            self.double_buf_units = []

        self.buffer_all_in_one = True
        buffer_size = {torch.float32: 0, torch.float16: 0, torch.bfloat16: 0, "float8": 0}

        # For all bucket groups (partitioned parameter groups)...
        for group_id, group in enumerate(self.parameter_groups):
            # Expert and non-expert parameters can be sharded differently, so which
            # buffers are distributed is a property of the group, not of the model.
            data_parallel_sharding_strategy = group.sharding_strategy
            buffer_distribution = _buffer_distribution_for_strategy(data_parallel_sharding_strategy)
            is_model_weight_buffer_distributed = buffer_distribution.model_weight
            is_main_weight_buffer_distributed = buffer_distribution.main_weight
            is_grad_buffer_distributed = buffer_distribution.grad

            main_buf_extra_kwargs = {}
            if should_create_hfsdp_helper_buffers:
                # DP-Outer + DP-Shard
                main_buf_dp_group = self.dist_index.get_dp_group(
                    is_expert_parallel=group.is_expert_param
                )
                # DP-Shard
                inner_dp_group = self.dist_index.get_fsdp_group(
                    is_expert_parallel=group.is_expert_param
                )
                main_buf_extra_kwargs["dp_rank"] = self.dist_index.get_logical_hybrid_fsdp_rank(
                    is_expert_parallel=group.is_expert_param
                )
            else:
                # DP-Shard only, since we're not sharding on DP-Outer.
                main_buf_dp_group = self.dist_index.get_fsdp_group(
                    is_expert_parallel=group.is_expert_param
                )

            # Use separate process group for all-gather operations (model_weight_buffer)
            # to enable overlap with gradient reduction operations (main_grad_buffer).
            # This avoids head-of-line blocking between forward all-gather and backward
            # reduce-scatter on the same communicator.
            model_wbuf_dp_group = main_buf_dp_group
            if not should_create_hfsdp_helper_buffers:
                ag_group = self.dist_index.get_fsdp_group(
                    is_expert_parallel=group.is_expert_param, independent_all_gather=True
                )
                if ag_group is not None:
                    model_wbuf_dp_group = ag_group

            gradient_scaling_factor = (
                self.gradient_scaling_factor
                if not group.is_expert_param
                else self.expert_gradient_scaling_factor
            )

            # Model weight buffer (compute) precision.
            is_dtype_float8 = isinstance(group.dtype, str) and group.dtype == "float8"
            param_dtype = torch.uint8 if is_dtype_float8 else group.dtype

            # Check if the parameter group needs a transpose buffer for model weights.
            # Currently, only mxfp8 needs it.
            one_param = group.params[0]
            need_transpose_data = is_float8tensor(one_param) and fp8_need_transpose_data(one_param)
            need_transpose_data_for_meta_device_init = meta_device_init_fp8_params.get(
                self.param_to_name[one_param], (False, False)
            )[1]
            should_create_transpose_weight_buffer = (
                need_transpose_data or need_transpose_data_for_meta_device_init
            )

            # Check if the parameter group requires a grad buffer or main weight buffer.
            should_create_grad_buffer_or_main_weight_buffer = (
                not self.only_create_grad_buffer_and_main_weight_buffer_for_param_requires_grad
                or group.requires_grad
            )

            # Initialize the model weight buffer from bucket parameters.
            if data_parallel_sharding_strategy != "no_shard":
                group.model_weight_buffer = DataParallelBuffer(
                    self.ddp_config,
                    group.params,
                    is_data_distributed=is_model_weight_buffer_distributed
                    and model_wbuf_dp_group.size() > 1,
                    dtype=param_dtype,
                    device=self.device,
                    # Note: This will be DP-Outer + DP-Shard when sharding
                    # the optimizer state in HFSDP, else just DP-Shard when
                    # using basic HSDP or FSDP.
                    data_parallel_group=model_wbuf_dp_group,
                    is_transpose_buffer=False,
                    temporary_bucket_allocator=self.weight_alloc,
                    bucket_id=group_id,
                    chunk_size_factor=group.chunk_size_factor,
                    mem_alloc_context=self.mem_alloc_context,
                    **main_buf_extra_kwargs,
                )
                if should_create_transpose_weight_buffer:
                    group.transpose_weight_buffer = DataParallelBuffer(
                        self.ddp_config,
                        group.params,
                        is_data_distributed=is_model_weight_buffer_distributed
                        and main_buf_dp_group.size() > 1,
                        dtype=param_dtype,
                        device=self.device,
                        data_parallel_group=main_buf_dp_group,
                        is_transpose_buffer=True,
                        temporary_bucket_allocator=self.transpose_weight_alloc,
                        bucket_id=group_id,
                        chunk_size_factor=group.chunk_size_factor,
                        mem_alloc_context=self.mem_alloc_context,
                        **main_buf_extra_kwargs,
                    )

            # Initialize the main weight buffer if a main weight data-type is specified.
            # Otherwise, don't create this buffer, and use the model compute weight buffer instead.
            if (
                should_create_grad_buffer_or_main_weight_buffer
                and self.mp_policy.main_params_dtype is not None
            ):
                group.main_weight_buffer = DataParallelBuffer(
                    self.ddp_config,
                    group.params,
                    is_data_distributed=is_main_weight_buffer_distributed
                    and main_buf_dp_group.size() > 1,
                    dtype=self.mp_policy.main_params_dtype,
                    device=self.device,
                    data_parallel_group=main_buf_dp_group,
                    bucket_id=group_id,
                    chunk_size_factor=group.chunk_size_factor,
                    mem_alloc_context=self.mem_alloc_context,
                    **main_buf_extra_kwargs,
                )

            # Initialize the main grad buffer.
            if should_create_grad_buffer_or_main_weight_buffer:
                assert (
                    group.grad_dtype.is_floating_point
                ), f"Main gradient dtype ({group.grad_dtype}) must be Float."
                group.main_grad_buffer = DataParallelBuffer(
                    self.ddp_config,
                    # Proxy because the number of gradient parameters is the same
                    # as the number of model parameters.
                    group.params,
                    is_data_distributed=is_grad_buffer_distributed and main_buf_dp_group.size() > 1,
                    dtype=group.grad_dtype,
                    device=self.device,
                    # Note: This will be DP-Outer + DP-Shard when sharding
                    # the optimizer state in HFSDP, else just DP-Shard when
                    # using basic HSDP or FSDP.
                    data_parallel_group=main_buf_dp_group,
                    is_transpose_buffer=False,
                    temporary_bucket_allocator=self.main_grad_alloc,
                    gradient_scaling_factor=gradient_scaling_factor,
                    bucket_id=group_id,
                    chunk_size_factor=group.chunk_size_factor,
                    mem_alloc_context=self.mem_alloc_context,
                    **main_buf_extra_kwargs,
                )

                # Track number of elements in the main grad buffer by dtype.
                buffer_size[group.main_grad_buffer.dtype] += group.main_grad_buffer.data_size

            # Initialize the HSDP weight and grad buffers if hsdp full sharding is enabled.
            if should_create_hfsdp_helper_buffers:
                # Every weight buffer gets a DP-Shard helper, whether or not the group shards
                # its weights. DP-Outer sharding indexes shards by logical hybrid rank
                # (inner-major, outer-minor), which does not match the rank ordering of the
                # hybrid process group, so an all-gather issued on the hybrid group would
                # scatter each rank's shard to the wrong offset. The helper re-indexes the
                # bucket onto DP-Shard, whose rank ordering does match, so the weights are
                # always reassembled DP-Outer first and DP-Shard second.
                #
                # When the group shards its weights the helper owns the DP-Shard shard and
                # the group's buffer is a view of one DP-Outer slice of it. When the group
                # keeps them replicated the helper shares the group's storage and only
                # re-indexes it, so the DP-Shard shard is a view into the full bucket.
                if group.model_weight_buffer is not None:
                    group.hfsdp_helper_wbuf = _create_hfsdp_helper_buffer(
                        group.model_weight_buffer,
                        inner_dp_group=inner_dp_group,
                        is_data_distributed=group.model_weight_buffer.is_data_distributed
                        and inner_dp_group.size() > 1,
                    )

                    if group.transpose_weight_buffer is not None:
                        # Transpose buffers exist only for MXFP8 parameters, which no unit test
                        # constructs: the mxfp8 cases are launched on the H100 runners, where
                        # they skip on device capability, and Blackwell only launches files
                        # carrying the launch_on_gb200 marker, which no FSDP test carries.
                        group.hfsdp_helper_wtbuf = _create_hfsdp_helper_buffer(  # pragma: no cover
                            group.transpose_weight_buffer,
                            inner_dp_group=inner_dp_group,
                            is_data_distributed=(
                                group.transpose_weight_buffer.is_data_distributed
                                and inner_dp_group.size() > 1
                            ),
                        )

                if (
                    should_create_grad_buffer_or_main_weight_buffer
                    and group.main_grad_buffer is not None
                    and group.main_grad_buffer.is_data_distributed
                ):
                    group.hfsdp_helper_gbuf = _create_hfsdp_helper_buffer(
                        group.main_grad_buffer,
                        inner_dp_group=inner_dp_group,
                        is_data_distributed=inner_dp_group.size() > 1,
                    )
                    buffer_size[group.main_grad_buffer.dtype] -= group.main_grad_buffer.data_size
                    buffer_size[group.main_grad_buffer.dtype] += group.hfsdp_helper_gbuf.data_size

            # Only create an extra grad comm buffer for HSDP.
            if should_create_grad_buffer_or_main_weight_buffer and self.dist_index.use_hybrid_fsdp:
                # Create a (DP-Shard)-sized gradient communication buffer that manages
                # allocation for custom gradient communication data-types during runtime.
                # If gradient communication data-type customization is not used, the
                # allocator associated with this buffer will never allocate memory.
                # This buffer will never initialize local data, i.e. self.data = None.
                gbuf = group.main_grad_buffer
                fsdp_group = self.dist_index.get_fsdp_group(
                    is_expert_parallel=group.is_expert_param
                )
                hfsdp_kwargs = {}
                if should_create_hfsdp_helper_buffers:
                    hfsdp_kwargs["item_index_map"] = gbuf.item_index_map
                    hfsdp_kwargs["bucket_index"] = gbuf.bucket_index
                    hfsdp_kwargs["shard_bucket_index"] = _get_dp_buffer_shard_bucket_index(
                        gbuf.bucket_index,
                        is_data_distributed=is_grad_buffer_distributed and fsdp_group.size() > 1,
                        data_parallel_world_size=fsdp_group.size(),
                        data_parallel_rank=fsdp_group.rank(),
                    )
                group.hsdp_comm_gbuf = DataParallelBuffer(
                    self.ddp_config,
                    group.params,
                    is_data_distributed=is_grad_buffer_distributed and fsdp_group.size() > 1,
                    # Set allocation to grad_comm_dtype, or default to param(.grad).dtype.
                    dtype=self.mp_policy.grad_comm_dtype,
                    device=gbuf.device,
                    data_parallel_group=fsdp_group,
                    is_transpose_buffer=False,
                    # Use the HSDP gradient communication allocator!
                    temporary_bucket_allocator=self.hsdp_grad_comm_alloc,
                    bucket_id=group_id,
                    chunk_size_factor=group.chunk_size_factor,
                    mem_alloc_context=self.mem_alloc_context,
                    **hfsdp_kwargs,
                )

        if self.ddp_config.nccl_ub and self.ddp_config.fsdp_manual_registration:
            # Materialize every MaxPool tensor before initialization and training
            # can first-touch the slots from rank-dependent CUDA stream timings.
            weight_specs = {}
            transpose_weight_specs = {}
            main_grad_specs = {}
            hsdp_grad_comm_specs = {}
            for bucket_id, group in enumerate(self.parameter_groups):
                weight_buffer = group.model_weight_buffer
                if weight_buffer is not None and weight_buffer.is_data_distributed:
                    weight_specs[bucket_id] = (weight_buffer.bucket_index.size, weight_buffer.dtype)

                transpose_buffer = group.transpose_weight_buffer
                if transpose_buffer is not None and transpose_buffer.is_data_distributed:
                    transpose_weight_specs[bucket_id] = (
                        transpose_buffer.bucket_index.size,
                        transpose_buffer.dtype,
                    )

                grad_buffer = group.hfsdp_helper_gbuf or group.main_grad_buffer
                if grad_buffer is not None and grad_buffer.is_data_distributed:
                    main_grad_specs[bucket_id] = (
                        grad_buffer.bucket_index.size,
                        self.mp_policy.grad_comm_dtype or grad_buffer.dtype,
                    )

                custom_grad_comm_dtype = (
                    group.main_grad_buffer is not None
                    and self.mp_policy.grad_comm_dtype is not None
                    and group.main_grad_buffer.dtype != self.mp_policy.grad_comm_dtype
                )
                if custom_grad_comm_dtype:
                    hsdp_comm_buffer = group.hsdp_comm_gbuf
                    assert hsdp_comm_buffer is not None
                    hsdp_grad_comm_specs[bucket_id] = (
                        hsdp_comm_buffer.bucket_index.size,
                        self.mp_policy.grad_comm_dtype,
                    )

            allocator_specs = (
                (self.weight_alloc, weight_specs),
                (self.transpose_weight_alloc, transpose_weight_specs),
                (self.main_grad_alloc, main_grad_specs),
                (getattr(self, "hsdp_grad_comm_alloc", None), hsdp_grad_comm_specs),
            )
            persistent_buffers = []
            for group in self.parameter_groups:
                group_name_digest = hashlib.sha256(
                    ",".join(sorted(self.param_to_name[param] for param in group.params)).encode()
                ).hexdigest()[:16]
                for buffer_role, buffer in (
                    ("weight", group.hfsdp_helper_wbuf or group.model_weight_buffer),
                    ("transpose_weight", group.hfsdp_helper_wtbuf or group.transpose_weight_buffer),
                ):
                    if buffer is not None:
                        stable_name = (
                            f"persistent:{buffer_role}:expert={group.is_expert_param}:"
                            f"unit={group.fsdp_unit_id}:params={group_name_digest}"
                        )
                        persistent_buffers.append((buffer, stable_name))

            # ProcessGroupNCCL registers memory-pool segments in allocator creation
            # order.  Merge every known long-lived allocation into one global plan
            # sorted by byte size so rank-local MoE parameter-group traversal cannot
            # permute the registration sequence.  Unlike reserving a second pool-
            # sized allocation, this creates only the storage training will consume.
            allocation_plan = []
            for allocator, bucket_specs in allocator_specs:
                if isinstance(allocator, MaxPoolAllocator) and bucket_specs:
                    for size, dtype, buffer_name in allocator.materialization_requests(
                        bucket_specs
                    ):
                        allocation_plan.append(
                            (
                                size * torch.empty((), dtype=dtype).element_size(),
                                "max_pool",
                                allocator,
                                size,
                                dtype,
                                buffer_name,
                            )
                        )

            for buffer, stable_name in persistent_buffers:
                allocation_plan.append(
                    (
                        buffer.data_size * torch.empty((), dtype=buffer.dtype).element_size(),
                        "persistent",
                        buffer,
                        buffer.data_size,
                        buffer.dtype,
                        stable_name,
                    )
                )

            for dtype, size in buffer_size.items():
                if size == 0:
                    continue
                actual_dtype = torch.uint8 if dtype == "float8" else dtype
                allocation_plan.append(
                    (
                        size * torch.empty((), dtype=actual_dtype).element_size(),
                        "all_in_one",
                        dtype,
                        size,
                        actual_dtype,
                        f"all_in_one:{dtype}",
                    )
                )

            ordered_allocation_plan = sorted(
                allocation_plan, key=lambda item: (item[0], str(item[4]), item[1], item[5])
            )
            logical_plan_signature = tuple(
                (num_bytes, request_kind, str(dtype), stable_name)
                for num_bytes, request_kind, _, _, dtype, stable_name in ordered_allocation_plan
            )
            logical_plan_hash = hashlib.sha256(repr(logical_plan_signature).encode()).hexdigest()[
                :12
            ]
            logical_plan_errors = []
            for group in self.ubr_groups:
                group_hashes = [None] * torch.distributed.get_world_size(group)
                torch.distributed.all_gather_object(group_hashes, logical_plan_hash, group=group)
                if any(plan_hash != group_hashes[0] for plan_hash in group_hashes[1:]):
                    hash_rank_counts = defaultdict(int)
                    for plan_hash in group_hashes:
                        hash_rank_counts[plan_hash] += 1
                    logical_plan_errors.append(
                        f"{group.group_desc} (size={group.size()}): {dict(hash_rank_counts)}"
                    )

            has_logical_plan_error = torch.tensor(
                [bool(logical_plan_errors)], dtype=torch.int32, device=self.device
            )
            torch.distributed.all_reduce(has_logical_plan_error, op=torch.distributed.ReduceOp.MAX)
            if has_logical_plan_error.item():
                if logical_plan_errors:
                    logger.error(
                        "[MCORE][FSDP][Manual REG] Logical allocation-plan mismatch: %s",
                        " | ".join(logical_plan_errors),
                    )
                raise RuntimeError(
                    "NCCL memory-pool logical allocation plan differs across an FSDP "
                    "registration group. See the rank-local mismatch log for plan hashes."
                )

            self._ubr_persistent_data = {}
            self._ubr_all_in_one_data = {}
            with self.mem_alloc_context():
                for _, request_kind, owner, size, dtype, buffer_name in ordered_allocation_plan:
                    if request_kind == "max_pool":
                        get_global_memory_buffer().get_tensor([size], dtype=dtype, name=buffer_name)
                        owner.record_materialized(size, dtype, buffer_name)
                    elif request_kind == "persistent":
                        self._ubr_persistent_data[id(owner)] = torch.empty(
                            size, dtype=dtype, device=self.device
                        )
                    else:
                        self._ubr_all_in_one_data[owner] = torch.empty(
                            size, dtype=dtype, device=self.device
                        )
            torch.cuda.synchronize()
            log_single_rank(
                logger,
                logging.INFO,
                f"[MCORE][FSDP][Manual REG] Materialized {len(allocation_plan)} buffers "
                f"({sum(item[0] for item in allocation_plan)} requested bytes) in global order "
                f"(logical plan {logical_plan_hash}).",
            )

        reset_context_args = {"init_param_with_fp8": self.ddp_config.fp8_param_gather}
        module_reset_flag = {}
        if self.reset_parameters_for_meta_device_init_module:
            self.param_to_direct_module = {}
            for name, m in self.module.named_modules():
                for p in m.parameters(recurse=False):
                    self.param_to_direct_module[p] = (name, m)

            if logger.isEnabledFor(logging.INFO) and safe_get_rank() == 0:
                meta_params_numel = 0
                cuda_params_numel = 0
                cpu_params_numel = 0
                for group in self.parameter_groups:
                    for p in group.params:
                        p_numel = to_local_if_dtensor(p).shape.numel()
                        if p.is_meta:
                            meta_params_numel += p_numel
                        elif p.device.type == "cuda":
                            cuda_params_numel += p_numel
                        else:
                            cpu_params_numel += p_numel
                log_str = (
                    f"Meta params numel: {meta_params_numel / 1_000_000:.2f} M, "
                    f"CUDA params numel: {cuda_params_numel / 1_000_000:.2f} M, "
                    f"CPU params numel: {cpu_params_numel / 1_000_000:.2f} M"
                )
                logger.info(log_str)

        # Initialize the model weight buffer data of each parameter group.
        # Specifically, replace the Torch module's parameter data with tensors
        # whose memory managed by the model weight buffer, and store a shard
        # of all the parameters across ranks in the model weight buffer.
        for group in self.parameter_groups:
            wbuf = group.model_weight_buffer
            if wbuf:
                with self.mem_alloc_context():
                    if group.hfsdp_helper_wbuf:
                        _init_hfsdp_helper_and_dp_buffer_data(
                            group.hfsdp_helper_wbuf,
                            wbuf,
                            mem_alloc=lambda size, dtype, buffer=group.hfsdp_helper_wbuf: (
                                self._take_ubr_persistent_data(buffer, size, dtype)
                            ),
                            outer_dp_group=self.dist_index.get_outer_fsdp_group(
                                is_expert_parallel=group.is_expert_param
                            ),
                        )
                    else:
                        # When not using HSDP, the main buffer shards across the FSDP group.
                        wbuf.init_data(
                            self._take_ubr_persistent_data(wbuf, wbuf.data_size, wbuf.dtype)
                        )
                # Allocate some memory to initialize the model.
                bucket = wbuf.fetch_bucket(strict_assignments=False)

            tbuf = group.transpose_weight_buffer
            if tbuf:
                with self.mem_alloc_context():
                    if group.hfsdp_helper_wtbuf:
                        _init_hfsdp_helper_and_dp_buffer_data(
                            group.hfsdp_helper_wtbuf,
                            tbuf,
                            mem_alloc=lambda size, dtype, buffer=group.hfsdp_helper_wtbuf: (
                                self._take_ubr_persistent_data(buffer, size, dtype)
                            ),
                            outer_dp_group=self.dist_index.get_outer_fsdp_group(
                                is_expert_parallel=group.is_expert_param
                            ),
                        )
                    else:
                        # Initialize the transpose buffer.
                        tbuf.init_data(
                            self._take_ubr_persistent_data(tbuf, tbuf.data_size, tbuf.dtype)
                        )
                # Allocate some memory to initialize the model.
                transpose_bucket = tbuf.fetch_bucket(strict_assignments=False)

            mbuf = group.main_weight_buffer
            if mbuf:
                # Manually instantiate an empty tensor into the main weight buffer.
                mbuf.init_data(torch.empty(mbuf.data_size, dtype=mbuf.dtype, device=self.device))
            for item_id, p in enumerate(group.params):
                # Model Weight (Low-Precision) Buffer Initialization
                if wbuf:
                    if self.reset_parameters_for_meta_device_init_module and p.is_meta:
                        m_name, m = self.param_to_direct_module[p]
                        # Validate that the module has a reset_parameters or
                        # _reset_parameters method to initialize this meta
                        # parameter (p.is_meta=True).
                        if not hasattr(m, "reset_parameters") and not hasattr(
                            m, "_reset_parameters"
                        ):
                            raise ValueError(
                                f"[init_model_with_meta_device=True] Module {m_name} "
                                "does not have a reset_parameters or _reset_parameters method."
                            )
                        if not module_reset_flag.get(m_name, False):
                            old_params = list(m.parameters(recurse=False))

                            # If the GPU memory over threshold, empty cache to leave
                            # some memory for initialization of the model on the
                            # CUDA device.
                            if check_gpu_memory(threshold=0.5):
                                gc.collect()
                                torch.cuda.empty_cache()

                            _materialize_meta_tensors(m, self.device)
                            if (
                                HAVE_TE
                                and is_te_min_version("0.9.0")
                                and not isinstance(m, TransformerEngineBaseModule)
                            ):
                                reset_context_args["with_cuda_rng_tracker"] = True
                            with ResetParametersContext(**reset_context_args):
                                # Initialize original model meta parameters.
                                if hasattr(m, "reset_parameters"):
                                    m.reset_parameters()
                                elif hasattr(m, "_reset_parameters"):
                                    m._reset_parameters()
                            module_reset_flag[m_name] = True
                            new_params = list(m.parameters(recurse=False))

                            self._reset_parameters(old_params, new_params)
                            p = group.params[item_id]

                            # After resetting parameters, delete fp8 transpose cache
                            # if we do not need keep cache.
                            if not self.ddp_config.keep_fp8_transpose_cache:
                                for _param in m.parameters(recurse=False):
                                    if is_float8tensor(_param):
                                        fp8_discard_transpose_cache(_param)
                    # Raise error if a meta parameter still exists after initialization.
                    assert not p.is_meta, (self.param_to_name[p], module_reset_flag)

                    p_local = to_local_if_dtensor(p)

                    # Copy the model weight parameter tensor into the buffer.
                    # When distributed, this shards and preserves the data across all ranks.
                    wbuf.set_item(item_id, p_local)
                    if tbuf:
                        tbuf.set_item(item_id, p_local)

                    # Retrieve the newly allocated parameter data from the global bucket.
                    # Attach the bucket-allocated parameter data to the module parameter,
                    # to use the bucket-allocated data for autograd and NCCL.
                    new_param_data = wbuf.get_item_from_bucket(bucket, item_id).view(p_local.shape)
                    if tbuf:
                        new_transpose_data = tbuf.get_item_from_bucket(
                            transpose_bucket, item_id
                        ).view(p_local.shape)
                    else:
                        new_transpose_data = None

                    if is_float8tensor(p_local):
                        # Attach FP8 row-wise data in the FP8 parameter
                        # to slice of the model compute weight bucket.
                        old_param_data = fp8_get_raw_data(p_local)
                        assert old_param_data._base is None
                        new_param_data.detach().copy_(old_param_data)
                        fp8_set_raw_data(p_local, new_param_data)
                        del old_param_data
                        if new_transpose_data is not None:
                            # Attach FP8 col-wise data in the FP8 parameter
                            # to slice of the FP8 transpose bucket.
                            old_transpose_data = fp8_get_raw_data(p_local, True)
                            assert old_transpose_data._base is None
                            new_transpose_data.detach().copy_(old_transpose_data)
                            fp8_set_raw_data(p_local, new_transpose_data, True)
                            del old_transpose_data
                    elif isinstance(p, DTensor):
                        # Same as Tensor case, except for DTensor parameters
                        # in the original model. Tensor = DTensor.to_local().
                        old_param_data = p._local_tensor.data
                        p._local_tensor.data = new_param_data
                        assert old_param_data._base is None
                        p._local_tensor.data.detach().copy_(old_param_data)
                        del old_param_data
                    else:
                        # Detach the bucket-allocated parameter data from the computational graph
                        # before copying the old parameter data into the new parameter data
                        # to prevent backpropagation into a deleted parameter / Tensor.

                        # Copy the values of the original parameter data into the bucket-allocated
                        # parameter data. Detach the module parameter because
                        # parameters that require gradients in the computational
                        # graph do not support in-place operations.
                        old_param_data = p.data
                        p.data = new_param_data
                        assert old_param_data._base is None
                        p.data.detach().copy_(old_param_data)
                        del old_param_data

                # Main Weight (High-Precision) Buffer Initialization
                if mbuf:
                    if hasattr(p, "get_high_precision_init_val"):
                        assert not isinstance(p, DTensor), (
                            self.param_to_name[p],
                            "not support fp8 DTensor.",
                        )
                        # Needed to instantiate FP8 parameters. Requires installing
                        # TransformerEngine.
                        mbuf.set_item(item_id, p.get_high_precision_init_val())
                        p.clear_high_precision_init_val()
                    else:
                        # Insert a copy of the model weight parameter tensor into
                        # the (high-precision) main weight buffer.
                        # Nothing else needs to be done, because the main weights
                        # do not require autograd operations, only possibly sharding.
                        p_local = to_local_if_dtensor(p)
                        assert not is_float8tensor(p_local), (
                            self.param_to_name[p],
                            "fp8 param should use get_high_precision_init_val method.",
                        )
                        mbuf.set_item(item_id, p_local)

            if wbuf and wbuf.is_data_distributed:
                # Free the memory backing the temporarily-allocated bucket associated
                # with this buffer.
                # The module parameters will still reference the (now empty) bucket Tensor.
                # Each rank of the data buffer will persistently store a shard of the module.
                # This reduces the memory footprint of the model in FSDP, such that the only
                # time the entire model's weights are allocated in memory is during initialization,
                # before forward activations and gradients are allocated in training.
                wbuf.free_bucket_storage()

            if tbuf and tbuf.is_data_distributed:
                tbuf.free_bucket_storage()

        # Allocate the main_weight buffer and main_grad buffer data in one buffer.
        if self.buffer_all_in_one:
            preallocated_all_in_one = getattr(self, "_ubr_all_in_one_data", {})
            with self.mem_alloc_context():
                self.buffer = {}
                for dtype, size in buffer_size.items():
                    actual_dtype = torch.uint8 if dtype == "float8" else dtype
                    self.buffer[dtype] = preallocated_all_in_one.pop(
                        dtype,
                        (
                            torch.empty(size, dtype=actual_dtype, device=self.device)
                            if size == 0
                            else None
                        ),
                    )
                    if self.buffer[dtype] is None:
                        self.buffer[dtype] = torch.empty(
                            size, dtype=actual_dtype, device=self.device
                        )
            offset = {torch.float32: 0, torch.float16: 0, torch.bfloat16: 0, "float8": 0}

        def _alloc(dtype, size):
            """
            If using a single buffer for main model weights and gradients,
            allocate memory per dtype buffer with size at the current offset.
            Return the allocated slice of the buffer data Tensor.

            If not using a single buffer, then return an empty Tensor on this device.
            """
            if self.buffer_all_in_one:
                if dtype == torch.uint8:
                    dtype = "float8"
                data = self.buffer[dtype][offset[dtype] : offset[dtype] + size]
                offset[dtype] += size
                return data
            return torch.empty(size, dtype=dtype, device=self.device)

        # Main Gradient Buffer Initialization
        for group in self.parameter_groups:
            gbuf = group.main_grad_buffer
            if not gbuf:
                # No gradient sharding.
                continue
            # Allocate the main grad buffer data, and attach it to the main grad buffer.
            with self.mem_alloc_context():
                if group.hfsdp_helper_gbuf:
                    _init_hfsdp_helper_and_dp_buffer_data(
                        group.hfsdp_helper_gbuf,
                        gbuf,
                        mem_alloc=_alloc,
                        outer_dp_group=self.dist_index.get_outer_fsdp_group(
                            is_expert_parallel=group.is_expert_param
                        ),
                    )
                    group.hfsdp_helper_gbuf.data.zero_()
                else:
                    # When not using HSDP, the main buffer shards across the FSDP group.
                    gbuf.init_data(_alloc(gbuf.dtype, gbuf.data_size))
                    gbuf.data.zero_()
            for item_id, p in enumerate(group.params):
                # Attach the main grad buffer data and metadata to the parameter.
                p._gbuf = group.hfsdp_helper_gbuf if group.hfsdp_helper_gbuf else gbuf
                p._item_id = item_id

                def main_grad_getter(p):
                    # Get gradient buffer and item ID.
                    gbuf = p._gbuf
                    item_id = p._item_id
                    # Need to free a bucket for the incoming bucket if double-buffering.
                    p._megatron_fsdp_model.grad_reduce_pipeline._enforce_double_buffer_limit(
                        [gbuf.bucket_id]
                    )
                    # Make sure main_grad memory is allocated when initially accessed.
                    # When gradients are sharded, we can pre-allocate a communication
                    # bucket to avoid casting to a communication data-type. Otherwise,
                    # return the item backed by the main gradient buffer required to
                    # support un-sharded gradient accumulation at high precision.
                    bucket = gbuf.fetch_bucket(
                        dtype=(
                            self.mp_policy.grad_comm_dtype if p._gbuf.is_data_distributed else None
                        )
                    )
                    # View it as p.shape so you can insert the param.grad into
                    # the bucket seamlessly.
                    return gbuf.get_item_from_bucket(bucket, item_id).view(
                        to_local_if_dtensor(p).shape
                    )

                # Patch the parameter class to include a main_grad property.
                # Utilized in the gradient reduction pipeline to save computed
                # data-parallel gradients on every rank and reduce-scatter them.
                # Enables TransformerEngine's fuse_wgrad_accumulation=True feature
                # which dumps gradients into param.main_grad with zero-copy.
                p.get_main_grad = main_grad_getter.__get__(p)

        # Clean up deallocated memory.
        gc.collect()
        torch.cuda.empty_cache()

    def _reset_parameters(self, old_params, new_params):
        assert len(old_params) == len(new_params)
        param_map = {}
        for old_param, new_param in zip(old_params, new_params):
            param_map[old_param] = new_param
            self.param_to_name[new_param] = self.param_to_name[old_param]
            del self.param_to_name[old_param]

            self.param_to_param_group[new_param] = self.param_to_param_group[old_param]
            del self.param_to_param_group[old_param]

            self.param_to_direct_module[new_param] = self.param_to_direct_module[old_param]
            del self.param_to_direct_module[old_param]

            new_param.requires_grad_(old_param.requires_grad)

            for tp_attr in ["_tensor_parallel_mode"]:
                if getattr(old_param, tp_attr, None) is not None:
                    setattr(new_param, tp_attr, getattr(old_param, tp_attr))

            # For FSDP with delayed_wgrad_compute, `skip_backward_post_hook` needs
            # to be reset on new param for correct grad accumulation of wgrad computation.
            setattr(
                new_param,
                'skip_backward_post_hook',
                getattr(old_param, 'skip_backward_post_hook', False),
            )
        for item_id, p in enumerate(self.params):
            if p in param_map:
                new_p = param_map[p]
                self.params[item_id] = new_p

        for group in self.parameter_groups:
            for item_id, p in enumerate(group.params):
                if p not in param_map:
                    continue
                new_p = param_map[p]
                group.params[item_id] = new_p
                for buf in [
                    group.model_weight_buffer,
                    group.transpose_weight_buffer,
                    group.main_weight_buffer,
                    group.main_grad_buffer,
                    group.hfsdp_helper_wbuf,
                    group.hfsdp_helper_wtbuf,
                    group.hfsdp_helper_gbuf,
                ]:
                    if buf is None:
                        continue
                    buf.param_idx[new_p] = buf.param_idx[p]
                    del buf.param_idx[p]

    def scale_gradients(self, scaling_factor: float) -> None:
        """Scale the gradient data by `scaling_factor`."""
        for group in self.parameter_groups:
            if group.main_grad_buffer is None:
                continue
            group.main_grad_buffer.data *= scaling_factor
        self.update_main_grads()

    def zero_grad(self):
        """
        Zero out the underlying grad_buffer and reset all buckets in preparation
        for the next iteration of training.

        Gradient shards are dereferenced to free memory. However, dereferencing is
        not compatible with (FWD-BWD / full-iteration) CUDA graph-ability, because
        we need to preserve this reference to the sharded gradient generated during
        CUDA graph replay (`setattr` in `update_main_grads` not executed during
        CUDA graph replay, as it is not a CUDA kernel).

        If the gradient is decoupled (precision-aware) or is equivalent to the
        distributed optimizer parameter precision, the gradient shard is a view of
        the Megatron-FSDP sharded gradient buffer. If not, then not dereferencing
        this gradient shard will increase memory utilization as this gradient is a
        persistent casted-copy of the accumulated gradient.
        """
        if not self.ddp_config.megatron_fsdp_cuda_graph_mode:
            # Dereference the sharded gradient to reclaim memory
            # unless a full-iteration CUDA graph is utilized.
            for name, param in self.optimizer_named_parameters:
                param.grad = None
                if hasattr(param, "decoupled_grad"):
                    param.decoupled_grad = None
                if name in self.dist_main_grad:
                    self.dist_main_grad[name]._local_tensor = None

        # Zero the Megatron-FSDP sharded gradient buffer. If param.grad or param.decoupled_grad
        # is a view of this buffer, they will be zero'd as well.
        for group in self.parameter_groups:
            if group.main_grad_buffer:
                group.main_grad_buffer.data.zero_()
            if group.hfsdp_helper_gbuf:
                group.hfsdp_helper_gbuf.data.zero_()
        self.outer_fsdp_group_reduced_buckets.clear()

    def _init_distributed_params(self):
        """
        Register model training and high-precision parameters as optimizer
        named parameters and DTensor(s). Specifically, we utilize the highest
        precision weights available for optimization using fall-back logic
        on mbuf -> wbuf -> orig_param depending on if main_params_dtype is
        specified or "no_shard" is utilized.
        """
        dist_main_weight = {}
        for pg in self.parameter_groups:
            wbuf = pg.model_weight_buffer
            tbuf = pg.transpose_weight_buffer
            mbuf = pg.main_weight_buffer
            for item_id, orig_param in enumerate(pg.params):
                param_name = self.param_to_name[orig_param]

                # If the optimizer state is sharded, we need to track references to shards
                # of the main weight or training weight buffer data for distributed
                # optimization, regardless whether the buffers are sharded or not.
                # mbuf and wbuf won't exist in the case of "no_shard", in which case
                # we simply take the original unsharded parameter weight from the model.
                sharded_optimizer_state = pg.sharding_strategy != "no_shard"

                # Register model training and high-precision parameters as DTensor(s).
                if mbuf:
                    dist_param = make_fsdp_dtensor(
                        local_tensor=mbuf.get_item(item_id, only_shard=sharded_optimizer_state),
                        param=orig_param,
                        dist_index=self.dist_index,
                        is_sharded_param=sharded_optimizer_state,
                        is_expert_param=pg.is_expert_param,
                        run_check=True,
                        update_uneven_dtensor_chunk_meta=True,
                        force_sync_tp_duplicated_param=True,
                    )
                    dist_main_weight[param_name] = dist_param
                elif wbuf:
                    assert tbuf is None, "Transpose buffer should only exist when main params exist"
                    dist_param = make_fsdp_dtensor(
                        local_tensor=wbuf.get_item(item_id, only_shard=sharded_optimizer_state),
                        param=orig_param,
                        dist_index=self.dist_index,
                        is_sharded_param=sharded_optimizer_state,
                        is_expert_param=pg.is_expert_param,
                        run_check=True,
                        update_uneven_dtensor_chunk_meta=True,
                        force_sync_tp_duplicated_param=True,
                    )
                    dist_main_weight[param_name] = dist_param
                else:
                    # If neither the wbuf nor the mbuf are utilized in the case of "no_shard",
                    # we fall-back to using the original parameter data for optimization,
                    # and register the new parameter as a model training weight.
                    dist_param = make_fsdp_dtensor(
                        local_tensor=orig_param.data,
                        param=orig_param,
                        dist_index=self.dist_index,
                        is_sharded_param=False,
                        is_expert_param=pg.is_expert_param,
                        run_check=True,
                        update_uneven_dtensor_chunk_meta=False,
                        force_sync_tp_duplicated_param=True,
                    )
                    dist_main_weight[param_name] = dist_param

        # Store the registered parameters.
        self.dist_main_weight = dist_main_weight
        self.dist_main_grad = {}

    def _init_optimizer_named_parameters(self) -> List[Tuple[str, torch.nn.Parameter]]:
        named_parameters = []
        for pg in self.parameter_groups:
            for item_id, orig_param in enumerate(pg.params):
                param_name = self.param_to_name[orig_param]

                # Set optimizer parameters to DTensor-wrapped parameters.
                if param_name in self.dist_main_weight:
                    param_data = self.dist_main_weight[param_name]
                else:
                    # Could not find registered parameters for distributed optimization.
                    raise ValueError(
                        f"Parameter {param_name} not found in dist model weight "
                        "or dist main weight."
                    )
                dist_param = torch.nn.Parameter(param_data)

                def set_param_attribute_closure(param, orig_param):
                    def set_param_attribute():
                        for attr_name in [
                            "requires_grad",
                            "sequence_parallel",
                            "shared",
                            "tensor_model_parallel",
                            "partition_dim",
                            "partition_stride",
                            "is_embedding_or_output_parameter",
                            "is_embedding_parameter",
                            "_tensor_parallel_mode",
                            "_megatron_fsdp_model",
                            # get_megatron_optimizer classifies a parameter as expert with
                            # `not getattr(param, "allreduce", True)` and routes it to a separate
                            # gradient-norm reduction through "grad_norm_group". The parameters
                            # handed to the optimizer are constructed here, so unless both are
                            # copied every parameter looks non-expert: expert gradients are then
                            # clipped against the dense mesh, and MTP parameters fold into the
                            # main gradient norm.
                            "allreduce",
                            "grad_norm_group",
                            # finalize_model_grads reads this tag from these parameters, which
                            # replace the module's own ones, to sum the TP-partial gradients of
                            # TP-replicated parameters such as GatedDeltaNet's out_norm.
                            "sum_gradients_across_tp_domain",
                        ]:
                            if hasattr(orig_param, attr_name):
                                setattr(param, attr_name, getattr(orig_param, attr_name))

                    return set_param_attribute

                setattr(
                    dist_param,
                    "reset_attribute",
                    set_param_attribute_closure(dist_param, orig_param),
                )
                setattr(dist_param, "orig_param", orig_param)
                setattr(dist_param, "megatron_fsdp_dist_index", self.dist_index)

                # NOTE: megatron_fsdp_slice is used to solve the SwiGLU TP dist-ckpt problem in
                # MCore.
                mbuf = pg.model_weight_buffer
                if mbuf:
                    _start, _end = mbuf._get_item_slice_in_shard(item_id)
                    setattr(dist_param, "megatron_fsdp_slice", slice(_start, _end))

                dist_param.reset_attribute()
                named_parameters.append((param_name, dist_param))

        return named_parameters

    def update_main_grads(self):
        """
        Update the gradients in the model parameters with the main gradients
        from the main gradient buffer. If the model parameters are sharded,
        we only need to update the gradient shard associated with the model
        parameter shard, as both are sharded symmetrically.
        """
        for name, param in self.optimizer_named_parameters:
            orig_param = param.orig_param
            group = self.parameter_groups[self.param_to_param_group[orig_param]]
            gbuf = group.main_grad_buffer
            if gbuf is None:
                # No gradients to attach to the optimizer parameters.
                continue

            # If the optimizer state is sharded, we need to shard the gradient,
            # even if the gradient buffer is not sharded.
            sharded_optimizer_state = group.sharding_strategy != "no_shard"

            # Retrieve the gradient from the gradient buffer.
            item_id = group.main_grad_buffer.param_idx[orig_param]
            optimizer_grad = group.main_grad_buffer.get_item(
                item_id, only_shard=sharded_optimizer_state
            )
            if group.main_weight_buffer is not None and not self.use_decoupled_grad:
                # Convert the gradient to the main weight data-type for optimization.
                # Not needed for decoupled gradients, because the precision-aware
                # optimizer can apply gradients to parameters of different precision!
                optimizer_grad = optimizer_grad.to(param.dtype)

            if name not in self.dist_main_grad:
                # Register the gradient as a distributed tensor.
                self.dist_main_grad[name] = make_fsdp_dtensor(
                    local_tensor=optimizer_grad,
                    param=orig_param,
                    dist_index=self.dist_index,
                    is_sharded_param=sharded_optimizer_state,
                    is_expert_param=group.is_expert_param,
                )
            else:
                # Update the existing distributed tensor with the new gradient.
                if len(orig_param.shape) > 1:
                    local_shape = (-1, *orig_param.shape[1:])
                else:
                    local_shape = (-1,)
                self.dist_main_grad[name]._local_tensor = optimizer_grad.view(local_shape)
            grad = self.dist_main_grad[name]

            if optimizer_grad.numel() == 0:
                grad = None

            # If use_decoupled_grad (i.e. for precision-aware optimizers like TE FusedAdam),
            # install the gradient into param.decoupled_grad.
            if self.use_decoupled_grad:
                setattr(param, "decoupled_grad", grad)
            else:
                # Attach the gradient to the optimizer parameter.
                setattr(param, "grad", grad)

    @property
    def num_buckets(self):
        """Return the number of buckets."""
        return len(self.parameter_groups)

    @torch.no_grad()
    def copy_main_weights_to_model_weights(self):
        """
        Update the model weights from the main weights.

        If FP8 parameters are utilized, this function will quantize the high-precision
        main weights prior to installation into the model compute weight buffers.
        """
        dense_param_quantize_kwargs = {
            "model_params": [],
            "main_params": [],
            "start_offsets": [],
            "fsdp_shard_model_params": [],
        }
        expert_param_quantize_kwargs = copy.deepcopy(dense_param_quantize_kwargs)
        data_parallel_group = None
        expert_data_parallel_group = None
        clear_quantize_kwargs = lambda kwargs: [d.clear() for d in kwargs.values()]

        def _fp8_quantize_params(dense_param_quantize_kwargs, expert_param_quantize_kwargs):
            if len(dense_param_quantize_kwargs["model_params"]) > 0:
                # If we have FP8 parameters, we need to quantize them.
                fp8_quantize(data_parallel_group=data_parallel_group, **dense_param_quantize_kwargs)

            if len(expert_param_quantize_kwargs["model_params"]) > 0:
                # If we have FP8 expert parameters, we need to quantize them.
                fp8_quantize(
                    data_parallel_group=expert_data_parallel_group, **expert_param_quantize_kwargs
                )

            clear_quantize_kwargs(dense_param_quantize_kwargs)
            clear_quantize_kwargs(expert_param_quantize_kwargs)

        # Special handling of blockwise FP8
        BATCH_QUANT_MEMORY_LIMIT_BYTES = 5 * 1024**3  # 5 GB
        blockwise_fp8_weight_buffers = []
        blockwise_fp8_param_buffers = []

        def _batch_quantize_blockwise_fp8_params(
            dense_param_quantize_kwargs, expert_param_quantize_kwargs, blockwise_fp8_param_buffers
        ):
            if len(blockwise_fp8_param_buffers) == 0:
                return

            # Copy original param shards into their blockwise FP8 working buffers
            for bufs in blockwise_fp8_param_buffers:
                bufs["bucket_param"].copy_(bufs["param"])

            # Apply FP8 quantization to blockwise FP8 parameters
            _fp8_quantize_params(dense_param_quantize_kwargs, expert_param_quantize_kwargs)

            # Copy quantized params back from working buffers to original param tensors
            for bufs in blockwise_fp8_param_buffers:
                bufs["param"].copy_(bufs["bucket_param"])
            blockwise_fp8_param_buffers.clear()

            # Free bucket storage for blockwise FP8 weight buffers
            for wbuf in blockwise_fp8_weight_buffers:
                wbuf.free_bucket_storage()
            blockwise_fp8_weight_buffers.clear()

        for pg in self.parameter_groups:
            mbuf = pg.main_weight_buffer
            wbuf = pg.model_weight_buffer
            tbuf = pg.transpose_weight_buffer
            if mbuf is None:
                continue

            if pg.is_expert_param:
                quantize_func_kwargs = expert_param_quantize_kwargs
                expert_data_parallel_group = mbuf.data_parallel_group
            else:
                quantize_func_kwargs = dense_param_quantize_kwargs
                data_parallel_group = mbuf.data_parallel_group

            fp8_params = quantize_func_kwargs["model_params"]
            shard_fp32_from_fp8 = quantize_func_kwargs["main_params"]
            shard_offsets_in_fp8 = quantize_func_kwargs["start_offsets"]
            shard_model_params = quantize_func_kwargs["fsdp_shard_model_params"]

            has_blockwise_fp8_param = False
            for param in pg.params:
                item_id = mbuf.param_idx[param]
                if wbuf:
                    if wbuf.is_data_distributed or mbuf.is_data_distributed:
                        model_param = wbuf.get_item(item_id, only_shard=True)
                        if tbuf:
                            transpose_param = tbuf.get_item(item_id, only_shard=True)
                        else:
                            transpose_param = None
                        main_weight = mbuf.get_item(item_id, only_shard=True)
                        # Quantization needs to know where this rank's main weights sit inside the
                        # parameter, and what it is handed above is a shard of the item. wbuf is
                        # itself unsharded when only the main weights are sharded ("optim" and
                        # "optim_grads"), and asking it to locate the whole item would then report
                        # every rank's shard as starting at the beginning of the parameter.
                        main_weight_in_param = wbuf.locate_item_shard_in_global_item(item_id)
                    else:
                        model_param = wbuf.get_item(item_id)
                        if tbuf:
                            transpose_param = tbuf.get_item(item_id)
                        else:
                            transpose_param = None
                        main_weight = mbuf.get_item(item_id)
                        main_weight_in_param = wbuf.locate_item_in_global_item(item_id)
                else:
                    assert not mbuf.is_data_distributed
                    model_param = to_local_if_dtensor(param)
                    main_weight = mbuf.get_item(item_id)

                # TODO(@kunlunl, @cspades): Currently, we only support FP8 parameters
                # for FSDP, i.e. fully-sharded compute parameters with a high-precision
                # main weight buffer. Would it be possible to add if branches here to
                # quantize the original param (no_shard) or wbuf data (optim, optim_grads)
                # for a seamless user experience and coverage for ZeRO-1 and ZeRO-2?

                if is_blockwise_float8tensor(param):
                    fp8_params.append(param)
                    if model_param.numel() == 0:
                        shard_fp32_from_fp8.append(None)
                        shard_offsets_in_fp8.append(None)
                        shard_model_params.append([None, None])
                    else:
                        shard_fp32_from_fp8.append(main_weight)
                        shard_offsets_in_fp8.append(main_weight_in_param[0])
                        bucket = wbuf.fetch_bucket()
                        b_model_param = wbuf.get_item_from_bucket(bucket, item_id)[
                            slice(*main_weight_in_param)
                        ]
                        assert (
                            transpose_param is None
                        ), "Blockwise FP8 does not support transpose param."
                        shard_model_params.append([b_model_param, None])
                        assert b_model_param.numel() == model_param.numel(), (
                            f"Blockwise FP8 bucket param numel {b_model_param.numel()} does"
                            f" not match model param numel {model_param.numel()}"
                            f" name: {self.param_to_name[param]}"
                        )
                        blockwise_fp8_param_buffers.append(
                            {"bucket_param": b_model_param, "param": model_param}
                        )
                        has_blockwise_fp8_param = True
                    continue

                if is_float8tensor(param):
                    fp8_params.append(param)
                    if model_param.numel() == 0:
                        # Empty parameter.
                        shard_fp32_from_fp8.append(None)
                        shard_offsets_in_fp8.append(None)
                        shard_model_params.append([None, None])
                    else:
                        shard_fp32_from_fp8.append(main_weight)
                        shard_offsets_in_fp8.append(main_weight_in_param[0])
                        shard_model_params.append([model_param, transpose_param])
                    continue

                if model_param.numel() > 0:
                    model_param.data.copy_(main_weight.view(model_param.shape))

            if has_blockwise_fp8_param:
                blockwise_fp8_weight_buffers.append(wbuf)
                if (
                    sum([wbuf.bucket_index.size for wbuf in blockwise_fp8_weight_buffers])
                    > BATCH_QUANT_MEMORY_LIMIT_BYTES
                ):
                    _batch_quantize_blockwise_fp8_params(
                        dense_param_quantize_kwargs,
                        expert_param_quantize_kwargs,
                        blockwise_fp8_param_buffers,
                    )

        _batch_quantize_blockwise_fp8_params(
            dense_param_quantize_kwargs, expert_param_quantize_kwargs, blockwise_fp8_param_buffers
        )
        _fp8_quantize_params(dense_param_quantize_kwargs, expert_param_quantize_kwargs)

        self._all_gather_unsharded_transpose_weights()

    @torch.no_grad()
    # Excluded from coverage because it runs only for MXFP8 parameters, which no unit test
    # constructs: the mxfp8 cases are launched on the H100 runners, where they skip on device
    # capability, and Blackwell only launches files carrying the launch_on_gb200 marker.
    def _all_gather_unsharded_transpose_weights(self):  # pragma: no cover
        """Complete the column-wise FP8 weight buffer from every rank's optimizer shard.

        Quantization writes only the region of the weight buffers that this rank optimizes, because
        the main weights it reads from are sharded. The row-wise buffer is completed by the
        parameter all-gather that runs before the forward pass, but that gather only ever selects
        the row-wise buffer; the transpose buffer is selected only by the pre-backward gather, which
        does not run when the compute weights are unsharded ("optim" and "optim_grads"). Left alone,
        the backward pass reads column-wise weights that were last written at initialization
        outside of this rank's own shard.
        """
        for group in self.parameter_groups:
            mbuf = group.main_weight_buffer
            tbuf = group.transpose_weight_buffer
            if mbuf is None or tbuf is None or tbuf.data is None:
                continue
            # Only when the optimizer shards the main weights (so each rank writes a fraction)
            # while the transpose buffer is unsharded (so nothing else gathers it).
            if not mbuf.is_data_distributed or tbuf.is_data_distributed:
                continue
            if tbuf.data_parallel_group.size() == 1:
                continue
            helper = group.hfsdp_helper_wtbuf
            if helper is None:
                _assert_shard_index_matches_group(tbuf, "transpose weight all-gather")
                torch.distributed.all_gather_into_tensor(
                    output_tensor=tbuf.data,
                    input_tensor=tbuf.get_shard_from_local_buffer(),
                    group=tbuf.data_parallel_group,
                )
                continue

            # Under DP-Outer sharding the main weight shards are indexed by logical hybrid
            # rank, which does not match the hybrid group's rank ordering, so this buffer is
            # completed in the same two stages as the parameter all-gather: DP-Outer first
            # into the DP-Shard shard, then DP-Shard into the whole bucket.
            outer_fsdp_group = self.dist_index.get_outer_fsdp_group(
                is_expert_parallel=group.is_expert_param
            )
            inner_dp_shard = helper.get_shard_from_local_buffer()
            shard_size = inner_dp_shard.numel() // outer_fsdp_group.size()
            outer_rank = outer_fsdp_group.rank()
            torch.distributed.all_gather_into_tensor(
                output_tensor=inner_dp_shard,
                input_tensor=inner_dp_shard[
                    outer_rank * shard_size : (outer_rank + 1) * shard_size
                ],
                group=outer_fsdp_group,
            )
            if helper.data_parallel_group.size() > 1:
                _assert_shard_index_matches_group(helper, "transpose weight all-gather")
                torch.distributed.all_gather_into_tensor(
                    output_tensor=tbuf.data,
                    input_tensor=inner_dp_shard,
                    group=helper.data_parallel_group,
                )

    def all_gather_parameters(self, async_op: bool = True):
        """All gather the parameters.
        Args:
            async_op (bool, optional): Whether to do the all-reduce
                asynchronously. Defaults to False.
        """
        assert all(
            [not g.model_weight_buffer.is_data_distributed for g in self.parameter_groups]
        ), "all_gather_parameters() should only be called when parameters are not sharded."
        assert (
            self.ddp_config.outer_dp_sharding_strategy == "no_shard"
        ), "all_gather_parameters() should not be called when outer-DP sharding is enabled."

        all_gather_ops = []
        for g in self.parameter_groups:
            for buf in [g.model_weight_buffer, g.transpose_weight_buffer]:
                if buf is None:
                    continue
                shard = buf.get_shard_from_local_buffer()
                all_gather_handler = torch.distributed.all_gather_into_tensor(
                    output_tensor=buf.data,
                    input_tensor=shard,
                    group=buf.data_parallel_group,
                    async_op=async_op,
                )
                if async_op:
                    all_gather_ops.append(all_gather_handler)

        for op in all_gather_ops:
            op.wait()

    def reduce_scatter_gradients(self, async_op: bool = True):
        """Reduce scatter the gradients.
        Args:
            async_op (bool, optional): Whether to do the all-reduce
                asynchronously. Defaults to False.
        """
        assert all(
            [not g.main_grad_buffer.is_data_distributed for g in self.parameter_groups]
        ), "reduce_scatter_gradients() should only be called when gradients are not sharded."
        assert (
            self.ddp_config.outer_dp_sharding_strategy == "no_shard"
        ), "reduce_scatter_gradients() should not be called when outer-DP sharding is enabled."

        reduce_scatter_ops = []
        for g in self.parameter_groups:
            gbuf = g.main_grad_buffer
            if gbuf is None:
                continue
            scaling_factor = gbuf.gradient_scaling_factor
            if self.ddp_config.check_for_nan_in_grad:
                _check_nan_in_grad(gbuf.data)
            reduce_op = gradient_reduce_preprocessing(
                gbuf.data,
                scaling_factor,
                self.ddp_config,
                group_size=gbuf.data_parallel_group.size(),
            )
            reduce_scatter_handler = torch.distributed.reduce_scatter_tensor(
                output=gbuf.get_shard_from_local_buffer(),
                input=gbuf.data,
                op=reduce_op,
                group=g.main_grad_buffer.data_parallel_group,
                async_op=async_op,
            )

            if async_op:
                reduce_scatter_ops.append(reduce_scatter_handler)

        for op in reduce_scatter_ops:
            op.wait()

    def all_reduce_gradients(self, async_op: bool = False):
        """All reduce the gradients.
        Args:
            async_op (bool, optional): Whether to do the all-reduce
                asynchronously. Defaults to False.
        """
        assert all(
            [
                not g.main_grad_buffer.is_data_distributed
                for g in self.parameter_groups
                if g.main_grad_buffer
            ]
        ), "all_reduce_gradients() should only be called when gradients are not sharded."
        assert (
            self.ddp_config.outer_dp_sharding_strategy == "no_shard"
        ), "all_reduce_gradients() should not be called when outer-DP sharding is enabled."

        all_reduce_ops = []
        for g in self.parameter_groups:
            gbuf = g.main_grad_buffer
            if gbuf is None:
                continue
            scaling_factor = gbuf.gradient_scaling_factor
            if self.ddp_config.check_for_nan_in_grad:
                _check_nan_in_grad(gbuf.data)
            reduce_op = gradient_reduce_preprocessing(
                gbuf.data,
                scaling_factor,
                self.ddp_config,
                group_size=gbuf.data_parallel_group.size(),
            )
            all_reduce_handler = torch.distributed.all_reduce(
                gbuf.data, op=reduce_op, group=gbuf.data_parallel_group, async_op=async_op
            )
            if async_op:
                all_reduce_ops.append(all_reduce_handler)

        for op in all_reduce_ops:
            op.wait()


def _assert_shard_index_matches_group(dp_buffer: DataParallelBuffer, collective: str) -> None:
    """
    Check that a buffer about to be communicated indexes its shards by its own group's
    rank ordering.

    Collectives like all-gather and reduce-scatter address the shard of rank `r` at offset
    `r * shard_size` in the group they are issued on. A buffer whose `dp_rank` differs from
    its group rank -- which is the case for buffers sharded by logical hybrid FSDP rank --
    would silently have its shards permuted, producing wrong weights or gradients at full
    speed. Communicate such a buffer through its DP-Shard helper instead.
    """
    assert dp_buffer.dp_rank == dp_buffer.data_parallel_group.rank(), (
        f"[Megatron-FSDP] {collective} on bucket {dp_buffer.bucket_id} would permute shards: "
        f"the buffer indexes shards by dp_rank={dp_buffer.dp_rank} but the collective places "
        f"them by group rank={dp_buffer.data_parallel_group.rank()} "
        f"(group size {dp_buffer.dp_world_size})."
    )


def _create_hfsdp_helper_buffer(
    dp_buffer: DataParallelBuffer,
    inner_dp_group: torch.distributed.ProcessGroup,
    is_data_distributed: bool,
) -> DataParallelBuffer:
    """
    Create a Hybrid-FSDP helper DataParallelBuffer on the inner-DP group.

    This helper buffer mirrors the metadata of the original fully
    `dp_buffer` (bucket config, params, allocator, etc.), but binds it to
    the `inner_dp_group` and computes a per-rank `shard_bucket_index`
    appropriate for that group. The resulting buffer is used as the
    HFSDP helper buffer that owns the persistent inner-DP shard of the
    global bucket, while still sharing the same logical bucket indexing
    (`bucket_index`) with the fully DP buffer.

    Parameters
    ==========
    dp_buffer : DataParallelBuffer
        The existing fully data-parallel buffer whose configuration
        and bucket layout should be mirrored.
    inner_dp_group : torch.distributed.ProcessGroup
        The process group representing the inner-DP (HFSDP) data-parallel
        group for this helper buffer.
    is_data_distributed : bool
        Whether the underlying data in this helper buffer is sharded
        across ranks in `inner_dp_group`.

    Returns
    =======
    DataParallelBuffer
        A new DataParallelBuffer configured as the HFSDP helper buffer
        for the given `inner_dp_group`, sharing the same bucket index
        as `dp_buffer` but with an inner-DP `shard_bucket_index`.
    """
    helper_buffer = DataParallelBuffer(
        dp_buffer.ddp_config,
        dp_buffer.params,
        is_data_distributed=is_data_distributed,
        dtype=dp_buffer.dtype,
        device=dp_buffer.device,
        data_parallel_group=inner_dp_group,
        is_transpose_buffer=dp_buffer.is_transpose_buffer,
        temporary_bucket_allocator=dp_buffer.temporary_bucket_allocator,
        # The DP-Shard reduce-scatter is issued on the helper, so it has to carry the
        # scaling that turns the sum of gradients over the whole DP group into an average.
        # The DP-Outer reduction that follows deliberately applies no further scaling.
        gradient_scaling_factor=dp_buffer.gradient_scaling_factor,
        bucket_id=dp_buffer.bucket_id,
        chunk_size_factor=dp_buffer.chunk_size_factor,
        mem_alloc_context=dp_buffer.mem_alloc_context,
        item_index_map=dp_buffer.item_index_map,
        bucket_index=dp_buffer.bucket_index,
        # HFSDP helper buffer shares the same global bucket layout as the
        # fully DP buffer, but computes its own shard_bucket_index because
        # data is distributed across ranks in the inner-DP group.
        shard_bucket_index=_get_dp_buffer_shard_bucket_index(
            bucket_index=dp_buffer.bucket_index,
            is_data_distributed=is_data_distributed,
            data_parallel_world_size=inner_dp_group.size(),
            data_parallel_rank=inner_dp_group.rank(),
        ),
    )

    return helper_buffer


def _init_hfsdp_helper_and_dp_buffer_data(
    hfsdp_helper_buffer: DataParallelBuffer,
    dp_buffer: DataParallelBuffer,
    mem_alloc: Callable[[torch.dtype, int], torch.Tensor],
    outer_dp_group: torch.distributed.ProcessGroup,
) -> None:
    """
    Initialize storage for the HFSDP helper buffer and its corresponding
    fully-DP DataParallelBuffer view.

    The helper buffer is allocated as a single contiguous tensor that
    stores all DP shards for the given bucket. Each rank in the outer-DP
    group then takes its local slice of this storage and exposes it
    through `dp_buffer`, so the fully-DP buffer becomes a view into the helper
    buffer rather than owning separate storage.

    Parameters
    ==========
    hfsdp_helper_buffer : DataParallelBuffer
        The HFSDP helper buffer that owns the full inner-/outer-DP bucket
        storage.
    dp_buffer : DataParallelBuffer
        The fully-DP DataParallelBuffer that should view its local shard
        from `hfsdp_helper_buffer`.
    mem_alloc : Callable[[torch.dtype, int], torch.Tensor]
        Allocation function used to create the backing tensor for the
        helper buffer (dtype, numel).
    outer_dp_group : torch.distributed.ProcessGroup
        Process group for the outer data-parallel dimension. Its rank and
        world size determine which slice of the helper buffer this rank
        sees through `dp_buffer`.
    """
    # Allocate contiguous storage for all outer-DP shards in the helper buffer.
    hfsdp_helper_buffer.init_data(
        mem_alloc(dtype=hfsdp_helper_buffer.dtype, size=hfsdp_helper_buffer.data_size)
    )

    if not dp_buffer.is_data_distributed:
        # The DP buffer holds the whole bucket, so there is no DP-Outer slice to view: it
        # shares the helper's storage outright. The helper still re-indexes that storage
        # onto DP-Shard, which is what the DP-Outer and DP-Shard collectives address.
        dp_buffer.init_data(hfsdp_helper_buffer.data)
        return

    rank = outer_dp_group.rank()
    shard_size = dp_buffer.data_size
    start = shard_size * rank
    end = shard_size * (rank + 1)

    # Each outer-DP rank takes a disjoint slice of the helper buffer as its
    # local DP buffer view. This keeps `dp_buffer` as a view into the
    # helper-owned storage.
    dp_buffer_data = hfsdp_helper_buffer.data[start:end]
    dp_buffer.init_data(dp_buffer_data)


class BucketStatus(Enum):
    """
    An enumeration of possible statuses for a data-parallel communication bucket.

    Attributes:
        EMPTY (int): The bucket is empty and not in use.
        PRESERVED (int): The bucket storage is retained but not ready for use.
        COMMUNICATING (int): The bucket is currently being used for communication.
        READY_TO_USE (int): The bucket is filled with data and ready for use.
    """

    EMPTY = 1
    PRESERVED = 2
    COMMUNICATING = 3
    READY_TO_USE = 4


class GradReducePipeline:
    """
    Pipeline for reducing gradients.
    """

    def __init__(
        self,
        param_and_grad_buffer: ParamAndGradBuffer,
        rs_stream: Optional[torch.cuda.Stream] = None,
        check_nans: bool = False,
    ) -> None:
        self.buffer = param_and_grad_buffer
        # Track the status of ongoing gradient reduce-scatter operations before optimizer step.
        self.grad_reduce_queue = []
        self.bucket_status = {
            # All buckets are initially deallocated / empty after initialization
            # of ParamAndGradBuffer.
            i: BucketStatus.EMPTY
            for i in range(self.buffer.num_buckets)
            if self.buffer.parameter_groups[i].main_grad_buffer
        }
        # Track the number of parameters in each bucket that are ready for gradient reduce-scatter.
        self.bucket_grad_ready_params = [set() for _ in range(self.buffer.num_buckets)]
        self.rs_stream = rs_stream
        self.check_nans = check_nans

        # Init outer-DP group gradient reduction related attributes.
        dist_index = self.buffer.dist_index
        if dist_index.use_hybrid_fsdp:
            # If there are multiple FSDP groups, we need to reduce gradients across groups.
            self.outer_fsdp_group_grad_reduce = True
            self.outer_fsdp_group_grad_reduce_stream = torch.cuda.Stream()
        else:
            self.outer_fsdp_group_grad_reduce = False

    @property
    def num_buckets(self):
        """Return the number of buckets."""
        return self.buffer.num_buckets

    def reset(self):
        """Handle the processing tasks and reset the pipeline."""
        self.wait_for_previous_grad_reduce(0)
        for bucket_id, grad_ready_params in enumerate(self.bucket_grad_ready_params):
            param_list = self.buffer.parameter_groups[bucket_id].params
            n_params = len(param_list)
            param_to_name = self.buffer.param_to_name
            assert len(grad_ready_params) == 0, (
                f"Found {len(grad_ready_params)} out of {n_params} parameters that are ready for "
                f"reduce-scatter/all-reduce, but the pipeline is being reset. "
                f"grad_ready_params: {[param_to_name[p] for p in grad_ready_params]} "
                f"param_list: {[param_to_name[p] for p in param_list]}"
            )

        for bucket_id, _ in self.bucket_status.items():
            gbuf = self.get_fsdp_buffer(bucket_id)
            gbuf.free_bucket_storage()
            gbuf.reset_param_main_grad()
            self.bucket_status[bucket_id] = BucketStatus.EMPTY

    def reduce_gradients(
        self,
        params: List[torch.Tensor],
        suggested_queue_capacity: Optional[int] = None,
        outer_fsdp_group_grad_reduce: bool = False,
    ):
        """Reduce the gradients for the given parameters.
        Args:
            params (List[torch.Tensor]): The parameters.
            suggested_queue_capacity (int, optional): The suggested queue capacity.
                Defaults to None.
            outer_fsdp_group_grad_reduce (bool, optional): Whether to reduce gradients
                across outer-DP groups. Defaults to False.
        """
        # Sort parameters by their bucket IDs to ensure a deterministic processing order.
        # Performing reduce-scatter operations out of order can lead to hangs.
        params = sorted(list(params), key=lambda x: self.buffer.param_to_param_group[x])
        for param in params:
            bucket_id = self.buffer.param_to_param_group[param]
            param_group = self.buffer.parameter_groups[bucket_id]
            if not param.requires_grad:
                assert param_group.requires_grad is False, (
                    f"Param {self.buffer.param_to_name[param]} has requires_grad=False, "
                    f"but it is in a parameter group with requires_grad=True."
                )
                continue
            assert param_group.requires_grad, (
                f"Param {self.buffer.param_to_name[param]} has requires_grad=True, "
                f"but it is in a parameter group with requires_grad=False."
            )

            # Mark grad as ready for reduce-scatter/all-reduce.
            self.bucket_grad_ready_params[bucket_id].add(param)
            bucket_group = self.get_ready_bucket_group_for_reduction(bucket_id)
            if bucket_group:
                self.wait_for_previous_grad_reduce(
                    suggested_queue_capacity=suggested_queue_capacity
                )
                self._bucket_group_gradient_reduce(
                    bucket_group,
                    async_op=True,
                    outer_fsdp_group_grad_reduce=outer_fsdp_group_grad_reduce,
                )

    def wait_for_previous_grad_reduce(
        self, suggested_queue_size: int = 1, suggested_queue_capacity: Optional[int] = None
    ):
        """
        Wait for the previous reduce-scatter/all-reduce to finish.
        Args:
            suggested_queue_size (int, optional): The recommended queue size in
                buckets. Defaults to 1.
            suggested_queue_capacity (Optional[int], optional): The recommended queue capacity
                in number of parameters in all buckets in the reduction queue. Defaults to None.
        """
        if suggested_queue_capacity is not None:
            queue_space = sum(
                [
                    self.buffer.parameter_groups[bucket_id].main_grad_buffer.bucket_index.size
                    for _, _, bucket_id in self.grad_reduce_queue
                ]
            )
            while queue_space > suggested_queue_capacity:
                grad_reduce_event, free_up_grad_bucket, bucket_id = self.grad_reduce_queue.pop(0)
                grad_reduce_event.wait()
                free_up_grad_bucket()
                queue_space -= self.buffer.parameter_groups[
                    bucket_id
                ].main_grad_buffer.bucket_index.size
        else:
            suggested_queue_size = max(0, min(suggested_queue_size, self.buffer.num_buckets - 1))
            while len(self.grad_reduce_queue) > suggested_queue_size:
                grad_reduce_event, free_up_grad_bucket, _ = self.grad_reduce_queue.pop(0)
                grad_reduce_event.wait()
                free_up_grad_bucket()

    def _enforce_double_buffer_limit(self, add_buckets):
        if not self.buffer.ddp_config.fsdp_double_buffer:
            return

        buffer_count = self.buffer.ddp_config.fsdp_buffer_count
        param_groups = self.buffer.parameter_groups
        double_buf_units = set()
        for bucket_id in add_buckets:
            fsdp_unit_id = param_groups[bucket_id].fsdp_unit_id
            if fsdp_unit_id in self.buffer.double_buf_units:
                double_buf_units.add(fsdp_unit_id)
        assert len(double_buf_units) <= buffer_count, (
            f"FSDP buffer pool limit ({buffer_count}) exceeded. "
            f"Current double_buf_units: {double_buf_units}."
        )

        keep_n = len(self.grad_reduce_queue)
        for _, _, bucket_id in reversed(self.grad_reduce_queue):
            fsdp_unit_id = param_groups[bucket_id].fsdp_unit_id
            double_buf_units.add(fsdp_unit_id)
            if len(double_buf_units) > buffer_count:
                keep_n -= 1

        with torch.cuda.stream(self.rs_stream):
            self.wait_for_previous_grad_reduce(keep_n)

    def get_ready_bucket_group_for_reduction(self, bucket_id: int) -> Optional[List[int]]:
        """Checks if all buckets in the bucket group containing the given bucket_id
        are ready for gradient reduction.
        If so, returns the list of ready bucket IDs for reduction; otherwise, returns None.

        Args:
            bucket_id (int): The bucket to mark as ready for reduce-scatter or all-reduce.

        Returns:
            Optional[List[int]]: The bucket group ready for gradient reduction,
            or None if not all buckets are ready.
        """
        # Prepare bucket group for gradient reduce. Note that the
        # some bucket parameters do not require grad, so we need to
        # remove them from the bucket group.
        bucket_group = self.buffer.bucket_to_bucket_group[bucket_id]
        bucket_group = [i for i in bucket_group if self.buffer.parameter_groups[i].main_grad_buffer]
        # If any bucket in the bucket group is not ready, skip the gradient reduce
        # waiting for the bucket group to be all ready before executing.
        for bucket_id in bucket_group:
            param_group = self.buffer.parameter_groups[bucket_id]
            if len(self.bucket_grad_ready_params[bucket_id]) != len(param_group.params):
                return None

        return bucket_group

    def get_fsdp_buffer(self, bucket_id: int) -> DataParallelBuffer:
        """Get the FSDP buffer for the given bucket ID."""
        param_group = self.buffer.parameter_groups[bucket_id]
        # A group only has a DP-Outer helper when its gradients are sharded on the hybrid group.
        # Otherwise the main grad buffer already spans DP-Shard.
        if param_group.hfsdp_helper_gbuf is not None:
            return param_group.hfsdp_helper_gbuf
        return param_group.main_grad_buffer

    def _outer_fsdp_group_and_reduce_op(self, bucket_group: List[int]):
        """Return the DP-Outer group of a bucket group and the op to reduce over it."""
        # Expert and non-expert parameters have their own DP-Outer groups, and a bucket group is
        # homogeneous in that respect (its DP-Shard group is also taken from its first bucket).
        outer_fsdp_group = self.buffer.dist_index.get_outer_fsdp_group(
            is_expert_parallel=self.buffer.parameter_groups[bucket_group[0]].is_expert_param
        )
        # Skip gradient scaling for DP-Outer, because the (DP-Shard, DP-Outer) scaling is
        # already applied.
        if self.buffer.ddp_config.average_in_collective:
            reduce_op = torch.distributed.ReduceOp.AVG
        else:
            reduce_op = torch.distributed.ReduceOp.SUM
        return outer_fsdp_group, reduce_op

    def _outer_fsdp_group_gradient_reduce(self, bucket_group: List[int]):
        """Reduce the accumulated DP-Shard gradient shards of a bucket group over DP-Outer.

        Reduces in place into the main gradient shard, so it is only correct once per
        optimization step. Issues work on the current stream.
        """
        ddp_config = self.buffer.ddp_config
        mp_policy = self.buffer.mp_policy
        outer_fsdp_group, reduce_op = self._outer_fsdp_group_and_reduce_op(bucket_group)
        with _coalescing_manager(outer_fsdp_group):
            # List of gradient accumulation closure tasks.
            # (grad_buffer, reduced_grad)
            grad_accum_closure = []
            for bucket_id in bucket_group:
                # (DP-Shard, DP-Outer) if HFSDP, otherwise just DP-Shard for HSDP
                main_grad_buffer = self.buffer.parameter_groups[bucket_id].main_grad_buffer

                # FSDP buffer can be un-sharded or sharded for HSDP, but sharded for HFSDP.
                # TODO(@cspades): For `optim`, we don't need to reduce the local un-sharded
                # gradient, just the shard updated via reduce-scatter.
                fsdp_grad_buffer = self.get_fsdp_buffer(bucket_id)
                unreduced_grad = fsdp_grad_buffer.data
                assert (
                    main_grad_buffer.dtype == fsdp_grad_buffer.dtype
                ), "Main and DP-Shard gradient buffer must share the exact same dtype."

                # Cast DP-Shard gradient to communication dtype if specified and necessary.
                custom_grad_comm_dtype = (
                    mp_policy.grad_comm_dtype is not None
                    and unreduced_grad.dtype != mp_policy.grad_comm_dtype
                )
                if custom_grad_comm_dtype:
                    # Allocate a custom communication buffer with the HSDP gradient
                    # communication buffer. Introduces copy and memory overhead.
                    hsdp_comm_gbuf = self.buffer.parameter_groups[bucket_id].hsdp_comm_gbuf
                    unreduced_grad = hsdp_comm_gbuf.allocate_bucket_storage(
                        # Allocate memory for the sharded or un-sharded
                        # gradient reduced over DP-Shard.
                        shard=fsdp_grad_buffer.is_data_distributed,
                        dtype=mp_policy.grad_comm_dtype,
                        device=unreduced_grad.device,
                        init_values=unreduced_grad,
                    ).data

                # All-reduce or reduce-scatter the DP-Shard gradients across DP-Outer.
                if ddp_config.outer_dp_sharding_strategy != "no_shard":
                    # Retrieve the (DP-Outer, DP-Shard) gradient shard from the
                    # main gradient buffer which shards across the entire DP group,
                    # i.e. across all DP-Shard and DP-Outer ranks.
                    main_grad_shard = main_grad_buffer.get_shard_from_local_buffer()
                    if custom_grad_comm_dtype:
                        # Scatter back into communication buffer.
                        dp_outer_rank = outer_fsdp_group.rank()
                        output_buffer = unreduced_grad[
                            dp_outer_rank
                            * main_grad_shard.numel() : (dp_outer_rank + 1)
                            * main_grad_shard.numel()
                        ]
                    else:
                        # Scatter directly into the main gradient buffer.
                        output_buffer = main_grad_shard
                    # Reduce-scatter the FSDP gradient buffer shard further
                    # into the (DP-Outer, DP-Shard) gradient shard.
                    torch.distributed.reduce_scatter_tensor(
                        output=output_buffer,
                        input=unreduced_grad,
                        op=reduce_op,
                        group=outer_fsdp_group,
                    )
                    if custom_grad_comm_dtype:
                        # Reduce-scatter output was a temporary communication buffer.
                        grad_accum_closure.append((main_grad_shard, output_buffer))
                else:  # HSDP -> main_grad_buffer = (DP-Shard,)
                    # No DP-Outer sharding, so all-reduce FSDP gradients across DP-Outer.
                    # All FSDP buffers will have reduced un-sharded or sharded gradients.
                    torch.distributed.all_reduce(
                        unreduced_grad, group=outer_fsdp_group, op=reduce_op
                    )
                    if custom_grad_comm_dtype:
                        # Reduction used a temporary communication buffer.
                        grad_accum_closure.append((main_grad_buffer.data, unreduced_grad))

        for main_grad_buffer, reduced_grad in grad_accum_closure:
            # Update the (DP-Outer, DP-Shard) gradient shard in the main gradient buffer.
            # No accumulation should happen in the (DP-Shard, DP-Outer) gradient buffer.
            main_grad_buffer.copy_(reduced_grad)

    def _outer_fsdp_group_new_gradient_reduce(
        self, bucket_group: List[int], new_grad_shards: Dict[int, torch.Tensor]
    ):
        """Reduce a later DP-Shard reduction's gradient shards over DP-Outer and add them.

        `new_grad_shards` maps each bucket to the DP-Shard gradient shard of a reduction after
        the bucket's DP-Outer reduction. It is already in the gradient communication dtype and
        free to overwrite. Issues work on the current stream.
        """
        outer_fsdp_group, reduce_op = self._outer_fsdp_group_and_reduce_op(bucket_group)
        # (main gradient shard, reduced new gradient) pairs to add once the collectives finish.
        grad_accum_closure = []
        with _coalescing_manager(outer_fsdp_group):
            for bucket_id in bucket_group:
                main_grad_buffer = self.buffer.parameter_groups[bucket_id].main_grad_buffer
                main_grad_shard = main_grad_buffer.get_shard_from_local_buffer()
                new_grad_shard = new_grad_shards[bucket_id]
                if self.buffer.ddp_config.outer_dp_sharding_strategy != "no_shard":
                    # Reduce-scatter in place into this rank's slice of the new shard.
                    dp_outer_rank = outer_fsdp_group.rank()
                    reduced_grad = new_grad_shard[
                        dp_outer_rank
                        * main_grad_shard.numel() : (dp_outer_rank + 1)
                        * main_grad_shard.numel()
                    ]
                    torch.distributed.reduce_scatter_tensor(
                        output=reduced_grad,
                        input=new_grad_shard,
                        op=reduce_op,
                        group=outer_fsdp_group,
                    )
                else:  # HSDP -> main_grad_buffer = (DP-Shard,)
                    torch.distributed.all_reduce(
                        new_grad_shard, group=outer_fsdp_group, op=reduce_op
                    )
                    reduced_grad = new_grad_shard
                grad_accum_closure.append((main_grad_shard, reduced_grad))

        for main_grad_shard, reduced_grad in grad_accum_closure:
            main_grad_shard += reduced_grad

    def _bucket_group_gradient_reduce(
        self,
        bucket_group: List[int],
        async_op: bool = False,
        outer_fsdp_group_grad_reduce: bool = False,
    ) -> bool:
        """Mark the bucket ready for reduce-scatter/all-reduce, if all bucket in
        the bucket group are ready, then do the reduce-scatter/all-reduce.
        Args:
            bucket_id (int): The bucket to be marked.
            bucket_group (List[int]): The bucket group to be reduced.
            async_op (bool, optional): Whether to do the reduce-scatter/all-reduce
                asynchronously. Defaults to False.
        Returns:
            bool: True if the bucket is go for reduce-scatter/all-reduce.
        """
        # When using FSDP double buffer, waiting for the necessary bucket to be
        # released ensures that our double buffer will not explode due to too
        # many empty bucket requests.
        ddp_config = self.buffer.ddp_config
        mp_policy = self.buffer.mp_policy
        if ddp_config.fsdp_double_buffer:
            self._enforce_double_buffer_limit(bucket_group)

        current_stream = torch.cuda.current_stream()
        reduce_scatter_stream = (
            self.rs_stream if self.rs_stream is not None else torch.cuda.current_stream()
        )
        reduce_scatter_stream.wait_stream(current_stream)

        # A bucket group can be reduced again after its DP-Outer reduction, e.g. a weight shared
        # with an MTP layer that runs a separate backward pass. Its shard already holds a
        # DP-Outer-reduced gradient, so the new DP-Shard gradient shard is kept apart and
        # reduced over DP-Outer on its own, then added. Reduction is linear, so the sum matches.
        new_grad_shards = None
        if (
            outer_fsdp_group_grad_reduce
            and not self.buffer.outer_fsdp_group_reduced_buckets.isdisjoint(bucket_group)
        ):
            new_grad_shards = {}
            # Only a sharded DP-Shard buffer reduces a fresh bucket holding just the new gradient.
            # Other buffers reduce their accumulated contents in place, so reducing them twice
            # in one step would double-count already at the DP-Shard level.
            if not all(self.get_fsdp_buffer(i).is_data_distributed for i in bucket_group):
                param_names = [
                    self.buffer.param_to_name[p]
                    for i in bucket_group
                    for p in self.buffer.parameter_groups[i].params
                ]
                raise NotImplementedError(
                    f"[Megatron-FSDP] The gradients of {param_names} were reduced more than "
                    "once in an optimization step after their DP-Outer reduction. This is only "
                    "supported when their gradients are sharded over DP-Shard, i.e. with "
                    "optim_grads or optim_grads_params and a DP-Shard group of more than one rank."
                )

        # DP-Shard Gradient Reduction
        dp_group = self.get_fsdp_buffer(bucket_group[0]).data_parallel_group
        with torch.cuda.stream(reduce_scatter_stream):
            with _coalescing_manager(dp_group):
                # List of gradient accumulation closure tasks.
                # (grad_buffer, reduced_grad)
                grad_accum_closure = []
                for bucket_id in bucket_group:
                    bucket_strategy = self.buffer.parameter_groups[bucket_id].sharding_strategy

                    # Get the DP-Shard gradient buffer associated with this bucket ID.
                    gbuf = self.get_fsdp_buffer(bucket_id)

                    # Get the unreduced gradients associated with the gradient buffer.
                    unreduced_grad_bucket = gbuf.fetch_bucket(
                        dtype=mp_policy.grad_comm_dtype if gbuf.is_data_distributed else None
                    )
                    # NOTE(@cspades): `no_shard` or `optim`
                    # Un-sharded gradient buffers accumulate un-reduced gradients locally
                    # without allocating an un-sharded buffer. For custom communication
                    # data-type(s), an extra un-sharded buffer needs to be allocated!
                    custom_grad_comm_dtype = (
                        mp_policy.grad_comm_dtype is not None
                        and unreduced_grad_bucket.data.dtype != mp_policy.grad_comm_dtype
                    )
                    if not gbuf.is_data_distributed and custom_grad_comm_dtype:
                        # Create a custom communication buffer with gbuf.
                        # Introduces copy and memory overhead.
                        unreduced_grad_bucket = gbuf.allocate_bucket_storage(
                            dtype=mp_policy.grad_comm_dtype,
                            device=unreduced_grad_bucket.data.device,
                            init_values=unreduced_grad_bucket.data,
                        )
                    unreduced_grad = unreduced_grad_bucket.data

                    # Pre-scale unsharded bucket gradient and prepare the ReduceOp.
                    scaling_factor = gbuf.gradient_scaling_factor
                    reduce_op = gradient_reduce_preprocessing(
                        unreduced_grad,
                        scaling_factor,
                        ddp_config,
                        group_size=gbuf.data_parallel_group.size(),
                    )

                    # Gradients are copied into an unsharded buffer under 'no_shard' and
                    # 'optim' (reduced once per optimization cycle), and accumulated into
                    # the sharded buffer otherwise.
                    accumulate_reduced_grad = bucket_strategy not in ["no_shard", "optim"]

                    # Reduce-scatter or all-reduce the unsharded gradient.
                    if bucket_strategy == "no_shard":
                        # All-reduce un-sharded gradients from every rank.
                        torch.distributed.all_reduce(
                            unreduced_grad, op=reduce_op, group=gbuf.data_parallel_group
                        )
                        if custom_grad_comm_dtype:
                            # Reduction used a temporary communication buffer.
                            grad_accum_closure.append(
                                # Un-sharded buffer data.
                                (gbuf.data, unreduced_grad, accumulate_reduced_grad)
                            )
                    else:
                        # Slice a gradient shard from the communication bucket.
                        grad_shard = gbuf.get_shard_from_bucket(unreduced_grad_bucket)

                        _assert_shard_index_matches_group(gbuf, "gradient reduce-scatter")

                        # Execute the reduce-scatter collective.
                        torch.distributed.reduce_scatter_tensor(
                            output=grad_shard,
                            input=unreduced_grad,
                            op=reduce_op,
                            group=gbuf.data_parallel_group,
                        )

                        # Track closure tasks to accumulate the reduced gradient shard.
                        # NOTE: If the gradient buffer is unsharded and no communication
                        # bucket is allocated, then the output bucket shard is backed by
                        # the unsharded gradient buffer and the reduce-scatter result
                        # has already been installed into the gradient buffer.
                        if new_grad_shards is not None:
                            new_grad_shards[bucket_id] = grad_shard
                        elif gbuf.is_data_distributed or custom_grad_comm_dtype:
                            grad_accum_closure.append(
                                # Target for sharded or un-sharded gradient buffers.
                                (
                                    gbuf.get_shard_from_local_buffer(),
                                    grad_shard,
                                    accumulate_reduced_grad,
                                )
                            )

                    # Mark bucket ID as CUDA work-in-progress.
                    self.bucket_status[bucket_id] = BucketStatus.COMMUNICATING

            for local_grad, reduced_grad, accumulate_reduced_grad in grad_accum_closure:
                if accumulate_reduced_grad:
                    # Accumulate the reduced gradient into the local gradient buffer.
                    # Accumulation data-type is type-promoted with respect to the
                    # accumulated gradient and the buffer main_grads_dtype.
                    local_grad += reduced_grad
                else:
                    # Copy the reduced gradient into the main gradient buffer.
                    local_grad.copy_(reduced_grad)

            # Record a checkpoint for the event to synchronize against the reduce-scatter stream.
            reduce_scatter_view_out_event = reduce_scatter_stream.record_event()

        # DP-Outer Gradient Reduction
        if outer_fsdp_group_grad_reduce:
            # Wait on the DP-Shard reduction before further reduction.
            self.outer_fsdp_group_grad_reduce_stream.wait_stream(reduce_scatter_stream)
            with torch.cuda.stream(self.outer_fsdp_group_grad_reduce_stream):
                if new_grad_shards is None:
                    self._outer_fsdp_group_gradient_reduce(bucket_group)
                else:
                    self._outer_fsdp_group_new_gradient_reduce(bucket_group, new_grad_shards)
            self.buffer.outer_fsdp_group_reduced_buckets.update(bucket_group)
            # The bucket and communication buffers are free once DP-Outer is done with them.
            reduce_scatter_view_out_event = self.outer_fsdp_group_grad_reduce_stream.record_event()

        free_up_grad_bucket_func = {}
        for bucket_id in bucket_group:

            def get_closure(bucket_id):
                def free_up_grad_bucket():
                    # Empty the set of parameters that are ready for gradient reduction.
                    self.bucket_grad_ready_params[bucket_id] = set()
                    gbuf = self.get_fsdp_buffer(bucket_id)
                    # The allocating stream can differ from the current one under the 1F1B
                    # overlap schedule, which runs some gradient hooks on its communication
                    # stream. PyTorch's caching allocator, which backs the temporary bucket,
                    # lets the allocating stream reuse the memory as soon as it is freed, so
                    # that stream must wait for the reduce-scatter first, or it could
                    # overwrite the bucket while the reduce-scatter still reads it.
                    allocation_stream = gbuf.bucket_allocation_stream
                    if (
                        allocation_stream is not None
                        and allocation_stream != torch.cuda.current_stream()
                    ):
                        allocation_stream.wait_event(reduce_scatter_view_out_event)
                    # Free the memory backing the temporarily-allocated communication
                    # bucket associated with this buffer. Only exists for sharded
                    # gradient buffers, or if a custom gradient data-type is used!
                    gbuf.free_bucket_storage()
                    # Gradient reduction completed, can de-reference param.main_grad.
                    gbuf.reset_param_main_grad()
                    hsdp_comm_gbuf = self.buffer.parameter_groups[bucket_id].hsdp_comm_gbuf
                    if hsdp_comm_gbuf is not None:
                        # Also de-allocate any communication buffers used for H(F)SDP.
                        hsdp_comm_gbuf.free_bucket_storage()
                    # Mark the bucket as deallocated / empty.
                    self.bucket_status[bucket_id] = BucketStatus.EMPTY

                return free_up_grad_bucket

            free_up_grad_bucket_func[bucket_id] = get_closure(bucket_id)

        if async_op:
            for bucket_id, free_up_grad_bucket in free_up_grad_bucket_func.items():
                self.grad_reduce_queue.append(
                    (reduce_scatter_view_out_event, free_up_grad_bucket, bucket_id)
                )
            return True

        reduce_scatter_view_out_event.wait()
        for free_up_grad_bucket in free_up_grad_bucket_func.values():
            free_up_grad_bucket()
        return True


class PrefetchOrder(Enum):
    """
    An enumeration of possible prefetch orders for data-parallel operations.

    Attributes:
        FORWARD_PASS_ORDER (int): Prefetch in the order of forward pass computation.
        BACKWARD_PASS_ORDER (int): Prefetch in the order of backward pass computation.
    """

    FORWARD_PASS_ORDER = 0
    BACKWARD_PASS_ORDER = 1


class AllGatherPipeline:
    """
    Pipeline for all-gathering parameters.
    """

    def __init__(
        self,
        param_and_grad_buffer: ParamAndGradBuffer,
        ag_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        self.buffer = param_and_grad_buffer
        self.ag_stream = ag_stream
        # Track the status of all-gather operations for each bucket.
        self.param_gather_event_map: Dict[Tuple[int, bool], Tuple[Any, Callable[[], None]]] = {}
        # One DP-Outer event may be shared by all buckets in a coalesced group.
        self.outer_bucket_ready_events: Dict[Tuple[int, bool], torch.cuda.Event] = {}
        # Buckets whose row-wise weights are re-gathered by activation recompute in backward.
        self.recompute_buckets: set = set()
        # All buckets are initially deallocated / empty after initialization of ParamAndGradBuffer.
        self.bucket_status = {}
        for i in range(self.buffer.num_buckets):
            for bwd in [False, True]:
                self.bucket_status[self.get_bucket_key(i, bwd)] = BucketStatus.EMPTY

        # Track whether each bucket can be deallocated.
        self.bucket_can_be_released = {}
        for i in range(self.buffer.num_buckets):
            for bwd in [False, True]:
                self.bucket_can_be_released[self.get_bucket_key(i, bwd)] = False

        # Map each bucket to the bucket group it belongs to by enumerated ID.
        # Made to collect a subset of buckets in the same bucket group.
        self.bucket_to_bucket_group = {}
        group_id = 0
        for bucket_group in self.buffer.bucket_to_bucket_group.values():
            new_group = False
            for bucket_id in bucket_group:
                if bucket_id not in self.bucket_to_bucket_group:
                    new_group = True
                    break
            if new_group:
                group_id += 1
                for bucket_id in bucket_group:
                    self.bucket_to_bucket_group[bucket_id] = group_id

        if (
            self.buffer.dist_index.use_hybrid_fsdp
            and self.buffer.ddp_config.outer_dp_sharding_strategy != "no_shard"
        ):
            # If there are multiple FSDP groups and full sharding, we need to
            # all-gather parameters across groups.
            self.outer_fsdp_group_param_gather_stream = torch.cuda.Stream()

    def get_bucket_key(self, bucket_id, bwd):
        """Get the key for the bucket."""
        has_transpose_buffer = (
            self.buffer.parameter_groups[bucket_id].transpose_weight_buffer is not None
        )
        return (bucket_id, has_transpose_buffer and bwd)

    @property
    def num_buckets(self):
        """Return the number of buckets."""
        return self.buffer.num_buckets

    def reset(self, preserve_non_fsdp_units: bool = True):
        """Reset the pipeline state.

        Non-FSDP-unit buckets are preserved by default because their params may
        be read across module boundaries. Setting preserve_non_fsdp_units=False
        releases all bucket storage and is intended only for debugging when the
        model will not be reused.
        """
        if len(self.param_gather_event_map) > 0:
            warnings.warn(
                (
                    f"There are still pending all-gather tasks, process them. "
                    f"Bucket status: {self.bucket_status}."
                ),
                UserWarning,
            )
            while len(self.param_gather_event_map) > 0:
                bucket_id, bwd = next(iter(self.param_gather_event_map))
                self.wait_bucket_ready(bucket_id, bwd)

        # A prefetched DP-Outer gather may not have reached DP-Inner if execution
        # stopped early. It must finish before the optimizer updates its buffer.
        # Use a device-side wait (not event.synchronize()): host sync is illegal on
        # events recorded during CUDA graph capture / full-iteration CUDA graphs.
        if self.outer_bucket_ready_events:
            current_stream = torch.cuda.current_stream()
            synchronized_events = set()
            for event in self.outer_bucket_ready_events.values():
                if id(event) not in synchronized_events:
                    current_stream.wait_event(event)
                    synchronized_events.add(id(event))
            self.outer_bucket_ready_events.clear()

        for bucket_id in range(self.num_buckets):
            group = self.buffer.parameter_groups[bucket_id]
            # A bucket whose model weights are not sharded is preserved even inside an
            # FSDP unit, which happens when expert and non-expert parameters use
            # different sharding strategies.
            is_unit_bucket = group.fsdp_unit_id is not None and group.has_sharded_model_weights()
            for bwd in [False, True]:
                bucket_key = self.get_bucket_key(bucket_id, bwd)
                # If preserve_non_fsdp_units is set, then do not release buckets
                # associated with FSDP non-units. Instead, mark the bucket as PRESERVED
                # (not NEW) so a later all-gather refreshes preserved non-unit bucket
                # storage in place.
                if preserve_non_fsdp_units and not is_unit_bucket:
                    self.bucket_status[bucket_key] = BucketStatus.PRESERVED
                else:
                    self.bucket_can_be_released[bucket_key] = True
        self.recycle_unused_buckets()

        expected_statuses = (BucketStatus.EMPTY,)
        if preserve_non_fsdp_units:
            expected_statuses += (BucketStatus.PRESERVED,)

        assert all(status in expected_statuses for status in self.bucket_status.values()), (
            f"There are still working buckets, it is not safe to reset. "
            f"bucket_status: {self.bucket_status}."
        )
        assert all(
            [not can_be_released for can_be_released in self.bucket_can_be_released.values()]
        ), (
            f"The bucket can be released table is in an abnormal state, not safe to reset. "
            f"bucket_can_be_released: {self.bucket_can_be_released}."
        )

    def _extend_by_fsdp_units(
        self, bucket_ids: List[int], prefetch_order: PrefetchOrder, num_units: int
    ) -> List[int]:
        """Extend a bucket list through ``num_units`` subsequent FSDP units."""
        if num_units <= 0:
            return list(sorted(set(bucket_ids)))

        parameter_groups = self.buffer.parameter_groups
        result = set(bucket_ids)
        seen_units = {
            parameter_groups[bucket_id].fsdp_unit_id
            for bucket_id in result
            if parameter_groups[bucket_id].fsdp_unit_id is not None
        }
        new_units = 0
        step = 1 if prefetch_order == PrefetchOrder.FORWARD_PASS_ORDER else -1
        bucket_id = (max(result) + 1) if step > 0 else (min(result) - 1)

        while 0 <= bucket_id < self.buffer.num_buckets:
            bucket_group = self.buffer.bucket_to_bucket_group[bucket_id]
            group_units = {
                parameter_groups[group_bucket_id].fsdp_unit_id
                for group_bucket_id in bucket_group
                if parameter_groups[group_bucket_id].fsdp_unit_id is not None
            }
            unseen_units = group_units - seen_units
            if unseen_units and new_units >= num_units:
                break

            result.update(bucket_group)
            seen_units.update(unseen_units)
            new_units += len(unseen_units)
            bucket_id = (max(result) + 1) if step > 0 else (min(result) - 1)

        return list(sorted(result))

    def _extend_by_prefetch_size(
        self,
        bucket_ids: List[int],
        prefetch_order: PrefetchOrder,
        suggested_prefetch_size: Optional[int],
        bwd: bool,
        outer_fsdp_group_param_gather: bool = False,
    ) -> List[int]:
        """Extend a bucket list using the communication-size heuristic. Buckets that need
        neither a DP-Outer nor a DP-Shard all-gather count zero toward the size. Extension
        stops once the prefetched size reaches `suggested_prefetch_size`, so the last bucket
        group added may exceed it."""
        parameter_groups = self.buffer.parameter_groups
        allgathered_bucket_ids = set(bucket_ids)

        def next_bucket_id():
            if prefetch_order == PrefetchOrder.FORWARD_PASS_ORDER:
                candidate = min(allgathered_bucket_ids) + 1
                while candidate in allgathered_bucket_ids:
                    candidate += 1
            else:
                candidate = max(allgathered_bucket_ids) - 1
                while candidate in allgathered_bucket_ids:
                    candidate -= 1
            if candidate < 0 or candidate >= self.buffer.num_buckets:
                return None
            return candidate

        if suggested_prefetch_size is None:
            suggested_prefetch_size = 500_000_000

        def needs_outer_gather(bucket_id):
            group = parameter_groups[bucket_id]
            if not outer_fsdp_group_param_gather or group.hfsdp_helper_wbuf is None:
                return False
            outer_fsdp_group = self.buffer.dist_index.get_outer_fsdp_group(
                is_expert_parallel=group.is_expert_param
            )
            return outer_fsdp_group.size() > 1

        def all_gather_size(bucket_id):
            if not (
                needs_outer_gather(bucket_id) or self.get_fsdp_buffer(bucket_id).is_data_distributed
            ):
                return 0
            return parameter_groups[bucket_id].model_weight_buffer.bucket_index.size

        prefetched_size = 0
        bucket_id = next_bucket_id()
        while bucket_id is not None and prefetched_size < suggested_prefetch_size:
            if self.buffer.ddp_config.fsdp_double_buffer:
                candidate_buckets = self.buffer.bucket_to_bucket_group[bucket_id]
                if not self._persistent_allocators_can_fit(
                    sorted(allgathered_bucket_ids) + candidate_buckets, bwd
                ):
                    break

            new_bucket_ids = set(self.buffer.bucket_to_bucket_group[bucket_id])
            new_bucket_ids -= allgathered_bucket_ids
            prefetched_size += sum(all_gather_size(new_id) for new_id in new_bucket_ids)
            allgathered_bucket_ids |= new_bucket_ids
            bucket_id = next_bucket_id()

        return sorted(allgathered_bucket_ids)

    def _group_buckets(self, bucket_ids: List[int]) -> Dict[int, List[int]]:
        """Group selected buckets by their coalesced collective group."""
        grouped_buckets = {}
        for bucket_id in bucket_ids:
            group_id = self.bucket_to_bucket_group[bucket_id]
            grouped_buckets.setdefault(group_id, []).append(bucket_id)
        return grouped_buckets

    def _launch_outer_bucket_group(
        self, buckets: List[int], bwd: bool, record_ready_event: bool = False
    ) -> Optional[torch.cuda.Event]:
        """Launch one coalesced DP-Outer gather and optionally record its completion."""
        parameter_groups = self.buffer.parameter_groups
        outer_stream = self.outer_fsdp_group_param_gather_stream
        outer_stream.wait_stream(torch.cuda.current_stream())
        ready_event = None
        with torch.cuda.stream(outer_stream):
            is_expert_parallel = parameter_groups[buckets[0]].is_expert_param
            outer_fsdp_group = self.buffer.dist_index.get_outer_fsdp_group(
                is_expert_parallel=is_expert_parallel
            )
            with _coalescing_manager(outer_fsdp_group, async_ops=False):
                for bucket_id in buckets:
                    inner_dp_wbuf = self.get_fsdp_buffer(bucket_id, bwd=bwd)
                    # DP-Shard shard of the bucket: the helper's own storage when the weights
                    # are sharded, a view into the replicated bucket when they are not. Either
                    # way its DP-Outer slices are contiguous and ordered by DP-Outer rank, so
                    # this rank's optimizer shard sits at slice `rank` and the gather fills the
                    # DP-Shard shard in place.
                    inner_dp_shard = inner_dp_wbuf.get_shard_from_local_buffer()
                    shard_size = inner_dp_shard.numel() // outer_fsdp_group.size()
                    rank = outer_fsdp_group.rank()
                    torch.distributed.all_gather_into_tensor(
                        output_tensor=inner_dp_shard,
                        input_tensor=inner_dp_shard[rank * shard_size : (rank + 1) * shard_size],
                        group=outer_fsdp_group,
                    )
            if record_ready_event:
                ready_event = torch.cuda.Event()
                ready_event.record(outer_stream)
        return ready_event

    def _launch_outer_prefetches(self, bucket_ids: List[int], bwd: bool) -> None:
        """Launch DP-Outer gathers that have not already been scheduled."""
        pending_bucket_ids = [
            bucket_id
            for bucket_id in bucket_ids
            if self.get_bucket_key(bucket_id, bwd) not in self.outer_bucket_ready_events
        ]
        for buckets in self._group_buckets(pending_bucket_ids).values():
            ready_event = self._launch_outer_bucket_group(buckets, bwd=bwd, record_ready_event=True)
            assert ready_event is not None
            for bucket_id in buckets:
                self.outer_bucket_ready_events[self.get_bucket_key(bucket_id, bwd)] = ready_event

    def all_gather_params(
        self,
        params: List[torch.Tensor],
        prefetch: bool = False,
        prefetch_order: PrefetchOrder = PrefetchOrder.FORWARD_PASS_ORDER,
        suggested_AG_prefetch_size: Optional[int] = None,
        async_param_gather: bool = True,
        outer_fsdp_group_param_gather: bool = False,
        bwd: bool = False,
        recompute: bool = False,
    ):
        """All-gather the params. If prefetch is enabled, prefetch next buckets
        in the order of `prefetch_order`.

        Args:
            params (List[torch.Tensor]): The list of params to be all-gathered.
            prefetch (bool, optional): Whether to prefetch the next bucket. Defaults to False.
            prefetch_order (PrefetchOrder, optional): The order of prefetching.
                Defaults to PrefetchOrder.FORWARD_PASS_ORDER.
            suggested_AG_prefetch_size (Optional[int], optional):
                The suggested prefetch size for all-gathering. Defaults to None.
            outer_fsdp_group_param_gather (bool, optional):
                Whether to all-gather parameters across DP-Outer. Defaults to False.
            bwd (bool, optional):
                Whether to all-gather column-wise parameters instead of row-wise parameters
                for the backward pass for formats that require a transpose buffer like MXFP8.
            recompute (bool, optional): Whether this is a row-wise (`bwd=False`) gather for
                the forward that activation recompute re-runs during the backward pass. The
                gathered buckets that have a transpose buffer are recorded, and later backward
                gathers also gather the row-wise weights of recorded buckets in their window.
        """
        assert not (bwd and recompute), "Recompute gathers are row-wise (bwd=False)."
        if len(params) == 0:
            return

        gather_kwargs = dict(
            prefetch_order=prefetch_order,
            suggested_AG_prefetch_size=suggested_AG_prefetch_size,
            async_param_gather=async_param_gather,
            outer_fsdp_group_param_gather=outer_fsdp_group_param_gather,
        )
        window = self._all_gather_bucket_window(params, prefetch=prefetch, bwd=bwd, **gather_kwargs)
        if recompute:
            self._record_recompute_buckets(window)
        elif bwd:
            self._gather_recompute_buckets(window, gather_kwargs)

    def _record_recompute_buckets(self, bucket_ids: List[int]) -> None:
        """Record the buckets whose row-wise weights a recomputed forward re-gathered.
        Buckets without a transpose buffer use the same weights in forward and backward.
        Nothing is recorded with double buffering, whose pool holds at most two FSDP units."""
        if self.buffer.ddp_config.fsdp_double_buffer:
            return
        parameter_groups = self.buffer.parameter_groups
        self.recompute_buckets.update(
            bucket_id
            for bucket_id in bucket_ids
            if parameter_groups[bucket_id].transpose_weight_buffer is not None
        )

    def _gather_recompute_buckets(self, bucket_ids: List[int], gather_kwargs: dict) -> None:
        """Gather the row-wise weights of the recorded buckets among `bucket_ids` that are
        not already gathered, so that their recomputed forward does not wait on them."""
        pending = [
            bucket_id
            for bucket_id in bucket_ids
            if bucket_id in self.recompute_buckets
            and self.bucket_status[self.get_bucket_key(bucket_id, bwd=False)]
            in (BucketStatus.EMPTY, BucketStatus.PRESERVED)
        ]
        if not pending:
            return
        params = [
            param
            for bucket_id in pending
            for param in self.buffer.parameter_groups[bucket_id].params
        ]
        self._all_gather_bucket_window(params, prefetch=False, bwd=False, **gather_kwargs)

    def _all_gather_bucket_window(
        self,
        params: List[torch.Tensor],
        prefetch: bool = False,
        prefetch_order: PrefetchOrder = PrefetchOrder.FORWARD_PASS_ORDER,
        suggested_AG_prefetch_size: Optional[int] = None,
        async_param_gather: bool = True,
        outer_fsdp_group_param_gather: bool = False,
        bwd: bool = False,
    ) -> List[int]:
        """All-gather the buckets of `params` and, if `prefetch`, the buckets prefetched after
        them, as described in `all_gather_params`. Return all of these bucket IDs, including
        those that were already gathered."""
        ag_buckets = [self.buffer.param_to_param_group[item] for item in params]
        ag_buckets = list(sorted(set(ag_buckets)))  # Sort in order of unique bucket ID.
        parameter_groups = self.buffer.parameter_groups
        if self.buffer.ddp_config.fsdp_double_buffer and not self._persistent_allocators_can_fit(
            ag_buckets, bwd
        ):
            raise ValueError(
                f"FSDP buckets {ag_buckets} do not fit in the configured persistent "
                f"buffer pools (fsdp_buffer_count={self.buffer.ddp_config.fsdp_buffer_count})."
            )

        # Do not release the buckets that are being all-gathered.
        no_fsdp_units = True
        for bucket_id in ag_buckets:
            self.bucket_can_be_released[self.get_bucket_key(bucket_id, bwd)] = False
            fsdp_unit_id = parameter_groups[bucket_id].fsdp_unit_id
            if fsdp_unit_id is not None and fsdp_unit_id >= 0:
                no_fsdp_units = False

        should_prefetch = prefetch and not (
            # When double buffering, if parameters are not members of FSDP units,
            # we should skip pre-fetch to efficiently supply buffers from the pool.
            # Non-unit module pre-fetch can run inside other FSDP unit modules and
            # un-shard irrelevant model components that pointlessly steal buffer
            # allocations from the expected FSDP unit allocation and violating
            # the configured persistent-buffer limit.
            self.buffer.ddp_config.fsdp_double_buffer
            and no_fsdp_units
        )
        pipeline_hfsdp_gathers = (
            self.buffer.ddp_config.hfsdp_param_gather_overlap
            and self.buffer.dist_index.use_hybrid_fsdp
            and self.buffer.ddp_config.outer_dp_sharding_strategy == "optim"
        )
        outer_ag_buckets = []

        if should_prefetch:
            ag_buckets = self._extend_by_prefetch_size(
                ag_buckets,
                prefetch_order,
                suggested_AG_prefetch_size,
                bwd,
                outer_fsdp_group_param_gather=outer_fsdp_group_param_gather,
            )

        if pipeline_hfsdp_gathers and outer_fsdp_group_param_gather:
            outer_ag_buckets = self._extend_by_fsdp_units(
                ag_buckets, prefetch_order, 1 if should_prefetch else 0
            )

        if outer_ag_buckets:
            self._launch_outer_prefetches(outer_ag_buckets, bwd)

        # Do not release the buckets that are requested by this call, even if
        # they are already ready and do not need a new all-gather.
        for bucket_id in ag_buckets:
            self.bucket_can_be_released[self.get_bucket_key(bucket_id, bwd)] = False

        extended_buckets = ag_buckets
        # Only all-gather on buckets that have not been allocated yet or whose
        # persistent storage was preserved but is not ready for use.
        ag_buckets = [
            bucket_id
            for bucket_id in ag_buckets
            if self.bucket_status[self.get_bucket_key(bucket_id, bwd)]
            in (BucketStatus.EMPTY, BucketStatus.PRESERVED)
        ]
        if len(ag_buckets) == 0:
            return extended_buckets

        # Divide buckets into aggregate groups. We need to reconstruct the bucket groups
        # because the all-gather parameter groups may be a subset of the buckets.
        bucket_group_to_buckets = self._group_buckets(ag_buckets)

        # Coalesce all-gather operations for all buckets in the same data-parallel-group
        for _, buckets in bucket_group_to_buckets.items():
            all_gather_stream = (
                self.ag_stream if self.ag_stream is not None else torch.cuda.current_stream()
            )
            if pipeline_hfsdp_gathers:
                # Wait only for these buckets. The DP-Outer stream may continue
                # prefetching the next FSDP unit while DP-Inner gathers this one.
                for bucket_id in buckets:
                    outer_event = self.outer_bucket_ready_events.get(
                        self.get_bucket_key(bucket_id, bwd)
                    )
                    if outer_event is not None:
                        all_gather_stream.wait_event(outer_event)
            elif outer_fsdp_group_param_gather:
                self._launch_outer_bucket_group(buckets, bwd=bwd)
                # Wait for the DP-Outer group all-gather to finish.
                all_gather_stream.wait_stream(self.outer_fsdp_group_param_gather_stream)

            # Coalesce the asynchronous NCCL operations in this context.
            all_gather_stream.wait_stream(torch.cuda.current_stream())
            dp_group = self.get_fsdp_buffer(buckets[0]).data_parallel_group
            with torch.cuda.stream(all_gather_stream):
                with _coalescing_manager(
                    dp_group, async_ops=async_param_gather
                ) as coalescing_event:
                    for bucket_id in buckets:
                        # All-gather the module weights from each FSDP buffer shard
                        # into an allocated bucket containing unsharded weights.
                        self.async_bucket_gather(bucket_id, bwd)

            # Replace the parameter all-gather event with coalescing event.
            for bucket_id in buckets:
                bucket_key = self.get_bucket_key(bucket_id, bwd)
                _, mark_bucket_ready_to_use = self.param_gather_event_map[bucket_key]
                self.param_gather_event_map[bucket_key] = (
                    coalescing_event,
                    mark_bucket_ready_to_use,
                )

        # Wait for all-gather to finish
        if not async_param_gather:
            for bucket_id in buckets:
                self.wait_bucket_ready(bucket_id, bwd)

        return extended_buckets

    def wait_bucket_ready(self, bucket_id, bwd, empty_ok=False):
        """Wait for the bucket to be ready."""
        bucket_key = self.get_bucket_key(bucket_id, bwd)

        if self.bucket_status[bucket_key] == BucketStatus.READY_TO_USE:
            # Already ready to use.
            return
        if self.bucket_status[bucket_key] in (BucketStatus.EMPTY, BucketStatus.PRESERVED):
            if empty_ok:
                return
            # Bucket should not be empty or merely preserved here; this implies that
            # the bucket was not allocated, was not made ready for use, or NCCL
            # operations are not complete.
            raise ValueError(f"Bucket {bucket_id} is {self.bucket_status[bucket_key].name}.")

        # Wait for asynchronous / overlapped NCCL operations to complete.
        param_gather_event, mark_bucket_ready_to_use = self.param_gather_event_map.pop(bucket_key)
        param_gather_event.wait()
        mark_bucket_ready_to_use()

    @torch.no_grad()
    def release_bucket(self, bucket_id, bwd, lazy: bool = False):
        """
        Release the specified parameter bucket, freeing its associated buffer storage.

        This function marks or frees the memory of a parameter bucket depending on
        whether lazy release is enabled. It ensures that buckets are not released
        while still being communicated or in use by the pipeline.

        Args:
            bucket_id (int): Identifier of the bucket to be released.
            bwd (bool): Indicates if the release is triggered during the backward pass.
            lazy (bool, optional): Determines when the parameter buffer (bucket) is released.
                - If False, the buffer is released immediately.
                - If True, the release is deferred until just before the all-gather pipeline
                requests a new buffer. The delayed release is performed by invoking
                `recycle_unused_buckets`.

        Raises:
            ValueError: If the specified bucket is currently in communication and
                cannot be safely released.

        Notes:
            - Buckets marked as lazy will be released later when the pipeline determines
            they are no longer needed.
            - If the bucket has a transpose weight buffer (used in FP8 backward passes),
            this buffer is freed; otherwise, the model weight buffer is released.
            - This function should NOT be invoked on buckets associated with modules not
            identified as FSDP unit modules, even when weights are sharded in the case of
            `optim_grads_params`. Non-unit modules should remain persistently allocated
            because they do not satisfy FSDP unit module state requirements, e.g. their
            parameters are simultaneously modified or shared with other modules.
        """
        bucket_key = self.get_bucket_key(bucket_id, bwd)
        if self.bucket_status[bucket_key] == BucketStatus.EMPTY:
            return

        if lazy:
            # Mark the bucket can be released later.
            self.bucket_can_be_released[bucket_key] = True
            return

        self.wait_bucket_ready(bucket_id, bwd, empty_ok=True)
        if self.bucket_status[bucket_key] == BucketStatus.COMMUNICATING:
            raise ValueError(f"Bucket {bucket_id} is communicating.")

        if bwd and self.buffer.parameter_groups[bucket_id].transpose_weight_buffer is not None:
            buf = self.buffer.parameter_groups[bucket_id].transpose_weight_buffer
        else:
            buf = self.buffer.parameter_groups[bucket_id].model_weight_buffer

        buf.free_bucket_storage()
        self.bucket_status[bucket_key] = BucketStatus.EMPTY

    def recycle_unused_buckets(self):
        """Recycle the unused buckets."""
        for bucket_key, can_be_released in self.bucket_can_be_released.items():
            if can_be_released:
                bucket_id, is_transpose_weight = bucket_key[0], bucket_key[1]
                self.release_bucket(bucket_id, is_transpose_weight)
                self.bucket_can_be_released[bucket_key] = False

    def get_fsdp_buffer(self, bucket_id: int, bwd=False) -> DataParallelBuffer:
        """
        Get the FSDP / DP-Shard buffer with the given bucket ID.
        If bwd=True, return the FSDP transpose buffer instead.
        """
        param_group = self.buffer.parameter_groups[bucket_id]
        # Weight helpers exist only under DP-Outer sharding, where they carry the DP-Shard
        # view of the bucket. Otherwise the group's own buffer already spans DP-Shard.
        if bwd and param_group.transpose_weight_buffer is not None:
            # See _all_gather_unsharded_transpose_weights: no unit test builds a transpose buffer.
            if param_group.hfsdp_helper_wtbuf is not None:  # pragma: no cover
                return param_group.hfsdp_helper_wtbuf
            return param_group.transpose_weight_buffer
        if param_group.hfsdp_helper_wbuf is not None:
            return param_group.hfsdp_helper_wbuf
        return param_group.model_weight_buffer

    def _persistent_allocators_can_fit(self, bucket_ids: List[int], bwd: bool) -> bool:
        """Check pool capacity, including allocations live before this all-gather call."""
        allocator_buckets = defaultdict(list)
        for bucket_id in set(bucket_ids):
            allocator = self.get_fsdp_buffer(bucket_id, bwd=bwd).temporary_bucket_allocator
            allocator_buckets[allocator].append(bucket_id)

        allocator_releasable_buckets = defaultdict(set)
        for bucket_key, can_be_released in self.bucket_can_be_released.items():
            if not can_be_released:
                continue
            bucket_id, release_bwd = bucket_key
            allocator = self.get_fsdp_buffer(bucket_id, bwd=release_bwd).temporary_bucket_allocator
            if bucket_id not in allocator_buckets[allocator]:
                allocator_releasable_buckets[allocator].add(bucket_id)

        return all(
            allocator.can_allocate(requested_buckets, allocator_releasable_buckets[allocator])
            for allocator, requested_buckets in allocator_buckets.items()
        )

    @torch.no_grad()
    def async_bucket_gather(self, bucket_id, bwd) -> None:
        """All-gather the bucket and set the items."""
        bucket_key = self.get_bucket_key(bucket_id, bwd)

        self.bucket_can_be_released[bucket_key] = False
        if self.bucket_status[bucket_key] in (
            BucketStatus.COMMUNICATING,
            BucketStatus.READY_TO_USE,
        ):
            return

        self.bucket_status[bucket_key] = BucketStatus.COMMUNICATING

        # Retrieve the buffer associated with the DP-Shard PG
        # that backs the model compute weights.
        wbuf = self.get_fsdp_buffer(bucket_id, bwd)

        # Lazy release the unused buckets.
        self.recycle_unused_buckets()

        # Allocate an empty bucket to store the module weights.
        bucket = wbuf.fetch_bucket(set_param_data=True)

        _assert_shard_index_matches_group(wbuf, "parameter all-gather")

        # All-gather the module weights in each buffer shard into the allocated bucket.
        # Now each rank will have a copy of this FSDP unit module's weights.
        param_gather_event = torch.distributed.all_gather_into_tensor(
            output_tensor=bucket.data,
            input_tensor=wbuf.get_shard_from_local_buffer(),
            group=wbuf.data_parallel_group,
            async_op=True,
        )

        def get_closure(bucket_id, bwd):
            @torch.no_grad()
            def mark_bucket_ready_to_use():
                # Mark the bucket as ready to use - all NCCL operations are complete.
                self.bucket_status[self.get_bucket_key(bucket_id, bwd)] = BucketStatus.READY_TO_USE

            return mark_bucket_ready_to_use

        mark_bucket_ready_to_use = get_closure(bucket_id, bwd)

        # Track the async all-gather operation for the bucket.
        self.param_gather_event_map[self.get_bucket_key(bucket_id, bwd)] = (
            param_gather_event,
            mark_bucket_ready_to_use,
        )


@torch.no_grad()
def gradient_reduce_preprocessing(grad_data, scaling_factor, ddp_config, group_size=None):
    """
    Gradient reduce preprocessing for gradient averaging and gradient scaling.

    Scales ``grad_data`` in place wherever the returned reduce operation cannot apply the
    scaling itself.

    Args:
        grad_data (torch.Tensor): The unreduced gradient, scaled in place if needed.
        scaling_factor (Optional[float]): The scale to apply to the gradient sum over the
            reduction group, or None to sum the gradients without scaling. With
            ``average_in_collective``, the AVG reduction already divides by the group size,
            so this is the residual scale applied on top of it instead: 1.0 for non-expert
            parameters, and the expert data parallel size divided by the data parallel size
            for expert parameters.
        ddp_config (DistributedDataParallelConfig): The gradient reduction configuration.
        group_size (Optional[int]): The reduction group's rank count; None skips the
            one-rank case below.

    Returns:
        torch.distributed.ReduceOp: The operation to reduce ``grad_data`` with.
    """

    # TODO(@cspades): Clean up this logic in conjunction with
    # gradient reduction arguments: calculate_per_token_loss,
    # and average_in_collective.
    if scaling_factor is None:
        # No scaling - use SUM reduction.
        reduce_op = torch.distributed.ReduceOp.SUM
    elif ddp_config.average_in_collective:
        # AVG divides by the group size, so any residual scale has to be applied here.
        # Expert gradients are averaged over the expert data parallel group, which is
        # narrower than the data parallel group the loss is averaged over, and dropping
        # their residual scale leaves them too large by that ratio. MCore DDP likewise
        # applies any non-unit scale before its AVG reduction.
        if scaling_factor != 1.0:
            grad_data.mul_(scaling_factor)
        reduce_op = torch.distributed.ReduceOp.AVG
    elif group_size == 1:
        # A reduction over a single rank degenerates into a copy, which does not necessarily
        # carry the pre-multiplier of a premul-sum reduction, so scale the gradient directly.
        # The scale is 1/dp_cp_size while the reduction runs over a narrower group, so a
        # one-rank group arises whenever expert parallelism spans the data parallel domain,
        # and again under HFSDP when DP-Shard holds a single rank.
        grad_data.mul_(scaling_factor)
        reduce_op = torch.distributed.ReduceOp.SUM
    elif ddp_config.gradient_reduce_div_fusion and grad_data.dtype != torch.bfloat16:
        # Fused SUM reduction.
        reduce_op = torch.distributed._make_nccl_premul_sum(scaling_factor)
    else:
        # Scale gradients with SUM reduction.
        grad_data.mul_(scaling_factor)
        reduce_op = torch.distributed.ReduceOp.SUM

    return reduce_op


def _check_nan_in_grad(grad: torch.Tensor):
    """
    Check if there are any NaN or Inf in grad.
    """
    # Compute gradient norm.
    grad_norm = torch.linalg.norm(grad)
    if torch.isnan(grad_norm) or not torch.isfinite(grad_norm):
        raise ValueError(
            f"[Megatron-FSDP](check_for_nan_in_grad=True) Detected NaN or Inf in wgrad: {grad}"
        )


def check_gpu_memory(threshold=0.9):
    """
    Check if the GPU memory is over the threshold.
    Args:
        threshold (float, optional): The threshold to check if the GPU memory is over.
            Defaults to 0.9.
    Returns:
        bool: True if the GPU memory is over the threshold.
    """
    if not torch.cuda.is_available():
        return False
    device = torch.cuda.current_device()
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    total = torch.cuda.get_device_properties(device).total_memory

    allocated_ratio = allocated / total
    reserved_ratio = reserved / total

    near_full = allocated_ratio >= threshold or reserved_ratio >= threshold

    if near_full:
        log_single_rank(
            logger,
            logging.INFO,
            f"GPU Memory: Allocated: {allocated_ratio:.2%}, Reserved: {reserved_ratio:.2%}",
        )
    return near_full


class ResetParametersContext:
    """
    Context manager for resetting parameters for meta device initialization module.
    """

    def __init__(self, init_param_with_fp8=False, with_cuda_rng_tracker=False):
        self.init_param_with_fp8 = init_param_with_fp8
        self.with_cuda_rng_tracker = with_cuda_rng_tracker

    def __enter__(self):
        self.stack = ExitStack()
        if self.init_param_with_fp8:
            # FIXME(@cspades): This appears to be a legacy dependency that is not needed for
            # more recent versions of TransformerEngine, which only requires this context during
            # TransformerEngineBaseModule.__init__. Should be removed if backwards compatibility
            # is confirmed, because overwrites the quantized_model_init context specified by user.
            assert (
                HAVE_TE
            ), "TransformerEngine is required for using FP8 parameters with Megatron-FSDP."
            # Retrieve import for quantized_model_init (new) or fp8_model_init (old).
            # Will be nullcontext if TE is not installed.
            te_quantized_model_init_cls = get_quantized_model_init_context_cls()
            if te_quantized_model_init_cls is not nullcontext:
                # Enable TE quantized parameter context manager.
                args = {"enabled": True}
                if (
                    "preserve_high_precision_init_val"
                    in inspect.signature(te_quantized_model_init_cls).parameters
                ):
                    # Required for Megatron-FSDP + FP8 parameters.
                    args["preserve_high_precision_init_val"] = True
                self.stack.enter_context(te_quantized_model_init_cls(**args))

        if self.with_cuda_rng_tracker:
            # Megatron / TE RNG tracker needs to be initialized and seeded by the user or FW
            # as needed for model parallelisms that require consistent RNG across ranks.
            cuda_rng_tracker = get_cuda_rng_tracker()
            if _MODEL_PARALLEL_RNG_TRACKER_NAME in cuda_rng_tracker.states_:
                # Only fork the RNG tracker if the _MODEL_PARALLEL_RNG_TRACKER_NAME seed is added.
                self.stack.enter_context(get_cuda_rng_tracker().fork())

        return self

    def __exit__(self, *exc_details):
        self.stack.__exit__(*exc_details)


def override_sharded_param_methods_with_safety_checks(params, all_gather_pipeline):
    """
    Override the methods of the parameters to prevent undefined behavior.
    Args:
        params (List[torch.Tensor]): The parameters to add hint on shard to functions.
        all_gather_pipeline (AllGatherPipeline): The all-gather pipeline.
    """
    for p in params:
        to_function = p.to
        cpu_function = p.cpu

        def override_sharded_param_to_function_closure(p, to_function):
            def override_sharded_param_to_function(*args, **kwargs):
                if p._typed_storage()._size() == 0:
                    warnings.warn(
                        "The parameter may be sharded by Megatron-FSDP, "
                        "no actual 'to' operation is performed."
                    )
                    return torch.empty([])
                return to_function(*args, **kwargs)

            return override_sharded_param_to_function

        setattr(p, "to", override_sharded_param_to_function_closure(p, to_function))

        def override_sharded_param_cpu_function_closure(p, cpu_function):
            def override_sharded_param_cpu_function(*args, **kwargs):
                if p._typed_storage()._size() == 0:
                    warnings.warn(
                        "The parameter may be sharded by Megatron-FSDP, "
                        "no actual 'cpu' operation is performed."
                    )
                    return torch.empty([], device="cpu")
                return cpu_function(*args, **kwargs)

            return override_sharded_param_cpu_function

        setattr(p, "cpu", override_sharded_param_cpu_function_closure(p, cpu_function))


def _dtype_size(dtype: torch.dtype) -> int:
    """
    Get the size of the dtype. Note that many data-types un-common to ML
    or not supported by NCCL communication (e.g. CFloat) are listed here
    for mixed-precision coverage and to avoid allocating a dummy Tensor.

    Args:
        dtype (torch.dtype): The dtype to get the size of.
    Returns:
        int: The size of the dtype.
    """
    if dtype == torch.float16 or dtype == torch.bfloat16 or dtype == torch.int16:
        return 2
    elif dtype == torch.float32 or dtype == torch.int32 or torch.complex32:
        return 4
    elif dtype == torch.float64 or dtype == torch.int64 or torch.complex64:
        return 8
    elif dtype == torch.uint8 or dtype == torch.int8:
        return 1
    elif dtype == "float8":
        return 1
    else:
        try:
            # Allocate an empty Tensor on-the-fly to check the size.
            # Non-ideal fall-back option before sizing the new dtype.
            # Why does torch.dtype not support this without alloc?
            return torch.empty((), dtype=dtype).element_size()
        except:
            raise ValueError(f"Unsupported dtype: {dtype}")


def to_local_if_dtensor(tensor):
    """
    Convert a DTensor to a local tensor.
    Args:
        tensor (torch.Tensor): The tensor to convert.
    Returns:
        torch.Tensor: The local tensor.
    """
    if isinstance(tensor, DTensor):
        return tensor._local_tensor
    return tensor


def _get_fsdp_tensor_spec(
    param, dist_index: FSDPDistributedIndex, is_sharded_param, is_expert_param
):
    """
    Get the DeviceMesh for the parameter and modify the placement for Megatron-FSDP.
    """
    # Check if the parameter is a DTensor and has more than one shard (TP enabled).
    if isinstance(param, DTensor) and cast(DTensor, param)._spec.num_shards > 1:
        # Retrieve original DTensorSpec (for TP).
        dtensor_spec = cast(DTensor, param)._spec

        # Get the placements for the parameter.
        assert len(dtensor_spec.placements) == 1, (
            "When using DTensor with Megatron-FSDP, the DTensorSpec should have only one placement."
            f"Current placements: {dtensor_spec.placements}"
        )
        dtensor_placement = dtensor_spec.placements[0]

        if dist_index.use_hybrid_fsdp:
            mesh_dim_names = (dist_index.dp_outer_dim, dist_index.dp_shard_dim, dist_index.tp_dim)
        else:
            mesh_dim_names = (dist_index.dp_shard_dim, dist_index.tp_dim)

        # Introducing shard placement order to solve the situation where more than two shard
        # appears in the same tensor dimension.
        # https://dev-discuss.pytorch.org/t/dtensor-status-design-and-looking-forward/2749
        shard_order = None
        if not is_sharded_param:
            if dist_index.use_hybrid_fsdp:
                placements = [Replicate(), Replicate(), dtensor_placement]
            else:
                placements = [Replicate(), dtensor_placement]
        elif dist_index.use_hybrid_fsdp:
            if dist_index.hsdp_outer_dp_shard:
                # If the parameter is sharded in hybrid FSDP, we need to add the HS-DP dimension.
                placements = [Shard(0), Shard(0), dtensor_placement]
                shard_order = [2, 1, 0]
            else:
                placements = [Replicate(), Shard(0), dtensor_placement]
                shard_order = [2, 1, 0]
        else:
            placements = [Shard(0), dtensor_placement]
            shard_order = [1, 0]

        device_mesh = dist_index.get_submesh(mesh_dim_names, is_expert_parallel=is_expert_param)
        if shard_order is not None:
            setattr(device_mesh, "_shard_order", shard_order)

        return device_mesh, placements

    shard_order = None

    if dist_index.use_hybrid_fsdp:
        mesh_dim_names = (dist_index.dp_outer_dim, dist_index.dp_shard_dim)
    else:
        mesh_dim_names = (dist_index.dp_shard_dim,)

    if not is_sharded_param:
        placements = [Replicate()]
    elif dist_index.use_hybrid_fsdp:
        # If the parameter is sharded in hybrid FSDP, we need to add the HS-DP dimension.
        if dist_index.hsdp_outer_dp_shard:
            placements = [Shard(0), Shard(0)]
            shard_order = [1, 0]
        else:
            placements = [Replicate(), Shard(0)]
    else:
        placements = [Shard(0)]

    device_mesh = dist_index.get_submesh(mesh_dim_names, is_expert_parallel=is_expert_param)
    if shard_order is not None:
        setattr(device_mesh, "_shard_order", shard_order)

    return device_mesh, placements


def make_fsdp_dtensor(
    local_tensor: torch.Tensor,
    param: torch.nn.Parameter,
    dist_index: FSDPDistributedIndex,
    is_sharded_param: bool = True,
    is_expert_param: bool = False,
    run_check: bool = False,
    update_uneven_dtensor_chunk_meta: bool = False,
    force_sync_tp_duplicated_param: bool = False,
):
    """
    Creates a distributed tensor (DTensor) from a local tensor with support for
    Megatron-FSDP and Tensor Parallel scenarios.

    This function is typically used in a FSDP setup where tensor data needs to be converted
    into sharded DTensors across a device mesh. It also supports model configurations
    involving tensor model parallelism such as Megatron-Core.

    Args:
        local_tensor (torch.Tensor): The local tensor data to be converted to a DTensor.
        param (nn.Parameter): Template parameter used to infer shape, stride,
            and partition attributes.
        dist_index (FSDPDistributedIndex): Metadata object providing the distributed device mesh.
        is_sharded_param (bool, optional): Whether the parameter is sharded across
            devices. Defaults to True.
        is_expert_param (bool, optional): Indicates if the tensor corresponds to
            Megatron-Core expert (Mixture-of-Experts) parameters. Defaults to False.
        run_check (bool, optional): Enables additional internal validation for
            DTensor. Defaults to False.
        update_uneven_dtensor_chunk_meta (bool, optional): Whether to update metadata
            for uneven chunk distributions. Defaults to False.

    Returns:
        DTensor: A DTensor object sharded appropriately across devices.

    Example:
        >>> import torch
        >>> from torch.distributed.device_mesh import init_device_mesh
        >>> from torch.distributed._tensor import DeviceMesh
        >>> from my_fsdp_utils import FSDPDistributedIndex  # assumed utility
        >>>
        >>> # Initialize device mesh (4 GPUs)
        >>> device_mesh = DeviceMesh("cuda", (2, 2), dim_names=("tp", "dp"))
        >>> dist_index = FSDPDistributedIndex(
        ...     device_mesh=device_mesh,
        ...     dp_mesh_dim_name="dp",
        ...     tp_mesh_dim_name="tp"
        ... )
        >>>
        >>> # Dummy local tensor and parameter
        >>> local_tensor = torch.randn(8, 16, device="cuda")
        >>> param = torch.nn.Parameter(torch.empty(32, 32))
        >>>
        >>> # Attach partition metadata for tensor model parallelism
        >>> param.tensor_model_parallel = True
        >>> param.partition_dim = 0
        >>> param.partition_stride = 1
        >>>
        >>> # Convert to DTensor
        >>> dtensor = make_fsdp_dtensor(
        ...     local_tensor=local_tensor,
        ...     param=param,
        ...     dist_index=dist_index,
        ...     is_sharded_param=True,
        ...     run_check=True
        ... )
        >>> print(dtensor)
        DTensor(sharded(...))

    Note:
        - For tensor model parallel use cases, the `param` object must either:
            * Be a tensor-parallel (TP) DTensor, or
            * Include all of these attributes: `tensor_model_parallel`, `partition_dim`,
                and `partition_stride`.
    """
    # TODO: Add validation checks for the legality of DTensor.
    if not is_sharded_param and param.numel() != local_tensor.numel():
        raise ValueError(
            f"[Megatron-FSDP] Mismatch between param shape {param.shape} and local tensor "
            f"shape {local_tensor.shape}. "
            "If the parameter is not sharded, they must match exactly."
        )

    # Save original parameter for later use
    orig_param = param

    # Handle tensor model parallel specific logic
    if not isinstance(param, DTensor) and using_tensor_parallel(
        dist_index, is_expert_parallel=is_expert_param
    ):
        # Ensure parameter is not already a DTensor
        assert not isinstance(param, DTensor), (
            "[Megatron-FSDP] Parameter is already a DTensor, yet tensor_model_parallel " "is True."
        )
        # Verify a DeviceMesh TP dimension exists.
        assert dist_index.tp_dim is not None, (
            "[Megatron-FSDP] TP dimension is missing from DeviceMesh / FSDPDistributedIndex! "
            "Required for Megatron-Core or TransformerEngine modules that use TP. "
            "If TP=1, a trivial TP dimension of size 1 should be provided."
        )
        tp_mesh = dist_index.get_submesh(dist_index.tp_dim, is_expert_parallel=is_expert_param)
        global_shape = list(param.shape)
        if is_mcore_tensor_parallel_duplicated(param):
            placements = [Replicate()]
            if force_sync_tp_duplicated_param:
                if local_tensor.numel() > 0:
                    torch.distributed.broadcast(
                        local_tensor, group=tp_mesh.get_group(), group_src=0
                    )
            elif run_check:
                # TODO: Implement consistency check for duplicated TP parameters
                pass
        else:
            tp_dim = get_mcore_tensor_parallel_partition_dim(param)
            assert tp_dim is not None, (
                "[Megatron-FSDP] Parameter is not tensor model parallel, "
                "yet tensor_model_parallel is True."
            )
            placements = [Shard(tp_dim)]
            global_shape[tp_dim] *= tp_mesh.mesh.numel()

        # Construct TP-sharded DTensor using Megatron-style placement
        param = DTensor.from_local(
            local_tensor=local_tensor,
            device_mesh=tp_mesh,
            placements=placements,
            run_check=run_check,
            shape=tuple(global_shape),
            stride=torch.empty(global_shape).stride(),
        )

    # Get FSDP-configured mesh and placements from provided param
    device_mesh, placements = _get_fsdp_tensor_spec(
        param, dist_index, is_sharded_param=is_sharded_param, is_expert_param=is_expert_param
    )

    # Reshape local tensor for sharded layouts beyond 1D
    if len(orig_param.shape) > 1:
        local_shape = (-1, *orig_param.shape[1:])
    else:
        local_shape = (-1,)

    # Create the FSDP-compliant DTensor
    fsdp_tensor = DTensor.from_local(
        local_tensor=local_tensor.view(local_shape),
        device_mesh=device_mesh,
        placements=placements,
        run_check=False,
        shape=param.shape,
        stride=param.stride(),
    )

    if run_check:
        validate_uneven_dtensor(fsdp_tensor)

    # Update metadata if uneven sharding is expected
    if update_uneven_dtensor_chunk_meta:
        update_uneven_dtensor_chunk_metadata(fsdp_tensor)

    return fsdp_tensor
