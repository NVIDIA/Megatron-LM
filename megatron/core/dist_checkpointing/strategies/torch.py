# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Strategies using PyTorch distributed.checkpoint as an underlying format."""

import dataclasses
import functools
import io
import os
import pickle
import queue
import threading
import warnings
from collections import ChainMap, defaultdict
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain, product
from logging import getLogger
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Tuple, Union, cast

import torch
from packaging.version import Version as PkgVersion
from torch.distributed import checkpoint
from torch.distributed._shard._utils import narrow_tensor_by_index
from torch.distributed._shard.metadata import ShardMetadata
from torch.distributed._shard.sharded_tensor import Shard
from torch.distributed._shard.sharded_tensor import ShardedTensor as TorchShardedTensor
from torch.distributed._shard.sharded_tensor import ShardedTensorMetadata, TensorProperties
from torch.distributed.checkpoint import (
    BytesStorageMetadata,
    ChunkStorageMetadata,
    DefaultLoadPlanner,
    DefaultSavePlanner,
    FileSystemReader,
    FileSystemWriter,
    LoadPlan,
    Metadata,
    ReadItem,
    SavePlan,
    TensorStorageMetadata,
    WriteItem,
)
from torch.distributed.checkpoint._nested_dict import FLATTEN_MAPPING, unflatten_state_dict
from torch.distributed.checkpoint._traverse import OBJ_PATH, traverse_state_dict
from torch.distributed.checkpoint.default_planner import (
    create_default_global_save_plan,
    create_default_local_load_plan,
)
from torch.distributed.checkpoint.metadata import MetadataIndex
from torch.distributed.checkpoint.planner import WriteItemType
from torch.distributed.checkpoint.planner_helpers import (
    _create_write_items,
    create_read_items_for_chunk_list,
)
from torch.distributed.checkpoint.storage import WriteResult
from torch.futures import Future

try:
    from torch.distributed.checkpoint.filesystem import (
        _item_size,
        _OverlappingCpuLoader,
        _SerialCpuLoader,
        _write_item,
    )
except ImportError:
    _item_size = None
    _OverlappingCpuLoader = None
    _SerialCpuLoader = None
    _write_item = None

try:
    from torch.distributed.checkpoint.filesystem import SerializationFormat as _SerializationFormat
except ImportError:
    _SerializationFormat = None

from ..core import CheckpointingException
from ..dict_utils import nested_values
from ..mapping import (
    DeferredUnscaledTensor,
    ShardedBase,
    ShardedObject,
    ShardedStateDict,
    ShardedTensor,
    StateDict,
    is_main_replica,
)
from .checkpointable import CheckpointableShardedTensor, LocalShardsContainer
from .global_plan_validation import validate_global_plan
from .nvrx import has_nvrx_async_support, make_nvrx_async_request

if TYPE_CHECKING:
    from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest
    from nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver import (
        CheckpointMetadataCache,
    )
else:
    CheckpointMetadataCache = Any
    AsyncRequest = Any

HAVE_NVRX = has_nvrx_async_support()

try:
    if not torch.cuda.is_available():
        raise ImportError
    from transformer_engine.pytorch.float8_tensor import Float8Tensor

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

try:
    from torch.distributed._tensor import DTensor

    HAVE_DTENSOR = True
except ImportError:
    HAVE_DTENSOR = False

from megatron.core.msc_utils import MultiStorageClientFeature

MSC_PREFIX = "msc://"

_metadata_fn: str = ".metadata"


# dummy class needed to load mcore v0.15 checkpoints with optim. states
class MCoreMetadata:
    """ """

    pass


# dummy class needed to load old checkpoint weights
class MCoreSavePlan:
    """ """

    pass


logger = getLogger(__name__)


def flatten_state_dict(
    state_dict: ShardedStateDict,
) -> Tuple[ShardedStateDict, Dict[str, OBJ_PATH]]:
    """Flattens state dict into a single level dict.

    It's a copy of torch.distributed.checkpoint._nested_dict.flatten_state_dict
    which also accepts ShardedBase tensors as terminal objects

    Args:
        state_dict (ShardedStateDict): state dict to be flattened

    Returns (tuple): flattened state dict and a mapping allowing to recreate the original one

    """
    flattened = {}
    mappings = {}

    def flat_copy(path: OBJ_PATH, value: Any) -> None:
        new_fqn = ".".join(map(str, path))
        if new_fqn in flattened:
            raise ValueError(f"duplicated flatten key {new_fqn}")
        flattened[new_fqn] = value
        mappings[new_fqn] = path

    traverse_state_dict(state_dict, flat_copy, lambda x: isinstance(x, (torch.Tensor, ShardedBase)))
    return flattened, mappings


def sharded_tensor_to_torch_sharded_tensor(
    sh_tens: List[ShardedTensor],
    rank: Optional[int] = None,
    load_legacy_1d_flatten_tensors: bool = False,
) -> TorchShardedTensor:
    """Convert MCore ShardedTensor to PyT ShardedTensor. PyT requires information about all chunks.

    On high-level, this function follows the logic of
    torch.distributed.fsdp._shard_utils._create_chunk_sharded_tensor.
    Additionally, it saves `prepend_axis_num` and `has_flattened_range` (specific to MCore)
    as attributes for further restoration in `_unwrap_pyt_sharded_tensor`.

    NOTE: this function assumes regular (grid) sharding of the MCore ShardedTensor.
    The only local irregularities could be introduced with a `flattened_range` attribute.

    This function handles 2 different type of ShardedTensors:
    1. Non-flat regular ShardedTensors (`not has_flattened_range`)
    2. N-D flattened ShardedTensors (`has_flattened_range`)

    (1) type are saved according to their original shape.
    Type (2) however requires global shape adjustment for efficiency:
    we treat [X, Y, Z] global shape tensor with local shape [x, y, z]
    as a [X // x, Y // y, Z // z, x * y * z] tensor with last axis
    partitioned according to `flattened_range` slices.
    This will need special handling while resharding.

    Args:
        sh_tens (List[ShardedTensor]): list of sharded tensors to convert
        rank (int, optional): current process rank passed to PyT ShardedTensor.
            If None, assumes rank in the default pg.
        load_legacy_1d_flatten_tensors (bool, optional): flag indicating if 1-D flattened tensors
            should be loaded in a legacy way. Defaults to False.

    Returns (TorchShardedTensor): PyT ShardedTensor containing all passed shards.

    """
    if rank is None:
        rank = torch.distributed.get_rank()

    some_sh_ten = sh_tens[0]

    for sh_ten in sh_tens:
        if not sh_ten.data.is_contiguous():
            sh_ten.data = sh_ten.data.contiguous()

    local_global_offsets = {}

    prepend_axis_num = sh_tens[0].prepend_axis_num
    # Determine local shards according to tensor type (see docs)
    # Type (1) case: non-flat regular ShardedTensors
    for sh_ten in sh_tens:
        local_global_offsets.setdefault(sh_ten.global_offset, []).append(sh_ten)
        sh_ten.data = sh_ten.data.view(
            (1,) * prepend_axis_num + sh_ten.local_shape
        )  # adjust to prepended_axis_num

    global_shape = some_sh_ten.global_shape
    offsets_shape = some_sh_ten.data.shape  # includes prepended axes

    local_shards = [
        Shard.from_tensor_and_offsets(sh_ten.data, list(sh_ten.global_offset), rank)  # simple case
        for sh_ten in sh_tens
    ]

    # Create a ShardedTensor without invoking communication. Determine global shards
    world_size = torch.distributed.get_world_size()
    shard_metadata = []
    # NOTE: here we assume a regular grid of shards
    for fragment_offsets in product(*map(range, some_sh_ten.axis_fragmentations)):
        offset = tuple(map(lambda x: x[0] * x[1], zip(fragment_offsets, offsets_shape)))
        if offset in local_global_offsets:
            # local shard
            placement = f"rank:{rank}/cuda"
            for sh_ten in local_global_offsets[offset]:
                size = sh_ten.data.shape
                shard_metadata.append(ShardMetadata(offset, size, placement))
        else:
            # pylint: disable=line-too-long
            # for shards from other ranks we provide simplistic data - this information will be discarded
            # during TorchShardedTensor._init_from_local_shards_and_global_metadata call.
            # Due to a bug in PyT 24.05 container we must specify some concrete rank within a world size.
            # The exact rank doesn't matter as long as it's different than my rank - hence (rank + 1) % WS.
            placement = f"rank:{(rank + 1) % world_size}/cuda"
            size = offsets_shape
            shard_metadata.append(ShardMetadata(offset, size, placement))

    tensor = some_sh_ten.data
    sharded_tensor_metadata = ShardedTensorMetadata(
        shards_metadata=shard_metadata,
        size=torch.Size(global_shape),
        tensor_properties=TensorProperties(
            dtype=tensor.dtype,
            layout=tensor.layout,
            requires_grad=tensor.requires_grad,
            memory_format=torch.contiguous_format,
            pin_memory=tensor.is_pinned(),
        ),
    )
    pyt_sh_ten = TorchShardedTensor._init_from_local_shards_and_global_metadata(
        local_shards, sharded_tensor_metadata=sharded_tensor_metadata, process_group=None
    )
    # Store MCore related data as PyTShardedTensor attribute.
    # This won't be stored in the checkpoint, only for runtime purposes
    pyt_sh_ten.mcore_sh_ten = sh_ten.without_data()
    return pyt_sh_ten


def mcore_to_pyt_state_dict(
    state_dict: Dict[str, List[ShardedBase]],
    is_loading: bool = False,
    init_device: torch.device = torch.device("cpu"),
    load_legacy_1d_flatten_tensors: bool = False,
) -> Dict[str, Union[TorchShardedTensor, io.BytesIO]]:
    """Convert state dict with ShardedTensors and ShardedObjects
    to state dict compatible with PyT Dist format.

    Operates in-place and returns the original state dict.

    Args:
        state_dict (Dict[str, List[ShardedBase]]): flattened state dict, where values
            are lists of either ShardedTensor or ShardedObjects.
        is_loading (bool, optional): flag indicating if loading or saving. Defaults to False.
        init_device (torch.device, optional): device to initialize potentially missing tensors
            during loading. Defaults to 'cpu'.

    Returns (Dict[str, Union[TorchShardedTensor, io.BytesIO]]): original dictionary with values
        converted either into PyT ShardedTensors or io.BytesIO.

    """
    rank = torch.distributed.get_rank()
    pyt_state_dict = {}

    def _mcore_to_dcp_compatible_tensor(sh_tens: List[ShardedTensor]) -> TorchShardedTensor:
        """Build a PyT ShardedTensor from given shards.

        During loading:
        - if data is None, initialize it with an empty tensor (will be used to copy the data into)
        - if `allow_shape_mismatch` is True, the data is initialized with zeros
            prior to loading (not all parts of the tensor will be read from the checkpoint)
        """
        from ...utils import is_torch_min_version

        assert all(isinstance(sh_ten, ShardedTensor) for sh_ten in sh_tens), sh_tens
        for sh_ten in sh_tens:
            if sh_ten.data is None:
                if is_loading:
                    sh_ten.init_data(
                        init_device,
                        init_fn=torch.zeros if sh_ten.allow_shape_mismatch else torch.empty,
                    )
                else:
                    raise CheckpointingException(f'`data` attr is None for {sh_ten}')
            else:
                sh_ten.data = sh_ten.data.detach()
                if sh_ten.allow_shape_mismatch and is_loading:
                    sh_ten.data.zero_()

        # Prepended-axis tensors (e.g. per-expert MoE weights) are eligible for the
        # checkpointable path as well: each prepended axis has extent one within a local
        # shard, which DCP metadata can describe directly. Routing them there avoids the
        # legacy conversion, whose cost grows with the number of fragments across all
        # logical axes instead of with the number of locally held shards.
        use_checkpointable_path = is_torch_min_version("2.6a0") and all(
            sh_ten.flattened_range is None for sh_ten in sh_tens
        )
        if use_checkpointable_path:
            if len(sh_tens) > 1:
                return LocalShardsContainer(
                    [CheckpointableShardedTensor.from_sh_ten(sh_ten) for sh_ten in sh_tens]
                )
            else:
                return CheckpointableShardedTensor.from_sh_ten(sh_tens[0])
        else:
            if not sh_tens[0].has_regular_grid and not is_torch_min_version("2.6a0"):
                raise CheckpointingException(
                    f"Uneven sharding not supported for PyTorch version {torch.__version__}"
                )
            torch_sh_ten = sharded_tensor_to_torch_sharded_tensor(
                sh_tens, rank, load_legacy_1d_flatten_tensors
            )
            torch_sh_ten.key = sh_tens[0].key
            return torch_sh_ten

    def _mcore_to_torch_sharded_object(sh_objs: List[ShardedObject]) -> io.BytesIO:
        """Build io.BytesIO from given sharded objects data."""
        assert all(isinstance(sh_obj, ShardedObject) for sh_obj in sh_objs), sh_objs
        serialized_data = io.BytesIO()
        torch.save([sh_obj.data for sh_obj in sh_objs], serialized_data)
        return serialized_data

    for k, v in state_dict.items():
        if isinstance(v[0], ShardedTensor):
            v = cast(List[ShardedTensor], v)
            pyt_state_dict[k] = _mcore_to_dcp_compatible_tensor(v)
        else:
            v = cast(List[ShardedObject], v)
            pyt_state_dict[k] = _mcore_to_torch_sharded_object(v)

    return pyt_state_dict


def _unwrap_pyt_sharded_tensor(
    sh_ten: Union[TorchShardedTensor, CheckpointableShardedTensor, LocalShardsContainer, Any],
) -> Union[List[torch.Tensor], Any]:
    """Unwrap tensor from PyT ShardedTensor instance.

    If `prepend_axis_num` was non-zero (which is specific to MCore ShardedTensor)
    then the tensor has additional singleton dimensions which should be squeezed.
    """
    if isinstance(sh_ten, CheckpointableShardedTensor):
        return [sh_ten._sh_ten.data]
    if isinstance(sh_ten, LocalShardsContainer):
        return [local_shard._sh_ten.data for local_shard in sh_ten._local_shards]
    if not isinstance(sh_ten, TorchShardedTensor):
        return sh_ten
    mcore_sh_ten = sh_ten.mcore_sh_ten
    ret_tensors = []
    for sh in sh_ten.local_shards():
        ten = sh.tensor
        if mcore_sh_ten.prepend_axis_num > 0:
            # NOTE: strip the prepended singleton axes with `view` rather than `ten[0]` or
            # `squeeze`: TE quantized tensor classes implement `view` natively, while `select`
            # and `squeeze` fall back to a full dequantize (a high-precision copy per shard).
            assert all(ten.size(i) == 1 for i in range(mcore_sh_ten.prepend_axis_num))
            ten = ten.view(ten.shape[mcore_sh_ten.prepend_axis_num :])
        ret_tensors.append(ten)
    return ret_tensors


def _replace_state_dict_keys_with_sharded_keys(
    sharded_state_dict: ShardedStateDict, keep_only_main_replica: bool = False
) -> Tuple[Dict[str, List[ShardedBase]], FLATTEN_MAPPING, Dict[str, List[str]]]:
    """Group ShardedBase objects by keys and
    return mappings required for recreating the original dict."""
    flat_sd, flat_mapping = flatten_state_dict(sharded_state_dict)
    rename_mapping = defaultdict(list)
    new_flat_sd = defaultdict(list)
    for k, sh_base in flat_sd.items():
        assert isinstance(sh_base, ShardedBase), type(sh_base)
        key = sh_base.unique_key if isinstance(sh_base, ShardedObject) else sh_base.key
        if is_main_replica(sh_base.replica_id) or not keep_only_main_replica:
            rename_mapping[key].append(k)
            new_flat_sd[key].append(sh_base)
    return new_flat_sd, flat_mapping, rename_mapping


def _replace_sharded_keys_with_state_dict_keys(
    state_dict: Dict[str, List[Union[torch.Tensor, io.BytesIO]]],
    flat_mapping: FLATTEN_MAPPING,
    rename_mapping: Dict[str, List[str]],
):
    """Inverse of _replace_state_dict_keys_with_sharded_keys."""
    recovered_sd = {}
    for k, tensors in state_dict.items():
        assert len(tensors) == len(rename_mapping[k])
        for ten, recovered_k in zip(tensors, rename_mapping[k]):
            recovered_sd[recovered_k] = ten

    return unflatten_state_dict(recovered_sd, flat_mapping)


def _restore_dict_types(x: Union[dict, list, Any], keys_template: Union[dict, list, Any]):
    """Recursively update `x` keys, based on `keys_template`."""
    if isinstance(keys_template, dict):
        assert isinstance(x, dict), type(x)
        for k, v in keys_template.items():
            if not isinstance(k, str):
                assert str(k) in x, (k, x.keys)
                x[k] = x.pop(str(k))
            _restore_dict_types(x[k], v)
    elif isinstance(keys_template, list):
        assert isinstance(x, list), type(x)
        for x_val, templ_val in zip(x, keys_template):
            _restore_dict_types(x_val, templ_val)


def _create_read_items_per_chunk_group(
    fqn: str, md: TensorStorageMetadata, local_chunks: List[ChunkStorageMetadata]
) -> List[ReadItem]:
    """Creates the read items of `create_read_items_for_chunk_list` one chunk group at a time.

    MCore stacks layers and experts along prepended axes, where every chunk has extent one, so
    chunks can only overlap if their offsets along those axes are equal. DCP plans a key as a
    whole, which for such keys compares every local chunk with every saved chunk of all layers
    and experts. Grouped read items are ordered by local chunk, then by saved chunk.
    """
    saved_chunks = md.chunks
    unit_axes = [
        axis
        for axis in range(len(md.size))
        if all(chunk.sizes[axis] == 1 for chunk in chain(local_chunks, saved_chunks))
    ]
    if not unit_axes:
        return create_read_items_for_chunk_list(fqn, md, local_chunks)

    saved_groups = defaultdict(list)
    for storage_idx, chunk in enumerate(saved_chunks):
        saved_groups[tuple(chunk.offsets[axis] for axis in unit_axes)].append(storage_idx)
    local_groups = defaultdict(list)
    for local_idx, chunk in enumerate(local_chunks):
        local_groups[tuple(chunk.offsets[axis] for axis in unit_axes)].append(local_idx)

    read_items = []
    for group, local_idxs in local_groups.items():
        storage_idxs = saved_groups.get(group, [])
        group_md = replace(md, chunks=[saved_chunks[idx] for idx in storage_idxs])
        group_chunks = [local_chunks[idx] for idx in local_idxs]
        for item in create_read_items_for_chunk_list(fqn, group_md, group_chunks):
            # Index hints refer to positions in the full chunk lists.
            dest_idx = local_idxs[item.dest_index.index]
            storage_idx = storage_idxs[item.storage_index.index]
            read_items.append(
                replace(
                    item,
                    dest_index=MetadataIndex(fqn, item.dest_index.offset, dest_idx),
                    storage_index=MetadataIndex(fqn, item.storage_index.offset, storage_idx),
                )
            )
    read_items.sort(key=lambda item: (item.dest_index.index, item.storage_index.index))
    return read_items


class MCoreSavePlanner(DefaultSavePlanner):
    """Differs with the default planner by saving BytesIO objects on all ranks.

    In the integration of MCore with PyT Distributed format, BytesIO objects
    come from ShardedObjects, which should be treated as separate objects on each rank
    (not common on all ranks).

    Also, the objects are already packed in io.BytesIO, so no need to redo it
    in transform_object.
    """

    def __init__(
        self,
        *args,
        dedup_replicated_tensors: Optional[bool] = None,
        can_run_decentralized_global_plan: bool = True,
        **kwargs,
    ) -> None:
        # `dedup_replicated_tensors` was deprecated in 2.3; this check avoids warnings
        # during saving.
        from ...utils import get_torch_version

        if get_torch_version() <= PkgVersion("2.2"):
            kwargs['dedup_replicated_tensors'] = dedup_replicated_tensors
        super().__init__(*args, **kwargs)
        self.can_run_decentralized_global_plan = can_run_decentralized_global_plan
        if can_run_decentralized_global_plan:
            assert (
                not dedup_replicated_tensors
            ), 'Cannot run decentralized plan with dedup_replicated_tensors=True'
            assert (
                not self.flatten_state_dict
            ), 'Cannot run decentralized plan with flatten_state_dict=True'

    def create_local_plan(self) -> SavePlan:
        """Adds IOBytes write request on non-coordinator ranks."""

        # NOTE: for PyT 2.4.0a0 we can't rely on `create_default_local_save_plan` because
        # some alpha versions (specifically 2.4.0a0+f70bd71a48 in 24.06 NGC PyTorch container)
        # add iobytes request only on coordinator ranks and some alpha versions
        # (specifically 2.4.0a0+3bcc3cddb5 in 24.07 NGC PyTorch container)
        # add those requests on all ranks. We inline a simplified version of this method below.
        write_items = []
        for fqn, obj in self.state_dict.items():
            assert not HAVE_DTENSOR or not isinstance(
                obj, DTensor
            )  # translation from MCore ShardedTensors shouldn't result in DTensors
            # Create write requests for tensor and bytes values.
            # For MCore, these should be already non-duplicates.
            write_items += _create_write_items(fqn, obj)

        self.plan = SavePlan(items=write_items, planner_data=self.mappings)
        return self.plan

    def create_decentralized_global_plan(self, local_plan: SavePlan) -> SavePlan:
        """Nothing to do, just some checks.

        Args:
            local_plan (SavePlan): local plan to turn to a global plan
                (without interactions with other ranks)

        Returns:
            SavePlan - locally transformed plan equivalent to the plan that would be
                created by the coordinator
        """
        assert (
            not self.flatten_state_dict
        ), 'Cannot run decentralized plan with flatten_state_dict=True'
        assert not local_plan.planner_data, 'Planner data should be empty with decentralized plan'
        return local_plan

    def transform_object(self, write_item: WriteItem, object: Any):
        """Make no transformations - bytes objects are already serialized.

        For tensor writes, materialize deferred precision-aware optimizer states (e.g. TE
        scaled FP16 / BF16 moments) one shard at a time and dequantize GPU quantized tensors
        (e.g. TE's MXFP8Tensor) before handing them to the storage writer. Writing quantized
        tensors directly causes infinite recursion in TE's ``__torch_dispatch__`` when the
        checkpoint is later read back and the quantized tensor is copied into.
        """
        if write_item.type != WriteItemType.BYTE_IO and isinstance(object, torch.Tensor):
            if isinstance(object, DeferredUnscaledTensor):
                return object.materialize()
            if object.device.type == "cuda" and "dequantize" in type(object).__dict__:
                return object.dequantize()
        return object

    def _create_global_plan(self, all_plans: List[SavePlan]) -> Tuple[List[SavePlan], Metadata]:
        """Merge the gathered local plans into the global plan and metadata.

        Same steps as ``DefaultSavePlanner._create_global_plan`` (deduplicate, build the global
        plan and metadata, validate), with torch's ``_validate_global_plan`` replaced by
        :func:`validate_global_plan`. torch validates chunk overlap with a sweep along the
        largest tensor dimension, which for Megatron's expert-axis-sharded MoE weights keeps
        thousands of chunks active and degenerates to O(n^2) per key. The replacement
        derives the algorithm from the chunk layout and is linear for Megatron's grids while
        giving the same verdict; see ``global_plan_validation.py``.

        Args:
            all_plans: local plans of every rank in the planning group.

        Returns:
            The global plan and the checkpoint metadata, as the base planner does.
        """
        # TorchDistSaveShardedStrategy already dedups plans, so dedup here is a NOP.
        deduped_plans = all_plans
        global_plan, metadata = create_default_global_save_plan(deduped_plans)
        if self.flatten_state_dict:
            planner_data_dict = [p.planner_data for p in global_plan]
            merged_mappings = dict(ChainMap(*planner_data_dict))
            metadata = dataclasses.replace(metadata, planner_data=merged_mappings)
        validation_errors = validate_global_plan(global_plan, metadata)
        if validation_errors:
            error_summary = "; ".join(validation_errors)
            if len(error_summary) > 500:
                error_summary = error_summary[:500] + "... (truncated)"
            raise ValueError(f"Failed to validate global plan: {error_summary}")
        return global_plan, metadata

    if not hasattr(DefaultSavePlanner, '_create_global_plan'):
        # torch < 2.7 builds the global plan inside create_global_plan itself; route it through
        # the override above so the layout-aware validation applies there too.
        def create_global_plan(self, all_plans: List[SavePlan]) -> Tuple[List[SavePlan], Metadata]:
            """Create the global plan (torch < 2.7 entry point)."""
            global_plan, metadata = self._create_global_plan(all_plans)
            self.global_plan = global_plan
            self.metadata = metadata
            return global_plan, metadata


class MCoreLoadPlanner(DefaultLoadPlanner):
    """Adds global shape validation to the default planner.

    If global shape validation can be ignored (shouldn't!), the default
    load planner can be used.
    """

    def __init__(
        self,
        *args,
        shapes_validation_sharded_tensors: Iterable[ShardedTensor] = (),
        allow_shape_mismatch_sharded_tensors: Optional[Dict[str, ShardedTensor]] = None,
        stream_ckpt_dequant: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.shapes_validation_sharded_tensors = shapes_validation_sharded_tensors
        self.allow_shape_mismatch_sharded_tensors = allow_shape_mismatch_sharded_tensors
        self._intermediate_read_item_and_target: Optional[Tuple[ReadItem, torch.Tensor]] = None
        self.stream_ckpt_dequant = stream_ckpt_dequant
        # Streaming dequantize state, keyed by `read_item.dest_index`, i.e. one entry per
        # destination tensor shared by every read item targeting it:
        # (quantized destination, high-precision scratch holding the loaded values).
        self._stream_dequant_buffers: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
        # Read items still to be committed per destination, counted in `finish_plan`.
        self._stream_dequant_pending: Dict[Any, int] = {}

    def _validate_global_shapes(self, metadata, sharded_tensors):
        for sh_ten in sharded_tensors:
            if sh_ten.key not in metadata.state_dict_metadata:
                raise KeyError(
                    f"{sh_ten.key} from model not in state dict:"
                    f" {sorted(metadata.state_dict_metadata.keys())}"
                )
            loaded_shape = metadata.state_dict_metadata[sh_ten.key].size
            expected_shape = sh_ten.global_shape
            if loaded_shape != expected_shape:
                _msg = (
                    f'Global shape mismatch for loaded ({loaded_shape})'
                    f' and expected ({expected_shape}) tensor'
                    f' for key {sh_ten.key}'
                )
                raise CheckpointingException(_msg)

    @contextmanager
    def _temporarily_bypass_shape_validation(self):
        """
        Temporarily set the size of tensors to their expected shapes to bypass DCP shape validation.
        This is used when validating the shapes during local plan creation.
        """
        if not self.allow_shape_mismatch_sharded_tensors:
            yield
            return

        tensor_metadata = self.metadata.state_dict_metadata
        metadata_with_sizes = [
            (tensor_metadata[key], tensor_metadata[key].size, sharded_tensor)
            for key, sharded_tensor in self.allow_shape_mismatch_sharded_tensors.items()
        ]
        try:
            # Temporarily set sizes to expected shapes
            for md, _, sharded_tensor in metadata_with_sizes:
                md.size = sharded_tensor.global_shape
            yield
        finally:
            # Restore original sizes after yield
            for md, size, _ in metadata_with_sizes:
                md.size = size

    def create_local_plan(self) -> LoadPlan:
        """Runs additional shapes validation and plans MCore shards per chunk group.

        See `_create_read_items_per_chunk_group`. Other values, missing keys and shape
        mismatches are handled by the default plan.
        """
        self._validate_global_shapes(self.metadata, self.shapes_validation_sharded_tensors)

        with self._temporarily_bypass_shape_validation():
            if self.flatten_state_dict:
                return super().create_local_plan()

            read_items = []
            for fqn, obj in self.state_dict.items():
                md = self.metadata.state_dict_metadata.get(fqn)
                if (
                    isinstance(obj, (CheckpointableShardedTensor, LocalShardsContainer))
                    and isinstance(md, TensorStorageMetadata)
                    and md.size == obj.size()
                ):
                    chunks = obj.__create_chunk_list__()
                    read_items += _create_read_items_per_chunk_group(fqn, md, chunks)
                else:
                    strict = not self.allow_partial_load
                    read_items += create_default_local_load_plan(
                        {fqn: obj}, self.metadata, strict
                    ).items

        return LoadPlan(read_items)

    def finish_plan(self, new_plan: LoadPlan) -> LoadPlan:
        """Counts the read items per destination of the plan this rank will execute.

        `commit_tensor` needs to know when the last read item of a destination has been
        committed (DCP gives no such signal). The final plan is counted rather than the one
        returned by `create_local_plan`, which may still be rewritten by the coordinator.
        """
        final_plan = super().finish_plan(new_plan)
        if self.stream_ckpt_dequant:
            self._stream_dequant_pending = {}
            for read_item in final_plan.items:
                key = read_item.dest_index
                self._stream_dequant_pending[key] = self._stream_dequant_pending.get(key, 0) + 1
        return final_plan

    def resolve_tensor(self, read_item: ReadItem):
        """Override to add FP8 support.

        With `stream_ckpt_dequant`, a quantized destination (TE `QuantizedTensor`: FP8 current
        scaling, MXFP8, blockwise FP8, NVFP4) is never handed to DCP. One high-precision scratch
        per *destination tensor* receives the checkpoint bytes (DCP gets a view of the scratch,
        narrowed exactly like it would have narrowed the destination), and `commit_tensor`
        quantizes the whole scratch into the destination once the last read item targeting it
        has been committed. The granularity has to be the destination rather than the read item:
        a resharding load feeds one destination from several read items, and quantizing them one
        by one would re-derive the data-dependent (per-tensor or per-block) scales from a partial
        view and corrupt the regions written earlier. Moreover TE quantized tensors do not
        support being narrowed: `MXFP8Tensor` and blockwise FP8 only implement the no-op slice
        and otherwise fall back to a dequantized temporary that does not alias the parameter,
        and a partial `Float8Tensor` slice is a non-contiguous view without a `copy_` kernel.

        Without streaming, narrowing the Float8Tensor can create incontiguous tensors and there
        are no `copy` kernels for such cases. This method creates a contiguous FP8
        tensors so that the subsequent `copy_` in FileSystemReader succeeds.
        Note that this requires tracking the original tensor
        (as `self._intermediate_read_item_and_target` attribute)
        and restoring it in `commit_tensor` method.
        """
        if self.stream_ckpt_dequant and HAVE_TE:
            from ...fp8_utils import is_float8tensor  # Avoid circular import

            dest = self.lookup_tensor(read_item.dest_index)
            if is_float8tensor(dest) and dest.is_cuda:
                return self._resolve_streamed_tensor(read_item, dest)

        target_tensor = super().resolve_tensor(read_item)
        if (
            not target_tensor.is_contiguous()
            and HAVE_TE
            and isinstance(target_tensor, Float8Tensor)
        ):
            self._intermediate_read_item_and_target = (read_item, target_tensor)
            target_tensor = Float8Tensor.make_like(
                target_tensor, data=target_tensor._data.contiguous()
            )
        return target_tensor

    @torch.no_grad()
    def _resolve_streamed_tensor(self, read_item: ReadItem, dest: torch.Tensor) -> torch.Tensor:
        """Returns the view of the destination's high-precision scratch for `read_item`."""
        key = read_item.dest_index
        entry = self._stream_dequant_buffers.get(key)
        if entry is None:
            covers_whole_dest = (
                self._stream_dequant_pending.get(key, 0) == 1
                and all(offset == 0 for offset in read_item.dest_offsets)
                and tuple(read_item.lengths) == tuple(dest.shape)
            )
            if covers_whole_dest:
                scratch = torch.empty(dest.shape, dtype=dest.dtype, device=dest.device)
            else:
                # Several read items, or a partial one (e.g. `allow_shape_mismatch`): seed the
                # scratch with the current values so that uncovered regions keep them.
                scratch = dest.dequantize()
            entry = (dest, scratch)
            self._stream_dequant_buffers[key] = entry
        return narrow_tensor_by_index(entry[1], read_item.dest_offsets, read_item.lengths)

    def commit_tensor(self, read_item: ReadItem, tensor: torch.Tensor) -> None:
        """Restores the original FP8 tensor saved in `resolve_tensor`."""
        key = read_item.dest_index
        entry = self._stream_dequant_buffers.get(key)
        if entry is not None:
            dest, scratch = entry
            remaining = self._stream_dequant_pending.get(key, 1) - 1
            self._stream_dequant_pending[key] = remaining
            if remaining <= 0:
                # Quantize the complete destination in one shot, exactly like the
                # `load_state_dict` copy of the upfront-dequantize path, and drop the scratch.
                with torch.no_grad():
                    dest.copy_(scratch)
                del self._stream_dequant_buffers[key]
            return super().commit_tensor(read_item, dest)

        if self._intermediate_read_item_and_target is not None:
            interm_read_item, target_tensor = self._intermediate_read_item_and_target
            assert (
                interm_read_item is read_item
            ), '`commit_tensor` method should be called right after `resolve_tensor`'
            target_tensor.copy_(tensor)
            tensor = target_tensor
            self._intermediate_read_item_and_target = None
        return super().commit_tensor(read_item, tensor)


class TorchDistSaveShardedStrategy:
    """Async save strategy for the PyT Distributed format.

    The idea is to translate MCore ShardedTensors into PyT ShardedTensors
    and use the async-adjusted torch.distributed.checkpoint saving mechanism
    provided by the FileSystemWriterAsync writer.
    """

    def __init__(
        self,
        backend: str = "torch_dist",
        version: int = 1,
        keep_only_main_replica: bool = True,
        thread_count: int = 1,
        cached_metadata: bool = False,
        separation_hint: Optional[str] = None,
        cpu_shm_mode: bool = False,
    ):
        """Adds parameters specific to PyT Distributed format
        Args:
            backend (str): format backend string
            version (int): format version
            keep_only_main_replica (bool, optional): PyT Distributed has a mechanism
                for deduplication, but replica_id aware deduplication is more coherent.
                Default is True (recommended to keep it).
            thread_count (int, optional): threads to use during saving.
                Affects the number of files in the checkpoint (saving ranks * num_threads).
            cached_metadata (bool, optional): Enables using cached global metadata to avoid
                gathering local metadata every checkpointing invocation
            separation_hint(str, optional): If provided, all tensors whose keys have this
                prefix will be saved to a separate file.
            cpu_shm_mode (bool, optional): Copy GPU tensors to CPU shared-memory in the
                training process before handing off to the async worker. Avoids CUDA IPC /
                NVLink fabric handles in the worker subprocess. Only applies with nvrx async
                strategy.
        """
        self.backend = backend
        self.version = version
        self.keep_only_main_replica = keep_only_main_replica
        self.thread_count = thread_count

        # Cached SavePlans to skip plan in `save_state_dict_async_plan`
        # cached outcome of `SavePlan.prepare_global_plan`,
        # which aggregates local plans from all ranks
        self.cached_central_plan: SavePlan = None
        # cached outcome of `SavePlan.prepare_local_plan` describes how local state_dict is written
        self.cached_local_plan: SavePlan = None
        # Cached global metadata, only `coordinator` for dist-ckpt holds
        # if central plans are consistent over iters
        self.cached_global_metadata: Metadata = None
        # This variable records if the ckpt structures are consistent
        # so the following checkpoint savings reuse `cached_global_metadata`
        self.validated_cache_reuse: bool = False
        # The knob to enable cached metadata communication in saving
        self.use_cached_ckpt_structure: bool = cached_metadata
        # Metadata cache encapsulating all cached plan/metadata state (from nvidia-resiliency-ext)
        self._metadata_cache: Optional[CheckpointMetadataCache] = None
        # FullyParallel wrappers and load paths may seed save-time metadata reuse here.
        self.cached_global_metadata: Optional[Metadata] = None

        self.separation_hint = separation_hint
        self.cpu_shm_mode = cpu_shm_mode

        self.validated_loaded_metadata_reuse = False

    def save(self, sharded_state_dict: ShardedStateDict, checkpoint_dir: Path):
        """Sync save always uses PyTorch's built-in synchronous saving mechanism.

        Unlike `async_save`, this doesn't touch any nvrx (or mcore) async modules,
        so it works without nvidia-resiliency-ext installed.
        """
        if self.separation_hint is not None:
            raise NotImplementedError(
                "separation_hint is only supported by async_save (requires "
                "nvidia-resiliency-ext); it is not supported for sync save."
            )

        # Translate the state dict
        sharded_state_dict, _flat_mapping, _rename_mapping = (
            _replace_state_dict_keys_with_sharded_keys(
                sharded_state_dict, self.keep_only_main_replica
            )
        )
        pyt_state_dict = mcore_to_pyt_state_dict(sharded_state_dict, False)

        writer = _get_filesystem_writer(checkpoint_dir, thread_count=self.thread_count)

        checkpoint.save(
            pyt_state_dict,
            storage_writer=writer,
            planner=MCoreSavePlanner(
                dedup_replicated_tensors=not self.keep_only_main_replica,
                flatten_state_dict=False,
                flatten_sharded_tensors=False,
            ),
        )

    def async_save(
        self, sharded_state_dict: ShardedStateDict, checkpoint_dir: Path
    ) -> AsyncRequest:
        """Translates MCore ShardedTensors to PyT ShardedTensors & saves in PyT Distributed format.

        Args:
            sharded_state_dict (ShardedStateDict): sharded state dict to save
            checkpoint_dir (Path): checkpoint directory

        Returns: None
        """
        if HAVE_NVRX:
            # Import needed nvrx modules
            from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import (  # pylint: disable=line-too-long
                FileSystemWriterAsync,
            )
            from nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver import (
                CheckpointMetadataCache,
                save_state_dict_async_plan,
            )

            # Translate the state dict
            sharded_state_dict, flat_mapping, rename_mapping = (
                _replace_state_dict_keys_with_sharded_keys(
                    sharded_state_dict, self.keep_only_main_replica
                )
            )
            pyt_state_dict = mcore_to_pyt_state_dict(sharded_state_dict, False)

            if self.separation_hint is not None and self.thread_count <= 1:
                self.thread_count = 2

            async_writer_kwargs = {}
            state_dict_saver_kwargs = {}

            if self._metadata_cache is None:
                self._metadata_cache = CheckpointMetadataCache()
                if self.cached_global_metadata is not None:
                    self._metadata_cache.set_cached_global_metadata(self.cached_global_metadata)
                    # The cache keeps its own compact copy of the loaded metadata. Drop this
                    # reference so that the loaded metadata can be freed instead of being
                    # traversed by every garbage collection for the rest of training.
                    self.cached_global_metadata = None
            # Define additional arguments
            async_writer_kwargs["use_cached_data_structure"] = self.use_cached_ckpt_structure
            if self.cpu_shm_mode:
                async_writer_kwargs["use_cpu_shm_for_gpu_tensors"] = True
            state_dict_saver_kwargs["enable_cache"] = self.use_cached_ckpt_structure
            state_dict_saver_kwargs["metadata_cache"] = self._metadata_cache

            # Use PyT saving mechanism
            writer = FileSystemWriterAsync(
                checkpoint_dir,
                separation_hint=self.separation_hint,
                thread_count=self.thread_count,
                use_msc=MultiStorageClientFeature.is_enabled(),
                **async_writer_kwargs,
            )

            # This should be set differently if we run in a smaller process group than the default
            coordinator = 0
            pending_save = save_state_dict_async_plan(
                pyt_state_dict,
                writer,
                None,
                coordinator,
                # flatten_sharded_tensors=False: MCore doesn't use nested ShardedTensors (FSDP 2D),
                # so skip the expensive traverse_state_dict copy in _flatten_sharded_tensors
                planner=MCoreSavePlanner(
                    dedup_replicated_tensors=not self.keep_only_main_replica,
                    flatten_state_dict=False,
                    flatten_sharded_tensors=False,
                ),
                **state_dict_saver_kwargs,
            )
        else:
            raise ModuleNotFoundError(
                "nvidia-resiliency-ext is not installed. "
                "Please install it to use the async save strategy."
            )

        return self._get_save_and_finalize_callbacks(writer, pending_save)

    def _get_save_and_finalize_callbacks(self, writer, pending_save) -> AsyncRequest:
        from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest
        from nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver import (
            save_state_dict_async_finalize,
        )

        save_fn_args = writer.get_save_function_and_args()
        save_fn, preload_fn, save_args = save_fn_args

        def finalize_fn():
            save_state_dict_async_finalize(pending_save)

        return make_nvrx_async_request(
            AsyncRequest, save_fn, save_args, [finalize_fn], preload_fn=preload_fn
        )


def _get_torch_save_format_arg(writer: FileSystemWriter) -> Tuple[bool, Any]:
    """Return ``(use_streaming_writer, format_arg)`` for PyTorch's ``_write_item``.

    PyTorch >= 2.7 unconditionally retains ``tensor_dict[fqn] = tensor`` inside
    ``_write_files_from_queue`` even for ``TORCH_SAVE`` where ``tensor_dict`` is unused
    (https://github.com/pytorch/pytorch/issues/195982). Under ``overlap_grad_reduce=True``
    (distinct ``bucket_idx`` FQNs) or ``fs_model_space`` (one FQN per parameter), that holds
    materialized FP32 tensors alive until the shard closes.
    """
    if (
        _OverlappingCpuLoader is None
        or _SerialCpuLoader is None
        or _item_size is None
        or _write_item is None
    ):
        return False, None
    if _SerializationFormat is not None:
        if writer.serialization_format == _SerializationFormat.TORCH_SAVE:
            return True, writer.serialization_format
        return False, None
    if hasattr(writer, "safe_tensors") and not writer.safe_tensors:
        return True, False
    return False, None


def _write_files_from_queue_torch_save(
    create_stream: Callable,
    file_queue: queue.Queue,
    result_queue: queue.Queue,
    planner: DefaultSavePlanner,
    transforms: Any,
    inflight_threshhold: int,
    use_fsync: bool,
    thread_count: int,
    format_arg: Any,
) -> None:
    """Stream TORCH_SAVE tensors to disk without retaining them in ``tensor_dict``."""
    try:
        while True:
            file_name, storage_key, write_items = file_queue.get_nowait()
            custom_backend_name = torch._C._get_privateuse1_backend_name()
            custom_device_mod = getattr(torch, custom_backend_name, None)

            if (
                thread_count == 1
                and (
                    torch.cuda.is_available()
                    or (custom_device_mod and custom_device_mod.is_available())
                )
                and inflight_threshhold > 0
            ):
                loader = _OverlappingCpuLoader(
                    planner.resolve_data, inflight_threshhold=inflight_threshhold
                )
            else:
                loader = _SerialCpuLoader(planner.resolve_data)

            tensor_w = [wi for wi in write_items if wi.type != WriteItemType.BYTE_IO]
            for write_item in tensor_w:
                loader.add(_item_size(write_item), write_item)
            loader.start_loading()

            bytes_w = [wi for wi in write_items if wi.type == WriteItemType.BYTE_IO]
            write_results = []

            with create_stream(file_name, "wb") as stream:
                for write_item in bytes_w:
                    data = planner.resolve_data(write_item)
                    write_results.append(
                        _write_item(transforms, stream, data, write_item, storage_key, format_arg)
                    )

                for tensor, write_item in loader.values():
                    if not tensor.is_cpu:
                        raise AssertionError("Tensor must be on CPU")
                    write_results.append(
                        _write_item(transforms, stream, tensor, write_item, storage_key, format_arg)
                    )
                    # Release the staged tensor immediately before the next iteration.
                    del tensor

                if use_fsync:
                    stream.flush()
                    try:
                        os.fsync(stream.fileno())
                    except (AttributeError, io.UnsupportedOperation) as e:
                        warnings.warn(
                            f"fsync not supported for this stream, relying on flush(): {e}"
                        )
                stream.close()
            result_queue.put(write_results)
    except queue.Empty:
        pass


class _TorchSaveNoRetentionMixin:
    """Override ``FileSystemWriter._write_data`` to avoid retaining ``TORCH_SAVE`` tensors."""

    def _write_data(
        self, planner: DefaultSavePlanner, file_queue: queue.Queue
    ) -> Future[List[WriteResult]]:
        use_streaming, format_arg = _get_torch_save_format_arg(self)
        if not use_streaming:
            return super()._write_data(planner, file_queue)

        result_queue: queue.Queue = queue.Queue()
        error_queue: queue.Queue = queue.Queue()

        def _target() -> None:
            try:
                _write_files_from_queue_torch_save(
                    create_stream=self.fs.create_stream,
                    file_queue=file_queue,
                    result_queue=result_queue,
                    planner=planner,
                    transforms=self.transforms,
                    inflight_threshhold=self.per_thread_copy_ahead,
                    use_fsync=self.sync_files,
                    thread_count=self.thread_count,
                    format_arg=format_arg,
                )
            except Exception as e:
                error_queue.put(e)

        threads = []
        for _ in range(1, self.thread_count):
            t = threading.Thread(target=_target)
            t.start()
            threads.append(t)

        _target()

        for t in threads:
            t.join()

        fut: Future[List[WriteResult]] = Future()
        try:
            fut.set_exception(error_queue.get_nowait())
        except queue.Empty:
            res: List[WriteResult] = []
            try:
                while True:
                    res += result_queue.get_nowait()
            except queue.Empty:
                pass
            fut.set_result(res)
        return fut


class _MCoreFileSystemWriter(_TorchSaveNoRetentionMixin, FileSystemWriter):
    """``FileSystemWriter`` that drops serialized ``TORCH_SAVE`` tensors immediately."""


@functools.lru_cache(maxsize=4)
def _streaming_filesystem_writer_cls(base_cls: type) -> type:
    return type(f"_Streaming{base_cls.__name__}", (_TorchSaveNoRetentionMixin, base_cls), {})


def _get_filesystem_writer(
    checkpoint_dir: Union[str, Path], thread_count: int = 1
) -> FileSystemWriter:
    if MultiStorageClientFeature.is_enabled():
        msc = MultiStorageClientFeature.import_package()
        return _streaming_filesystem_writer_cls(msc.torch.MultiStorageFileSystemWriter)(
            checkpoint_dir, thread_count=thread_count
        )

    return _MCoreFileSystemWriter(checkpoint_dir, thread_count=thread_count)


def _get_filesystem_reader(
    checkpoint_dir: Union[str, Path], cache_metadata: bool = False
) -> FileSystemReader:
    if MultiStorageClientFeature.is_enabled():
        msc = MultiStorageClientFeature.import_package()
        if cache_metadata:
            warnings.warn(
                "MSC is enabled: returning msc.torch.MultiStorageFileSystemReader instead of "
                "CachedMetadataFileSystemReader. The cache_metadata=True request "
                "(e.g. ckpt_assume_constant_structure=True) will be ignored and metadata "
                "will be re-read on every load. Pass --enable-msc only when this is intended.",
                stacklevel=2,
            )
        return msc.torch.MultiStorageFileSystemReader(checkpoint_dir, thread_count=2)

    if cache_metadata:
        from nvidia_resiliency_ext.checkpointing.async_ckpt.cached_metadata_filesystem_reader import (  # pylint: disable=line-too-long
            CachedMetadataFileSystemReader,
        )

        return CachedMetadataFileSystemReader(checkpoint_dir, cache_metadata=cache_metadata)

    return FileSystemReader(checkpoint_dir)


class TorchDistLoadShardedStrategy:
    """Basic load strategy for the PyT Distributed format."""

    def __init__(
        self,
        cache_metadata: bool = False,
        checkpoint_name: str = None,
        stream_ckpt_dequant: bool = False,
    ):
        self.cached_global_metadata: Optional[Metadata] = None
        self.cache_metadata = cache_metadata
        self.checkpoint_name = checkpoint_name
        # When True, quantized destinations (TE QuantizedTensor) are quantized in place, one at a
        # time, from a per-tensor high-precision scratch, instead of the whole state dict being
        # dequantized before the load (see `serialization.load` and `MCoreLoadPlanner`). The
        # loaded state dict then holds the quantized tensors themselves, so callers that need the
        # loaded values in high precision (e.g. to initialize optimizer main params) must not
        # enable it.
        self.stream_ckpt_dequant = stream_ckpt_dequant

    def load(self, sharded_state_dict: ShardedStateDict, checkpoint_dir: Path) -> StateDict:
        """Translates MCore ShardedTensors to PyT ShardedTensors & loads from PyT Distributed fmt.

        Args:
            sharded_state_dict (ShardedStateDict): sharded state dict with mapping
                information to instruct loading
            checkpoint_dir (Path): checkpoint directory

        Returns: loaded state dict
        """
        flexible_shape_sharded_tensors = [
            sh_ten
            for sh_ten in nested_values(sharded_state_dict)
            if isinstance(sh_ten, ShardedTensor) and not sh_ten.allow_shape_mismatch
        ]
        allow_shape_mismatch_sharded_tensors = {
            sh_ten.key: sh_ten
            for sh_ten in nested_values(sharded_state_dict)
            if isinstance(sh_ten, ShardedTensor) and sh_ten.allow_shape_mismatch
        }

        orig_sharded_state_dict = sharded_state_dict
        # MCore state dict to PyT Distributed compatible
        sharded_state_dict, flat_mapping, rename_mapping = (
            _replace_state_dict_keys_with_sharded_keys(sharded_state_dict)
        )
        pyt_state_dict = mcore_to_pyt_state_dict(sharded_state_dict, True)
        # Load PyT Distributed format
        fsr = _get_filesystem_reader(checkpoint_dir, cache_metadata=self.cache_metadata)
        checkpoint.load(
            pyt_state_dict,
            fsr,
            planner=MCoreLoadPlanner(
                shapes_validation_sharded_tensors=flexible_shape_sharded_tensors,
                allow_shape_mismatch_sharded_tensors=allow_shape_mismatch_sharded_tensors,
                stream_ckpt_dequant=self.stream_ckpt_dequant,
                flatten_state_dict=False,
                flatten_sharded_tensors=False,
            ),
            no_dist=True,
        )

        if self.cache_metadata:
            self.cached_global_metadata = (
                fsr.read_metadata()
            )  # no storage interaction thanks to caching

        pyt_state_dict = cast(
            Dict[str, Union[TorchShardedTensor, List[io.BytesIO]]], pyt_state_dict
        )
        # Unwrap ShardedTensors and return to original state dict
        mcore_state_dict = {k: _unwrap_pyt_sharded_tensor(v) for k, v in pyt_state_dict.items()}
        mcore_state_dict = _replace_sharded_keys_with_state_dict_keys(
            mcore_state_dict, flat_mapping, rename_mapping  # type: ignore[arg-type]
        )
        _restore_dict_types(mcore_state_dict, orig_sharded_state_dict)
        return mcore_state_dict

    def load_tensors_metadata(self, checkpoint_dir: Path, metadata: Metadata = None):
        """Uses tensors metadata stored in the metadata file."""
        if metadata is None:
            fs_reader = _get_filesystem_reader(checkpoint_dir, cache_metadata=self.cache_metadata)
            metadata = fs_reader.read_metadata()

        mcore_data = getattr(metadata, 'mcore_data', {})
        sharded_metadata = {}
        for k, tp in metadata.state_dict_metadata.items():
            if not isinstance(tp, TensorStorageMetadata):
                continue  # load only tensors

            # Regular tensor
            sharded_metadata[k] = ShardedTensor.from_rank_offsets(
                k, torch.empty(tp.size, dtype=tp.properties.dtype, device='meta')
            ).without_data()
        return sharded_metadata

    def load_sharded_metadata(self, checkpoint_dir: Path) -> ShardedStateDict:
        """Uses tensors and objects metadata stored in the metadata file."""
        fs_reader = _get_filesystem_reader(checkpoint_dir, cache_metadata=self.cache_metadata)
        metadata = fs_reader.read_metadata()

        sharded_metadata = {}
        for metadata_key, storage_metadata in metadata.state_dict_metadata.items():
            if not isinstance(storage_metadata, BytesStorageMetadata):
                continue
            sh_obj = ShardedObject.empty_from_unique_key(metadata_key)
            sharded_metadata[sh_obj.unique_key] = sh_obj

        sharded_metadata.update(self.load_tensors_metadata(checkpoint_dir, metadata))
        return sharded_metadata

    def remove_sharded_tensors(self, checkpoint_dir: str, key_prefix: str):
        """Removes checkpoint files whose keys have the given prefix.

        Performs the following steps:
        1. checks whether there are files that start with the key_prefix
        2. loads metadata
        3. removes all entries from the metadata that start with the key_prefix
        4. resaves the new metadata and removes the old metadata
        5. removes the relevant files
        """
        from ...utils import is_torch_min_version

        assert is_torch_min_version(
            "2.3.0"
        ), f'torch >= 2.3.0 is required for remove_sharded_tensors'

        distckpt_files = [f for f in os.listdir(checkpoint_dir) if f.endswith("distcp")]
        files_to_remove = [f for f in distckpt_files if f.startswith(key_prefix)]

        if not files_to_remove:
            warnings.warn(
                f'There are no files in {checkpoint_dir} that begin with "{key_prefix}".'
                f' Skipping removal.'
            )
            return

        fs_reader = FileSystemReader(checkpoint_dir)
        original_metadata = fs_reader.read_metadata()

        new_state_dict_metadata = {}
        new_planner_data = {}
        new_storage_data = {}
        for k in original_metadata.state_dict_metadata.keys():
            if k.startswith(key_prefix):
                continue
            new_state_dict_metadata[k] = original_metadata.state_dict_metadata[k]
        original_planner_data = original_metadata.planner_data
        if original_planner_data is not None:
            for k in original_planner_data.keys():
                if k.startswith(key_prefix):
                    continue
                new_planner_data[k] = original_metadata.planner_data[k]
        original_storage_data = original_metadata.storage_data
        if original_storage_data is not None:
            for k in original_storage_data.keys():
                if k.fqn.startswith(key_prefix):
                    continue
                new_storage_data[k] = original_metadata.storage_data[k]
        metadata = Metadata(
            state_dict_metadata=new_state_dict_metadata,
            planner_data=new_planner_data,
            storage_data=new_storage_data,
        )
        fs_writer = FileSystemWriter(checkpoint_dir)
        metadata_filename = cast(Path, fs_writer.fs.concat_path(fs_writer.path, _metadata_fn))
        tmp_path = cast(
            metadata_filename,  # type: ignore[valid-type]
            fs_writer.fs.concat_path(fs_writer.path, f"{_metadata_fn}.tmp"),
        )
        old_path = cast(
            metadata_filename,  # type: ignore[valid-type]
            fs_writer.fs.concat_path(fs_writer.path, f"{_metadata_fn}.bck"),
        )
        ## save the new metadata
        with fs_writer.fs.create_stream(tmp_path, "wb") as metadata_file:
            pickle.dump(metadata, metadata_file)
            try:
                os.fsync(metadata_file.fileno())
            except AttributeError:
                os.sync()
        ## move the old metadata
        fs_writer.fs.rename(metadata_filename, old_path)
        try:
            ## rename the new metadata
            fs_writer.fs.rename(tmp_path, metadata_filename)

            ## finally, remove the files we want to drop
            for f in files_to_remove:
                fs_writer.fs.rm_file(Path(checkpoint_dir) / f)
        except Exception as e:
            fs_writer.fs.rename(old_path, metadata_filename)
            raise e
        else:
            fs_writer.fs.rm_file(old_path)
