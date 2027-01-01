# Copyright (c) 2022-2023, NVIDIA CORPORATION.  All rights reserved.

"""Utilities for transforming state_dict."""

from typing import Callable, Dict, Iterable, Optional, Tuple, Union

import torch
import torch.distributed as dist

from .dict_utils import dict_list_map_inplace, extract_matching_values, nested_values
from .mapping import (
    CommonStateDict,
    ShardedObject,
    ShardedStateDict,
    ShardedTensor,
    ShardedTensorFactory,
    StateDict,
    apply_factories,
    is_main_replica,
)
from .utils import (
    _clean_metadata_for_serialization,
    _sharded_object_id,
    _sharded_tensor_shard_id,
    _ShardId,
    extract_nonpersistent,
    extract_sharded_base,
)
from .validation import _GlobalMetadata, determine_global_metadata, validate_sharding_integrity

_CheckpointShardId = Tuple[str, _ShardId]


def save_preprocess(
    sharded_state_dict: ShardedStateDict,
    validate_access_integrity: bool = True,
    preprocess_common_before_consistancy_check: Callable[[CommonStateDict], StateDict] = None,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """Preprocesses the given state dictionary by applying factories,
    discarding non-persistent data and extracting the common state dictionary.
    Optionally, it can validate sharding integrity.

    Args:
        sharded_state_dict (ShardedStateDict): The initial state dictionary to be preprocessed.
        validate_access_integrity (bool): If True, triggers validation of sharding integrity.
        preprocess_common_before_consistancy_check (callable, None): A callable function
            that will preprocess the common state dict (i.e can be used  to remove keys
            that we expect to be different in the state dict)
        process_group (ProcessGroup, optional): ranks forming one checkpoint domain.

    Returns:
        Tuple[ShardedStateDict, dict]:
            The preprocessed sharded state dictionary and the common state dictionary.
    """
    apply_factories(sharded_state_dict)
    _, sharded_state_dict = extract_nonpersistent(sharded_state_dict)
    sharded_part, common_state_dict = extract_sharded_base(sharded_state_dict)
    sharded_part = filter_out_empty_flatten_tensor(sharded_part)
    checkpoint_group_metadata = None
    if _is_checkpoint_subgroup(process_group):
        # The global main replica may live outside this checkpoint domain.
        _, checkpoint_group_metadata = determine_global_metadata(
            sharded_part, process_group=process_group
        )
        main_rank_by_shard = _assign_main_replicas_in_metadata(checkpoint_group_metadata)
        _set_replica_ids_for_rank(
            nested_values(sharded_part), main_rank_by_shard, dist.get_rank(process_group)
        )
    if validate_access_integrity:
        preprocessed_common_state_dict = common_state_dict
        if "content_metadata" in preprocessed_common_state_dict:
            preprocessed_common_state_dict["content_metadata"] = _clean_metadata_for_serialization(
                preprocessed_common_state_dict["content_metadata"]
            )

        if preprocess_common_before_consistancy_check:
            preprocessed_common_state_dict = preprocess_common_before_consistancy_check(
                common_state_dict
            )
        if checkpoint_group_metadata is None:
            _, checkpoint_group_metadata = determine_global_metadata(
                sharded_part, process_group=process_group
            )
        validate_sharding_integrity(
            checkpoint_group_metadata,
            common_state_dict=preprocessed_common_state_dict,
            process_group=process_group,
        )
    return sharded_part, common_state_dict


def _checkpoint_shard_id(shard: Union[ShardedTensor, ShardedObject]) -> _CheckpointShardId:
    """Identify one data shard independently of its replica ID."""
    if isinstance(shard, ShardedTensor):
        return ('tensor', _sharded_tensor_shard_id(shard))
    if isinstance(shard, ShardedObject):
        return ('object', _sharded_object_id(shard))
    raise TypeError(f'Unsupported checkpoint shard type: {type(shard)}')


def _is_checkpoint_subgroup(process_group: Optional[dist.ProcessGroup]) -> bool:
    return process_group is not None and (
        dist.get_world_size(group=process_group) < dist.get_world_size()
    )


def _assign_main_replicas_in_metadata(
    checkpoint_group_metadata: _GlobalMetadata,
) -> Dict[_CheckpointShardId, int]:
    """Mark one main replica per shard and return its checkpoint-group rank.

    Prefer an existing main replica in this group. Break ties by lowest
    group rank. If no main replica is present, choose the lowest group rank
    holding the shard. Update the gathered metadata in place.
    """
    candidates: Dict[_CheckpointShardId, Tuple[bool, int]] = {}
    for rank, shards in enumerate(checkpoint_group_metadata):
        for shard in shards:
            shard_id = _checkpoint_shard_id(shard)
            candidate = (not is_main_replica(shard.replica_id), rank)
            if shard_id not in candidates or candidate < candidates[shard_id]:
                candidates[shard_id] = candidate

    main_rank_by_shard = {shard_id: rank for shard_id, (_, rank) in candidates.items()}
    for rank, shards in enumerate(checkpoint_group_metadata):
        _set_replica_ids_for_rank(shards, main_rank_by_shard, rank)
    return main_rank_by_shard


def _set_replica_ids_for_rank(
    shards: Iterable[Union[ShardedTensor, ShardedObject]],
    main_rank_by_shard: Dict[_CheckpointShardId, int],
    checkpoint_group_rank: int,
) -> None:
    for shard in shards:
        main_rank = main_rank_by_shard[_checkpoint_shard_id(shard)]
        if checkpoint_group_rank == main_rank:
            shard.replica_id = 0  # Main copy
        else:
            shard.replica_id = 1  # Backup copy


def load_preprocess(sharded_state_dict: ShardedStateDict):
    """Preprocesses the given state dictionary by applying factories
    and extracting non-persistent data, without modifying the original dictionary.

    Args:
        sharded_state_dict (ShardedStateDict):
            The initial state dictionary to be processed (remains unchanged).

    Returns:
        Tuple[ShardedStateDict, dict, dict]:
            - A preprocessed copy of the sharded state dictionary.
            - A dictionary containing non-persistent state data.
            - A dictionary of `ShardedTensorFactory` instances.
    """
    # Create a copy of sharded_state_dict as the passed in state dict may have
    # references that prevent tensors from being deallocated
    sharded_state_dict, _ = extract_matching_values(sharded_state_dict, lambda x: True)
    sharded_state_dict = filter_out_empty_flatten_tensor(sharded_state_dict)

    sh_ten_factories, _ = extract_matching_values(
        sharded_state_dict,
        lambda x: isinstance(x, ShardedTensorFactory),
        return_lists_as_dicts=True,
    )
    apply_factories(sharded_state_dict)

    # Data inside sh_ten_factories no longer needed so delete them to reduce memory usage
    dict_list_map_inplace(ShardedTensorFactory.without_data, sh_ten_factories)
    # Non-persistent objects
    nonpersistent_state_dict, sharded_state_dict = extract_nonpersistent(sharded_state_dict)
    dict_list_map_inplace(lambda o: o.unwrap(), nonpersistent_state_dict)
    return sharded_state_dict, nonpersistent_state_dict, sh_ten_factories


def filter_out_empty_flatten_tensor(sharded_state_dict: Union[dict, list]):
    """
    Filter out ShardedTensors with empty flatten_range.
    These tensors can cause the PyTorch check in failure.

    Args:
        sharded_state_dict: state dict possibly containing ShardedTensor objects
    """
    # Filter out ShardedTensors with empty flatten_range.
    # These tensors can cause the PyTorch check in
    # `TorchShardedTensor._init_from_local_shards_and_global_metadata` to fail.
    # This situation may occur in custom Fully Sharded Data Parallel (FSDP) cases.
    sharded_state_dict, _ = extract_matching_values(
        sharded_state_dict,
        lambda v: not (
            isinstance(v, ShardedTensor)
            and v.flattened_range
            and v.flattened_range.start == v.flattened_range.stop
        ),
    )

    return sharded_state_dict
