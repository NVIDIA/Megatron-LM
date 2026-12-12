# Copyright (c) 2022-2023, NVIDIA CORPORATION.  All rights reserved.

"""Utilities for transforming state_dict."""

from typing import Callable, Union

from .dict_utils import dict_list_map_inplace, extract_matching_values, nested_values
from .mapping import (
    CommonStateDict,
    ShardedBase,
    ShardedStateDict,
    ShardedTensor,
    ShardedTensorFactory,
    StateDict,
    apply_factories,
)
from .utils import _clean_metadata_for_serialization, extract_nonpersistent, extract_sharded_base
from .validation import determine_global_metadata, validate_sharding_integrity


def save_preprocess(
    sharded_state_dict: ShardedStateDict,
    validate_access_integrity: bool = True,
    preprocess_common_before_consistancy_check: Callable[[CommonStateDict], StateDict] = None,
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

    Returns:
        Tuple[ShardedStateDict, dict]:
            The preprocessed sharded state dictionary and the common state dictionary.
    """
    apply_factories(sharded_state_dict)
    _, sharded_state_dict = extract_nonpersistent(sharded_state_dict)
    sharded_part, common_state_dict = extract_sharded_base(sharded_state_dict)
    sharded_part = filter_out_empty_flatten_tensor(sharded_part)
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
        validate_sharding_integrity(
            determine_global_metadata(sharded_part)[1],
            common_state_dict=preprocessed_common_state_dict,
        )
    return sharded_part, common_state_dict


def load_preprocess(
    sharded_state_dict: ShardedStateDict, checkpoint_metadata: dict[str, ShardedBase] | None = None
):
    """Preprocesses the given state dictionary by applying factories
    and extracting non-persistent data, without modifying the original dictionary.

    Args:
        sharded_state_dict (ShardedStateDict):
            The initial state dictionary to be processed (remains unchanged).
        checkpoint_metadata: Stored shards for an explicit strictness check. When supplied,
            factory merges follow the same selection as the sharded load.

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
    if sh_ten_factories and checkpoint_metadata is not None:
        checkpoint_keys = {shard.key for shard in checkpoint_metadata.values()}
        if any(
            isinstance(leaf, ShardedBase) and leaf.key not in checkpoint_keys
            for leaf in nested_values(sharded_state_dict)
        ):
            # Filter before separating the factory's sharded and local objects.
            sh_ten_factories = _filter_factory_merges(
                sharded_state_dict, sh_ten_factories, checkpoint_keys
            )

    # Data inside sh_ten_factories no longer needed so delete them to reduce memory usage
    dict_list_map_inplace(ShardedTensorFactory.without_data, sh_ten_factories)
    # Non-persistent objects
    nonpersistent_state_dict, sharded_state_dict = extract_nonpersistent(sharded_state_dict)
    dict_list_map_inplace(lambda o: o.unwrap(), nonpersistent_state_dict)
    return sharded_state_dict, nonpersistent_state_dict, sh_ten_factories


def _filter_factory_merges(
    sharded_state_dict: ShardedStateDict, factories: ShardedStateDict, checkpoint_keys: set[str]
) -> ShardedStateDict:
    """Keep merge functions at the paths retained by a non-strict read.

    A factory's checkpoint keys come from its built subtree, which need not
    use the factory's own key. Non-strict reads compact lists on removal.
    The merge tree represents list positions as integer dictionary keys.
    """

    def kept(leaf):
        return not isinstance(leaf, ShardedBase) or leaf.key in checkpoint_keys

    def visit(value, factory):
        if isinstance(factory, ShardedTensorFactory):
            leaves = nested_values(value) if isinstance(value, (dict, list)) else (value,)
            leaves = iter(leaves)
            first = next(leaves, None)
            keep = first is None or kept(first) or any(kept(leaf) for leaf in leaves)
            return keep, factory if keep else None
        if not isinstance(value, (dict, list)):
            return kept(value), None

        is_list = isinstance(value, list)
        items = enumerate(value) if is_list else value.items()
        result = {}
        retained = 0
        for key, child in items:
            keep, merge = visit(child, factory.get(key) if factory else None)
            if keep:
                if merge is not None:
                    result[retained if is_list else key] = merge
                retained += 1
        return bool(retained) or not value, result or None

    return visit(sharded_state_dict, factories)[1] or {}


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
