# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Entrypoints for saving and loading the distributed checkpoints.

Functions `load` and `save` are equivalents of `torch.load` and `torch.save`
but expect torch.Tensors to be wrapped with classes from the `mapping module`.
Additionally, `load` expects the sharded state dict argument as a guidance for
loading the sharded tensors.
"""

import io
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Set, Tuple, Union

import torch

from megatron.core.msc_utils import maybe_msc

from . import ShardedTensor
from .core import CheckpointingConfig, save_config
from .dict_utils import merge, nested_values
from .mapping import (
    CommonStateDict,
    ShardedObject,
    ShardedStateDict,
    StateDict,
    apply_factory_merges,
)
from .state_dict_utils import (
    _assign_main_replicas_in_metadata,
    _is_checkpoint_subgroup,
    _set_replica_ids_for_rank,
    load_preprocess,
    save_preprocess,
)
from .strategies.common import COMMON_STATE_FNAME, load_common
from .strategies.torch import (
    TorchDistLoadShardedStrategy,
    TorchDistSaveShardedStrategy,
    _get_filesystem_reader,
)
from .utils import (
    extract_sharded_base,
    force_all_tensors_to_non_fp8,
    prepare_quantized_tensors_for_streaming_load,
)
from .validation import (
    StrictHandling,
    determine_global_metadata,
    parse_strict_flag,
    save_integrity_manifest,
    validate_integrity_and_strict_load,
    verify_checkpoint,
    verify_integrity_manifest,
)

if TYPE_CHECKING:
    from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest
else:
    AsyncRequest = Any


logger = logging.getLogger(__name__)


def _validate_checkpoint_parallelization_group(
    checkpoint_group: Optional[torch.distributed.ProcessGroup],
    parallelization_group: torch.distributed.ProcessGroup,
) -> None:
    """Keep fully parallel exchanges inside the checkpoint's rank domain."""
    if checkpoint_group is None:
        return
    checkpoint_ranks = set(torch.distributed.get_process_group_ranks(checkpoint_group))
    parallelization_ranks = set(torch.distributed.get_process_group_ranks(parallelization_group))
    if not parallelization_ranks.issubset(checkpoint_ranks):
        raise ValueError('Fully parallel group must be contained in the checkpoint process group')


def get_default_load_sharded_strategy(checkpoint_dir: str | Path | None = None):
    """Create the default torch distributed load strategy."""
    return TorchDistLoadShardedStrategy(checkpoint_name=checkpoint_dir)


def get_default_save_sharded_strategy(backend: str = "torch_dist"):
    """Create the default torch distributed save strategy."""
    return TorchDistSaveShardedStrategy(backend=backend)


# flat state dict with sharded objects without any data
CkptShardedMetadata = Dict[str, Union[ShardedTensor, ShardedObject]]

_CONTENT_METADATA_KEY = 'content_metadata'


def load(
    sharded_state_dict: ShardedStateDict,
    checkpoint_dir: str,
    sharded_strategy: TorchDistLoadShardedStrategy = None,
    validate_access_integrity: bool = True,
    strict: Union[str, StrictHandling] = StrictHandling.ASSUME_OK_UNEXPECTED,
    verify_integrity: bool = False,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
) -> Union[StateDict, Tuple[StateDict, Set[str], Set[str]]]:
    """Loading entrypoint.

    In the steps below, the following verbs refer to corresponding objects:
    - load = load from checkpoint
    - extract = extract from sharded_state_dict
    - add = add to the final state dict
    Steps:
    1. Load common state dict and form the base of the result state dict
    2. Apply factories to sharded_state_dict
    3. Extract LocalNonPersistentObject and add
    4. (optional) Extract ShardedObjects, load and add
    5. Extract ShardedBase, load, apply factory merges and add

    Args:
        sharded_state_dict (ShardedStateDict): state dict of the existing model
            populated with ShardedTensors. Used as a mapping to determine which
            parts of global tensors stored in the checkpoint should be loaded.
        checkpoint_dir (str): directory with the checkpoint
        sharded_strategy (LoadShardedStrategy, Tuple[str, int], optional):
            configures loading behavior for sharded tensors
        validate_access_integrity (bool default = True): checks if each tensor shard is accessed
            exactly once (as main replica) by some process
        strict (StrictHandling, str, optional): determines the behavior in case of a mismatch
            between the requested sharded state dict and the checkpoint. See `StrictHandling` docs
            for more details. Some values affect the return value of this function
            (missing and unexpected keys are returned).
            Defaults to `True` (StrictHandling.ASSUME_OK_UNEXPECTED) which doesn't
            incur any performance overhead. Other recommended values
            are: `False` (StrictHandling.LOG_UNEXPECTED) which logs only unexpected keys
            or `StrictHandling.RETURN_ALL` which returns all mismatch keys.
        verify_integrity (bool, optional): if True, re-hashes every checkpoint file
            and compares against the SHA-256 manifest. Raises `CheckpointingException` on any
            mismatch. Requires that the checkpoint was previously saved with
            `verify_integrity=True`.
        process_group (ProcessGroup, optional): ranks that collectively describe
            one complete sharded state dict. Defaults to the global process group.
            A fully parallel strategy distributes reads within its
            ``parallelization_group``, which must be contained in this group.

    Returns:
        StateDict or Tuple[StateDict, Set[str], Set[str]]: in most cases only
            the loaded state dict is returned. If `strict` flag was set to
    """

    from .strategies.fully_parallel import FullyParallelLoadStrategyWrapper

    if isinstance(sharded_strategy, FullyParallelLoadStrategyWrapper):
        configured_group = sharded_strategy.checkpoint_process_group
        if (
            process_group is not None
            and configured_group is not None
            and configured_group is not process_group
        ):
            raise ValueError("Load strategy uses a different checkpoint process group")
        if process_group is None:
            process_group = configured_group
        else:
            sharded_strategy.checkpoint_process_group = process_group
        _validate_checkpoint_parallelization_group(
            process_group, sharded_strategy.parallelization_group
        )

    verify_checkpoint(checkpoint_dir)
    if verify_integrity:
        verify_integrity_manifest(checkpoint_dir, process_group=process_group)
    if sharded_strategy is None:
        sharded_strategy = TorchDistLoadShardedStrategy()

    # Dequantize all FP8 tensors in the state dict into their corresponding high-precision tensors.
    # Retaining FP8 tensors in the state dict can cause issues in the following two cases:
    #   1. Sometimes, when the precision of the checkpoint is higher than that of the model params,
    #      we want to directly use the state dict to initialize the main params. If the FP8 tensors
    #      in this sharded state dict are not converted to high-precision tensors, the loaded
    #      tensors will already be quantized, which defeats the purpose of initializing the main
    #      params with a high-precision state dict;
    #   2. When using delayed scaling, this loading process writes an extra value into the global
    #      amax_history buffer of Transformer Engine, which is undesirable.
    #
    # Dequantizing everything up front allocates a high-precision copy of every quantized param
    # at once. When the strategy streams the dequantization (`stream_ckpt_dequant`, a load path
    # for inference), quantized tensors stay in the state dict and the load planner quantizes
    # each destination in place from a per-tensor high-precision scratch (see
    # `MCoreLoadPlanner.resolve_tensor`). Case 1 above is then unsupported by construction,
    # delayed scaling (case 2: its scale is only known once `load_state_dict` restores the fp8
    # metadata) is rejected, and the few tensors that cannot be quantized in place (see
    # `prepare_quantized_tensors_for_streaming_load`) are still dequantized up front.
    if getattr(sharded_strategy, "stream_ckpt_dequant", False):
        prepare_quantized_tensors_for_streaming_load(sharded_state_dict)
    else:
        force_all_tensors_to_non_fp8(sharded_state_dict)

    sharded_state_dict, nonpersistent_state_dict, sh_ten_factories = load_preprocess(
        sharded_state_dict
    )
    # Common (non-tensor) data is stored either as a single ShardedObject inside the
    # torch_dist checkpoint (current format) or in a legacy common.pt.
    common_state_dict = load_common_state_dict(
        checkpoint_dir, cache_metadata=getattr(sharded_strategy, "cache_metadata", False)
    )
    merge(common_state_dict, nonpersistent_state_dict)

    # At this point we are only dealing with ShardedBase objects
    sharded_state_dict, _ = extract_sharded_base(sharded_state_dict)

    # Validation
    ckpt_sharded_metadata = None
    local_metadata, checkpoint_group_metadata = None, None
    strict = parse_strict_flag(strict)
    if StrictHandling.requires_explicit_ckpt_mismatch_check(strict):
        ckpt_sharded_metadata = load_sharded_metadata(str(checkpoint_dir), sharded_strategy)
        # common_state is an internal format key loaded separately by load_common_state_dict();
        # exclude it so it doesn't surface as a spurious missing key during strict validation.
        ckpt_sharded_metadata = {
            k: v for k, v in ckpt_sharded_metadata.items() if v.key != 'common_state'
        }
    subgroup = _is_checkpoint_subgroup(process_group)
    parallel_domain_load = subgroup and isinstance(
        sharded_strategy, FullyParallelLoadStrategyWrapper
    )
    if (
        validate_access_integrity
        or parallel_domain_load
        or StrictHandling.requires_global_app_metadata(strict)
    ):
        local_metadata, checkpoint_group_metadata = determine_global_metadata(
            sharded_state_dict, process_group=process_group
        )
        if subgroup and (validate_access_integrity or parallel_domain_load):
            main_rank_by_shard = _assign_main_replicas_in_metadata(checkpoint_group_metadata)
            if parallel_domain_load:
                # The wrapper reassigns tensors but uses these replica IDs to
                # select which ranks read and exchange sharded objects.
                _set_replica_ids_for_rank(
                    nested_values(sharded_state_dict),
                    main_rank_by_shard,
                    torch.distributed.get_rank(process_group),
                )

    sharded_state_dict, missing_keys, unexpected_keys = validate_integrity_and_strict_load(
        sharded_state_dict,
        strict,
        validate_access_integrity,
        local_metadata,
        checkpoint_group_metadata,
        ckpt_sharded_metadata,
        process_group=process_group,
    )

    loaded_state_dict = sharded_strategy.load(sharded_state_dict, checkpoint_dir)

    merge(common_state_dict, loaded_state_dict)

    loaded_state_dict = apply_factory_merges(common_state_dict, sh_ten_factories)

    if StrictHandling.requires_returning_mismatch_keys(strict):
        return common_state_dict, missing_keys, unexpected_keys
    else:
        return common_state_dict


def _legacy_common_state_exists(checkpoint_dir: str) -> bool:
    """Check whether the checkpoint stores common data in a legacy common.pt file."""
    path = os.path.join(checkpoint_dir, COMMON_STATE_FNAME)
    return maybe_msc.Path(path).exists()


def load_common_state_dict(
    checkpoint_dir: Union[str, Path], cache_metadata: bool = False
) -> StateDict:
    """Load common (non-sharded) objects state dict from the checkpoint.

    Supports both checkpoint formats transparently:
    - legacy: common data stored in a separate common.pt file;
    - current: common data stored as a single ShardedObject ("common_state")
      inside the torch_dist checkpoint.

    Args:
        checkpoint_dir (str): checkpoint directory
        cache_metadata (bool): if True, read the torch_dist checkpoint metadata through
            the process-wide metadata cache, so that later loads of the same checkpoint
            directory with caching enabled do not re-read it from storage.

    Returns:
        StateDict: state dict with non-sharded objects from the checkpoint
    """

    verify_checkpoint(str(checkpoint_dir))

    # Legacy checkpoints keep common data in a separate common.pt file.
    if _legacy_common_state_exists(checkpoint_dir):
        return load_common(checkpoint_dir)

    unique_key = ShardedObject("common_state", None, (1,), (0,)).unique_key
    pyt_state_dict = {unique_key: io.BytesIO()}
    torch.distributed.checkpoint.load(
        pyt_state_dict,
        storage_reader=_get_filesystem_reader(checkpoint_dir, cache_metadata=cache_metadata),
        no_dist=True,
    )

    loaded = pyt_state_dict[unique_key]
    if isinstance(loaded, io.BytesIO):
        loaded.seek(0)
        loaded = torch.load(loaded, weights_only=True)
    return loaded[0]


def load_tensors_metadata(
    checkpoint_dir: str, sharded_strategy: TorchDistLoadShardedStrategy = None
) -> CkptShardedMetadata:
    """Load tensors metadata from the checkpoint.

    Returns a dictionary similar to a sharded state dict, but note that
    the dictionary keys are simply ShardedTensor keys (contrary to the
    actual sharded state dicts where keys correspond to state dict keys).

    Dict values are ShardedTensors without any sharding (so, the only useful
    information is tensors global shape and dtype).

    Concrete implementation depends on the loading strategy. If no strategy is
    given, a default for a given backend is used.

    Args:
        checkpoint_dir (str): checkpoint directory to load from
        sharded_strategy (LoadShardedStrategy, optional): sharded strategy to load metadata.
            Defaults to None - in this case a default load strategy for a given checkpoint type
            is used.

    Returns:
        CkptShardedMetadata: flat state dict without data describing ShardedTensors
            in the checkpoint
    """
    verify_checkpoint(checkpoint_dir)
    if sharded_strategy is None:
        sharded_strategy = TorchDistLoadShardedStrategy()
    return sharded_strategy.load_tensors_metadata(Path(checkpoint_dir))


def load_sharded_metadata(
    checkpoint_dir: str, sharded_strategy: TorchDistLoadShardedStrategy = None
) -> CkptShardedMetadata:
    """Load sharded metadata from the checkpoint.

    Similar to `load_tensors_metadata`, but includes also ShardedObjects.

    Returns a dictionary similar to a sharded state dict, but note that
    the dictionary keys are simply ShardedTensor keys (contrary to the
    actual sharded state dicts where keys correspond to state dict keys).

    Dict values are ShardedTensors without any sharding (so, the only useful
    information is tensors global shape and dtype).

    Concrete implementation depends on the loading strategy. If no strategy is
    given, a default for a given backend is used.

    Args:
        checkpoint_dir (str): checkpoint directory to load from
        sharded_strategy (LoadShardedStrategy, optional): sharded strategy to load metadata.
            Defaults to None - in this case a default load strategy for a given checkpoint type
            is used.

    Returns:
        CkptShardedMetadata: flat state dict without data describing ShardedTensors
            and ShardedObjects in the checkpoint
    """
    verify_checkpoint(checkpoint_dir)
    if sharded_strategy is None:
        sharded_strategy = TorchDistLoadShardedStrategy()
    sharded_metadata = sharded_strategy.load_sharded_metadata(checkpoint_dir)
    return sharded_metadata


def load_plain_tensors(checkpoint_dir: str) -> StateDict:
    """Load checkpoint tensors without any sharding and plain structure.

    NOTE: common state dict is NOT included.

    Args:
        checkpoint_dir (str): checkpoint directory to load the tensors from.

    Returns:
        StateDict: checkpoint state dict containing only torch.Tensors.
    """
    sharded_state_dict = load_tensors_metadata(checkpoint_dir)
    # Don't validate integrity because shards will be overlapped
    # if world_size > 1 (all processes load whole tensors)
    return load(sharded_state_dict, checkpoint_dir, validate_access_integrity=False)


def load_content_metadata(
    checkpoint_dir: Optional[str] = None, *, preloaded_state_dict: Optional[StateDict] = None
) -> Optional[dict]:
    """Load content metadata stored in the checkpoint with `save(..., content_metadata=...)`.

    Args:
        checkpoint_dir (str, optional): checkpoint directory to load the content metadata from.
        preloaded_state_dict (StateDict, optional): if the state dict was already loaded,
            can be provided to avoid double load from storage

    Returns:
        dict: checkpoint content metadata
        None: in case there is no content metadata in the checkpoint
    """
    if preloaded_state_dict is None:
        if checkpoint_dir is None:
            raise ValueError('Both checkpoint_dir and loaded_state_dict cannot be None')
        preloaded_state_dict = load_common_state_dict(checkpoint_dir)
    return preloaded_state_dict.get(_CONTENT_METADATA_KEY)


def remove_sharded_tensors(checkpoint_dir: str, key_prefix: str):
    """determine the appropriate sharding strategy and delegate removal to the sharded strategy"""
    verify_checkpoint(checkpoint_dir)
    TorchDistLoadShardedStrategy().remove_sharded_tensors(checkpoint_dir, key_prefix)


def save(
    sharded_state_dict: ShardedStateDict,
    checkpoint_dir: str,
    sharded_strategy: TorchDistSaveShardedStrategy = None,
    validate_access_integrity: bool = True,
    async_sharded_save: bool = False,
    preprocess_common_before_consistancy_check: Optional[
        Callable[[CommonStateDict], StateDict]
    ] = None,
    content_metadata: Optional[dict] = None,
    verify_integrity: bool = False,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
) -> Optional[AsyncRequest]:
    """Saving entrypoint.

    A synchronous save finalizes one checkpoint per process group. With the
    default group, completion covers the whole job. With a subgroup, a successful
    return means that this group's writes and metadata finalization have completed
    under the storage backend's durability guarantees. Another group may still be
    writing or may fail. There is no atomic commit across groups. Keep the last
    checkpoint completed by all groups until a newer common step is available.

    Extracts ShardedTensors from the given state dict. Group rank 0 saves the
    "regular" part of the checkpoint to common torch file.
    The ShardedTensors are saved according to a strategy specified by the
    config.

    Steps:
    1. Apply factories
    2. Extract and discard LocalNonPersistentObject
    3. Extract all ShardedBase object
    4. Save all other objects to common.pt
    5. (optional) Extract and save ShardedObjects
    6. Save all ShardedBase objects
    7. Write metadata.json file with backend and version metadata.

    Step (6) can be performed asynchronously (see `async_sharded_save`), in this
    case the actual save is embodied in the returned async request and can be
    scheduled by the external caller. For async request, step (7) is added as
    one of the finalization functions, so that metadata.json is written only
    if the checkpoint is complete.

    Args:
        sharded_state_dict (ShardedStateDict): state dict of the populated with
            ShardedTensors. Used as a mapping to determine how local tensors
            should be saved as global tensors in the checkpoint.
        checkpoint_dir (str): directory to save the checkpoint to
        sharded_strategy (SaveShardedStrategy, Tuple[str, int], optional):
            configures sharded tensors saving behavior and backend
        validate_access_integrity (bool default = True): checks if each tensor shard is accessed
            exactly once (as main replica) by some process.
            It also makes sure the common state dict is consistant across all ranks
        async_sharded_save (bool, optional): if True, for the sharded state dict part
            an async save implementation will be called, with the AsyncRequest
            being returned to the caller. Note that it is the caller responsibility to
            actually schedule the async save. Subgroup saves are not supported
            because NVRx finalization uses WORLD collectives. Defaults to False.
        preprocess_common_before_consistancy_check (Callable[[CommonStateDict], StateDict], None):
            A callable function that will preprocess the common state dict (i.e can be used  to
            remove keys that we expect to be different in the state dict). The function must not
            modify the original state dict
        content_metadata (dict, optional): metadata to identify the checkpoint content.
            Useful for framework specific versioning.
        verify_integrity (bool, optional): if True, compute SHA-256 hashes for every
            file in the checkpoint directory after all data has been written. This manifest can
            later be verified on load with `load(..., verify_integrity=True)`.
            Adds I/O overhead proportional to the total checkpoint size (one extra
            read pass over all files on rank 0).
        process_group (ProcessGroup, optional): ranks that collectively write one
            complete checkpoint. Defaults to the global process group.
            A subgroup elects one main replica per shard from its own members.
            A fully parallel strategy distributes writes within its
            ``parallelization_group``, which must be contained in this group.
            Subgroup saves require synchronous operation.

    Returns:
        AsyncRequest (optional): if `async_sharded_save` is True, returns
            async request that should be scheduled by the caller of this function.
            None otherwise.
    """
    from .strategies.fully_parallel import FullyParallelSaveStrategyWrapper

    if not (
        isinstance(sharded_strategy, TorchDistSaveShardedStrategy)
        or isinstance(sharded_strategy, FullyParallelSaveStrategyWrapper)
    ):
        sharded_strategy = TorchDistSaveShardedStrategy()

    base_strategy = (
        sharded_strategy.base_strategy
        if isinstance(sharded_strategy, FullyParallelSaveStrategyWrapper)
        else sharded_strategy
    )
    if process_group is not None:
        if (
            base_strategy.process_group is not None
            and base_strategy.process_group is not process_group
        ):
            raise ValueError("Save strategy uses a different checkpoint process group")
        base_strategy.process_group = process_group
    else:
        process_group = base_strategy.process_group
    if isinstance(sharded_strategy, FullyParallelSaveStrategyWrapper):
        _validate_checkpoint_parallelization_group(
            process_group, sharded_strategy.parallelization_group
        )
    # NVRx passes the subgroup through planning, but AsyncRequest finalization
    # still synchronizes on WORLD. Avoid a hang when checkpoint domains advance
    # independently until NVRx supports subgroup-scoped async requests.
    if async_sharded_save and _is_checkpoint_subgroup(process_group):
        raise NotImplementedError(
            'Asynchronous torch_dist checkpointing with a subgroup is unsupported: '
            'NVRx AsyncRequest finalization uses WORLD collectives.'
        )

    if torch.distributed.get_rank(group=process_group) == 0:
        checkpoint_dir_path = maybe_msc.Path(str(checkpoint_dir))
        if next(checkpoint_dir_path.iterdir(), None) is not None:
            # Don't throw exception here since this could cause a cascade of failures
            # without human intervention in cases where multiple jobs are queued up.
            logger.warning("Overwriting old incomplete / corrupted checkpoint...")

    if content_metadata is not None:
        sharded_state_dict[_CONTENT_METADATA_KEY] = content_metadata

    sharded_state_dict, state_dict = save_preprocess(
        sharded_state_dict,
        validate_access_integrity,
        preprocess_common_before_consistancy_check,
        process_group=process_group,
    )

    sharded_state_dict["common_state"] = ShardedObject(
        key="common_state",
        data=state_dict,
        global_shape=(1,),
        global_offset=(0,),
        replica_id=torch.distributed.get_rank(group=process_group),
    )

    def metadata_finalize_fn():
        if torch.distributed.get_rank(group=process_group) == 0:
            save_config(
                CheckpointingConfig(sharded_strategy.backend, sharded_strategy.version),
                checkpoint_dir,
            )
        torch.distributed.barrier(group=process_group)

    def integrity_finalize_fn():
        # Each checkpoint group shares the hashing work and writes its own manifest.
        save_integrity_manifest(checkpoint_dir, process_group=process_group)
        torch.distributed.barrier(group=process_group)

    if not async_sharded_save:
        sharded_strategy.save(sharded_state_dict, checkpoint_dir)
        metadata_finalize_fn()
        if verify_integrity:
            integrity_finalize_fn()
        return None

    async_request = sharded_strategy.async_save(sharded_state_dict, checkpoint_dir)
    async_request.finalize_fns.append(metadata_finalize_fn)
    if verify_integrity:
        async_request.finalize_fns.append(integrity_finalize_fn)
    return async_request
