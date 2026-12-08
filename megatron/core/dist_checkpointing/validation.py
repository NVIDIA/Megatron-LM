# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import hashlib
import json
import logging
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch

from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.dist_checkpointing.core import (
    CheckpointingException,
    check_is_distributed_checkpoint,
)
from megatron.core.dist_checkpointing.dict_utils import diff, extract_matching_values, nested_values
from megatron.core.dist_checkpointing.mapping import (
    CommonStateDict,
    ShardedBase,
    ShardedObject,
    ShardedStateDict,
    is_main_replica,
)
from megatron.core.msc_utils import maybe_msc

if TYPE_CHECKING:
    from megatron.core.dist_checkpointing.serialization import CkptShardedMetadata


logger = logging.getLogger(__name__)
# pylint: disable=line-too-long
# list of local saved/loaded ShardedBase objects
_LocalMetadata = List[Union[ShardedTensor, ShardedObject]]
# list of lists of global saved/loaded ShardedBase objects (each element corresponds to global rank)
_GlobalMetadata = List[_LocalMetadata]

INTEGRITY_FNAME = 'integrity.json'
_HASH_ALGORITHM = 'sha256'
_READ_CHUNK_SIZE = 16 << 20  # 16 MiB; large reads amortize per-call overhead on network filesystems
_MAX_HASH_THREADS = 8


class StrictHandling(Enum):
    """Determines handling of load mismatch (non-empty "unexpected" or "missing" keys).

    Different flags carry different implications on performance and behaviour and
    are divided into two groups:
    - *_UNEXPECTED
    - *_ALL
    The first group ignores missing keys (present in the checkpoint but missing
    in the sharded state dict) which is created in order to avoid inter-rank
    metadata exchange. Note that the metadata exchange will happen anyway
    with `load(..., validate_access_integrity=True)` flag in which case using the
    `*_ALL` option is recommended as it provides a more thorough check with no
    performance penalty wrt. `*_UNEXPECTED` group.

    All options except for the first one (`ASSUME_OK_UNEXPECTED`) require
    extra disk access before the load in order to remove unexpected keys
    from the sharded state dict requested to load.
    """

    # Relies on the underlying strategy to raise error on unexpected keys
    ASSUME_OK_UNEXPECTED = "assume_ok_unexpected"
    # Logs (with WARNING level) "unexpected" keys. Missing keys are ignored.
    # This is treated as a reasonable default for a "non-strict" load
    LOG_UNEXPECTED = "log_unexpected"
    # Logs (with WARNING level) all mismatched keys.
    LOG_ALL = "log_all"
    # Raise error on unexpected keys before load attempt.
    # Gives cleaner error message than `ASSUME_OK_UNEXPECTED` but requires
    # extra disk access.
    RAISE_UNEXPECTED = "raise_unexpected"
    # Raise error on any mismatch. Similar to `RAISE_UNEXPECTED` but requires
    # metadata exchange.
    RAISE_ALL = "raise_all"
    # "Unexpected" mismatches are not reported, but returned by the `load`
    # function along with the loaded state dict. Missing keys are ignored.
    RETURN_UNEXPECTED = "return_unexpected"
    # All mismatches are returned along with the loaded state dict.
    RETURN_ALL = "return_all"
    # Simply ignores mismatches (not recommended)
    IGNORE_ALL = "ignore_all"

    @staticmethod
    def requires_explicit_ckpt_mismatch_check(val: "StrictHandling") -> bool:
        """Whether a given strict flag involves mismatch check against the checkpoint."""
        return val != StrictHandling.ASSUME_OK_UNEXPECTED

    @staticmethod
    def requires_global_app_metadata(val: "StrictHandling") -> bool:
        """Whether a given strict option requires global metadata for validation."""
        return val in (
            StrictHandling.IGNORE_ALL,
            StrictHandling.RAISE_ALL,
            StrictHandling.RETURN_ALL,
            StrictHandling.LOG_ALL,
        )

    @staticmethod
    def requires_returning_mismatch_keys(val: "StrictHandling") -> bool:
        """Whether a given strict option results in extra return value from the `load` function."""
        return val in (StrictHandling.RETURN_UNEXPECTED, StrictHandling.RETURN_ALL)


def parse_strict_flag(strict: Union[str, StrictHandling]) -> StrictHandling:
    """Parse user passed strict flag from a string to StrictHandling instance.

    Args:
        strict (str, StrictHandling): strict flag to parse. If already an instance
            of StrictHandling, this function is a noop.

    Returns:
        StrictHandling: enum instance
    """
    if isinstance(strict, StrictHandling):
        return strict
    try:
        return StrictHandling(strict)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid strict flag: {e}") from e


def validate_integrity_and_strict_load(
    sharded_state_dict: ShardedStateDict,
    strict: StrictHandling,
    validate_access_integrity: bool,
    local_metadata: Optional[_LocalMetadata] = None,
    global_metadata: Optional[_GlobalMetadata] = None,
    ckpt_sharded_metadata: Optional["CkptShardedMetadata"] = None,
) -> Tuple[ShardedStateDict, Set[str], Set[str]]:
    """Validates sharding integrity and potential mismatches with the checkpoint.

    `validate_access_integrity` controls sharding integrity check (orthogonal
    to strictness checking) which verifies `sharded_state_dict` runtime completeness
    (in isolation from the actual checkpoint).

    `strict` flag controls handling of mismatches between the requested
    sharded state dict to load and the actual checkpoint. See `StrictHandling`
    docs for details regarding flag behavior and performance implications
    (disk interactions or inter-rank communication).

    Args:
        sharded_state_dict (ShardedStateDict): sharded state dict to verify.
        strict (StrictHandling): flag determining how to handle sharded keys mismatch.
        validate_access_integrity (bool): whether to perform sharding validation.
        local_metadata (_LocalMetadata, optional): local sharded state dict metadata.
            Defaults to None, in which case it's determined based on `sharded_state_dict`.
        global_metadata (_GlobalMetadata, optional): global sharded state dict metadata
            (exchanged between ranks). Defaults to None, in which case "missing"
            keys are not determined.
        ckpt_sharded_metadata (CkptShardedMetadata, optional): sharded metadata
            from the checkpoint. Defaults to None, which only makes sense
            for the `StrictHandling.ASSUME_OK_UNEXPECTED` strict value.

    Returns:
        Tuple[ShardedStateDict, Set[str], Set[str]]: tuple of: sharded state dict
            without unexpected keys, missing and unexpected keys. Missing keys are equal
            on all ranks, unexpected keys might differ across ranks. Additionally,
            missing keys might be erroneously empty (depending on `strict` value).
    """
    missing_keys, unexpected_keys = set(), set()
    if StrictHandling.requires_explicit_ckpt_mismatch_check(strict):
        if ckpt_sharded_metadata is None:
            raise CheckpointingException(
                "Cannot verify checkpoint mismatch with ckpt_sharded_metadata=None."
            )
        if local_metadata is None:
            local_metadata = [
                sh_base.without_data() for sh_base in nested_values(sharded_state_dict)
            ]
        # We don't want to check for missing keys even if we could
        _skip_missing_keys = strict in (
            StrictHandling.ASSUME_OK_UNEXPECTED,
            StrictHandling.LOG_UNEXPECTED,
            StrictHandling.RAISE_UNEXPECTED,
            StrictHandling.RETURN_UNEXPECTED,
        )
        missing_keys, unexpected_keys = _determine_missing_and_unexpected_keys(
            ckpt_sharded_metadata, local_metadata, None if _skip_missing_keys else global_metadata
        )

        sharded_state_dict = adjust_non_strict_load(sharded_state_dict, unexpected_keys)

        if strict == StrictHandling.IGNORE_ALL:
            missing_keys, unexpected_keys = set(), set()
        elif strict in (StrictHandling.RAISE_UNEXPECTED, StrictHandling.RAISE_ALL):
            maybe_report_missing_and_unexpected_keys(missing_keys, unexpected_keys, True)
        elif strict in (StrictHandling.LOG_UNEXPECTED, StrictHandling.LOG_ALL):
            maybe_report_missing_and_unexpected_keys(missing_keys, unexpected_keys, False)

    if validate_access_integrity:
        if global_metadata is None:
            raise CheckpointingException(
                "Cannot check sharding intergrity without global_metadata (None)."
            )
        validate_sharding_integrity(global_metadata)

    return sharded_state_dict, missing_keys, unexpected_keys


def verify_checkpoint(checkpoint_dir: str):
    """Verifies if checkpoint exists.

    Args:
        checkpoint_dir (str): checkpoint directory
    """
    if not maybe_msc.path_isdir(str(checkpoint_dir), strict=False):
        raise CheckpointingException(f'Checkpoint directory {checkpoint_dir} does not exist')

    if not check_is_distributed_checkpoint(checkpoint_dir):
        raise CheckpointingException(f'{checkpoint_dir} is not a distributed checkpoint')


def adjust_non_strict_load(
    sharded_state_dict: ShardedStateDict, sharded_keys_to_remove: Set[str]
) -> ShardedStateDict:
    """Adjusts sharded state dict removing keys not existing in the checkpoint.

    Args:
        sharded_state_dict (ShardedStateDict): sharded state dict to modify
        sharded_keys_to_remove (Set[str]): keys to remove from the state dict

    Returns:
        ShardedStateDict: state dict without ShardedBase objects with specified keys
    """

    def is_unexpected_key(x: ShardedBase):
        assert isinstance(x, ShardedBase), f"Unexpected type {type(x)}"
        return x.key in sharded_keys_to_remove

    _, sharded_state_dict = extract_matching_values(sharded_state_dict, is_unexpected_key)
    return sharded_state_dict


def _determine_missing_and_unexpected_keys(
    ckpt_sharded_metadata: "CkptShardedMetadata",
    local_metadata: _LocalMetadata,
    global_metadata: Optional[_GlobalMetadata] = None,
) -> Tuple[Set[str], Set[str]]:
    """Determines load mismatches based on metadata.

    There is an asymmetry between "unexpected" and "missing" keys.
    Unexpected keys can be determined based only on local metadata.
    Missing keys must be based on global metadata, since other ranks might access
    different keys than the current rank.
    In consequence, the return value of this function is different on each rank:
    "missing_keys" are equal, but "unexpected_keys" might differ across ranks.

    Args:
        ckpt_sharded_metadata (CkptShardedMetadata): sharded state dict (without data)
            constructed based on the checkpoint content
        local_metadata (_LocalMetadata): list of local ShardedBase objects
            requested to be loaded by this rank
        global_metadata (_GlobalMetadata, optional): list of global ShardedBase objects
            requested to be loaded by all ranks. Defaults to None, in which case
            returned "missing" keys are empty.

    Returns:
        Tuple[Set[str], Set[str]]: missing and unexpected keys. Missing keys are equal
            on all ranks, unexpected keys might differ across ranks. If passed
            `global_metadata` is empty, returned missing keys are empty as well.

    """
    local_accessed_keys = set(sh_base.key for sh_base in local_metadata)
    ckpt_keys = set(sh_base.key for sh_base in ckpt_sharded_metadata.values())
    unexpected_keys = local_accessed_keys - ckpt_keys
    if global_metadata is not None:
        global_accessed_keys = set(
            sh_base.key for rank_metadata in global_metadata for sh_base in rank_metadata
        )
        missing_keys = ckpt_keys - global_accessed_keys
    else:
        missing_keys = set()

    if missing_keys:
        logger.debug(f"Dist ckpt load missing keys: {missing_keys}")
    if unexpected_keys:
        logger.debug(f"Dist ckpt load unexpected keys: {unexpected_keys}")

    return missing_keys, unexpected_keys


def maybe_report_missing_and_unexpected_keys(
    missing_keys: Set[str], unexpected_keys: Set[str], raise_error: bool = True
) -> None:
    """Raises or logs an error in case missing or unexpected keys are non-empty.

    Args:
        missing_keys (Set[str]): missing keys in the state dict
        unexpected_keys (Set[str]): unexpected keys in the state dict
        raise_error: If True, raises error on mismatch. Otherwise, logs mismatch
            with WARNING level.

    Returns:
        None

    Raises:
        CheckpointingException: if `raise_error` is True and at least one of
        `missing_keys` or `unexpected_keys` are non-empty.
    """
    if not missing_keys and not unexpected_keys:
        return
    missing_title_msg = (
        f"Some keys found in the checkpoint are missing in the provided sharded state dict. "
    )
    missing_body_msg = f"Missing keys (for all ranks): {missing_keys}. "
    unexpected_title_msg = f"Unexpected keys (not found in the checkpoint) encountered in the provided sharded state dict. "
    unexpected_body_msg = f"Unexpected keys (for this rank): {unexpected_keys}. "
    error_msg = ""
    if missing_keys:
        error_msg += missing_title_msg
    if unexpected_keys:
        error_msg += unexpected_title_msg

    error_msg += "\n"
    if missing_keys:
        error_msg += missing_body_msg
    if unexpected_keys:
        error_msg += unexpected_body_msg

    if raise_error:
        raise CheckpointingException(error_msg)
    else:
        logger.warning(error_msg)


def _validate_common_state_dict(common_state_dict: CommonStateDict) -> None:
    """Validate consistancy across ranks for the common state dict

    We save the common state dict only on rank 0. We validate to make sure that the common dict is consistent across ranks before saving.

    Args:
        common_state_dict: The common state dict present in all ransk
    """
    if not torch.distributed.is_initialized():
        return

    # Broadcast the common state dict from rank 0 to all other ranks
    # Each rank will do a comparison with its local rank vs the broadcasted state dict from rank 0
    rank = torch.distributed.get_rank()

    object_list = [common_state_dict] if rank == 0 else [None]
    torch.distributed.broadcast_object_list(object_list, src=0)
    rank0_state_dict = object_list[0]

    # Skip comparing rank 0 with itself
    if rank > 0:
        current_rank_state_dict = common_state_dict
        only_in_rank0, only_in_current_rank, mismatch = diff(
            rank0_state_dict, current_rank_state_dict
        )
        if only_in_rank0 or only_in_current_rank or mismatch:
            logger.warning(
                f"Rank {rank} common state dict differs from rank 0 common state dict. "
                f"Keys only on rank 0: {only_in_rank0}, "
                f"Keys only on {rank}: {only_in_current_rank}, "
                f"Mismatched keys: {mismatch}"
            )


def validate_sharding_integrity(
    global_metadata: _GlobalMetadata, common_state_dict: CommonStateDict = None
) -> None:
    """Validate if the ShardedTensors and ShardedObjects from multiple processes define correct sharding.

    Local ShardedTensors and ShardedObject metadata is exchanged with `torch.distributed.all_gather_object`
    and then process with global rank 0 checks if main replicas of the shards:
    - cover the whole global tensors
    - don't overlap

    Args:
        global_metadata (_GlobalMetadata): ShardedTensor and ShardedObject objects from all ranks.
        common_state_dict (CommonStateDict): The common state dict stored by rank 0

    Returns:
        None

    Raises:
        CheckpointingException for invalid access pattern
    """

    if common_state_dict is not None:
        _validate_common_state_dict(common_state_dict)

    if torch.distributed.get_rank() != 0:
        return

    key_shardings = defaultdict(list)
    for rank, rank_shardings in enumerate(global_metadata):
        for sharding in rank_shardings:
            key_shardings[sharding.key].append((rank, sharding))
    errors = []
    for key, shardings in key_shardings.items():
        if isinstance(shardings[0][1], ShardedObject):
            errors.extend(_validate_objects_for_key(shardings))
        else:
            errors.extend(_validate_sharding_for_key(shardings))

    if errors:
        errors = '\n'.join(str(e) for e in errors)
        raise CheckpointingException(f'Invalid sharding pattern validation. Errors: {errors}')


def _validate_sharding_for_key(
    rank_sharding: List[Tuple[int, ShardedTensor]],
) -> List[CheckpointingException]:
    some_rank_shard = rank_sharding[0][1]
    global_shape = some_rank_shard.global_shape
    local_shape = some_rank_shard.local_shape
    dtype = some_rank_shard.dtype
    has_regular_sharding_grid = some_rank_shard.has_regular_grid
    for rank, sharding in rank_sharding:
        assert sharding.dtype == dtype, (sharding.dtype, dtype, some_rank_shard)
        assert sharding.global_shape == global_shape, (
            sharding.global_shape,
            global_shape,
            some_rank_shard,
        )
        assert sharding.has_regular_grid == has_regular_sharding_grid, (
            has_regular_sharding_grid,
            some_rank_shard,
        )
        if has_regular_sharding_grid:
            assert sharding.local_shape == local_shape, (
                sharding.local_shape,
                local_shape,
                some_rank_shard,
            )

    errors = []
    if not has_regular_sharding_grid:
        # In case of uneven sharding we defer the validation to DCP
        return errors

    shard_access_cnt = _compute_shards_access(rank_sharding)
    if not torch.all(shard_access_cnt == 1):
        errors.append(
            CheckpointingException(
                f'Invalid access pattern for {rank_sharding[0][1]}: {shard_access_cnt}'
            )
        )

    return errors


def _compute_shards_access(rank_sharding):
    shard_access_cnt = torch.zeros(
        rank_sharding[0][1].axis_fragmentations, dtype=torch.int, device="cpu"
    )
    for rank, sharding in rank_sharding:
        if is_main_replica(sharding.replica_id):
            shard_access_cnt[sharding.local_chunk_offset_in_global()] += 1
    return shard_access_cnt


def _validate_objects_for_key(sharded_objects: List[ShardedObject]) -> List[CheckpointingException]:
    """Ensure uniqueness of saved objects."""
    unique_keys = [
        sh_obj.unique_key for _, sh_obj in sharded_objects if is_main_replica(sh_obj.replica_id)
    ]
    errors = []
    if len(unique_keys) != len(set(unique_keys)):
        duplicates = {k: cnt for k, cnt in Counter(unique_keys).items() if cnt > 1}
        logger.error(f"Duplicate ShardedObject keys and counts: {duplicates}")
        errors.append(
            CheckpointingException(f'Duplicate ShardedObject keys: {list(duplicates.keys())}')
        )
    expected_shard_num = np.prod(sharded_objects[0][1].global_shape)
    if len(unique_keys) != expected_shard_num:
        err_msg = f"Invalid access pattern: {expected_shard_num - len(unique_keys)} ShardedObject are missing."
        logger.error(f"{err_msg} Existing shards: {unique_keys}")
        errors.append(CheckpointingException(err_msg))
    return errors


def determine_global_metadata(
    sharded_state_dict: ShardedStateDict,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
) -> Tuple[_LocalMetadata, _GlobalMetadata]:
    """Exchanges local metadata with `all_gather_object` to determine global metadata.

    Args:
        sharded_state_dict (ShardedStateDict): local sharded state dict
        process_group (ProcessGroup, optional): ranks whose metadata forms one
            complete checkpoint view. Defaults to the global process group.

    Returns:
        Tuple[_LocalMetadata, _GlobalMetadata]: local and global ShardedBase objects with stripped data
    """
    local_metadata = [ten.without_data() for ten in nested_values(sharded_state_dict)]
    global_metadata = [None] * torch.distributed.get_world_size(group=process_group)
    torch.distributed.all_gather_object(global_metadata, local_metadata, group=process_group)
    return local_metadata, global_metadata  # type: ignore[return-value]


def _compute_file_hash(file_path: str) -> str:
    """Return the SHA-256 hex digest of `file_path`, read in streaming chunks.
    Args:
        file_path: absolute path to the file to hash.
    Returns:
        Lowercase hex-encoded SHA-256 digest string.
    """
    h = hashlib.sha256()
    with maybe_msc.open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(_READ_CHUNK_SIZE), b''):
            h.update(chunk)
    return h.hexdigest()


def _list_checkpoint_files(checkpoint_dir: str) -> List[str]:
    """Return sorted names of the regular files to hash (the manifest itself is excluded)."""
    ckpt_path = maybe_msc.Path(checkpoint_dir)
    return sorted(
        entry.name
        for entry in ckpt_path.iterdir()
        if entry.is_file() and entry.name != INTEGRITY_FNAME
    )


def _hash_files(checkpoint_dir: str, names: List[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Hash `names` (relative to `checkpoint_dir`) using a small thread pool.

    `hashlib` releases the GIL on large buffers, so threads hash in parallel.
    Never raises: per-file failures are returned in the second dict.

    Returns:
        (name -> digest, name -> error description)
    """
    hashes: Dict[str, str] = {}
    errors: Dict[str, str] = {}

    def _one(name: str):
        try:
            return name, _compute_file_hash(os.path.join(checkpoint_dir, name)), None
        except Exception as exc:  # report every failure instead of hanging collective callers
            return name, None, f'{exc!r}'

    if not names:
        return hashes, errors
    with ThreadPoolExecutor(max_workers=min(_MAX_HASH_THREADS, len(names))) as pool:
        for name, digest, err in pool.map(_one, names):
            if err is None:
                hashes[name] = digest
            else:
                errors[name] = err
    return hashes, errors


def _write_integrity_manifest(checkpoint_dir: str, manifest: Dict[str, str]) -> None:
    integrity_path = os.path.join(checkpoint_dir, INTEGRITY_FNAME)
    payload = {'algorithm': _HASH_ALGORITHM, 'files': dict(sorted(manifest.items()))}

    with maybe_msc.open(integrity_path, 'w') as f:
        json.dump(payload, f, indent=2)

    logger.info("Saved integrity manifest with %d file(s) to %s", len(manifest), integrity_path)


def save_integrity_manifest(checkpoint_dir: str) -> None:
    """Hash every file in `checkpoint_dir` and write an integrity manifest.
    The manifest lists each filename (relative to `checkpoint_dir`)
    together with its SHA-256 digest. The manifest file itself is excluded
    from the listing. Single-process: see `save_integrity_manifest_distributed`
    for the collective version that splits hashing across ranks.
    Args:
        checkpoint_dir: directory that contains the checkpoint files.
    """
    hashes, errors = _hash_files(checkpoint_dir, _list_checkpoint_files(checkpoint_dir))
    if errors:
        raise CheckpointingException(_format_hash_errors(checkpoint_dir, errors))
    _write_integrity_manifest(checkpoint_dir, hashes)


def _format_hash_errors(checkpoint_dir: str, errors: Dict[str, str]) -> str:
    return f'Failed to hash {len(errors)} file(s) in {checkpoint_dir}:\n' + '\n'.join(
        f'  {name}: {err}' for name, err in sorted(errors.items())
    )


def save_integrity_manifest_distributed(checkpoint_dir: str) -> None:
    """Collective version of `save_integrity_manifest`: must be called on all ranks.

    Rank 0 lists the files, every rank hashes a round-robin slice of them, and
    rank 0 writes the merged manifest. Falls back to the single-process path when
    there is only one rank. All ranks raise if any file could not be hashed.
    """
    if not (torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1):
        save_integrity_manifest(checkpoint_dir)
        return

    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    names_payload: List = [None]
    if rank == 0:
        try:
            names_payload = [_list_checkpoint_files(checkpoint_dir)]
        except Exception as exc:  # always reach the broadcast, or other ranks hang
            names_payload = [f'{exc!r}']
    torch.distributed.broadcast_object_list(names_payload, src=0)
    if isinstance(names_payload[0], str):
        raise CheckpointingException(
            f'Failed to list {checkpoint_dir} for integrity manifest: {names_payload[0]}'
        )

    local = _hash_files(checkpoint_dir, names_payload[0][rank::world_size])
    gathered = [None] * world_size
    torch.distributed.all_gather_object(gathered, local)

    manifest: Dict[str, str] = {}
    errors: Dict[str, str] = {}
    for hashes, errs in gathered:
        manifest.update(hashes)
        errors.update(errs)
    if errors:
        raise CheckpointingException(_format_hash_errors(checkpoint_dir, errors))
    if rank == 0:
        _write_integrity_manifest(checkpoint_dir, manifest)


def _load_integrity_manifest(
    checkpoint_dir: str, require_manifest: bool = True
) -> Optional[Dict[str, str]]:
    """Read and validate ``integrity.json``; return its ``files`` mapping.

    Returns None if the manifest is absent and not required (nothing to verify).
    Args:
        checkpoint_dir: checkpoint directory to verify.
        require_manifest: if False, a checkpoint without ``integrity.json`` (e.g. saved before
            hashing was on by default) is accepted without verification; a present manifest is
            always checked.
    Raises:
        CheckpointingException: if the manifest is absent (and required), malformed, or uses
            an unsupported algorithm.
    """
    integrity_path = os.path.join(checkpoint_dir, INTEGRITY_FNAME)

    if not maybe_msc.os.path.exists(integrity_path):
        if not require_manifest:
            logger.info(
                "No integrity manifest at %s; skipping integrity verification.", integrity_path
            )
            return None
        raise CheckpointingException(
            f'Integrity manifest not found at {integrity_path}. '
            'The checkpoint must be saved with integrity verification enabled '
            '(save_integrity=True) before it can be verified on load.'
        )
    try:
        with maybe_msc.open(integrity_path) as f:
            manifest_data = json.load(f)
    except Exception as exc:  # storage backends may raise non-OSError exceptions
        raise CheckpointingException(
            f'Failed to read integrity manifest at {integrity_path}: {exc!r}'
        ) from exc

    if not isinstance(manifest_data, dict):
        raise CheckpointingException(
            f'Malformed integrity manifest at {integrity_path}: expected a JSON object.'
        )

    algorithm = manifest_data.get('algorithm', _HASH_ALGORITHM)
    if algorithm != _HASH_ALGORITHM:
        raise CheckpointingException(
            f'Unsupported hash algorithm in integrity manifest: {algorithm!r}. '
            f'Expected: {_HASH_ALGORITHM!r}.'
        )

    manifest = manifest_data.get('files')
    if not isinstance(manifest, dict):
        raise CheckpointingException(
            f"Malformed integrity manifest at {integrity_path}: missing or invalid 'files' entry."
        )
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in manifest.items()):
        raise CheckpointingException(
            f"Malformed integrity manifest at {integrity_path}: 'files' must map str to str."
        )
    return manifest


def _check_manifest_files(checkpoint_dir: str, expected: Dict[str, str]) -> List[str]:
    """Re-hash the files in `expected` and describe every mismatch (empty list if all OK)."""
    hashes, errors = _hash_files(checkpoint_dir, list(expected))
    mismatches = [f'  {name}: file missing or unreadable ({err})' for name, err in errors.items()]
    for name, actual_hash in hashes.items():
        if actual_hash != expected[name]:
            mismatches.append(
                f'  {name}: hash mismatch '
                f'(expected {expected[name][:16]}..., got {actual_hash[:16]}...)'
            )
    return sorted(mismatches)


def _raise_on_mismatches(checkpoint_dir: str, mismatches: List[str]) -> None:
    if mismatches:
        raise CheckpointingException(
            f'Checkpoint integrity verification failed for {len(mismatches)} '
            f'file(s) in {checkpoint_dir}:\n' + '\n'.join(mismatches)
        )


def verify_integrity_manifest(checkpoint_dir: str, require_manifest: bool = True) -> None:
    """Verify checkpoint files against their recorded SHA-256 hashes.
    Args:
        checkpoint_dir: checkpoint directory to verify.
        require_manifest: if False, a missing ``integrity.json`` is accepted (nothing to verify);
            a present manifest is still checked.
    Raises:
        CheckpointingException: if ``integrity.json`` is absent (and required) or any file's
            hash no longer matches the stored value.
    """
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        # Rank 0 reads/validates the manifest and shares it; every rank then hashes a
        # round-robin slice of the files, so the work is spread across the whole job.
        payload: List = [None]
        if rank == 0:
            try:
                payload = [{'files': _load_integrity_manifest(checkpoint_dir, require_manifest)}]
            except Exception as exc:  # always reach the broadcast, or other ranks hang
                logger.exception("Integrity manifest verification failed on rank 0")
                msg = str(exc) if isinstance(exc, CheckpointingException) else repr(exc)
                payload = [{'error': msg}]
        torch.distributed.broadcast_object_list(payload, src=0)
        if 'error' in payload[0]:
            raise CheckpointingException(payload[0]['error'])
        manifest = payload[0]['files']
        if manifest is None:
            return
        names = sorted(manifest)[rank::world_size]
        local = _check_manifest_files(checkpoint_dir, {n: manifest[n] for n in names})
        gathered = [None] * world_size
        torch.distributed.all_gather_object(gathered, local)
        _raise_on_mismatches(checkpoint_dir, sorted(m for part in gathered for m in part))
        logger.info(
            "Checkpoint integrity verified: %d file(s) OK in %s", len(manifest), checkpoint_dir
        )
    else:
        manifest = _load_integrity_manifest(checkpoint_dir, require_manifest)
        if manifest is None:
            return
        _raise_on_mismatches(checkpoint_dir, _check_manifest_files(checkpoint_dir, manifest))
        logger.info(
            "Checkpoint integrity verified: %d file(s) OK in %s", len(manifest), checkpoint_dir
        )
