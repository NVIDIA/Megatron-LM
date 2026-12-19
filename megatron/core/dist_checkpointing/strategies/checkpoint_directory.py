# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Prepare the native torch_dist writer's root before distributed save planning."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.filesystem import FileSystem, FileSystemWriter

from megatron.core.msc_utils import MultiStorageClientFeature, maybe_msc

logger = logging.getLogger(__name__)
_prepared_root: ContextVar[Path | None] = ContextVar("prepared_checkpoint_root", default=None)


def _prepare_owner(path: str | Path, coordinator: bool) -> None:
    """Prepare the local root and preserve the coordinator's overwrite warning."""
    # Keep URI handling in the storage backend that owns the path.
    if MultiStorageClientFeature.is_enabled():
        maybe_msc.os.makedirs(str(path), exist_ok=True)
        root = maybe_msc.Path(str(path))
    else:
        root = Path(path)
        try:
            exists = root.is_dir()
        except OSError:
            exists = False
        if not exists:
            os.makedirs(root, exist_ok=True)
    if coordinator and next(root.iterdir(), None) is not None:
        logger.warning("Overwriting old incomplete / corrupted checkpoint...")


def prepare_checkpoint_directory(path: str | Path, *, shared: bool = False) -> None:
    """Create each required root. Propagate filesystem errors before shard collectives.

    When the caller knows the mount is shared, peers need not check its visibility.
    Otherwise elect one rank at a time among those still missing a local directory.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        _prepare_owner(path, True)
        return
    rank, world = dist.get_rank(), dist.get_world_size()
    devices = [pair.partition(":")[0] for pair in dist.get_backend_config().split(",")]
    device = "cpu" if "cpu" in devices else devices[0]
    vote = torch.empty((), device=device, dtype=torch.int64)
    owner, ready = 0, False
    while True:
        error = None
        if rank == owner:
            try:
                _prepare_owner(path, owner == 0)
                ready = True
                # Only rank zero selects the protocol, including for an MSC save.
                vote.fill_(int(owner == 0 and (shared or MultiStorageClientFeature.is_enabled())))
            except Exception as exc:
                # An MSC backend can raise a backend-specific exception.
                error = exc
                vote.fill_(-1)
        dist.broadcast(vote, src=owner)
        result = vote.item()
        if result < 0:
            detail = [f"Rank {owner} could not prepare {path}: {type(error).__name__}: {error}"]
            dist.broadcast_object_list(detail, src=owner)
            raise RuntimeError(detail[0]) from error
        if result:
            return
        if not ready:
            try:
                ready = Path(path).is_dir()
            except OSError:
                # The elected owner will report the error to every participant.
                pass
        vote.fill_(world if ready else rank)
        dist.all_reduce(vote, op=dist.ReduceOp.MIN)
        owner = vote.item()
        if owner == world:
            return


@contextmanager
def prepared_writer_root(path: str | Path) -> Iterator[None]:
    """Pass root ownership through save-strategy wrappers for this invocation only."""
    root = None if MultiStorageClientFeature.is_enabled() else Path(path).absolute()
    token = _prepared_root.set(root)
    try:
        yield
    finally:
        _prepared_root.reset(token)


class _PreparedRootFileSystem(FileSystem):
    """Native DCP filesystem with an already prepared checkpoint root."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def mkdir(self, path: str | os.PathLike) -> None:
        """Leave subdirectory creation to the upstream writer."""
        if Path(path).absolute() != self.root:
            super().mkdir(path)


def configure_checkpoint_writer(writer: FileSystemWriter) -> None:
    """Keep the writer's overwrite checks and planning while omitting its second mkdir."""
    if not MultiStorageClientFeature.is_enabled():
        root = Path(writer.path).absolute()
        prepared = _prepared_root.get()
        if prepared is not None and prepared != root:
            # A custom wrapper may redirect a rank to another directory. Preserve
            # its writer's local mkdir without starting a rank-dependent collective.
            return
        if prepared is None:
            # A strategy can also be called directly, outside serialization.save.
            prepare_checkpoint_directory(writer.path)
        writer.fs = _PreparedRootFileSystem(root)
