# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Remove the native Ergo validation checkpoint after a verified step-one restart."""

import argparse
import json
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path


def _paths(run_dir: Path, job_id: str) -> tuple[Path, Path]:
    run_dir = Path(run_dir)
    if not re.fullmatch(r"[0-9]+", str(job_id)):
        raise ValueError("Expected a numeric Slurm job ID")
    if ".." in run_dir.parts or not stat.S_ISDIR(run_dir.lstat().st_mode):
        raise ValueError("Expected a run directory, without a symlink or '..' at the run path")
    # Cluster-wide Lustre mount aliases may occur in the parent path.
    run_dir = run_dir.resolve(strict=True)
    return run_dir / "checkpoint", run_dir / f".ergo-step1-owner-{job_id}.json"


def _identity(path: Path, info: os.stat_result, job_id: str) -> dict:
    return {
        "checkpoint": str(path),
        "job_id": str(job_id),
        "device": info.st_dev,
        "inode": info.st_ino,
    }


def mark_checkpoint(run_dir: Path, job_id: str) -> Path:
    """Create and identify a new checkpoint directory before the validation save."""
    checkpoint, marker = _paths(run_dir, job_id)
    checkpoint.mkdir()
    try:
        with marker.open("x", encoding="utf-8") as f:
            json.dump(_identity(checkpoint, checkpoint.lstat(), job_id), f)
    except OSError:
        checkpoint.rmdir()
        raise
    return checkpoint


@contextmanager
def _directory(name, parent=None):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _read_regular(parent: int, name: str) -> str:
    with os.fdopen(os.open(name, os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK, dir_fd=parent)) as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
            raise ValueError(f"Expected a small regular marker file: {name}")
        return f.read()


def _check_checkpoint(run_dir: Path, job_id: str, *, remove: bool) -> Path:
    checkpoint, marker = _paths(run_dir, job_id)
    latest = "latest_checkpointed_iteration.txt"
    iteration = "iter_0000001"
    root_files = {latest, "latest_train_state.pt"}
    state_files = {".metadata", "run_config.yaml", "train_state.pt"}
    with _directory(checkpoint.parent) as run, _directory("checkpoint", run) as ckpt:
        if json.loads(_read_regular(run, marker.name)) != _identity(
            checkpoint, os.fstat(ckpt), job_id
        ):
            raise ValueError("Checkpoint ownership marker does not identify this run and directory")
        if set(os.listdir(ckpt)) != root_files | {iteration}:
            raise ValueError("Checkpoint must contain only native step-one state")
        if _read_regular(ckpt, latest) not in ("1", "1\n"):
            raise ValueError("Latest checkpoint must identify step one")
        with _directory(iteration, ckpt) as step:
            names = set(os.listdir(step))
            shards = names - state_files
            if (
                not state_files <= names
                or not shards
                or not all(re.fullmatch(r"__[0-9]+_[0-9]+\.distcp", name) for name in shards)
            ):
                raise ValueError("Step-one directory must contain native DCP metadata and shards")
            for parent, files in ((ckpt, root_files), (step, names)):
                for name in files:
                    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode) or not info.st_size:
                        raise ValueError(f"Expected a nonempty regular checkpoint file: {name}")
            if remove:
                # Directory descriptors pin the verified directories. Unlink only the audited
                # regular files; an unexpected sibling or subdirectory can never be recursed into.
                if not all(
                    os.path.samestat(
                        os.fstat(fd), os.stat(name, dir_fd=parent, follow_symlinks=False)
                    )
                    for fd, name, parent in ((ckpt, "checkpoint", run), (step, iteration, ckpt))
                ):
                    raise ValueError("Checkpoint directories changed during verification")
                for name in names:
                    os.unlink(name, dir_fd=step)
                os.rmdir(iteration, dir_fd=ckpt)
                for name in root_files:
                    os.unlink(name, dir_fd=ckpt)
                os.rmdir("checkpoint", dir_fd=run)
    return checkpoint


def verify_checkpoint(run_dir: Path, job_id: str) -> Path:
    """Validate the job-owned native checkpoint without changing it."""
    return _check_checkpoint(run_dir, job_id, remove=False)


def remove_checkpoint(run_dir: Path, job_id: str) -> Path:
    """Remove only the validated checkpoint. The caller must first verify the resumed run."""
    return _check_checkpoint(run_dir, job_id, remove=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("mark", "verify", "remove"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("job_id")
    args = parser.parse_args()
    actions = {"mark": mark_checkpoint, "verify": verify_checkpoint, "remove": remove_checkpoint}
    print(actions[args.operation](args.run_dir, args.job_id))
