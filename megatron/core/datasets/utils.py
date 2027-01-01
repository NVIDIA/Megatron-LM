# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

import contextlib
import contextvars
import logging
import os
import socket
from enum import Enum
from typing import Iterator, List, Optional, Tuple

import numpy
import torch

from ..utils import log_single_rank

logger = logging.getLogger(__name__)

_CACHE_BUILDER_OVERRIDE: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    "_CACHE_BUILDER_OVERRIDE", default=None
)


def get_cache_builder_override() -> Optional[bool]:
    """Return the active per-context cache-builder override, or None if unset."""
    return _CACHE_BUILDER_OVERRIDE.get()


@contextlib.contextmanager
def cache_builder_rank_context(is_builder: bool) -> Iterator[None]:
    """Bind the resolved cache-builder decision for dataset construction in this context."""
    token = _CACHE_BUILDER_OVERRIDE.set(bool(is_builder))
    try:
        yield
    finally:
        _CACHE_BUILDER_OVERRIDE.reset(token)


def _node_cache_domain(path_to_cache: Optional[str]) -> Tuple[str, Optional[str], Optional[str]]:
    """Return a key identifying ranks that share the same node-local cache directory."""
    hostname = socket.gethostname()
    node_id = os.environ.get("SLURM_NODEID", os.environ.get("GROUP_RANK"))
    cache_dir = os.path.realpath(path_to_cache) if path_to_cache is not None else None
    return (hostname, node_id, cache_dir)


def resolve_node_local_cache_builder(
    is_consumer: bool, path_to_cache: Optional[str] = None
) -> bool:
    """Elect one dataset-consuming cache writer per node-local cache domain.

    Must be called collectively on all ranks when ``torch.distributed`` is initialized. Among all
    ranks sharing the same ``(hostname, node_id, realpath(path_to_cache))`` domain that have
    ``is_consumer=True``, the lowest global rank is selected as that domain's cache writer.
    This guarantees a cache is written on every node that consumes data even when local rank 0 is
    not a dataset consumer (e.g. intermediate pipeline stages).
    """
    if not torch.distributed.is_initialized():
        return bool(is_consumer)
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    domain = _node_cache_domain(path_to_cache)
    gathered: List[Optional[Tuple[int, Tuple[str, Optional[str], Optional[str]], bool]]] = [
        None
    ] * world_size
    torch.distributed.all_gather_object(gathered, (rank, domain, bool(is_consumer)))
    domain_consumers = [
        r for entry in gathered if entry is not None for r, d, c in [entry] if d == domain and c
    ]
    return bool(domain_consumers) and rank == min(domain_consumers)


def is_cache_builder_rank(node_local_cache: bool = False) -> bool:
    """Return True if this rank should build and write dataset index cache files.

    When ``node_local_cache`` is False (default, shared filesystem), only global rank 0 builds.
    When ``node_local_cache`` is True (e.g. ``/dev/shm`` or node-local NVMe), returns the active
    per-node consumer election from :func:`cache_builder_rank_context` if set, otherwise falls back
    to local rank 0.
    """
    if not torch.distributed.is_initialized():
        return True
    if not node_local_cache:
        return torch.distributed.get_rank() == 0
    override = _CACHE_BUILDER_OVERRIDE.get()
    if override is not None:
        return override
    local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID"))
    if local_rank_env is not None:
        return int(local_rank_env) == 0
    return torch.distributed.get_rank() == 0


class Split(Enum):
    """Dataset split enumeration."""

    train = 0
    valid = 1
    test = 2


def compile_helpers():
    """Compile C++ helper functions at runtime. Make sure this is invoked on a single process."""
    import os
    import subprocess

    command = ["make", "-C", os.path.abspath(os.path.dirname(__file__))]
    if subprocess.run(command).returncode != 0:
        import sys

        log_single_rank(logger, logging.ERROR, "Failed to compile the C++ dataset helper functions")
        sys.exit(1)


def normalize(weights: List[float]) -> List[float]:
    """Do non-exponentiated normalization

    Args:
        weights (List[float]): The weights

    Returns:
        List[float]: The normalized weights
    """

    w = numpy.array(weights, dtype=numpy.float64)
    w_sum = numpy.sum(w)
    w = (w / w_sum).tolist()
    return w


def get_blend_from_list(
    blend: Optional[List[str]],
) -> Optional[Tuple[List[str], Optional[List[float]]]]:
    # pylint: disable=line-too-long
    """Get the blended_megatron_dataset_config.BlendedMegatronDatasetConfig blend
    from the blend list

    Args:
        blend (Optional[List[str]]): The blend list, which can be either
            (1) a list of prefixes, e.g. ["path/to/dataset_1_prefix", "path/to/dataset_2_prefix"], or
            (2) a flattened, zipped list of weights and prefixes, e.g. ["30", "path/to/dataset_1_prefix", "70", "path/to/dataset_2_prefix"]

    Returns:
        Optional[Tuple[List[str], Optional[List[float]]]]: The blend, consisting of a list of dataset prefixes and optionally a list of dataset weights, e.g. [["path/to/dataset_1_prefix", "path/to/dataset_2_prefix"], [30.0, 70.0]].
    """
    # pylint: enable=line-too-long
    if blend is None:
        return None

    if len(blend) % 2 == 1:
        weight_per_dataset = None
        raw_prefix_per_dataset = blend
    else:
        raw_weight_per_dataset, raw_prefix_per_dataset = zip(
            *[(blend[i], blend[i + 1]) for i in range(0, len(blend), 2)]
        )

        weight_per_dataset = []
        for rwpd in raw_weight_per_dataset:
            try:
                weight = float(rwpd)
            except ValueError:
                weight = None
            weight_per_dataset.append(weight)

        is_none = map(lambda _: _ is None, weight_per_dataset)
        if any(is_none):
            assert all(is_none)
            weight_per_dataset = None
            raw_prefix_per_dataset = blend

    prefix_per_dataset = [rppd.strip() for rppd in raw_prefix_per_dataset]

    return prefix_per_dataset, weight_per_dataset
