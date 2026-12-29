# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Read the next training step's batches while the current step finishes."""

import inspect
import sys
import warnings
from collections import deque
from typing import Any, Iterator, TypeVar

import torch
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter

from megatron.core.rerun_state_machine import RerunDataIterator
from megatron.training.datasets.data_samplers import (
    MegatronPretrainingRandomSampler,
    MegatronPretrainingSampler,
)

DataT = TypeVar("DataT")
_SAFE_REPO_BATCH_SAMPLERS = (MegatronPretrainingSampler, MegatronPretrainingRandomSampler)


class PrefetchIterator(Iterator[DataT]):
    """Iterator that can read ahead of its consumer.

    Items read by `prefetch` are returned by `__next__` in source order. If the source raises
    (including `StopIteration`) while prefetching, the exception is raised to the consumer at the
    same position, after the items read before it, so the consumer sees exactly the sequence it
    would have read from the source directly.
    """

    def __init__(self, source: Iterator[DataT]) -> None:
        self.source = source
        self._buffer: deque[DataT] = deque()
        self._error: Exception | None = None
        self._num_consumed = 0

    def __iter__(self) -> "PrefetchIterator[DataT]":
        return self

    def __next__(self) -> DataT:
        if self._buffer:
            item = self._buffer.popleft()
        elif self._error is not None:
            error, self._error = self._error, None
            raise error
        else:
            item = next(self.source)
        self._num_consumed += 1
        return item

    def prefetch(self, num_items: int | None = None) -> None:
        """Read from the source until `num_items` items are buffered or the source raises.

        `num_items` defaults to the number of items consumed since the previous call, i.e. one
        training step's worth of reads on this rank.
        """
        if num_items is None:
            num_items = self._num_consumed
        self._num_consumed = 0
        while self._error is None and len(self._buffer) < num_items:
            try:
                self._buffer.append(next(self.source))
            except Exception as error:  # noqa: BLE001 - re-raised to the consumer in order.
                self._error = error


def _rerun_iterators(data_iterator: Any) -> list[RerunDataIterator]:
    iterators = data_iterator if isinstance(data_iterator, list) else [data_iterator]
    return [it for it in iterators if isinstance(it, RerunDataIterator)]


def _is_safe_repo_single_iter(source: Any) -> bool:
    """Return True if `source` is a multi-worker iterator over a known-safe repo sampler."""
    return (
        type(source) is _MultiProcessingDataLoaderIter
        and type(getattr(source, "_index_sampler", None)) in _SAFE_REPO_BATCH_SAMPLERS
    )


def _is_safe_repo_cyclic_iter(source: Any) -> bool:
    """Return True if `source` is `training.cyclic_iter` over a known-safe repo `DataLoader`."""
    if not inspect.isgenerator(source) or source.gi_frame is None:
        return False
    training_mod = sys.modules.get("megatron.training.training")
    cyclic_code = getattr(getattr(training_mod, "cyclic_iter", None), "__code__", None)
    if cyclic_code is None or source.gi_code is not cyclic_code:
        return False
    iterable = source.gi_frame.f_locals.get("iterable")
    return (
        type(iterable) is DataLoader
        and iterable.num_workers > 0
        and iterable.generator is not None
        and iterable.generator is not torch.default_generator
        and type(iterable.batch_sampler) in _SAFE_REPO_BATCH_SAMPLERS
        and not hasattr(iterable, "save_state")
    )


def _supports_batch_prefetch(source: Any, *, allow_repo_dataloaders: bool = True) -> bool:
    """Return True only for sources known or declared safe for cross-step read-ahead."""
    if bool(getattr(source, "supports_batch_prefetch", False)):
        return True
    if not allow_repo_dataloaders:
        return False
    return _is_safe_repo_single_iter(source) or _is_safe_repo_cyclic_iter(source)


def enable_batch_prefetch(data_iterator: Any, *, allow_repo_dataloaders: bool = True) -> None:
    """Wrap the source of each training `RerunDataIterator` in a `PrefetchIterator`.

    The wrapper sits below the `RerunDataIterator`, so its replay buffer only holds the batches a
    step consumed. Iterators sharing a source share one wrapper. Sources that checkpoint their own
    position (`save_state`) are left alone. When `allow_repo_dataloaders` is True, multi-worker
    PyTorch `DataLoader`s built with Megatron's deterministic samplers (and a dedicated generator
    for `cyclic_iter`) are wrapped automatically. External or custom iterators are left alone
    unless they explicitly opt in with `supports_batch_prefetch = True`: reading ahead in the
    parent process can otherwise advance checkpointed iterator or parent RNG state past unconsumed
    batches.

    Args:
        data_iterator: The training data iterator, a list of them (one per model chunk), or None.
        allow_repo_dataloaders: Whether to automatically wrap known-safe repository multi-worker
            `DataLoader` iterators without requiring `supports_batch_prefetch = True`. Pass False
            for `dataloader_type="external"`.
    """
    wrapper_of_source: dict[int, PrefetchIterator] = {}
    for rerun_iterator in _rerun_iterators(data_iterator):
        source = rerun_iterator.iterable
        if isinstance(source, PrefetchIterator):
            continue
        if hasattr(source, "save_state"):
            warnings.warn(
                "prefetch_next_step_batches is ignored for a data iterator that saves its own "
                "state (save_state), as reading ahead would checkpoint unconsumed batches.",
                stacklevel=2,
            )
            continue
        if not _supports_batch_prefetch(source, allow_repo_dataloaders=allow_repo_dataloaders):
            warnings.warn(
                "prefetch_next_step_batches is ignored for this data iterator; only known-safe "
                "multi-worker repository DataLoaders (num_workers > 0 with Megatron samplers and "
                "a dedicated generator for cyclic_iter) or external iterators with "
                "supports_batch_prefetch=True are wrapped, to preserve parent RNG determinism.",
                stacklevel=2,
            )
            continue
        if id(source) not in wrapper_of_source:
            wrapper_of_source[id(source)] = PrefetchIterator(source)
        rerun_iterator.iterable = wrapper_of_source[id(source)]


def prefetch_batches(data_iterator: Any) -> None:
    """Read as many batches ahead as the last step consumed, for each wrapped training iterator.

    Iterators that `enable_batch_prefetch` did not wrap are left untouched.
    """
    wrappers = {
        id(it.iterable): it.iterable
        for it in _rerun_iterators(data_iterator)
        if isinstance(it.iterable, PrefetchIterator)
    }
    for wrapper in wrappers.values():
        wrapper.prefetch()
