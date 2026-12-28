# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Read the next training step's batches while the current step finishes."""

import inspect
import warnings
from collections import deque
from typing import Any, Iterator, TypeVar

from torch.utils.data import DataLoader
from torch.utils.data.dataloader import _SingleProcessDataLoaderIter

from megatron.core.rerun_state_machine import RerunDataIterator

DataT = TypeVar("DataT")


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


def _is_in_process_dataloader(source: Any, _seen: set[int] | None = None) -> bool:
    """Return True if `source` reads a PyTorch `DataLoader` with `num_workers == 0`."""
    if isinstance(source, _SingleProcessDataLoaderIter):
        return True
    if isinstance(source, DataLoader):
        return source.num_workers == 0
    if inspect.isgenerator(source) and source.gi_frame is not None:
        seen = set() if _seen is None else _seen
        if id(source) in seen:
            return False
        seen.add(id(source))
        return any(
            _is_in_process_dataloader(local, seen) for local in source.gi_frame.f_locals.values()
        )
    return False


def enable_batch_prefetch(data_iterator: Any) -> None:
    """Wrap the source of each training `RerunDataIterator` in a `PrefetchIterator`.

    The wrapper sits below the `RerunDataIterator`, so its replay buffer only holds the batches a
    step consumed. Iterators sharing a source share one wrapper. Sources that checkpoint their own
    position (`save_state`) or run a `DataLoader` in-process (`num_workers == 0`) are left alone:
    reading ahead would advance checkpointed iterator or process RNG state past unconsumed batches.

    Args:
        data_iterator: The training data iterator, a list of them (one per model chunk), or None.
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
        if _is_in_process_dataloader(source):
            warnings.warn(
                "prefetch_next_step_batches is ignored for a DataLoader with num_workers=0, as "
                "reading ahead in-process would advance saved RNG state past unconsumed batches.",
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
