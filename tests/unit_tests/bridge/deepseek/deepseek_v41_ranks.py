# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Threads that play the ranks of a context-parallel group, for DeepSeek-V4.1 CPU tests."""

import queue
import threading
from collections.abc import Callable
from typing import Any

import torch

_TIMEOUT = 120.0
_POLL = 0.05


class _Hub:
    def __init__(self, size: int) -> None:
        self.size = size
        self.mail = {
            (sender, sender + step): queue.Queue()
            for sender in range(size)
            for step in (-1, 1)
            if 0 <= sender + step < size
        }
        self.posted = threading.Barrier(size)
        self.collected = threading.Barrier(size)
        self.slots: list[Any] = [None] * size
        self.failed = threading.Event()


class ThreadLink:
    """In-process stand-in for ``layout.ContextParallelLink``: same calls, same pairing rules."""

    def __init__(self, hub: _Hub, rank: int) -> None:
        self._hub = hub
        self.size, self.rank = hub.size, rank

    def shift(self, payload: torch.Tensor, towards_end: bool) -> torch.Tensor:
        """Pass ``payload`` to the next (or previous) rank; return the other neighbor's."""
        step = 1 if towards_end else -1
        if 0 <= self.rank + step < self.size:
            self._hub.mail[(self.rank, self.rank + step)].put(payload.detach().clone())
        if not 0 <= self.rank - step < self.size:
            return torch.zeros_like(payload)
        waited = 0.0
        while True:
            try:
                received = self._hub.mail[(self.rank - step, self.rank)].get(timeout=_POLL)
                break
            except queue.Empty:
                waited += _POLL
                if self._hub.failed.is_set() or waited > _TIMEOUT:
                    raise RuntimeError("A simulated rank stopped before its neighbor.") from None
        assert received.shape == payload.shape and received.dtype == payload.dtype
        return received

    def _everyone(self, tensor: torch.Tensor) -> torch.Tensor:
        """``[size, ...]``: the tensors that all ranks pass to the same call, in rank order."""
        self._hub.slots[self.rank] = tensor.detach().clone()
        self._hub.posted.wait(_TIMEOUT)
        everyone = torch.stack(self._hub.slots)
        self._hub.collected.wait(_TIMEOUT)
        return everyone

    def sum(self, tensor: torch.Tensor) -> torch.Tensor:
        """Elementwise sum of every rank's ``tensor``."""
        return self._everyone(tensor).sum(dim=0)

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """``[size, ...]``: every rank's ``tensor``, in rank order."""
        return self._everyone(tensor)

    def sum_of_own(self, tensor: torch.Tensor) -> torch.Tensor:
        """The sum over the ranks of the entry of their ``[size, ...]`` tensors for this rank."""
        return self._everyone(tensor)[:, self.rank].sum(dim=0)


def links(size: int) -> list[ThreadLink | None]:
    """One link per rank of a group of ``size``; None for a group of one."""
    if size == 1:
        return [None]
    hub = _Hub(size)
    return [ThreadLink(hub, rank) for rank in range(size)]


def run_ranks(rank_links: list[ThreadLink | None], work: Callable[[int], Any]) -> list[Any]:
    """Call ``work(rank)`` for every rank at once and return the results in rank order."""
    size = len(rank_links)
    if size == 1:
        return [work(0)]
    hub = rank_links[0]._hub
    results: list[Any] = [None] * size
    errors: list[BaseException] = []

    def run(rank: int) -> None:
        try:
            results[rank] = work(rank)
        except BaseException as error:  # noqa: BLE001 - reported to the test below
            errors.append(error)
            hub.failed.set()
            hub.posted.abort()
            hub.collected.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        # The first failure is the cause; the others are ranks that lost their partner.
        raise next(
            (e for e in errors if not isinstance(e, (threading.BrokenBarrierError, RuntimeError))),
            errors[0],
        )
    return results
