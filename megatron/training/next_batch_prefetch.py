# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Prefetch of the next training step's batch while the full-iteration CUDA graph replays.

With ``--cuda-graph-impl full_iteration`` one CUDA graph runs everything from the first
microbatch to the gradient reduction. Its launch returns to the host while the GPU still has
seconds of the replay to run (about 3 s of a 14 s step on the 64K DeepSeek-V4.1 proxy), and the
host then only waits for it. The next step's batch is otherwise built only after the eager
optimizer step, while the GPU idles: one ``next()`` per microbatch on the data loader (whose
workers have at most ``prefetch_factor * num_workers`` microbatches ready), the packing schedule
with its gathers, all-to-alls and host synchronizations, and the copies into the graph's static
inputs.

``MCORE_FULL_CG_PREFETCH_BATCH=1`` moves that work under the replay:

* Right after the training graph launch (or an eager warmup step) returns, the next step's
  microbatches are read from the data iterator, in order. The next step takes them from this
  queue instead of the data loader, and records them in the ``RerunDataIterator`` replay buffer
  as its own reads would, so reruns and the rerun checkpoint state see the same microbatches.
  The data loader's errors, including the end of the data, are raised where the step reads the
  microbatch that hit them. Nothing is prefetched when the data loader's own state is saved with
  the checkpoints (``dataloader_save``): that state would count the prefetched microbatches as
  read, and a run resumed from it would skip them. (Megatron's own resume is not affected: its
  sampler restarts from the consumed samples.)
* With the sequence-packing scheduler, data-parallel size 1 and no tensor or pipeline
  parallelism, every rank of the DPxCP group loads the whole global batch, so scheduling and
  packing need no collective (``schedule_global_batch_locally``). They then run right away as
  well, on the host, and the packed microbatches are copied to the device on a side stream:
  no kernel runs next to the graph and nothing waits for it. The next step makes the current
  stream wait for those copies and copies the packed microbatches into the static inputs. If
  packing ahead fails on a rank (for example out of memory in a pinned or device copy), the run
  stops with an error: that rank cannot pack the batch in its step instead, because the ranks
  that packed ahead would not join the collectives of ``wrap_data_iterator``.

Results are bit-identical: the same microbatches in the same order, scheduled and packed by the
same functions (packing on the host: copies and integer prefix sums). Costs one step's
microbatches in pinned host memory for one more step and, when packing ahead, one step's packed
microbatches in pinned host memory and on the device until the next graph launch.
"""

import collections
import copy
import logging

import torch

from megatron.core import parallel_state
from megatron.core.datasets.data_schedule import schedule_global_batch_locally
from megatron.core.env_flags import env_flag
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.rerun_state_machine import RerunDataIterator, RerunMode, get_rerun_state_machine

logger = logging.getLogger(__name__)

FULL_CG_PREFETCH_BATCH = env_flag("MCORE_FULL_CG_PREFETCH_BATCH", False)


class _PackedAhead:
    """A global batch scheduled and packed on the side stream before its step."""

    __slots__ = ("num_microbatches", "ready", "result")

    def __init__(self, num_microbatches, ready, result):
        self.num_microbatches = num_microbatches
        self.ready = ready
        self.result = result


class _QueueThenIterator:
    """Yields the prefetched microbatches, then reads on from the data iterator."""

    def __init__(self, prefetcher, data_iterator):
        self._prefetcher = prefetcher
        self._data_iterator = data_iterator

    def __iter__(self):
        return self

    def __next__(self):
        return self._prefetcher._next_microbatch(self._data_iterator)


def _can_pack_locally(config):
    """Whether this rank can schedule and pack a global batch without collectives."""
    return (
        getattr(config, "sequence_packing_scheduler", None) is not None
        and getattr(config, "virtual_pipeline_model_parallel_size", None) is None
        and parallel_state.get_data_parallel_world_size() == 1
        and parallel_state.get_tensor_model_parallel_world_size() == 1
        and parallel_state.get_pipeline_model_parallel_world_size() == 1
    )


class NextBatchPrefetcher:
    """Reads, and where no collective is needed packs, the next training step's microbatches."""

    def __init__(self):
        self._stream = None
        self._reset()

    def _reset(self):
        self._source = None
        self._queue = collections.deque()
        self._error = None
        self._packed = None

    def pending(self) -> bool:
        """Whether microbatches (or a data-iterator error) are waiting for a step."""
        return bool(self._queue) or self._error is not None or self._packed is not None

    def prefetch(self, data_iterator, num_microbatches, config):
        """Read the next step's ``num_microbatches`` microbatches from ``data_iterator``.

        Called while the GPU runs the current step's graph. Does nothing while earlier
        prefetched microbatches still wait for a step (the microbatch count changed) or while the
        iterator replays a rerun.
        """
        if self.pending():
            return
        if isinstance(data_iterator, RerunDataIterator):
            if data_iterator.replaying:
                return
            # Read past the replay buffer; _next_microbatch records the reads in the step that
            # takes them, as RerunDataIterator.__next__ would.
            source = data_iterator.iterable
        else:
            source = data_iterator
        self._source = data_iterator
        torch.cuda.nvtx.range_push("prefetch_next_batch")
        try:
            for _ in range(num_microbatches):
                try:
                    self._queue.append(next(source))
                except Exception as error:  # pylint: disable=broad-except
                    # Includes StopIteration. Raised again when the step reads this microbatch.
                    self._error = error
                    break
            if self._error is None and _can_pack_locally(config):
                self._pack(config, num_microbatches)
        finally:
            torch.cuda.nvtx.range_pop()

    def _pack(self, config, num_microbatches):
        """Schedule and pack the queued global batch; copy it to the device on the side stream."""
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        try:
            # Host work, then non-blocking copies to the device on the side stream, which does
            # not wait for the graph on the current stream; take() makes the step wait for them.
            with torch.cuda.stream(self._stream):
                result = schedule_global_batch_locally(
                    list(self._queue),
                    config,
                    parallel_state.get_data_parallel_group(with_context_parallel=True),
                    torch.cuda.current_device(),
                )
                ready = torch.cuda.Event()
                ready.record(self._stream)
        except Exception as error:  # pylint: disable=broad-except
            # No fallback to packing the batch in its step: the ranks that packed ahead skip
            # wrap_data_iterator, so this rank would run its collectives alone (a hang or
            # mismatched collectives).
            raise RuntimeError(
                "MCORE_FULL_CG_PREFETCH_BATCH: cannot schedule and pack the next global batch "
                f"ahead on this rank ({error}); unset MCORE_FULL_CG_PREFETCH_BATCH to pack it in "
                "its step"
            ) from error
        self._packed = _PackedAhead(num_microbatches, ready, result)

    def take(self, data_iterator, num_microbatches):
        """Return what a step reads its microbatches through.

        Returns ``(iterator, packed)``: the iterator yields the prefetched microbatches and then
        reads on from ``data_iterator``; ``packed`` is ``None``, or, when the step's global batch
        was packed ahead, the ``wrap_data_iterator`` result for it (its microbatches are then
        already read from the iterator).
        """
        if not self.pending():
            return data_iterator, None
        if data_iterator is not self._source:
            logger.warning(
                "MCORE_FULL_CG_PREFETCH_BATCH: the data iterator changed; dropping %d "
                "microbatches prefetched from the previous one",
                len(self._queue),
            )
            self._reset()
            return data_iterator, None
        if isinstance(data_iterator, RerunDataIterator) and data_iterator.replaying:
            return data_iterator, None
        reader = _QueueThenIterator(self, data_iterator)
        packed, self._packed = self._packed, None
        if (
            packed is None
            or packed.num_microbatches != num_microbatches
            or len(self._queue) < num_microbatches
        ):
            return reader, None
        for _ in range(num_microbatches):
            next(reader)
        stream = torch.cuda.current_stream()
        stream.wait_event(packed.ready)
        new_samples, num_micro_batches, seqlen_sum, seqlen_squared_sum = packed.result
        for sample in new_samples:
            for value in sample.values():
                if isinstance(value, torch.Tensor) and value.is_cuda:
                    value.record_stream(stream)
        return data_iterator, (
            RerunDataIterator(iter(new_samples)),
            num_micro_batches,
            seqlen_sum,
            seqlen_squared_sum,
        )

    def _next_microbatch(self, data_iterator):
        if self._queue:
            microbatch = self._queue.popleft()
            if (
                isinstance(data_iterator, RerunDataIterator)
                and get_rerun_state_machine().get_mode() != RerunMode.DISABLED
            ):
                data_iterator.saved_microbatches.append(copy.copy(microbatch))
            return microbatch
        if self._error is not None:
            error, self._error = self._error, None
            raise error
        return next(data_iterator)


_PREFETCHER = None


def get_next_batch_prefetcher(args, forward_backward_func, data_iterator):
    """The prefetcher for a training step, or ``None``.

    ``None`` unless MCORE_FULL_CG_PREFETCH_BATCH is on, the step runs the full-iteration CUDA
    graph wrapper on one data iterator (no virtual pipeline), every step reads the same number
    of microbatches from it in order (no batch-size ramp-up or schedule, hybrid context
    parallelism, skipped iterations or RL steps), and no data-loader state is saved with the
    checkpoints (``dataloader_save``: that state would count the prefetched microbatches as
    read, so a run resumed from it would skip them).
    """
    global _PREFETCHER
    if not FULL_CG_PREFETCH_BATCH:
        return None
    if not isinstance(forward_backward_func, FullCudaGraphWrapper):
        return None
    if data_iterator is None or isinstance(data_iterator, list):
        return None
    if (
        getattr(args, "rampup_batch_size", None) is not None
        or getattr(args, "step_batch_size_schedule", None) is not None
        or getattr(args, "hybrid_context_parallel", False)
        or getattr(args, "iterations_to_skip", None)
        or getattr(args, "perform_rl_step", False)
        or getattr(args, "dataloader_save", None)
    ):
        return None
    if _PREFETCHER is None:
        _PREFETCHER = NextBatchPrefetcher()
    return _PREFETCHER


def reset_next_batch_prefetcher():
    """Drop the prefetcher and anything it holds (tests, or a new data iterator)."""
    global _PREFETCHER
    _PREFETCHER = None
