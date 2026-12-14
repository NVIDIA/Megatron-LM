# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Microbatch-local lookahead for Engram. Keep collectives in decoder order."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import NamedTuple

import torch
from torch import Tensor

from megatron.core.utils import PARAM_READY_CALLBACK_ATTR, ensure_params_ready

from .engram import Engram, EngramLookupResult


@lru_cache
def _lookup_stream(device: torch.device) -> torch.cuda.Stream:
    # One ordered stream per GPU, including layers sharing a symmetric workspace.
    return torch.cuda.Stream(device=device)


@lru_cache
def _worker(device: torch.device) -> ThreadPoolExecutor:
    # One submitter keeps the stage's collectives in layer order.
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"engram-{device.index}")


class PendingLookup(NamedTuple):
    """A differentiable result and the CUDA event protecting its first read."""

    memory: Tensor
    finish: Callable[[Tensor], EngramLookupResult]

    def wait(self) -> EngramLookupResult:
        """Order the consumer after the row exchange without synchronizing the device."""
        return self.finish(self.memory)


def _issue(engram, input_ids, packed_seq_params, stream, grad_enabled):
    with (
        torch.cuda.device(input_ids.device),
        torch.cuda.stream(stream),
        torch.set_grad_enabled(grad_enabled),
    ):
        input_ids.record_stream(stream)
        for name in ("cu_seqlens_q", "cu_seqlens_q_padded"):
            lengths = getattr(packed_seq_params, name, None)
            if lengths is not None and lengths.is_cuda:
                lengths.record_stream(stream)
        memory, valid, bounds = engram.lookup(input_ids, packed_seq_params)
        ready = stream.record_event()

    # Do not capture the original memory graph. A checkpoint supplies its
    # detached tensor on replay and returns its gradient to the same lookup.
    def finish(rows):
        consumer = torch.cuda.current_stream(rows.device)
        consumer.wait_event(ready)
        result = EngramLookupResult(rows, valid, bounds)
        for tensor in result:
            if tensor is not None and tensor.is_cuda:
                tensor.record_stream(consumer)
        return result

    return PendingLookup(memory, finish)


def _prepare_stream(memories, input_ids):
    """Publish the tables and order the side stream on the input producer's thread."""
    if not input_ids.is_cuda or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Engram lookup overlap requires eager CUDA execution.")
    for memory in memories:
        cfg = memory.engram_config
        if cfg.communication_backend == "symmetric" and cfg.table_storage == "mxfp8":
            raise ValueError("Engram lookup overlap does not support symmetric MXFP8 tables.")
        # A table read can precede its module's DDP parameter all-gather hook.
        ensure_params_ready([table.weight for table in memory.embedding.tables])
    stream = _lookup_stream(input_ids.device)
    stream.wait_stream(torch.cuda.current_stream(input_ids.device))
    return stream


def prefetch_lookup(engram: Engram, input_ids: Tensor, packed_seq_params=None) -> PendingLookup:
    """Enqueue an eager lookup on a side stream. Wait only when fusion needs it.

    Every owner must issue the same calls in the same order. Native autograd owns
    the reverse exchanges. Dynamic counts can still synchronize the issuing host.
    """
    stream = _prepare_stream((engram,), input_ids)
    return _issue(engram, input_ids, packed_seq_params, stream, torch.is_grad_enabled())


def lookahead(stack, input_ids, packed_seq_params):
    """Schedule one microbatch's lookups in layer order before dense compute starts."""
    config = stack.config
    indices = stack._engram_lookahead
    memories = [getattr(stack.layers[i], "inner_layer", stack.layers[i]).engram for i in indices]
    # Only launch from a worker if the stack itself issues no competing collectives.
    background = (
        not stack._has_custom_layers
        and not config.num_moe_experts
        and config.tensor_model_parallel_size == 1
        and config.context_parallel_size == 1
        and config.pipeline_model_parallel_size == 1
        and not any(
            hasattr(t.weight, PARAM_READY_CALLBACK_ATTR)
            for memory in memories
            for t in memory.embedding.tables
        )
    )
    if not background:
        return _in_order(indices, memories, input_ids, packed_seq_params)

    stream = _prepare_stream(memories, input_ids)

    def issue_batch(grad_enabled: bool) -> dict[int, PendingLookup]:
        return {
            i: _issue(memory, input_ids, packed_seq_params, stream, grad_enabled)
            for i, memory in zip(indices, memories)
        }

    batch = _worker(input_ids.device).submit(issue_batch, torch.is_grad_enabled())
    if len(indices) == 1:
        return (batch.result().pop(i) if i == indices[0] else None for i in range(indices[0] + 1))

    # Avoid competing with the decoder for host dispatch across multiple lookups.
    # Each layer still waits for its own CUDA event at fusion.
    pending = batch.result()
    return (pending.pop(i, None) for i in range(indices[-1] + 1))


def _in_order(indices, memories, input_ids, packed_seq_params):
    """Keep collective launches on the main thread for TP, CP, MoE and param gathering."""
    start = 0
    for index, memory in zip(indices, memories):
        pending = prefetch_lookup(memory, input_ids, packed_seq_params)
        for _ in range(start, index):
            yield None
        yield pending
        start = index + 1
