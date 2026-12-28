# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Full iteration CUDA graph for training."""

import gc
import logging
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from typing import Optional

import torch

from megatron.core.parallel_state import TeardownStage, register_model_parallel_teardown
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.tensor_parallel.gtp_symmetric_memory import symmetric_wgrad_pool
from megatron.core.tensor_parallel.random import (
    cudagraph_needs_generator_registration,
    get_all_rng_states,
    prime_cuda_rng_states_for_graph_capture,
)
from megatron.core.transformer.cuda_graphs import (
    capture_constants,
    no_gc_during_capture,
    release_capture_constants,
)
from megatron.core.transformer.experimental_attention_variant import dsa_logging

logger = logging.getLogger(__name__)

# Process-wide handle so full-iter and optimizer graph captures share one pool and one
# non-default stream (per-stream alloc segments can inflate memory_reserved; see
# tools/debug_cuda_graph_pool_memory*.py).
_shared_graph_pool = None
_shared_capture_stream = None


def get_shared_capture_stream():
    """Return one `torch.cuda.Stream` for all full-iter and optimizer graph captures.

    Call after the target CUDA device is selected.
    """
    global _shared_capture_stream
    if _shared_capture_stream is None:
        _shared_capture_stream = torch.cuda.Stream()
    return _shared_capture_stream


@contextmanager
def capture_te_graphs_on_shared_stream():
    """Run Transformer Engine's graph captures inside this context on the shared capture stream.

    ``torch.cuda.graph`` (and therefore TE's ``make_graphed_callables``, which does not take a
    stream) captures on its class-level ``default_capture_stream``. The caching allocator keys a
    pool's free blocks by the stream that allocated them, so for the chunk-wise graphs to share
    one pool with the optimizer-step graph (``get_shared_graph_pool``) both captures have to run
    on the same stream. The context points torch's default capture stream at the shared stream
    and puts the previous one back on exit, so captures of other graphs in the process (and the
    full-iteration path, which passes the stream explicitly) are unaffected.
    """
    graph_cls = torch.cuda.graphs.graph
    previous_stream = graph_cls.default_capture_stream
    graph_cls.default_capture_stream = get_shared_capture_stream()
    try:
        yield
    finally:
        graph_cls.default_capture_stream = previous_stream


def get_shared_graph_pool():
    """Return a process-wide handle so all call sites share one graph memory pool.

    `torch.cuda.graph_pool_handle()` returns a new pool each time; this lazy singleton
    ensures e.g. full-iteration and optimizer captures reuse the same pool.
    """
    global _shared_graph_pool
    if _shared_graph_pool is None:
        _shared_graph_pool = torch.cuda.graph_pool_handle()
    return _shared_graph_pool


def release_shared_graph_pool():
    """Forget the shared pool handle once the graphs captured into it are destroyed.

    A destroyed graph releases its pool on both the device allocator and the pinned-host
    allocator (``CUDAGraph::reset``), but PyTorch keeps a pool whose ``use_count`` dropped to
    zero registered under its id until an ``empty_cache`` of that allocator finds every block
    of the pool free; a new capture into the same id then fails the allocator's
    ``use_count > 0`` assert (``CachingHostAllocator.h`` for the host side). The pinned-host
    pool is not reclaimable in practice: the fine-grained offload capture allocates its host
    buffers inside the graphs (``_block_capture_host_buffers``), their blocks stay registered
    even after the manager is reset and ``torch._C._host_emptyCache()`` ran, and nothing in
    training empties the host cache anyway. So a capture round that follows a deletion gets a
    fresh handle, as ``delete_cuda_graphs`` does for ``CudaGraphManager.global_mempool``.
    Graphs still alive in the old pool (e.g. an optimizer-step graph) keep it by their own
    count.
    """
    global _shared_graph_pool
    _shared_graph_pool = None


def get_graph_pool(use_single_mempool):
    """Return graph pool handle for full-iter/optimizer graph capture.

    When `use_single_mempool` is True, train/eval and optimizer captures reuse one
    process-wide pool. Otherwise, each capture call gets a new pool handle.
    """
    if use_single_mempool:
        return get_shared_graph_pool()
    return torch.cuda.graph_pool_handle()


class FullIterationGradCopy:
    """Reuse forward/backward graph scratch for later optimizer-gradient conversion.

    Replay must stay ordered: forward/backward, gradient conversion, then the
    eager optimizer update. Retained gradient handles are rebound after zero_grad;
    their values may be overwritten by the next forward/backward replay.
    """

    def __init__(self) -> None:
        self.graph = None
        self.forward_backward_graph = None
        self.outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.source_signature = None

    @torch.no_grad()
    def copy(
        self,
        copy_fn: Callable[[], None],
        group_pairs: Iterable[tuple[Sequence[torch.Tensor], Sequence[torch.Tensor]]],
        source_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        """Replay ``copy_fn`` as a CUDA graph in the training graph's pool and warmup stream.

        Args:
            copy_fn: The optimizer's ordinary gradient-conversion operation.
            group_pairs: Matching (model parameter group, optimizer parameter group)
                sequences, as the optimizers already keep them.
            source_fn: Maps a model parameter to the gradient storage ``copy_fn`` reads;
                defaults to its ``main_grad``. The distributed optimizer reads a shard of it.
        """
        source_fn = source_fn or (lambda model_param: model_param.main_grad)
        pairs = [
            (source_fn(model_param), main_param)
            for model_group, main_group in group_pairs
            for model_param, main_param in zip(model_group, main_group)
        ]
        for source, main_param in pairs:
            assert source.numel() == main_param.numel()
        if not pairs:
            copy_fn()
            return
        assert not torch.cuda.is_current_stream_capturing()
        fb_graph = FullCudaGraphWrapper.cuda_graph.get("training")
        if self.forward_backward_graph is not fb_graph:
            # reset_cuda_graph() can discard the training graph without rebuilding
            # the optimizer. Conversion state belongs to that graph's pool and must
            # be rebuilt if training is warmed up or captured again.
            self.graph = None
            self.outputs = []
            self.source_signature = None
            self.forward_backward_graph = fb_graph
        stream = get_shared_capture_stream()
        if fb_graph is None:
            caller = torch.cuda.current_stream()
            stream.wait_stream(caller)
            with torch.cuda.stream(stream):
                copy_fn()
            caller.wait_stream(stream)
            # Adam reads on caller after conversion allocated on the F/B stream.
            for _, main_param in pairs:
                main_param.grad.record_stream(caller)
            return

        signature = [
            (
                source.data_ptr(),
                tuple(source.shape),
                source.stride(),
                source.dtype,
                source.device,
                id(main_param),
            )
            for source, main_param in pairs
        ]
        if self.graph is None:
            graph = torch.cuda.CUDAGraph()
            with (
                no_gc_during_capture(),
                torch.cuda.graph(
                    graph, pool=fb_graph.pool(), stream=stream, capture_error_mode="thread_local"
                ),
            ):
                copy_fn()
            self.outputs = [(main_param, main_param.grad) for _, main_param in pairs]
            self.source_signature = signature
            self.graph = graph
        if signature != self.source_signature:
            raise RuntimeError("Full-CG optimizer gradient storage changed after capture")
        for main_param, grad in self.outputs:
            main_param.grad = grad
        self.graph.replay()


# The below functions traverse through nested data structures (tuples, lists, dicts)
# present in src and creates a deep copy where all PyTorch tensors are cloned,
# detached from the computation graph, and moved to CUDA device. Non-tensor objects
# are returned as-is.


def copy_tensors_in_struct(src):
    """Copy src to new tensors."""
    if isinstance(src, tuple):
        return tuple(copy_tensors_in_struct(i) for i in src)
    elif isinstance(src, list):
        return list(copy_tensors_in_struct(i) for i in src)
    elif isinstance(src, dict):
        return {k: copy_tensors_in_struct(src[k]) for k in src}
    elif isinstance(src, torch.Tensor):
        return src.clone().detach().cuda()
    else:
        return src


def clone_tensors_in_struct(tgt, src):
    """Copy src to pre-existing tensors in tgt."""
    if isinstance(src, tuple):
        if not isinstance(tgt, tuple) or len(tgt) != len(src):
            return copy_tensors_in_struct(src)
        return tuple(clone_tensors_in_struct(t, s) for t, s in zip(tgt, src))
    elif isinstance(src, list):
        if not isinstance(tgt, list) or len(tgt) != len(src):
            return copy_tensors_in_struct(src)
        for i in range(len(src)):
            if isinstance(src[i], (tuple, list, dict, torch.Tensor)):
                tgt[i] = clone_tensors_in_struct(tgt[i], src[i])
            else:
                tgt[i] = src[i]
        return tgt
    elif isinstance(src, dict):
        if not isinstance(tgt, dict):
            return copy_tensors_in_struct(src)
        for k in src:
            if isinstance(src[k], (tuple, list, dict, torch.Tensor)):
                clone_tensors_in_struct(tgt[k], src[k])
            else:
                tgt[k] = src[k]
    elif isinstance(src, torch.Tensor):
        tgt.copy_(src, non_blocking=True)
    else:
        raise Exception(f"Expect top-level as container type but got: {type(src)}")


# Class to copy dataloader output to static CUDA tensors for CUDA graph input. This
# maintains separate static buffers for training and validation CUDA graphs.
class StaticBufferLoader:
    """Load data to static buffers."""

    static_buffers: dict = {'training': [], 'validation': []}

    def __init__(self):
        self.stream = torch.cuda.Stream()

    def __call__(self, inputs, stage, microbatch):
        assert stage in ['training', 'validation']
        assert microbatch <= len(StaticBufferLoader.static_buffers[stage])
        if isinstance(inputs, tuple) and isinstance(inputs[0], dict):
            inputs = inputs[0]

        assert isinstance(inputs, dict)
        if microbatch == len(StaticBufferLoader.static_buffers[stage]):
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                StaticBufferLoader.static_buffers[stage].append(copy_tensors_in_struct(inputs))
        else:

            for k in inputs.keys():
                if k not in StaticBufferLoader.static_buffers[stage][microbatch]:
                    if isinstance(inputs[k], torch.Tensor):
                        StaticBufferLoader.static_buffers[stage][microbatch][k] = torch.empty_like(
                            inputs[k], device="cuda"
                        )
                    else:
                        StaticBufferLoader.static_buffers[stage][microbatch][k] = inputs[k]

            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                clone_tensors_in_struct(
                    StaticBufferLoader.static_buffers[stage][microbatch], inputs
                )
        torch.cuda.current_stream().wait_stream(self.stream)
        # Pipeline batch preparation replaces fields that a stage does not consume
        # with None. Keep that per-call mutation out of the cache: CUDA graph replay
        # must continue updating the original tensor allocations on every iteration.
        return StaticBufferLoader.static_buffers[stage][microbatch].copy()


class FullCudaGraphWrapper:
    """Wrapper class to enable FullIterationCUDAgraph."""

    curr_iteration = {'training': 0, 'validation': 0}
    cuda_graph = {'training': None, 'validation': None}
    result = {'training': None, 'validation': None}

    def __init__(self, forward_backward_func, cuda_graph_warmup_steps=1, use_single_mempool=False):
        self.forward_backward_func = forward_backward_func
        self.static_loader = StaticBufferLoader()
        self.cuda_graph_warmup_steps = cuda_graph_warmup_steps
        self.use_single_mempool = use_single_mempool

    def data_read(self, data_iterator, model, training, num_microbatches):
        """Read all microbatch inputs from Dataloader and copy to static buffers."""
        if not isinstance(model, list) or len(model) == 1:
            assert not isinstance(data_iterator, list) or len(data_iterator) == 1
            iterator0 = data_iterator if not isinstance(data_iterator, list) else data_iterator[0]
            data_list = []
            if iterator0 is not None:
                for b in range(num_microbatches):
                    data_list.append(
                        self.static_loader(
                            next(iterator0), 'training' if training else 'validation', b
                        )
                    )
                data_list = [iter(data_list)]
            else:
                data_list.append(None)
        else:
            assert isinstance(data_iterator, list) and len(data_iterator) == len(model)
            data_list = []
            for i in range(len(model)):
                if data_iterator[i] is not None:
                    data_list_i = []
                    for b in range(num_microbatches):
                        data_list_i.append(
                            self.static_loader(
                                next(data_iterator[i]), 'training' if training else 'validation', b
                            )
                        )
                    data_list.append(iter(data_list_i))
                else:
                    data_list.append(None)
        return data_list

    def __call__(self, *args, **kwargs):
        assert len(args) == 0, 'forward_backward_func does not accept positional args'
        assert all(
            [
                kwarg in kwargs
                for kwarg in [
                    'model',
                    'data_iterator',
                    'num_microbatches',
                    'seq_length',
                    'forward_only',
                ]
            ]
        )
        model = kwargs['model']
        num_microbatches = kwargs['num_microbatches']

        training = not kwargs['forward_only']
        data_iterator = kwargs['data_iterator']
        data_list = self.data_read(data_iterator, model, training, num_microbatches)
        kwargs['data_iterator'] = data_list

        training_str = 'training' if training else 'validation'
        curr_iteration = self.curr_iter(training_str)
        if curr_iteration == self.cuda_graph_warmup_steps:
            captures_dsa_metric_writes = dsa_logging.get_dsa_metric_tracker_size(model) > 0
            if (
                captures_dsa_metric_writes
                and dsa_logging.DSAIndexerLossLoggingHelper.tracker.get("agreed_size") is None
            ):
                raise RuntimeError(
                    "DSA metric tracker must be initialized before CUDA Graph capture."
                )
            logger.info(f'Capture CUDA graph for {training_str}!!!')
            if hasattr(torch.autograd.graph, 'set_override_stale_capture_stream'):
                torch.autograd.graph.set_override_stale_capture_stream(True)
            else:
                logger.warning(
                    'torch.autograd.graph.set_override_stale_capture_stream is not '
                    'available in this PyTorch version; CUDA graph capture may fail '
                    'if autograd nodes hold stale references to non-capturing streams. '
                    'Upgrade to a PyTorch build that includes pytorch/pytorch#180090.'
                )
            torch.distributed.barrier()
            # Release cached blocks reserved during the eager warmup iterations
            # before the capture allocates its private pool: the two pools
            # coexist for the lifetime of the graph, and warmup fragmentation
            # (reserved-but-unallocated blocks) otherwise counts against the
            # capture's headroom.
            gc.collect()
            torch.cuda.empty_cache()
            assert FullCudaGraphWrapper.cuda_graph[training_str] is None
            FullCudaGraphWrapper.cuda_graph[training_str] = torch.cuda.CUDAGraph()
            if cudagraph_needs_generator_registration():
                for _, state in get_all_rng_states().items():
                    FullCudaGraphWrapper.cuda_graph[training_str].register_generator_state(state)
            torch.cuda.synchronize()
            capture_stream = get_shared_capture_stream()
            symmetric_wgrad_pool.reset_completed_reuse_events()
            rerun_state_machine = get_rerun_state_machine()
            with (
                no_gc_during_capture(),
                capture_constants(FullCudaGraphWrapper.cuda_graph[training_str]),
                torch.cuda.graph(
                    FullCudaGraphWrapper.cuda_graph[training_str],
                    stream=capture_stream,
                    pool=get_graph_pool(self.use_single_mempool),
                    capture_error_mode="thread_local",
                ),
                rerun_state_machine.capture_deferred_validations(training_str),
            ):
                # Must precede all other captured work; see the helper's docstring.
                prime_cuda_rng_states_for_graph_capture()
                FullCudaGraphWrapper.result[training_str] = self.forward_backward_func(
                    *args, **kwargs
                )
            torch.cuda.synchronize()
            torch.distributed.barrier()
            logger.info(f'CUDA graph capture done for {training_str}!!!')
        if FullCudaGraphWrapper.cuda_graph[training_str] is None:
            # Keep autograd nodes retained during warmup on the eventual capture stream.
            # Leaves receiving None gradients can bypass PyTorch's stale-stream override.
            caller_stream = torch.cuda.current_stream()
            warmup_stream = get_shared_capture_stream()
            warmup_stream.wait_stream(caller_stream)
            with torch.cuda.stream(warmup_stream):
                FullCudaGraphWrapper.result[training_str] = self.forward_backward_func(
                    *args, **kwargs
                )
            caller_stream.wait_stream(warmup_stream)
        else:
            FullCudaGraphWrapper.cuda_graph[training_str].replay()
        self.next_iter(training_str)
        # Validate before returning to the training loop's rerun/update decision.
        get_rerun_state_machine().run_deferred_validations(training_str)
        return FullCudaGraphWrapper.result[training_str]

    def curr_iter(self, stage):
        """Return current training/validation iteration."""
        return FullCudaGraphWrapper.curr_iteration[stage]

    def next_iter(self, stage):
        """Increment current training/validation iteration."""
        FullCudaGraphWrapper.curr_iteration[stage] += 1

    @classmethod
    def reset_cuda_graph(cls, stage=None):
        """Reset CUDA graph."""
        captured = any(graph is not None for graph in cls.cuda_graph.values())
        if captured:
            torch.cuda.synchronize()
        for graph_stage, graph in cls.cuda_graph.items():
            if stage is not None and graph_stage != stage:
                continue
            if graph is not None:
                # FullIterationGradCopy can still hold the training graph after reset.
                graph.reset()
                release_capture_constants(graph)
                cls.cuda_graph[graph_stage] = None
            cls.result[graph_stage] = None
            cls.curr_iteration[graph_stage] = 0
            get_rerun_state_machine().clear_deferred_validations(graph_stage)
        if captured:
            symmetric_wgrad_pool.reset_completed_reuse_events()
            gc.collect()


def _release_full_cuda_graphs() -> None:
    """Release the full-iteration graphs, which keep their captured communicators alive.

    The next model-parallel lifetime warms up and captures again. Deferred validations
    are recorded only while a graph is captured, so without a graph this resets the
    iteration state directly: reset_cuda_graph() would initialize the rerun state machine
    implicitly, and a later explicit initialization would then fail.
    """
    if any(graph is not None for graph in FullCudaGraphWrapper.cuda_graph.values()):
        FullCudaGraphWrapper.reset_cuda_graph()
        return
    for stage in FullCudaGraphWrapper.cuda_graph:
        FullCudaGraphWrapper.result[stage] = None
        FullCudaGraphWrapper.curr_iteration[stage] = 0


register_model_parallel_teardown(TeardownStage.RELEASE_CUDA_GRAPHS, _release_full_cuda_graphs)
