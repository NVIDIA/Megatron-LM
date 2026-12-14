# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Full iteration CUDA graph for training."""

import gc
import logging
from collections.abc import Callable, Iterable, Sequence
from typing import Optional

import torch

from megatron.core.full_cuda_graph_persist import get_persistence, named_generator_states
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


def get_shared_graph_pool():
    """Return a process-wide handle so all call sites share one graph memory pool.

    `torch.cuda.graph_pool_handle()` returns a new pool each time; this lazy singleton
    ensures e.g. full-iteration and optimizer captures reuse the same pool.
    """
    global _shared_graph_pool
    if _shared_graph_pool is None:
        _shared_graph_pool = torch.cuda.graph_pool_handle()
    return _shared_graph_pool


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
            # With graph persistence the conversion gets a pool of its own: a LOADed training
            # graph has no PyTorch pool (LOAD maps its memory outside the allocator), and a
            # SAVEd one's pool is archive memory, whose eager use (the optimizer reading the
            # converted gradients) SAVE's audit would report.
            persist = get_persistence()
            pool = fb_graph.pool() if persist is None else persist.pool_after(fb_graph)
            with (
                no_gc_during_capture(),
                torch.cuda.graph(
                    graph, pool=pool, stream=stream, capture_error_mode="thread_local"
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
        raise Exception(f"Unsupported copy for tuple yet: {type(src)}")
    elif isinstance(src, list):
        for i in range(len(src)):
            if isinstance(src[i], (tuple, list, dict, torch.Tensor)):
                clone_tensors_in_struct(tgt[i], src[i])
            else:
                tgt[i] = src[i]
    elif isinstance(src, dict):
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
    # The number of microbatches each stage's graph runs (it was captured with).
    num_microbatches = {'training': None, 'validation': None}
    # The most recently constructed wrapper, for restore_persisted_graph().
    _latest = None

    def __init__(self, forward_backward_func, cuda_graph_warmup_steps=1, use_single_mempool=False):
        self.forward_backward_func = forward_backward_func
        self.static_loader = StaticBufferLoader()
        self.cuda_graph_warmup_steps = cuda_graph_warmup_steps
        self.use_single_mempool = use_single_mempool
        FullCudaGraphWrapper._latest = self

    @classmethod
    def restore_persisted_graph(cls, stage, num_microbatches, model=None, optimizer=None):
        """Restore a persisted graph now rather than at the stage's first wrapper call.

        For a training step that branches on whether the graph exists before it calls the
        wrapper: with MXFP8 parameters, ``reuse_grad_buf_for_mxfp8_param_ag`` and
        ``overlap_param_gather``, the parameter all-gather is part of the graph, and the step
        stages the main parameters into the parameter buffer only when
        ``cuda_graph['training']`` is set. A restored graph replays in the same step, so it has
        to exist before that check.

        Args:
            stage: 'training' or 'validation'.
            num_microbatches: The number of microbatches the step runs.
            model: The model chunks, which own the state the graph uses.
            optimizer: The optimizer, which owns the rest of that state.

        Returns:
            Whether the stage has a graph. Without persistence in LOAD mode, nothing is restored.
        """
        persist = get_persistence()
        if persist is None or persist.mode != 'load' or cls._latest is None:
            return False
        if cls.cuda_graph.get(stage) is None:
            cls._latest._persist_stage_entry(stage, num_microbatches, model, optimizer)
        return cls.cuda_graph.get(stage) is not None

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
        training_str = 'training' if training else 'validation'
        # A graph runs as many microbatches as it was captured with: when the step's number
        # changes (a batch size schedule that goes on without a restart), the stage warms up and
        # captures again.
        if (
            FullCudaGraphWrapper.cuda_graph[training_str] is not None
            and FullCudaGraphWrapper.num_microbatches[training_str] != num_microbatches
        ):
            logger.info(
                f'{training_str} runs {num_microbatches} microbatches, its CUDA graph '
                f'{FullCudaGraphWrapper.num_microbatches[training_str]}: capturing it again'
            )
            FullCudaGraphWrapper.reset_cuda_graph(training_str)
        # Graph persistence, before data_read(): a LOAD installs the static input buffers at
        # their archived addresses, and data_read() fills them.
        persist = self._persist_stage_entry(training_str, num_microbatches, model)
        if persist is not None and persist.mode == 'save':
            persist.audit_tick(training_str)  # SAVE's eager-access audit counts iterations

        data_iterator = kwargs['data_iterator']
        data_list = self.data_read(data_iterator, model, training, num_microbatches)
        kwargs['data_iterator'] = data_list

        curr_iteration = self.curr_iter(training_str)
        if curr_iteration == self.cuda_graph_warmup_steps:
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
            assert FullCudaGraphWrapper.cuda_graph[training_str] is None
            graph = torch.cuda.CUDAGraph() if persist is None else persist.new_graph()
            FullCudaGraphWrapper.cuda_graph[training_str] = graph
            FullCudaGraphWrapper.num_microbatches[training_str] = num_microbatches
            if cudagraph_needs_generator_registration():
                for _, state in get_all_rng_states().items():
                    graph.register_generator_state(state)
            torch.cuda.synchronize()
            capture_stream = get_shared_capture_stream()
            symmetric_wgrad_pool.reset_completed_reuse_events()
            rerun_state_machine = get_rerun_state_machine()
            # With persistence, the capture also records what SAVE needs (the graph's pool and
            # the RNG state the graph reads).
            capture = torch.cuda.graph if persist is None else persist.capture_context
            with (
                no_gc_during_capture(),
                capture_constants(graph),
                capture(
                    graph,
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
            if persist is not None and persist.mode == 'save':
                persist.save(
                    training_str,
                    graph,
                    FullCudaGraphWrapper.result[training_str],
                    StaticBufferLoader.static_buffers[training_str],
                    named_generator_states(),
                    rerun_state_machine.deferred_validations(training_str),
                )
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

    def _persist_stage_entry(self, stage, num_microbatches, model=None, optimizer=None):
        """The persistence step at the start of every call of ``stage``.

        In LOAD mode it also restores the stage's archived graph, its result, static input
        buffers and deferred validations, and skips the stage's warmup and capture. An archive
        captured with another number of microbatches (a batch size ramp-up) is not restored.

        Returns:
            The persistence object, or None when persistence is off (also when a check turned
            it off for this job).
        """
        persist = get_persistence()
        if persist is None:
            return None
        persist.set_named_roots(model=model, optimizer=optimizer)
        persist.set_microbatches(stage, num_microbatches)
        # LOAD: the library constructors that warmup ran (HybridEP's buffers) run again before
        # the stage entry, so that their memory is where the graph names it.
        persist.apply_eager_init(stage)
        persist.enter_stage(stage)
        if persist.mode == 'load' and FullCudaGraphWrapper.cuda_graph[stage] is None:
            loaded = persist.try_load(stage, named_generator_states(), get_rerun_state_machine())
            if loaded is not None:
                graph, result, static_buffers, validations = loaded
                FullCudaGraphWrapper.cuda_graph[stage] = graph
                FullCudaGraphWrapper.num_microbatches[stage] = num_microbatches  # the archive's
                FullCudaGraphWrapper.result[stage] = result
                StaticBufferLoader.static_buffers[stage] = static_buffers
                # The result checks that the capture recorded, over the LOADed graph's memory:
                # they run after every replay, as for a captured graph.
                get_rerun_state_machine().set_deferred_validations(stage, validations)
                # The archive's job ran the warmup and the capture.
                FullCudaGraphWrapper.curr_iteration[stage] = self.cuda_graph_warmup_steps + 1
                logger.info(f'Restored full-iteration CUDA graph for {stage} from archive')
        return get_persistence()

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
        persist = get_persistence()
        if persist is not None:
            # SAVE's eager-access audit reports while the graph and its tensors still exist. A
            # LOADed graph gives its memory back, and its stage warms up and captures natively
            # from now on.
            persist.on_reset(stage)
        for graph_stage, graph in cls.cuda_graph.items():
            if stage is not None and graph_stage != stage:
                continue
            if graph is not None:
                # FullIterationGradCopy can still hold the training graph after reset.
                graph.reset()
                release_capture_constants(graph)
                cls.cuda_graph[graph_stage] = None
            cls.result[graph_stage] = None
            cls.num_microbatches[graph_stage] = None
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
