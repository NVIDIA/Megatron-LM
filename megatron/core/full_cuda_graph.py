# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Full iteration CUDA graph for training."""

import gc
import logging
from collections.abc import Callable, Iterable, Sequence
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


def release_shared_graph_pool_if_unused():
    """Forget the shared pool handle once no captured graph uses it any more.

    The allocator retires a graph pool when its last graph is destroyed. Capturing into the
    retired handle again trips an internal assert in the CUDA caching allocator, so the next
    capture must start from a fresh handle. Call after a graph that may have been the pool's
    last user has been deleted.
    """
    global _shared_graph_pool
    if _shared_graph_pool is None:
        return
    if any(graph is not None for graph in FullCudaGraphWrapper.cuda_graph.values()):
        return
    # Local import: optimizer_cuda_graph imports this module.
    from megatron.core.optimizer.optimizer_cuda_graph import OptimizerCudaGraphWrapper

    if OptimizerCudaGraphWrapper.cuda_graph is None:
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


def _contiguous_strides(shape):
    """Return the strides of a contiguous tensor of this shape, including size-one dimensions."""
    strides = []
    step = 1
    for size in reversed(shape):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))


def _tensor_storages(src, out=None):
    """Return the data pointers of the storages of all tensors in a nested structure."""
    out = set() if out is None else out
    if isinstance(src, torch.Tensor):
        if src.numel() > 0:
            out.add(src.untyped_storage().data_ptr())
    elif isinstance(src, (tuple, list)):
        for item in src:
            _tensor_storages(item, out)
    elif isinstance(src, dict):
        for item in src.values():
            _tensor_storages(item, out)
    return out


def _tensor_spans(src, index, out):
    """Append (device, first byte, end byte, index) for each tensor in a nested structure."""
    if isinstance(src, torch.Tensor):
        if src.numel() > 0:
            extent = sum((size - 1) * abs(stride) for size, stride in zip(src.shape, src.stride()))
            start = src.data_ptr()
            out.append((str(src.device), start, start + (extent + 1) * src.element_size(), index))
    elif isinstance(src, (tuple, list)):
        for item in src:
            _tensor_spans(item, index, out)
    elif isinstance(src, dict):
        for item in src.values():
            _tensor_spans(item, index, out)
    return out


def _collect_tensors(src, out):
    """Append the tensors of a nested structure to out."""
    if isinstance(src, torch.Tensor):
        out.append(src)
    elif isinstance(src, (tuple, list)):
        for item in src:
            _collect_tensors(item, out)
    elif isinstance(src, dict):
        for item in src.values():
            _collect_tensors(item, out)
    return out


def _spans_overlap_across_indices(spans):
    """Return True if memory spans with different indices overlap."""
    # Sweep the spans in start order. Keep the farthest end of each index seen so far on the
    # device: a span overlaps an earlier one of another index if it starts before that end.
    device, ends = None, {}
    for span_device, start, end, index in sorted(spans):
        if span_device != device:
            device, ends = span_device, {}
        if any(start < other_end for other, other_end in ends.items() if other != index):
            return True
        ends[index] = max(end, ends.get(index, end))
        # Ends at or before this start can not overlap later spans, which start later.
        ends = {other: other_end for other, other_end in ends.items() if other_end > start}
    return False


def _clone_struct(src):
    """Clone the tensors of a nested structure on their own device; keep other values."""
    if isinstance(src, torch.Tensor):
        return src.clone()
    if isinstance(src, tuple):
        return tuple(_clone_struct(item) for item in src)
    if isinstance(src, list):
        return [_clone_struct(item) for item in src]
    if isinstance(src, dict):
        return {key: _clone_struct(value) for key, value in src.items()}
    return src


# Class to copy dataloader output to static CUDA tensors for CUDA graph input. This
# maintains separate static buffers for training and validation CUDA graphs.
class StaticBufferLoader:
    """Load data to static buffers."""

    static_buffers: dict = {'training': [], 'validation': []}

    # State of the batched staging path (load_microbatches). Like static_buffers, it is kept on
    # the class so that all wrapper instances of a stage share it. All are keyed by stage.
    # {key: (CUDA tensor [num_microbatches, ...], its row views)}; the row views are the static
    # buffers of that key.
    stacked_buffers: dict = {'training': {}, 'validation': {}}
    # {key: pinned host tensor} that host inputs are stacked into before one H2D copy.
    pinned_buffers: dict = {'training': {}, 'validation': {}}
    # Event after the last copy out of the pinned host tensors.
    staging_done_event: dict = {'training': None, 'validation': None}
    # Event after the last graph replay, which is the last reader of the static buffers.
    consumed_event: dict = {'training': None, 'validation': None}
    # Storage data pointers of all static buffers, or None if not known since the last
    # allocation. A graph result that shares one of these storages is read after the replay.
    input_storages: dict = {'training': None, 'validation': None}

    def __init__(self):
        self.stream = torch.cuda.Stream()

    @staticmethod
    def unwrap_inputs(inputs):
        """Return the input dict of one microbatch (see as_input_dict)."""
        return StaticBufferLoader.as_input_dict(inputs)[0]

    @staticmethod
    def as_input_dict(inputs):
        """Return (a new input dict, sequence type) for the inputs of one microbatch.

        A dict, or a tuple whose first item is a dict, gives a shallow copy of that dict and
        None. A list or tuple of other items, such as the batches of a DataLoader over a
        TensorDataset, gives {index: item} and its type, so that from_input_dict can rebuild it.
        """
        if isinstance(inputs, tuple) and inputs and isinstance(inputs[0], dict):
            return dict(inputs[0]), None
        if isinstance(inputs, dict):
            return dict(inputs), None
        if isinstance(inputs, (list, tuple)):
            return dict(enumerate(inputs)), type(inputs)
        raise TypeError(f"Unsupported microbatch inputs: {type(inputs)}")

    @staticmethod
    def from_input_dict(inputs, sequence_type):
        """Inverse of as_input_dict for a returned static buffer dict."""
        if sequence_type is None:
            return inputs
        return sequence_type(inputs[index] for index in range(len(inputs)))

    @staticmethod
    def _independent_rows(stacked_tensor):
        """Return the rows of stacked_tensor as tensors that share its storage but not its
        autograd version counter, so an in-place change of one row does not invalidate another
        row that autograd saved for backward."""
        rows = []
        with torch.no_grad():
            for row in stacked_tensor.unbind(0):
                alias = torch.empty(0, dtype=row.dtype, device=row.device)
                alias.set_(row.untyped_storage(), row.storage_offset(), row.shape, row.stride())
                rows.append(alias)
        return tuple(rows)

    @staticmethod
    def result_reads_inputs(result, stage):
        """Return True unless it is known that no tensor in result shares a storage with a
        static buffer of the stage."""
        input_storages = StaticBufferLoader.input_storages[stage]
        if input_storages is None:
            return True
        return not input_storages.isdisjoint(_tensor_storages(result))

    @staticmethod
    def _has_cuda_tensor(src):
        if isinstance(src, torch.Tensor):
            return src.is_cuda
        if isinstance(src, (tuple, list)):
            return any(StaticBufferLoader._has_cuda_tensor(i) for i in src)
        if isinstance(src, dict):
            return any(StaticBufferLoader._has_cuda_tensor(i) for i in src.values())
        return False

    @staticmethod
    def _stackable_keys(batches):
        """Return the top-level keys that hold, in every microbatch, a plain tensor with
        contiguous strides and the same shape, dtype and device (host or the current CUDA
        device). The strides are compared exactly, also on size-one dimensions: is_contiguous()
        ignores those, but the per-microbatch path keeps them."""
        keys = []
        for key, first in batches[0].items():
            if (
                type(first) is not torch.Tensor
                or first.layout != torch.strided
                or first.requires_grad
                or not (
                    first.device.type == "cpu"
                    or (first.is_cuda and first.device.index == torch.cuda.current_device())
                )
            ):
                continue
            strides = _contiguous_strides(first.shape)
            if all(
                type(inputs.get(key)) is torch.Tensor
                and inputs[key].shape == first.shape
                and inputs[key].dtype == first.dtype
                and inputs[key].device == first.device
                and inputs[key].stride() == strides
                and not inputs[key].requires_grad
                for inputs in batches
            ):
                keys.append(key)
        return keys

    @staticmethod
    def _add_new_keys(static, inputs):
        """Add to the static buffer dict of one microbatch the keys that are new in inputs.

        A new tensor key gets a new CUDA tensor; other new keys get their value. Runs on the
        current stream, before the staging stream waits for it. Returns True if it allocated.
        """
        allocated = False
        for key, value in inputs.items():
            if key not in static:
                if isinstance(value, torch.Tensor):
                    static[key] = torch.empty_like(value, device="cuda")
                    allocated = True
                else:
                    static[key] = value
        return allocated

    @staticmethod
    def _copy_into(stage, microbatch, inputs, rows=None):
        """Copy the inputs of one microbatch into its static buffers, on the staging stream.

        This is the one copy path of both __call__ and load_microbatches. A new microbatch gets
        new static buffers (copies of its tensors); an existing one is overwritten in place.
        rows maps the keys that load_microbatches copies for all microbatches at once to their
        static buffers (the rows of the stacked tensor); this call skips those keys.
        """
        rows = rows or {}
        buffers = StaticBufferLoader.static_buffers[stage]
        if microbatch == len(buffers):
            buffers.append(
                {
                    key: rows[key] if key in rows else copy_tensors_in_struct(value)
                    for key, value in inputs.items()
                }
            )
        else:
            clone_tensors_in_struct(
                buffers[microbatch],
                {key: value for key, value in inputs.items() if key not in rows},
            )

    def load_microbatches(self, batches, stage):
        """Copy the inputs of all microbatches of one step into the static buffers.

        The static buffers end up with the same bytes as calling ``self(batches[b], stage, b)``
        for every microbatch b in order. The differences are in how the copies are issued:

        - All copies run under one switch to the staging stream, with one wait in each direction.
        - Each top-level tensor key that has the same shape, dtype and device in every microbatch
          is backed by one contiguous [num_microbatches, ...] CUDA tensor. The static buffer of
          microbatch b is row b of that tensor, so one copy per key fills all microbatches. Host
          inputs are first stacked into a pinned host tensor that is reused across steps.
        - If a graph replay was the last reader of the static buffers, all inputs are host
          tensors and no buffer is allocated, the staging stream waits only for that replay
          instead of all work queued on the current stream, so the copies can overlap that work.

        Args:
            batches: One input dict (or a tuple whose first item is the dict) per microbatch.
            stage: 'training' or 'validation'.

        Returns:
            The static buffer dicts of the microbatches, in microbatch order.
        """
        assert stage in ['training', 'validation']
        batches = [self.as_input_dict(inputs)[0] for inputs in batches]
        num_microbatches = len(batches)
        buffers = StaticBufferLoader.static_buffers[stage]
        consumed_event = StaticBufferLoader.consumed_event[stage]
        StaticBufferLoader.consumed_event[stage] = None
        if num_microbatches == 0:
            return []
        if 0 < len(buffers) < num_microbatches:
            # Buffers that the per-microbatch path created for fewer microbatches.
            return [self(batches[b], stage, b) for b in range(num_microbatches)]

        first_call = len(buffers) == 0
        allocated = first_call
        if first_call:
            stacked = {}
            for key in self._stackable_keys(batches):
                first = batches[0][key]
                stacked_tensor = torch.empty(
                    (num_microbatches, *first.shape), dtype=first.dtype, device="cuda"
                )
                stacked[key] = (stacked_tensor, self._independent_rows(stacked_tensor))
            StaticBufferLoader.stacked_buffers[stage] = stacked
            StaticBufferLoader.pinned_buffers[stage] = {}
            StaticBufferLoader.staging_done_event[stage] = None
            stack_keys = list(stacked)
        else:
            stacked = StaticBufferLoader.stacked_buffers[stage]
            stack_keys = []
            for key in self._stackable_keys(batches):
                if key not in stacked:
                    continue
                stacked_tensor, rows = stacked[key]
                first = batches[0][key]
                # Use the stacked copy only while the static buffers are still its row views.
                if (
                    len(rows) >= num_microbatches
                    and stacked_tensor.shape[1:] == first.shape
                    and stacked_tensor.dtype == first.dtype
                    and all(buffers[b].get(key) is rows[b] for b in range(num_microbatches))
                ):
                    stack_keys.append(key)
            # As in __call__: add the keys that are new in this step.
            for inputs, static in zip(batches, buffers):
                allocated = self._add_new_keys(static, inputs) or allocated

        host_keys = [key for key in stack_keys if batches[0][key].device.type == "cpu"]
        pinned = StaticBufferLoader.pinned_buffers[stage]
        if host_keys:
            staging_done = StaticBufferLoader.staging_done_event[stage]
            if staging_done is not None:
                # The pinned host tensors are free once the previous copies out of them are done.
                staging_done.synchronize()
            for key in host_keys:
                stacked_tensor = stacked[key][0]
                if key not in pinned or pinned[key].shape != stacked_tensor.shape:
                    pinned[key] = torch.empty(
                        stacked_tensor.shape, dtype=stacked_tensor.dtype, pin_memory=True
                    )
                torch.stack([inputs[key] for inputs in batches], out=pinned[key][:num_microbatches])

        # The early wait orders the copies only after the readers of the static buffers. It is
        # not safe for inputs made on the current stream, nor for buffers just allocated on it.
        if (
            consumed_event is not None
            and not allocated
            and not any(self._has_cuda_tensor(inputs) for inputs in batches)
        ):
            self.stream.wait_event(consumed_event)
        else:
            self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            # The per-microbatch copies of __call__, without the stacked keys ...
            for b, inputs in enumerate(batches):
                self._copy_into(stage, b, inputs, {key: stacked[key][1][b] for key in stack_keys})
            # ... which get one copy each for all microbatches.
            for key in stack_keys:
                target = stacked[key][0][:num_microbatches]
                if key in host_keys:
                    target.copy_(pinned[key][:num_microbatches], non_blocking=True)
                else:
                    torch.stack([inputs[key] for inputs in batches], out=target)
            if host_keys:
                staging_done = torch.cuda.Event()
                staging_done.record(self.stream)
                StaticBufferLoader.staging_done_event[stage] = staging_done
        torch.cuda.current_stream().wait_stream(self.stream)
        if allocated or StaticBufferLoader.input_storages[stage] is None:
            StaticBufferLoader.input_storages[stage] = _tensor_storages(buffers)
        # As in __call__: callers may replace fields of the returned dicts, so return copies.
        return [static.copy() for static in buffers[:num_microbatches]]

    def __call__(self, inputs, stage, microbatch):
        """Copy the inputs of one microbatch into its static buffers and return them.

        inputs is a dict, a tuple whose first item is a dict, or a list or tuple of other items
        (such as the batches of a DataLoader over a TensorDataset), which is returned in the
        same form.
        """
        assert stage in ['training', 'validation']
        buffers = StaticBufferLoader.static_buffers[stage]
        assert microbatch <= len(buffers)
        inputs, sequence_type = self.as_input_dict(inputs)
        if microbatch == len(buffers) or self._add_new_keys(buffers[microbatch], inputs):
            StaticBufferLoader.input_storages[stage] = None
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self._copy_into(stage, microbatch, inputs)
        torch.cuda.current_stream().wait_stream(self.stream)
        # Pipeline batch preparation replaces fields that a stage does not consume
        # with None. Keep that per-call mutation out of the cache: CUDA graph replay
        # must continue updating the original tensor allocations on every iteration.
        return self.from_input_dict(buffers[microbatch].copy(), sequence_type)


class FullCudaGraphWrapper:
    """Wrapper class to enable FullIterationCUDAgraph."""

    curr_iteration = {'training': 0, 'validation': 0}
    cuda_graph = {'training': None, 'validation': None}
    result = {'training': None, 'validation': None}
    use_single_mempool = False

    def __init__(
        self,
        forward_backward_func,
        cuda_graph_warmup_steps=1,
        use_single_mempool=False,
        batched_input_staging=False,
    ) -> None:
        self.forward_backward_func = forward_backward_func
        self.static_loader = StaticBufferLoader()
        self.cuda_graph_warmup_steps = cuda_graph_warmup_steps
        # On the class, like the graphs: reset_cuda_graph() is a classmethod.
        FullCudaGraphWrapper.use_single_mempool = use_single_mempool
        self.batched_input_staging = batched_input_staging
        # Per stage, whether the batched path clones each microbatch as it is read: None until
        # the first step shows whether the data iterators write over their earlier outputs.
        self.clone_reads = {'training': None, 'validation': None}

    @staticmethod
    def _merge_chunk_inputs(chunk_inputs):
        """Merge the inputs that the model chunks read for each microbatch.

        All chunks stage microbatch b into the same static buffer b, in chunk order, so for each
        top-level key the last chunk that has the key decides the final contents. Returns one
        merged dict per microbatch, or None if a value is a nested container or the chunks
        disagree on the type, shape, dtype or strides of a key; then the merged dicts might not
        give the same static buffers as staging every chunk in order.
        """
        if len(chunk_inputs) == 1:
            return chunk_inputs[0]
        merged = []
        for per_chunk in zip(*chunk_inputs):
            result = {}
            for inputs in per_chunk:
                for key, value in inputs.items():
                    if isinstance(value, (tuple, list, dict)):
                        return None
                    if key in result:
                        previous = result[key]
                        if isinstance(previous, torch.Tensor) != isinstance(value, torch.Tensor):
                            return None
                        if isinstance(value, torch.Tensor) and (
                            previous.shape != value.shape
                            or previous.dtype != value.dtype
                            or previous.stride() != value.stride()
                        ):
                            return None
                    result[key] = value
            merged.append(result)
        return merged

    def _batched_data_read(self, data_iterator, model, training, num_microbatches):
        """Same as data_read, but stage each microbatch once with batched copies.

        The iterators are advanced exactly as in data_read, and the static buffers hold the same
        bytes after the call.
        """
        stage = 'training' if training else 'validation'
        if not isinstance(model, list) or len(model) == 1:
            assert not isinstance(data_iterator, list) or len(data_iterator) == 1
            iterators = [data_iterator if not isinstance(data_iterator, list) else data_iterator[0]]
        else:
            assert isinstance(data_iterator, list) and len(data_iterator) == len(model)
            iterators = data_iterator
        # Read in the order of data_read: all microbatches of chunk 0, then of chunk 1, and so on.
        sequence_types = set()
        reused_storage = False
        clone_reads = self.clone_reads[stage]
        chunk_inputs = []
        for iterator in iterators:
            if iterator is None:
                chunk_inputs.append(None)
                continue
            reads, spans, originals = [], [], []
            for b in range(num_microbatches):
                # The per-microbatch path copies each microbatch before it reads the next one.
                # Here all are read first, so keep each one apart from what the iterator reuses:
                # always a new dict, and clones of its tensors unless clone_reads is False.
                inputs, sequence_type = StaticBufferLoader.as_input_dict(next(iterator))
                sequence_types.add(sequence_type)
                if clone_reads is None:
                    _tensor_spans(inputs, b, spans)
                    # Keep the tensors read so far alive until the spans are compared. If the
                    # iterator drops one, the allocator can give its address to a later read,
                    # which would look like an overwrite.
                    _collect_tensors(inputs, originals)
                if clone_reads is not False:
                    inputs = _clone_struct(inputs)
                reads.append(inputs)
            # Tensors of two microbatches that overlap in memory mean that the iterator wrote
            # a later microbatch over an earlier one. Separate slices of one tensor do not.
            reused_storage = reused_storage or _spans_overlap_across_indices(spans)
            del originals
            chunk_inputs.append(reads)
        if clone_reads is None and any(inputs is not None for inputs in chunk_inputs):
            # Whether an iterator writes over its earlier outputs is a property of the iterator,
            # so the first step decides. The reads of that step were cloned in any case.
            self.clone_reads[stage] = reused_storage
        assert len(sequence_types) <= 1, "All microbatches must have the same input format"
        sequence_type = next(iter(sequence_types), None)

        present = [inputs for inputs in chunk_inputs if inputs is not None]
        chunk_buffers = []
        if present:
            merged = self._merge_chunk_inputs(present)
            if merged is None:
                # Each chunk gets the dicts that it staged, as in data_read.
                chunk_buffers = [
                    [self.static_loader(x, stage, b) for b, x in enumerate(inputs)]
                    for inputs in present
                ]
            elif len(present) == 1:
                chunk_buffers = [self.static_loader.load_microbatches(merged, stage)]
            else:
                chunk_buffers = self._chunk_views(present, merged, stage)
        chunk_buffers = iter(
            [StaticBufferLoader.from_input_dict(static, sequence_type) for static in buffers]
            for buffers in chunk_buffers
        )
        return [None if inputs is None else iter(next(chunk_buffers)) for inputs in chunk_inputs]

    def _chunk_views(self, present, merged, stage):
        """Stage the merged inputs once and return, for each chunk, the dicts that data_read
        returns to it.

        data_read stages the chunks in order and gives each chunk copies of the cached dicts
        as they are after that chunk. The tensors are the same static buffers for all chunks.
        Other values, and the set of keys, are those of the cache before the step updated by
        the chunks up to and including that chunk.
        """
        cached = StaticBufferLoader.static_buffers[stage]
        same_keys = all(
            b < len(cached) and all(inputs[b].keys() == cached[b].keys() for inputs in present)
            for b in range(len(merged))
        )
        running = None
        if not same_keys:
            running = [dict(cached[b]) if b < len(cached) else {} for b in range(len(merged))]
        final = self.static_loader.load_microbatches(merged, stage)
        if same_keys and all(
            type(value) is torch.Tensor for static in final for value in static.values()
        ):
            # Usual case: every chunk has the cached keys, and all values are tensors (the
            # chunks agree on the type of each key), so every chunk gets the same dicts. Each
            # chunk still gets its own copies, which its caller may change.
            return [final] + [[static.copy() for static in final] for _ in present[1:]]
        if running is None:
            # The keys did not change, so the cache before the step has the keys of final.
            running = [{key: None for key in static} for static in final]
        chunk_buffers = []
        for inputs in present:
            views = []
            for b, chunk_inputs in enumerate(inputs):
                running[b].update(chunk_inputs)
                views.append(
                    {
                        key: final[b][key] if isinstance(value, torch.Tensor) else value
                        for key, value in running[b].items()
                    }
                )
            chunk_buffers.append(views)
        return chunk_buffers

    def data_read(self, data_iterator, model, training, num_microbatches):
        """Read all microbatch inputs from Dataloader and copy to static buffers."""
        if self.batched_input_staging:
            return self._batched_data_read(data_iterator, model, training, num_microbatches)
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
            if self.batched_input_staging:
                # The replay is the last reader of the static buffers until the next step, unless
                # the result shares storage with an input: the caller can still read it after the
                # replay. Then the next staging waits for the whole caller stream.
                consumed_event = None
                if not StaticBufferLoader.result_reads_inputs(
                    FullCudaGraphWrapper.result[training_str], training_str
                ):
                    consumed_event = torch.cuda.Event()
                    consumed_event.record()
                StaticBufferLoader.consumed_event[training_str] = consumed_event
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
        discarded = False
        for graph_stage, graph in cls.cuda_graph.items():
            if stage is not None and graph_stage != stage:
                continue
            if graph is not None:
                discarded = True
                # FullIterationGradCopy can still hold the training graph after reset.
                graph.reset()
                release_capture_constants(graph)
                cls.cuda_graph[graph_stage] = None
            cls.result[graph_stage] = None
            cls.curr_iteration[graph_stage] = 0
            StaticBufferLoader.consumed_event[graph_stage] = None
            StaticBufferLoader.input_storages[graph_stage] = None
            get_rerun_state_machine().clear_deferred_validations(graph_stage)
            if graph_stage == "training" and cls.use_single_mempool:
                # Graphs sharing a pool are only safe in capture order. A training graph
                # captured after the optimizer graph may place its outputs (the losses read
                # after optimizer.step) on memory the older optimizer graph still uses as
                # scratch, and the optimizer replay then overwrites them. Drop the optimizer
                # graph too, so it is captured again after the new training graph.
                # Local import: optimizer_cuda_graph imports this module.
                from megatron.core.optimizer.optimizer_cuda_graph import OptimizerCudaGraphWrapper

                if OptimizerCudaGraphWrapper.cuda_graph is not None:
                    discarded = True
                    logger.warning(
                        "Discarding the optimizer CUDA graph along with the training graph"
                    )
                # Unconditional: an optimizer that has finished warmup but not captured yet
                # would otherwise capture ahead of the replacement training graph.
                OptimizerCudaGraphWrapper.reset_cuda_graph()
        if captured:
            symmetric_wgrad_pool.reset_completed_reuse_events()
            gc.collect()
        # After the collection, so a graph dropped above no longer counts as a pool user.
        release_shared_graph_pool_if_unused()
        if discarded:
            # A discarded graph's pool memory stays cached in that pool, where eager steps
            # cannot use it, until the cache is emptied. Without this the eager steps that
            # follow a reset reserve their working memory on top of it.
            torch.cuda.empty_cache()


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
