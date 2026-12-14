# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from dataclasses import is_dataclass
from typing import Callable, Optional

import torch
from torch.autograd import Variable
from torch.autograd.graph import GradientEdge

from megatron.core.utils import (
    get_pg_rank,
    get_pg_size,
    log_single_rank,
    make_viewless_tensor,
    nvtx_range_pop,
    nvtx_range_push,
)

logger = logging.getLogger(__name__)


class ScheduleNodeInputWrapper(torch.Tensor):
    """Storage-free autograd leaf for a ScheduleNode input.

    Construction detaches the real input from its producer graph. Unwrapping
    then connects that detached tensor to this storage-free leaf, creating the
    consumer-side autograd graph boundary. After unwrapping, the wrapper retains
    only tensor metadata and the eventual input gradient.
    """

    @staticmethod
    def __new__(cls, real_tensor):
        assert real_tensor._base is None, "ScheduleNodeInputWrapper real tensor must be viewless"
        wrapper = torch.Tensor._make_wrapper_subclass(
            cls,
            tuple(real_tensor.shape),
            strides=tuple(real_tensor.stride()),
            storage_offset=real_tensor.storage_offset(),
            dtype=real_tensor.dtype,
            layout=real_tensor.layout,
            device=real_tensor.device,
            requires_grad=real_tensor.requires_grad,
        )
        wrapper._real_tensor = real_tensor.detach().requires_grad_(real_tensor.requires_grad)
        return wrapper

    def _take_real_tensor(self):
        """Transfer the real tensor out of this move-only wrapper."""
        real_tensor = self._real_tensor
        if real_tensor is None:
            raise RuntimeError("Real tensor has already been consumed")
        self._real_tensor = None
        return real_tensor

    def unwrap_real_tensor(self):
        """Unwrap the detached real tensor and route its gradient to this wrapper."""
        return _UnwrapRealTensor.apply(self)

    def untyped_storage(self):
        """The wrapper itself never owns activation storage."""
        return torch.UntypedStorage(0, device=self.device)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        # The wrapper is only an autograd leaf; all model operations receive the
        # normal tensor returned by _UnwrapRealTensor.
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            wrapper = args[0]
            out = torch.Tensor._make_wrapper_subclass(
                cls,
                tuple(wrapper.shape),
                strides=tuple(wrapper.stride()),
                storage_offset=wrapper.storage_offset(),
                dtype=wrapper.dtype,
                layout=wrapper.layout,
                device=wrapper.device,
                requires_grad=(
                    False if func == torch.ops.aten.detach.default else wrapper.requires_grad
                ),
            )
            out._real_tensor = wrapper._real_tensor
            return out
        raise RuntimeError(f"Unsupported operation on schedule-node input wrapper: {func}")


class _UnwrapRealTensor(torch.autograd.Function):
    """Connect a wrapper leaf to its already-detached real tensor."""

    @staticmethod
    def forward(ctx, wrapper):
        """Return the real tensor while connecting it to the wrapper leaf."""
        return wrapper._take_real_tensor()

    @staticmethod
    def backward(ctx, grad):
        """Pass the real tensor's gradient back to the wrapper leaf."""
        return grad


class StageDispatchBwdGrad(torch.autograd.Function):
    """1F1B + NCCL-EP zero-copy only: redirect the dispatch-backward grad into the persistent
    symm buffer so the one-sided ``dispatch_bwd`` can consume it.

    Under the 1F1B overlap schedule the dispatch output is consumed by the next node, which
    detaches it into a leaf; autograd therefore hands ``dispatch_bwd`` a non-symm
    ``AccumulateGrad`` clone. Applying this identity node to the dispatch output — while it is
    still inside the dispatch node's own graph segment — makes it the sole consumer, moving that
    accumulation to *our* output; the backward then does a single plain->symm copy into the
    dispatcher's ``_zc_bwd_token_buf``. That buffer is free to stage into precisely because
    ``get_expert_zero_copy_buffers`` withholds it from the op-fuser under overlap.
    Forward is identity (no numeric effect).
    """

    @staticmethod
    def forward(ctx, dispatched_tokens, token_dispatcher):  # type: ignore[override]
        """Identity forward; stashes the dispatcher so backward can reach its symm buffer."""
        ctx.token_dispatcher = token_dispatcher
        return dispatched_tokens

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        """Stage the incoming gradient into the symm dispatch-backward buffer."""
        buf = ctx.token_dispatcher._comm_manager._zc_bwd_token_buf
        assert buf is not None, "zero-copy staging buffer not allocated before dispatch-backward"
        assert (
            buf.shape == grad.shape
        ), f"dispatch-bwd grad {tuple(grad.shape)} != staging buffer {tuple(buf.shape)}"
        buf.copy_(grad)
        return buf, None


def is_pp_first_stage(pp_group: torch.distributed.ProcessGroup):
    """Return True if in the first pipeline model-parallel stage, False otherwise."""
    return get_pg_rank(pp_group) == 0


def is_pp_last_stage(pp_group: torch.distributed.ProcessGroup):
    """Return True if in the last pipeline-model-parallel stage, False otherwise."""
    return get_pg_rank(pp_group) == (get_pg_size(pp_group) - 1)


def is_vp_first_stage(vp_stage: int, vp_size: int | None):
    """Return True if in the first virtual pipeline model-parallel stage, False otherwise."""
    if vp_size is None or vp_size <= 1:
        assert vp_stage is None or vp_stage == 0, (
            f"Expected vp_stage to be 0 or None when vp_size is <= 1 or None, "
            f"but got vp_stage={vp_stage} and vp_size={vp_size}"
        )
        return True
    return vp_stage == 0


def is_vp_last_stage(vp_stage: int, vp_size: int | None):
    """Return True if in the last virtual pipeline model-parallel stage, False otherwise."""
    if vp_size is None or vp_size <= 1:
        assert vp_stage is None or vp_stage == 0, (
            f"Expected vp_stage to be 0 or None when vp_size is <= 1 or None, "
            f"but got vp_stage={vp_stage} and vp_size={vp_size}"
        )
        return True
    return vp_stage == (vp_size - 1)


def get_pp_first_rank(pp_group: torch.distributed.ProcessGroup):
    """Return the global rank of the first rank in the pipeline parallel group."""
    pp_ranks = torch.distributed.get_process_group_ranks(pp_group)
    return pp_ranks[0]


def get_pp_last_rank(pp_group: torch.distributed.ProcessGroup):
    """Return the global rank of the last rank in the pipeline parallel group."""
    pp_ranks = torch.distributed.get_process_group_ranks(pp_group)
    return pp_ranks[-1]


def get_pp_next_rank(pp_group: torch.distributed.ProcessGroup):
    """Return the global rank of the next rank in the pipeline parallel group, or None if last
    stage."""
    if is_pp_last_stage(pp_group):
        return None
    current_rank_in_group = get_pg_rank(pp_group)
    pp_ranks = torch.distributed.get_process_group_ranks(pp_group)
    return pp_ranks[current_rank_in_group + 1]


def get_pp_prev_rank(pp_group: torch.distributed.ProcessGroup):
    """Return the global rank of the previous rank in the pipeline parallel group, or None if
    first stage."""
    if is_pp_first_stage(pp_group):
        return None
    current_rank_in_group = get_pg_rank(pp_group)
    pp_ranks = torch.distributed.get_process_group_ranks(pp_group)
    return pp_ranks[current_rank_in_group - 1]


def make_viewless(e):
    """Make_viewless util func"""
    e = make_viewless_tensor(inp=e, requires_grad=e.requires_grad, keep_graph=True)
    return e


def _rebuild_tuple(original, items):
    """Reconstruct a tuple or namedtuple with mapped items."""
    if hasattr(original, "_fields"):
        return type(original)(*items)
    return tuple(items)


def _map_structured_tensors(value, fn):
    """Apply ``fn`` to every tensor leaf in nested dict/list/tuple containers.

    Non-tensor leaves are preserved verbatim, and containers whose leaves are
    unchanged by ``fn`` are returned without copying.
    """
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, dict):
        changed = False
        mapped = {}
        for key, item in value.items():
            new_item = _map_structured_tensors(item, fn)
            changed = changed or (new_item is not item)
            mapped[key] = new_item
        return mapped if changed else value
    if isinstance(value, list):
        changed = False
        mapped = []
        for item in value:
            new_item = _map_structured_tensors(item, fn)
            changed = changed or (new_item is not item)
            mapped.append(new_item)
        return mapped if changed else value
    if isinstance(value, tuple):
        changed = False
        mapped = []
        for item in value:
            new_item = _map_structured_tensors(item, fn)
            changed = changed or (new_item is not item)
            mapped.append(new_item)
        return _rebuild_tuple(value, mapped) if changed else value
    return value


def _prepare_structured_input(value, stream, free_input, *, allow_non_tensor_leaf=False):
    """Detach tensor leaves at a ScheduleNode input boundary.

    Differentiable tensor leaves receive a detached grad source (or a
    storage-free ``ScheduleNodeInputWrapper`` when ``free_input=True``).
    Non-differentiable tensors are detached and stream-recorded without being
    retained in ``self.inputs`` (their grad source is ``None``). Non-tensor
    metadata leaves inside ``dict``/``list``/``tuple`` containers are forwarded
    verbatim with a ``None`` grad source.
    """
    if isinstance(value, torch.Tensor):
        real_input = make_viewless(value).detach()
        # Backward releases retained inputs after enqueueing their kernels.
        # Protect every CUDA input until this consumer stream finishes, even
        # when the detached leaf keeps its storage through forward.
        if value.is_cuda:
            value.record_stream(stream)
        if not value.requires_grad:
            return real_input, None
        real_input.requires_grad_(True)
        if free_input:
            grad_source = ScheduleNodeInputWrapper(real_input)
            real_input = grad_source.unwrap_real_tensor()
        else:
            grad_source = real_input
        return real_input, grad_source
    if value is None:
        return None, None
    if isinstance(value, dict):
        real_dict = {}
        grad_dict = {}
        for key, item in value.items():
            real_item, grad_item = _prepare_structured_input(
                item, stream, free_input, allow_non_tensor_leaf=True
            )
            real_dict[key] = real_item
            grad_dict[key] = grad_item
        return real_dict, grad_dict
    if isinstance(value, list):
        real_list = []
        grad_list = []
        for item in value:
            real_item, grad_item = _prepare_structured_input(
                item, stream, free_input, allow_non_tensor_leaf=True
            )
            real_list.append(real_item)
            grad_list.append(grad_item)
        return real_list, grad_list
    if isinstance(value, tuple):
        real_items = []
        grad_items = []
        for item in value:
            real_item, grad_item = _prepare_structured_input(
                item, stream, free_input, allow_non_tensor_leaf=True
            )
            real_items.append(real_item)
            grad_items.append(grad_item)
        return _rebuild_tuple(value, real_items), _rebuild_tuple(value, grad_items)
    # Dataclasses can hide tensor leaves whose autograd edges would bypass this node.
    if allow_non_tensor_leaf and not is_dataclass(value):
        return value, None
    raise TypeError(
        "ScheduleNode inputs must be tensors, None, or nested dict/list/tuple containers, "
        f"got {type(value).__name__}"
    )


def get_schedule_gradient_edge(tensor: torch.Tensor) -> Optional[GradientEdge]:
    """Return a GradientEdge for ``tensor`` that survives Python GC of ``tensor``.

    A Python ``torch.autograd.Function`` node (such as ``MakeViewlessTensor`` or
    a custom fused output-processor kernel) drops its underlying C++ ``cdata``
    when the last Python tensor referencing it is garbage-collected, even if a
    ``GradientEdge`` retains the Python wrapper. Anchoring on a storage-free
    C++ ``view_as`` node keeps the C++ ``shared_ptr<Node>`` alive without
    retaining any activation storage.
    """
    if not tensor.requires_grad:
        return None
    edge = torch.autograd.graph.get_gradient_edge(tensor)
    if isinstance(edge.node, torch.autograd.function.BackwardCFunction):
        edge = torch.autograd.graph.get_gradient_edge(tensor.view_as(tensor))
    return edge


def _extract_output_edges(value):
    """Build a structure-aligned tree of autograd GradientEdges (or None)."""
    if isinstance(value, torch.Tensor):
        return get_schedule_gradient_edge(value)
    if isinstance(value, dict):
        return {key: _extract_output_edges(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_extract_output_edges(item) for item in value]
    if isinstance(value, tuple):
        return _rebuild_tuple(value, (_extract_output_edges(item) for item in value))
    return None


def _has_output_edge(edges):
    """Check for differentiable leaves when no incoming gradient was supplied."""
    if isinstance(edges, GradientEdge):
        return True
    if isinstance(edges, dict):
        edges = edges.values()
    return edges is not None and any(_has_output_edge(edge) for edge in edges)


def _collect_structured_backward_pairs(edges, grads, pairs):
    """Pair differentiable output edges with non-None incoming leaf gradients."""
    if edges is None or grads is None:
        return
    if isinstance(edges, GradientEdge):
        if not isinstance(grads, torch.Tensor):
            raise TypeError(f"Expected tensor gradient for output edge, got {type(grads).__name__}")
        pairs.append((edges, grads))
        return
    if isinstance(edges, dict):
        if not isinstance(grads, dict) or edges.keys() != grads.keys():
            raise ValueError(
                "Structured output gradients must match output dict keys: "
                f"expected {sorted(edges.keys())}, "
                f"got {sorted(grads.keys()) if isinstance(grads, dict) else type(grads).__name__}"
            )
        for key, edge in edges.items():
            _collect_structured_backward_pairs(edge, grads[key], pairs)
        return
    if isinstance(edges, list):
        if not isinstance(grads, list) or len(edges) != len(grads):
            raise ValueError(
                "Structured output gradients must match output list length: "
                f"expected {len(edges)}, "
                f"got {len(grads) if isinstance(grads, list) else type(grads).__name__}"
            )
        for edge, grad in zip(edges, grads):
            _collect_structured_backward_pairs(edge, grad, pairs)
        return
    if isinstance(edges, tuple):
        if not isinstance(grads, tuple) or len(edges) != len(grads):
            raise ValueError(
                "Structured output gradients must match output tuple length: "
                f"expected {len(edges)}, "
                f"got {len(grads) if isinstance(grads, tuple) else type(grads).__name__}"
            )
        for edge, grad in zip(edges, grads):
            _collect_structured_backward_pairs(edge, grad, pairs)
        return
    raise TypeError(f"Unexpected output edge type: {type(edges).__name__}")


def _collect_structured_grads(grad_source):
    """Collect ``.grad`` from every retained leaf inside a structured input tree."""
    if isinstance(grad_source, torch.Tensor):
        return grad_source.grad
    if grad_source is None:
        return None
    if isinstance(grad_source, dict):
        return {key: _collect_structured_grads(item) for key, item in grad_source.items()}
    if isinstance(grad_source, list):
        return [_collect_structured_grads(item) for item in grad_source]
    if isinstance(grad_source, tuple):
        return _rebuild_tuple(
            grad_source, (_collect_structured_grads(item) for item in grad_source)
        )
    return None


def set_ideal_affinity_for_current_gpu():
    """Set CPU affinity for the current GPU to optimize host-device transfers."""
    import uuid

    try:
        import cuda.bindings.driver as cuda_driver
        import cuda.bindings.runtime as cuda_runtime
    except:
        try:
            import cuda.cuda as cuda_driver
            import cuda.cudart as cuda_runtime
        except:
            raise RuntimeError("Please install cuda-python to enable GPU affinity setting")
    import pynvml

    # Get current CUDA device ID
    err, device_id = cuda_runtime.cudaGetDevice()
    assert err == cuda_runtime.cudaError_t.cudaSuccess
    # Get device UUID
    err, device_uuid = cuda_driver.cuDeviceGetUuid(device_id)
    assert err == cuda_driver.CUresult.CUDA_SUCCESS
    # Set CPU affinity based on GPU's NUMA node
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + str(uuid.UUID(bytes=device_uuid.bytes)))
    pynvml.nvmlDeviceSetCpuAffinity(handle)

    log_single_rank(
        logger,
        logging.WARNING,
        f"Set CPU affinity for all GPUs for optimal host-device transfer performance",
    )


class NoopScheduleNode:
    """A placeholder node in the computation graph that simply passes through inputs and outputs.

    This class is used as a no-op node in the scheduling system when a real computation node
    is not needed but the interface must be maintained (e.g., dense layer doesn't need
    moe_dispatch and moe_combine). It simply returns its inputs unchanged
    in both forward and backward passes.
    """

    def forward(self, inputs):
        """Passes through inputs unchanged in the forward pass."""
        return inputs

    def backward(self, outgrads):
        """Passes through gradients unchanged in the backward pass."""
        return outgrads


class ScheduleNode:
    """Base node for fine-grained scheduling.

    This class represents a computational node in the pipeline schedule.
    It handles the execution of forward and backward operations on a stream.

    Node inputs and outputs may be ``torch.Tensor`` objects, ``None``, or
    nested ``dict``/``list``/``tuple`` (including ``namedtuple``) containers
    holding tensor leaves and non-tensor metadata. Differentiable tensor leaves
    preserve their autograd edges across the node boundary, while
    non-differentiable or unused leaves are cleanly ignored in backward without
    retaining unnecessary activation storage.
    """

    def __init__(
        self,
        forward_func: Callable,
        stream: torch.cuda.Stream,
        event: torch.cuda.Event,
        backward_func: Optional[Callable] = None,
        free_input: bool = False,
        name: str = "schedule_node",
        ncclep_zero_copy: bool = False,
    ):
        """Initialize a schedule node.

        Args:
            forward_func (callable): Function to execute during the forward pass.
            stream (Callable): Func that returns CUDA stream for computation.
                This can be either a 'compute' stream or a 'communicate' stream.
                - 'compute' stream: Used for computational nodes like attention and experts.
                - 'communicate' stream: Used for nodes that handle token communication,
                  such as token dispatch and combine operations in MoE layers.
            event (torch.cuda.Event): The CUDA event used for synchronization. Each
                microbatch within a model chunk shares the same event, which is used
                to manage dependencies between nodes operating on different streams.
            backward_func (callable, optional): Function for the backward pass.
            free_input (bool): Use a storage-free input-gradient wrapper after forward.
            name (str): Name of the node for debugging purposes.
        """
        self.name = name
        self.forward_func = forward_func
        self.backward_func = backward_func if backward_func else self.default_backward_func
        self.stream = stream
        self.event = event
        self.free_input = free_input
        self.ncclep_zero_copy = ncclep_zero_copy
        self.inputs = None
        self._output_edges = None
        # When True, the forward runs under torch.no_grad() so no autograd graph is
        # retained; the layer-level full recompute path replays it with grad at backward.
        self.forward_no_grad = False

    def default_backward_func(self, output_edges, output_grads):
        """Default backward function"""
        # The engine accepts GradientEdge roots despite the legacy `tensors` argument name.
        if output_edges:
            Variable._execution_engine.run_backward(
                tensors=output_edges,
                grad_tensors=output_grads,
                keep_graph=False,
                create_graph=False,
                inputs=tuple(),
                allow_unreachable=True,
                accumulate_grad=True,
            )
        return output_grads

    def forward(self, inputs=(), **kwargs):
        """Schedule node forward"""
        if not isinstance(inputs, tuple):
            inputs = (inputs,)
        return self._forward(*inputs, **kwargs)

    def _forward(self, *inputs, **kwargs):
        # Lazy initialization of stream
        if isinstance(self.stream, Callable):
            self.stream = self.stream()
        with self.stream_acquire_context(f"{self.name} forward"):
            self.inputs = []
            real_inputs = []
            for inp in inputs:
                real_input, grad_source = _prepare_structured_input(
                    inp, self.stream, self.free_input
                )
                real_inputs.append(real_input)
                self.inputs.append(grad_source)

            data = tuple(real_inputs)
            # Full recompute: skip the graph now, rebuild it by re-running at backward.
            grad_ctx = torch.no_grad() if self.forward_no_grad else nullcontext()
            with grad_ctx:
                data = self.forward_func(*data, **kwargs)

            data = _map_structured_tensors(data, make_viewless)

            if self.forward_no_grad:
                # no_grad does not make the output graph-free: forward_func may re-enter
                # grad mode (TransformerLayer runs its bias-dropout-add under
                # torch.enable_grad), and the output then carries a grad_fn that pins the
                # tensors it was built from for as long as the output is retained, i.e.
                # across the forward->backward gap when it becomes the next segment's input.
                data = _map_structured_tensors(data, lambda tensor: tensor.detach())

            outputs = data if isinstance(data, tuple) else (data,)
            self._output_edges = tuple(_extract_output_edges(output) for output in outputs)

        return data

    def backward(self, output_grads):
        """Schedule node backward"""
        if not isinstance(output_grads, tuple):
            output_grads = (output_grads,)
        return self._backward(*output_grads)

    def _backward(self, *output_grads):
        # Lazy initialization of stream
        if isinstance(self.stream, Callable):
            self.stream = self.stream()
        with self.stream_acquire_context(f"{self.name} backward"):
            output_edges = self._output_edges
            assert len(output_edges) == len(
                output_grads
            ), f"{len(output_edges)} outputs is not equal to {len(output_grads)} output gradients"
            backward_pairs = []
            for edge, grad in zip(output_edges, output_grads):
                if edge is None or grad is None:
                    continue
                if isinstance(edge, GradientEdge):
                    if not isinstance(grad, torch.Tensor):
                        raise TypeError(
                            f"Expected tensor gradient for output edge, got {type(grad).__name__}"
                        )
                    backward_pairs.append((edge, grad))
                else:
                    _collect_structured_backward_pairs(edge, grad, backward_pairs)
            if not backward_pairs and _has_output_edge(output_edges):
                raise RuntimeError(
                    "No gradient supplied for any differentiable ScheduleNode output"
                )
            backward_edges = tuple(edge for edge, _ in backward_pairs)
            backward_grads = tuple(grad for _, grad in backward_pairs)
            grads_to_record = self.backward_func(backward_edges, backward_grads)

        # Gradients may come from another stream.
        if grads_to_record:
            for g in grads_to_record:
                if g is not None:
                    g.record_stream(self.stream)

        grads = self.get_grad()
        self._release_state()

        return grads

    def get_grad(self):
        """Get the grad of inputs"""
        grad = tuple(_collect_structured_grads(source) for source in self.inputs)
        # multiple in, multiple out
        if len(grad) == 1:
            grad = grad[0]
        return grad

    @contextmanager
    def stream_acquire_context(self, name=None):
        """Stream acquire context that handles event synchronization,
            NVTX profiling, and stream context.

        This context manager consolidates:
        1. Event wait/record for synchronization between streams
        2. NVTX range for profiling (if name is provided)
        3. torch.cuda.stream context for execution on the specified stream

        Args:
            name: Optional name for NVTX range profiling
        """
        self.event.wait(self.stream)
        if name:
            nvtx_range_push(name)
        try:
            with torch.cuda.stream(self.stream):
                yield
        finally:
            if name:
                nvtx_range_pop(name)
            self.event.record(self.stream)

    def _release_state(self):
        """Clear the state of the node"""
        self.inputs = None
        self._output_edges = None
        del self.forward_func
        del self.backward_func


class AbstractSchedulePlan(ABC):
    """A combined-1F1B plan for a model chunk.

    The model's ``build_schedule_plan`` accepts the forward inputs used by its training
    step and returns an instance of this class.
    """

    @staticmethod
    @abstractmethod
    def run(
        f_schedule_plan,
        b_schedule_plan,
        grad=None,
        pre_forward=None,
        pre_backward=None,
        post_forward=None,
        post_backward=None,
    ):
        """run() is the protocol between our schedule logic and model, which is used to schedule
        the forward and backward schedule plans for the models.
        """
        ...


_USE_DYNAMIC_COMP_STREAM = None
_COMP_STREAM = None
_COMM_STREAM = None


def set_streams(comm_stream=None, high_priority=False):
    """Set the stream for communication operations."""
    global _COMM_STREAM

    # Set communication stream
    if _COMM_STREAM is None:
        if comm_stream is None:
            if high_priority:
                _, high = torch.cuda.Stream.priority_range()
                comm_stream = torch.cuda.Stream(device="cuda", priority=high)
            else:
                comm_stream = torch.cuda.Stream(device="cuda")
        _COMM_STREAM = comm_stream


def get_comp_stream():
    """Get the stream for computation"""
    return torch.cuda.current_stream()


def get_comm_stream():
    """Get the stream for communication"""
    global _COMM_STREAM
    return _COMM_STREAM
