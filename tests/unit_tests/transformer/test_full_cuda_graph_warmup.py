# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Warmup of the full-iteration and optimizer CUDA graphs before their capture."""

from unittest.mock import patch

import pytest
import torch

import megatron.core.full_cuda_graph as full_cuda_graph
from megatron.core.full_cuda_graph import (
    FullCudaGraphWrapper,
    StaticBufferLoader,
    get_shared_capture_stream,
)
from megatron.core.optimizer.optimizer_cuda_graph import OptimizerCudaGraphWrapper
from megatron.core.rerun_state_machine import RerunMode, RerunStateMachine
from tests.unit_tests.test_utilities import Utils, reset_cuda_graph_global_state


def _reset_class_state():
    """Both wrappers keep their graph on the class, and the pool handle is a module global."""
    FullCudaGraphWrapper.curr_iteration = {"training": 0, "validation": 0}
    FullCudaGraphWrapper.cuda_graph = {"training": None, "validation": None}
    FullCudaGraphWrapper.result = {"training": None, "validation": None}
    StaticBufferLoader.static_buffers = {"training": [], "validation": []}
    OptimizerCudaGraphWrapper.cuda_graph = None
    OptimizerCudaGraphWrapper.result = None
    OptimizerCudaGraphWrapper.curr_iteration = 0
    full_cuda_graph._shared_graph_pool = None


@pytest.fixture
def graph_env():
    """A single-rank setup with the rerun state machine and RNG tracking stubbed out."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    _reset_class_state()
    machine = RerunStateMachine(mode=RerunMode.DISABLED)
    with (
        patch("megatron.core.full_cuda_graph.get_all_rng_states", return_value={}),
        patch("megatron.core.full_cuda_graph.get_rerun_state_machine", return_value=machine),
    ):
        yield
    _reset_class_state()
    torch.cuda.synchronize()
    Utils.destroy_model_parallel()


def _step_kwargs(*, forward_only: bool) -> dict:
    return dict(
        model=[torch.nn.Identity()],
        data_iterator=None,
        num_microbatches=1,
        seq_length=1,
        forward_only=forward_only,
    )


def _doubling_step(source: torch.Tensor):
    def forward_backward_func(**_):
        return [{"loss": source * 2}]

    return forward_backward_func


class TestValidationGraphWarmup:
    """When the validation graph is captured relative to the training graph."""

    def test_validation_warms_up_when_no_training_graph_exists(self, graph_env):
        source = torch.ones(1024, device="cuda")
        wrapper = FullCudaGraphWrapper(_doubling_step(source), cuda_graph_warmup_steps=2)

        for _ in range(2):
            wrapper(**_step_kwargs(forward_only=True))
            assert FullCudaGraphWrapper.cuda_graph["validation"] is None
        wrapper(**_step_kwargs(forward_only=True))
        assert FullCudaGraphWrapper.cuda_graph["validation"] is not None

    def test_validation_is_captured_on_its_first_step_after_training(self, graph_env):
        """Training warmup has built the lazy state; eager validation steps would only reserve
        working memory next to the training graph's pool."""
        source = torch.ones(1024, device="cuda")
        wrapper = FullCudaGraphWrapper(_doubling_step(source), cuda_graph_warmup_steps=2)

        for _ in range(3):
            wrapper(**_step_kwargs(forward_only=False))
        assert FullCudaGraphWrapper.cuda_graph["training"] is not None

        result = wrapper(**_step_kwargs(forward_only=True))
        assert FullCudaGraphWrapper.cuda_graph["validation"] is not None

        source.fill_(4)
        result = wrapper(**_step_kwargs(forward_only=True))
        torch.cuda.synchronize()
        torch.testing.assert_close(result[0]["loss"], torch.full_like(source, 8))

    def test_validation_capture_does_not_compile_for_its_grad_mode(self, graph_env):
        """torch.compile guards on the grad mode, so the first no_grad() validation step needs a
        new specialization of code compiled during the training warmup. That step is captured,
        and compiling there fails; it has to run the function uncompiled instead."""
        compiled_while_capturing = []

        def backend(graph_module, example_inputs):
            compiled_while_capturing.append(torch.cuda.is_current_stream_capturing())
            if compiled_while_capturing[-1]:
                raise RuntimeError("compiled during a CUDA graph capture")
            return graph_module.forward

        double = torch.compile(lambda x: x * 2, backend=backend)
        torch._dynamo.reset()
        source = torch.ones(1024, device="cuda")

        def forward_backward_func(**_):
            return [{"loss": double(source)}]

        wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=2)
        try:
            for _ in range(3):
                wrapper(**_step_kwargs(forward_only=False))
            assert compiled_while_capturing == [False]

            with torch.no_grad():
                wrapper(**_step_kwargs(forward_only=True))
                assert FullCudaGraphWrapper.cuda_graph["validation"] is not None
                source.fill_(4)
                result = wrapper(**_step_kwargs(forward_only=True))
            torch.cuda.synchronize()
            assert compiled_while_capturing == [False]
            torch.testing.assert_close(result[0]["loss"], torch.full_like(source, 8))
        finally:
            torch._dynamo.reset()


class TestCudaGraphStateReset:
    """The per-test reset returns to the default stream a capture stream that was left current."""

    def test_restores_the_default_stream_after_waiting_on_the_leaked_one(self, monkeypatch):
        waits = []
        wait_stream = torch.cuda.Stream.wait_stream

        def recording_wait_stream(stream, other):
            waits.append((stream, other))
            wait_stream(stream, other)

        monkeypatch.setattr(torch.cuda.Stream, "wait_stream", recording_wait_stream)
        leaked = torch.cuda.Stream()
        torch.cuda.set_stream(leaked)
        try:
            reset_cuda_graph_global_state()
            assert torch.cuda.current_stream() == torch.cuda.default_stream()
            assert waits == [(torch.cuda.default_stream(), leaked)]
        finally:
            torch.cuda.set_stream(torch.cuda.default_stream())

    @pytest.mark.parametrize("available,initialized", [(False, False), (True, False)])
    def test_leaves_streams_alone_without_an_initialized_cuda(
        self, monkeypatch, available, initialized
    ):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
        for name in ("current_stream", "default_stream", "set_stream"):
            monkeypatch.setattr(
                torch.cuda, name, lambda *_, name=name: pytest.fail(f"torch.cuda.{name} was called")
            )
        reset_cuda_graph_global_state()


class TestOptimizerGraphWarmup:
    def test_warmup_step_runs_on_the_shared_capture_stream(self, graph_env):
        """The allocator caches freed memory per stream, so warmup must share the stream that
        the forward/backward warmup and the captures use."""
        seen_streams = []
        weight = torch.zeros(1024, device="cuda")

        def optimizer_step():
            seen_streams.append(torch.cuda.current_stream())
            weight.add_(1)
            return "stepped"

        optimizer = OptimizerCudaGraphWrapper(optimizer_step, cuda_graph_warmup_steps=2)
        caller_stream = torch.cuda.current_stream()

        result = optimizer()

        assert result == "stepped"
        assert OptimizerCudaGraphWrapper.cuda_graph is None
        assert seen_streams == [get_shared_capture_stream()]
        assert seen_streams[0] != caller_stream
        assert torch.cuda.current_stream() == caller_stream
        # The caller's stream waits for the warmup step before reading its results.
        torch.testing.assert_close(weight, torch.ones_like(weight))
