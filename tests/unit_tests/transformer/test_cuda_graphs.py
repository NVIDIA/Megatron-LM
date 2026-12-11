# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import contextlib
import gc
import inspect
import logging
import os
import sys
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch
from transformer_engine.pytorch import Linear as TELinear
from transformer_engine.pytorch.fp8 import check_fp8_support, check_mxfp8_support

import megatron.core.transformer.cuda_graphs as cuda_graphs_module
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.enums import ModelType
from megatron.core.extensions.te_cuda_graphs import set_te_cuda_graph_current_microbatch
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_layer_with_transformer_engine_submodules,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_layer_allocation import MTPSplit, validate_segment_layers
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mlp_layer import MLPLayer
from megatron.core.tensor_parallel.random import (
    HAVE_TE,
    CheckpointWithoutOutput,
    _probe_cudagraph_needs_generator_registration,
    checkpoint,
    initialize_rng_tracker,
    is_checkpointing,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.cuda_graphs import (
    CudaGraphManager,
    TECudaGraphHelper,
    _CudagraphGlobalRecord,
    _CudagraphReplayNode,
    _CudaGraphRunner,
    _TECudaGraphLayerPair,
    create_cudagraphs,
    delete_cuda_graphs,
    is_graph_warmup,
    release_all_cuda_graphs,
)
from megatron.core.transformer.enums import (
    AttnBackend,
    CudaGraphModule,
    CudaGraphScope,
    InferenceCudaGraphScope,
)
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.module import GraphableMegatronModule, MegatronModule
from megatron.core.transformer.moe.fused_a2a import reset_hybrid_ep_buffer
from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
from megatron.core.transformer.spec_utils import ModuleSpec, get_submodules
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import MoETransformerLayer, TransformerLayer
from megatron.core.transformer.wide_residual_config import WideResidualConfig
from megatron.core.utils import get_attr_wrapped_model, is_te_min_version
from megatron.training import arguments as training_arguments
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args
from megatron.training.global_vars import (
    destroy_global_vars,
    get_args,
    get_run_config,
    set_args,
    set_global_variables,
)
from megatron.training.training import setup_model_and_optimizer
from tests.unit_tests.test_utilities import (
    Utils,
    is_nccl_ep_available,
    is_nccl_ep_fp8_dispatch_available,
)

fp8_available, _ = check_fp8_support()
mxfp8_available, _ = check_mxfp8_support()


@pytest.fixture
def eval_graph_manager(monkeypatch):
    manager = object.__new__(CudaGraphManager)
    torch.nn.Module.__init__(manager)
    manager.eval()
    manager.func = torch.neg
    manager.need_backward = False
    manager.reuse_cudagraphs = True
    manager.cudagraph_runners = []
    manager.is_first_microbatch = False
    manager._inline_capture = False
    manager._num_warmup_steps = None
    manager.capture_eval_graphs = False
    manager.fp8_param_cache_updated = [None]
    monkeypatch.setattr(manager, "_initialize_mempool", lambda: None)

    return manager


@pytest.mark.single_rank
def test_no_grad_checkpoint_records_eval_graph_for_replay(monkeypatch, eval_graph_manager):
    """An eval forward still records its graph when checkpoint() skips recomputation."""
    manager = eval_graph_manager
    calls = []

    def record(args, kwargs, val_runner=None):
        calls.append("record")
        assert not is_checkpointing()
        return manager.func(*args, **kwargs)

    def replay(first_microbatch, args, kwargs):
        calls.append("replay")
        return manager.func(*args, **kwargs)

    runner = SimpleNamespace(
        mempool=None,
        training=True,
        is_first_layer=False,
        grad_enabled=False,
        status=cuda_graphs_module._GraphStatus.FWD_READY,
        fwd_graph_recorded=True,
        record_graph_capture=record,
        replay_graph_capture=replay,
        get_mismatch_errors=lambda args, kwargs: [],
    )
    monkeypatch.setattr(cuda_graphs_module, "_CudaGraphRunner", lambda *args: runner)
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_created", False)
    x = torch.tensor([2.0])
    with torch.no_grad():
        result = checkpoint(lambda value: manager(None, (value,), {}), False, x)
        torch.testing.assert_close(result, -x)
        # An ordinary eval forward still runs eagerly after exiting the checkpoint.
        torch.testing.assert_close(manager(None, (x,), {}), -x)
        monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_created", True)
        manager.train()
        torch.testing.assert_close(manager(None, (x,), {}), -x)
    assert calls == ["record", "replay"]


@pytest.mark.single_rank
@pytest.mark.parametrize("reuse_runners", [False, True])
def test_failed_nested_eval_recording_retries_with_a_fresh_runner(
    eval_graph_manager, isolated_cuda_graph_record, monkeypatch, reuse_runners
):
    manager = eval_graph_manager
    manager.reuse_cudagraphs = reuse_runners
    manager.need_backward = reuse_runners
    original_save = torch.autograd.function.FunctionCtx.save_for_backward
    module = MegatronModule(config=None)
    attempts = iter([True, False])

    def forward(value):
        if next(attempts):
            raise RuntimeError("eval forward failed")
        return -value

    manager.func = forward

    def outer(value):
        value = checkpoint(torch.neg, False, value)
        return manager(module, (value,), {})

    x = torch.tensor([2.0], requires_grad=True)
    with pytest.raises(RuntimeError, match="eval forward failed"):
        checkpoint(outer, False, x)
    assert torch.autograd.function.FunctionCtx.save_for_backward is original_save
    if reuse_runners:
        # A training retry needs a grad-enabled runner for the same input shape.
        manager.train()
        manager(module, (-x,), {}).sum().backward()
    else:
        torch.testing.assert_close(checkpoint(outer, False, x), x)

    # Only the successful retry has a graph available for the first replay.
    (record,) = (entry for entry in _CudagraphGlobalRecord.cudagraph_record if entry[1] == "fwd")
    replay_output = torch.tensor([3.0])
    monkeypatch.setattr(record[0], "replay_graph_capture", lambda *args: replay_output)
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_created", True)
    with torch.no_grad():
        assert manager(module, (x,), {}) is replay_output


@pytest.mark.single_rank
@pytest.mark.parametrize(
    "failure_mode",
    [
        "outer-forward",
        "enqueue",
        "backward",
        "worker-backward",
        pytest.param(
            "cuda-backward",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
        ),
    ],
)
def test_failed_checkpoint_discards_only_its_new_graphs(
    eval_graph_manager, isolated_cuda_graph_record, monkeypatch, failure_mode
):
    manager = eval_graph_manager
    manager.reuse_cudagraphs = False
    module = MegatronModule(config=None)
    device = "cuda" if failure_mode == "cuda-backward" else "cpu"

    def call_manager(x):
        return manager(module, (x,), {})

    # A completed checkpoint must retain its place in the replay order.
    x = torch.ones(2, device=device, requires_grad=True)
    with torch.no_grad():
        checkpoint(call_manager, False, x)
    (first_record,) = _CudagraphGlobalRecord.cudagraph_record
    metadata = x.cg_buffer_metadata
    assert metadata.input_use_count == 1
    manager.need_backward = True
    runs_backward = failure_mode in ("backward", "worker-backward", "cuda-backward")
    manager.capture_eval_graphs = runs_backward
    original_save = torch.autograd.function.FunctionCtx.save_for_backward
    # The failed runner returns a view sharing the preceding graph's input metadata.
    manager.func = lambda value: value.view_as(value)

    def outer(x):
        checkpoint(torch.neg, False, x)
        if runs_backward:
            with torch.enable_grad():
                loss = call_manager(x).sum()
            if failure_mode == "worker-backward":
                # CUDA autograd runs backward on an engine worker thread without caller ContextVars.
                worker_error = []

                def run_backward():
                    try:
                        assert cuda_graphs_module._GRAPH_RECORDING_ROLLBACK.get() is None
                        loss.backward()
                    except BaseException as exc:  # pragma: no cover - surfaced below
                        worker_error.append(exc)

                worker = threading.Thread(target=run_backward)
                worker.start()
                worker.join()
                if worker_error:
                    raise worker_error[0]
            else:
                loss.backward()
            assert len(_CudagraphGlobalRecord.cudagraph_val_record) == 1
            assert any(entry[1] == "bwd" for entry in _CudagraphGlobalRecord.cudagraph_record)
        else:
            call_manager(x)
        raise RuntimeError("outer forward failed")

    class InterruptingRecordList(list):
        interrupt = False

        def append(self, item):
            super().append(item)
            if self.interrupt:
                raise RuntimeError("graph recording interrupted")

    records = None
    if failure_mode == "enqueue":
        records = InterruptingRecordList(_CudagraphGlobalRecord.cudagraph_record)
        monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_record", records)
        records.interrupt = True
    try:
        with pytest.raises(RuntimeError, match="interrupted|outer forward failed"):
            checkpoint(outer, False, x)
    finally:
        if records is not None:
            records.interrupt = False

    observer_after_failure = torch.autograd.function.FunctionCtx.save_for_backward
    manager.func = torch.neg
    with torch.no_grad():
        retry_input = torch.ones(3, device=device)
        checkpoint(call_manager, False, retry_input)
    first, retry = _CudagraphGlobalRecord.cudagraph_record
    assert observer_after_failure is original_save
    assert not _CudagraphGlobalRecord.cudagraph_val_record
    assert first is first_record
    assert x.cg_buffer_metadata is metadata
    assert metadata.input_use_count == 1
    assert manager.cudagraph_runners == [first[0], retry[0]]
    assert not retry[0].get_mismatch_errors((retry_input,), {})


@pytest.mark.single_rank
def test_committed_forward_keeps_backward_record_across_failed_checkpoint(
    eval_graph_manager, isolated_cuda_graph_record
):
    manager = eval_graph_manager
    manager.train()
    manager.need_backward = True
    manager.reuse_cudagraphs = False
    module = MegatronModule(config=None)

    def call_manager(x):
        return manager(module, (x,), {})

    # A forward recorded inside a successful checkpoint commits once the checkpoint returns.
    x = torch.ones(2, requires_grad=True)
    with torch.no_grad():
        committed_out = checkpoint(lambda value: torch.enable_grad()(call_manager)(value), False, x)
    (committed_runner,) = manager.cudagraph_runners
    assert committed_runner.status == cuda_graphs_module._GraphStatus.BWD_READY
    assert committed_runner.fwd_graph_recorded
    assert not committed_runner.bwd_graph_recorded

    def failing_outer(value):
        with torch.enable_grad():
            committed_out.sum().backward()
        raise RuntimeError("outer failed after committed backward")

    with pytest.raises(RuntimeError, match="outer failed after committed backward"):
        checkpoint(failing_outer, False, x)

    assert committed_runner.status == cuda_graphs_module._GraphStatus.FWD_READY
    assert committed_runner.bwd_graph_recorded
    assert [entry[:2] for entry in _CudagraphGlobalRecord.cudagraph_record] == [
        (committed_runner, "fwd"),
        (committed_runner, "bwd"),
    ]


@pytest.mark.single_rank
def test_failed_checkpoint_restores_reused_runner_status(
    eval_graph_manager, isolated_cuda_graph_record, monkeypatch
):
    manager = eval_graph_manager
    manager.train()
    manager.need_backward = True
    manager.reuse_cudagraphs = True
    module = MegatronModule(config=None)

    x = torch.ones(2, requires_grad=True)
    manager(module, (x,), {}).sum().backward()
    (runner,) = manager.cudagraph_runners
    assert runner.status == cuda_graphs_module._GraphStatus.FWD_READY
    assert runner.fwd_graph_recorded
    assert runner.bwd_graph_recorded

    def failing_outer(value):
        with torch.enable_grad():
            manager(module, (value,), {})
        assert runner.status == cuda_graphs_module._GraphStatus.BWD_READY
        raise RuntimeError("failed before backward")

    with pytest.raises(RuntimeError, match="failed before backward"):
        checkpoint(failing_outer, False, x)

    assert runner.status == cuda_graphs_module._GraphStatus.FWD_READY
    assert manager.cudagraph_runners == [runner]

    # A succeeding checkpoint keeps BWD_READY so the caller's backward pass consumes it.
    with torch.no_grad():
        out = checkpoint(
            lambda value: torch.enable_grad()(lambda v: manager(module, (v,), {}))(value), False, x
        )
    assert runner.status == cuda_graphs_module._GraphStatus.BWD_READY
    out.sum().backward()
    assert runner.status == cuda_graphs_module._GraphStatus.FWD_READY

    replay_output = torch.tensor([5.0, 6.0])
    monkeypatch.setattr(runner, "replay_graph_capture", lambda *args: replay_output)
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_created", True)
    with torch.no_grad():
        assert manager(module, (x,), {}) is replay_output


@pytest.mark.single_rank
@pytest.mark.parametrize("reuse_cudagraphs", [False, True])
def test_failed_checkpoint_removes_discarded_gtp_runner_stream(
    eval_graph_manager, isolated_cuda_graph_record, monkeypatch, reuse_cudagraphs
):
    shared_stream = object()
    monkeypatch.setattr(cuda_graphs_module, "_get_cuda_graph_stream", lambda: shared_stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda *args, **kwargs: object())
    monkeypatch.setattr(cuda_graphs_module, "_set_skip_fp8_weight_update_tensor", lambda skip: None)

    manager = eval_graph_manager
    manager.reuse_cudagraphs = reuse_cudagraphs
    config = TransformerConfig(
        num_layers=1, hidden_size=4, num_attention_heads=1, gtp_weight_remat_size=2, fp8="hybrid"
    )
    module = MegatronModule(config=config)

    # Quantization setup raising inside _CudaGraphRunner.__init__ must not leak a stream.
    fp8_failures = iter([True, False, False, True, False])

    def fake_get_fp8_recipe(_config):
        if next(fp8_failures):
            raise RuntimeError("fp8 setup failed")
        return object()

    monkeypatch.setattr("megatron.core.fp8_utils.get_fp8_recipe", fake_get_fp8_recipe)

    x = torch.ones(2)
    with pytest.raises(RuntimeError, match="fp8 setup failed"):
        with torch.no_grad():
            checkpoint(lambda value: manager(module, (value,), {}), False, x)
    assert not manager.cudagraph_runners
    assert not cuda_graphs_module._GTP_RUNNER_STREAMS

    with torch.no_grad():
        checkpoint(lambda value: manager(module, (value,), {}), False, x)
    (committed_runner,) = manager.cudagraph_runners
    assert cuda_graphs_module._GTP_RUNNER_STREAMS == [shared_stream]

    x_new = torch.ones(3)

    def failing_outer(value):
        manager(module, (value,), {})
        assert cuda_graphs_module._GTP_RUNNER_STREAMS == [shared_stream, shared_stream]
        raise RuntimeError("gtp forward failed")

    with pytest.raises(RuntimeError, match="gtp forward failed"):
        checkpoint(failing_outer, False, x_new)

    assert manager.cudagraph_runners == [committed_runner]
    assert cuda_graphs_module._GTP_RUNNER_STREAMS == [shared_stream]

    # Inline runner creation also avoids leaking on failed setup and registers on success.
    with pytest.raises(RuntimeError, match="fp8 setup failed"):
        manager.get_cudagraph_runner(module, (torch.ones(4),), {}, True, training=None)
    assert manager.cudagraph_runners == [committed_runner]
    assert cuda_graphs_module._GTP_RUNNER_STREAMS == [shared_stream]

    inline_runner = manager.get_cudagraph_runner(module, (torch.ones(4),), {}, True, training=None)
    assert manager.cudagraph_runners == [committed_runner, inline_runner]
    assert cuda_graphs_module._GTP_RUNNER_STREAMS == [shared_stream, shared_stream]


@pytest.mark.single_rank
def test_cuda_graph_runner_stream_pool_is_bounded(monkeypatch):
    created_streams = []

    class FakeStream:
        def __init__(self):
            self.cuda_stream = len(created_streams) + 1
            created_streams.append(self)

    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    monkeypatch.setattr(cuda_graphs_module, "_CUDA_GRAPH_STREAM_POOLS", None)
    monkeypatch.setattr(cuda_graphs_module, "_CUDA_GRAPH_STREAM_NEXT_SLOT", 0)

    pool_size = cuda_graphs_module._CUDA_GRAPH_STREAM_POOL_SIZE
    assigned = [cuda_graphs_module._get_cuda_graph_stream() for _ in range(2 * pool_size)]

    assert len(created_streams) == pool_size
    assert len({stream.cuda_stream for stream in created_streams}) == pool_size
    assert assigned[:pool_size] == assigned[pool_size:]


@pytest.fixture
def isolated_cuda_graph_record(monkeypatch):
    """Give each test its own runner registry and global capture state."""
    monkeypatch.setattr(_CudagraphGlobalRecord, "captured_runners", weakref.WeakSet())
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_created", False)
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_record", [])
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_val_record", [])
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_inference_record", [])
    monkeypatch.setattr(_CudagraphGlobalRecord, "_saved_tensors_observer", None)
    monkeypatch.setattr(
        torch.autograd.function.FunctionCtx,
        "save_for_backward",
        torch.autograd.function.FunctionCtx.save_for_backward,
    )
    monkeypatch.setattr(cuda_graphs_module, "_GTP_RUNNER_STREAMS", [])
    monkeypatch.setattr(CudaGraphManager, "global_mempool", object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)


class _Graph:
    def reset(self):
        pass


def _new_runner(*, need_backward):
    return _CudaGraphRunner(
        MegatronModule(config=None),
        CudaGraphManager.global_mempool,
        [],
        {},
        func=None,
        need_backward=need_backward,
    )


def _assert_runner_released(runner, graph_refs):
    assert all(graph_ref() is None for graph_ref in graph_refs)
    assert not runner.cudagraph_created
    assert not runner.fwd_graph_recorded
    assert not runner.bwd_graph_recorded
    assert runner.mempool is None
    assert runner._gtp_fwd_params_to_ensure_ready == ()


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("recorded_for_training", [False, True], ids=["inline", "recorded"])
def test_release_all_cuda_graphs_synchronizes_before_releasing_graphs(
    isolated_cuda_graph_record, monkeypatch, recorded_for_training
):
    events = []
    runner = _new_runner(need_backward=recorded_for_training)
    if recorded_for_training:
        _CudagraphGlobalRecord.record_fwd_graph(runner, (), {}, ())
        runner.fwd_graph_recorded = True
    else:
        runner.eval()

    def fail_capture_setup():
        raise RuntimeError("interrupted capture setup")

    # Inline inference appends its execution record only after create_fwd_graph returns.
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _Graph)
    monkeypatch.setattr(cuda_graphs_module, "get_all_rng_states", fail_capture_setup)
    with pytest.raises(RuntimeError, match="interrupted capture setup"):
        runner.create_fwd_graph((), {})
    graph_ref = weakref.ref(runner.fwd_graph)
    monkeypatch.setattr(_Graph, "reset", lambda self: events.append("reset"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("synchronize"))

    # A replay may still read the graph's external constants until the device is idle.
    release_all_cuda_graphs()

    assert events == ["synchronize", "reset"]
    _assert_runner_released(runner, (graph_ref,))


@pytest.mark.internal
@pytest.mark.launch_on_gb200
def test_delete_cuda_graphs_releases_created_training_graphs(isolated_cuda_graph_record):
    # An inference engine's suspend calls delete_cuda_graphs(). Capture added the
    # training runner to 'captured_runners', so its created graphs are released too.
    training_runner = _new_runner(need_backward=True)
    training_runner.cudagraph_created = True
    training_runner.fwd_graph_recorded = True
    training_runner.bwd_graph_recorded = True
    training_runner.fwd_graph = _Graph()
    training_runner.bwd_graph = _Graph()
    training_runner._gtp_fwd_params_to_ensure_ready = (object(),)
    training_graph_refs = (
        weakref.ref(training_runner.fwd_graph),
        weakref.ref(training_runner.bwd_graph),
    )
    _CudagraphGlobalRecord.captured_runners.add(training_runner)
    _CudagraphGlobalRecord.cudagraph_created = True

    delete_cuda_graphs()

    _assert_runner_released(training_runner, training_graph_refs)
    assert len(_CudagraphGlobalRecord.captured_runners) == 0
    assert not _CudagraphGlobalRecord.cudagraph_created
    assert CudaGraphManager.global_mempool is None


@pytest.mark.single_rank
@pytest.mark.parametrize("has_te_modules", [False, True])
@pytest.mark.parametrize("failure_phase", ["before_capture", "capture", "warmup", None])
def test_failed_capture_restores_global_state(monkeypatch, has_te_modules, failure_phase):
    """Propagate capture errors while restoring only the state started by this call."""
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_created", False)
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_record", [object()])
    monkeypatch.setattr(cuda_graphs_module, "_IS_GRAPH_CAPTURING", False)
    monkeypatch.setattr(cuda_graphs_module, "_IS_GRAPH_WARMUP", False)
    monkeypatch.setattr(cuda_graphs_module, "HAVE_TE_GRAPHS", True)
    monkeypatch.setattr(_CudagraphGlobalRecord, "_te_capture_started", False)
    te_events = []
    monkeypatch.setattr(
        cuda_graphs_module, "te_set_capture_start", lambda: te_events.append("start")
    )
    monkeypatch.setattr(cuda_graphs_module, "te_set_capture_end", lambda: te_events.append("end"))
    # Configuration alone must not cause the outer cleanup to unfreeze GC.
    monkeypatch.setattr(cuda_graphs_module, "FREEZE_GC", True)
    gc_events = []
    monkeypatch.setattr(gc, "unfreeze", lambda: gc_events.append("unfreeze"))
    original_save = torch.autograd.function.FunctionCtx.save_for_backward
    capture_error = RuntimeError("injected capture failure")

    def capture(cls):
        cls._enable_saved_tensors_observer()
        if failure_phase == "before_capture":
            raise capture_error
        cuda_graphs_module._set_capture_start()
        if has_te_modules:
            cuda_graphs_module.te_set_capture_start()
            cls._te_capture_started = True
        if failure_phase == "warmup":
            cuda_graphs_module._set_warmup_start()
        if failure_phase is not None:
            raise capture_error
        cuda_graphs_module._set_capture_end()
        if has_te_modules:
            cuda_graphs_module.te_set_capture_end()
            cls._te_capture_started = False
        return "captured"

    monkeypatch.setattr(_CudagraphGlobalRecord, "_create_cudagraphs", classmethod(capture))
    if failure_phase is None:
        assert create_cudagraphs() == "captured"
    else:
        with pytest.raises(RuntimeError, match="injected capture failure") as exc_info:
            create_cudagraphs()
        assert exc_info.value is capture_error

    assert not cuda_graphs_module.is_graph_capturing()
    assert not cuda_graphs_module.is_graph_warmup()
    expected_te_events = (
        ["start", "end"] if has_te_modules and failure_phase != "before_capture" else []
    )
    assert te_events == expected_te_events
    assert not _CudagraphGlobalRecord._te_capture_started
    assert gc_events == []
    assert _CudagraphGlobalRecord._saved_tensors_observer is None
    assert torch.autograd.function.FunctionCtx.save_for_backward is original_save


@pytest.mark.single_rank
@pytest.mark.parametrize("freeze", [False, True])
@pytest.mark.parametrize("freeze_gc", [False, True])
@pytest.mark.parametrize("gc_enabled", [True, False])
@pytest.mark.parametrize("capture_fails", [False, True])
def test_no_gc_during_capture_restores_collection_state(
    monkeypatch, freeze, freeze_gc, gc_enabled, capture_fails
):
    """Automatic collection is off inside a capture and returns to its prior state after it,
    also when the capture raises; with freeze and FREEZE_GC, the heap is frozen for the capture
    only."""
    monkeypatch.setattr(cuda_graphs_module, "FREEZE_GC", freeze_gc)
    freeze_events = []
    monkeypatch.setattr(gc, "freeze", lambda: freeze_events.append("freeze"))
    monkeypatch.setattr(gc, "unfreeze", lambda: freeze_events.append("unfreeze"))
    was_enabled = gc.isenabled()
    if gc_enabled:
        gc.enable()
    else:
        gc.disable()
    try:
        failure = pytest.raises(RuntimeError, match="injected capture failure")
        with failure if capture_fails else contextlib.nullcontext():
            with cuda_graphs_module.no_gc_during_capture(freeze=freeze):
                assert not gc.isenabled()
                if capture_fails:
                    raise RuntimeError("injected capture failure")
        assert gc.isenabled() == gc_enabled
        assert freeze_events == (["freeze", "unfreeze"] if freeze and freeze_gc else [])
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


@pytest.mark.single_rank
def test_nested_capture_guard_keeps_the_outer_freeze(monkeypatch):
    """A freezing guard inside another leaves the outer guard's freeze in place: gc.unfreeze() at
    its exit would thaw the whole heap while the outer capture still runs."""
    monkeypatch.setattr(cuda_graphs_module, "FREEZE_GC", True)

    class Cycle:
        pass

    cycle = Cycle()
    cycle.self = cycle
    alive = weakref.ref(cycle)
    with cuda_graphs_module.no_gc_during_capture(freeze=True):
        del cycle
        with cuda_graphs_module.no_gc_during_capture(freeze=True):
            pass
        gc.collect()
        assert alive() is not None
    gc.collect()
    assert alive() is None


@pytest.mark.single_rank
@pytest.mark.parametrize("has_runner", [False, True])
def test_delete_cuda_graphs_collects_only_after_resetting_graphs(monkeypatch, has_runner):
    """Teardown runs a full collection (~0.4 s on a large heap) only after it reset graphs; it
    empties the CUDA cache either way."""
    events = []

    class Graph:
        def reset(self):
            events.append("reset")

    runner = object.__new__(_CudaGraphRunner)
    runner.fwd_graph, runner.bwd_graph = Graph(), Graph()
    monkeypatch.setattr(
        _CudagraphGlobalRecord, "captured_runners", {runner} if has_runner else set()
    )
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_record", [])
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_inference_record", [])
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_created", True)
    monkeypatch.setattr(cuda_graphs_module, "_GTP_RUNNER_STREAMS", {})
    monkeypatch.setattr(CudaGraphManager, "global_mempool", CudaGraphManager.global_mempool)
    monkeypatch.setattr(
        cuda_graphs_module, "release_capture_constants", lambda graph: events.append("release")
    )
    monkeypatch.setattr(gc, "collect", lambda *args: events.append("collect") or 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    delete_cuda_graphs()

    deleted = ["reset", "release", "reset", "release", "collect"] if has_runner else []
    assert events == deleted + ["empty_cache"]
    assert not _CudagraphGlobalRecord.captured_runners
    if has_runner:
        assert runner.fwd_graph is None and runner.bwd_graph is None


@pytest.mark.single_rank
class TestCudaGraphSavedTensorObserver:
    @pytest.fixture
    def record(self):
        # Exercise the real observer without sharing the process-global graph records.
        class Record(_CudagraphGlobalRecord):
            cudagraph_created = False
            cudagraph_record = []
            _saved_tensors_observer = None

        original_save = torch.autograd.function.FunctionCtx.save_for_backward
        try:
            yield Record
        finally:
            Record._disable_saved_tensors_observer()
            assert torch.autograd.function.FunctionCtx.save_for_backward is original_save

    @pytest.mark.parametrize("save_view", [False, True])
    def test_empty_create_preserves_observer_for_later_training(self, record, save_view):
        record._enable_saved_tensors_observer()
        observing_save = torch.autograd.function.FunctionCtx.save_for_backward

        # GRPO computes old/reference logprobs with forward-only schedules before
        # its first training forward records any CUDA graphs.
        for _ in range(2):
            assert record.create_cudagraphs() is None
            assert record._saved_tensors_observer is not None
            assert torch.autograd.function.FunctionCtx.save_for_backward is observing_save

        class SaveInput(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                # TE 2.20 saves an input view; TE 2.21 saves the input directly.
                ctx.save_for_backward(value.view(-1, 3) if save_view else value)
                return value * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        value = torch.ones(2, 3, requires_grad=True)
        output = SaveInput.apply(value)
        assert value.cg_buffer_metadata.is_saved_for_backward
        assert (output.grad_fn.saved_tensors[0] is value) is not save_view

    @pytest.mark.parametrize("capture_fails", [False, True])
    def test_capture_restores_observer_on_success_or_failure(
        self, record, monkeypatch, capture_fails
    ):
        original_save = torch.autograd.function.FunctionCtx.save_for_backward
        record._enable_saved_tensors_observer()
        observing_save = torch.autograd.function.FunctionCtx.save_for_backward
        record.cudagraph_record = [object()]
        capture_stats = {"time": 1.0}

        def capture(cls):
            assert torch.autograd.function.FunctionCtx.save_for_backward is observing_save
            value = torch.ones(2, 3)
            torch.autograd.function.FunctionCtx().save_for_backward(value)
            assert value.cg_buffer_metadata.is_saved_for_backward
            if capture_fails:
                raise RuntimeError("capture failed")
            cls.cudagraph_created = True
            cls.cudagraph_record = []
            return capture_stats

        monkeypatch.setattr(record, "_create_cudagraphs", classmethod(capture))
        if capture_fails:
            with pytest.raises(RuntimeError, match="capture failed"):
                record.create_cudagraphs()
        else:
            assert record.create_cudagraphs() is capture_stats

        assert record._saved_tensors_observer is None
        assert torch.autograd.function.FunctionCtx.save_for_backward is original_save


def _base_cuda_graph_config(**kwargs) -> TransformerConfig:
    return TransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4, **kwargs)


def _validated_cuda_graph_cli_args(monkeypatch, cli_args=None, **overrides):
    destroy_global_vars()
    destroy_num_microbatches_calculator()

    warning_messages = []
    print_messages = []

    monkeypatch.setattr(
        training_arguments, "warn_rank_0", lambda msg, *args, **kwargs: warning_messages.append(msg)
    )
    monkeypatch.setattr(
        training_arguments, "print_rank_0", lambda msg, *args, **kwargs: print_messages.append(msg)
    )
    monkeypatch.setattr(sys, "argv", ["test_cuda_graphs.py", *(cli_args or [])])

    args = parse_args()
    args.num_layers = 2
    args.vocab_size = 256
    args.hidden_size = 64
    args.num_attention_heads = 4
    args.max_position_embeddings = 128
    args.seq_length = 128
    args.micro_batch_size = 1

    for key, value in overrides.items():
        setattr(args, key, value)

    args = validate_args(args)
    return args, warning_messages, print_messages


@pytest.mark.single_rank
class TestCudaGraphConfigAndArguments:
    def test_local_impl_defaults_to_layer_scope(self):
        cfg = _base_cuda_graph_config(cuda_graph_impl='local')
        assert cfg.inference_cuda_graph_scope == InferenceCudaGraphScope.layer

    def test_local_impl_allows_expert_activation_offload_scope(self):
        cfg = _base_cuda_graph_config(
            cuda_graph_impl='local',
            cuda_graph_modules=[CudaGraphModule.attn, CudaGraphModule.moe_router],
            fine_grained_activation_offloading=True,
            offload_modules=['expert_fc1', 'moe_act'],
            num_moe_experts=4,
        )

        assert cfg.cuda_graph_impl == 'local'
        assert CudaGraphModule.attn in cfg.cuda_graph_modules
        assert CudaGraphModule.moe_router in cfg.cuda_graph_modules
        assert CudaGraphModule.moe_preprocess in cfg.cuda_graph_modules

    def test_local_impl_rejects_unsupported_activation_offload_scope(self):
        with pytest.raises(
            AssertionError,
            match=(
                "fine-grained activation offloading with cuda_graph_impl='local'.*"
                "Unsupported offload_modules: \\['qkv_linear'\\]"
            ),
        ):
            _base_cuda_graph_config(
                cuda_graph_impl='local',
                cuda_graph_modules=[CudaGraphModule.attn],
                fine_grained_activation_offloading=True,
                offload_modules=['qkv_linear'],
            )

    def test_local_impl_rejects_full_layer_graph_with_activation_offload(self):
        with pytest.raises(
            AssertionError, match="not supported with whole-layer CUDA graph capture"
        ):
            _base_cuda_graph_config(
                cuda_graph_impl='local',
                cuda_graph_modules=[],
                fine_grained_activation_offloading=True,
                offload_modules=['expert_fc1'],
            )

    def test_local_impl_rejects_moe_router_graph_with_mlp_norm_offload(self):
        with pytest.raises(
            AssertionError,
            match=(
                "fine-grained activation offloading with cuda_graph_impl='local'.*"
                "Unsupported offload_modules: \\['mlp_norm'\\]"
            ),
        ):
            _base_cuda_graph_config(
                cuda_graph_impl='local',
                cuda_graph_modules=[CudaGraphModule.moe_router],
                fine_grained_activation_offloading=True,
                offload_modules=['mlp_norm'],
                num_moe_experts=4,
            )

    def test_full_iteration_impl_requires_empty_scope(self):
        with pytest.raises(
            AssertionError,
            match='cuda_graph_modules must be empty when cuda_graph_impl="full_iteration"',
        ):
            _base_cuda_graph_config(
                cuda_graph_impl='full_iteration', cuda_graph_modules=[CudaGraphModule.attn]
            )

    def test_full_iteration_scope_string_in_config_migrated(self):
        with pytest.warns(DeprecationWarning, match="deprecated"):
            cfg = _base_cuda_graph_config(
                cuda_graph_impl='local', cuda_graph_modules='full_iteration'
            )
        assert cfg.cuda_graph_impl == 'full_iteration'
        assert cfg.cuda_graph_modules == []
        assert cfg.cuda_graph_scope is None

    def test_full_iteration_inference_scope_string_in_config_migrated(self):
        with pytest.warns(DeprecationWarning, match="deprecated"):
            cfg = _base_cuda_graph_config(
                cuda_graph_impl='local', cuda_graph_modules='full_iteration_inference'
            )
        assert cfg.inference_cuda_graph_scope == InferenceCudaGraphScope.block
        assert cfg.cuda_graph_modules == []
        assert cfg.cuda_graph_scope is None

    def test_full_iteration_inference_scope_string_noops_without_local_impl(self):
        with pytest.warns(DeprecationWarning, match="has no effect"):
            cfg = _base_cuda_graph_config(cuda_graph_modules='full_iteration_inference')
        assert cfg.cuda_graph_impl == 'none'
        assert cfg.inference_cuda_graph_scope == InferenceCudaGraphScope.none
        assert cfg.cuda_graph_modules == []
        assert cfg.cuda_graph_scope is None

    def test_deprecated_full_iteration_scope_rejects_conflicting_new_scope(self):
        with pytest.raises(
            AssertionError,
            match="cuda_graph_modules='full_iteration' cannot be combined with "
            "inference_cuda_graph_scope='block'",
        ):
            _base_cuda_graph_config(
                cuda_graph_impl='local',
                cuda_graph_modules='full_iteration',
                inference_cuda_graph_scope='block',
            )

    def test_deprecated_full_iteration_inference_scope_rejects_conflicting_new_scope(self):
        with pytest.raises(
            AssertionError,
            match="cuda_graph_modules='full_iteration_inference' cannot be combined with "
            "inference_cuda_graph_scope='layer'",
        ):
            _base_cuda_graph_config(
                cuda_graph_impl='local',
                cuda_graph_modules='full_iteration_inference',
                inference_cuda_graph_scope='layer',
            )

    def test_enable_cuda_graph_flag_migrates_to_local_impl(self, monkeypatch):
        args, _, print_messages = _validated_cuda_graph_cli_args(
            monkeypatch, ['--enable-cuda-graph']
        )
        assert args.cuda_graph_impl == 'local'
        assert any("--enable-cuda-graph is deprecated" in msg for msg in print_messages)

    def test_full_iteration_inference_scope_cli_migrates_to_block_scope(self, monkeypatch):
        args, warning_messages, _ = _validated_cuda_graph_cli_args(
            monkeypatch,
            ['--cuda-graph-impl', 'local', '--cuda-graph-modules', 'full_iteration_inference'],
        )
        assert args.cuda_graph_impl == 'local'
        assert args.inference_cuda_graph_scope == InferenceCudaGraphScope.block
        assert args.cuda_graph_modules == []
        assert any(
            "--cuda-graph-modules 'full_iteration_inference' is deprecated" in msg
            for msg in warning_messages
        )

    def test_full_iteration_inference_scope_cli_noops_without_local_impl(self, monkeypatch):
        args, warning_messages, _ = _validated_cuda_graph_cli_args(
            monkeypatch, ['--cuda-graph-scope', 'full_iteration_inference']
        )
        assert args.cuda_graph_impl == 'none'
        assert args.inference_cuda_graph_scope == InferenceCudaGraphScope.none
        assert args.cuda_graph_modules == []
        assert any("has no effect when --cuda-graph-impl=none" in msg for msg in warning_messages)

    def test_full_iteration_inference_scope_cli_rejects_conflicting_new_scope(self, monkeypatch):
        with pytest.raises(
            AssertionError,
            match="cuda_graph_modules='full_iteration_inference' cannot be combined with "
            "inference_cuda_graph_scope='layer'",
        ):
            _validated_cuda_graph_cli_args(
                monkeypatch,
                [
                    '--cuda-graph-impl',
                    'local',
                    '--cuda-graph-modules',
                    'full_iteration_inference',
                    '--inference-cuda-graph-scope',
                    'layer',
                ],
            )

    def test_new_scope_cli_accepts_block(self, monkeypatch):
        args, _, _ = _validated_cuda_graph_cli_args(
            monkeypatch, ['--cuda-graph-impl', 'local', '--inference-cuda-graph-scope', 'block']
        )
        assert args.cuda_graph_impl == 'local'
        assert args.inference_cuda_graph_scope == InferenceCudaGraphScope.block

    def test_new_scope_cli_accepts_layer(self, monkeypatch):
        args, _, _ = _validated_cuda_graph_cli_args(
            monkeypatch, ['--cuda-graph-impl', 'local', '--inference-cuda-graph-scope', 'layer']
        )
        assert args.cuda_graph_impl == 'local'
        assert args.inference_cuda_graph_scope == InferenceCudaGraphScope.layer

    def test_removed_module_scoped_scope_name_is_not_accepted(self, monkeypatch):
        destroy_global_vars()
        destroy_num_microbatches_calculator()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                'test_cuda_graphs.py',
                '--cuda-graph-impl',
                'local',
                '--inference-cuda-graph-scope',
                'module_scoped',
            ],
        )
        with pytest.raises(SystemExit):
            parse_args()

    def test_removed_old_inference_bool_flag_is_not_accepted(self, monkeypatch):
        destroy_global_vars()
        destroy_num_microbatches_calculator()
        monkeypatch.setattr(
            sys, "argv", ['test_cuda_graphs.py', '--inference-use-full-iteration-cuda-graph']
        )
        with pytest.raises(SystemExit):
            parse_args()

    # --- Backward compat: cuda_graph_scope → cuda_graph_modules rename ---

    def test_deprecated_cuda_graph_scope_kwarg_migrates_to_modules(self):
        with pytest.warns(DeprecationWarning, match="cuda_graph_scope is deprecated"):
            cfg = _base_cuda_graph_config(cuda_graph_scope=['attn'])
        assert cfg.cuda_graph_modules == [CudaGraphModule.attn]
        assert cfg.cuda_graph_scope is None

    def test_new_cuda_graph_modules_does_not_populate_deprecated_scope(self):
        cfg = _base_cuda_graph_config(cuda_graph_modules=['attn', 'mlp'])
        assert cfg.cuda_graph_modules == [CudaGraphModule.attn, CudaGraphModule.mlp]
        assert cfg.cuda_graph_scope is None

    def test_new_full_iteration_impl_does_not_populate_deprecated_scope(self):
        cfg = _base_cuda_graph_config(cuda_graph_impl='full_iteration', cuda_graph_modules=[])
        assert cfg.cuda_graph_scope is None

    def test_deprecated_cuda_graph_scope_cli_migrates_to_modules(self, monkeypatch):
        args, warning_messages, _ = _validated_cuda_graph_cli_args(
            monkeypatch, ['--cuda-graph-impl', 'local', '--cuda-graph-scope', 'attn']
        )
        assert args.cuda_graph_modules == [CudaGraphModule.attn]
        assert any('--cuda-graph-scope is deprecated' in msg for msg in warning_messages)

    def test_cuda_graph_scope_is_standalone_class_for_pickle_compat(self):
        from megatron.core.transformer.enums import CudaGraphScope

        # CudaGraphScope is preserved as a standalone class (not an alias) so that
        # pre-refactor checkpoints can be deserialized without value-collision errors.
        assert CudaGraphScope is not CudaGraphModule
        assert CudaGraphScope.attn.value == 2  # original ordinals preserved
        assert CudaGraphScope.mamba.value == 7

    def test_cuda_graph_scope_and_inference_scope_in_safe_globals(self):
        from megatron.core.safe_globals import SAFE_GLOBALS
        from megatron.core.transformer.enums import CudaGraphScope

        assert CudaGraphScope in SAFE_GLOBALS
        assert InferenceCudaGraphScope in SAFE_GLOBALS

    def test_deprecated_cuda_graph_scope_enum_instance_migrates_to_modules(self):
        from megatron.core.transformer.enums import CudaGraphScope

        with pytest.warns(DeprecationWarning, match="cuda_graph_scope is deprecated"):
            cfg = _base_cuda_graph_config(cuda_graph_scope=[CudaGraphScope.attn])
        assert cfg.cuda_graph_modules == [CudaGraphModule.attn]
        assert cfg.cuda_graph_scope is None

    def test_deprecated_cuda_graph_scope_full_iteration_enum_migrates_to_impl(self):
        from megatron.core.transformer.enums import CudaGraphScope

        with pytest.warns(DeprecationWarning):
            cfg = _base_cuda_graph_config(cuda_graph_scope=[CudaGraphScope.full_iteration])
        assert cfg.cuda_graph_impl == "full_iteration"
        assert cfg.cuda_graph_modules == []
        assert cfg.cuda_graph_scope is None

    def test_deprecated_cuda_graph_scope_full_iteration_inference_enum_migrates_to_scope(self):
        from megatron.core.transformer.enums import CudaGraphScope

        with pytest.warns(DeprecationWarning):
            cfg = _base_cuda_graph_config(
                cuda_graph_impl="local", cuda_graph_scope=[CudaGraphScope.full_iteration_inference]
            )
        assert cfg.inference_cuda_graph_scope == InferenceCudaGraphScope.block
        assert cfg.cuda_graph_modules == []
        assert cfg.cuda_graph_scope is None

    def test_deprecated_cuda_graph_scope_full_iteration_inference_noops_without_local_impl(self):
        from megatron.core.transformer.enums import CudaGraphScope

        with pytest.warns(DeprecationWarning, match="has no effect"):
            cfg = _base_cuda_graph_config(
                cuda_graph_scope=[CudaGraphScope.full_iteration_inference]
            )
        assert cfg.cuda_graph_impl == "none"
        assert cfg.inference_cuda_graph_scope == InferenceCudaGraphScope.none
        assert cfg.cuda_graph_modules == []
        assert cfg.cuda_graph_scope is None


@pytest.mark.single_rank
class TestCudaGraphReplay:
    def test_gtp_forward_ensures_captured_params_ready_before_replay(self, monkeypatch):
        calls = []
        first = object()
        second = object()
        runner = object.__new__(_CudaGraphRunner)
        runner._gtp_fwd_params_to_ensure_ready = (first, second)
        runner.grad_enabled = False
        runner.fwd_graph_outputs = (object(),)
        runner.get_mismatch_errors = lambda args, kwargs: []
        runner.get_tensors = lambda args, kwargs, check_types: []
        runner.to_list = lambda value: list(value) if isinstance(value, tuple) else [value]
        runner._make_pipeline_output_viewless = lambda output: output
        monkeypatch.setattr(
            cuda_graphs_module,
            "ensure_params_ready",
            lambda params: calls.append(("ready", tuple(params))),
        )
        monkeypatch.setattr(
            _CudagraphReplayNode, "apply", lambda *args: calls.append("replay") or (object(),)
        )

        runner.replay_graph_capture(False, (), {})

        assert calls == [("ready", (first, second)), "replay"]


class TestParallelTransformerBlockCudagraphs:
    def setup_method(self, method):
        # initialize parallel state
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2, pipeline_model_parallel_size=2
        )
        model_parallel_cuda_manual_seed(123)

        # initialize transformer model
        num_layers = 8
        hidden_size = 64
        self.transformer_config = TransformerConfig(
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=4,
            use_cpu_initialization=True,
            cuda_graph_impl="local",
        )
        self.parallel_transformer_block = TransformerBlock(
            self.transformer_config, get_gpt_layer_with_transformer_engine_spec()
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        _CudagraphGlobalRecord.cudagraph_created = False
        _CudagraphGlobalRecord.cudagraph_record = []
        CudaGraphManager.global_mempool = None

    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("1.5.0")),
        reason="use_te_rng_tracker requires TransformerEngine version >= 1.5",
    )
    def test_gpu_cudagraph(self):
        parallel_transformer_block = self.parallel_transformer_block
        parallel_transformer_block.cuda()

        # [sequence length, batch size, hidden size]
        sequence_length = 32
        micro_batch_size = 2
        transformer_config: TransformerConfig = parallel_transformer_block.config
        num_layers = transformer_config.num_layers
        hidden_size = transformer_config.hidden_size
        hidden_states = torch.ones((sequence_length, micro_batch_size, hidden_size))
        hidden_states = hidden_states.cuda()
        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        hidden_states = parallel_transformer_block(
            hidden_states=hidden_states, attention_mask=attention_mask
        )

        for _ in range(num_layers):
            assert hasattr(parallel_transformer_block.layers[0], "cudagraph_manager")
            assert (
                len(parallel_transformer_block.layers[0].cudagraph_manager.cudagraph_runners) == 1
            )
            del (
                parallel_transformer_block.layers[_]
                .cudagraph_manager.cudagraph_runners[0]
                .fwd_graph
            )

    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("1.5.0")),
        reason="use_te_rng_tracker requires TransformerEngine version >= 1.5",
    )
    def test_dense_mlp_scope_constructs(self):
        config = TransformerConfig(
            num_layers=8,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            cuda_graph_impl="local",
            cuda_graph_modules=[CudaGraphModule.mlp],
        )

        block = TransformerBlock(config, get_gpt_layer_with_transformer_engine_spec())

        assert block.layers
        assert all(not layer.is_moe_layer for layer in block.layers)
        assert all(isinstance(layer.cudagraph_manager, CudaGraphManager) for layer in block.layers)


@pytest.mark.skipif(
    not (HAVE_TE and is_te_min_version("1.5.0")),
    reason="use_te_rng_tracker requires TransformerEngine version >= 1.5",
)
class TestPackedSeqCudagraphs:
    """Training CUDA graphs over thd input with padding between sequences.

    The padded cu_seqlens describe a slot layout that differs from the actual lengths,
    and pad_between_seqs is set explicitly so TE does spend a GPU sync inferring it.
    cp_size == 2 additionally captures TE's ring-P2P context-parallel attention inside the graphs.
    """

    SEQ_LENGTHS = [7, 5]
    SLOT_STARTS = [0, 8, 16]  # slot layout aligned to 2 * cp_size for every cp_size tested
    BIN_SIZE = 32
    NVTE_ENV_VARS = (
        "NVTE_FLASH_ATTN",
        "NVTE_FUSED_ATTN",
        "NVTE_UNFUSED_ATTN",
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO",
    )

    def setup_method(self, method):
        self.original_nvte_env = {name: os.environ.get(name) for name in self.NVTE_ENV_VARS}
        os.environ["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = "0"

    def teardown_method(self, method):
        try:
            Utils.destroy_model_parallel()
            _CudagraphGlobalRecord.cudagraph_created = False
            _CudagraphGlobalRecord.cudagraph_record = []
            CudaGraphManager.global_mempool = None
        finally:
            for name, value in self.original_nvte_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def _build_packed_seq_params(self, device):
        # Actual boundaries: each sequence's real tokens inside its slot; the trailing bin
        # padding [SLOT_STARTS[-1], BIN_SIZE) forms a ghost slot of pad tokens.
        boundaries = [0]
        for length in self.SEQ_LENGTHS:
            boundaries.append(boundaries[-1] + length)
        boundaries.append(boundaries[-1] + self.BIN_SIZE - self.SLOT_STARTS[-1])
        cu_seqlens = torch.tensor(boundaries, dtype=torch.int32, device=device)
        cu_seqlens_padded = torch.tensor(
            self.SLOT_STARTS + [self.BIN_SIZE], dtype=torch.int32, device=device
        )
        return PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens_padded,
            cu_seqlens_kv_padded=cu_seqlens_padded,
            max_seqlen_q=self.BIN_SIZE,
            max_seqlen_kv=self.BIN_SIZE,
            pad_between_seqs=True,
        )

    @pytest.mark.parametrize("cp_size", [pytest.param(1, marks=pytest.mark.single_rank), 2])
    def test_thd_capture_with_pad_between_seqs(self, cp_size, monkeypatch):
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(context_parallel_size=cp_size)
        model_parallel_cuda_manual_seed(123)
        os.environ["NVTE_FLASH_ATTN"] = "0"
        os.environ["NVTE_FUSED_ATTN"] = "1"
        os.environ["NVTE_UNFUSED_ATTN"] = "0"

        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            context_parallel_size=cp_size,
            bf16=True,
            params_dtype=torch.bfloat16,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            attention_backend=AttnBackend.fused,
            deterministic_mode=True,
            cuda_graph_impl="local",
            cuda_graph_warmup_steps=1,
            use_cpu_initialization=True,
        )
        block = TransformerBlock(config, get_gpt_layer_with_transformer_engine_spec()).cuda()
        block.train()
        # GRPO's forward-only logprob schedules request graph creation before the
        # first training forward. This must preserve saved-tensor lifetime tracking.
        create_cudagraphs()
        # CUDA-graphed backward assumes DDP-style grad accumulation buffers.
        for param in block.parameters():
            param.main_grad = torch.zeros_like(param)

        packed_seq_params = self._build_packed_seq_params(torch.device('cuda'))
        # Each CP rank holds its 1/cp_size share of the bin's tokens.
        hidden_states = torch.randn(
            (self.BIN_SIZE // cp_size, 1, config.hidden_size),
            dtype=torch.bfloat16,
            device='cuda',
            requires_grad=True,
        )

        eager_out = block(
            hidden_states=hidden_states, attention_mask=None, packed_seq_params=packed_seq_params
        )
        hidden_states_metadata = hidden_states.cg_buffer_metadata
        assert hidden_states_metadata.is_cudagraph_input
        assert hidden_states_metadata.is_saved_for_backward

        # The second layer's TE input layernorm saves the first layer's output for backward.
        # This naturally exercises a CUDA graph output whose pool buffer must stay alive until
        # backward capture.
        first_runner = block.layers[0].cudagraph_manager.cudagraph_runners[0]
        first_runner_record = next(
            record
            for record in _CudagraphGlobalRecord.cudagraph_record
            if record[0] is first_runner and record[1] == "fwd"
        )
        recorded_outputs = first_runner_record[4]
        output_metadata = first_runner.get_arg_metas(recorded_outputs)[0].cg_buffer_metadata
        output_metadata_state = (
            f"input={output_metadata.is_cudagraph_input}, "
            f"output={output_metadata.is_cudagraph_output}, "
            f"saved={output_metadata.is_saved_for_backward}"
        )
        assert output_metadata.is_cudagraph_input, output_metadata_state
        assert output_metadata.is_cudagraph_output, output_metadata_state
        assert output_metadata.is_saved_for_backward, output_metadata_state

        # The q/kv aliases for each offsets tensor must share one metadata object while recording
        # every graph-input use for replay-buffer sharing.
        actual_cu_seqlens_metadata = packed_seq_params.cu_seqlens_q.cg_buffer_metadata
        padded_cu_seqlens_metadata = packed_seq_params.cu_seqlens_q_padded.cg_buffer_metadata
        assert packed_seq_params.cu_seqlens_kv.cg_buffer_metadata is actual_cu_seqlens_metadata
        assert (
            packed_seq_params.cu_seqlens_kv_padded.cg_buffer_metadata is padded_cu_seqlens_metadata
        )
        assert actual_cu_seqlens_metadata.is_cudagraph_input
        assert padded_cu_seqlens_metadata.is_cudagraph_input
        eager_out.sum().backward()

        # Graph warmup must see the recorded offsets, not zero-filled placeholders:
        # TE's THD context-parallel backward indexes with them and asserts out of bounds on zeros.
        # Resolved by TransfomerEngine#3205.
        warmup_offsets = []
        attention_forward = TEDotProductAttention.forward

        def recording_forward(module, *args, **kwargs):
            if is_graph_warmup():
                bound = inspect.signature(attention_forward).bind(module, *args, **kwargs)
                params = bound.arguments["packed_seq_params"]
                warmup_offsets.append(
                    (params.cu_seqlens_q.clone(), params.cu_seqlens_q_padded.clone())
                )
            return attention_forward(module, *args, **kwargs)

        monkeypatch.setattr(TEDotProductAttention, "forward", recording_forward)

        # Reproduce the stale AccumulateGrad stream failure without inheriting an override
        # enabled by an earlier test. Keep the eager graph alive through backward capture.
        set_override = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        if set_override is None:
            create_cudagraphs()
        else:
            override_calls = []

            def tracked_override(enabled):
                override_calls.append(enabled)
                return set_override(enabled)

            set_override(False)
            try:
                with monkeypatch.context() as capture_patch:
                    capture_patch.setattr(
                        torch.autograd.graph, "set_override_stale_capture_stream", tracked_override
                    )
                    create_cudagraphs()
                assert override_calls == [True]
            finally:
                # Preserve MCore's enabled policy even if this regression test fails.
                set_override(True)

        assert warmup_offsets
        for cu_seqlens, cu_seqlens_padded in warmup_offsets:
            assert torch.equal(cu_seqlens, packed_seq_params.cu_seqlens_q)
            assert torch.equal(cu_seqlens_padded, packed_seq_params.cu_seqlens_q_padded)

        runners = []
        for layer in block.layers:
            layer_runners = layer.cudagraph_manager.cudagraph_runners
            assert len(layer_runners) == 1
            assert layer_runners[0].fwd_graph is not None
            runners.extend(layer_runners)

        # There are four cu_seqlens arguments per layer: q/kv pairs for the real and padded
        # offsets. Each pair and every later layer should alias one of two shared buffers. Within
        # each buffer group, only its first graph-input occurrence performs the replay copy.
        cu_seqlens_buffers = [
            tensor
            for runner in runners
            for tensor in runner.fwd_graph_input_surface[: runner.num_dgrads]
            if tensor.dtype == torch.int32 and tensor.shape == packed_seq_params.cu_seqlens_q.shape
        ]
        assert len(cu_seqlens_buffers) == 4 * len(runners)
        buffers_by_ptr = {}
        for tensor in cu_seqlens_buffers:
            buffers_by_ptr.setdefault(tensor.data_ptr(), []).append(tensor)
        assert len(buffers_by_ptr) == 2
        for shared_buffers in buffers_by_ptr.values():
            assert sum(not tensor.can_skip_replay_copy for tensor in shared_buffers) == 1

        graphed_out = block(
            hidden_states=hidden_states, attention_mask=None, packed_seq_params=packed_seq_params
        )
        assert torch.equal(graphed_out, eager_out), (
            "CUDA graph replay output is not bitwise equal to eager output: "
            f"max_abs_diff={(graphed_out.float() - eager_out.float()).abs().max().item()}"
        )
        graphed_out.sum().backward()

        # Destroy captured graphs deterministically before parallel-state teardown.
        for layer in block.layers:
            for runner in layer.cudagraph_manager.cudagraph_runners:
                if hasattr(runner, "fwd_graph"):
                    del runner.fwd_graph
                if hasattr(runner, "bwd_graph"):
                    del runner.bwd_graph
        torch.cuda.synchronize()


@pytest.mark.skipif(
    not (HAVE_TE and is_te_min_version("1.5.0")),
    reason="use_te_rng_tracker requires TransformerEngine version >= 1.5",
)
@pytest.mark.parametrize(
    "total_num_layers, pp, vpp, account_for_embedding_in_pipeline_split, account_for_loss_in_pipeline_split, num_layers_in_first_pipeline_stage, num_layers_in_last_pipeline_stage, pp_layout, first_layer_numbers_golden, last_layer_numbers_golden",
    [
        pytest.param(
            4, 1, None, False, False, None, None, None, [1], [4], marks=pytest.mark.single_rank
        ),
        (8, 2, None, False, False, None, None, None, [1, 5], [4, 8]),
        (8, 2, 2, False, False, None, None, None, [1, 3, 5, 7], [2, 4, 6, 8]),
        (14, 4, None, True, True, None, None, None, [1, 4, 8, 12], [3, 7, 11, 14]),
        (
            14,
            4,
            2,
            True,
            True,
            None,
            None,
            None,
            [1, 2, 4, 6, 8, 10, 12, 14],
            [1, 3, 5, 7, 9, 11, 13, 14],
        ),
        (12, 4, None, False, False, 2, 2, None, [1, 3, 7, 11], [2, 6, 10, 12]),
        (
            12,
            4,
            2,
            False,
            False,
            2,
            2,
            None,
            [1, 2, 4, 6, 7, 8, 10, 12],
            [1, 3, 5, 6, 7, 9, 11, 12],
        ),
        (
            14,
            4,
            2,
            False,
            False,
            None,
            None,
            [
                ["embedding", "decoder"],
                ["decoder", "decoder"],
                ["decoder", "decoder"],
                ["decoder", "decoder"],
                ["decoder", "decoder"],
                ["decoder", "decoder"],
                ["decoder", "decoder"],
                ["decoder", "loss"],
            ],
            [1, 2, 4, 6, 8, 10, 12, 14],
            [1, 3, 5, 7, 9, 11, 13, 14],
        ),
    ],
)
def test_cuda_graph_determine_first_last_layer_logic(
    total_num_layers,
    pp,
    vpp,
    account_for_embedding_in_pipeline_split,
    account_for_loss_in_pipeline_split,
    num_layers_in_first_pipeline_stage,
    num_layers_in_last_pipeline_stage,
    pp_layout,
    first_layer_numbers_golden,
    last_layer_numbers_golden,
):
    # Initialize RNG tracker
    initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)

    # Initialize parallel state
    Utils.initialize_model_parallel(
        pipeline_model_parallel_size=pp, virtual_pipeline_model_parallel_size=vpp
    )

    # initialize model
    torch.manual_seed(123)
    model_parallel_cuda_manual_seed(123)
    hidden_size = 128
    transformer_config = TransformerConfig(
        num_layers=total_num_layers,
        hidden_size=hidden_size,
        num_attention_heads=1,
        use_cpu_initialization=True,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        virtual_pipeline_model_parallel_size=vpp,
        pipeline_model_parallel_size=pp,
        deallocate_pipeline_outputs=True,
        cuda_graph_impl="local",
        use_te_rng_tracker=True,
        account_for_embedding_in_pipeline_split=account_for_embedding_in_pipeline_split,
        account_for_loss_in_pipeline_split=account_for_loss_in_pipeline_split,
        num_layers_in_first_pipeline_stage=num_layers_in_first_pipeline_stage,
        num_layers_in_last_pipeline_stage=num_layers_in_last_pipeline_stage,
        pipeline_model_parallel_layout=pp_layout,
    )
    model = []
    for i in range(vpp or 1):
        this_model = GPTModel(
            config=transformer_config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=128,
            max_sequence_length=1024,
            position_embedding_type="rope",
            vp_stage=i,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        ).cuda()
        model.append(this_model)

    # create runner by running a fake forward pass
    sequence_length, micro_batch_size = 32, 1
    hidden_states = torch.ones((sequence_length, micro_batch_size, hidden_size)).cuda()
    attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()
    for m in model:
        _ = m(
            input_ids=None,
            position_ids=None,
            attention_mask=attention_mask,
            decoder_input=hidden_states,
        )

    # Check if cuda graph is correctly setting is first/last layer
    for m in model:
        for l in m.decoder.layers:
            assert hasattr(l, "cudagraph_manager")
            assert (
                len(l.cudagraph_manager.cudagraph_runners) == 1
            ), "Cuda graph runner should be created"
            runner = l.cudagraph_manager.cudagraph_runners[0]
            assert runner.is_first_layer is not None and runner.is_last_layer is not None
            assert runner.is_first_layer == (l.layer_number in first_layer_numbers_golden)
            assert runner.is_last_layer == (l.layer_number in last_layer_numbers_golden)

            del l.cudagraph_manager.cudagraph_runners[0].fwd_graph

    # Destroy all captured graphs deterministically
    for m in model:
        for l in m.decoder.layers:
            for runner in getattr(l.cudagraph_manager, "cudagraph_runners", []):
                # Safely delete both graphs if present
                if hasattr(runner, "fwd_graph"):
                    del runner.fwd_graph
                if hasattr(runner, "bwd_graph"):
                    del runner.bwd_graph

    # Ensure all pending work is complete and graph destruction runs now
    torch.cuda.synchronize()

    # Teardown
    Utils.destroy_model_parallel()
    _CudagraphGlobalRecord.cudagraph_created = False
    _CudagraphGlobalRecord.cudagraph_record = []
    CudaGraphManager.global_mempool = None
    CudaGraphManager.fwd_mempools = None
    CudaGraphManager.bwd_mempools = None


@pytest.mark.single_rank
class TestLLaVACudaGraph:
    """Test CUDA graphs with LLaVA model focusing on is_last_layer logic for encoder/decoder transitions."""

    def setup_method(self, method):
        # Initialize parallel state
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
        )
        model_parallel_cuda_manual_seed(123)

        from copy import deepcopy

        from megatron.core.models.multimodal.llava_model import LLaVAModel
        from megatron.core.models.vision.vit_layer_specs import (
            get_vit_layer_with_transformer_engine_spec,
        )

        # Create language transformer config with CUDA graphs enabled
        self.language_hidden_size = 64
        self.language_num_attention_heads = 4
        language_config = TransformerConfig(
            num_layers=2,
            hidden_size=self.language_hidden_size,
            num_attention_heads=self.language_num_attention_heads,
            use_cpu_initialization=True,
            cuda_graph_impl="local",  # Enable CUDA graphs
        )

        # Create vision transformer config
        vision_config = TransformerConfig(
            num_layers=2,
            hidden_size=16,
            num_attention_heads=2,
            use_cpu_initialization=True,
            cuda_graph_impl="local",  # Enable CUDA graphs for vision model too
        )

        # Create vision projection config
        vision_projection_config = TransformerConfig(
            num_layers=1,
            hidden_size=self.language_hidden_size,
            ffn_hidden_size=32,
            num_attention_heads=1,
            use_cpu_initialization=True,
        )

        # Get layer specs
        language_layer_submodules = get_gpt_layer_with_transformer_engine_submodules()
        vision_layer_spec = get_vit_layer_with_transformer_engine_spec()
        vision_projection_spec = deepcopy(get_submodules(language_layer_submodules.mlp))
        assert isinstance(vision_projection_spec, MLPSubmodules)

        # Set vision model type
        vision_config.vision_model_type = "clip"
        language_config.language_model_type = "dummy"

        # Create LLaVA model with both encoder and decoder
        self.llava_model = LLaVAModel(
            language_transformer_config=language_config,
            language_transformer_layer_spec=ModuleSpec(
                module=TransformerLayer, submodules=language_layer_submodules
            ),
            language_vocab_size=8192,
            language_max_sequence_length=4096,
            vision_transformer_config=vision_config,
            vision_transformer_layer_spec=vision_layer_spec,
            drop_vision_class_token=False,
            vision_projection_config=vision_projection_config,
            vision_projection_layer_spec=vision_projection_spec,
            img_h=336,
            img_w=336,
            patch_dim=14,
            pre_process=True,
            post_process=True,
            add_encoder=True,
            add_decoder=True,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        _CudagraphGlobalRecord.cudagraph_created = False
        _CudagraphGlobalRecord.cudagraph_record = []

    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("1.5.0")),
        reason="use_te_rng_tracker requires TransformerEngine version >= 1.5",
    )
    def test_llava_cudagraph_is_last_layer_logic(self):
        """Test that is_last_layer logic correctly resets prev_bwd_hidden_state_inputgrad for LLaVA models."""

        # Move model to CUDA
        self.llava_model.cuda()
        # Cudagraph backward capture assumes the model has DDP so create main_grads for params
        for param in self.llava_model.parameters():
            param.main_grad = torch.zeros_like(param)

        set_te_cuda_graph_current_microbatch(self.llava_model.vision_model, 1)
        set_te_cuda_graph_current_microbatch(self.llava_model.language_model, 1)

        # Create test inputs
        batch_size = 2
        seq_length = 1024
        num_images = 1

        images = torch.ones((num_images, 3, 336, 336), dtype=torch.float32).cuda()

        # Create text input with image tokens
        input_ids = torch.randint(0, 1000, (batch_size, seq_length), dtype=torch.long).cuda()
        # Insert image token (using default image token index)
        input_ids[0, 5] = self.llava_model.image_token_index

        position_ids = torch.arange(seq_length).unsqueeze(0).expand(batch_size, -1).cuda()
        attention_mask = None

        # Create labels and loss mask for training
        labels = torch.randint(0, 1000, (batch_size, seq_length), dtype=torch.long).cuda()
        loss_mask = torch.ones((batch_size, seq_length), dtype=torch.float32).cuda()

        # Create num_image_tiles
        num_image_tiles = torch.ones(num_images, dtype=torch.int).cuda()

        # First forward pass - this should record the CUDA graphs
        output1, loss_mask1 = self.llava_model(
            images=images,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            labels=labels,
            loss_mask=loss_mask,
            num_image_tiles=num_image_tiles,
        )

        # Verify that CUDA graph managers were created
        if hasattr(self.llava_model.vision_model, 'decoder') and hasattr(
            self.llava_model.vision_model.decoder, 'layers'
        ):
            for layer in self.llava_model.vision_model.decoder.layers:
                if hasattr(layer, 'cudagraph_manager'):
                    assert (
                        layer.cudagraph_manager is not None
                    ), "Vision model layers should have CUDA graph managers"

        if hasattr(self.llava_model.language_model, 'decoder') and hasattr(
            self.llava_model.language_model.decoder, 'layers'
        ):
            for layer in self.llava_model.language_model.decoder.layers:
                if hasattr(layer, 'cudagraph_manager'):
                    assert (
                        layer.cudagraph_manager is not None
                    ), "Language model layers should have CUDA graph managers"

                    # Verify that CUDA graphs were created successfully
                    for runner in layer.cudagraph_manager.cudagraph_runners:
                        assert hasattr(runner, 'fwd_graph')
                        assert hasattr(runner, 'bwd_graph')

        # Perform backward pass to trigger backward graph recording
        if isinstance(output1, tuple):
            loss = output1[0].sum()
        else:
            loss = output1.sum()
        loss.backward()

        # Import the CUDA graph creation function
        from megatron.core.transformer.cuda_graphs import create_cudagraphs

        # Create the CUDA graphs - this is where the is_last_layer logic is tested
        create_cudagraphs()

        # Verify that CUDA graphs were created successfully
        assert _CudagraphGlobalRecord.cudagraph_created, "CUDA graphs should be created"

        if hasattr(self.llava_model.vision_model, 'decoder') and hasattr(
            self.llava_model.vision_model.decoder, 'layers'
        ):
            for layer in self.llava_model.vision_model.decoder.layers:
                del layer.cudagraph_manager.cudagraph_runners[0].fwd_graph
                del layer.cudagraph_manager.cudagraph_runners[0].bwd_graph

        if hasattr(self.llava_model.language_model, 'decoder') and hasattr(
            self.llava_model.language_model.decoder, 'layers'
        ):
            for layer in self.llava_model.language_model.decoder.layers:
                del layer.cudagraph_manager.cudagraph_runners[0].fwd_graph
                del layer.cudagraph_manager.cudagraph_runners[0].bwd_graph


class TestParallelHybridBlockCudagraphs:
    def setup_method(self, method):
        # initialize parallel state
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(tensor_model_parallel_size=2)
        model_parallel_cuda_manual_seed(123)

        # Ensure that this test is capturing to a fresh memory pool.
        CudaGraphManager.global_mempool = None

        def get_pg_collection():
            return ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'pp', 'cp'])

        def get_mamba_block(hybrid_layer_pattern):
            transformer_config = TransformerConfig(
                hidden_size=256,  # The Mamba layer places several constraints on this
                # Need to specify num_attention_heads and num_layers or TransformerConfig
                # will generate errors.
                num_layers=len(hybrid_layer_pattern),
                num_attention_heads=4,
                use_cpu_initialization=True,
                cuda_graph_impl="local",
            )
            layer_config_list = validate_segment_layers(hybrid_layer_pattern, transformer_config)
            modules = hybrid_stack_spec.submodules
            return HybridStack(
                transformer_config,
                modules,
                layer_config_list=layer_config_list,
                pp_layer_offset=0,
                pg_collection=get_pg_collection(),
            )

        self.mamba_block = get_mamba_block(hybrid_layer_pattern="M-M*-")
        self.transformer_config = self.mamba_block.config

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        _CudagraphGlobalRecord.cudagraph_created = False
        _CudagraphGlobalRecord.cudagraph_record = []

    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("1.5.0")),
        reason="use_te_rng_tracker requires TransformerEngine version >= 1.5",
    )
    def test_gpu_cudagraph(self):
        parallel_mamba_block = self.mamba_block
        parallel_mamba_block.cuda()

        # [sequence length, batch size, hidden size]
        sequence_length = 32
        micro_batch_size = 2
        transformer_config: TransformerConfig = parallel_mamba_block.config
        num_layers = transformer_config.num_layers
        hidden_size = transformer_config.hidden_size
        hidden_states = torch.ones((sequence_length, micro_batch_size, hidden_size))
        hidden_states = hidden_states.cuda()
        attention_mask = torch.ones((1, 1, sequence_length, sequence_length), dtype=bool).cuda()

        hidden_states = parallel_mamba_block(
            hidden_states=hidden_states, attention_mask=attention_mask
        )

        for _ in range(num_layers):
            assert hasattr(parallel_mamba_block.layers[0], "cudagraph_manager")
            assert len(parallel_mamba_block.layers[0].cudagraph_manager.cudagraph_runners) == 1

            del parallel_mamba_block.layers[_].cudagraph_manager.cudagraph_runners[0].fwd_graph


# Global storage for comparing unique buffer counts across different num_microbatches,
# keyed by (pp_size, vpp_size)
_unique_buffer_counts = {}


class TestTECudaGraphHelper:
    @pytest.mark.launch_on_gb200
    @pytest.mark.parametrize(
        "pp_size,cp_size,chunks",
        [
            pytest.param(1, 1, 1, marks=pytest.mark.single_rank),
            (2, 1, 1),
            (2, 2, 1),
            pytest.param(
                2,
                2,
                2,
                marks=pytest.mark.skipif(
                    'torch.cuda.is_available() and "GB200" in torch.cuda.get_device_name().upper()',
                    reason="GB200 CUDA OOM followed by NCCL timeout",
                ),
            ),
        ],
    )
    def test_scheduler_thd_replay_preserves_pipeline_inputs(
        self, monkeypatch, pp_size, cp_size, chunks
    ):
        """Changing packed microbatch counts must preserve outputs and every gradient."""
        from megatron.core.extensions.te_cuda_graphs import set_te_cuda_graph_current_microbatch
        from megatron.core.pipeline_parallel.schedules import (
            get_pp_rank_microbatches,
            get_schedule_table,
        )
        from megatron.core.transformer.cuda_graphs import (
            convert_te_cuda_graph_schedule_table_to_order,
        )

        Utils.initialize_model_parallel(
            pipeline_model_parallel_size=pp_size,
            context_parallel_size=cp_size,
            virtual_pipeline_model_parallel_size=chunks if chunks > 1 else None,
        )
        # Match training initialization: DDP keeps AccumulateGrad nodes alive,
        # so construct and warm up on the non-default training stream.
        training_stream = torch.cuda.Stream()
        training_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(training_stream):
            monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
            monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
            monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
            monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
            model_parallel_cuda_manual_seed(321)
            init_num_microbatches_calculator(
                rank=0,
                global_batch_size=4,
                micro_batch_size=1,
                data_parallel_size=1,
                decrease_batch_size_if_needed=False,
            )
            config = TransformerConfig(
                num_layers=pp_size * chunks,
                hidden_size=64,
                num_attention_heads=4,
                use_cpu_initialization=True,
                cuda_graph_impl="transformer_engine",
                cuda_graph_thd_max_packed_sequences=4,
                cuda_graph_modules=[CudaGraphModule.attn],
                sequence_packing_scheduler="dp_balanced",
                max_seqlen_per_dp_cp_rank=32 // cp_size,
                pad_packed_seq_alignment="max",
                cuda_graph_warmup_steps=1,
                use_te_rng_tracker=True,
                bf16=True,
                params_dtype=torch.bfloat16,
                pipeline_dtype=torch.bfloat16,
                pipeline_model_parallel_size=pp_size,
                context_parallel_size=cp_size,
                virtual_pipeline_model_parallel_size=chunks if chunks > 1 else None,
                microbatch_group_size_per_vp_stage=2,
                attention_backend=AttnBackend.fused,
                deterministic_mode=True,
                attention_dropout=0.0,
                hidden_dropout=0.0,
            )
            models = []
            for chunk in range(chunks):
                model = GPTModel(
                    config=config,
                    transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
                    vocab_size=128,
                    max_sequence_length=32,
                    parallel_output=True,
                    position_embedding_type="rope",
                    vp_stage=chunk if chunks > 1 else None,
                ).cuda()
                models.append(
                    DistributedDataParallel(
                        config,
                        DistributedDataParallelConfig(),
                        model,
                        disable_bucketing=True,
                        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
                    )
                )
            helper = TECudaGraphHelper(models, config, 32, 1, optimizers=[])
            rotary = models[0].module.rotary_pos_emb(32, packed_seq=True)
            physical = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32, device="cuda")
            packed = []
            for valid_end in (32, 24):
                valid = physical.clone()
                valid[-1] = valid_end
                packed.append(
                    PackedSeqParams(
                        qkv_format="thd",
                        cu_seqlens_q=valid,
                        cu_seqlens_kv=valid.clone(),
                        cu_seqlens_q_padded=physical,
                        cu_seqlens_kv_padded=physical.clone(),
                        max_seqlen_q=32,
                        max_seqlen_kv=32,
                        pad_between_seqs=True,
                    )
                )
            inputs, expected, expected_params = {}, {}, {}
            for chunk, callables in enumerate(helper.callables_per_chunk):
                layer = callables[0]
                for mb in range(4):
                    hidden = torch.randn(
                        32 // cp_size,
                        1,
                        64,
                        dtype=torch.bfloat16,
                        device="cuda",
                        requires_grad=True,
                    )
                    inputs[chunk, mb] = hidden.detach().clone()
                    output, _ = layer(
                        hidden,
                        attention_mask=None,
                        rotary_pos_emb=rotary,
                        packed_seq_params=packed[mb % 2],
                    )
                    value = output.detach().clone()
                    valid_tokens = (24 if mb % 2 else 32) // cp_size
                    output[:valid_tokens].float().sum().backward()
                    expected[chunk, mb] = value, hidden.grad.detach().clone()
                    if mb in (1, 3):
                        expected_params[chunk, mb + 1] = {
                            name: param.main_grad.detach().clone()
                            for name, param in layer.named_parameters()
                            if param.requires_grad
                        }
                models[chunk].zero_grad_buffer()
            del hidden, output
            try:
                helper.create_cudagraphs()
                assert helper.graphs_created()
                assert helper.num_microbatches == (1 if pp_size == 1 else 4)
                for count in (4, 2, 4):
                    _, _, warmup, _ = get_pp_rank_microbatches(
                        count, chunks, 2, p2p_communicator=helper.p2p_communicator
                    )
                    order = convert_te_cuda_graph_schedule_table_to_order(
                        warmup, chunks, get_schedule_table(count, chunks, 2)
                    )
                    forwards, backwards, pending = [0] * chunks, [0] * chunks, {}
                    for entry in order:
                        chunk = abs(entry) - 1
                        layer = helper.callables_per_chunk[chunk][0]
                        if entry > 0:
                            mb = forwards[chunk]
                            forwards[chunk] += 1
                            set_te_cuda_graph_current_microbatch(models[chunk], mb)
                            hidden = inputs[chunk, mb].clone().requires_grad_(True)
                            output, _ = layer(
                                hidden,
                                attention_mask=None,
                                rotary_pos_emb=rotary,
                                packed_seq_params=packed[mb % 2],
                            )
                            valid_tokens = (24 if mb % 2 else 32) // cp_size
                            torch.testing.assert_close(
                                output[:valid_tokens],
                                expected[chunk, mb][0][:valid_tokens],
                                msg=f"output count={count} chunk={chunk} mb={mb}",
                            )
                            pending[chunk, mb] = hidden, output
                        else:
                            mb = backwards[chunk]
                            backwards[chunk] += 1
                            hidden, output = pending.pop((chunk, mb))
                            valid_tokens = (24 if mb % 2 else 32) // cp_size
                            output[:valid_tokens].float().sum().backward()
                            torch.testing.assert_close(
                                hidden.grad,
                                expected[chunk, mb][1],
                                msg=f"input grad count={count} chunk={chunk} mb={mb}",
                            )
                    assert not pending
                    for chunk, callables in enumerate(helper.callables_per_chunk):
                        actual = {
                            name: param.main_grad
                            for name, param in callables[0].named_parameters()
                            if param.requires_grad
                        }
                        assert actual.keys() == expected_params[chunk, count].keys()
                        for name, grad in actual.items():
                            torch.testing.assert_close(
                                grad,
                                expected_params[chunk, count][name],
                                msg=f"parameter {name} count={count} chunk={chunk}",
                            )
                        models[chunk].zero_grad_buffer()
            finally:
                if helper.graphs_created():
                    helper.delete_cuda_graphs()
        torch.cuda.current_stream().wait_stream(training_stream)

    def setup_method(self, method):
        # Initialize parallel state
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        destroy_global_vars()
        destroy_num_microbatches_calculator()
        # Note: _unique_buffer_counts is intentionally NOT cleared here so we can
        # compare values across parametrized test runs

    @pytest.mark.parametrize("num_microbatches", [16, 64, 256])
    @pytest.mark.parametrize("pp_size", [1, 2, 4])
    @pytest.mark.parametrize("vpp_size", [None, 2])
    def test_get_cuda_graph_input_data(self, num_microbatches, pp_size, vpp_size):
        """Test _get_cuda_graph_input_data function in TECudaGraphHelper."""

        if vpp_size and pp_size == 1:
            pytest.skip("vpp_size must be None when pp_size is 1")

        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=pp_size,
            virtual_pipeline_model_parallel_size=vpp_size,
        )

        # Set up test configuration
        seq_length = 128
        micro_batch_size = 2
        num_layers = 8
        vocab_size = 1024
        hidden_size = 64
        num_attention_heads = 4

        # Initialize num_microbatches calculator
        init_num_microbatches_calculator(
            rank=0,
            global_batch_size=micro_batch_size * num_microbatches,
            micro_batch_size=micro_batch_size,
            data_parallel_size=1,
            decrease_batch_size_if_needed=False,
        )

        # Create transformer config directly
        transformer_config = TransformerConfig(
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            use_cpu_initialization=True,
            cuda_graph_impl="transformer_engine",
            use_te_rng_tracker=True,
            bf16=True,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=pp_size,
            virtual_pipeline_model_parallel_size=vpp_size,
            pipeline_dtype=torch.bfloat16,
            context_parallel_size=1,
        )

        # Create model
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        model = []
        for i in range(vpp_size or 1):
            this_model = GPTModel(
                config=transformer_config,
                transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
                vocab_size=vocab_size,
                max_sequence_length=seq_length,
                parallel_output=True,
                position_embedding_type="rope",
                vp_stage=i if vpp_size else None,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ).cuda()
            model.append(this_model)

        # Initialize TECudaGraphHelper
        cuda_graph_helper = TECudaGraphHelper(
            model=model,
            config=transformer_config,
            seq_length=seq_length,
            micro_batch_size=micro_batch_size,
            optimizers=[],
        )

        # Call _get_cuda_graph_input_data (which internally calls _get_sample_arguments)
        sample_args, make_graphed_callables_kwargs = cuda_graph_helper._get_cuda_graph_input_data()

        # Extract sample_kwargs from the kwargs dict
        # For TE >= 1.10.0, sample_kwargs should always be present
        assert (
            'sample_kwargs' in make_graphed_callables_kwargs
        ), "sample_kwargs should be present in make_graphed_callables_kwargs for TE >= 1.10.0"
        if is_te_min_version("2.19.0"):
            assert make_graphed_callables_kwargs['clone_param_grads_on_return'] is False
        else:
            assert 'clone_param_grads_on_return' not in make_graphed_callables_kwargs
        sample_kwargs = make_graphed_callables_kwargs['sample_kwargs']

        # Basic checks
        num_graphable_layers = len(cuda_graph_helper.flattened_callables)
        if pp_size > 1:
            expected_length = num_graphable_layers * num_microbatches
        else:
            expected_length = num_graphable_layers
        assert len(sample_args) == expected_length, (
            f"sample_args length mismatch: expected {expected_length}, " f"got {len(sample_args)}"
        )
        assert len(sample_kwargs) == expected_length, (
            f"sample_kwargs length mismatch: expected {expected_length}, "
            f"got {len(sample_kwargs)}"
        )

        # Check that all elements are not None
        for i, (args_item, kwargs_item) in enumerate(zip(sample_args, sample_kwargs)):
            assert args_item is not None, f"sample_args[{i}] is None"
            assert kwargs_item is not None, f"sample_kwargs[{i}] is None"
            assert isinstance(args_item, tuple), f"sample_args[{i}] should be a tuple"
            assert isinstance(kwargs_item, dict), f"sample_kwargs[{i}] should be a dict"
            assert len(args_item) > 0, f"sample_args[{i}] should not be empty"
            # Check that hidden_states is present
            assert "hidden_states" in kwargs_item or (
                len(args_item) > 0 and torch.is_tensor(args_item[0])
            ), f"sample_args[{i}] or sample_kwargs[{i}] should contain hidden_states"

        # Check tensor properties
        for i, (args_item, kwargs_item) in enumerate(zip(sample_args, sample_kwargs)):
            # Get hidden_states from args or kwargs
            if len(args_item) > 0 and torch.is_tensor(args_item[0]):
                hidden_states = args_item[0]
            elif "hidden_states" in kwargs_item:
                hidden_states = kwargs_item["hidden_states"]
            else:
                continue

            assert torch.is_tensor(hidden_states), f"hidden_states at index {i} should be a tensor"
            # Check shape matches expected (accounting for TP/CP)
            expected_seq_len = seq_length // transformer_config.context_parallel_size
            if transformer_config.sequence_parallel:
                expected_seq_len = expected_seq_len // transformer_config.tensor_model_parallel_size
            assert hidden_states.shape[0] == expected_seq_len, (
                f"hidden_states seq_len mismatch at index {i}: "
                f"expected {expected_seq_len}, got {hidden_states.shape[0]}"
            )
            assert hidden_states.shape[1] == micro_batch_size, (
                f"hidden_states batch_size mismatch at index {i}: "
                f"expected {micro_batch_size}, got {hidden_states.shape[1]}"
            )
            assert hidden_states.shape[2] == transformer_config.hidden_size, (
                f"hidden_states hidden_size mismatch at index {i}: "
                f"expected {transformer_config.hidden_size}, got {hidden_states.shape[2]}"
            )

        # Memory optimization check: verify that buffers with same signature are reused
        # Create a mapping of sample_keys to indices
        sample_keys_to_indices = {}
        for idx, (args_item, kwargs_item) in enumerate(zip(sample_args, sample_kwargs)):
            # Create sample_keys similar to the function
            args_keys = tuple((t.shape, t.dtype, t.layout) for t in args_item if torch.is_tensor(t))
            kwargs_keys = tuple(
                (k, v.shape, v.dtype, v.layout)
                for k, v in sorted(kwargs_item.items())
                if torch.is_tensor(v)
            )
            sample_keys = args_keys + kwargs_keys

            if sample_keys not in sample_keys_to_indices:
                sample_keys_to_indices[sample_keys] = []
            sample_keys_to_indices[sample_keys].append(idx)

        # Check that buffers with same signature share references (memory optimization)
        # The optimization reuses buffers when:
        # 1. They have the same signature (shape, dtype, layout)
        # 2. The backward pass of the original buffer has completed
        # 3. A new forward pass with matching signature needs a buffer
        # Count how many times each tensor is reused
        unique_tensors = set()
        tensor_reuse_count = {}
        for idx, (args_item, kwargs_item) in enumerate(zip(sample_args, sample_kwargs)):
            # Get the first tensor from args (hidden_states)
            if len(args_item) > 0 and torch.is_tensor(args_item[0]):
                tensor_ptr = args_item[0].data_ptr()
                unique_tensors.add(tensor_ptr)
                tensor_reuse_count[tensor_ptr] = tensor_reuse_count.get(tensor_ptr, 0) + 1

        # With memory optimization, we should see some buffers reused
        # (i.e., some tensors should appear multiple times)
        max_reuse = max(tensor_reuse_count.values()) if tensor_reuse_count else 0
        total_entries = len(sample_args)
        unique_buffer_count = len(unique_tensors)

        # Verify that memory optimization is working:
        # - The number of unique buffers should be <= total entries
        # - With the 1F1B schedule and multiple microbatches, we should see some buffer reuse
        # - The number of unique buffers should be bounded as num_microbatches grows.
        assert unique_buffer_count <= total_entries, (
            f"Memory optimization check: unique_buffer_count ({unique_buffer_count}) "
            f"should be <= total_entries ({total_entries})"
        )
        global _unique_buffer_counts
        # Use (pp_size, vpp_size) as key to track unique buffer counts per configuration
        config_key = (pp_size, vpp_size)
        if config_key not in _unique_buffer_counts:
            _unique_buffer_counts[config_key] = unique_buffer_count
        else:
            assert unique_buffer_count == _unique_buffer_counts[config_key], (
                f"Unique buffer count mismatch: expected {_unique_buffer_counts[config_key]}, "
                f"got {unique_buffer_count}"
            )

        # Verify that buffers with the same signature can potentially be reused
        # (the actual reuse depends on the schedule, but the mechanism should work)
        if expected_length > 1:
            # Check that we have multiple entries with the same signature
            has_duplicate_signatures = any(
                len(indices) > 1 for indices in sample_keys_to_indices.values()
            )
            assert has_duplicate_signatures, (
                "Memory optimization: expected duplicate signatures for buffer reuse, "
                "but all signatures are unique"
            )

            # We tested with a large number of microbatches, so we should see some buffer reuse.
            if pp_size > 1:
                assert max_reuse > 1, "Expected some buffer reuse"

        # Verify that make_graphed_callables_kwargs contains expected keys
        assert (
            '_order' in make_graphed_callables_kwargs
        ), "make_graphed_callables_kwargs should contain '_order'"
        assert (
            'num_warmup_iters' in make_graphed_callables_kwargs
        ), "make_graphed_callables_kwargs should contain 'num_warmup_iters'"
        assert (
            'allow_unused_input' in make_graphed_callables_kwargs
        ), "make_graphed_callables_kwargs should contain 'allow_unused_input'"

        # Verify the order in kwargs matches expectations
        order = make_graphed_callables_kwargs['_order']
        num_model_chunks = cuda_graph_helper.num_model_chunks
        forward_count = sum(1 for chunk_id in order if chunk_id > 0)
        if pp_size > 1:
            # Verify that all forward passes in order have corresponding entries in sample_args
            assert forward_count == num_microbatches * num_model_chunks, (
                f"Forward count mismatch: expected {num_microbatches * num_model_chunks}, "
                f"got {forward_count}"
            )
            expected_order_length = num_microbatches * num_model_chunks * 2
        else:
            assert num_model_chunks == 1, "Expected only one model chunk for pp_size == 1"
            assert forward_count == 1, "Expected only one forward pass for pp_size == 1"
            expected_order_length = 2
        assert (
            len(order) == expected_order_length
        ), f"Order length mismatch: expected {expected_order_length}, got {len(order)}"


def is_deep_ep_available():
    from megatron.core.transformer.moe.fused_a2a import HAVE_DEEP_EP

    return HAVE_DEEP_EP


def is_hybrid_ep_available():
    from megatron.core.transformer.moe.fused_a2a import HAVE_HYBRIDEP

    return HAVE_HYBRIDEP


class TestPartialCudaGraph:
    """Test that CUDA graph outputs match non-CUDA graph outputs for various scopes."""

    def setup_method(self, method):
        self.seq_length = 512
        self.micro_batch_size = 2
        self.tp_size = 2
        self.cp_size = 2
        self.cuda_graph_helper = None
        # Store original environment variable values
        self.original_env = {
            'CUDA_DEVICE_MAX_CONNECTIONS': os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS'),
            'NVTE_ALLOW_NONDETERMINISTIC_ALGO': os.environ.get('NVTE_ALLOW_NONDETERMINISTIC_ALGO'),
        }
        os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
        os.environ['NVTE_ALLOW_NONDETERMINISTIC_ALGO'] = '0'

    def teardown_method(self, method):
        # Restore original environment variable values
        for key, value in self.original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        destroy_global_vars()
        destroy_num_microbatches_calculator()
        if self.cuda_graph_helper is not None and self.cuda_graph_helper.graphs_created():
            self.cuda_graph_helper.delete_cuda_graphs()
            self.cuda_graph_helper = None
        gc.collect()

    def model_provider(
        self,
        pre_process=True,
        post_process=True,
        layer_spec_fn=get_gpt_decoder_block_spec,
        **config_kwargs,
    ):
        args = get_args()
        cfg_container = get_run_config()
        config = core_transformer_config_from_args(args)
        transformer_layer_spec = layer_spec_fn(
            config,
            use_transformer_engine=True,
            normalization=args.normalization,
            qk_l2_norm=args.qk_l2_norm,
        )
        if args.mtp_num_layers:
            mtp_block_spec = get_gpt_mtp_block_spec(
                config, transformer_layer_spec, use_transformer_engine=True
            )
        else:
            mtp_block_spec = None
        return GPTModel(
            config=config,
            transformer_layer_spec=transformer_layer_spec,
            vocab_size=cfg_container.tokenizer.vocab_size,
            max_sequence_length=args.max_position_embeddings,
            pre_process=pre_process,
            post_process=post_process,
            fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
            parallel_output=True,
            share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
            position_embedding_type=args.position_embedding_type,
            rotary_percent=args.rotary_percent,
            mtp_block_spec=mtp_block_spec,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def create_test_args(
        self, cuda_graph_impl, cuda_graph_modules, cuda_graph_warmup_steps, ep_size, **kwargs
    ):
        destroy_global_vars()
        destroy_num_microbatches_calculator()

        sys.argv = ['test_cuda_graphs.py']
        args = parse_args()
        args.num_layers = 4
        args.mtp_num_layers = 1
        args.hidden_size = 512
        args.num_attention_heads = 8
        args.max_position_embeddings = 512
        args.global_batch_size = self.micro_batch_size * 8 // self.tp_size // self.cp_size
        args.micro_batch_size = self.micro_batch_size
        args.create_attention_mask_in_dataloader = True
        args.seq_length = self.seq_length
        args.tensor_model_parallel_size = self.tp_size
        args.sequence_parallel = True if self.tp_size > 1 else False
        args.pipeline_model_parallel_size = 1
        args.context_parallel_size = self.cp_size
        args.train_iters = 10
        args.lr = 3e-5
        args.bf16 = True
        args.add_bias_linear = False
        args.swiglu = True
        args.use_distributed_optimizer = True
        args.position_embedding_type = "rope"
        args.rotary_percent = 1.0
        args.hidden_dropout = 0.0
        args.attention_dropout = 0.0

        # MoE settings
        args.num_experts = 4
        args.expert_model_parallel_size = ep_size
        args.expert_tensor_parallel_size = 1 if ep_size > 1 else self.tp_size
        args.moe_shared_expert_intermediate_size = 1024
        args.moe_layer_freq = [0, 0, 1, 1]
        args.moe_permute_fusion = True
        args.moe_router_fusion = True
        args.moe_router_topk = 2
        args.moe_router_dtype = "fp32"

        # CUDA graph settings
        args.cuda_graph_impl = cuda_graph_impl
        args.cuda_graph_modules = cuda_graph_modules
        args.cuda_graph_warmup_steps = cuda_graph_warmup_steps

        # fp8 settings
        if fp8_available:
            args.fp8 = "e4m3"
            args.fp8_recipe = "tensorwise"
            args.first_last_layers_bf16 = True
            args.num_layers_at_start_in_bf16 = 1
            args.num_layers_at_end_in_bf16 = 1

        for key, value in kwargs.items():
            assert hasattr(args, key)
            setattr(args, key, value)

        validate_args(args)
        cfg = pretrain_cfg_container_from_args(args)
        cfg.tokenizer.vocab_size = 1024
        set_global_variables(args, cfg, build_tokenizer=False)
        return args

    def get_batch(self, seq_length, micro_batch_size, cp_size):
        data = list(range(seq_length // cp_size))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        labels = 1 + torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones(
            (micro_batch_size, 1, seq_length // cp_size, seq_length), dtype=bool
        ).cuda()
        loss_mask = torch.ones(seq_length // cp_size).repeat((micro_batch_size, 1)).cuda()
        return input_ids, labels, position_ids, attention_mask, loss_mask

    def _run_test_helper(
        self,
        ep_size,
        cuda_graph_impl,
        cuda_graph_modules,
        cuda_graph_warmup_steps,
        padding_mask=None,
        mlp_chunks_for_training=1,
        **kwargs,
    ):
        """Test fp8_param with gpt_model."""
        args = self.create_test_args(
            cuda_graph_impl, cuda_graph_modules, cuda_graph_warmup_steps, ep_size, **kwargs
        )

        set_args(args)
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)

        input_ids, labels, position_ids, attention_mask, loss_mask = self.get_batch(
            self.seq_length, self.micro_batch_size, self.cp_size
        )
        if padding_mask is not None:
            loss_mask = loss_mask * (~padding_mask).to(loss_mask.dtype)

        gpt_model, optimizer, _ = setup_model_and_optimizer(
            ModelType.encoder_or_decoder, self.model_provider
        )
        assert len(gpt_model) == 1  # Assume only one model in the model provider.
        if mlp_chunks_for_training > 1:
            # Not a training argument; the layers read it from the shared TransformerConfig.
            gpt_model[0].config.mlp_chunks_for_training = mlp_chunks_for_training

        if cuda_graph_impl == "transformer_engine":
            self.cuda_graph_helper = TECudaGraphHelper(
                model=gpt_model,
                config=gpt_model[0].config,
                seq_length=self.seq_length,
                micro_batch_size=self.micro_batch_size,
                optimizers=[optimizer],
            )

        loss_list = []

        for i in range(100):
            gpt_model[0].zero_grad_buffer()
            optimizer.zero_grad()

            # Capture CUDA graphs after warmup if helper is provided
            if self.cuda_graph_helper is not None and i == cuda_graph_warmup_steps:
                self.cuda_graph_helper.create_cudagraphs()
                if padding_mask is not None:
                    # Eager warmup routed with a mask, so every graphed MoE router must have
                    # reserved a padding_mask graph input of the batch-first mask shape as the
                    # layer sees it: GPTModel scatters the mask along the sequence under
                    # sequence parallelism before the decoder block.
                    expected_shape = list(padding_mask.shape)
                    if args.sequence_parallel:
                        expected_shape[1] //= args.tensor_model_parallel_size
                    for layer in get_attr_wrapped_model(gpt_model[0], "decoder").layers:
                        if layer._moe_router_in_cuda_graph():
                            assert layer._te_cuda_graph_padding_mask_shape == tuple(
                                expected_shape
                            ), layer.layer_number

            gpt_model[0].set_is_first_microbatch()
            output = gpt_model[0].forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=labels,
                loss_mask=loss_mask,
                padding_mask=padding_mask,
            )

            # Check output shapes
            assert output.shape[0] == self.micro_batch_size
            assert output.shape[1] == self.seq_length // self.cp_size

            # Verify gradients
            loss = output.mean()
            loss.backward()

            for param in gpt_model[0].parameters():
                assert param.main_grad is not None

            update_successful, _, _ = optimizer.step()
            assert update_successful

            loss_list.append(loss.item())

        if self.cuda_graph_helper is not None and self.cuda_graph_helper.graphs_created():
            self.cuda_graph_helper.delete_cuda_graphs()
            self.cuda_graph_helper = None

        return torch.tensor(loss_list)

    @pytest.mark.flaky
    @pytest.mark.flaky_in_dev
    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("2.10.0")),
        reason="Partial CUDA graph UT support requires TransformerEngine version >= 2.10.0",
    )
    @pytest.mark.parametrize("ep_size", [1, 4])
    @pytest.mark.parametrize("moe_dropless_dispatcher", [False, True])
    @pytest.mark.parametrize(
        "moe_dispatcher_type",
        [
            "alltoall",
            "deepep",
            "hybridep",
            "ncclep",
            pytest.param("ncclep_fp8", marks=pytest.mark.launch_on_gb200),
        ],
    )
    def test_moe_partial_cudagraph(self, ep_size, moe_dropless_dispatcher, moe_dispatcher_type):
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=self.tp_size,
            context_parallel_size=self.cp_size,
            pipeline_model_parallel_size=1,
            expert_tensor_parallel_size=1 if ep_size > 1 else self.tp_size,
            expert_model_parallel_size=ep_size,
        )

        extra_kwargs = {}
        if moe_dispatcher_type == "deepep":
            if not is_deep_ep_available():
                pytest.skip("Deep EP is not available")
            extra_kwargs["moe_token_dispatcher_type"] = "flex"
            extra_kwargs["moe_flex_dispatcher_backend"] = "deepep"
        elif moe_dispatcher_type == "hybridep":
            if not is_hybrid_ep_available():
                pytest.skip("Hybrid EP is not available")
            extra_kwargs["moe_token_dispatcher_type"] = "flex"
            extra_kwargs["moe_flex_dispatcher_backend"] = "hybridep"
        elif moe_dispatcher_type == "ncclep":
            if not is_nccl_ep_available():
                pytest.skip("NCCL EP is not available")
            if ep_size < 2:
                pytest.skip("NCCL EP requires expert_model_parallel_size >= 2 (ep_bootstrap)")
            extra_kwargs["moe_token_dispatcher_type"] = "flex"
            extra_kwargs["moe_flex_dispatcher_backend"] = "ncclep"
        elif moe_dispatcher_type == "ncclep_fp8":
            if not is_nccl_ep_available():
                pytest.skip("NCCL EP is not available")
            if ep_size < 2:
                pytest.skip("NCCL EP requires expert_model_parallel_size >= 2 (ep_bootstrap)")
            if not is_nccl_ep_fp8_dispatch_available():
                pytest.skip(
                    "NCCL EP MXFP8 wire needs EpBuffer quant-recipe support and MXFP8 hardware"
                )
            extra_kwargs["moe_token_dispatcher_type"] = "flex"
            extra_kwargs["moe_flex_dispatcher_backend"] = "ncclep"
            # MXFP8 wire dtypes require the op-fuser grouped GEMM (it consumes the carrier).
            extra_kwargs["moe_grouped_gemm"] = True
            extra_kwargs["use_transformer_engine_op_fuser"] = True
            extra_kwargs["moe_dispatch_fwd_dtype"] = "mxfp8"
            extra_kwargs["moe_combine_bwd_dtype"] = "mxfp8"
        else:
            extra_kwargs["moe_token_dispatcher_type"] = moe_dispatcher_type
        if not moe_dropless_dispatcher:
            if moe_dispatcher_type in ("deepep", "ncclep", "ncclep_fp8"):
                pytest.skip(f"{moe_dispatcher_type} doesn't support drop&pad MoE")
            extra_kwargs["moe_expert_capacity_factor"] = 1.0
            extra_kwargs["moe_pad_expert_input_to_capacity"] = True

        loss_list_ref = self._run_test_helper(ep_size, "none", None, 0, **extra_kwargs)
        for cuda_graph_modules in [
            None,
            [CudaGraphModule.attn],
            [CudaGraphModule.moe],
            [CudaGraphModule.mlp, CudaGraphModule.moe_router],
            [
                CudaGraphModule.attn,
                CudaGraphModule.mlp,
                CudaGraphModule.moe_router,
                CudaGraphModule.moe_preprocess,
            ],
        ]:
            if (
                moe_dropless_dispatcher
                or moe_dispatcher_type in ("hybridep", "ncclep", "ncclep_fp8")
            ) and (cuda_graph_modules is None or CudaGraphModule.moe in cuda_graph_modules):
                # Dropless MoE or a dynamic-shape flex backend (Hybrid EP / NCCL EP) can't be
                # captured at the "moe" scope (the dispatch does a device-to-host sync). Skip;
                # the surrounding compute submodules are still graphed.
                continue
            cuda_graph_warmup_steps = 3
            loss_list = self._run_test_helper(
                ep_size,
                "transformer_engine",
                cuda_graph_modules,
                cuda_graph_warmup_steps,
                **extra_kwargs,
            )
            assert torch.equal(loss_list, loss_list_ref)

        if moe_dispatcher_type == "hybridep":
            reset_hybrid_ep_buffer()
        if moe_dispatcher_type in ("ncclep", "ncclep_fp8"):
            from megatron.core.transformer.moe.fused_a2a import nccl_ep_finalize

            nccl_ep_finalize()
        Utils.destroy_model_parallel()

    @pytest.mark.flaky
    @pytest.mark.flaky_in_dev
    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("2.10.0")),
        reason="Partial CUDA graph UT support requires TransformerEngine version >= 2.10.0",
    )
    @pytest.mark.parametrize(
        "moe_dispatcher_type,mlp_chunks",
        [("alltoall", 1), ("alltoall", 2), ("hybridep", 1), ("ncclep", 1)],
        ids=["alltoall", "alltoall-chunked", "hybridep", "ncclep"],
    )
    def test_moe_partial_cudagraph_padding_mask(self, moe_dispatcher_type, mlp_chunks):
        """Graphed routing must see the MoE padding mask exactly like eager routing.

        Eager warmup records the mask shape, TE capture reserves a padding_mask graph input for
        every graphed MoE router (whether or not attention is graphed too), and replay feeds the
        real mask. The loss trajectory must match the eager run bit for bit. With MLP chunking the
        layer splits the mask per chunk, so the reserved graph input must still be the whole-layer
        mask (checked at capture); that case graphs the whole layer, which is where the chunk loop
        runs inside the graph. Whole-layer graphs with MLP chunking are not bit-exact against
        eager even without a mask (pre-existing), so the chunked case only checks capture/replay.
        """
        ep_size = 4
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=self.tp_size,
            context_parallel_size=self.cp_size,
            pipeline_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            expert_model_parallel_size=ep_size,
        )

        extra_kwargs = {}
        if moe_dispatcher_type == "hybridep":
            if not is_hybrid_ep_available():
                pytest.skip("Hybrid EP is not available")
            extra_kwargs["moe_token_dispatcher_type"] = "flex"
            extra_kwargs["moe_flex_dispatcher_backend"] = "hybridep"
        elif moe_dispatcher_type == "ncclep":
            if not is_nccl_ep_available():
                pytest.skip("NCCL EP is not available")
            extra_kwargs["moe_token_dispatcher_type"] = "flex"
            extra_kwargs["moe_flex_dispatcher_backend"] = "ncclep"
        else:
            extra_kwargs["moe_token_dispatcher_type"] = moe_dispatcher_type
        if mlp_chunks > 1:
            # The chunked case graphs the whole layer, which a dropless dispatcher cannot do (its
            # dispatch syncs token counts to the host); use drop-and-pad for both runs.
            extra_kwargs["moe_expert_capacity_factor"] = 1.0
            extra_kwargs["moe_pad_expert_input_to_capacity"] = True

        # Batch-first mask matching input_ids: pad the tail of the second sample.
        seq_per_cp = self.seq_length // self.cp_size
        padding_mask = torch.zeros((self.micro_batch_size, seq_per_cp), dtype=torch.bool).cuda()
        padding_mask[1, seq_per_cp // 2 :] = True

        loss_list_ref = None
        if mlp_chunks == 1:
            loss_list_ref = self._run_test_helper(
                ep_size, "none", None, 0, padding_mask=padding_mask, **extra_kwargs
            )
        if mlp_chunks > 1:
            # Whole-layer graph: eager warmup chunks the MLP, capture must reserve the unchunked
            # [b, s] mask (a chunk-shaped input fails at capture with a mask/token-count mismatch).
            cuda_graph_modules_list = [None]
        else:
            cuda_graph_modules_list = [
                # Attention eager: replay used to reset kwargs and drop the mask.
                [CudaGraphModule.mlp, CudaGraphModule.moe_router],
                # Attention graphed: the mask reached TE but was not a captured input.
                [
                    CudaGraphModule.attn,
                    CudaGraphModule.mlp,
                    CudaGraphModule.moe_router,
                    CudaGraphModule.moe_preprocess,
                ],
            ]
        for cuda_graph_modules in cuda_graph_modules_list:
            loss_list = self._run_test_helper(
                ep_size,
                "transformer_engine",
                cuda_graph_modules,
                3,
                padding_mask=padding_mask,
                mlp_chunks_for_training=mlp_chunks,
                **extra_kwargs,
            )
            if loss_list_ref is not None:
                assert torch.equal(loss_list, loss_list_ref), cuda_graph_modules

        if moe_dispatcher_type == "hybridep":
            reset_hybrid_ep_buffer()
        if moe_dispatcher_type == "ncclep":
            from megatron.core.transformer.moe.fused_a2a import nccl_ep_finalize

            nccl_ep_finalize()
        Utils.destroy_model_parallel()

    @pytest.mark.flaky
    @pytest.mark.flaky_in_dev
    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("2.10.0")),
        reason="Partial CUDA graph UT support requires TransformerEngine version >= 2.10.0",
    )
    @pytest.mark.parametrize("moe_dispatcher_type", ["deepep", "ncclep"])
    def test_moe_router_cudagraph_fused_aux_scores(self, moe_dispatcher_type, monkeypatch):
        """moe_router_fused_aux_scores under a TE CUDA graph of moe_router, with and without
        moe_preprocess. Without it, replay hands the router outputs to the eager preprocessing
        as new tensors; the compact probs layout follows from the config, so the fused path
        stays on and the loss trajectory matches the eager run bit for bit."""
        from megatron.core.transformer.moe import moe_utils
        from megatron.core.transformer.moe.router import TopKRouter

        if not (
            moe_utils.fused_topk_with_aux_loss_scores is not None
            and moe_utils.fused_topk_with_score_function_supports_topk_indices
        ):
            pytest.skip("TE fused_topk_with_aux_loss_scores is not available")
        if moe_dispatcher_type == "deepep" and not is_deep_ep_available():
            pytest.skip("Deep EP is not available")
        if moe_dispatcher_type == "ncclep" and not is_nccl_ep_available():
            pytest.skip("NCCL EP is not available")
        ep_size = 4
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=self.tp_size,
            context_parallel_size=self.cp_size,
            pipeline_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            expert_model_parallel_size=ep_size,
        )
        fused_calls = []
        fused_routing = TopKRouter._fused_aux_scores_routing

        def counted_fused_routing(router, *args, **kwargs):
            fused_calls.append(True)
            return fused_routing(router, *args, **kwargs)

        monkeypatch.setattr(TopKRouter, "_fused_aux_scores_routing", counted_fused_routing)
        extra_kwargs = dict(
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend=moe_dispatcher_type,
            moe_router_fused_aux_scores=True,
            moe_aux_loss_coeff=1e-2,
        )

        loss_list_ref = self._run_test_helper(ep_size, "none", None, 0, **extra_kwargs)
        assert fused_calls
        for cuda_graph_modules in [
            [CudaGraphModule.mlp, CudaGraphModule.moe_router],
            [
                CudaGraphModule.attn,
                CudaGraphModule.mlp,
                CudaGraphModule.moe_router,
                CudaGraphModule.moe_preprocess,
            ],
        ]:
            fused_calls.clear()
            loss_list = self._run_test_helper(
                ep_size, "transformer_engine", cuda_graph_modules, 3, **extra_kwargs
            )
            assert fused_calls, cuda_graph_modules
            assert torch.equal(loss_list, loss_list_ref), cuda_graph_modules

        if moe_dispatcher_type == "ncclep":
            from megatron.core.transformer.moe.fused_a2a import nccl_ep_finalize

            nccl_ep_finalize()
        Utils.destroy_model_parallel()


_PARTIAL_MOE_GRAPH_MODULES = [
    CudaGraphModule.attn,
    CudaGraphModule.moe_router,
    CudaGraphModule.moe_preprocess,
]


def _hybrid_pair_forward_step(data_iterator, model):
    """Forward step returning the LM loss averaged over the unpadded tokens."""
    batch = next(data_iterator)
    output = model(
        input_ids=batch["input_ids"],
        position_ids=batch["position_ids"],
        attention_mask=None,
        labels=batch["labels"],
        padding_mask=batch["padding_mask"],
    )

    def loss_func(output_tensor):
        loss = (output_tensor.float() * batch["loss_mask"]).sum() / batch["loss_mask"].sum()
        return loss, {"loss": loss.detach().clone()}

    return output, loss_func


class TestHybridLayerPairCudaGraph:
    """cuda_graph_pair_hybrid_layers graphs each Hybrid mixer with the MoE or MLP layer after it.

    The GPU tests train one model twice in the same process, capturing TE graphs after an eager
    iteration: first with per-layer graphs, then, after deleting them and restoring the initial
    weights, with paired graphs. Deterministic kernels make the two runs comparable bit for bit.
    Per-layer graphs leave Hybrid MTP blocks eager, and pairing graphs their layers, so models with
    MTP also compare graphed with eager MTP layers.
    """

    seq_length = 128
    micro_batch_size = 2
    vocab_size = 256

    def setup_method(self, method):
        self.helpers = []
        MTPLossLoggingHelper.reset_metrics_tracker()

    def teardown_method(self, method):
        for helper in self.helpers:
            if helper.graphs_created():
                helper.delete_cuda_graphs()
        self.helpers = []
        reset_hybrid_ep_buffer()
        destroy_moe_metrics_tracker()
        MTPLossLoggingHelper.reset_metrics_tracker()
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()
        gc.collect()

    @staticmethod
    def _record_warnings(monkeypatch):
        logged = []
        monkeypatch.setattr(
            cuda_graphs_module,
            "log_single_rank",
            lambda logger, level, msg, *args, **kwargs: logged.append((level, msg)),
        )
        return logged

    @staticmethod
    def _record_stage_warnings(monkeypatch):
        """Record the warnings that TECudaGraphHelper logs once per pipeline stage."""
        warnings = []

        def record(*args, level, msg, **kwargs):
            if level == logging.WARNING:
                warnings.append(msg)

        monkeypatch.setattr(cuda_graphs_module, "log_on_each_pipeline_stage", record)
        return warnings

    @pytest.mark.single_rank
    @pytest.mark.parametrize(
        "cuda_graph_impl,pair", [("transformer_engine", False), ("local", True), ("none", True)]
    )
    def test_pairing_needs_the_flag_and_te_graphs(self, monkeypatch, cuda_graph_impl, pair):
        logged = self._record_warnings(monkeypatch)
        config = _base_cuda_graph_config(
            cuda_graph_impl=cuda_graph_impl, cuda_graph_pair_hybrid_layers=pair
        )
        assert not cuda_graphs_module._pair_hybrid_layers_enabled(config)
        assert not logged

    @pytest.mark.single_rank
    @pytest.mark.parametrize(
        "feature,value",
        [
            ("overlap_moe_expert_parallel_comm", True),
            ("delay_wgrad_compute", True),
            ("fine_grained_activation_offloading", True),
            ("sequence_packing_scheduler", "dp_balanced"),
            ("enable_mhc_connections", True),
            ("wide_residual", WideResidualConfig(num_streams=2)),
            ("context_parallel_size", 2),
        ],
    )
    def test_unsupported_feature_turns_pairing_off_with_a_warning(
        self, monkeypatch, feature, value
    ):
        logged = self._record_warnings(monkeypatch)
        config = _base_cuda_graph_config(
            cuda_graph_impl="transformer_engine", cuda_graph_pair_hybrid_layers=True
        )
        assert cuda_graphs_module._pair_hybrid_layers_enabled(config)
        # Set after construction: these features need more setup to validate, and the gate only
        # reads the field.
        setattr(config, feature, value)
        assert not cuda_graphs_module._pair_hybrid_layers_enabled(config)
        assert len(logged) == 1
        level, msg = logged[0]
        assert level == logging.WARNING and feature in msg

    @pytest.mark.single_rank
    @pytest.mark.parametrize(
        "cuda_graph_modules,features,blocking_feature",
        [
            # Partial MoE graphs end before the token dispatch, whatever the dispatcher.
            pytest.param(_PARTIAL_MOE_GRAPH_MODULES, {}, None, id="moe-router"),
            pytest.param(
                _PARTIAL_MOE_GRAPH_MODULES,
                {"moe_token_dispatcher_type": "flex", "moe_flex_dispatcher_backend": "hybridep"},
                None,
                id="moe-router-hybridep",
            ),
            # Each chunk's partial graph returns intermediate MoE tensors, which the chunk loop
            # cannot join.
            pytest.param(
                _PARTIAL_MOE_GRAPH_MODULES,
                {"mlp_chunks_for_training": 2},
                "mlp_chunks_for_training",
                id="moe-router-mlp-chunks",
            ),
            # A graph that runs the token dispatch needs static dispatch shapes, such as those of
            # drop-and-pad MoE; the chunk loop then runs inside the graph.
            pytest.param(
                [CudaGraphModule.attn, CudaGraphModule.moe],
                {
                    "moe_expert_capacity_factor": 1.0,
                    "moe_pad_expert_input_to_capacity": True,
                    "mlp_chunks_for_training": 2,
                },
                None,
                id="moe-drop-and-pad-mlp-chunks",
            ),
            pytest.param([], {}, "drop-and-pad", id="whole-layer-dropless"),
            # Virtual-expert load balancing, with which TransformerConfig also allows the moe scope.
            pytest.param(
                [CudaGraphModule.attn, CudaGraphModule.moe],
                {
                    "moe_token_dispatcher_type": "flex",
                    "moe_flex_dispatcher_backend": "hybridep",
                    "moe_virtual_expert_load_balance": True,
                },
                None,
                id="moe-virtual-experts",
            ),
            # The allgather dispatcher copies token counts to the host even with drop-and-pad.
            pytest.param(
                [],
                {
                    "moe_token_dispatcher_type": "allgather",
                    "moe_expert_capacity_factor": 1.0,
                    "moe_pad_expert_input_to_capacity": True,
                },
                "allgather",
                id="whole-layer-allgather-drop-and-pad",
            ),
        ],
    )
    def test_hybrid_mtp_moe_layers_need_a_capturable_graph_scope(
        self, cuda_graph_modules, features, blocking_feature
    ):
        config = _base_cuda_graph_config(cuda_graph_impl="transformer_engine")
        # Set after construction: these settings need more setup to validate, and the rule only
        # reads the fields.
        config.num_moe_experts = 4
        config.cuda_graph_modules = list(cuda_graph_modules)
        for name, value in features.items():
            setattr(config, name, value)
        blocking_features = cuda_graphs_module._hybrid_mtp_moe_blocking_features(config)
        if blocking_feature is None:
            assert blocking_features == []
        else:
            assert len(blocking_features) == 1 and blocking_feature in blocking_features[0]

    @pytest.mark.single_rank
    @pytest.mark.parametrize(
        "model_recipe,mtp_layer_recipe,expected_differences",
        [
            # Without FP8/FP4 training, neither the eager MTP block nor the graphs quantize.
            pytest.param({}, {"fp8": "e4m3", "fp8_recipe": "tensorwise"}, [], id="bf16-model"),
            pytest.param({"fp8": "e4m3", "fp8_recipe": "mxfp8"}, {}, [], id="same-recipe"),
            pytest.param(
                {"fp8": "e4m3", "fp8_recipe": "mxfp8"},
                {"fp8_recipe": "tensorwise"},
                ["fp8_recipe"],
                id="tensorwise-mtp-layer",
            ),
            # Inside the model's FP8 context, the BF16 rule cannot turn FP8 off for an MTP layer.
            pytest.param(
                {"fp8": "e4m3", "fp8_recipe": "mxfp8"},
                {"first_last_layers_bf16": True},
                [],
                id="bf16-first-last-layers",
            ),
            pytest.param(
                {"fp4": "e2m1"}, {"tp_only_amax_red": True}, ["tp_only_amax_red"], id="nvfp4-amax"
            ),
        ],
    )
    def test_hybrid_mtp_layers_need_the_model_recipe(
        self, model_recipe, mtp_layer_recipe, expected_differences
    ):
        config = _base_cuda_graph_config(cuda_graph_impl="transformer_engine")
        # Set after construction: FP8/FP4 need more setup to validate, and the rule only reads the
        # fields.
        for name, value in model_recipe.items():
            setattr(config, name, value)
        # Only the feed-forward layer of the MTP block sets its own recipe.
        mixer_config, partner_config = (TransformerConfig.from_config(config) for _ in range(2))
        for name, value in mtp_layer_recipe.items():
            setattr(partner_config, name, value)
        mtp_block = SimpleNamespace(layer_config_list=[mixer_config, partner_config])
        differences = cuda_graphs_module._hybrid_mtp_recipe_differences(mtp_block, config)
        assert differences == expected_differences

    def _setup_parallel_state(self, monkeypatch, num_microbatches, **parallel_sizes):
        """Initialize parallelism and return a counter of CUDA graph replays."""
        # Required by deterministic_mode for TE attention.
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(**parallel_sizes)
        model_parallel_cuda_manual_seed(123)
        # The MoE metrics tracker sizes its per-layer buffers at first use.
        destroy_moe_metrics_tracker()
        # The schedule copies its loss scale, of shape [1], into the MoE aux-loss scale once one
        # exists, and an earlier test that ran an MoE backward outside the schedule leaves a
        # scalar there. Start without one; monkeypatch puts the earlier scale back afterward.
        monkeypatch.setattr(MoEAuxLossAutoScaler, "main_loss_backward_scale", None)
        data_parallel_size = parallel_state.get_data_parallel_world_size()
        destroy_num_microbatches_calculator()
        init_num_microbatches_calculator(
            rank=0,
            global_batch_size=self.micro_batch_size * num_microbatches * data_parallel_size,
            micro_batch_size=self.micro_batch_size,
            data_parallel_size=data_parallel_size,
        )
        # A graphed callable replays one CUDA graph in forward and one in backward.
        replays = [0]
        replay = torch.cuda.CUDAGraph.replay

        def counting_replay(graph):
            replays[0] += 1
            return replay(graph)

        monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", counting_replay)
        return replays

    def _config(self, pattern, cuda_graph_modules, **overrides):
        config_kwargs = dict(
            # Decoder layers only: HybridModel takes the MTP depths from the "/" sections.
            num_layers=len(pattern.split("/")[0].replace("|", "")),
            hidden_size=128,
            num_attention_heads=4,
            num_query_groups=2,
            kv_channels=32,
            ffn_hidden_size=256,
            normalization="RMSNorm",
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            pipeline_dtype=torch.bfloat16,
            pipeline_model_parallel_size=parallel_state.get_pipeline_model_parallel_world_size(),
            virtual_pipeline_model_parallel_size=(
                parallel_state.get_virtual_pipeline_model_parallel_world_size()
            ),
            linear_conv_kernel_dim=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            is_hybrid_model=True,
            use_te_rng_tracker=True,
            # Deterministic kernels make the paired and per-layer runs comparable bit for bit.
            deterministic_mode=True,
            gdn_kernel_backend="torch",
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=cuda_graph_modules,
            cuda_graph_warmup_steps=1,
        )
        if "E" in pattern:
            config_kwargs.update(
                num_moe_experts=4,
                moe_ffn_hidden_size=128,
                moe_shared_expert_intermediate_size=128,
                moe_router_topk=2,
                moe_router_dtype="fp32",
                moe_router_load_balancing_type="aux_loss",
                moe_aux_loss_coeff=1e-2,
                moe_grouped_gemm=True,
                moe_permute_fusion=True,
                moe_token_dispatcher_type="alltoall",
            )
        config_kwargs.update(overrides)
        return TransformerConfig(**config_kwargs)

    def _build_models(self, config, pattern, hybrid_layer_config_list=None, ddp_config=None):
        """Build one DDP-wrapped HybridModel per virtual pipeline stage of this rank.

        The model takes its layers from hybrid_layer_config_list if given, else from pattern. The
        DDP config defaults to FP32 gradient reduction without overlap.
        """
        vpp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()
        models = []
        for vp_stage in range(vpp_size) if vpp_size else [None]:
            model = HybridModel(
                config=config,
                hybrid_stack_spec=hybrid_stack_spec,
                vocab_size=self.vocab_size,
                max_sequence_length=self.seq_length,
                hybrid_layer_pattern=pattern if hybrid_layer_config_list is None else None,
                pre_process=parallel_state.is_pipeline_first_stage(
                    ignore_virtual=False, vp_stage=vp_stage
                ),
                post_process=parallel_state.is_pipeline_last_stage(
                    ignore_virtual=False, vp_stage=vp_stage
                ),
                position_embedding_type="rope",
                vp_stage=vp_stage,
                hybrid_layer_config_list=hybrid_layer_config_list,
            ).cuda()
            if ddp_config is None:
                ddp_config = DistributedDataParallelConfig(grad_reduce_in_fp32=True)
            models.append(DistributedDataParallel(config, ddp_config, model))
        return models

    def _batches(self, num_microbatches, padding):
        generator = torch.Generator(device="cuda").manual_seed(7)
        batches = []
        for _ in range(num_microbatches):
            tokens = torch.randint(
                0,
                self.vocab_size,
                (self.micro_batch_size, self.seq_length + 1),
                device="cuda",
                generator=generator,
            )
            padding_mask = torch.zeros(
                self.micro_batch_size, self.seq_length, dtype=torch.bool, device="cuda"
            )
            if padding:
                padding_mask[-1, self.seq_length // 2 :] = True
            batches.append(
                {
                    "input_ids": tokens[:, :-1].contiguous(),
                    "labels": tokens[:, 1:].contiguous(),
                    "position_ids": torch.arange(self.seq_length, device="cuda").repeat(
                        self.micro_batch_size, 1
                    ),
                    "padding_mask": padding_mask if padding else None,
                    "loss_mask": (~padding_mask).float(),
                }
            )
        return batches

    @staticmethod
    def _named_parameters(models):
        for chunk, model in enumerate(models):
            for name, param in model.module.named_parameters():
                yield f"{chunk}.{name}", param

    def _forward_backward(self, models, batches, forward_only=False):
        iterators = [iter(batches) for _ in models]
        losses = get_forward_backward_func()(
            forward_step_func=_hybrid_pair_forward_step,
            data_iterator=iterators if len(iterators) > 1 else iterators[0],
            model=models,
            num_microbatches=len(batches),
            seq_length=self.seq_length,
            micro_batch_size=self.micro_batch_size,
            forward_only=forward_only,
        )
        return [output["loss"] for output in losses]

    def _train(self, models, config, batches, replays, pair):
        """Run an eager iteration, capture TE graphs, then run two graphed iterations.

        Each iteration ends with an SGD step. Returns the helper and, per iteration, the losses,
        the MTP losses, the main_grad of every parameter and the number of graph replays.
        """
        config.cuda_graph_pair_hybrid_layers = pair
        helper = TECudaGraphHelper(
            model=models,
            config=config,
            seq_length=self.seq_length,
            micro_batch_size=self.micro_batch_size,
        )
        self.helpers.append(helper)
        record = {"loss": [], "mtp_loss": [], "grads": [], "replays": []}
        for iteration in range(3):
            if iteration == config.cuda_graph_warmup_steps:
                helper.create_cudagraphs()
                # TE wraps the __call__ of each captured class in an autocast while it captures. A
                # wrapper left on a class would turn FP8/FP4 off in its layers that the capture did
                # not graph on their own, such as paired feed-forward layers and eager MTP layers.
                wrapped = [
                    layer_class.__name__
                    for layer_class in (
                        TransformerLayer,
                        MoETransformerLayer,
                        MLPLayer,
                        _TECudaGraphLayerPair,
                    )
                    if "__call__" in vars(layer_class)
                ]
                assert not wrapped, f"TE autocast wrappers left on {wrapped}"
            for model in models:
                model.zero_grad_buffer()
            replays[0] = 0
            record["loss"].append(self._forward_backward(models, batches))
            record["replays"].append(replays[0])
            # The MTP loss of each depth, summed over the microbatches (on the stage with MTP).
            mtp_loss = MTPLossLoggingHelper.tracker.get("loss_values")
            record["mtp_loss"].append(None if mtp_loss is None else mtp_loss.clone())
            MTPLossLoggingHelper.clean_metrics_in_tracker()
            record["grads"].append(
                {name: param.main_grad.clone() for name, param in self._named_parameters(models)}
            )
            with torch.no_grad():
                for _, param in self._named_parameters(models):
                    param.add_(param.main_grad.to(param.dtype), alpha=-1e-2)
        return helper, record

    def _train_with_param_gather(self, models, config, batches, replays, pair):
        """Train as _train does, with a distributed optimizer that overlaps its param all-gather.

        The models must overlap the parameter all-gather with forward compute. As in training,
        the forward pre-hooks that wait for each module's all-gather are off for the eager
        iteration and the capture; afterwards the graphed modules' hooks run manually, before the
        graph replays. The record of _train has two more entries: "manual_hooks", per decoder
        layer, the modules whose hooks the layer runs before it replays, and "hook_calls", per
        iteration, (graph replays so far, module) for each manual hook call.
        """
        config.cuda_graph_pair_hybrid_layers = pair
        helper = TECudaGraphHelper(
            model=models,
            config=config,
            seq_length=self.seq_length,
            micro_batch_size=self.micro_batch_size,
        )
        self.helpers.append(helper)
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="adam",
                lr=1e-3,
                bf16=True,
                use_distributed_optimizer=True,
                overlap_param_gather=True,
                clip_grad=0.0,
                weight_decay=0.0,
            ),
            models,
            use_gloo_process_groups=False,
        )
        module_names = {
            module: f"{chunk}.{name}"
            for chunk, model in enumerate(models)
            for name, module in model.module.named_modules()
        }
        layers = [
            layer for model in models for layer in get_attr_wrapped_model(model, "decoder").layers
        ]
        hook_calls = []

        def recording_hook_factory(make_hook):
            def make_recording_hook():
                hook = make_hook()

                def recording_hook(module, *args):
                    hook_calls.append((replays[0], module_names[module]))
                    return hook(module, *args)

                return recording_hook

            return make_recording_hook

        record = {"loss": [], "mtp_loss": [], "grads": [], "replays": [], "hook_calls": []}
        for model in models:
            model.disable_forward_pre_hook(param_sync=False)
        for iteration in range(3):
            if iteration == config.cuda_graph_warmup_steps:
                helper.create_cudagraphs()
                for model in models:
                    model.enable_forward_pre_hook()
                with pytest.MonkeyPatch.context() as patch:
                    for model in models:
                        patch.setattr(
                            model,
                            "_make_forward_pre_hook",
                            recording_hook_factory(model._make_forward_pre_hook),
                        )
                    helper.cuda_graph_set_manual_hooks()
                record["manual_hooks"] = [
                    [module_names[module] for _, (module,) in layer.te_cuda_graph_manual_hooks]
                    for layer in layers
                ]
            for model in models:
                model.zero_grad_buffer()
            optimizer.zero_grad()
            replays[0] = 0
            hook_calls.clear()
            record["loss"].append(self._forward_backward(models, batches))
            record["replays"].append(replays[0])
            record["hook_calls"].append(list(hook_calls))
            for model in models:
                model.finish_grad_sync()
            mtp_loss = MTPLossLoggingHelper.tracker.get("loss_values")
            record["mtp_loss"].append(None if mtp_loss is None else mtp_loss.clone())
            MTPLossLoggingHelper.clean_metrics_in_tracker()
            record["grads"].append(
                {name: param.main_grad.clone() for name, param in self._named_parameters(models)}
            )
            update_successful, _, _ = optimizer.step()
            assert update_successful
        return helper, record

    def _restore(self, models, params):
        with torch.no_grad():
            for name, param in self._named_parameters(models):
                param.copy_(params[name])

    @staticmethod
    def _assert_bitwise_equal(paired, unpaired):
        for iteration in range(len(unpaired["loss"])):
            paired_losses, unpaired_losses = paired["loss"][iteration], unpaired["loss"][iteration]
            assert len(paired_losses) == len(unpaired_losses)
            for paired_loss, unpaired_loss in zip(paired_losses, unpaired_losses):
                assert torch.equal(
                    paired_loss, unpaired_loss
                ), f"iteration {iteration}: loss {paired_loss.item()!r} != {unpaired_loss.item()!r}"
            paired_mtp = paired["mtp_loss"][iteration]
            unpaired_mtp = unpaired["mtp_loss"][iteration]
            assert (paired_mtp is None) == (unpaired_mtp is None)
            assert paired_mtp is None or torch.equal(
                paired_mtp, unpaired_mtp
            ), f"iteration {iteration}: MTP loss {paired_mtp.tolist()} != {unpaired_mtp.tolist()}"
            paired_grads, unpaired_grads = paired["grads"][iteration], unpaired["grads"][iteration]
            assert paired_grads.keys() == unpaired_grads.keys()
            mismatched = [
                name
                for name, grad in paired_grads.items()
                if not torch.equal(grad, unpaired_grads[name])
            ]
            assert not mismatched, f"iteration {iteration}: main_grad differs for {mismatched}"

    def _eval_losses(self, models, batches, replays):
        """Return the evaluation losses, checking that no CUDA graph replays."""
        for model in models:
            model.eval()
        replays[0] = 0
        with torch.no_grad():
            losses = self._forward_backward(models, batches, forward_only=True)
        assert replays[0] == 0
        for model in models:
            model.train()
        return losses

    def _assert_partner_needs_its_mixer(self, models, pair):
        """A paired feed-forward layer replays only right after its mixer, on its output."""
        hidden_states = torch.zeros(
            self.seq_length,
            self.micro_batch_size,
            pair.mixer.config.hidden_size,
            dtype=torch.bfloat16,
            device="cuda",
        )
        rotary_pos_emb = models[0].module.rotary_pos_emb(self.seq_length)
        with torch.no_grad():
            with pytest.raises(RuntimeError, match="right after its mixer"):
                pair.partner(hidden_states, attention_mask=None)
            mixer_output, _ = pair.mixer(
                hidden_states, attention_mask=None, rotary_pos_emb=rotary_pos_emb
            )
            with pytest.raises(RuntimeError, match="right after its mixer"):
                pair.partner(mixer_output.clone(), attention_mask=None)

    @pytest.mark.single_rank
    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("2.10.0")),
        reason="Partial CUDA graph UT support requires TransformerEngine version >= 2.10.0",
    )
    @pytest.mark.parametrize(
        # expected_pairs: which callables of the paired run are pairs; None when all of them are.
        "pattern,cuda_graph_modules,overrides,padding,expected_pairs",
        [
            pytest.param("GE*E", _PARTIAL_MOE_GRAPH_MODULES, {}, False, None, id="moe-router"),
            pytest.param(
                "*E*E", _PARTIAL_MOE_GRAPH_MODULES, {}, True, None, id="moe-router-padding"
            ),
            pytest.param(
                "GE*E/*E", _PARTIAL_MOE_GRAPH_MODULES, {}, True, None, id="moe-router-mtp-padding"
            ),
            pytest.param(
                "GE*E",
                _PARTIAL_MOE_GRAPH_MODULES,
                {"moe_token_dispatcher_type": "flex", "moe_flex_dispatcher_backend": "hybridep"},
                True,
                None,
                id="moe-router-hybridep-padding",
            ),
            pytest.param(
                "GE*E",
                [CudaGraphModule.attn, CudaGraphModule.moe],
                {"moe_expert_capacity_factor": 1.0, "moe_pad_expert_input_to_capacity": True},
                False,
                None,
                id="moe-drop-and-pad",
            ),
            pytest.param(
                "G-*-", [CudaGraphModule.attn, CudaGraphModule.mlp], {}, False, None, id="dense-mlp"
            ),
            pytest.param(
                "GE*E",
                _PARTIAL_MOE_GRAPH_MODULES,
                # The mixers return FP32 residuals; the MoE layers' own graphs take BF16 inputs.
                {"fp32_residual_connection": True},
                False,
                None,
                id="moe-router-fp32-residual",
            ),
            pytest.param(
                "GE*E/*E",
                _PARTIAL_MOE_GRAPH_MODULES,
                # MXFP8 needs GDN projection widths that are multiples of 32.
                {"fp8": "e4m3", "fp8_recipe": "mxfp8", "linear_num_value_heads": 16},
                False,
                None,
                id="moe-router-mtp-mxfp8",
                marks=pytest.mark.launch_on_gb200,
            ),
            pytest.param(
                "GE*EGE*E/*E",
                _PARTIAL_MOE_GRAPH_MODULES,
                {
                    "fp8": "e4m3",
                    "fp8_recipe": "mxfp8",
                    "first_last_layers_bf16": True,
                    "linear_num_value_heads": 16,
                },
                False,
                # The BF16 first and last layers keep their own graphs, and so do their FP8
                # neighbors, so one capture holds both pairs and single layers. The MTP layers,
                # which run under the MTP block's FP8 setting, still pair.
                [False, False, True, True, False, False, True],
                id="moe-router-mtp-mxfp8-bf16-first-last-layers",
                marks=pytest.mark.launch_on_gb200,
            ),
        ],
    )
    def test_paired_graphs_match_per_layer_graphs(
        self, monkeypatch, pattern, cuda_graph_modules, overrides, padding, expected_pairs
    ):
        if overrides.get("moe_flex_dispatcher_backend") == "hybridep":
            if not is_hybrid_ep_available():
                pytest.skip("Hybrid EP is not available")
            # Expert parallelism is 1: one rank per HybridEP NVLink domain.
            monkeypatch.setenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", "1")
            monkeypatch.setenv("USE_MNNVL", "0")
        if overrides.get("fp8_recipe") == "mxfp8" and not mxfp8_available:
            pytest.skip("MXFP8 is not supported on this GPU")
        replays = self._setup_parallel_state(monkeypatch, num_microbatches=1)
        # As in training, keep autograd work off the default stream for TE graph capture.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            config = self._config(pattern, cuda_graph_modules, **overrides)
            models = self._build_models(config, pattern)
            batches = self._batches(num_microbatches=1, padding=padding)
            initial_params = {
                name: param.detach().clone() for name, param in self._named_parameters(models)
            }
            parameter_names = list(initial_params)
            state_dict_keys = list(models[0].state_dict())

            unpaired_helper, unpaired = self._train(models, config, batches, replays, pair=False)
            unpaired_eval_losses = self._eval_losses(models, batches, replays)
            unpaired_helper.delete_cuda_graphs()

            # Graph the same model again with pairing, from the same initial weights.
            self._restore(models, initial_params)
            paired_helper, paired = self._train(models, config, batches, replays, pair=True)

            # Unless expected_pairs says otherwise, every mixer is paired with the layer after it:
            # half the callables and replays. The layers of the MTP block, eager with per-layer
            # graphs, form one more pair.
            num_decoder_layers = len(pattern.split("/")[0])
            num_layers = len(pattern.replace("/", ""))
            if expected_pairs is None:
                expected_pairs = [True] * (num_layers // 2)
            paired_callables = paired_helper.flattened_callables
            assert not any(
                isinstance(c, _TECudaGraphLayerPair) for c in unpaired_helper.flattened_callables
            )
            assert len(unpaired_helper.flattened_callables) == num_decoder_layers
            is_pair = [isinstance(c, _TECudaGraphLayerPair) for c in paired_callables]
            assert is_pair == expected_pairs
            assert sum(paired_helper.flattened_callables_is_mtp) == (
                (num_layers - num_decoder_layers) // 2
            )
            # One forward and one backward replay per graphed callable.
            assert unpaired["replays"] == [0, 2 * num_decoder_layers, 2 * num_decoder_layers]
            assert paired["replays"] == [0, 2 * len(expected_pairs), 2 * len(expected_pairs)]
            self._assert_bitwise_equal(paired, unpaired)
            # The pairs are not part of the model.
            assert [name for name, _ in self._named_parameters(models)] == parameter_names
            assert list(models[0].state_dict()) == state_dict_keys
            # Evaluation runs every layer eagerly.
            paired_eval_losses = self._eval_losses(models, batches, replays)
            assert torch.equal(torch.stack(paired_eval_losses), torch.stack(unpaired_eval_losses))

            first_pair = next(c for c in paired_callables if isinstance(c, _TECudaGraphLayerPair))
            self._assert_partner_needs_its_mixer(models, first_pair)
            paired_helper.delete_cuda_graphs()
            # A helper without pairing removes the links of the deleted pairs.
            config.cuda_graph_pair_hybrid_layers = False
            self.helpers.append(
                TECudaGraphHelper(
                    model=models,
                    config=config,
                    seq_length=self.seq_length,
                    micro_batch_size=self.micro_batch_size,
                )
            )
            decoder = get_attr_wrapped_model(models[0], "decoder")
            mtp = getattr(models[0].module, "mtp", None)
            mtp_layers = [
                layer
                for depth in getattr(mtp, "layers", ())
                for layer in depth.mtp_model_layer.layers
            ]
            assert all(
                layer._te_cuda_graph_pair_link is None for layer in [*decoder.layers, *mtp_layers]
            )
        torch.cuda.current_stream().wait_stream(stream)

    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("2.10.0")),
        reason="Partial CUDA graph UT support requires TransformerEngine version >= 2.10.0",
    )
    @pytest.mark.parametrize(
        "vpp_size,pattern,expected_callables",
        [
            # Per pipeline rank: (per-layer, paired) graphed callables of each model chunk.
            # Stage 0 holds "GE*" and stage 1 "EGE*E": pairs never cross the stage boundary.
            pytest.param(None, "GE*|EGE*E", {0: ([3], [2]), 1: ([5], [3])}, id="pp2"),
            # Stage 0 holds chunks "GE" and "EGE", stage 1 holds "*E*" and "*E".
            pytest.param(
                2, "GE|*E*|EGE|*E", {0: ([2, 3], [1, 2]), 1: ([3, 2], [2, 1])}, id="pp2-vpp2"
            ),
            # The last chunk also holds the MTP block "*E", which pairing graphs as one more pair.
            pytest.param(
                2, "GE|*E*|EGE|*E/*E", {0: ([2, 3], [1, 2]), 1: ([3, 2], [2, 2])}, id="pp2-vpp2-mtp"
            ),
        ],
    )
    def test_paired_graphs_match_per_layer_graphs_with_pipelining(
        self, monkeypatch, vpp_size, pattern, expected_callables
    ):
        if Utils.world_size < 2 or Utils.world_size % 2:
            pytest.skip("Pipeline parallelism of 2 needs an even number of ranks")
        num_microbatches = 4
        replays = self._setup_parallel_state(
            monkeypatch,
            num_microbatches,
            pipeline_model_parallel_size=2,
            virtual_pipeline_model_parallel_size=vpp_size,
        )
        unpaired_counts, paired_counts = expected_callables[
            parallel_state.get_pipeline_model_parallel_rank()
        ]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            config = self._config(pattern, _PARTIAL_MOE_GRAPH_MODULES)
            models = self._build_models(config, pattern)
            batches = self._batches(num_microbatches, padding=False)
            initial_params = {
                name: param.detach().clone() for name, param in self._named_parameters(models)
            }
            unpaired_helper, unpaired = self._train(models, config, batches, replays, pair=False)
            unpaired_helper.delete_cuda_graphs()
            self._restore(models, initial_params)
            paired_helper, paired = self._train(models, config, batches, replays, pair=True)

            for helper, record, counts in (
                (unpaired_helper, unpaired, unpaired_counts),
                (paired_helper, paired, paired_counts),
            ):
                assert [len(callables) for callables in helper.callables_per_chunk] == counts
                # One graph per callable and microbatch, each replayed in forward and backward.
                assert record["replays"] == [0] + [2 * sum(counts) * num_microbatches] * 2
            self._assert_bitwise_equal(paired, unpaired)
            paired_helper.delete_cuda_graphs()
        torch.cuda.current_stream().wait_stream(stream)

    @pytest.mark.single_rank
    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("2.10.0")),
        reason="Partial CUDA graph UT support requires TransformerEngine version >= 2.10.0",
    )
    @pytest.mark.parametrize(
        # The layers of "*E*E/*E" are numbered over the decoder, then the MTP block. Each layer in
        # eager_layers turns TE graphs off in its own layer config. expected_callables lists the
        # layers that each graphed callable of the paired run captures.
        "eager_layers,expected_callables",
        [
            # The MoE layers after the eager mixers keep their own graphs. As with per-layer
            # graphs, the eager layers are not graphed.
            pytest.param((0, 4), [(1,), (2, 3), (5,)], id="mixers"),
            # The mixer before the eager MTP MoE layer keeps its own graph.
            pytest.param((5,), [(0, 1), (2, 3), (4,)], id="mtp-moe-layer"),
        ],
    )
    def test_layers_without_te_graphs_are_not_paired(
        self, monkeypatch, eager_layers, expected_callables
    ):
        pattern = "*E*E/*E"
        replays = self._setup_parallel_state(monkeypatch, num_microbatches=1)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            config = self._config(pattern, _PARTIAL_MOE_GRAPH_MODULES)
            decoder_pattern, mtp_pattern = pattern.split("/")
            decoder_configs = validate_segment_layers(decoder_pattern, config)
            mtp_configs = validate_segment_layers(mtp_pattern, config)
            layer_configs = [*decoder_configs, *mtp_configs]
            for index in eager_layers:
                layer_configs[index].cuda_graph_impl = "none"
            models = self._build_models(
                config, pattern, hybrid_layer_config_list=[*decoder_configs, MTPSplit, *mtp_configs]
            )
            layers = [
                *get_attr_wrapped_model(models[0], "decoder").layers,
                *models[0].module.mtp.layers[0].mtp_model_layer.layers,
            ]
            batches = self._batches(num_microbatches=1, padding=False)
            initial_params = {
                name: param.detach().clone() for name, param in self._named_parameters(models)
            }
            unpaired_helper, unpaired = self._train(models, config, batches, replays, pair=False)
            unpaired_helper.delete_cuda_graphs()
            self._restore(models, initial_params)
            paired_helper, paired = self._train(models, config, batches, replays, pair=True)

            def captured_layers(helper):
                """The indices into layers of the layers that each graphed callable captures."""
                return [
                    (
                        (layers.index(c.mixer), layers.index(c.partner))
                        if isinstance(c, _TECudaGraphLayerPair)
                        else (layers.index(c),)
                    )
                    for c in helper.flattened_callables
                ]

            # Per-layer graphs capture every decoder layer that keeps TE graphs and leave the MTP
            # block eager.
            assert captured_layers(unpaired_helper) == [
                (index,) for index in range(len(decoder_configs)) if index not in eager_layers
            ]
            assert captured_layers(paired_helper) == expected_callables
            assert paired_helper.flattened_callables_is_mtp == [
                c[0] >= len(decoder_configs) for c in expected_callables
            ]
            # Layers without TE graphs do not even set up the TE graph state.
            assert all(
                getattr(layers[index], "_te_cuda_graph_pair_link", None) is None
                for index in eager_layers
            )
            # One forward and one backward replay per graphed callable.
            for helper, record in ((unpaired_helper, unpaired), (paired_helper, paired)):
                num_replayed = len(helper.flattened_callables)
                assert record["replays"] == [0, 2 * num_replayed, 2 * num_replayed]
            self._assert_bitwise_equal(paired, unpaired)
            paired_helper.delete_cuda_graphs()
        torch.cuda.current_stream().wait_stream(stream)

    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("2.10.0")),
        reason="Partial CUDA graph UT support requires TransformerEngine version >= 2.10.0",
    )
    def test_paired_graphs_run_the_param_gather_hooks_of_both_layers(self, monkeypatch):
        """With the distributed optimizer's overlapped parameter all-gather, the mixer of a pair
        runs the forward pre-hooks of both layers' graphed modules before it launches the graph,
        so the pair trains like per-layer graphs."""
        pattern = "*E*E"
        replays = self._setup_parallel_state(monkeypatch, num_microbatches=1)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            config = self._config(pattern, _PARTIAL_MOE_GRAPH_MODULES)
            # One bucket per parameter, so only a module's own hook waits for its all-gather.
            models = self._build_models(
                config,
                pattern,
                ddp_config=DistributedDataParallelConfig(
                    grad_reduce_in_fp32=True,
                    use_distributed_optimizer=True,
                    overlap_grad_reduce=True,
                    overlap_param_gather=True,
                    bucket_size=1,
                ),
            )
            batches = self._batches(num_microbatches=1, padding=False)
            initial_params = {
                name: param.detach().clone() for name, param in self._named_parameters(models)
            }
            unpaired_helper, unpaired = self._train_with_param_gather(
                models, config, batches, replays, pair=False
            )
            unpaired_helper.delete_cuda_graphs()
            self._restore(models, initial_params)
            paired_helper, paired = self._train_with_param_gather(
                models, config, batches, replays, pair=True
            )

            callables = paired_helper.flattened_callables
            assert [isinstance(c, _TECudaGraphLayerPair) for c in callables] == [True, True]
            # The hooks that each layer runs with per-layer graphs. The MoE layers' router is
            # graphed, so they have hooks of their own.
            layer_hooks = unpaired["manual_hooks"]
            assert all(layer_hooks)
            assert any(name.endswith("decoder.layers.1.mlp.router") for name in layer_hooks[1])
            # A pair's mixer runs the hooks of both layers, and its feed-forward layer runs none.
            pair_hooks = [layer_hooks[0] + layer_hooks[1], layer_hooks[2] + layer_hooks[3]]
            assert paired["manual_hooks"] == [pair_hooks[0], [], pair_hooks[1], []]
            # Each graphed iteration calls every hook once, before the forward replay of the graph
            # that covers its module: the k-th graphed callable's hooks see k replays.
            for record, callable_hooks in ((unpaired, layer_hooks), (paired, pair_hooks)):
                calls = [(k, name) for k, names in enumerate(callable_hooks) for name in names]
                assert record["hook_calls"] == [[], calls, calls]
            assert unpaired["replays"] == [0, 8, 8]
            assert paired["replays"] == [0, 4, 4]
            self._assert_bitwise_equal(paired, unpaired)
            paired_helper.delete_cuda_graphs()
            # Deleting the graphs drops the hooks of both layers of each pair.
            decoder = get_attr_wrapped_model(models[0], "decoder")
            assert [len(layer.te_cuda_graph_manual_hooks) for layer in decoder.layers] == [0] * 4
        torch.cuda.current_stream().wait_stream(stream)

    @pytest.mark.single_rank
    @pytest.mark.parametrize(
        "pattern,overrides,expected_pairs,blocking_feature",
        [
            # The BF16 first and last layers split both decoder pairs, but every MTP layer runs
            # under the MTP block's FP8 setting, so the MTP layers still pair.
            pytest.param(
                "GE*E/*E",
                {
                    "fp8": "e4m3",
                    "fp8_recipe": "tensorwise",
                    "first_last_layers_bf16": True,
                    "num_layers_at_start_in_bf16": 1,
                    "num_layers_at_end_in_bf16": 1,
                    # FP8 needs GDN projection widths that are multiples of 16.
                    "linear_num_value_heads": 16,
                },
                [False, False, False, False, True],
                None,
                id="fp8-bf16-first-last-layers",
            ),
            # TE graphs would capture the MTP layers in FP8.
            pytest.param(
                "GE*E/*E",
                {
                    "fp8": "e4m3",
                    "fp8_recipe": "tensorwise",
                    "keep_mtp_in_bf16": True,
                    "linear_num_value_heads": 16,
                },
                [True, True],
                "keep_mtp_in_bf16",
                id="keep-mtp-in-bf16",
            ),
            # The MTP block runs once per depth, a graph holds the activations of one call.
            pytest.param(
                "GE*E/*E/*E",
                {"mtp_use_repeated_layer": True},
                [True, True],
                "mtp_use_repeated_layer",
                id="repeated-mtp-layer",
            ),
            # The BF16 graph inputs would round the FP32 residual stream of the MTP layers.
            pytest.param(
                "GE*E/*E",
                {"fp32_residual_connection": True},
                [True, True],
                "fp32_residual_connection",
                id="fp32-residual-connection",
            ),
        ],
    )
    def test_which_hybrid_mtp_layers_are_graphed(
        self, monkeypatch, pattern, overrides, expected_pairs, blocking_feature
    ):
        if "fp8" in overrides and not fp8_available:
            pytest.skip("FP8 is not supported on this GPU")
        self._setup_parallel_state(monkeypatch, num_microbatches=1)
        config = self._config(
            pattern, _PARTIAL_MOE_GRAPH_MODULES, cuda_graph_pair_hybrid_layers=True, **overrides
        )
        models = self._build_models(config, pattern)
        logged = self._record_warnings(monkeypatch)
        helper = TECudaGraphHelper(
            model=models,
            config=config,
            seq_length=self.seq_length,
            micro_batch_size=self.micro_batch_size,
        )
        self.helpers.append(helper)
        callables = helper.flattened_callables
        assert [isinstance(c, _TECudaGraphLayerPair) for c in callables] == expected_pairs
        # The MTP block is graphed as one pair, or stays eager with a warning.
        num_mtp_callables = 1 if blocking_feature is None else 0
        assert helper.flattened_callables_is_mtp == (
            [False] * (len(callables) - num_mtp_callables) + [True] * num_mtp_callables
        )
        if blocking_feature is None:
            assert not logged
        else:
            assert len(logged) == 1 and blocking_feature in logged[0][1]

    @pytest.mark.single_rank
    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("2.10.0")),
        reason="Partial CUDA graph UT support requires TransformerEngine version >= 2.10.0",
    )
    @pytest.mark.parametrize(
        "cuda_graph_modules,overrides,mtp_moe_overrides,expected_pairs,blocking_feature",
        [
            # The partial MoE graph of each MLP chunk would return intermediate MoE tensors, which
            # the chunk loop cannot join. The decoder's MLP layer is not in these graph scopes.
            pytest.param(
                _PARTIAL_MOE_GRAPH_MODULES,
                {"mlp_chunks_for_training": 2},
                {},
                [False, False],
                "mlp_chunks_for_training",
                id="moe-router-mlp-chunks",
            ),
            # Only the MTP MoE layer's own config, from a hybrid_layer_config_list, sets the MLP
            # chunks, and the layer's capture reads that config.
            pytest.param(
                _PARTIAL_MOE_GRAPH_MODULES,
                {},
                {"mlp_chunks_for_training": 2},
                [False, False],
                "mlp_chunks_for_training",
                id="mtp-moe-layer-config-mlp-chunks",
            ),
            # A whole-layer graph would run the token dispatch, and the allgather dispatcher
            # copies token counts to the host, which a capture cannot do.
            pytest.param(
                [],
                {"moe_token_dispatcher_type": "allgather"},
                {},
                [True, False],
                "allgather",
                id="whole-layer-allgather",
            ),
        ],
    )
    def test_uncapturable_hybrid_mtp_moe_layer_stays_eager(
        self,
        monkeypatch,
        cuda_graph_modules,
        overrides,
        mtp_moe_overrides,
        expected_pairs,
        blocking_feature,
    ):
        """In "*-/*E" only the MTP block has an MoE layer, which per-layer graphs leave eager.

        Pairing keeps that layer eager when the graph scope of its own config cannot be captured,
        graphs the MTP mixer on its own, and trains bit for bit like per-layer graphs.
        """
        pattern = "*-/*E"
        replays = self._setup_parallel_state(monkeypatch, num_microbatches=1)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            config = self._config(pattern, cuda_graph_modules, **overrides)
            hybrid_layer_config_list = None
            if mtp_moe_overrides:
                decoder_pattern, mtp_pattern = pattern.split("/")
                mtp_configs = validate_segment_layers(mtp_pattern, config)
                for name, value in mtp_moe_overrides.items():
                    setattr(mtp_configs[-1], name, value)
                hybrid_layer_config_list = [
                    *validate_segment_layers(decoder_pattern, config),
                    MTPSplit,
                    *mtp_configs,
                ]
            models = self._build_models(
                config, pattern, hybrid_layer_config_list=hybrid_layer_config_list
            )
            batches = self._batches(num_microbatches=1, padding=False)
            initial_params = {
                name: param.detach().clone() for name, param in self._named_parameters(models)
            }
            unpaired_helper, unpaired = self._train(models, config, batches, replays, pair=False)
            unpaired_helper.delete_cuda_graphs()
            self._restore(models, initial_params)
            stage_warnings = self._record_stage_warnings(monkeypatch)
            paired_helper, paired = self._train(models, config, batches, replays, pair=True)

            mtp_mixer, mtp_moe_layer = models[0].module.mtp.layers[0].mtp_model_layer.layers
            callables = paired_helper.flattened_callables
            assert [isinstance(c, _TECudaGraphLayerPair) for c in callables] == expected_pairs
            assert callables[-1] is mtp_mixer
            assert paired_helper.flattened_callables_is_mtp == [False, True]
            assert mtp_moe_layer.is_moe_layer and not mtp_moe_layer.te_cuda_graphs
            assert paired["replays"] == [0, 2 * len(callables), 2 * len(callables)]
            assert len(stage_warnings) == 1 and blocking_feature in stage_warnings[0]
            self._assert_bitwise_equal(paired, unpaired)
            paired_helper.delete_cuda_graphs()
        torch.cuda.current_stream().wait_stream(stream)

    @pytest.mark.single_rank
    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("2.10.0")),
        reason="Partial CUDA graph UT support requires TransformerEngine version >= 2.10.0",
    )
    @pytest.mark.launch_on_gb200
    def test_hybrid_mtp_layers_with_another_recipe_stay_eager(self, monkeypatch):
        """An MXFP8 model whose MTP layer configs select tensorwise FP8 keeps its MTP layers eager.

        The eager MTP block runs each layer in its own FP8 context, and per-layer graphs leave the
        block eager. One TE capture takes one recipe, the model's, so pairing keeps the block eager
        too instead of graphing it in MXFP8, and trains bit for bit like per-layer graphs.
        """
        if not mxfp8_available:
            pytest.skip("MXFP8 is not supported on this GPU")
        pattern = "GE*E/*E"
        replays = self._setup_parallel_state(monkeypatch, num_microbatches=1)
        stage_warnings = self._record_stage_warnings(monkeypatch)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            config = self._config(
                pattern,
                _PARTIAL_MOE_GRAPH_MODULES,
                fp8="e4m3",
                fp8_recipe="mxfp8",
                # MXFP8 needs GDN projection widths that are multiples of 32.
                linear_num_value_heads=16,
            )
            decoder_pattern, mtp_pattern = pattern.split("/")
            mtp_configs = validate_segment_layers(mtp_pattern, config)
            for layer_config in mtp_configs:
                layer_config.fp8_recipe = "tensorwise"
            models = self._build_models(
                config,
                pattern,
                hybrid_layer_config_list=[
                    *validate_segment_layers(decoder_pattern, config),
                    MTPSplit,
                    *mtp_configs,
                ],
            )
            batches = self._batches(num_microbatches=1, padding=False)
            initial_params = {
                name: param.detach().clone() for name, param in self._named_parameters(models)
            }
            unpaired_helper, unpaired = self._train(models, config, batches, replays, pair=False)
            unpaired_helper.delete_cuda_graphs()
            self._restore(models, initial_params)
            paired_helper, paired = self._train(models, config, batches, replays, pair=True)

            # Graphed in MXFP8, the MTP layers would change the MTP loss and the gradients.
            self._assert_bitwise_equal(paired, unpaired)
            # Only the two decoder pairs are graphed, and one warning names the setting.
            callables = paired_helper.flattened_callables
            assert [isinstance(c, _TECudaGraphLayerPair) for c in callables] == [True, True]
            assert not any(paired_helper.flattened_callables_is_mtp)
            assert paired["replays"] == [0, 2 * len(callables), 2 * len(callables)]
            assert len(stage_warnings) == 1 and "fp8_recipe" in stage_warnings[0]
            paired_helper.delete_cuda_graphs()
        torch.cuda.current_stream().wait_stream(stream)

    @pytest.mark.single_rank
    def test_set_current_microbatch_reaches_hybrid_mtp_layers_of_a_vlm(self):
        """Graph replay selects the graph of each layer by its te_cuda_graph_current_microbatch.

        A VLM keeps its decoder and MTP block in its language model, and a Hybrid MTP block graphs
        its layers one by one.
        """

        def module(**attributes):
            return SimpleNamespace(
                config=SimpleNamespace(cuda_graph_impl="transformer_engine"), **attributes
            )

        mtp_block = module(layers=[module(), module()])
        language_model = SimpleNamespace(
            decoder=SimpleNamespace(layers=[module()]),
            mtp=SimpleNamespace(layers=[SimpleNamespace(mtp_model_layer=mtp_block)]),
        )
        vlm = SimpleNamespace(decoder=language_model.decoder, language_model=language_model)
        set_te_cuda_graph_current_microbatch(vlm, 3)
        layers = [*language_model.decoder.layers, mtp_block, *mtp_block.layers]
        assert [layer.te_cuda_graph_current_microbatch for layer in layers] == [3] * len(layers)


class _SimpleModule(MegatronModule):
    """Minimal MegatronModule for testing CudaGraphManager with function_name."""

    def __init__(self, config):
        super().__init__(config)
        self.linear = torch.nn.Linear(config.hidden_size, config.hidden_size)

    def my_op(self, x):
        return self.linear(x)


class _CheckpointDependencyModule(MegatronModule):
    """A visible projection consuming the output of a checkpointed child module."""

    def __init__(self, config):
        super().__init__(config)
        self.checkpointed = torch.nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.projection = torch.nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.my_op(x)

    def my_op(self, x):
        checkpoint = CheckpointWithoutOutput()
        hidden = checkpoint.checkpoint(self.checkpointed, x)
        output = self.projection(hidden)
        checkpoint.discard_output_and_register_recompute(output)
        return output


class _RepeatedParameterModule(MegatronModule):
    """Invoke one graphed operation twice so two runners share its parameter."""

    def __init__(self, config):
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.randn(config.hidden_size))

    def forward(self, x):
        return self.project(x) + self.project(0.5 * x)

    def project(self, x):
        return x + self.weight


def _make_evaluation_module(config, whole_module):
    """Mimic the expert-bias token accumulator for method and whole-module capture."""

    class EvaluationModule(GraphableMegatronModule if whole_module else MegatronModule):
        def __init__(self, config):
            super().__init__(config)
            self.projection = TELinear(
                config.hidden_size, config.hidden_size, bias=False, device="cpu"
            )
            self.register_buffer("local_tokens_per_expert", torch.zeros(1))
            self.forward_calls = 0

        def forward(self, x):
            return self.project(x)

        def project(self, x):
            self.forward_calls += 1
            if torch.is_grad_enabled():
                self.local_tokens_per_expert.add_(1)
            return self.projection(x) * (2 if self.training else 3)

    return EvaluationModule(config).cuda()


class _SimpleNonModule:
    """non-nn.Module base_module for testing the function_name= form of `CudaGraphManager`."""

    def __init__(self, config):
        self.weight = torch.randn(config.hidden_size, config.hidden_size, device="cuda")

    def my_op(self, x):
        return x @ self.weight


def _make_simple_module(config):
    return _SimpleModule(config).cuda().eval()


def _make_simple_non_module(config):
    return _SimpleNonModule(config)


class TestLocalCudaGraphEvaluation:
    def setup_method(self, method):
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel()
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        delete_cuda_graphs()
        torch.cuda.set_stream(torch.cuda.default_stream())
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("1.5.0")),
        reason="use_te_rng_tracker requires TransformerEngine version >= 1.5",
    )
    @pytest.mark.parametrize("whole_module", [False, True], ids=["wrapped_method", "whole_module"])
    @pytest.mark.parametrize("pp_size", [1, 2])
    def test_separate_evaluation_graphs(self, whole_module, pp_size):
        def first_output(output):
            return output[0] if isinstance(output, tuple) else output

        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(pipeline_model_parallel_size=pp_size)
        model_parallel_cuda_manual_seed(123)

        config = _base_cuda_graph_config(
            use_cpu_initialization=True,
            cuda_graph_impl="local",
            cuda_graph_warmup_steps=0,
            cuda_graph_capture_eval=True,
        )
        module = _make_evaluation_module(config, whole_module)
        if whole_module:
            manager = module.cudagraph_manager
        else:
            manager = CudaGraphManager(
                config, base_module=module, function_name="project", need_backward=True
            )
            module.cudagraph_manager = manager
        ddp_model = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(overlap_grad_reduce=True, bucket_size=1_000_000),
            module,
        )
        test_input = torch.randn(4, config.hidden_size, device="cuda", requires_grad=True)

        def train_step():
            ddp_model.zero_grad_buffer()
            x = test_input.detach().clone().requires_grad_()
            output = first_output(ddp_model(x))
            output.sum().backward()
            ddp_model.finish_grad_sync()
            return (
                output.detach().clone(),
                x.grad.clone(),
                module.projection.weight.main_grad.clone(),
            )

        # PP creates one runner per microbatch. Validation must not rotate this list even when
        # it runs a different number of microbatches, while PP=1 reuses its training runner.
        for _ in range(2):
            training_reference = train_step()
        assert module.local_tokens_per_expert.item() == 2

        create_cudagraphs()
        assert module.local_tokens_per_expert.item() == 2
        runners = list(manager.cudagraph_runners)
        training_runners = [r for r in runners if r.training]
        (val_runner,) = [r for r in runners if not r.training]
        assert len(training_runners) == pp_size
        assert not val_runner.grad_enabled
        assert val_runner.bwd_graph is None
        assert all(r.mempool == val_runner.mempool for r in training_runners)
        assert _CudagraphGlobalRecord.cudagraph_record == []
        assert _CudagraphGlobalRecord.cudagraph_val_record == []

        # Validation must preserve accumulated training tokens, gradients, and runner order.
        ddp_model.eval()
        with torch.no_grad():
            for _ in range(3):
                eval_input = torch.randn_like(test_input)
                reference_output = (
                    module.forward(eval_input)
                    if whole_module
                    else module.project(eval_input, eager=True)
                )
                forward_calls = module.forward_calls
                eval_output = first_output(ddp_model(eval_input))
                assert module.forward_calls == forward_calls
                torch.testing.assert_close(eval_output, reference_output)
                assert not eval_output.requires_grad

        # Eval-mode calls without a matching validation graph, such as a ragged batch or an
        # autograd-enabled call, run eagerly.
        for eval_input, grad_enabled in ((test_input[:2].detach(), False), (test_input, True)):
            with torch.set_grad_enabled(grad_enabled):
                forward_calls = module.forward_calls
                eval_output = first_output(ddp_model(eval_input))
                assert module.forward_calls == forward_calls + 1
                torch.testing.assert_close(eval_output, module.projection(eval_input) * 3)

        # Only the eager autograd-enabled call counts tokens.
        assert module.local_tokens_per_expert.item() == 3
        assert manager.cudagraph_runners == runners
        torch.testing.assert_close(module.projection.weight.main_grad, training_reference[2])

        ddp_model.train()
        for _ in training_runners * 2:
            torch.testing.assert_close(train_step(), training_reference)
        assert module.local_tokens_per_expert.item() == 3 + 2 * len(training_runners)

        delete_cuda_graphs()
        assert [r for r in manager.cudagraph_runners if r.training] == training_runners
        assert all(r.fwd_graph is None and r.bwd_graph is None for r in training_runners)
        assert val_runner.fwd_graph is None and val_runner.mempool is None
        # Validation runners stay with their manager, but release their pool-owned outputs.
        assert val_runner.fwd_graph_outputs is None

    @pytest.mark.parametrize("capture_eval", [True, False])
    def test_validation_graphs_match_method_and_inputs(self, monkeypatch, capture_eval):
        class Module(MegatronModule):
            def project(self, x, scale):
                return x * scale

            def shift(self, x, scale):
                return x + scale

        config = _base_cuda_graph_config(
            cuda_graph_impl="local", cuda_graph_warmup_steps=0, cuda_graph_capture_eval=capture_eval
        )
        module = Module(config)
        managers = [
            CudaGraphManager(config, base_module=module, function_name=name)
            for name in ("project", "shift")
        ]
        cases = [("project", 4, 2), ("project", 2, 2), ("project", 4, 3), ("shift", 4, 2)]
        for name, batch_size, scale in cases:
            x = torch.randn(batch_size, config.hidden_size, device="cuda", requires_grad=True)
            getattr(module, name)(x, scale=scale).sum().backward()
        create_cudagraphs()
        val_runners = [r for m in managers for r in m.cudagraph_runners if not r.training]
        assert len(val_runners) == (len(cases) if capture_eval else 0)

        eager_calls = []
        for manager in managers:

            def eager(*args, func=manager.func, **kwargs):
                eager_calls.append(func)
                return func(*args, **kwargs)

            monkeypatch.setattr(manager, "func", eager)
        module.eval()
        # The last call is a ragged batch with no recorded signature.
        eval_cases = cases * 2 + [("project", 3, 2)]
        with torch.no_grad():
            for name, batch_size, scale in eval_cases:
                x = torch.randn(batch_size, config.hidden_size, device="cuda")
                output = getattr(module, name)(x, scale=scale)
                expected = x * scale if name == "project" else x + scale
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
        # Recorded signatures replay validation graphs. Without them, eval-mode calls run
        # eagerly rather than replaying training graphs.
        assert len(eager_calls) == (1 if capture_eval else len(eval_cases))

    @pytest.mark.skipif(not fp8_available, reason="FP8 requires supported hardware")
    @pytest.mark.parametrize("recipe", ["delayed", "nvfp4"])
    def test_validation_capture_preserves_quantization_state(self, recipe, monkeypatch):
        # PP=2 shares one validation graph and the TE weight-cache flag across microbatches.
        pp_size = 2
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(pipeline_model_parallel_size=pp_size)
        model_parallel_cuda_manual_seed(123)
        if recipe == "nvfp4":
            if not is_te_min_version("2.7.0.dev0"):
                pytest.skip("NVFP4 requires TE >= 2.7")
            from transformer_engine.pytorch.fp8 import check_nvfp4_support

            supported, reason = check_nvfp4_support()
            if not supported:
                pytest.skip(reason)

        config = _base_cuda_graph_config(
            cuda_graph_impl="local",
            cuda_graph_warmup_steps=2,
            cuda_graph_capture_eval=True,
            fp8="e4m3" if recipe != "nvfp4" else None,
            fp8_recipe=recipe if recipe != "nvfp4" else "delayed",
            fp4="e2m1" if recipe == "nvfp4" else None,
        )

        class QuantizedModule(MegatronModule):
            def __init__(self):
                super().__init__(config)
                self.layer_number = 1
                self.is_first_microbatch = True
                self.projection = TELinear(64, 64, bias=False, params_dtype=torch.bfloat16)
                self.register_buffer("forward_steps", torch.zeros(1, device="cuda"))

            def forward(self, x):
                self.forward_steps.add_(1)
                output = self.projection(x, is_first_microbatch=self.is_first_microbatch)
                self.is_first_microbatch = False
                return output

        module = QuantizedModule()
        with torch.no_grad():
            module.projection.weight.fill_(0.125)
        module.cudagraph_manager = CudaGraphManager(
            config, base_module=module, function_name="forward"
        )
        ddp_model = DistributedDataParallel(config, DistributedDataParallelConfig(), module)
        context = get_fp4_context if recipe == "nvfp4" else get_fp8_context
        x = torch.ones(64, 64, device="cuda", dtype=torch.bfloat16)

        def train_step():
            ddp_model.zero_grad_buffer()
            module.set_is_first_microbatch()
            for _ in range(pp_size):
                with context(config):
                    output = ddp_model(x.detach().requires_grad_())
                output.sum().backward()
            ddp_model.finish_grad_sync()
            return output.detach().clone()

        train_step()
        create_fwd_graph = _CudaGraphRunner.create_fwd_graph
        checked_state = []

        def capture_fwd(runner, *args, **kwargs):
            if runner.training:
                return create_fwd_graph(runner, *args, **kwargs)
            buffers = {name: buf.clone() for name, buf in module.named_buffers()}
            quant_recipe = runner.fp4_recipe if recipe == "nvfp4" else runner.fp8_recipe
            quant_state = cuda_graphs_module.save_fp8_tensors([module], quant_recipe)
            create_fwd_graph(runner, *args, **kwargs)
            torch.testing.assert_close(dict(module.named_buffers()), buffers)
            torch.testing.assert_close(
                cuda_graphs_module.save_fp8_tensors([module], quant_recipe), quant_state
            )
            checked_state.append(True)

        monkeypatch.setattr(_CudaGraphRunner, "create_fwd_graph", capture_fwd)
        create_cudagraphs()
        assert checked_state == [True]
        reference = train_step()
        module.eval()
        module.set_is_first_microbatch()
        with torch.no_grad(), context(config):
            for _ in range(2):
                torch.testing.assert_close(module(x), reference)
            # Preserve the calibrated range: increasing magnitude saturates delayed FP8.
            module.projection.weight.neg_()
        # The first training microbatch must refresh weights after validation's second
        # microbatch disabled the shared FP8/FP4 parameter-cache update flag.
        module.train()
        torch.testing.assert_close(train_step(), -reference, rtol=0, atol=0)
        module.eval()
        module.set_is_first_microbatch()
        with torch.no_grad(), context(config):
            module.projection.weight.neg_()
            torch.testing.assert_close(module(x), reference, rtol=0, atol=0)

    def test_shared_pool_preserves_live_output_aliases(self):
        class InplaceModule(MegatronModule):
            def project(self, x):
                return x * 3 if self.training else x.mul_(3)

        config = _base_cuda_graph_config(
            cuda_graph_impl="local", cuda_graph_warmup_steps=1, cuda_graph_capture_eval=True
        )
        modules = [InplaceModule(config) for _ in range(2)]
        for module in modules:
            CudaGraphManager(config, base_module=module, function_name="project")
        x = torch.randn(4, config.hidden_size, device="cuda", requires_grad=True)
        modules[1].project(modules[0].project(x)).sum().backward()
        create_cudagraphs()
        for module in modules:
            module.eval()
        with torch.no_grad():
            for _ in range(3):
                x = torch.randn(4, config.hidden_size, device="cuda")
                saved_x = x.clone()
                first = modules[0].project(x)
                expected_first = saved_x * 3
                second = modules[1].project(first)
                torch.testing.assert_close(x, saved_x)
                torch.testing.assert_close(first, expected_first)
                torch.testing.assert_close(second, expected_first * 3)


class TestCheckpointParameterDiscovery:
    """Local-CG discovery and DDP readiness for a checkpointed nested module."""

    def setup_method(self, method):
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel()
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        if _CudagraphGlobalRecord.cudagraph_created:
            delete_cuda_graphs()
        else:
            _CudagraphGlobalRecord.cudagraph_record = []
            _CudagraphGlobalRecord.cudagraph_inference_record = []
            CudaGraphManager.global_mempool = None
        torch.cuda.set_stream(torch.cuda.default_stream())
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("1.5.0")),
        reason="use_te_rng_tracker requires TransformerEngine version >= 1.5",
    )
    def test_nested_checkpoint_parameter_gradients_and_ddp_readiness(self):
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() < 2:
            pytest.skip("test requires at least two data-parallel ranks")

        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=1,
            use_cpu_initialization=True,
            cuda_graph_impl="local",
            cuda_graph_warmup_steps=0,
            recompute_granularity="selective",
            recompute_modules=["layernorm"],
        )
        torch.manual_seed(123)
        reference = _CheckpointDependencyModule(config).cuda()
        module = _CheckpointDependencyModule(config).cuda()
        module.load_state_dict(reference.state_dict())

        manager = CudaGraphManager(
            config, base_module=module, function_name="my_op", need_backward=True
        )
        ddp_model = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(overlap_grad_reduce=True, bucket_size=1_000_000),
            module,
        )

        # Distinct inputs make the expected DDP result the average of different local gradients.
        torch.manual_seed(1000 + ddp_model.dp_group.rank())
        test_input = torch.randn(4, config.hidden_size, device="cuda", requires_grad=True)
        reference_output = reference.my_op(test_input.detach().clone().requires_grad_(True))
        reference_output_value = reference_output.detach().clone()
        reference_output.sum().backward()
        reference_wgrads = {
            name: param.grad.detach().clone() for name, param in reference.named_parameters()
        }
        for grad in reference_wgrads.values():
            torch.distributed.all_reduce(grad, group=ddp_model.dp_group)
            grad.div_(ddp_model.dp_group.size())
        del reference_output

        ddp_model.zero_grad_buffer()
        record_input = test_input.detach().clone().requires_grad_(True)
        ddp_model(record_input).sum().backward()
        ddp_model.finish_grad_sync()
        ddp_model.zero_grad_buffer()
        create_cudagraphs()

        runner = manager.cudagraph_runners[0]
        assert any(param is module.checkpointed.weight for param in runner.params_to_backprop)

        # The first replay uses DDP's recorded ready counts; the second verifies per-step reset.
        for _ in range(2):
            ddp_model.zero_grad_buffer()
            replay_output = ddp_model(test_input.detach().clone().requires_grad_(True))
            replay_output.sum().backward()
            ddp_model.finish_grad_sync()
            torch.cuda.synchronize()

            torch.testing.assert_close(replay_output, reference_output_value)
            for name, param in module.named_parameters():
                assert param.grad is None
                torch.testing.assert_close(param.main_grad, reference_wgrads[name])


class TestRepeatedParameterCapture:
    """Local-CG capture preserves every use of a parameter shared by multiple runners."""

    def setup_method(self, method):
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel()
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        if _CudagraphGlobalRecord.cudagraph_created:
            delete_cuda_graphs()
        else:
            _CudagraphGlobalRecord.cudagraph_record = []
            _CudagraphGlobalRecord.cudagraph_inference_record = []
            CudaGraphManager.global_mempool = None
        torch.cuda.set_stream(torch.cuda.default_stream())
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(
        not (HAVE_TE and is_te_min_version("1.5.0")),
        reason="use_te_rng_tracker requires TransformerEngine version >= 1.5",
    )
    def test_two_runners_accumulate_shared_parameter_and_preserve_record_grad(self):
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() < 2:
            pytest.skip("test requires at least two data-parallel ranks")

        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=1,
            use_cpu_initialization=True,
            cuda_graph_impl="local",
            cuda_graph_warmup_steps=0,
        )
        torch.manual_seed(123)
        reference = _RepeatedParameterModule(config).cuda()
        module = _RepeatedParameterModule(config).cuda()
        module.load_state_dict(reference.state_dict())

        manager = CudaGraphManager(
            config, base_module=module, function_name="project", need_backward=True
        )
        ddp_model = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(overlap_grad_reduce=True, bucket_size=1_000_000),
            module,
        )

        torch.manual_seed(1000 + ddp_model.dp_group.rank())
        test_input = torch.randn(4, config.hidden_size, device="cuda", requires_grad=True)
        reference_output = reference(test_input.detach().clone().requires_grad_(True))
        reference_output_value = reference_output.detach().clone()
        reference_output.sum().backward()
        reference_local_wgrad = reference.weight.grad.detach().clone()
        reference_wgrad = reference_local_wgrad.clone()
        torch.distributed.all_reduce(reference_wgrad, group=ddp_model.dp_group)
        reference_wgrad.div_(ddp_model.dp_group.size())

        ddp_model.zero_grad_buffer()
        record_output = ddp_model(test_input.detach().clone().requires_grad_(True))
        record_output.sum().backward()
        ddp_model.finish_grad_sync()
        record_wgrad = module.weight.main_grad.detach().clone()
        torch.testing.assert_close(record_wgrad, reference_wgrad)

        create_cudagraphs()

        assert len(manager.cudagraph_runners) == 2
        torch.testing.assert_close(module.weight.main_grad, record_wgrad)

        ddp_model.zero_grad_buffer()
        with ddp_model.no_sync():
            replay_output = ddp_model(test_input.detach().clone().requires_grad_(True))
            replay_output.sum().backward()
        torch.cuda.synchronize()

        torch.testing.assert_close(replay_output, reference_output_value)
        torch.testing.assert_close(module.weight.main_grad, reference_local_wgrad)

        for _ in range(2):
            ddp_model.zero_grad_buffer()
            replay_output = ddp_model(test_input.detach().clone().requires_grad_(True))
            replay_output.sum().backward()
            ddp_model.finish_grad_sync()
            torch.cuda.synchronize()

            torch.testing.assert_close(replay_output, reference_output_value)
            torch.testing.assert_close(module.weight.main_grad, reference_wgrad)


@pytest.mark.single_rank
class TestInlineCaptureManager:
    """Tests for CudaGraphManager with inline_capture, function_name, eager, and cache_key."""

    def _make_config(self):
        return TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=1,
            use_cpu_initialization=True,
            cuda_graph_impl="local",
            inference_rng_tracker=True,
        )

    def setup_method(self, method):
        Utils.initialize_model_parallel()
        model_parallel_cuda_manual_seed(
            seed=123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )

    def teardown_method(self, method):
        _CudagraphGlobalRecord.cudagraph_created = False
        _CudagraphGlobalRecord.cudagraph_record = []
        _CudagraphGlobalRecord.cudagraph_inference_record = []
        CudaGraphManager.global_mempool = None
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "make_module",
        [
            pytest.param(_make_simple_module, id="nn_module"),
            pytest.param(_make_simple_non_module, id="plain_class"),
        ],
    )
    @torch.inference_mode()
    def test_inline_capture_matches_eager(self, make_module):
        """Inline-captured graph output must match eager execution."""
        config = self._make_config()
        module = make_module(config)

        # Get eager reference before wrapping
        x = torch.randn(4, config.hidden_size, device="cuda")
        eager_out = module.my_op(x).clone()

        mgr = CudaGraphManager(
            config,
            base_module=module,
            function_name="my_op",
            inline_capture=True,
            num_warmup_steps=0,
            need_backward=False,
        )

        # First call captures, second replays
        graph_out_1 = module.my_op(x)
        graph_out_2 = module.my_op(x)
        assert torch.equal(eager_out, graph_out_1)
        assert torch.equal(eager_out, graph_out_2)
        assert len(mgr.cudagraph_runners) == 1
        assert mgr.cudagraph_runners[0].fwd_graph_recorded

    @torch.inference_mode()
    def test_capture_runs_without_automatic_gc(self, monkeypatch):
        """No automatic collection can run while Megatron captures a graph (here the inline
        capture, and the RNG probe the first capture in a process runs): one could free tensors
        of unreachable objects, such as a released engine's pinned host buffers, mid-capture."""
        config = self._make_config()
        module = _SimpleModule(config).cuda().eval()
        x = torch.randn(4, config.hidden_size, device="cuda")
        # Run eagerly first: cuBLAS cannot create its handle inside a capture.
        module.my_op(x)
        CudaGraphManager(
            config,
            base_module=module,
            function_name="my_op",
            inline_capture=True,
            num_warmup_steps=0,
            need_backward=False,
        )
        gc_enabled_in_capture = []
        enter, exit_ = torch.cuda.graph.__enter__, torch.cuda.graph.__exit__

        def spy_enter(graph):
            gc_enabled_in_capture.append(gc.isenabled())
            return enter(graph)

        def spy_exit(graph, *exc_info):
            gc_enabled_in_capture.append(gc.isenabled())
            return exit_(graph, *exc_info)

        monkeypatch.setattr(torch.cuda.graph, "__enter__", spy_enter)
        monkeypatch.setattr(torch.cuda.graph, "__exit__", spy_exit)
        assert gc.isenabled()

        module.my_op(x)

        assert gc_enabled_in_capture and not any(gc_enabled_in_capture)
        assert gc.isenabled()

        # The probe's result is cached per process, so an earlier capture may have run it
        # already; run its capture directly.
        gc_enabled_in_capture.clear()
        _probe_cudagraph_needs_generator_registration()
        assert gc_enabled_in_capture == [False, False]
        assert gc.isenabled()

    @torch.inference_mode()
    def test_eager_bypass(self):
        """eager=True must bypass graph capture entirely."""
        config = self._make_config()
        module = _SimpleModule(config).cuda().eval()

        mgr = CudaGraphManager(
            config,
            base_module=module,
            function_name="my_op",
            inline_capture=True,
            num_warmup_steps=0,
            need_backward=False,
        )

        x = torch.randn(4, config.hidden_size, device="cuda")
        _ = module.my_op(x, eager=True)
        _ = module.my_op(x, eager=True)
        assert len(mgr.cudagraph_runners) == 0, "eager=True should not create runners"

    @torch.inference_mode()
    def test_cache_key_routing(self):
        """Different cache_keys must create separate runners."""
        config = self._make_config()
        module = _SimpleModule(config).cuda().eval()

        mgr = CudaGraphManager(
            config,
            base_module=module,
            function_name="my_op",
            inline_capture=True,
            num_warmup_steps=0,
            need_backward=False,
        )

        x = torch.randn(4, config.hidden_size, device="cuda")
        module.my_op(x, cache_key="key_a")
        module.my_op(x, cache_key="key_b")

        assert len(mgr.cudagraph_runners) == 2
        assert mgr.custom_cudagraphs_lookup_table["key_a"] is not None
        assert mgr.custom_cudagraphs_lookup_table["key_b"] is not None
        assert (
            mgr.custom_cudagraphs_lookup_table["key_a"]
            is not mgr.custom_cudagraphs_lookup_table["key_b"]
        )

        # Same key reuses the runner
        module.my_op(x, cache_key="key_a")
        assert len(mgr.cudagraph_runners) == 2

    @torch.inference_mode()
    def test_num_warmup_steps_override(self):
        """num_warmup_steps on the manager must override the config value on runners."""
        config = self._make_config()
        config.cuda_graph_warmup_steps = 3
        module = _SimpleModule(config).cuda().eval()

        mgr = CudaGraphManager(
            config,
            base_module=module,
            function_name="my_op",
            inline_capture=True,
            num_warmup_steps=0,
            need_backward=False,
        )

        x = torch.randn(4, config.hidden_size, device="cuda")
        module.my_op(x, cache_key="test")

        runner = mgr.cudagraph_runners[0]
        assert (
            runner.num_warmup_steps == 0
        ), f"Expected 0 warmup steps (manager override), got {runner.num_warmup_steps}"


@pytest.mark.single_rank
class TestSkipFp8WeightUpdateTensor:
    """Regression test for the TE 2.15 ``set_skip_fp8_weight_update_tensor`` removal."""

    @staticmethod
    def _read_skip_tensor():
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        getter = getattr(FP8GlobalStateManager, "get_skip_fp8_weight_update_tensor", None)
        if getter is not None:
            return getter()
        return FP8GlobalStateManager.quantization_state.skip_fp8_weight_update_tensor

    @staticmethod
    def _reset_skip_tensor():
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        if "skip_fp8_weight_update_tensor" in vars(FP8GlobalStateManager):
            FP8GlobalStateManager.skip_fp8_weight_update_tensor = None
        qstate = getattr(FP8GlobalStateManager, "quantization_state", None)
        if qstate is not None and hasattr(qstate, "skip_fp8_weight_update_tensor"):
            qstate.skip_fp8_weight_update_tensor = None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_sets_value_in_place(self):
        """Helper writes the right value and reuses the same storage across calls."""
        from megatron.core.transformer.cuda_graphs import _set_skip_fp8_weight_update_tensor

        self._reset_skip_tensor()
        try:
            _set_skip_fp8_weight_update_tensor(True)
            t = self._read_skip_tensor()
            assert t.shape == (1,) and t.dtype == torch.float32 and t.is_cuda
            assert t.item() == 1.0

            # data_ptr must stay stable so captured cudagraphs read the same address.
            ptr = t.data_ptr()
            _set_skip_fp8_weight_update_tensor(False)
            assert self._read_skip_tensor().data_ptr() == ptr
            assert self._read_skip_tensor().item() == 0.0
        finally:
            self._reset_skip_tensor()


@pytest.mark.skipif(not fp8_available, reason="FP8 is not available on this device")
def test_cuda_graph_runner_keeps_module_fp8_recipe(monkeypatch):
    """Outside fp8_autocast, a runner uses its module's recipe, not TE's global default."""
    from transformer_engine.common.recipe import DelayedScaling, Float8CurrentScaling

    monkeypatch.setattr(
        cuda_graphs_module.FP8GlobalStateManager,
        "get_fp8_recipe",
        classmethod(lambda cls: DelayedScaling()),
    )
    config = TransformerConfig(
        num_layers=1, hidden_size=64, num_attention_heads=4, fp8="hybrid", fp8_recipe="tensorwise"
    )
    try:
        TestSkipFp8WeightUpdateTensor._reset_skip_tensor()
        runner = cuda_graphs_module._CudaGraphRunner(
            MegatronModule(config), None, [], {}, None, need_backward=False
        )
    finally:
        TestSkipFp8WeightUpdateTensor._reset_skip_tensor()

    assert isinstance(runner.fp8_recipe, Float8CurrentScaling)


if __name__ == "__main__":

    test = TestParallelTransformerBlockCudagraphs()
    test.setup_method(method=None)
    test.test_gpu_cudagraph()
    test.teardown_method(method=None)

    llava_test = TestLLaVACudaGraph()
    llava_test.setup_method(method=None)
    llava_test.test_llava_cudagraph_is_last_layer_logic()
    llava_test.teardown_method(method=None)

    test = TestPartialCudaGraph()
    test.setup_method(method=None)
    test.test_moe_partial_cudagraph(4, True, "alltoall")
    test.teardown_method(method=None)
