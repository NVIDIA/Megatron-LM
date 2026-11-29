# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Trainer worker-start compatibility after retiring the explicit OTel bootstrap."""

import ast
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nemo.lens")

from nemo.lens.resources import publish_otel_resource_attributes  # noqa: E402

ASYNC_PATH = Path(__file__).resolve().parents[3] / "megatron/training/async_utils.py"


@pytest.mark.parametrize("cpu_shm", [False, True])
@pytest.mark.parametrize("results_mode", ["fork", "spawn"])
def test_worker_start_preserves_backend_arguments_and_inherits_carrier(cpu_shm, results_mode):
    events = []
    missing = object()

    class Queue:
        def __init__(self, persistent, cpu_shm_mode=missing) -> None:
            events.append(("create", persistent, cpu_shm_mode))

        @staticmethod
        def warmup_persistent_caller(rank, cpu_priority, io_priority, cpu_shm_mode=missing):
            events.append(("warmup", rank, cpu_priority, io_priority, cpu_shm_mode))
            events.append(("carrier", os.environ["OTEL_RESOURCE_ATTRIBUTES"]))

    def results_queue(mp_mode):
        events.append(("results", mp_mode))

    checkpoint = SimpleNamespace(
        async_ckpt_use_cpu_shm=cpu_shm,
        async_ckpt_cpu_priority=7,
        async_ckpt_io_priority=4,
        async_write_results_mp_mode=results_mode,
    )
    namespace = {
        "get_run_config": lambda: SimpleNamespace(checkpoint=checkpoint),
        "AsyncCallsQueue": Queue,
        "get_write_results_queue": results_queue,
        "inspect": inspect,
        "time": time,
    }
    tree = ast.parse(ASYNC_PATH.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "init_persistent_async_worker"
    )
    function.body = [node for node in function.body if not isinstance(node, ast.ImportFrom)]
    exec(compile(ast.Module(body=[function], type_ignores=[]), ASYNC_PATH, "exec"), namespace)

    with publish_otel_resource_attributes({"nv.dl.rank": 3, "nv.dl.role": "trainer"}):
        carrier = os.environ["OTEL_RESOURCE_ATTRIBUTES"]
        namespace["init_persistent_async_worker"](3, mp_mode="spawn")

    assert events == [
        ("create", True, cpu_shm),
        ("warmup", 3, 7, 4, cpu_shm),
        ("carrier", carrier),
        ("results", results_mode),
    ]


@pytest.mark.parametrize("cpu_shm", [False, True])
def test_legacy_nvrx_cpu_shm_guard_is_preserved(cpu_shm):
    events = []

    class LegacyQueue:
        def __init__(self, persistent) -> None:
            events.append(("create", persistent))

        @staticmethod
        def warmup_persistent_caller(rank, cpu_priority, io_priority):
            events.append(("warmup", rank, cpu_priority, io_priority))

    def results_queue(mp_mode):
        events.append(("results", mp_mode))

    namespace = {
        "get_run_config": lambda: SimpleNamespace(
            checkpoint=SimpleNamespace(
                async_ckpt_use_cpu_shm=cpu_shm,
                async_ckpt_cpu_priority=7,
                async_ckpt_io_priority=4,
                async_write_results_mp_mode="fork",
            )
        ),
        "AsyncCallsQueue": LegacyQueue,
        "get_write_results_queue": results_queue,
        "inspect": inspect,
        "time": time,
    }
    tree = ast.parse(ASYNC_PATH.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "init_persistent_async_worker"
    )
    function.body = [node for node in function.body if not isinstance(node, ast.ImportFrom)]
    exec(compile(ast.Module(body=[function], type_ignores=[]), ASYNC_PATH, "exec"), namespace)
    if cpu_shm:
        with pytest.raises(AssertionError, match="does not support cpu_shm_mode"):
            namespace["init_persistent_async_worker"](3)
        assert events == [("create", True)]
    else:
        namespace["init_persistent_async_worker"](3)
        assert events == [("create", True), ("warmup", 3, 7, 4), ("results", "fork")]


def _write_worker_resource(path):
    from nemo.lens.resources.attributes import get_otel_resource_attributes

    path.write_text(json.dumps({"pid": os.getpid(), "attrs": get_otel_resource_attributes()}))


def _run_worker_probe(mode, path):
    from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest

    from megatron.core.telemetry import telemetry
    from megatron.core.telemetry.resource_attrs import TelemetryResource, TrainingResource
    from megatron.training import async_utils

    os.environ["OTEL_RESOURCE_ATTRIBUTES"] = "nv.dl.run.uuid=worker-probe,process.pid=1"
    for name in ("MEGATRON_OTEL_ENABLED", "NEMO_LENS_ENABLED"):
        os.environ.pop(name, None)
    os.environ["MEGATRON_OTEL_METRICS_ENABLED"] = "false"
    os.environ["MEGATRON_OTEL_EXPORTER"] = "console"
    if mode == "env":
        os.environ["MEGATRON_OTEL_ENABLED"] = "true"
    checkpoint = SimpleNamespace(
        async_ckpt_use_cpu_shm=True,
        async_ckpt_cpu_priority=0,
        async_ckpt_io_priority=None,
        async_write_results_mp_mode="fork",
    )
    async_utils.get_run_config = lambda: SimpleNamespace(checkpoint=checkpoint)
    handle = telemetry.setup(
        TelemetryResource(rank=3, training=TrainingResource()), enabled=mode == "cli"
    )
    try:
        async_utils.init_persistent_async_worker(3)
        queue = async_utils._get_async_calls_queue()
        queue.schedule_async_request(AsyncRequest(_write_worker_resource, (path,), []))
        queue.maybe_finalize_async_calls(blocking=True, no_dist=True)
        queue.close()
        result = json.loads(path.read_text())
        assert result["pid"] != os.getpid()
        attrs = result["attrs"]
        assert attrs["nv.dl.run.uuid"] == "worker-probe"
        if mode == "disabled":
            assert "nv.dl.rank" not in attrs
            assert attrs["process.pid"] == "1"
        else:
            assert attrs["nv.dl.rank"] == "3"
            assert attrs["nv.dl.role"] == "trainer"
            assert "process.pid" not in attrs
    finally:
        handle.shutdown()


@pytest.mark.parametrize("mode", ["cli", "env", "disabled"])
def test_resource_carrier_reaches_spawned_checkpoint_worker(mode, tmp_path):
    pytest.importorskip("opentelemetry.sdk.trace")
    nvrx = pytest.importorskip("nvidia_resiliency_ext.checkpointing.async_ckpt.core")
    if (
        "cpu_shm_mode"
        not in inspect.signature(nvrx.AsyncCallsQueue.warmup_persistent_caller).parameters
    ):
        pytest.skip("requires NVRx with CPU shared-memory checkpoint workers")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), mode, str(tmp_path / "worker.json")],
        capture_output=True,
        text=True,
        timeout=45,
        cwd=ASYNC_PATH.parents[2],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _run_worker_probe(sys.argv[1], Path(sys.argv[2]))
