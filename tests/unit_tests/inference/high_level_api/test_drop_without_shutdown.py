# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A coordinator-mode instance that is never shut down must not outlive its use.

``MegatronLLM`` and ``MegatronAsyncLLM`` start a runtime loop thread and a coordinator
process. ``shutdown()`` (or leaving a ``with`` block) stops both; these tests cover an instance
that never gets it. Dropping one must release its loop thread, coordinator and KV memory, and
an instance still alive at interpreter exit must not keep the process from exiting.

Each case runs in a fresh one-GPU process, because it checks the process itself: what is still
alive after the drop, and whether the interpreter exits. A process that has not exited by the
timeout is killed with its coordinator, so a hang fails the test instead of the job.
"""

import asyncio
import gc
import json
import os
import signal
import socket
import subprocess
import sys
import weakref
from pathlib import Path

import pytest
import torch

from megatron.core.inference.apis import MegatronAsyncLLM, MegatronLLM
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.tokenizers import MegatronTokenizer
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]

REPO_ROOT = Path(__file__).resolve().parents[4]
_MODULE = "tests.unit_tests.inference.high_level_api.test_drop_without_shutdown"
# Generous for a process that builds a 2-layer model and serves one request (about a minute).
_TIMEOUT_S = 240
_REPORT = "DROP_REPORT "
_VOCAB_SIZE = 256
_MAX_SEQUENCE_LENGTH = 512

# The instance of the "keep" scenario, alive until the interpreter exits.
_KEPT = []


def _child(api: str, scenario: str) -> None:
    """Build an instance, serve one request, then drop or keep it without ``shutdown()``.

    Runs in the process that ``_run_child`` starts. For "drop", prints what is still alive
    once the instance is gone.
    """
    Utils.initialize_model_parallel(1, 1, create_gloo_process_groups=False)
    model_parallel_cuda_manual_seed(
        seed=123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
    )
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=2,  # head dim 64, which every FlashAttention version supports
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        inference_rng_tracker=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_local_spec(),
        vocab_size=_VOCAB_SIZE,
        max_sequence_length=_MAX_SEQUENCE_LENGTH,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    ).cuda()
    for param in model.parameters():
        param.data = param.data.to(torch.bfloat16)
    model.eval()
    tokenizer = MegatronTokenizer.from_pretrained(
        metadata_path={"library": "null-text"}, vocab_size=_VOCAB_SIZE
    )

    torch.cuda.synchronize()
    base_bytes = torch.cuda.memory_allocated()
    cls = MegatronAsyncLLM if api == "async" else MegatronLLM
    llm = cls(
        model=model,
        tokenizer=tokenizer,
        inference_config=InferenceConfig(
            max_sequence_length=_MAX_SEQUENCE_LENGTH, buffer_size_gb=0.5, block_size_tokens=256
        ),
    )
    engine_bytes = torch.cuda.memory_allocated() - base_bytes
    result = llm.generate([1, 2, 3], SamplingParams(num_tokens_to_generate=2))
    if asyncio.iscoroutine(result):
        asyncio.run(result)
    del result

    if scenario == "keep":
        _KEPT.append(llm)
        return

    engine = weakref.ref(llm.engine)
    loop_thread = llm._loop_manager._thread
    coordinator = llm.engine.inference_coordinator_process
    del llm
    loop_thread.join(timeout=60)
    gc.collect()
    torch.cuda.synchronize()
    report = dict(
        engine_alive=engine() is not None,
        loop_thread_alive=loop_thread.is_alive(),
        coordinator_alive=coordinator.is_alive(),
        engine_bytes=engine_bytes,
        held_bytes=torch.cuda.memory_allocated() - base_bytes,
    )
    print(_REPORT + json.dumps(report), flush=True)


def _run_child(api: str, scenario: str):
    """Run ``_child`` in a fresh world-size-1 process on this rank's GPU.

    Returns its output, its report (None if it printed none) and its exit code (None if it
    had not exited by the timeout and was killed).
    """
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # A world of its own, not a member of this test's torchrun job. So it gets none of
    # torchrun's TORCHELASTIC_* variables: with TORCHELASTIC_USE_AGENT_STORE, its rendezvous
    # would connect to torchrun's store instead of starting its own.
    env = {k: v for k, v in os.environ.items() if not k.startswith("TORCHELASTIC_")}
    env.update(
        RANK="0",
        WORLD_SIZE="1",
        LOCAL_RANK=str(Utils.local_rank % torch.cuda.device_count()),
        LOCAL_WORLD_SIZE="1",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    child = subprocess.Popen(
        [sys.executable, "-c", f"from {_MODULE} import _child; _child({api!r}, {scenario!r})"],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        # Its own process group, which the coordinator it spawns joins, to kill both.
        start_new_session=True,
    )
    try:
        output, _ = child.communicate(timeout=_TIMEOUT_S)
        returncode = child.returncode
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        output, _ = child.communicate()
        returncode = None
    reports = [line[len(_REPORT) :] for line in output.splitlines() if line.startswith(_REPORT)]
    return output, (json.loads(reports[-1]) if reports else None), returncode


@pytest.mark.parametrize("api", ["sync", "async"])
def test_dropped_instance_releases_its_runtime(api):
    """Dropping an instance without ``shutdown()`` stops its loop thread and coordinator, frees
    its engine and KV memory, and the process then exits."""
    output, report, returncode = _run_child(api, "drop")
    assert report is not None, f"the process reported nothing:\n{output[-4000:]}"
    alive = [name for name in ("engine", "loop_thread", "coordinator") if report[f"{name}_alive"]]
    assert not alive, f"still alive after the drop: {alive}; {report}\n{output[-4000:]}"
    # The KV buffer is most of what the engine allocated; what may stay is small, such as
    # cuBLAS workspaces of the requests the engine served.
    assert report["held_bytes"] < report["engine_bytes"] / 2, report
    assert returncode == 0, f"exit code {returncode} (None: hung at exit)\n{output[-4000:]}"


def test_instance_alive_at_exit_does_not_block_exit():
    """An instance that is never shut down and still referenced at interpreter exit lets the
    process exit: its coordinator does not keep the interpreter waiting."""
    output, _, returncode = _run_child("sync", "keep")
    assert returncode == 0, f"exit code {returncode} (None: hung at exit)\n{output[-4000:]}"
