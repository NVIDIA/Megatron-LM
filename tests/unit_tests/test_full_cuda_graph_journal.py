# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The journal of full-iteration CUDA graph persistence (megatron/core/full_cuda_graph_journal.py):
its checks, full_cuda_graph_journal_check.py, on one GPU. They start a process group of their own,
so they run in a subprocess, once (on rank 0 when the suite runs on several ranks)."""

import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_journal():
    if int(os.environ.get("RANK", "0")) != 0:
        pytest.skip("runs once, on rank 0")
    script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "full_cuda_graph_journal_check.py"
    )
    # Without torchrun's TORCHELASTIC_USE_AGENT_STORE, which the suite's ranks inherit: with it,
    # the script's init_process_group would wait for a store at its own address, which none serves
    env = {k: v for k, v in os.environ.items() if k != "TORCHELASTIC_USE_AGENT_STORE"}
    env["PYTHONPATH"] = os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")])
    run = subprocess.run(
        [sys.executable, script], env=env, capture_output=True, text=True, timeout=900
    )
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-4000:]
    assert run.stdout.strip().endswith("journal: all checks passed"), run.stdout[-4000:]
