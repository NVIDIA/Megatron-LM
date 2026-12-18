# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from megatron.inference import utils as inference_utils
from megatron.inference.utils import exit_distributed_server


class _Exited(Exception):
    """Raised by the patched os._exit so the test can observe the exit code."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


@pytest.fixture
def fake_dist(monkeypatch):
    """Pretend torch.distributed is initialized and record teardown / exit calls."""
    calls = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: calls.append("destroy"))

    def _exit(code):
        calls.append(("exit", code))
        raise _Exited(code)

    monkeypatch.setattr(inference_utils.os, "_exit", _exit)
    return calls


class TestExitDistributedServer:
    def test_clean_exit_destroys_process_groups(self, fake_dist):
        with exit_distributed_server():
            pass
        assert fake_dist == ["destroy"]

    def test_exception_exits_without_collective_teardown(self, fake_dist, capsys):
        # A rank that raised must not enter destroy_process_group(): its peers may be inside a
        # collective it will never join, and the traceback would only print after it returned.
        with pytest.raises(_Exited):
            with exit_distributed_server():
                raise AssertionError("kernel download failed on this rank")
        assert fake_dist == [("exit", 1)]
        assert "kernel download failed on this rank" in capsys.readouterr().err

    def test_exception_exits_even_if_output_flush_fails(self, fake_dist, monkeypatch):
        # A closed output pipe must not let the error escape with the process groups still live.
        class _BrokenStream:
            def write(self, _):
                return 0

            def flush(self):
                raise BrokenPipeError

        monkeypatch.setattr(inference_utils.sys, "stdout", _BrokenStream())
        with pytest.raises(_Exited):
            with exit_distributed_server():
                raise RuntimeError("engine warmup failed on this rank")
        assert fake_dist == [("exit", 1)]

    def test_exception_without_distributed_reraises(self, monkeypatch):
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        with pytest.raises(ValueError, match="boom"):
            with exit_distributed_server():
                raise ValueError("boom")

    @staticmethod
    def _run_failing_rank(tmp_path, setup=""):
        """Run a 1-rank gloo process that raises inside exit_distributed_server()."""
        script = tmp_path / "fail.py"
        script.write_text(textwrap.dedent("""
                import sys
                import torch.distributed as dist
                from megatron.inference.utils import exit_distributed_server

                dist.init_process_group(
                    "gloo", init_method="file://STORE", rank=0, world_size=1
                )
                SETUP
                with exit_distributed_server():
                    raise RuntimeError("engine warmup failed on this rank")
                """).replace("STORE", str(tmp_path / "store")).replace("SETUP", setup))
        # tests/unit_tests/inference/<this file> -> repository root
        repo_root = str(Path(__file__).resolve().parents[3])
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [repo_root, env.get("PYTHONPATH")]))
        return subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, timeout=300, env=env
        )

    def test_failing_process_prints_traceback_and_exits_nonzero(self, tmp_path):
        result = self._run_failing_rank(tmp_path)
        assert result.returncode == 1, result.stderr
        assert "Traceback" in result.stderr
        assert "engine warmup failed on this rank" in result.stderr

    def test_failing_process_exits_nonzero_if_stdout_is_broken(self, tmp_path):
        # stdout is a closed pipe: flushing it raises BrokenPipeError, which must not replace the hard exit.
        setup = (
            "class _BrokenStream:\n"
            "    def write(self, s):\n"
            "        return len(s)\n"
            "    def flush(self):\n"
            "        raise BrokenPipeError\n"
            "sys.stdout = _BrokenStream()"
        )
        result = self._run_failing_rank(tmp_path, setup)
        assert result.returncode == 1, result.stderr
        assert "engine warmup failed on this rank" in result.stderr
