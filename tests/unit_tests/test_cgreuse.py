# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""cgreuse's own tests that need no GPU (cgreuse/tests): the data format of its archives' files
(codec_test.py) and the rules for writing and reading those files (files_test.py). Each test is a
script, run in a subprocess of its own: it imports the module it tests on its own, without torch."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.mark.parametrize("name", ["codec", "files"])
def test_cgreuse(name):
    script = os.path.join(ROOT, "cgreuse", "tests", f"{name}_test.py")
    run = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-4000:]
    assert run.stdout.strip().endswith(f"{name}: all checks passed"), run.stdout[-4000:]
