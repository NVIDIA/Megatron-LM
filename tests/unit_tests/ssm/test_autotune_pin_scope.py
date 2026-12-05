# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The SSM package pins Triton autotuning only while its own tests run."""

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

SSM_DIR = Path(__file__).resolve().parent
REPO_ROOT = SSM_DIR.parents[2]

SSM_MODULE = textwrap.dedent("""
    from megatron.core.tuning import active_policy

    def test_policy_is_pinned():
        assert active_policy().mode == "pinned"
    """)

SIBLING_MODULE = textwrap.dedent("""
    from megatron.core.tuning import active_policy

    def test_policy_is_the_default():
        policy = active_policy()
        assert policy is None or policy.mode == "auto", policy
    """)


def test_pinned_policy_ends_with_the_package(tmp_path):
    """Two SSM modules run pinned, and a test run after them sees the default policy.

    The scratch package copies this package's marker and conftest. The conftest's fixture is
    package-scoped, so without the marker it would last until the enclosing package ends and
    the sibling would still see the pinned policy.
    """
    package = tmp_path / "ssm"
    package.mkdir()
    for name in ("__init__.py", "conftest.py"):
        shutil.copy(SSM_DIR / name, package / name)
    (package / "test_first.py").write_text(SSM_MODULE)
    (package / "test_second.py").write_text(SSM_MODULE)
    (tmp_path / "test_sibling.py").write_text(SIBLING_MODULE)

    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        + ["ssm/test_first.py", "ssm/test_second.py", "test_sibling.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0 and "3 passed" in result.stdout, result.stdout + result.stderr
