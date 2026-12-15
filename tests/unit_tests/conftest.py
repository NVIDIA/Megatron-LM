# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
import re
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed

from megatron.core import config
from megatron.core.utils import is_te_min_version
from tests.test_utils.python_scripts.download_unit_tests_dataset import download_and_extract_asset
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.shard_selection import keep_shards, record_kept_tests
from tests.unit_tests.test_utilities import (
    Utils,
    reset_transient_process_state,
    restore_process_state,
    snapshot_process_state,
    te_reads_legacy_grouped_env,
)
from tests.unit_tests.testmon_selector import _SelectionOutput


def pytest_configure(config):
    """Set NCCL defaults for the unit-test suite.

    These previously lived as ``export``s in ``tests/unit_tests/run_ci_test.sh``.
    They reduce NCCL memory usage / SM contention and were originally added to
    fix NCCL hangs observed for FSDP v1 (among other MCore algorithms). Setting
    them here — at session start, before any test initializes NCCL communicators
    — keeps that default while moving the test-bucket configuration out of the
    CI launch script and into pytest. Individual buckets that want
    production-like NCCL settings (e.g. MFSDP v2) can pop these in their own
    conftest before initializing their process group.
    """
    os.environ.setdefault("NCCL_MAX_NCHANNELS", "1")
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
    # run_ci_test.sh's unit-tests-large scope collects with UNIT_TEST_LARGE_PLAN set, and reads
    # each case's ranks from the Testmon selector's output there.
    plan = os.environ.get("UNIT_TEST_LARGE_PLAN")
    if plan:
        config.pluginmanager.register(_SelectionOutput(Path(plan)))


@pytest.fixture(scope="session", autouse=True)
def _skip_inference_cpu_affinity_check():
    """Unit-test launchers do not bind CPUs, so skip the inference CPU affinity check."""
    # A session-scoped patch, so tests' own monkeypatch fixtures keep their teardown order.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("megatron.core.inference.cpu_affinity._gpu_local_cpus", lambda: None)
        yield


def pytest_addoption(parser):
    """
    Additional command-line arguments passed to pytest.
    For now:
        --experimental: Enable the Mcore experimental flag (DEFAULT: False)
    """
    parser.addoption(
        '--experimental',
        action='store_true',
        help="pass that argument to enable experimental flag during testing (DEFAULT: False)",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Keep this job's bucket shard and this packed shard's share of the selected tests.

    UNIT_TEST_BUCKET_SHARD="<k>/<N>" (a recipe bucket with ``shards: N``) keeps the tests
    whose node id hashes to shard k. UNIT_TEST_SHARD="<index>/<count>" (run_ci_test.sh packs
    shards) then keeps every count-th remaining test, starting at index. Both run after
    marker and keyword deselection, and every rank collects the same items in the same order,
    so the shards split the selection without overlap and each test still runs on all ranks
    of its shard (shard_selection.py). A bucket shard's full or baseline run records the number
    of kept tests in UNIT_TEST_BUCKET_SHARD_RECORDS, so run_ci_test.sh can fail an empty shard.
    """
    keep_shards(
        config,
        items,
        bucket_shard=os.environ.get("UNIT_TEST_BUCKET_SHARD", ""),
        packed_shard=os.environ.get("UNIT_TEST_SHARD", ""),
    )
    record_kept_tests(os.environ.get("UNIT_TEST_BUCKET_SHARD_RECORDS", ""), len(items))


def pytest_runtest_logreport(report):
    if report.failed:
        rank = os.environ.get("RANK", "?")
        print(
            f"\n[rank {rank}] {report.nodeid} ({report.when})\n" f"{report.longreprtext}",
            file=sys.stderr,
            flush=True,
        )


def pytest_runtest_setup(item):
    """Run ``large`` tests only when the -m expression names the marker."""
    if item.get_closest_marker("large") and not re.search(
        r"\blarge\b", item.config.getoption("markexpr") or ""
    ):
        pytest.skip("large test: opt in with -m large")


@pytest.fixture(autouse=True)
def experimental(request):
    """Simple fixture setting the experimental flag [CPU | GPU]"""
    config.ENABLE_EXPERIMENTAL = request.config.getoption("--experimental") is True


EXPERIMENT_TRACKER_ENV_PREFIXES = ("WANDB_", "MLFLOW_", "COMET_")


@pytest.fixture(autouse=True)
def isolate_experiment_trackers(monkeypatch):
    """Keep a developer's or CI's tracker environment out of every test.

    Experiment logging is configured from the environment (for example WANDB_RESUME and
    MLFLOW_RUN_NAME), and SDKs read credentials and endpoints from it, so a stray variable
    could change a test's result or send its metrics to a real tracking server. Tests
    that need a variable set it themselves. W&B is also forced offline as a backstop.
    """
    for name in list(os.environ):
        if name.startswith(EXPERIMENT_TRACKER_ENV_PREFIXES):
            monkeypatch.delenv(name)
    monkeypatch.setenv("WANDB_MODE", "disabled")


@pytest.fixture
def grouped_mlp_fusions(monkeypatch):
    """Register supported TE grouped-MLP fusions with test-local state."""
    from transformer_engine.pytorch.ops.fused import grouped_mlp
    from transformer_engine.pytorch.ops.fuser import (
        OperationFuser,
        register_forward_backward_fusion,
    )

    checks = [
        grouped_mlp._GroupedMLP_CuTeGEMMBase.is_supported,
        grouped_mlp.GroupedMLP_CuTeGEMMUnary.is_supported,
    ]
    # TE 2.22 removed the separate dSReLU support cache.
    legacy_check = getattr(grouped_mlp, "_grouped_gemm_dsrelu_backward_supported", None)
    if legacy_check is not None:
        checks.append(legacy_check)
    try:
        with monkeypatch.context() as patch:
            if te_reads_legacy_grouped_env():
                patch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "1")
            # Older TE caches a disabled flag and omits registration during import.
            # Re-evaluate its real support checks and keep registry changes test-local.
            patch.setattr(
                OperationFuser,
                "forward_backward_fusion_functions",
                list(OperationFuser.forward_backward_fusion_functions),
            )
            for check in checks:
                check.cache_clear()
            for cls, name, legacy_name in (
                (grouped_mlp.GroupedMLP_CuTeGEMMGLU, "fuse_glu_ops", "fuse_ops"),
                (
                    grouped_mlp.GroupedMLP_CuTeGEMMUnary,
                    "fuse_unary_activation_ops",
                    "fuse_srelu_ops",
                ),
            ):
                fuse = getattr(grouped_mlp, name, None)
                if fuse is None:
                    fuse = getattr(grouped_mlp, legacy_name)
                if (
                    cls.is_supported()
                    and fuse not in OperationFuser.forward_backward_fusion_functions
                ):
                    register_forward_backward_fusion(fuse, prepend=True)
            yield grouped_mlp
    finally:
        # Do not leave a cached True behind after restoring the original environment.
        for check in checks:
            check.cache_clear()


@pytest.fixture
def require_te_fused_srelu_mlp(grouped_mlp_fusions):
    """Require real SReLU fusion after the shared TE setup."""
    assert grouped_mlp_fusions.GroupedMLP_CuTeGEMMUnary.is_supported(), (
        "TE fused SReLU grouped MLP remains unsupported after enabling fusion; "
        "check GPU and cuDNN frontend/kernel support"
    )


@pytest.fixture
def run_config(monkeypatch):
    """Provide a config owner for isolated training-runtime consumers."""
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.transformer import TransformerConfig
    from megatron.training import global_vars
    from megatron.training.config import (
        CheckpointConfig,
        LoggerConfig,
        PretrainConfigContainer,
        SchedulerConfig,
        TrainingConfig,
    )
    from megatron.training.models import GPTModelConfig

    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
    container = PretrainConfigContainer(
        train=TrainingConfig(),
        model=GPTModelConfig(
            transformer=TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4),
            seq_length=16,
            vocab_size=128,
        ),
        optimizer=OptimizerConfig(),
        scheduler=SchedulerConfig(),
        logger=LoggerConfig(),
        checkpoint=CheckpointConfig(),
    )
    global_vars.set_run_config(container)
    return container


def pytest_sessionfinish(session, exitstatus):
    if exitstatus == 5:
        session.exitstatus = 0


@pytest.fixture(scope="session", autouse=True)
def cleanup():
    yield
    if torch.distributed.is_initialized():
        try:
            if torch.cuda.is_available():
                torch.distributed.barrier(device_ids=[torch.cuda.current_device()])
            else:
                torch.distributed.barrier()
        except Exception:
            return
        torch.distributed.destroy_process_group()


# The tests, by path under tests/unit_tests, whose NCCL groups are destroyed when they end: the
# root files and the packages that create the most groups in their CI buckets. Elsewhere the
# groups stay until the test process exits.
DESTROY_NCCL_GROUPS_PATHS = frozenset(
    {
        "distributed",
        "fusions",
        "inference",
        "optimizer",
        "tensor_parallel",
        "training",
        "transformer",
    }
)


def _destroys_nccl_groups(request):
    parts = request.path.relative_to(Path(__file__).parent).parts
    in_scope = len(parts) == 1 or parts[0] in DESTROY_NCCL_GROUPS_PATHS
    return in_scope and not getattr(request.cls, "keep_nccl_process_groups", False)


@pytest.fixture(autouse=True)
def destroy_released_process_groups(request):
    """For a test in DESTROY_NCCL_GROUPS_PATHS, destroy the NCCL groups it released
    (Utils.destroy_nccl_process_groups) once it has ended, when nothing it built can still use
    them."""
    Utils.destroy_nccl_process_groups = _destroys_nccl_groups(request)
    yield
    Utils.destroy_released_process_groups()
    Utils.destroy_nccl_process_groups = False


@pytest.fixture(scope="function", autouse=True)
def set_env():
    if is_te_min_version("1.3"):
        os.environ['NVTE_FLASH_ATTN'] = '0'
        os.environ['NVTE_FUSED_ATTN'] = '0'


@pytest.fixture(scope="session")
def tmp_path_dist_ckpt(tmp_path_factory) -> Path:
    """Common directory for saving the checkpoint.

    Can't use pytest `tmp_path_factory` directly because directory must be shared between processes.
    The ranks of one launch share it; packed shards (UNIT_TEST_SHARD) run concurrently on the same
    node, so each gets its own.
    """

    tmp_dir = tmp_path_factory.mktemp('ignored', numbered=False)
    shard = os.environ.get("UNIT_TEST_SHARD", "").split("/")[0]
    tmp_dir = tmp_dir.parent.parent / (f'tmp_dist_ckpt_shard{shard}' if shard else 'tmp_dist_ckpt')

    if Utils.rank == 0:
        with TempNamedDir(tmp_dir, sync=False):
            yield tmp_dir

    else:
        yield tmp_dir


@pytest.fixture(scope="session", autouse=True)
def ensure_test_data():
    """Ensure test data is available at /opt/data by downloading if necessary."""
    data_path = Path("/opt/data")

    # Check if data directory exists and has content
    if not data_path.exists() or not any(data_path.iterdir()):
        print("Test data not found at /opt/data. Downloading...")

        try:
            # Download assets to /opt/data
            download_and_extract_asset(assets_dir=data_path)

            print("Test data downloaded successfully.")

        except ImportError as e:
            print(f"Failed to import download function: {e}")
            # Don't fail the tests, just warn
        except Exception as e:
            print(f"Failed to download test data: {e}")
            # Don't fail the tests, just warn
    else:
        print("Test data already available at /opt/data")


@pytest.fixture(autouse=True)
def reset_env_vars():
    """Reset environment variables"""
    # Store the original environment variables before the test
    original_env = dict(os.environ)

    # Run the test
    yield

    # After the test, restore the original environment
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture(scope="module", autouse=True)
def restore_module_process_state():
    snapshot = snapshot_process_state()
    yield
    restore_process_state(snapshot)


@pytest.fixture(scope="class", autouse=True)
def restore_class_process_state():
    snapshot = snapshot_process_state()
    yield
    restore_process_state(snapshot)


@pytest.fixture(autouse=True)
def reset_process_state():
    snapshot = snapshot_process_state()
    yield
    reset_transient_process_state()
    restore_process_state(snapshot)
