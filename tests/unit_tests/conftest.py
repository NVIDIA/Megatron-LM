# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed

from megatron.core import config
from megatron.core.utils import is_te_min_version
from tests.test_utils.python_scripts.download_unit_tests_dataset import download_and_extract_asset
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import (
    Utils,
    reset_transient_process_state,
    restore_process_state,
    snapshot_process_state,
    te_reads_legacy_grouped_env,
)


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


def _selected_by(nodeid, selection):
    """Whether a selection entry names this item: its node id, or a function (all its
    parametrizations), class, file or directory that contains it."""
    name = nodeid.split("[", 1)[0]
    if nodeid in selection or name in selection:
        return True
    parts = name.split("::")
    if any("::".join(parts[:end]) in selection for end in range(1, len(parts))):
        return True
    path = Path(parts[0]).parent
    while str(path) != ".":
        if str(path) in selection:
            return True
        path = path.parent
    return False


def _deselect(config, items, keep):
    kept = [item for position, item in enumerate(items) if keep(position, item)]
    if len(kept) < len(items):
        kept_ids = {id(item) for item in kept}
        config.hook.pytest_deselected(items=[item for item in items if id(item) not in kept_ids])
        items[:] = kept


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Narrow the collected tests to run_ci_test.sh's selection and to this shard's share.

    UNIT_TEST_SELECTION names a file of selection entries, one per line: node ids, or
    the functions, classes, files or directories that contain them. Only the items they
    name stay. run_ci_test.sh's one-GPU lane collects whole files and narrows them this way,
    because a node id selected at a larger world size need not exist at one rank.

    UNIT_TEST_SHARD="<index>/<count>" then keeps every count-th remaining test, starting at
    index. Both run after marker and keyword deselection, and every rank of a shard
    collects the same items in the same order, so the shards split the selection
    without overlap and each test still runs on all ranks of its shard.
    """
    selection_file = os.environ.get("UNIT_TEST_SELECTION")
    if selection_file:
        selection = set(Path(selection_file).read_text().split("\n")) - {""}
        _deselect(config, items, lambda _, item: _selected_by(item.nodeid, selection))
    shard = os.environ.get("UNIT_TEST_SHARD")
    if shard:
        index, count = (int(part) for part in shard.split("/"))
        _deselect(config, items, lambda position, _: position % count == index)


def pytest_runtest_logreport(report):
    if report.failed:
        rank = os.environ.get("RANK", "?")
        print(
            f"\n[rank {rank}] {report.nodeid} ({report.when})\n" f"{report.longreprtext}",
            file=sys.stderr,
            flush=True,
        )


@pytest.fixture(autouse=True)
def experimental(request):
    """Simple fixture setting the experimental flag [CPU | GPU]"""
    config.ENABLE_EXPERIMENTAL = request.config.getoption("--experimental") is True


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
