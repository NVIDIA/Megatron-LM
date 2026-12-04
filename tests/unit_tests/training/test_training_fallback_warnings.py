# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Training code warns when a caller omits its process groups, and uses the groups it is given.

Each fallback to the global parallel state emits a ProcessGroupFallbackWarning that names the
function whose caller omitted the groups. The tests replace the global read with a stub, so they
run without torch.distributed.
"""

import warnings
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from megatron.core import process_groups_config
from megatron.core.process_groups_config import ProcessGroupCollection, ProcessGroupFallbackWarning
from megatron.training import training


class _GlobalRead(Exception):
    """Raised by a stubbed read of the global parallel state."""


def _raise_global_read(*args, **kwargs):
    raise _GlobalRead


@pytest.fixture(autouse=True)
def fresh_fallback_record(monkeypatch):
    """Forget which fallbacks warned, so that each test sees its own warning."""
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())


@contextmanager
def _record_fallbacks():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", ProcessGroupFallbackWarning)
        yield record


def _owners(record):
    """The functions named by the fallback warnings, in order."""
    return [
        str(w.message).split()[0]
        for w in record
        if issubclass(w.category, ProcessGroupFallbackWarning)
    ]


def _assert_warns_then_reads_global(owner, call):
    """``call`` warns that ``owner`` fell back, then reads the global parallel state."""
    with _record_fallbacks() as record, pytest.raises(_GlobalRead):
        call()
    assert _owners(record) == [owner]


class TestModelCollection:

    def test_prefers_the_model_collection_then_the_run_collection(self, monkeypatch):
        model_pg_collection, run_pg_collection = ProcessGroupCollection(), ProcessGroupCollection()
        monkeypatch.setattr(
            ProcessGroupCollection, "use_mpu_process_groups", classmethod(_raise_global_read)
        )

        with _record_fallbacks() as record:
            assert (
                training._get_model_pg_collection(
                    SimpleNamespace(pg_collection=model_pg_collection),
                    run_pg_collection,
                    owner="owner",
                )
                is model_pg_collection
            )
            assert (
                training._get_model_pg_collection(
                    SimpleNamespace(pg_collection=None), run_pg_collection, owner="owner"
                )
                is run_pg_collection
            )
        assert _owners(record) == []

    def test_without_either_warns_with_the_owner(self, monkeypatch):
        monkeypatch.setattr(
            ProcessGroupCollection, "use_mpu_process_groups", classmethod(_raise_global_read)
        )
        _assert_warns_then_reads_global(
            "evaluate",
            lambda: training._get_model_pg_collection(
                SimpleNamespace(pg_collection=None), None, owner="evaluate"
            ),
        )
