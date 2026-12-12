# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Compatibility and native first-use tests for singleton process-group options."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import megatron.core.parallel_state as ps
from tests.unit_tests.test_utilities import Utils


class _NCCLOptions:
    """Stand-in exposing the optional PyTorch lazy-initialization field."""

    def __init__(self) -> None:
        self.lazy_init = False
        self.is_high_priority_stream = False
        self.config = SimpleNamespace(max_ctas=32)


class _NCCL2Backend:
    """Stand-in for the concrete CUDA backend of the default process group."""


@pytest.fixture
def group_calls(monkeypatch):
    """Capture group creation without allocating a native communicator."""
    calls = []

    def new_group(**kwargs):
        ranks = kwargs["ranks"]
        if ranks is None or 0 in ranks:
            group = object()
        elif kwargs["use_local_synchronization"]:
            group = None
        else:
            group = torch.distributed.GroupMember.NON_GROUP_MEMBER
        calls.append((kwargs, group))
        return group

    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    monkeypatch.setattr(torch.distributed, "get_backend", Mock(return_value="nccl"))
    monkeypatch.setattr(
        torch.distributed, "ProcessGroupNCCL", SimpleNamespace(Options=_NCCLOptions), raising=False
    )
    monkeypatch.setattr(torch.distributed, "ProcessGroupNCCL2", _NCCL2Backend, raising=False)
    world = SimpleNamespace(_get_backend=Mock(return_value=_NCCL2Backend()))
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(WORLD=world))
    monkeypatch.setattr(ps, "is_torch_min_version", lambda version: True)
    monkeypatch.setattr(ps, "_global_process_group_list", None)
    return calls


@pytest.mark.parametrize("backend", [None, "nccl"])
@pytest.mark.parametrize("ranks_factory", [list, tuple, range])
def test_singleton_default_options(group_calls, backend, ranks_factory):
    """Only the options change; group arguments and tracking remain intact."""
    ranks = range(1) if ranks_factory is range else ranks_factory([0])
    timeout = timedelta(seconds=123)
    group = ps.create_group(
        ranks,
        timeout=timeout,
        backend=backend,
        use_local_synchronization=True,
        group_desc="singleton",
    )
    kwargs, returned_group = group_calls[0]
    options = kwargs["pg_options"]
    assert isinstance(options, _NCCLOptions)
    assert options.lazy_init is True
    assert options.is_high_priority_stream is False
    assert options.config.max_ctas == 32
    assert kwargs == {
        "ranks": ranks,
        "timeout": timeout,
        "backend": backend,
        "pg_options": options,
        "use_local_synchronization": True,
        "group_desc": "singleton",
    }
    assert kwargs["ranks"] is ranks
    assert group is returned_group
    assert ps._global_process_group_list == [None, group]
    torch.distributed.get_backend.assert_called_once_with()


@pytest.mark.parametrize("lazy_init", [False, True])
def test_explicit_options_are_authoritative(group_calls, lazy_init):
    """Preserve caller-owned options, including explicit eager initialization."""
    options = _NCCLOptions()
    options.lazy_init = lazy_init
    options.is_high_priority_stream = True
    options.config.max_ctas = 8
    ps.create_group([0], pg_options=options)
    assert group_calls[0][0]["pg_options"] is options
    assert options.lazy_init is lazy_init
    assert options.is_high_priority_stream is True
    assert options.config.max_ctas == 8
    torch.distributed.get_backend.assert_not_called()


@pytest.mark.parametrize("options", [object(), SimpleNamespace(custom=True)])
def test_custom_options_are_forwarded(group_calls, options):
    """Do not inspect, clone or mutate an arbitrary backend's explicit options."""
    ps.create_group([0], backend="nccl", pg_options=options)
    assert group_calls[0][0]["pg_options"] is options
    torch.distributed.get_backend.assert_not_called()


@pytest.mark.parametrize("backend", ["gloo", "mpi", "ucc", "undefined", "cpu:gloo,cuda:nccl"])
def test_other_backends_are_unchanged(group_calls, backend):
    """Do not infer a pure NCCL backend from a mapped or mixed backend string."""
    ps.create_group([0], backend=backend)
    assert group_calls[0][0]["backend"] == backend
    assert group_calls[0][0]["pg_options"] is None
    torch.distributed.get_backend.assert_not_called()


@pytest.mark.parametrize("backend", ["gloo", "undefined", "cpu:gloo,cuda:nccl"])
def test_other_default_backends_are_unchanged(group_calls, backend):
    """Resolve the default backend without changing the backend keyword."""
    torch.distributed.get_backend.return_value = backend
    ps.create_group([0])
    assert group_calls[0][0]["backend"] is None
    assert group_calls[0][0]["pg_options"] is None
    torch.distributed.get_backend.assert_called_once_with()


def test_legacy_nccl_preserves_device_bound_split_and_timeout(group_calls):
    """Leave backend options unset so PyTorch can split from a device-bound legacy group."""
    world = torch.distributed.group.WORLD
    world.bound_device_id = torch.device("cuda", 0)
    world._get_backend.return_value = object()
    timeout = timedelta(minutes=30)
    ps.create_group([0], backend="nccl", timeout=timeout)
    kwargs, _ = group_calls[0]
    assert kwargs["pg_options"] is None
    assert kwargs["timeout"] == timeout
    world._get_backend.assert_called_once_with(torch.device("cuda"))


def test_explicit_nccl_does_not_infer_subgroup_backend_from_gloo_world(group_calls):
    """A Gloo world cannot confirm how the nccl registration creates subgroups."""
    torch.distributed.get_backend.return_value = "gloo"
    ps.create_group([0], backend="nccl")
    assert group_calls[0][0]["pg_options"] is None
    torch.distributed.group.WORLD._get_backend.assert_not_called()


@pytest.mark.parametrize("support", ["no_nccl2", "no_nccl", "no_options", "no_lazy_init"])
def test_unsupported_torch_keeps_default_options(group_calls, monkeypatch, support):
    """Missing optional APIs must not become a new runtime requirement."""
    if support == "no_nccl2":
        monkeypatch.delattr(torch.distributed, "ProcessGroupNCCL2")
    elif support == "no_nccl":
        monkeypatch.delattr(torch.distributed, "ProcessGroupNCCL")
    elif support == "no_options":
        monkeypatch.setattr(torch.distributed, "ProcessGroupNCCL", SimpleNamespace())
    else:
        monkeypatch.setattr(
            torch.distributed, "ProcessGroupNCCL", SimpleNamespace(Options=SimpleNamespace)
        )
    ps.create_group([0], backend="nccl")
    assert group_calls[0][0]["pg_options"] is None


@pytest.mark.parametrize("ranks", [None, [], [0, 1], (0, 1), range(2), {0}])
def test_other_memberships_keep_default_options(group_calls, ranks):
    """Do not introduce multi-rank lazy initialization or reinterpret other containers."""
    ps.create_group(ranks)
    assert group_calls[0][0]["ranks"] is ranks
    assert group_calls[0][0]["pg_options"] is None
    torch.distributed.get_backend.assert_not_called()


@pytest.mark.parametrize("local_sync", [False, True])
def test_nonmember_group_and_call_order(group_calls, local_sync):
    """Create every requested group, including nonmembers and identical memberships."""
    groups = [
        ps.create_group(ranks, use_local_synchronization=local_sync)
        for ranks in ([1], [0], [0], [0, 1])
    ]
    assert [call[0]["ranks"] for call in group_calls] == [[1], [0], [0], [0, 1]]
    expected_nonmember = None if local_sync else torch.distributed.GroupMember.NON_GROUP_MEMBER
    assert groups[0] == expected_nonmember
    assert len({id(group) for group in groups[1:]}) == 3
    assert ps._global_process_group_list == [None, *groups[1:]]
    first_options, second_options = (group_calls[index][0]["pg_options"] for index in (1, 2))
    assert first_options is not second_options
    assert first_options.lazy_init is second_options.lazy_init is True
    assert group_calls[-1][0]["pg_options"] is None


@pytest.mark.parametrize("timeout", [None, timedelta(seconds=123)])
def test_old_torch_keyword_compatibility(group_calls, monkeypatch, timeout):
    """Retain the existing pre-2.4 timeout and group-description handling."""
    monkeypatch.setattr(ps, "is_torch_min_version", lambda version: False)
    monkeypatch.setattr(
        torch.distributed, "ProcessGroupNCCL", SimpleNamespace(Options=SimpleNamespace)
    )
    ps.create_group([0], backend="nccl", timeout=timeout, group_desc="old-torch")
    kwargs = group_calls[0][0]
    assert "group_desc" not in kwargs
    assert ("timeout" in kwargs) is (timeout is not None)
    assert kwargs.get("timeout") == timeout
    assert kwargs["pg_options"] is None


def test_native_singleton_first_use_and_distinct_groups(monkeypatch):
    """Real groups retain identities and support first-use collectives and multi-rank peers."""
    options_type = getattr(getattr(torch.distributed, "ProcessGroupNCCL", None), "Options", None)
    if options_type is None or not hasattr(options_type(), "lazy_init"):
        pytest.skip("PyTorch does not expose NCCL Options.lazy_init")

    Utils.initialize_distributed()
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    world = torch.distributed.group.WORLD
    device = torch.device("cuda")
    world_backend = world._get_backend(device)
    if not isinstance(world_backend, getattr(torch.distributed, "ProcessGroupNCCL2", ())):
        pytest.skip("This test requires an active NCCL2 backend")
    default_lazy = world_backend.options.lazy_init
    monkeypatch.setattr(ps, "_global_process_group_list", None)
    member_groups = []
    multi_group = None
    try:
        # All ranks issue every creation in the same order. Identical membership
        # must still produce independent groups on the member rank.
        for member in range(world_size):
            for _ in range(2):
                group = ps.create_group([member], backend="nccl")
                if member == rank:
                    member_groups.append(group)
                    assert torch.distributed.get_process_group_ranks(group) == [rank]
                    assert group._get_backend(device).comm_ptr == 0
        assert len(member_groups) == 2
        assert member_groups[0] is not member_groups[1]
        assert ps._global_process_group_list == [None, *member_groups]
        for group in member_groups:
            backend = group._get_backend(device)
            # The second communicator must still be absent after the first all-reduce.
            assert backend.comm_ptr == 0
            assert not backend.supports_splitting
            value = torch.tensor([rank + 1.0], device="cuda")
            torch.distributed.all_reduce(value, group=group)
            assert value.item() == rank + 1.0
            assert backend.comm_ptr != 0
            assert backend.supports_splitting

        if world_size > 1:
            multi_group = ps.create_group(list(range(world_size)), backend="nccl")
            assert (
                multi_group._get_backend(torch.device("cuda")).options.lazy_init
                is options_type().lazy_init
            )
            value = torch.tensor([rank + 1.0], device="cuda")
            torch.distributed.all_reduce(value, group=multi_group)
            assert value.item() == world_size * (world_size + 1) / 2
        assert torch.distributed.group.WORLD is world
        assert world._get_backend(torch.device("cuda")).options.lazy_init is default_lazy
        torch.cuda.synchronize()
    finally:
        for group in [*member_groups, multi_group]:
            if group is not None:
                torch.distributed.destroy_process_group(group)
