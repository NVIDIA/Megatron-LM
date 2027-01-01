# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for relinking ``overlap_param_gather`` bucket order to match forward access."""

import gc
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.distributed.distributed_data_parallel import (
    DistributedDataParallel,
    relink_param_gather_bucket_groups,
)
from megatron.core.utils import PARAM_READY_CALLBACK_ATTR, ensure_params_ready


class _DummyBucketGroup:
    def __init__(self, name: str) -> None:
        self.name = name
        self.next_param_gather_bucket_group = None
        self.param_gather_dispatched = False
        self.param_gather_handle = None

    def finish_param_sync(self, skip_next_bucket_dispatch: bool = False) -> None:
        del skip_next_bucket_dispatch


def _chain(group: _DummyBucketGroup | None) -> list[str]:
    names = []
    cur = group
    while cur is not None:
        names.append(cur.name)
        cur = cur.next_param_gather_bucket_group
    return names


def test_relink_param_gather_bucket_groups_valid_and_invalid_orders():
    groups = [_DummyBucketGroup("g0"), _DummyBucketGroup("g1"), _DummyBucketGroup("g2")]
    groups[2].next_param_gather_bucket_group = groups[1]
    groups[1].next_param_gather_bucket_group = groups[0]

    assert relink_param_gather_bucket_groups(groups, [1, 2, 0]) is True
    assert _chain(groups[1]) == ["g1", "g2", "g0"]
    assert groups[0].next_param_gather_bucket_group is None

    # Incomplete, duplicate, or None orders leave existing links untouched.
    assert relink_param_gather_bucket_groups(groups, [0, 1]) is False
    assert relink_param_gather_bucket_groups(groups, [0, 0, 2]) is False
    assert relink_param_gather_bucket_groups(groups, None) is False
    assert _chain(groups[1]) == ["g1", "g2", "g0"]

    # Empty list is a valid trivial no-op.
    assert relink_param_gather_bucket_groups([], []) is True
    assert relink_param_gather_bucket_groups([], None) is False


def test_relink_param_gather_bucket_groups_rejects_rank_disagreement():
    groups = [_DummyBucketGroup("g0"), _DummyBucketGroup("g1"), _DummyBucketGroup("g2")]
    groups[2].next_param_gather_bucket_group = groups[1]
    groups[1].next_param_gather_bucket_group = groups[0]
    fake_pg = object()

    def _fake_all_gather_object(gathered, local_obj, group=None):
        assert group is fake_pg
        gathered[0] = local_obj
        gathered[1] = [0, 2, 1]

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather_object),
    ):
        assert relink_param_gather_bucket_groups(groups, [1, 2, 0], fake_pg) is False

    assert _chain(groups[2]) == ["g2", "g1", "g0"]


class _EarlyConsumerBlock(torch.nn.Module):
    """Simulates a module whose forward reads another module's weight ahead of registration."""

    def __init__(self, first_linear: torch.nn.Linear, second_linear: torch.nn.Linear) -> None:
        super().__init__()
        self.first_linear = first_linear
        self.second_linear = second_linear

    def forward(
        self,
        x: torch.Tensor,
        *,
        fail: bool = False,
        only_first: bool = False,
        skip_ready_callback: bool = False,
    ) -> torch.Tensor:
        if only_first:
            return self.first_linear(x)
        if not skip_ready_callback:
            ensure_params_ready([self.second_linear.weight])
        if fail:
            raise RuntimeError("forward failure")
        y = self.first_linear(x)
        return self.second_linear(y)


def _make_fake_ddp_for_probe(module: torch.nn.Module):
    first = _DummyBucketGroup("first")
    second = _DummyBucketGroup("second")
    first.next_param_gather_bucket_group = second  # Deliberately wrong before alignment.
    calls = []

    cb_first = lambda: calls.append("first")  # noqa: E731
    cb_second = lambda: calls.append("second")  # noqa: E731
    setattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR, cb_first)
    setattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR, cb_second)

    ddp = object.__new__(DistributedDataParallel)
    torch.nn.Module.__init__(ddp)
    ddp.ddp_config = SimpleNamespace(overlap_param_gather=True, align_param_gather=False)
    ddp.use_forward_hook = False
    ddp.overlap_param_gather_with_optimizer_step = False
    ddp.module = module
    ddp.bucket_groups = [first, second]
    ddp.expert_parallel_bucket_groups = []
    ddp.param_to_bucket_group = {
        module.first_linear.weight: first,
        module.second_linear.weight: second,
    }
    ddp.intra_dp_cp_group = None
    ddp.intra_expt_dp_group = None
    return ddp, first, second, cb_first, cb_second, calls


def test_observe_and_apply_param_gather_order_captures_ready_callbacks_and_restores_hooks():
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, first, second, cb_first, cb_second, calls = _make_fake_ddp_for_probe(module)

    ddp.observe_param_gather_order_on_next_forward()
    ddp.observe_param_gather_order_on_next_forward()  # Idempotent when already armed.
    out = module(torch.ones(2, 4))
    assert out.shape == (2, 4)

    result = ddp.apply_observed_param_gather_order()
    assert result["dense"] == {"observed_order": [1, 0], "applied": True}
    assert ddp.last_param_gather_order_alignment["dense"] == {
        "observed_order": [1, 0],
        "applied": True,
    }
    assert second.next_param_gather_bucket_group is first
    assert first.next_param_gather_bucket_group is None

    # Original callbacks and clean hook state must be restored.
    assert getattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_first
    assert getattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_second
    assert calls == ["second"]
    assert not module._forward_hooks
    assert not module._forward_pre_hooks
    assert not module.first_linear._forward_pre_hooks
    assert not module.second_linear._forward_pre_hooks


def test_observe_and_apply_param_gather_order_ignores_reads_before_root_forward_entry():
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, first, second, cb_first, cb_second, calls = _make_fake_ddp_for_probe(module)

    ddp.observe_param_gather_order_on_next_forward()
    # A parameter read before root forward enters must not enter the observed forward order.
    ensure_params_ready([module.second_linear.weight])
    out = module(torch.ones(2, 4), only_first=True)
    assert out.shape == (2, 4)

    result = ddp.apply_observed_param_gather_order()
    assert result["dense"] == {"observed_order": [0], "applied": False}
    assert first.next_param_gather_bucket_group is second
    assert getattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_first
    assert getattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_second
    assert calls == ["second"]
    assert not module._forward_hooks
    assert not module._forward_pre_hooks


def test_observe_param_gather_order_cleans_up_even_if_forward_raises():
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, first, second, cb_first, cb_second, calls = _make_fake_ddp_for_probe(module)

    later_always_calls = 0

    def _later_user_hook(_mod, _args, _out) -> None:
        nonlocal later_always_calls
        later_always_calls += 1

    ddp.observe_param_gather_order_on_next_forward()
    user_handle = module.register_forward_hook(_later_user_hook, always_call=True)
    with pytest.raises(RuntimeError, match="forward failure"):
        module(torch.ones(2, 4), fail=True)

    # Probe records no observed order and leaves zero extra root forward hooks.
    assert later_always_calls == 1
    assert getattr(ddp, "_observed_param_gather_order", None) is None
    assert first.next_param_gather_bucket_group is second
    assert getattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_first
    assert getattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_second
    assert calls == ["second"]
    assert set(module._forward_hooks.keys()) == {user_handle.id}
    assert not module._forward_pre_hooks
    assert not module.first_linear._forward_pre_hooks
    assert not module.second_linear._forward_pre_hooks


def test_observe_param_gather_order_mid_forward_failure_performs_no_collectives():
    """Mid-forward failure propagates directly without triggering collective calls or masking."""
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, first, second, cb_first, cb_second, _calls = _make_fake_ddp_for_probe(module)
    ddp.intra_dp_cp_group = object()

    def _forbid_collective(*_args, **_kwargs):
        raise AssertionError("must not call collective during forward or unwind")

    ddp.observe_param_gather_order_on_next_forward()
    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_gather_object", side_effect=_forbid_collective),
        pytest.raises(RuntimeError, match="forward failure") as exc_info,
    ):
        module(torch.ones(2, 4), fail=True)

    assert exc_info.value.__cause__ is None
    assert getattr(ddp, "_observed_param_gather_order", None) is None
    assert not ddp._param_gather_order_probe_active
    assert first.next_param_gather_bucket_group is second
    assert getattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_first
    assert getattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_second


def test_observe_param_gather_order_rearm_inside_always_call_hook_on_failure():
    """Re-arming from an always_call=True unwind hook preserves errors and arms the next pass."""
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, first, second, _cb_first, _cb_second, _calls = _make_fake_ddp_for_probe(module)

    second_hook_calls = 0

    def _rearm_hook(_mod, _args, _out) -> None:
        ddp.observe_param_gather_order_on_next_forward()

    def _second_hook(_mod, _args, _out) -> None:
        nonlocal second_hook_calls
        second_hook_calls += 1

    ddp.observe_param_gather_order_on_next_forward()
    h1 = module.register_forward_hook(_rearm_hook, always_call=True)
    h2 = module.register_forward_hook(_second_hook, always_call=True)

    with pytest.raises(RuntimeError, match="forward failure"):
        module(torch.ones(2, 4), fail=True)

    assert second_hook_calls == 1
    assert getattr(ddp, "_observed_param_gather_order", None) is None
    assert first.next_param_gather_bucket_group is second

    # Clean up _rearm_hook before the next pass so it does not re-arm indefinitely.
    h1.remove()
    module(torch.ones(2, 4))
    assert second_hook_calls == 2
    result = ddp.apply_observed_param_gather_order()
    assert result["dense"] == {"observed_order": [1, 0], "applied": True}
    assert second.next_param_gather_bucket_group is first
    assert first.next_param_gather_bucket_group is None
    assert set(module._forward_hooks.keys()) == {h2.id}


@pytest.mark.parametrize("fail_in_post_hook", [False, True])
def test_apply_observed_param_gather_order_two_rank_asymmetric_failure_and_late_post_hook(
    fail_in_post_hook,
):
    """Asymmetric rank failure (forward or late post-hook) never blocks peers and rejects relink."""
    fake_pg = object()
    barrier = threading.Barrier(2, timeout=10.0)
    slots: list[object] = [None, None]
    local = threading.local()

    def _all_gather_object(gathered, local_obj, group=None):
        assert group is fake_pg
        slots[local.rank] = local_obj
        barrier.wait()
        gathered[:] = list(slots)
        barrier.wait()

    setup: list[tuple[DistributedDataParallel, _DummyBucketGroup, _DummyBucketGroup]] = []
    modules: list[torch.nn.Module] = []
    forward_errors: list[BaseException | None] = [None, None]
    apply_results: list[dict[str, dict[str, object]] | None] = [None, None]

    for rank in range(2):
        mod = _EarlyConsumerBlock(
            torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
        )
        ddp, first, second, _cb1, _cb2, _calls = _make_fake_ddp_for_probe(mod)
        ddp.intra_dp_cp_group = fake_pg
        ddp.observe_param_gather_order_on_next_forward()
        if fail_in_post_hook and rank == 1:

            def _failing_post_hook(_mod, _args, _out) -> None:
                raise RuntimeError("late post-hook failure")

            mod.register_forward_hook(_failing_post_hook)
        setup.append((ddp, first, second))
        modules.append(mod)

    def _worker(rank: int) -> None:
        local.rank = rank
        try:
            modules[rank](torch.ones(2, 4), fail=(not fail_in_post_hook and rank == 1))
        except BaseException as exc:
            forward_errors[rank] = exc
        apply_results[rank] = setup[rank][0].apply_observed_param_gather_order()

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_gather_object", side_effect=_all_gather_object),
    ):
        threads = [threading.Thread(target=_worker, args=(r,)) for r in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15.0)
            assert not thread.is_alive(), "Distributed forward/apply worker timed out"

    expected_msg = "late post-hook failure" if fail_in_post_hook else "forward failure"
    assert forward_errors[0] is None
    assert isinstance(forward_errors[1], RuntimeError)
    assert expected_msg in str(forward_errors[1])
    assert apply_results[0]["dense"] == {"observed_order": [1, 0], "applied": False}
    assert apply_results[1]["dense"] == {"observed_order": None, "applied": False}
    for _ddp, first, second in setup:
        assert first.next_param_gather_bucket_group is second


@pytest.mark.parametrize("apply_between_forwards", [False, True])
def test_asymmetric_always_call_rearm_two_consecutive_forwards_no_deadlock(apply_between_forwards):
    """Rank-local always_call re-arm across asymmetric failure never hangs the next forward."""
    fake_pg = object()
    barrier = threading.Barrier(2, timeout=10.0)
    slots: list[object] = [None, None]
    local = threading.local()

    def _all_gather_object(gathered, local_obj, group=None):
        assert group is fake_pg
        slots[local.rank] = local_obj
        barrier.wait()
        gathered[:] = list(slots)
        barrier.wait()

    setup: list[tuple[DistributedDataParallel, _DummyBucketGroup, _DummyBucketGroup]] = []
    modules: list[torch.nn.Module] = []
    first_errors: list[BaseException | None] = [None, None]
    mid_results: list[dict[str, dict[str, object]] | None] = [None, None]
    final_results: list[dict[str, dict[str, object]] | None] = [None, None]

    for _rank in range(2):
        mod = _EarlyConsumerBlock(
            torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
        )
        ddp, first, second, _cb1, _cb2, _calls = _make_fake_ddp_for_probe(mod)
        ddp.intra_dp_cp_group = fake_pg
        ddp.observe_param_gather_order_on_next_forward()

        def _rearm_on_error(_mod, _args, out, *, target_ddp=ddp) -> None:
            if out is None:
                target_ddp.observe_param_gather_order_on_next_forward()

        mod.register_forward_hook(_rearm_on_error, always_call=True)
        setup.append((ddp, first, second))
        modules.append(mod)

    def _worker(rank: int) -> None:
        local.rank = rank
        try:
            modules[rank](torch.ones(2, 4), fail=(rank == 1))
        except BaseException as exc:
            first_errors[rank] = exc

        if apply_between_forwards:
            mid_results[rank] = setup[rank][0].apply_observed_param_gather_order()

        # Both ranks execute Forward 2 cleanly even when only rank 1 re-armed.
        modules[rank](torch.ones(2, 4))
        final_results[rank] = setup[rank][0].apply_observed_param_gather_order()

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_gather_object", side_effect=_all_gather_object),
    ):
        threads = [threading.Thread(target=_worker, args=(r,)) for r in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15.0)
            assert not thread.is_alive(), "Two-forward asymmetric retry worker timed out"

    assert first_errors[0] is None
    assert isinstance(first_errors[1], RuntimeError)
    assert "forward failure" in str(first_errors[1])

    if apply_between_forwards:
        assert mid_results[0]["dense"] == {"observed_order": [1, 0], "applied": False}
        assert mid_results[1]["dense"] == {"observed_order": None, "applied": False}
        assert final_results[0]["dense"] == {"observed_order": None, "applied": False}
        assert final_results[1]["dense"] == {"observed_order": None, "applied": False}
        for ddp, first, second in setup:
            assert not ddp._param_gather_order_probe_active
            assert first.next_param_gather_bucket_group is second
    else:
        assert final_results[0]["dense"] == {"observed_order": [1, 0], "applied": True}
        assert final_results[1]["dense"] == {"observed_order": [1, 0], "applied": True}
        for ddp, first, second in setup:
            assert not ddp._param_gather_order_probe_active
            assert second.next_param_gather_bucket_group is first
            assert first.next_param_gather_bucket_group is None


def test_compile_after_arming_does_not_retrigger_retired_probe():
    """Capturing _call_impl while armed does not re-run observation once retired."""
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, first, second, cb_first, cb_second, _calls = _make_fake_ddp_for_probe(module)

    ddp.observe_param_gather_order_on_next_forward()
    # Simulate Module.compile() capturing the armed _call_impl into _compiled_call_impl.
    compiled_calls = 0
    captured_impl = module._call_impl

    def _identity_compiled(*args, **kwargs):
        nonlocal compiled_calls
        compiled_calls += 1
        return captured_impl(*args, **kwargs)

    module._compiled_call_impl = _identity_compiled

    out1 = module(torch.ones(2, 4))
    assert out1.shape == (2, 4)
    assert compiled_calls == 1
    first_result = ddp.apply_observed_param_gather_order()
    assert first_result["dense"] == {"observed_order": [1, 0], "applied": True}
    assert second.next_param_gather_bucket_group is first

    # Subsequent compiled invocation delegates straight to orig_call with no observation recorded.
    out2 = module(torch.ones(2, 4), only_first=True)
    assert out2.shape == (2, 4)
    assert compiled_calls == 2
    assert getattr(ddp, "_observed_param_gather_order", None) is None
    second_result = ddp.apply_observed_param_gather_order()
    assert second_result["dense"] == {"observed_order": None, "applied": False}
    assert second.next_param_gather_bucket_group is first
    assert getattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_first
    assert getattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_second


@pytest.mark.parametrize("use_forward_hook", [False, True])
def test_observe_param_gather_order_deferred_rearm_failure_preserves_forward_error(
    use_forward_hook,
):
    """Retry wrapper-factory failure during unwind rolls back hooks/callbacks and keeps error."""
    import megatron.core.distributed.distributed_data_parallel as ddp_mod

    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, first, second, cb_first, cb_second, _calls = _make_fake_ddp_for_probe(module)
    ddp.use_forward_hook = use_forward_hook
    ddp.remove_forward_pre_hook_handles = {}
    if use_forward_hook:
        for submod in (module.first_linear, module.second_linear):
            ddp.remove_forward_pre_hook_handles[submod] = submod.register_forward_pre_hook(
                ddp._make_forward_pre_hook()
            )

    ddp.observe_param_gather_order_on_next_forward()

    def _rearm_hook(_mod, _args, _out) -> None:
        ddp.observe_param_gather_order_on_next_forward()

    module.register_forward_hook(_rearm_hook, always_call=True)

    orig_factory = ddp_mod._make_one_shot_call_wrapper

    def _failing_retry_factory(orig_call, runner):
        del orig_call, runner
        raise MemoryError("retry oom")

    with (
        patch.object(ddp_mod, "_make_one_shot_call_wrapper", side_effect=_failing_retry_factory),
        pytest.raises(RuntimeError, match="forward failure") as exc_info,
    ):
        assert callable(orig_factory)
        module(torch.ones(2, 4), fail=True, skip_ready_callback=use_forward_hook)

    assert exc_info.value.__context__ is None
    assert ddp._param_gather_order_probe_active is False
    assert getattr(ddp, "_observed_param_gather_order", None) is None
    assert first.next_param_gather_bucket_group is second
    assert getattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_first
    assert getattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_second
    assert not module._forward_pre_hooks
    if use_forward_hook:
        assert set(module.first_linear._forward_pre_hooks.keys()) == {
            ddp.remove_forward_pre_hook_handles[module.first_linear].id
        }
        assert set(module.second_linear._forward_pre_hooks.keys()) == {
            ddp.remove_forward_pre_hook_handles[module.second_linear].id
        }
    else:
        assert not module.first_linear._forward_pre_hooks
        assert not module.second_linear._forward_pre_hooks


def test_cleanup_does_not_clobber_rewrapped_param_ready_callback():
    """Old observer cleanup preserves callbacks installed later when module is re-wrapped."""
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, _first, _second, _cb_first, _cb_second, old_calls = _make_fake_ddp_for_probe(module)
    ddp.observe_param_gather_order_on_next_forward()

    new_calls: list[str] = []
    new_cb_first = lambda: new_calls.append("new_first")  # noqa: E731
    new_cb_second = lambda: new_calls.append("new_second")  # noqa: E731
    setattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR, new_cb_first)
    setattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR, new_cb_second)

    result = ddp.apply_observed_param_gather_order()
    assert result["dense"] == {"observed_order": None, "applied": False}
    assert getattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR) is new_cb_first
    assert getattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR) is new_cb_second

    ensure_params_ready([module.first_linear.weight])
    assert new_calls == ["new_first"]
    assert old_calls == []


def test_recompile_after_arming_preserves_newer_compiled_callable():
    """Canceling after Module.compile() replaces _compiled_call_impl keeps the newer callable."""
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, _first, _second, cb_first, cb_second, _calls = _make_fake_ddp_for_probe(module)

    orig_call_impl = module._call_impl
    newer_calls = 0

    def _old_compiled(*args, **kwargs):
        return orig_call_impl(*args, **kwargs)

    def _newer_compiled(*args, **kwargs):
        nonlocal newer_calls
        newer_calls += 1
        return orig_call_impl(*args, **kwargs)

    module._compiled_call_impl = _old_compiled
    ddp.observe_param_gather_order_on_next_forward()
    # Overwrite _compiled_call_impl before forward (simulating a second compile() call).
    module._compiled_call_impl = _newer_compiled

    out = module(torch.ones(2, 4))
    assert out.shape == (2, 4)
    assert newer_calls == 1

    result = ddp.apply_observed_param_gather_order()
    assert result["dense"] == {"observed_order": None, "applied": False}
    assert module._compiled_call_impl is _newer_compiled
    assert ddp._param_gather_order_probe_active is False
    assert getattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_first
    assert getattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_second


@pytest.mark.parametrize("cancel_before_forward", [False, True])
def test_retired_compiled_probe_releases_ddp_wrapper(cancel_before_forward):
    """Compiled wrapper referencing retired probe does not retain the DDP wrapper."""
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, first, second, _cb_first, _cb_second, _calls = _make_fake_ddp_for_probe(module)
    ddp_ref = weakref.ref(ddp)

    ddp.observe_param_gather_order_on_next_forward()
    captured_impl = module._call_impl

    def _identity_compiled(*args, **kwargs):
        return captured_impl(*args, **kwargs)

    module._compiled_call_impl = _identity_compiled

    if not cancel_before_forward:
        out = module(torch.ones(2, 4))
        assert out.shape == (2, 4)

    result = ddp.apply_observed_param_gather_order()
    assert result["dense"]["applied"] is (not cancel_before_forward)

    del ddp, first, second
    gc.collect()
    assert ddp_ref() is None
    assert module(torch.ones(2, 4), only_first=True).shape == (2, 4)


def test_apply_observed_param_gather_order_while_unexecuted_disarms_probe():
    """Calling apply before forward executes cleanly disarms hooks and returns applied=False."""
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, first, second, cb_first, cb_second, _calls = _make_fake_ddp_for_probe(module)

    ddp.observe_param_gather_order_on_next_forward()
    assert ddp._param_gather_order_probe_active is True

    result = ddp.apply_observed_param_gather_order()
    assert result["dense"] == {"observed_order": None, "applied": False}
    assert ddp._param_gather_order_probe_active is False
    assert first.next_param_gather_bucket_group is second
    assert getattr(module.first_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_first
    assert getattr(module.second_linear.weight, PARAM_READY_CALLBACK_ATTR) is cb_second
    assert not module._forward_hooks
    assert not module._forward_pre_hooks
    assert not module.first_linear._forward_pre_hooks
    assert not module.second_linear._forward_pre_hooks


@pytest.mark.parametrize("user_hook_prepend", [False, True])
def test_observe_and_apply_param_gather_order_matches_ddp_pre_hook_readiness_order(
    user_hook_prepend,
):
    """Recording at DDP _finish_param_sync_for_bucket_group tracks exact readiness order."""
    module = _EarlyConsumerBlock(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    ddp, first, second, _cb_first, _cb_second, _calls = _make_fake_ddp_for_probe(module)
    ddp.use_forward_hook = True
    ddp.remove_forward_pre_hook_handles = {}
    for submod in (module.first_linear, module.second_linear):
        ddp.remove_forward_pre_hook_handles[submod] = submod.register_forward_pre_hook(
            ddp._make_forward_pre_hook()
        )

    def _user_early_read(_mod, _args) -> None:
        ensure_params_ready([module.second_linear.weight])

    user_handle = module.first_linear.register_forward_pre_hook(
        _user_early_read, prepend=user_hook_prepend
    )
    ddp.observe_param_gather_order_on_next_forward()
    out = module(torch.ones(2, 4), skip_ready_callback=True)
    user_handle.remove()
    assert out.shape == (2, 4)

    result = ddp.apply_observed_param_gather_order()
    expected_order = [1, 0] if user_hook_prepend else [0, 1]
    assert result["dense"] == {"observed_order": expected_order, "applied": True}
    if user_hook_prepend:
        assert second.next_param_gather_bucket_group is first
        assert first.next_param_gather_bucket_group is None
    else:
        assert first.next_param_gather_bucket_group is second
        assert second.next_param_gather_bucket_group is None
