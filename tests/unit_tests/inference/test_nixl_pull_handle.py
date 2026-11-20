# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU tests for NixlPullHandle terminal-state handling with a mocked NIXL agent."""

import time
from unittest import mock

import pytest

from megatron.core.inference.disaggregation.transfer_backends.nixl import NixlPullHandle


class nixlInvalidParamError(RuntimeError):
    """Stand-in for the exception NIXL raises for NIXL_ERR_INVALID_PARAM."""


def _agent(states_by_xfer, *, release_error=None, has_release=True):
    """Mock agent whose check_xfer_state follows per-transfer scripted results."""

    spec = ["check_xfer_state"] + (["release_xfer_handle"] if has_release else [])
    agent = mock.Mock(spec=spec)
    scripts = {xfer: iter(states) for xfer, states in states_by_xfer.items()}

    def check_xfer_state(xfer):
        result = next(scripts[xfer])
        if isinstance(result, Exception):
            raise result
        return result

    agent.check_xfer_state.side_effect = check_xfer_state
    if has_release and release_error is not None:
        agent.release_xfer_handle.side_effect = release_error
    return agent


def _handle(agent, xfers, *, timeout_s=30.0, age_s=60.0):
    return NixlPullHandle(
        agent=agent,
        xfers=list(xfers),
        contexts=[f"xfer-{xfer}" for xfer in xfers],
        submitted_at=time.perf_counter() - age_s,
        timeout_s=timeout_s,
    )


def _query_count(agent, xfer):
    return sum(1 for call in agent.check_xfer_state.call_args_list if call.args == (xfer,))


def test_raised_status_is_terminal_and_released():
    """Issue #7996 repro: status query raises, 30 s timeout, submitted 60 s ago."""

    error = nixlInvalidParamError("NIXL_ERR_INVALID_PARAM")
    agent = _agent({"x": [error]})
    handle = _handle(agent, ["x"])

    with pytest.raises(RuntimeError, match="NIXL transfer failed.*nixlInvalidParamError") as exc:
        handle.poll()
    assert exc.value.__cause__ is error
    assert handle.done
    assert handle.storage_safe
    agent.release_xfer_handle.assert_called_once_with("x")

    for _ in range(100):
        with pytest.raises(RuntimeError, match="NIXL transfer failed"):
            handle.poll()
    assert agent.check_xfer_state.call_count == 1
    agent.release_xfer_handle.assert_called_once_with("x")


def test_raised_status_with_failed_release_retains_storage(caplog):
    agent = _agent(
        {"x": [nixlInvalidParamError("bad")]}, release_error=RuntimeError("cannot abort")
    )
    handle = _handle(agent, ["x"])

    for _ in range(50):
        with pytest.raises(RuntimeError, match="NIXL transfer failed"):
            handle.poll()

    assert handle.done
    assert not handle.storage_safe
    assert agent.check_xfer_state.call_count == 1
    agent.release_xfer_handle.assert_called_once_with("x")
    assert caplog.text.count("could not release failed transfer") == 1


def test_raised_status_without_release_api_is_not_storage_safe():
    agent = _agent({"x": [nixlInvalidParamError("bad")]}, has_release=False)
    handle = _handle(agent, ["x"])

    with pytest.raises(RuntimeError, match="NIXL transfer failed"):
        handle.poll()

    assert handle.done
    assert not handle.storage_safe


def test_raised_status_waits_for_active_sibling():
    agent = _agent({"bad": [nixlInvalidParamError("bad")], "ok": ["PROC", "DONE"]})
    handle = _handle(agent, ["bad", "ok"], timeout_s=float("inf"))

    assert handle.poll() is False
    assert not handle.done
    assert not handle.storage_safe

    with pytest.raises(RuntimeError, match="xfer-bad: nixlInvalidParamError: bad"):
        handle.poll()
    assert handle.done
    assert handle.storage_safe
    assert _query_count(agent, "bad") == 1
    agent.release_xfer_handle.assert_called_once_with("bad")


def test_timeout_remains_reachable_after_raised_status():
    agent = _agent({"bad": [nixlInvalidParamError("bad")], "slow": ["PROC", "PROC", "DONE"]})
    handle = _handle(agent, ["bad", "slow"], timeout_s=30.0, age_s=60.0)

    for _ in range(2):
        with pytest.raises(TimeoutError, match="pending=.*xfer-slow"):
            handle.poll()
        assert not handle.done
        assert not handle.storage_safe

    # The timed-out sibling may still complete; the raised transfer is not re-queried.
    with pytest.raises(RuntimeError, match="NIXL transfer failed"):
        handle.poll()
    assert handle.done
    assert handle.storage_safe
    assert _query_count(agent, "bad") == 1


def test_err_state_remains_terminal_and_storage_safe():
    agent = _agent({"x": ["ERR"]})
    handle = _handle(agent, ["x"])

    with pytest.raises(RuntimeError, match=r"NIXL transfer failed \(xfer-x\)"):
        handle.poll()

    assert handle.done
    assert handle.storage_safe
    agent.release_xfer_handle.assert_not_called()


def test_wait_returns_terminal_error_without_spinning():
    agent = _agent({"x": [nixlInvalidParamError("bad")]})
    handle = _handle(agent, ["x"])

    with pytest.raises(RuntimeError, match="NIXL transfer failed"):
        handle.wait()

    assert handle.storage_safe
    assert agent.check_xfer_state.call_count == 1
