# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Submit, wait for, and release a group of NIXL transfers.

NIXL's Python API posts a transfer with ``agent.transfer(handle)`` and exposes its
completion only through ``agent.check_xfer_state(handle)`` polling; every handle
must later be released with ``agent.release_xfer_handle(handle)``. ``NixlTransfers``
tracks the handles posted on one agent and settles them in submission order:

* each poll checks only the first transfer still in flight;
* every transfer that reaches a terminal state (``DONE`` or ``ERR``) is released
  exactly once;
* transfer failures and failed releases are collected and reported only after every
  transfer has settled, so no handle is left unreleased behind the first error;
* a transfer still in flight ``timeout_s`` after submission raises ``TimeoutError``
  instead of waiting forever. Its handle is not released, because the transport may
  still be accessing the buffers.

``validate_ucx_tls_for_cuda`` and ``validate_ucx_version_for_progress_thread`` check the
process-wide UCX configuration and runtime that every NIXL agent in the process shares.
"""

import ctypes
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# NIXL exposes polling, not a blocking wait. A long stall usually means peer or
# fabric failure, so cap the wait.
DEFAULT_POLL_INTERVAL_S = 0.0005  # 0.5 ms
DEFAULT_TIMEOUT_S = 30.0

# UCX transports that move CUDA memory. "cuda" is UCX's alias for all of them.
_UCX_CUDA_TRANSPORTS = frozenset({"cuda_copy", "cuda_ipc", "gdr_copy"})


def validate_ucx_tls_for_cuda(component: str) -> None:
    """Raise if ``UCX_TLS`` pins UCX to transports that cannot move CUDA memory.

    Call before creating a NIXL agent that will transfer CUDA memory. UCX reads
    ``UCX_TLS`` once per process, when the first agent starts, so every NIXL user in
    the process (refit, disaggregated inference) gets the same transports. Without a
    CUDA transport UCX treats GPU pointers as host memory and fails mid-transfer.

    Args:
        component: Named in the error message, e.g. ``"NIXL refit"``.

    Raises:
        RuntimeError: naming the transports to add (or to stop excluding).
    """
    configured = os.environ.get("UCX_TLS")
    if not configured:
        return
    tokens = {
        token.strip().lower().lstrip("\\")
        for token in configured.lstrip("^").split(",")
        if token.strip()
    }
    if configured.startswith("^"):
        excluded = sorted(tokens & (_UCX_CUDA_TRANSPORTS | {"cuda"}))
        if "cuda" not in tokens and not _UCX_CUDA_TRANSPORTS.issubset(tokens):
            return
        fix = f"remove {','.join(excluded)} from the UCX_TLS exclusion list"
    else:
        if "all" in tokens or "cuda" in tokens or tokens & _UCX_CUDA_TRANSPORTS:
            return
        fix = f"add cuda_copy,cuda_ipc (UCX_TLS={configured},cuda_copy,cuda_ipc)"
    raise RuntimeError(
        f"{component}: UCX_TLS={configured!r} does not enable a CUDA transport, but NIXL "
        f"transfers CUDA memory. To fix, {fix}, or unset UCX_TLS to let UCX select "
        "transports. UCX_TLS is read once per process, so it applies to every NIXL user "
        "in this process."
    )


# UCX releases before 1.22 call cuEventQuery on the never-initialized CUDA event of a
# pending cuda_copy/cuda_ipc flush descriptor when they arm a worker (fixed upstream by
# openucx/ucx commit 03e896d6c, #11499). NIXL's progress thread arms its worker while
# other threads post and poll transfers, so under concurrent transfers those releases
# can crash the process with a segmentation fault inside ucp_worker_arm.
MIN_UCX_VERSION = (1, 22)

_NIXL_API_MODULE = re.compile(r"^nixl(_cu\d+)?\._api$")


def loaded_ucx_versions() -> List[Tuple[str, Tuple[int, int, int]]]:
    """Return ``(path, (major, minor, release))`` for each libucp mapped into this process.

    When the active NIXL package bundles its own UCX, only that copy is returned,
    because it is the one NIXL's UCX backend uses.
    """
    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            paths = sorted(
                {
                    fields[-1]
                    for fields in (line.split() for line in maps)
                    if len(fields) >= 6 and os.path.basename(fields[-1]).startswith("libucp")
                }
            )
    except OSError:
        return []
    nixl_sites = {
        os.path.dirname(os.path.dirname(os.path.realpath(module.__file__)))
        for name, module in list(sys.modules.items())
        if _NIXL_API_MODULE.match(name) and getattr(module, "__file__", None)
    }
    bundled = [path for path in paths if any(path.startswith(site + os.sep) for site in nixl_sites)]
    versions = []
    for path in bundled or paths:
        try:
            get_version = ctypes.CDLL(path).ucp_get_version
        except (OSError, AttributeError):
            continue
        parts = [ctypes.c_uint() for _ in range(3)]
        get_version(*(ctypes.byref(part) for part in parts))
        versions.append((path, (parts[0].value, parts[1].value, parts[2].value)))
    return versions


def validate_ucx_version_for_progress_thread(
    component: str, versions: Optional[Sequence[Tuple[str, Tuple[int, int, int]]]] = None
) -> None:
    """Raise if NIXL loaded a UCX whose worker arming crashes NIXL's progress thread.

    Call right after creating a NIXL agent with its progress thread enabled (the
    ``nixl_agent_config`` default); the UCX backend library is loaded by then.

    Args:
        component: Named in the error message, e.g. ``"NIXL refit"``.
        versions: Loaded UCX versions; defaults to ``loaded_ucx_versions()``.

    Raises:
        RuntimeError: naming the loaded UCX, the upstream fix and the package to install.
    """
    if versions is None:
        versions = loaded_ucx_versions()
    if not versions:
        logger.warning("%s: could not determine the UCX version loaded by NIXL", component)
        return
    required = ".".join(str(v) for v in MIN_UCX_VERSION)
    for path, version in versions:
        if tuple(version[:2]) < MIN_UCX_VERSION:
            found = ".".join(str(v) for v in version)
            raise RuntimeError(
                f"{component}: NIXL loaded UCX {found} from {path}. UCX releases before "
                f"{required} crash NIXL's progress thread with a segmentation fault while "
                "transfers are in flight: arming the worker queries the uninitialized CUDA "
                "event of a pending flush descriptor (fixed upstream by openucx/ucx commit "
                "03e896d6c, #11499). To fix, install nixl-cu13>=1.4.1, which bundles UCX "
                f">= {required}."
            )


def post_xfer(agent: Any, xfer: Any, context: str) -> None:
    """Post ``xfer`` on ``agent``; raise if NIXL reports that it failed to start."""
    if agent.transfer(xfer) == "ERR":
        raise RuntimeError(f"NIXL transfer failed to start ({context})")


@dataclass
class NixlTransfers:
    """NIXL transfers posted on one agent, settled in order and released once each."""

    agent: Any
    xfers: List[Any]
    contexts: List[str]
    submitted_at: float
    timeout_s: float = DEFAULT_TIMEOUT_S
    done: bool = False
    error: Optional[str] = None
    # Invariant: every transfer in xfers[:settled] reached a terminal state (DONE or
    # ERR) and had release_xfer_handle called on it exactly once, whether or not that
    # release succeeded. A poll re-checks only xfers[settled:].
    settled: int = 0
    failed_contexts: Optional[List[str]] = None

    def submit(self, xfer: Any, context: str) -> None:
        """Track ``xfer`` and post it.

        The handle is tracked before it is posted, so a post that raises (the transport
        may have accepted the operation before reporting the error) is still settled and
        released by ``poll``/``wait``.
        """
        if self.done:
            raise RuntimeError("cannot submit to settled NIXL transfers")
        self.xfers.append(xfer)
        self.contexts.append(context)
        post_xfer(self.agent, xfer, context)

    def poll(self) -> bool:
        """Return True once every transfer has settled, without blocking.

        Raises:
            RuntimeError: every transfer has settled and at least one failed or could not
                be released. Every terminal transfer is released before this is raised,
                and later polls raise the same error.
            TimeoutError: a transfer is still in flight ``timeout_s`` after submission.
        """
        if self.done:
            if self.error is not None:
                raise RuntimeError(self.error)
            return True

        while self.settled < len(self.xfers):
            xfer = self.xfers[self.settled]
            context = self.contexts[self.settled]
            try:
                state = self.agent.check_xfer_state(xfer)
            except Exception as exc:  # noqa: BLE001 - NIXL bindings raise on an error status
                state = "ERR"
                context = f"{context}: {exc}"
            if state not in ("DONE", "ERR"):
                # Stop at the first transfer in flight; later ones are checked once it settles.
                if time.perf_counter() - self.submitted_at > self.timeout_s:
                    pending = [f"{ctx}: in flight" for ctx in self.contexts[self.settled :]]
                    raise TimeoutError(
                        f"NIXL transfer timed out after {self.timeout_s}s; pending={pending}"
                    )
                return False
            if state == "ERR":
                self.failed_contexts = (self.failed_contexts or []) + [context]
            # Terminal: count it as settled before the release so that a failing release
            # is attempted once and never re-checked. The failure is reported like a
            # transfer failure once every transfer has settled and been released.
            self.settled += 1
            try:
                self.agent.release_xfer_handle(xfer)
            except Exception as exc:  # noqa: BLE001 - raised below, after the rest settle
                self.failed_contexts = (self.failed_contexts or []) + [
                    f"{context}: release_xfer_handle failed: {exc}"
                ]

        self.done = True
        if self.failed_contexts:
            self.error = f"NIXL transfer failed ({', '.join(self.failed_contexts)})"
            raise RuntimeError(self.error)
        return True

    def wait(self, poll_interval_s: float = DEFAULT_POLL_INTERVAL_S) -> None:
        """Block until every transfer settles; raises like ``poll``.

        NIXL has no blocking wait, so poll with a short sleep to avoid monopolizing a
        CPU core while the backend progresses the transfers.
        """
        while not self.poll():
            time.sleep(poll_interval_s)
