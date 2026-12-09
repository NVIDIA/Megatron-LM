# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Submit, wait for, and release a group of NIXL transfers.

NIXL's Python API posts a transfer with ``agent.transfer(handle)`` and exposes its
completion only through ``agent.check_xfer_state(handle)`` polling; every handle
must later be released with ``agent.release_xfer_handle(handle)``. ``NixlTransfers``
tracks the handles posted on one agent and settles them in submission order:

* each poll checks only the first transfer still in flight;
* every transfer that reaches a terminal state (``DONE`` or ``ERR``) is released
  exactly once;
* failures are collected and reported only after every transfer has settled, so no
  handle is left unreleased behind the first error;
* a transfer still in flight ``timeout_s`` after submission raises ``TimeoutError``
  instead of waiting forever. Its handle is not released, because the transport may
  still be accessing the buffers.
"""

import logging
import time
from dataclasses import dataclass
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

# NIXL exposes polling, not a blocking wait. A long stall usually means peer or
# fabric failure, so cap the wait.
DEFAULT_POLL_INTERVAL_S = 0.0005  # 0.5 ms
DEFAULT_TIMEOUT_S = 30.0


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
    # xfers[:settled] reached a terminal state and were released; a poll re-checks
    # only the transfers that are still in flight.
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
            RuntimeError: every transfer has settled and at least one failed.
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
            self.settled += 1
            try:
                self.agent.release_xfer_handle(xfer)
            except Exception:  # noqa: BLE001 - the transfer itself is terminal
                logger.exception("NIXL release_xfer_handle failed (%s)", context)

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
