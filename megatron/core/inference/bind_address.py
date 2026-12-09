# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Address that Megatron Inference sockets bind to, and the address peers use to reach them.

Every network socket that Megatron Inference opens (the coordinator, the sockets the engine ranks
open among themselves, and the HTTP frontend) binds to ``DEFAULT_BIND_HOST``, so by default
nothing is reachable from another machine. Multi-node inference or RL has to opt in, typically
with ``0.0.0.0``.

WARNING: only bind ``0.0.0.0`` (or any non-loopback address) on an isolated or secure network.
The sockets have no authentication or encryption, so anyone who can reach them can control the
engines.
"""

import socket

DEFAULT_BIND_HOST = "127.0.0.1"
"""Loopback address: only processes on the same machine can connect."""

WILDCARD_BIND_HOSTS = frozenset({"0.0.0.0", "*"})
"""Bind hosts that listen on every interface. They are not addresses a peer can connect to."""


def resolve_bind_host(host: str | None) -> str:
    """Address to bind to: `host` if given, otherwise the loopback default."""
    return host or DEFAULT_BIND_HOST


def advertised_host(bind_host: str | None) -> str:
    """Host a peer should connect to for a socket bound to `bind_host`.

    A wildcard bind cannot be dialed, so this is the machine's hostname instead.
    """
    bind_host = resolve_bind_host(bind_host)
    return socket.gethostname() if bind_host in WILDCARD_BIND_HOSTS else bind_host


def advertised_endpoint(bound_endpoint: str, bind_host: str | None) -> str:
    """Endpoint to hand to peers for a socket that was bound to `bind_host`.

    Args:
        bound_endpoint (str): `zmq.LAST_ENDPOINT` of the bound socket, e.g. ``tcp://0.0.0.0:5555``.
        bind_host (str | None): The host that the socket was bound to.
    """
    if resolve_bind_host(bind_host) not in WILDCARD_BIND_HOSTS:
        return bound_endpoint
    port = bound_endpoint.rsplit(":", 1)[-1]
    return f"tcp://{advertised_host(bind_host)}:{port}"


def is_loopback_host(host: str | None) -> bool:
    """Whether `host` only accepts connections from the same machine."""
    host = resolve_bind_host(host)
    return host in ("localhost", "::1") or host.startswith("127.")


def exposed_bind_host_warning(bind_host: str | None) -> str | None:
    """Warning to log when sockets bind beyond loopback, or None when they do not."""
    if is_loopback_host(bind_host):
        return None
    return (
        f"Megatron Inference sockets are binding to {resolve_bind_host(bind_host)!r} instead of "
        f"loopback. Megatron Inference is not secure: its sockets have no authentication or "
        f"encryption, so anyone who can reach them can control the engines. Only run it on an "
        f"isolated or secure network."
    )
