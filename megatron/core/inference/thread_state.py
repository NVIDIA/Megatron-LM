# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-thread copies of process-wide inference state.

Some inference state lives at class or module level, such as symmetric-memory buffers,
MoE dispatcher step metadata, and the CUDA graph memory pool. That is fine while a process
serves one model. Co-resident serving runs a prefill model and a decode model in one
process, on two threads whose forwards overlap, so each thread needs its own copy.

A thread picks its state with `set_thread_state`, or for one block with
`thread_state_scope`. Any hashable key works. A class built with `ThreadScopedMeta` keeps
one copy per state of each attribute listed in its `_thread_scoped` tuple. Reads and writes
of those attributes on the class go to the current state's copy, which starts from the
declared value. A thread with no state (the default) uses the class attribute itself, so
single-model processes behave exactly as they would without this module.
"""

import copy
import threading
import weakref
from contextlib import contextmanager
from typing import Any, Dict, Hashable, Iterator, Optional, Tuple


class _ThreadState(threading.local):
    state: Optional[Hashable] = None


_thread = _ThreadState()


def get_thread_state() -> Optional[Hashable]:
    """Return the calling thread's state, or None for the process-wide state."""
    return _thread.state


def set_thread_state(state: Optional[Hashable]) -> None:
    """Set the calling thread's state. None selects the process-wide state."""
    _thread.state = state


def reset_thread_state(state: Hashable) -> None:
    """Drop the values stored for `state`. Its next use starts again from the declared ones."""
    with _lock:
        for key in [key for key in _VALUES if key[1] == state]:
            del _VALUES[key]


@contextmanager
def thread_state_scope(state: Optional[Hashable]) -> Iterator[None]:
    """Select the calling thread's state for the duration of the block."""
    previous = _thread.state
    _thread.state = state
    try:
        yield
    finally:
        _thread.state = previous


# class -> {attribute name: the class in its MRO that declares the attribute thread-scoped}
_OWNERS: Dict[type, Dict[str, type]] = {}
# declaring class -> {attribute name: a private copy of the declared value}
_DEFAULTS: Dict[type, Dict[str, Any]] = {}
# (declaring class, state) -> {attribute name: the state's value}
_VALUES: Dict[Tuple[type, Hashable], Dict[str, Any]] = {}
_lock = threading.Lock()
_NONE: Dict[str, type] = {}


# Containers whose own `copy()` gives an independent copy.
_CONTAINERS = (
    dict,
    list,
    set,
    weakref.WeakSet,
    weakref.WeakKeyDictionary,
    weakref.WeakValueDictionary,
)


def _copy(value: Any) -> Any:
    """Return a copy of a declared value that one state can change without affecting others.

    `copy.copy` is not enough for every container. A `copy.copy` of a `WeakSet` shares its
    member storage with the original.
    """
    if isinstance(value, _CONTAINERS):
        return value.copy()
    return copy.copy(value)


def _state_values(owner: type, state: Hashable) -> Dict[str, Any]:
    values = _VALUES.get((owner, state))
    if values is None:
        with _lock:
            # A state starts from the declared values. Containers are copied so that two
            # states never share one.
            values = _VALUES.setdefault(
                (owner, state), {n: _copy(v) for n, v in _DEFAULTS[owner].items()}
            )
    return values


class ThreadScopedMeta(type):
    """Metaclass that keeps a class's `_thread_scoped` attributes once per thread state.

    List the attributes in a `_thread_scoped` tuple in the class body and give each one a
    value there. Subclasses inherit the scoping of their bases. Always access these
    attributes through the class. Reads through an instance (`self.name`) bypass the
    metaclass.
    """

    def __init__(cls, name, bases, namespace, **kwargs):
        super().__init__(name, bases, namespace, **kwargs)
        scoped = namespace.get("_thread_scoped", ())
        missing = [n for n in scoped if n not in namespace]
        if missing:
            raise TypeError(f"{name} declares thread-scoped attributes without values: {missing}")
        # Keep a private copy. A thread with no state changes the class attribute itself,
        # and those changes must not leak into states created later.
        _DEFAULTS[cls] = {n: _copy(namespace[n]) for n in scoped}
        owners = {}
        for base in reversed(cls.__mro__[1:]):
            owners.update(_OWNERS.get(base, {}))
        owners.update({n: cls for n in scoped})
        _OWNERS[cls] = owners

    def __getattribute__(cls, name):
        state = _thread.state
        if state is not None:
            owner = _OWNERS.get(cls, _NONE).get(name)
            if owner is not None:
                return _state_values(owner, state)[name]
        return type.__getattribute__(cls, name)

    def __setattr__(cls, name, value):
        state = _thread.state
        if state is not None:
            owner = _OWNERS.get(cls, _NONE).get(name)
            if owner is not None:
                _state_values(owner, state)[name] = value
                return
        type.__setattr__(cls, name, value)

    def __delattr__(cls, name):
        state = _thread.state
        if state is not None:
            owner = _OWNERS.get(cls, _NONE).get(name)
            if owner is not None:
                # Back to the declared value.
                _state_values(owner, state)[name] = _copy(_DEFAULTS[owner][name])
                return
        type.__delattr__(cls, name)
