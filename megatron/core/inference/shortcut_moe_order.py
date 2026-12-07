# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Order mixer TP collectives around NVLS dispatch during Shortcut MoE inference."""

from contextvars import ContextVar

_order = ContextVar("shortcut_moe_collective_order", default=None)


class ShortcutMoECollectiveOrder:
    """Order input TP, EP dispatch, remaining TP, then EP combine."""

    def __init__(self, main_stream, mixer_stream, dispatch_done, dispatch):
        self.main_stream = main_stream
        self.mixer_stream = mixer_stream
        self.dispatch_done = dispatch_done
        self.dispatch = dispatch
        self.dispatched = None
        self.in_gdp_projection = False
        self.waited_for_dispatch = False

    def __enter__(self):
        self.token = _order.set(self)
        return self

    def __exit__(self, *exc):
        _order.reset(self.token)

    def dispatch_after_input(self):
        # The main stream waits only for work submitted through this input boundary.
        self.main_stream.wait_stream(self.mixer_stream)
        self.dispatched = self.dispatch()
        self.dispatch_done.record(self.main_stream)


def start_dsa_dispatch():
    """Open the dispatch window after the DSA indexer input gather."""
    order = _order.get()
    if order is not None:
        order.dispatch_after_input()


def project_gdp_input(projection, hidden_states):
    """Open the dispatch window after GDP's input gather and before its projection."""
    order = _order.get()
    if order is None:
        return projection(hidden_states)
    order.in_gdp_projection = True
    try:
        output = projection(hidden_states)
    finally:
        order.in_gdp_projection = False
    if order.dispatched is None:
        order.dispatch_after_input()
    return output


def run_tp_collective(collective, *args, **kwargs):
    """Wait for dispatch at the first TP collective after the input boundary."""
    order = _order.get()
    if order is None:
        return collective(*args, **kwargs)
    if order.dispatched is not None and not order.waited_for_dispatch:
        order.mixer_stream.wait_event(order.dispatch_done)
        order.waited_for_dispatch = True
    output = collective(*args, **kwargs)
    if order.in_gdp_projection and order.dispatched is None:
        order.dispatch_after_input()
    return output
