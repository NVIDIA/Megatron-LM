# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Cross-layer handoff between residual connections."""


class ResidualStreamHandoff:
    """Pass one value by reference from a producer to the next read in the same forward.

    The caller owns the slot. Forwards that can overlap must use separate slots.
    The producer and consumer agree on the payload type. Taking a value
    releases the slot's reference and makes it available for the next producer.
    """

    def __init__(self):
        self._pending = None

    def put(self, value):
        """Store a value until the consumer takes it."""
        if self._pending is not None:
            raise RuntimeError("the previous residual stream handoff has not been consumed")
        if value is None:
            raise ValueError("a residual stream handoff requires a value")
        self._pending = value

    def take(self):
        """Consume the pending value exactly once."""
        value, self._pending = self._pending, None
        if value is None:
            raise RuntimeError("no residual stream handoff is pending")
        return value
