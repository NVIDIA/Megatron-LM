# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Version-one observation schema. All timestamps use signed integer microseconds."""

from dataclasses import dataclass, fields

import numpy as np


class SchemaError(ValueError):
    """An observation, registry or immutable dataset violates its declared contract."""


def int64(value, name):
    """Return a checked integer without silently rounding or wrapping source coordinates."""
    if type(value) is not int or not -(1 << 63) <= value < (1 << 63):
        raise SchemaError(f"{name}: expected an int64, got {value!r}")
    return value


@dataclass(frozen=True)
class ChannelSpec:
    """Identity, units and provenance of a channel, independent of its storage position."""

    channel_id: int
    modality_id: int
    label: str
    unit: str
    kind: str
    presentation: str
    role: str
    family: str
    source: str


def validate_registry(registry):
    """Resolve stable channel identities and reject incompatible versions or unit mappings."""
    if registry.get("major") != 1 or registry.get("time_unit") != "us":
        raise SchemaError("unsupported registry major version or time unit")
    flags = registry["flags"]
    units = registry["canonical_units"]
    for name, values in (("flags", flags), ("canonical_units", units)):
        if not isinstance(values, list) or not all(
            isinstance(x, str) and x.strip() for x in values
        ):
            raise SchemaError(f"invalid {name}")
        if len(set(values)) != len(values):
            raise SchemaError(f"duplicate {name}")
    channels = {}
    for row in registry["channels"]:
        channel = ChannelSpec(**{f.name: row[f.name] for f in fields(ChannelSpec)})
        for name in ("channel_id", "modality_id"):
            if int64(getattr(channel, name), name) < 0:
                raise SchemaError(f"negative {name}")
        if channel.channel_id in channels:
            raise SchemaError(f"duplicate channel {channel.channel_id}")
        if channel.unit not in units or row.get("source_unit", channel.unit) != channel.unit:
            raise SchemaError(f"channel {channel.channel_id}: unknown or unconverted unit")
        if channel.kind not in ("continuous", "binary"):
            raise SchemaError(f"unknown kind {channel.kind}")
        if channel.role not in ("target", "past_only", "known_future", "static"):
            raise SchemaError(f"unknown role {channel.role}")
        if channel.presentation not in ("waveform", "event"):
            raise SchemaError(f"unknown presentation {channel.presentation}")
        if not all(
            isinstance(x, str) and x.strip()
            for x in (channel.family, channel.source, channel.label)
        ):
            raise SchemaError("missing channel identity")
        channels[channel.channel_id] = channel
    return channels


@dataclass(frozen=True)
class EventBatch:
    """Columnar observations for a single recording, sorted by (time, channel, sequence)."""

    event_time_us: np.ndarray
    channel_id: np.ndarray
    source_seq: np.ndarray
    available_time_us: np.ndarray
    available_time_known: np.ndarray
    observed: np.ndarray
    value: np.ndarray
    flag_known: np.ndarray
    flag_value: np.ndarray

    def select(self, rows):
        """Return selected events with the same flag dictionary and dtypes."""
        return EventBatch(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})

    def validate(self, channels, nflags):
        """Check wire types, identity order, availability, binary domains and canonical fills."""
        n = len(self.event_time_us)
        for name, dtype in COLUMN_TYPES.items():
            col = getattr(self, name)
            shape = (n, nflags) if name.startswith("flag_") else (n,)
            if col.dtype != dtype or col.shape != shape:
                raise SchemaError(f"{name}: expected {shape}/{dtype}, got {col.shape}/{col.dtype}")
        if not np.isfinite(self.value).all() or np.any(self.value[~self.observed] != 0):
            raise SchemaError("nonfinite value or noncanonical missing value")
        if np.any(self.flag_value & ~self.flag_known) or np.any(
            self.available_time_us[~self.available_time_known]
        ):
            raise SchemaError("noncanonical unknown flag or availability")
        t, c, s = self.event_time_us, self.channel_id, self.source_seq
        same = t[1:] == t[:-1]
        if np.any(
            (t[1:] < t[:-1])
            | (same & (c[1:] < c[:-1]))
            | (same & (c[1:] == c[:-1]) & (s[1:] <= s[:-1]))
        ):
            raise SchemaError("unordered or duplicate event identity")
        for cid in np.unique(c):
            if cid not in channels:
                raise SchemaError(f"unknown channel {cid}")
            mask = c == cid
            if channels[cid].kind == "binary" and np.any(mask & ~np.isin(self.value, (0, 1))):
                raise SchemaError(f"invalid binary value for channel {cid}")
            if channels[cid].role not in ("known_future", "static") and np.any(
                mask & self.available_time_known & (self.available_time_us < t)
            ):
                raise SchemaError(f"availability precedes acquisition for channel {cid}")


COLUMN_TYPES = {
    "event_time_us": "<i8",
    "channel_id": "<i8",
    "source_seq": "<i8",
    "available_time_us": "<i8",
    "available_time_known": "?",
    "observed": "?",
    "value": "<f4",
    "flag_known": "?",
    "flag_value": "?",
}


@dataclass(frozen=True)
class Window:
    """Half-open history bounds, prediction origin and source recording identity."""

    dataset_id: str
    entity_id: str
    encounter_id: str
    record_id: str
    window_id: str
    a_us: int
    b_us: int
    origin_us: int
    split: str

    def __post_init__(self):
        for name in ("a_us", "b_us", "origin_us"):
            int64(getattr(self, name), name)
        if self.b_us <= self.a_us or self.b_us - self.a_us >= 1 << 63:
            raise SchemaError(f"{self.window_id}: invalid or overflowing window")
        if self.split not in ("train", "validation", "test"):
            raise SchemaError(f"{self.window_id}: unknown split")
        if not all(
            isinstance(x, str) and x
            for x in (self.dataset_id, self.entity_id, self.record_id, self.window_id)
        ) or not isinstance(self.encounter_id, str):
            raise SchemaError("invalid source or window identity")

    @property
    def record_key(self):
        """Dataset-namespaced recording key."""
        return (self.dataset_id, self.record_id)


@dataclass(frozen=True)
class TemporalBatch:
    """One indexed recording window with its source-native observation rows."""

    window: Window
    events: EventBatch
