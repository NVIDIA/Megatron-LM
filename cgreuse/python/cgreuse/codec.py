# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The archive's data files without pickle: reading one builds plain values and runs no code.

A file is the magic bytes, the length of a JSON text (8 bytes, little endian), the JSON text, and
then the bytes values one after the other. JSON has no tuples, bytes, complex numbers or keys other
than strings, so these are tagged objects of one key:

    {"$t": [...]}               a tuple
    {"$b": [offset, length]}    bytes, at that offset after the JSON text
    {"$B": [offset, [length, ...]]}  a list of bytes, one after the other from that offset
    {"$d": [[key, value], ...]} a dict with a key that is not a string, or that starts with "$"
    {"$c": [real, imag]}        a complex number
    {"$o": [kind, payload]}     a value of a type the caller handles (`other`)

Every other dict is a JSON object, lists are arrays, and None, booleans, integers (of any size),
floats (NaN and infinities too) and strings are themselves. Types match exactly: a subclass (an
OrderedDict, a namedtuple, an enum member that is also a str) is none of these, and goes through
`other`.
"""

import json

MAGIC = b"CGRDATA1"


def encode(obj, other=None) -> bytes:
    """`obj` as a data file. other(value) -> (kind, payload) for a value of a type not listed in
    the module's docstring (the payload is encoded as any value); without it such a value is a
    TypeError."""
    parts, size = [], 0

    def enc(v):
        nonlocal size
        t = type(v)
        if v is None or t in (bool, int, float, str):
            return v
        if t is list:
            if v and all(type(x) is bytes for x in v):  # a kernel's parameters: one tag
                at = size
                parts.extend(v)
                size += sum(map(len, v))
                return {"$B": [at, [len(x) for x in v]]}
            return [enc(x) for x in v]
        if t is tuple:
            return {"$t": [enc(x) for x in v]}
        if t is bytes:
            at = size
            parts.append(v)
            size += len(v)
            return {"$b": [at, len(v)]}
        if t is dict:
            if all(type(k) is str and not k.startswith("$") for k in v):
                return {k: enc(x) for k, x in v.items()}
            return {"$d": [[enc(k), enc(x)] for k, x in v.items()]}
        if t is complex:
            return {"$c": [v.real, v.imag]}
        if other is None:
            raise TypeError(f"cgreuse: cannot write a {type(v).__qualname__} to an archive")
        kind, payload = other(v)
        return {"$o": [kind, enc(payload)]}

    text = json.dumps(enc(obj), separators=(",", ":")).encode()
    return b"".join([MAGIC, len(text).to_bytes(8, "little"), text] + parts)


def decode(data, other=None):
    """The value of data file `data` (bytes). other(kind, payload) -> value for the values that
    encode() wrote through its `other`; without it they are an error. A malformed file is a
    ValueError."""
    data = memoryview(data)
    if len(data) < 16 or bytes(data[:8]) != MAGIC:
        raise ValueError("cgreuse: not an archive data file")
    n = int.from_bytes(data[8:16], "little")
    if 16 + n > len(data):
        raise ValueError("cgreuse: archive data file cut short")
    blob = data[16 + n :]

    def spans(at, lengths):  # bytes values of these lengths, one after the other from `at`
        if not (
            _count(at)
            and isinstance(lengths, list)
            and all(map(_count, lengths))
            and at + sum(lengths) <= len(blob)
        ):
            raise ValueError("cgreuse: a bytes value outside the archive data file")
        out = []
        for size in lengths:
            out.append(bytes(blob[at : at + size]))
            at += size
        return out

    def tag(d):
        if len(d) != 1:
            return d
        ((k, v),) = d.items()
        if not k.startswith("$"):
            return d
        pair = isinstance(v, list) and len(v) == 2
        if k == "$t" and isinstance(v, list):
            return tuple(v)
        if k == "$b" and pair:
            return spans(v[0], [v[1]])[0]
        if k == "$B" and pair:
            return spans(*v)
        if (
            k == "$d"
            and isinstance(v, list)
            and all(isinstance(x, list) and len(x) == 2 for x in v)
        ):
            return {key: x for key, x in v}
        if k == "$c" and pair:
            return complex(*v)
        if k == "$o" and pair and other is not None:
            return other(*v)
        raise ValueError(f"cgreuse: a malformed or unknown value {k!r} in an archive data file")

    try:
        return json.loads(bytes(data[16 : 16 + n]), object_hook=tag)
    except (TypeError, UnicodeDecodeError, RecursionError) as e:  # a list as a key, say
        raise ValueError(f"cgreuse: a malformed archive data file ({e})") from None


def _count(x):
    return type(x) is int and x >= 0  # (not a bool)
