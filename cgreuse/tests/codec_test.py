# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""cgreuse's data format (python/cgreuse/codec.py), without a GPU: values come back as they were
written, with their types; a malformed file is a ValueError, and a value of another type is an
error, not a call. Passes when the last line reads "codec: all checks passed".

    python tests/codec_test.py   (from the cgreuse tree)
"""

import enum
import math
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "cgreuse")
)
import codec  # noqa: E402 (the module alone: no torch)


def same(a, b):
    """Equal, with the same types throughout (a tuple is no list), NaN equal to NaN."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    return a == b


def main():
    value = {
        "nodes": [
            {
                "kind": "kernel",
                "grid": (128, 1, 1),
                "params": [b"\x01" * 8, b"", b"\x02\x03"],
                "arg_buffer": None,
                "func_attrs": {8: 49152, 9: -1},
                "node_attrs": {1: b"", 5: b"\x01"},
            },
            {"kind": "memcpy", "copy": b"\x00" * 200, "src": 0x500000000000, "dst": 1 << 64},
        ],
        "edges": [(0, 1, 0, 0, 0)],
        "plain": [
            None,
            True,
            False,
            0,
            -7,
            2**70,
            1.5,
            -0.0,
            float("inf"),
            float("nan"),
            "é ü",
            "",
        ],
        "nested": ((), [()], ([], {}), {"": {"$t": "not a tag"}}),  # a "$" key in a user dict
        "keys": {(1, "a"): "tuple key", 3: "int key", None: "none", 2.5: "float", b"k": "bytes"},
        "complex": 1 + 2j,
        "empty bytes list": [],
    }
    data = codec.encode(value)
    back = codec.decode(data)
    assert same(value, back), (value, back)
    assert same(codec.decode(codec.encode(b"")), b"")
    print("round trip:", len(data), "bytes")

    # other: the caller's types, by kind and payload
    class Color:
        def __init__(self, name):
            self.name = name

    enc = codec.encode(
        {(Color("red"), 1): [Color("blue")]},
        other=lambda v: ("color", v.name) if isinstance(v, Color) else 1 / 0,
    )
    got = codec.decode(enc, other=lambda kind, payload: (kind, payload))
    assert got == {(("color", "red"), 1): [("color", "blue")]}, got

    class Recipe(str, enum.Enum):  # an enum member that is also a str: no plain str
        mxfp8 = "mxfp8"

    got = codec.decode(
        codec.encode({Recipe.mxfp8: [Recipe.mxfp8]}, other=lambda v: ("r", v.value)),
        other=lambda kind, payload: Recipe(payload),
    )
    assert type(list(got)[0]) is Recipe and type(got[Recipe.mxfp8][0]) is Recipe, got
    for bad in (
        lambda: codec.encode({1: Color("x")}),
        lambda: codec.encode({1, 2}),
        lambda: codec.encode(Recipe.mxfp8),
        lambda: codec.encode({"a": Recipe.mxfp8}),
    ):
        try:
            bad()
        except TypeError:
            pass
        else:
            raise AssertionError("an unknown type was written")
    try:
        codec.decode(enc)  # without other: an error
    except ValueError:
        pass
    else:
        raise AssertionError("a value of another type was decoded without other")
    print("other types: through `other` only")

    # malformed files
    n = int.from_bytes(data[8:16], "little")

    def with_text(t, blob=data[16 + n :]):
        return codec.MAGIC + len(t).to_bytes(8, "little") + t + blob

    bad = {
        "magic": b"XXXXXXXX" + data[8:],
        "cut": data[: 16 + n // 2],
        "short": data[:10],
        "bytes past the end": with_text(b'{"$b":[0,999999]}'),
        "negative offset": with_text(b'{"$b":[-1,2]}'),
        "bool as offset": with_text(b'{"$b":[true,1]}'),
        "unknown tag": with_text(b'{"$x":1}'),
        "list as key": with_text(b'{"$d":[[[1],2]]}'),
        "pair shape": with_text(b'{"$d":[[1,2,3]]}'),
        "not JSON": with_text(b'{"a":'),
        "bytes list past the end": with_text(b'{"$B":[0,[1,999999]]}'),
        "bytes list of strings": with_text(b'{"$B":[0,["1"]]}'),
    }
    for what, blob in bad.items():
        try:
            codec.decode(blob)
        except ValueError:
            continue
        raise AssertionError(f"{what}: decoded")
    assert codec.decode(with_text(b'{"$b":[0,0]}', b"")) == b""
    print("malformed files:", len(bad), "refused")
    print("codec: all checks passed")


if __name__ == "__main__":
    main()
