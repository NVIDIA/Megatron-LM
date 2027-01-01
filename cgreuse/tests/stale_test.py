# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The hook's stale-word rules (hook.cpp, namespace stale) against stale.py, the Python reference:
built argument structs of the three layouts, the cases that must be rejected, and random bytes.
Also the case a review found: one tensor slot that one launch of a kernel leaves unused and the
next uses; the hook classifies each launch, so the second one's access counts.

Run with the hook preloaded (LD_PRELOAD=libcgreuse_hook.so); no GPU needed. Passes when the last
line reads "stale rules: N cases, the hook and stale.py agree".
"""

import random
import struct

from cgreuse import hook, stale

LO, HI = 0x500000000000, 0x580000000000  # window 0
M = (110, 64, 48, 36, 30, 24)
TL_NAME = (
    "_Z25multi_tensor_apply_kernelI18TensorListMetadataILi{n}E{fp8}E14AdamFunctorIfEJfEEvliPViT_T0_"
    "DpT1_"
)
EW_NAME = (
    "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocast"
    "IZZZNS0_23direct_copy_kernel_cudaE"
)
RED_NAME = (
    "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_7SumOpsIffEEjfLi4ELi4EEEEEvT1_"
)


def up(x, a):
    return -(-x // a) * a


def tensor_list(n, slots, chunks, used_sizes, fp8=False, fill=None):
    """A TensorListMetadata<n> whose launch reads `slots` (block -> tensor) with `chunks`."""
    rnd = fill or random.Random(n)
    tensors = M[n - 1]
    sizes = 8 * n * tensors
    to_tensor = sizes + 8 * tensors
    to_chunk = up(to_tensor + 320, 4)
    base = up(to_chunk + 4 * 320 + 4, 8)
    raw = bytearray(base + (24 * tensors if fp8 else 0))
    for off in range(0, len(raw) - 7, 8):  # old window addresses everywhere first
        struct.pack_into("<Q", raw, off, LO + 0x1000 * rnd.randrange(1, 1 << 20))
    for i, s in enumerate(used_sizes):
        struct.pack_into("<q", raw, sizes + 8 * i, s)
    for b, t in enumerate(slots):
        raw[to_tensor + b] = t
        struct.pack_into("<i", raw, to_chunk + 4 * b, chunks[b])
    return bytes(raw), tensors


def divider(d):
    want = next(k for k in range(32) if (1 << k) >= d)
    return struct.pack("<III", d, ((1 << 32) * ((1 << want) - d)) // d + 1, want)


def elementwise(dims, nargs, sizes, functor=16, stale_word=LO + 0x123000):
    raw = bytearray(4 + 12 * 25 + 4 * nargs * 25)
    struct.pack_into("<i", raw, 0, dims)
    for off in range(4, len(raw) - 7, 8):
        struct.pack_into("<Q", raw, off, stale_word)
    for i in range(dims):
        raw[4 + 12 * i : 16 + 12 * i] = divider(sizes[i])
    raw += bytes(up(len(raw), 8) - len(raw))
    for k in range(nargs):
        raw += struct.pack("<Q", LO + 0x200000 * (k + 1))
    return bytes(raw + bytes(functor))


def reduce_op(config=16, dims=(2, 1), stale_word=LO + 0x456000):
    out_calc = config + 64 + 4 + 16 * 25
    pointers = up(out_calc + 4 + 20 * 25, 8)
    raw = bytearray(pointers + 48)
    for off in range(0, len(raw) - 7, 8):
        struct.pack_into("<Q", raw, off, stale_word)
    c = [4, 1024, 1, 0, 0, 2, 0, 0, 0, 0, 0, 32, 4, 128, 0, 1]
    struct.pack_into("<16i", raw, config, *c)
    for off, d in ((config + 64, dims[0]), (out_calc, dims[1])):
        struct.pack_into("<i", raw, off, d)
        for i in range(d):
            raw[off + 4 + 12 * i : off + 16 + 12 * i] = divider(7 + i)
    return bytes(raw)


def both(name, arg, raw, grid):
    mine = hook.stale_ranges(name, arg, raw, grid, LO, HI)
    ref = [tuple(r) for r in stale.stale_ranges(name, arg, raw, LO, HI, grid)]
    assert mine == ref, f"{name[:40]} arg {arg} grid {grid}: hook {mine[:4]}, stale.py {ref[:4]}"
    return mine


def covered(ranges, off):
    return any(a <= off and off + 8 <= b for a, b in ranges)


def main():
    n_cases = 0
    # Tensor lists: every depth, plain and FP8; used and unused slots.
    for n in range(1, 7):
        for fp8 in (False, True):
            name = TL_NAME.format(n=n, fp8="Lb1E" if fp8 else ("Lb0E" if n % 2 else ""))
            raw, tensors = tensor_list(n, [0, 0, 1, 2, 2], [0, 1, 0, 0, 1], [4096, 100, 7], fp8)
            r = both(name, 2, raw, 5)
            assert r and covered(r, 8 * 3) and not covered(r, 8 * 2), r  # slots 3+ unused
            n_cases += 1
    # The review's case: slot 1 unused by a launch of one block, used by a launch of two.
    name = TL_NAME.format(n=4, fp8="Lb0E")
    raw1, tensors = tensor_list(4, [0], [0], [4096])
    raw2, _ = tensor_list(4, [0, 1], [0, 0], [4096, 4096])
    slot1 = 8 * 1  # addresses[0][1]
    assert covered(both(name, 2, raw1, 1), slot1), "grid 1: slot 1 is stale"
    assert not covered(both(name, 2, raw2, 2), slot1), "grid 2: slot 1 is read"
    n_cases += 2
    # Rejections: wrong size, slots out of order, a used size that is no size, grid 0 or too big.
    raw, _ = tensor_list(4, [0, 0, 1], [0, 1, 0], [4096, 4096])
    assert both(name, 2, raw[:-8], 3) == []
    assert both(name, 2, tensor_list(4, [1, 0], [0, 0], [10, 10])[0], 2) == []
    assert both(name, 2, tensor_list(4, [0, 1], [0, 0], [10, LO])[0], 2) == []
    assert both(name, 2, raw, 0) == [] and both(name, 2, raw, 321) == []
    n_cases += 5
    # Elementwise kernels: dims 1..4, 1..3 operands; a bad divider; two NARGS that fit.
    for dims in range(1, 5):
        for nargs in range(1, 4):
            raw = elementwise(dims, nargs, [3 + i for i in range(dims)])
            r = both(EW_NAME, 1, raw, 128)
            assert r and covered(r, 4 + 12 * 25 - 8), r
            n_cases += 1
    bad = bytearray(elementwise(2, 2, [5, 6]))
    bad[8] ^= 1
    assert both(EW_NAME, 1, bytes(bad), 128) == []
    assert both(EW_NAME, 0, elementwise(2, 2, [5, 6]), 128) == []  # argument 0: not this layout
    n_cases += 2
    # Reductions: config at each offset, calculators of 0..3 dims; a bad config.
    for config in (8, 16, 24, 32, 40):
        for dims in ((1, 0), (2, 1), (3, 2)):
            raw = reduce_op(config, dims)
            r = both(RED_NAME, 0, raw, 64)
            assert r == [(config, up(config + 64 + 4 + 16 * 25 + 4 + 20 * 25, 8))], r
            n_cases += 1
    bad = bytearray(reduce_op())
    struct.pack_into("<i", bad, 16 + 4 * 13, 1000)  # threads != width * height
    assert both(RED_NAME, 0, bytes(bad), 64) == []
    n_cases += 1
    # Random bytes of the right sizes and names: whatever the rules say, both say it.
    rnd = random.Random(7)
    for _ in range(2000):
        kind = rnd.randrange(3)
        if kind == 0:
            n = rnd.randrange(1, 7)
            fp8 = rnd.random() < 0.3
            tensors = M[n - 1]
            size = up(up(8 * n * tensors + 8 * tensors + 320, 4) + 4 * 320 + 4, 8)
            size += 24 * tensors if fp8 else 0
            raw = bytes(rnd.randrange(256) if rnd.random() < 0.3 else 0 for _ in range(size))
            name = TL_NAME.format(n=n, fp8="Lb1E" if fp8 else "")
            both(name, rnd.randrange(4), raw, rnd.randrange(0, 330))
        elif kind == 1:
            raw = elementwise(
                rnd.randrange(1, 26),
                rnd.randrange(1, 9),
                [rnd.randrange(1, 1 << 31) for _ in range(25)],
                functor=rnd.choice((0, 8, 64, 72)),
            )
            raw = bytearray(raw)
            for _ in range(rnd.randrange(3)):
                raw[rnd.randrange(len(raw))] = rnd.randrange(256)
            both(EW_NAME, 1, bytes(raw), 128)
        else:
            raw = bytearray(
                reduce_op(
                    rnd.choice((8, 16, 24, 32, 40)), (rnd.randrange(0, 26), rnd.randrange(0, 26))
                )
            )
            for _ in range(rnd.randrange(3)):
                raw[rnd.randrange(len(raw))] = rnd.randrange(256)
            both(RED_NAME, 0, bytes(raw), 64)
        n_cases += 1
    print(f"stale rules: {n_cases} cases, the hook and stale.py agree")


if __name__ == "__main__":
    main()
