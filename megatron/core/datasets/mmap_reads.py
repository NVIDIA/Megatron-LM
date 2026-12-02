# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Keep file-backed faults outside the GIL so ready batches can be delivered.

NumPy's scalar indexing holds the GIL; small copies can do so too. CDLL memcpy
releases it regardless of copy length. Bounds and ownership remain with NumPy.
Only dataset metadata reads and mmap token reads are adapted; files, sample
mapping, tensor values, and the parent training RNG are untouched.
"""

import ctypes
import os

import numpy as np

_libc = ctypes.CDLL(None)
_memcpy = _libc.memcpy
_memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_memcpy.restype = ctypes.c_void_p


def copy_without_gil(source: np.ndarray) -> np.ndarray:
    """Copy a contiguous numeric view; keep its owner alive during native read."""
    assert isinstance(source, np.ndarray) and source.flags.c_contiguous
    assert not source.dtype.hasobject
    output = np.empty(source.shape, dtype=source.dtype)
    if source.nbytes:
        _memcpy(output.ctypes.data, source.ctypes.data, source.nbytes)
    return output


class GilFreeIndexArray(np.ndarray):
    """Index array whose scalar reads copy from the mapping outside the GIL."""

    def __getitem__(self, index):
        if (
            self.ndim
            and self.flags.c_contiguous
            and not self.dtype.hasobject
            and isinstance(index, (int, np.integer))
            and not isinstance(index, (bool, np.bool_))
        ):
            normalized = int(index)
            if normalized < 0:
                normalized += self.shape[0]
            if 0 <= normalized < self.shape[0]:
                # Form a view without dereferencing a file-backed scalar. Copy
                # first, then index the owned RAM buffer using ordinary NumPy.
                view = self.view(np.ndarray)[normalized : normalized + 1]
                return copy_without_gil(view)[0]
        return super().__getitem__(index)


def wrap_index(array: np.ndarray) -> np.ndarray:
    """View a mapped index as ``GilFreeIndexArray`` when MEGATRON_GIL_FREE_MMAP_READS=1."""
    if os.environ.get("MEGATRON_GIL_FREE_MMAP_READS") != "1":
        return array
    assert isinstance(array, np.ndarray) and array.flags.c_contiguous
    assert not array.dtype.hasobject
    return array.view(GilFreeIndexArray)


def load_mapped_index(path: str | os.PathLike, **kwargs) -> np.ndarray:
    """Load numeric dataset indices through the existing restricted loader."""
    from megatron.core.safe_globals import safe_numpy_load

    result = safe_numpy_load(path, **kwargs)
    return wrap_index(result) if isinstance(result, np.memmap) else result


def read_mapped_tokens(array: np.ndarray) -> np.ndarray:
    """Copy mapped token bytes outside the GIL when explicitly enabled."""
    if os.environ.get("MEGATRON_GIL_FREE_MMAP_READS") == "1":
        return copy_without_gil(array)
    return array
