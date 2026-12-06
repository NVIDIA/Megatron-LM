# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Device-mapped host memory for the DSA K/V offload, through the CUDA driver's VMM API
(``cuda.bindings.driver``, from cuda-python).

One virtual address range holds host pieces (``cuMemCreate`` with
``CU_MEM_LOCATION_TYPE_HOST_NUMA`` on the GPU's own NUMA node: 2 MiB pages, ~210 GB/s over
NVLink-C2C on GB200/GB300) and HBM pieces, all mapped read/write for the GPU. Torch views of the
range come from a DLPack capsule, which does not ask the runtime where the pointer lives (the
range starts with host memory).
"""

from __future__ import annotations

import ctypes
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

try:
    from cuda.bindings import driver as _drv

    HAVE_CUDA_BINDINGS = True
except ImportError:  # pragma: no cover
    _drv = None
    HAVE_CUDA_BINDINGS = False

_GB = 1024**3


class HostMemoryError(RuntimeError):
    """The host pool cannot be allocated (out of memory on the NUMA node, or no VMM support)."""


def _check(result, what: str):
    """Unpack a ``cuda.bindings`` result tuple, raising on an error."""
    err, *rest = result if isinstance(result, tuple) else (result,)
    if err != _drv.CUresult.CUDA_SUCCESS:
        _, name = _drv.cuGetErrorName(err)
        raise HostMemoryError(f"{what} failed: {name.decode() if name else err}")
    if not rest:
        return None
    return rest[0] if len(rest) == 1 else tuple(rest)


def _require():
    if not HAVE_CUDA_BINDINGS:
        raise HostMemoryError(
            "The DSA K/V offload needs cuda-python (cuda.bindings.driver) for its host pool."
        )
    torch.cuda.init()


def host_numa_id(device: int) -> int:
    """The host NUMA node of ``device`` (-1 when the driver reports none)."""
    _require()
    dev = _check(_drv.cuDeviceGet(device), "cuDeviceGet")
    attr = _drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID
    return int(_check(_drv.cuDeviceGetAttribute(attr, dev), "cuDeviceGetAttribute"))


def _prop(host: bool, location: int):
    prop = _drv.CUmemAllocationProp()
    prop.type = _drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = (
        _drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
        if host
        else _drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    )
    prop.location.id = location
    return prop


def granularity(numa: int, device: int) -> int:
    """Mapping granularity of both pieces (at least 2 MiB, the page size C2C needs)."""
    _require()
    flag = _drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
    g_dev = _check(
        _drv.cuMemGetAllocationGranularity(_prop(False, device), flag), "granularity (device)"
    )
    g_host = _check(
        _drv.cuMemGetAllocationGranularity(_prop(True, numa), flag), "granularity (host NUMA)"
    )
    return max(int(g_dev), int(g_host), 2 << 20)


@dataclass
class MappedRange:
    """A reserved VA range and the named allocations mapped into it."""

    base: int
    size: int
    device: int
    pieces: Dict[str, List[Tuple[int, int, object]]] = field(default_factory=dict)

    def mapped_bytes(self, host: Optional[bool] = None) -> int:
        """Bytes currently mapped (host pieces, device pieces, or all)."""
        return sum(
            n
            for name, entries in self.pieces.items()
            for _, n, _ in entries
            if host is None or name.startswith("host") == host
        )

    def map(self, name: str, offset: int, nbytes: int, host: bool, location: int, chunk: int):
        """Back ``[offset, offset + nbytes)`` with host-NUMA (``host``) or device memory in
        ``chunk``-byte allocations, mapped read/write for the device, as piece ``name`` (host
        pieces' names start with "host")."""
        assert name not in self.pieces and name.startswith("host") == host
        prop = _prop(host, location)
        entries: List[Tuple[int, int, object]] = []
        self.pieces[name] = entries
        done = 0
        while done < nbytes:
            n = min(chunk, nbytes - done)
            try:
                handle = _check(_drv.cuMemCreate(n, prop, 0), "cuMemCreate")
            except HostMemoryError as e:
                where = f"host NUMA node {location}" if host else f"GPU {location}"
                self.unmap(name)
                raise HostMemoryError(
                    f"{e}: could not allocate {n / _GB:.1f} GiB on {where} after {done / _GB:.1f} "
                    f"of {nbytes / _GB:.1f} GiB"
                ) from None
            ptr = self.base + offset + done
            _check(_drv.cuMemMap(ptr, n, 0, handle, 0), "cuMemMap")
            entries.append((ptr, n, handle))
            done += n
        access = _drv.CUmemAccessDesc()
        access.location.type = _drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = self.device
        access.flags = _drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _check(_drv.cuMemSetAccess(self.base + offset, nbytes, [access], 1), "cuMemSetAccess")

    def unmap(self, name: str) -> None:
        """Unmap and free piece ``name`` (the caller synchronizes first); its VA stays reserved."""
        for ptr, n, handle in self.pieces.pop(name, []):
            _drv.cuMemUnmap(ptr, n)
            _drv.cuMemRelease(handle)

    def release(self) -> None:
        """Unmap everything and free the VA range (the caller synchronizes first)."""
        for name in list(self.pieces):
            self.unmap(name)
        if self.base:
            _drv.cuMemAddressFree(self.base, self.size)
        self.base = 0


def reserve(size: int, align: int, device: int) -> MappedRange:
    """Reserve ``size`` bytes of VA (nothing mapped yet)."""
    _require()
    with torch.cuda.device(device):
        base = _check(_drv.cuMemAddressReserve(size, align, 0, 0), "cuMemAddressReserve")
    return MappedRange(base=int(base), size=size, device=device)


def pointer_location(ptr: int) -> Tuple[int, int]:
    """``(CUmemLocationType value, location id)`` of the VMM allocation backing ``ptr``."""
    _require()
    handle = _check(_drv.cuMemRetainAllocationHandle(ptr), "cuMemRetainAllocationHandle")
    try:
        prop = _check(_drv.cuMemGetAllocationPropertiesFromHandle(handle), "allocation properties")
    finally:
        _drv.cuMemRelease(handle)
    return int(prop.location.type), int(prop.location.id)


# ------------------------------------------------------------------------- torch views (DLPack)
class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


_DELETER = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", _DELETER)]


_KEEP: dict = {}


@_DELETER
def _release_struct(address):
    """Called by the DLPack consumer when its tensor dies: drop the struct (the memory itself is
    owned by its ``MappedRange``)."""
    _KEEP.pop(address, None)


def _capsule(ptr: int, nbytes: int, device: int):
    shape = (ctypes.c_int64 * 1)(nbytes)
    managed = _DLManagedTensor()
    managed.dl_tensor.data = ptr
    managed.dl_tensor.device = _DLDevice(2, device)  # kDLCUDA
    managed.dl_tensor.ndim = 1
    managed.dl_tensor.dtype = _DLDataType(1, 8, 1)  # kDLUInt, 8 bits
    managed.dl_tensor.shape = shape
    managed.dl_tensor.strides = None
    managed.dl_tensor.byte_offset = 0
    managed.deleter = _release_struct
    _KEEP[ctypes.addressof(managed)] = (managed, shape)
    pycapsule_new = ctypes.pythonapi.PyCapsule_New
    pycapsule_new.restype = ctypes.py_object
    pycapsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return pycapsule_new(ctypes.addressof(managed), b"dltensor", None)


def byte_view(ptr: int, nbytes: int, device: int) -> torch.Tensor:
    """A uint8 CUDA tensor over ``nbytes`` bytes at ``ptr`` (no ownership: the views must not be
    used after the range is released)."""
    return torch.utils.dlpack.from_dlpack(_capsule(ptr, nbytes, device))


# ------------------------------------------------------------------------- free host memory
def _node_meminfo(numa: int) -> dict:
    out = {}
    try:
        with open(f"/sys/devices/system/node/node{numa}/meminfo") as f:
            for line in f:
                parts = line.split()
                # "Node 0 MemFree:  123 kB"
                if len(parts) >= 4:
                    out[parts[2].rstrip(":")] = int(parts[3]) * 1024
    except OSError:
        pass
    return out


def gpus_on_numa_node(numa: int, devices: Optional[Sequence[int]] = None) -> int:
    """Visible GPUs whose host NUMA node is ``numa`` (they share its memory)."""
    devices = range(torch.cuda.device_count()) if devices is None else devices
    count = 0
    for d in devices:
        try:
            count += int(host_numa_id(d) == numa)
        except HostMemoryError:
            pass
    return max(1, count)


def available_host_bytes(numa: int) -> Optional[int]:
    """Memory ``cuMemCreate(HOST_NUMA)`` can take on node ``numa``: free pages plus the page
    cache and reclaimable slab the kernel gives back under pressure. None when unknown."""
    info = _node_meminfo(numa)
    if "MemFree" not in info:
        return None
    reclaimable = info.get("FilePages", 0) - info.get("Shmem", 0)
    return info["MemFree"] + max(0, reclaimable) + info.get("SReclaimable", 0)


def default_host_bytes(numa: int, sharing_gpus: int, *, reserve_fraction: float = 0.15) -> int:
    """A host pool size for one GPU: its share of the node's available memory, less
    ``reserve_fraction`` of it for the rest of the process (and the rest of the node)."""
    avail = available_host_bytes(numa)
    if avail is None:
        raise HostMemoryError(
            f"Cannot read /sys/devices/system/node/node{numa}/meminfo to size the host K/V pool; "
            "set --inference-dsa-kv-offload-host-gb."
        )
    return int(avail * (1.0 - reserve_fraction) / sharing_gpus)


def check_host_bytes(requested: int, numa: int, sharing_gpus: int) -> None:
    """Fail early when ``requested`` bytes per GPU cannot fit on NUMA node ``numa``."""
    avail = available_host_bytes(numa)
    if avail is None:
        return
    share = avail // sharing_gpus
    if requested > share:
        raise HostMemoryError(
            f"The DSA K/V offload host pool needs {requested / _GB:.1f} GiB per GPU, but NUMA node "
            f"{numa} has {avail / _GB:.1f} GiB available for {sharing_gpus} GPU(s) "
            f"({share / _GB:.1f} GiB each). Lower --inference-dsa-kv-offload-host-gb (unset, it "
            "defaults to 85% of the GPU's share), lower max_requests or the context length, or "
            "free host memory (page cache is counted as available)."
        )
