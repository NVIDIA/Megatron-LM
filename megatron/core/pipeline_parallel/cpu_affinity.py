# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Apply GPU-local CPU affinity without escaping a scheduler-provided CPU mask."""

import ctypes
import os


def bind_to_allowed_gpu_cpus(nvml, handle):
    """Return selected CPUs, or None when no GPU-local CPU is available to this process."""
    allowed = os.sched_getaffinity(0)
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    masks = nvml.nvmlDeviceGetCpuAffinity(handle, max(allowed) // word_bits + 1)
    selected = {cpu for cpu in allowed if masks[cpu // word_bits] & (1 << (cpu % word_bits))}
    if not selected:
        # Keep Slurm's valid mask rather than asking NVML to bind outside the allocation.
        return None
    os.sched_setaffinity(0, selected)
    return selected
