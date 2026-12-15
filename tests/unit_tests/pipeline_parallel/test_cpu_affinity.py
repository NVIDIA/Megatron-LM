# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU-only checks for affinity under scheduler cpusets."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    'cpu_affinity_under_test',
    Path(__file__).resolve().parents[3] / 'megatron/core/pipeline_parallel/cpu_affinity.py',
)
affinity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(affinity)


class CpuAffinityTests(unittest.TestCase):
    def test_binding_never_expands_scheduler_mask(self):
        nvml = SimpleNamespace(nvmlDeviceGetCpuAffinity=lambda handle, words: [0b1111])
        with (
            patch.object(affinity.os, 'sched_getaffinity', return_value={1, 3, 5}),
            patch.object(affinity.os, 'sched_setaffinity') as bind,
        ):
            self.assertEqual(affinity.bind_to_allowed_gpu_cpus(nvml, 'gpu'), {1, 3})
            bind.assert_called_once_with(0, {1, 3})

    def test_disjoint_numa_mask_keeps_scheduler_affinity(self):
        nvml = SimpleNamespace(nvmlDeviceGetCpuAffinity=lambda handle, words: [0])
        with (
            patch.object(affinity.os, 'sched_getaffinity', return_value=set(range(64))),
            patch.object(affinity.os, 'sched_setaffinity') as bind,
        ):
            self.assertIsNone(affinity.bind_to_allowed_gpu_cpus(nvml, 'gpu'))
            bind.assert_not_called()

    def test_high_cpu_ids_use_additional_nvml_words(self):
        word_bits = affinity.ctypes.sizeof(affinity.ctypes.c_ulong) * 8

        def query(handle, words):
            self.assertEqual(words, 2)
            return [0, 1 << 8]

        nvml = SimpleNamespace(nvmlDeviceGetCpuAffinity=query)
        with (
            patch.object(affinity.os, 'sched_getaffinity', return_value={word_bits + 8}),
            patch.object(affinity.os, 'sched_setaffinity') as bind,
        ):
            self.assertEqual(affinity.bind_to_allowed_gpu_cpus(nvml, 'gpu'), {word_bits + 8})
            bind.assert_called_once_with(0, {word_bits + 8})


if __name__ == '__main__':
    unittest.main()
