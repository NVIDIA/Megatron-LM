# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ctypes

import pytest
import torch

from megatron.core.allocator import vmm_symm_allocator
from megatron.core.inference.config import InferenceConfig, MambaInferenceStateConfig
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.disaggregation import transfer_memory
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.inference.engines.test_dynamic_engine import reset_rounder
from tests.unit_tests.test_utilities import Utils

_CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE = 10
_CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES = 14
_CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1
_CU_MEM_HANDLE_TYPE_FABRIC = 8


def _ipc_handles(tensor):
    """(legacy CUDA IPC capable, allowed VMM handle-type bits) of a tensor's allocation."""
    libcuda = ctypes.CDLL("libcuda.so.1")
    pointer = ctypes.c_uint64(tensor.data_ptr())
    legacy = ctypes.c_int(-1)
    allowed = ctypes.c_uint64(0)
    assert (
        libcuda.cuPointerGetAttribute(
            ctypes.byref(legacy), _CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE, pointer
        )
        == 0
    )
    assert (
        libcuda.cuPointerGetAttribute(
            ctypes.byref(allowed), _CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES, pointer
        )
        == 0
    )
    return bool(legacy.value), allowed.value


class TestCreateTransferMemPool:

    @pytest.fixture
    def pool_builds(self, monkeypatch):
        """Record VMM pool builds instead of compiling the allocator extension."""
        builds = []

        def fake_pool(symmetric=True):
            builds.append(symmetric)
            return "pool"

        monkeypatch.setattr(vmm_symm_allocator, "create_vmm_mem_pool", fake_pool)
        monkeypatch.setattr(transfer_memory, "fabric_handles_available", lambda: True)
        return builds

    @pytest.mark.parametrize(
        "fabric_memory, role, backend",
        [(False, "prefill", "nixl"), (None, None, "nixl"), (True, "decode", "nccl")],
    )
    def test_pool_only_for_nixl_disaggregation(self, pool_builds, fabric_memory, role, backend):
        assert transfer_memory.create_transfer_mem_pool(fabric_memory, role, backend) is None
        assert pool_builds == []

    def test_auto_requires_fabric_handles(self, pool_builds, monkeypatch):
        assert transfer_memory.create_transfer_mem_pool(None, "prefill", "nixl") == "pool"
        assert pool_builds == [False]  # a plain pool, not an NCCL-symmetric one

        monkeypatch.setattr(transfer_memory, "fabric_handles_available", lambda: False)
        assert transfer_memory.create_transfer_mem_pool(None, "prefill", "nixl") is None
        assert transfer_memory.create_transfer_mem_pool(True, "decode", "nixl") == "pool"

    @pytest.mark.parametrize(
        "error",
        [RuntimeError("no nvcc"), PermissionError(30, "Read-only file system")],
        ids=["build_failure", "read_only_build_dir"],
    )
    def test_build_failure_falls_back_unless_required(self, monkeypatch, error):
        def broken_pool(symmetric=True):
            raise error

        monkeypatch.setattr(vmm_symm_allocator, "create_vmm_mem_pool", broken_pool)
        monkeypatch.setattr(transfer_memory, "fabric_handles_available", lambda: True)
        assert transfer_memory.create_transfer_mem_pool(None, "decode", "nixl") is None
        with pytest.raises(type(error)):
            transfer_memory.create_transfer_mem_pool(True, "decode", "nixl")


class TestTransferBuffersAllocation:

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        model_parallel_cuda_manual_seed(123)

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def teardown_method(self, method):
        reset_rounder()

    @staticmethod
    def _ctx(disaggregation_role, kv_transfer_fabric_memory):
        transformer_config = TransformerConfig(
            params_dtype=torch.float32,
            num_layers=4,
            kv_channels=8,
            num_attention_heads=2,
            hidden_size=16,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            use_cpu_initialization=True,
        )
        mamba_config = MambaInferenceStateConfig(
            layer_type_list=["*", "M", "*", "M"],
            conv_states_shape=(4, 8),
            ssm_states_shape=(4, 16),
            conv_states_dtype=torch.float32,
            ssm_states_dtype=torch.float32,
            mamba_chunk_size=128,
        )
        inference_config = InferenceConfig(
            max_sequence_length=512,
            buffer_size_gb=0.05,
            block_size_tokens=32,
            mamba_inference_state_config=mamba_config,
            unified_memory_level=0,
            enable_prefix_caching=True,
            disaggregation_role=disaggregation_role,
            kv_transfer_fabric_memory=kv_transfer_fabric_memory,
        )
        return DynamicInferenceContext(
            model_config=transformer_config, inference_config=inference_config
        )

    def test_disaggregated_buffers_are_exportable_vmm_memory(self):
        """Transfer buffers must not be cudaMalloc memory, whose legacy IPC handles only
        open on the same node; FABRIC is requested whenever the device supports it."""
        default = self._ctx(disaggregation_role=None, kv_transfer_fabric_memory=None)
        assert _ipc_handles(default.memory_buffer)[0], "default allocator should be cudaMalloc"

        ctx = self._ctx(disaggregation_role="prefill", kv_transfer_fabric_memory=True)
        fabric = transfer_memory.fabric_handles_available()
        for name in ("memory_buffer", "mamba_conv_states", "mamba_ssm_states"):
            legacy, allowed = _ipc_handles(getattr(ctx, name))
            assert not legacy, name
            assert allowed & _CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, name
            if fabric:
                assert allowed & _CU_MEM_HANDLE_TYPE_FABRIC, name
