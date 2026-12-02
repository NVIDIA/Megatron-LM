# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import os
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBuffer


def test_repeat_param_offload_waits_before_releasing_storage():
    param_data = Mock()
    param_data_cpu = Mock()
    storage = param_data.storage.return_value
    storage.size.return_value = 4
    buffer = SimpleNamespace(param_data=param_data, param_data_cpu=param_data_cpu)
    calls = Mock()
    calls.attach_mock(param_data_cpu.copy_, "copy_to_cpu")
    calls.attach_mock(storage.resize_, "resize_storage")

    _ParamAndGradBuffer.offload_to_cpu(buffer, move_params=True, move_grads=False)

    assert calls.mock_calls == [
        call.copy_to_cpu(param_data, non_blocking=False),
        call.resize_storage(0),
    ]


class TestCudaParamOffload:
    pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

    def test_repeat_param_offload_preserves_bits_on_nondefault_stream(self):
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device("cuda", local_rank % torch.cuda.device_count())
        expected = torch.full((2**20,), -0.0, dtype=torch.float32, device="cpu")
        with torch.cuda.device(device):
            allocation_stream = torch.cuda.Stream()
            offload_stream = torch.cuda.Stream()
            with torch.cuda.stream(allocation_stream):
                buffer = SimpleNamespace(
                    param_data=torch.ones_like(expected, device=device), param_data_cpu=None
                )
                _ParamAndGradBuffer.offload_to_cpu(buffer, move_params=True, move_grads=False)
                host_params = buffer.param_data_cpu
                assert host_params.is_pinned()
                _ParamAndGradBuffer.reload_from_cpu(buffer, move_params=True, move_grads=False)
                buffer.param_data.fill_(-0.0)

            with torch.cuda.stream(offload_stream):
                offload_stream.wait_stream(allocation_stream)
                # Leave time for an overwrite on the allocation stream if D2H returns early.
                torch.cuda._sleep(100_000_000)
                _ParamAndGradBuffer.offload_to_cpu(buffer, move_params=True, move_grads=False)
                copy_complete = offload_stream.query()

            with torch.cuda.stream(allocation_stream):
                overwrite = torch.empty_like(expected, device=device)
                overwrite.fill_(2.0)

            allocation_stream.synchronize()
            offload_stream.synchronize()

        assert buffer.param_data_cpu is host_params
        assert torch.equal(host_params.view(torch.int32), expected.view(torch.int32))
        assert copy_complete
