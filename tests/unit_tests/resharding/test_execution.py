# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for execute_reshard_plan using a mock CopyService.

These test the send/recv submission logic, writeback paths, and
non-collocated mode handling.  Requires CUDA (uses torch.cuda.synchronize).
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

import megatron.core.resharding.execution as execution
from megatron.core.resharding.copy_services.base import CopyService
from megatron.core.resharding.execution import execute_reshard_plan
from megatron.core.resharding.transforms import ReshardTransform
from megatron.core.resharding.utils import ReshardPlan, TransferOp
from tests.unit_tests.test_utilities import Utils

_HAS_CUDA = torch.cuda.is_available()

pytestmark = pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")


@pytest.fixture(autouse=True)
def _distributed():
    """Bind this rank's GPU before a test creates tensors.

    Tensors created with ``device="cuda"`` land on the current device. Without
    this, a test that runs first in its process creates tensors on cuda:0 and,
    after binding, more on cuda:<local_rank>, so the result depends on test order.
    """
    Utils.initialize_distributed()


# ---------------------------------------------------------------------------
# Mock CopyService that records calls and performs local copies
# ---------------------------------------------------------------------------


class MockCopyService(CopyService):
    """CopyService that records submitted ops and copies send→recv on run()."""

    supports_multiple_runs_per_plan = True

    def __init__(self):
        self.sends = []  # [(tensor, dest_rank, task_id)]
        self.recvs = []  # [(tensor, src_rank, task_id)]
        self.runs = []  # [([send task_ids], [recv task_ids])]
        self.plan = None
        self.transform = None

    def set_plan(self, plan, *, transform=None):
        self.plan = plan
        self.transform = transform

    def submit_send(self, src_tensor, dest_rank, task_id=None):
        self.sends.append((src_tensor.clone(), dest_rank, task_id))

    def submit_recv(self, dest_tensor, src_rank, task_id=None):
        self.recvs.append((dest_tensor, src_rank, task_id))

    def run(self):
        """Match sends to recvs by task_id and copy data."""
        self.runs.append(
            ([task_id for _, _, task_id in self.sends], [task_id for _, _, task_id in self.recvs])
        )
        sends_by_id = {tid: t for t, _, tid in self.sends if tid is not None}
        for recv_tensor, _, tid in self.recvs:
            if tid is not None and tid in sends_by_id:
                src = sends_by_id[tid]
                assert src.dtype == recv_tensor.dtype
                recv_tensor.copy_(src[: recv_tensor.numel()].reshape(recv_tensor.shape))
        self.sends.clear()
        self.recvs.clear()


class NativeMockCopyService(MockCopyService):
    """Service that consumes the whole plan before slice submission."""

    def __init__(self):
        super().__init__()
        self.native_calls = []

    def execute_plan(self, plan, src_tensors, dst_tensors, *, transform=None):
        self.native_calls.append((plan, src_tensors, dst_tensors, transform))
        return True

    def run(self):
        raise AssertionError("native plan execution must bypass submit/run")


class SingleRunMockCopyService(MockCopyService):
    """Service whose setup requires all tensors to be submitted at once."""

    supports_multiple_runs_per_plan = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_module_with_params(params_dict):
    """Create a simple nn.Module with given named parameters."""
    module = torch.nn.Module()
    for name, tensor in params_dict.items():
        parts = name.split('.')
        parent = module
        for part in parts[:-1]:
            if not hasattr(parent, part):
                child = torch.nn.Module()
                parent.add_module(part, child)
            parent = getattr(parent, part)
        parent.register_parameter(parts[-1], torch.nn.Parameter(tensor))
    return module


def _full_slice(ndim):
    return tuple(slice(None) for _ in range(ndim))


def _make_transfer_op(param_name, peer_rank, is_send, my_slice, peer_slice, task_id, batch_id=0):
    return TransferOp(
        param_name=param_name,
        peer_rank=peer_rank,
        is_send=is_send,
        my_slice=my_slice,
        peer_slice=peer_slice,
        task_id=task_id,
        batch_id=batch_id,
    )


def _run(plan, src_module, dst_module, service, transform=None):
    """Execute a reshard plan."""
    execute_reshard_plan(plan, src_module, dst_module, service, transform=transform)


# ===========================================================================
# Basic send/recv
# ===========================================================================


class TestExecuteReshard:
    """Test basic execute_reshard_plan functionality."""

    def test_simple_full_copy(self):
        """Full tensor copy from src to dst via a matched send/recv pair."""
        src_data = torch.randn(4, 8, device="cuda")
        dst_data = torch.zeros(4, 8, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})
        dst_module = _make_module_with_params({"weight": dst_data.clone()})

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[
                _make_transfer_op(
                    "weight", peer_rank=1, is_send=True, my_slice=s, peer_slice=s, task_id=0
                )
            ],
            recv_ops=[
                _make_transfer_op(
                    "weight", peer_rank=0, is_send=False, my_slice=s, peer_slice=s, task_id=0
                )
            ],
        )

        service = MockCopyService()
        _run(plan, src_module, dst_module, service)

        assert service.plan is plan
        assert service.transform is None
        assert torch.equal(
            dict(dst_module.named_parameters())["weight"].data,
            dict(src_module.named_parameters())["weight"].data,
        )

    def test_slice_copy(self):
        """Copy a row-slice of a parameter."""
        src_data = torch.randn(8, 4, device="cuda")
        dst_data = torch.zeros(4, 4, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})
        dst_module = _make_module_with_params({"weight": dst_data.clone()})

        src_slice = (slice(0, 4), slice(None))
        dst_slice = (slice(None), slice(None))
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, src_slice, dst_slice, task_id=0)],
            recv_ops=[_make_transfer_op("weight", 0, False, dst_slice, src_slice, task_id=0)],
        )

        service = MockCopyService()
        _run(plan, src_module, dst_module, service)

        assert torch.equal(dict(dst_module.named_parameters())["weight"].data, src_data[:4])

    def test_send_casts_to_destination_dtype(self):
        """An FP32 source reaches a BF16 destination as BF16 on the wire."""
        src_data = torch.randn(4, 8, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})
        dst_module = _make_module_with_params(
            {"weight": torch.zeros(4, 8, dtype=torch.bfloat16, device="cuda")}
        )

        s = _full_slice(2)
        send = _make_transfer_op("weight", 1, True, s, s, task_id=0)
        plan = ReshardPlan(
            send_ops=[send], recv_ops=[_make_transfer_op("weight", 0, False, s, s, task_id=0)]
        )

        class DtypeRecordingService(MockCopyService):
            def __init__(self) -> None:
                super().__init__()
                self.sent_dtypes = []

            def submit_send(self, src_tensor, dest_rank, task_id=None):
                self.sent_dtypes.append(src_tensor.dtype)
                super().submit_send(src_tensor, dest_rank, task_id=task_id)

        service = DtypeRecordingService()
        _run(plan, src_module, dst_module, service)

        assert service.sent_dtypes == [torch.bfloat16]
        assert torch.equal(
            dict(dst_module.named_parameters())["weight"].data, src_data.to(torch.bfloat16)
        )

    def test_cached_plan_renegotiates_replacement_destination_dtype(self):
        """A cached topology plan must not retain the previous model's precision."""
        src_data = torch.full((1,), 1.001, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})
        s = _full_slice(1)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, s, s, task_id=0)],
            recv_ops=[_make_transfer_op("weight", 0, False, s, s, task_id=0)],
        )

        bf16_target = _make_module_with_params(
            {"weight": torch.zeros(1, dtype=torch.bfloat16, device="cuda")}
        )
        _run(plan, src_module, bf16_target, MockCopyService())
        assert plan.send_ops[0].wire_dtype == torch.bfloat16

        fp32_target = _make_module_with_params(
            {"weight": torch.zeros(1, dtype=torch.float32, device="cuda")}
        )
        _run(plan, src_module, fp32_target, MockCopyService())
        assert plan.send_ops[0].wire_dtype == torch.float32
        assert torch.equal(fp32_target.weight, src_module.weight)

    def test_quantized_destination_negotiates_bf16_staging_dtype(self, monkeypatch):
        """Logical FP32 destinations that stage quantization receive BF16."""
        target = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32, device="cuda"))
        target_module = torch.nn.Module()
        target_module.register_parameter("weight", target)
        monkeypatch.setattr(execution, "_requires_bf16_staging", lambda param: param is target)
        s = _full_slice(1)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, s, s, task_id=0)],
            recv_ops=[_make_transfer_op("weight", 0, False, s, s, task_id=0)],
        )

        execution._prepare_refit_dtypes(plan, None, target_module)

        assert plan.send_ops[0].wire_dtype == torch.bfloat16


class TestExecutionBatches:
    """Test bounded, globally coordinated executor batches."""

    @staticmethod
    def _two_parameter_plan():
        full_slice = _full_slice(1)
        return ReshardPlan(
            send_ops=[
                _make_transfer_op("first", 1, True, full_slice, full_slice, task_id=0, batch_id=0),
                _make_transfer_op("second", 1, True, full_slice, full_slice, task_id=1, batch_id=1),
            ],
            recv_ops=[
                _make_transfer_op("first", 0, False, full_slice, full_slice, task_id=0, batch_id=0),
                _make_transfer_op(
                    "second", 0, False, full_slice, full_slice, task_id=1, batch_id=1
                ),
            ],
            num_batches=2,
        )

    def test_runs_and_finalizes_one_batch_at_a_time(self):
        src_module = _make_module_with_params(
            {
                "first": torch.tensor([1.0, 2.0], device="cuda"),
                "second": torch.tensor([3.0, 4.0], device="cuda"),
            }
        )
        dst_module = _make_module_with_params(
            {"first": torch.zeros(2, device="cuda"), "second": torch.zeros(2, device="cuda")}
        )
        service = MockCopyService()

        _run(self._two_parameter_plan(), src_module, dst_module, service)

        assert service.runs == [([0], [0]), ([1], [1])]
        for name, src_param in src_module.named_parameters():
            assert torch.equal(dict(dst_module.named_parameters())[name], src_param)

    def test_cached_plan_validates_and_groups_once(self):
        src_module = _make_module_with_params(
            {
                "first": torch.tensor([1.0, 2.0], device="cuda"),
                "second": torch.tensor([3.0, 4.0], device="cuda"),
            }
        )
        dst_module = _make_module_with_params(
            {"first": torch.zeros(2, device="cuda"), "second": torch.zeros(2, device="cuda")}
        )
        plan = self._two_parameter_plan()
        service = MockCopyService()

        with patch("megatron.core.resharding.execution._validate_execution_batches") as validate:
            _run(plan, src_module, dst_module, service)
            _run(plan, src_module, dst_module, service)

        validate.assert_called_once_with(plan)
        assert service.runs == [([0], [0]), ([1], [1]), ([0], [0]), ([1], [1])]

    def test_backend_can_require_one_model_wide_run(self):
        src_module = _make_module_with_params(
            {
                "first": torch.tensor([1.0, 2.0], device="cuda"),
                "second": torch.tensor([3.0, 4.0], device="cuda"),
            }
        )
        dst_module = _make_module_with_params(
            {"first": torch.zeros(2, device="cuda"), "second": torch.zeros(2, device="cuda")}
        )
        service = SingleRunMockCopyService()

        _run(self._two_parameter_plan(), src_module, dst_module, service)

        assert service.runs == [([0, 1], [0, 1])]

    def test_rejects_destination_parameter_split_across_batches(self):
        full_slice = _full_slice(1)
        plan = ReshardPlan(
            send_ops=[],
            recv_ops=[
                _make_transfer_op(
                    "weight", 0, False, full_slice, full_slice, task_id=0, batch_id=0
                ),
                _make_transfer_op(
                    "weight", 1, False, full_slice, full_slice, task_id=1, batch_id=1
                ),
            ],
            num_batches=2,
        )
        service = MockCopyService()

        with pytest.raises(ValueError, match="complete parameters must stay together"):
            _run(plan, None, None, service)

        assert service.runs == []

    def test_transport_failure_is_propagated_and_not_transactional(self):
        """A failed later batch leaves earlier writes visible until caller recovery."""

        class FailSecondRun(MockCopyService):
            def run(self):
                if len(self.runs) == 1:
                    self.runs.append(
                        (
                            [task_id for _, _, task_id in self.sends],
                            [task_id for _, _, task_id in self.recvs],
                        )
                    )
                    raise RuntimeError("injected transport failure")
                super().run()

        src_module = _make_module_with_params(
            {
                "first": torch.tensor([1.0, 2.0], device="cuda"),
                "second": torch.tensor([3.0, 4.0], device="cuda"),
            }
        )
        dst_module = _make_module_with_params(
            {"first": torch.zeros(2, device="cuda"), "second": torch.zeros(2, device="cuda")}
        )
        service = FailSecondRun()

        with (
            patch("megatron.core.resharding.execution.dist.barrier") as barrier,
            patch("megatron.core.resharding.execution.refresh_module_caches") as refresh,
            pytest.raises(RuntimeError, match="injected transport failure"),
        ):
            execute_reshard_plan(self._two_parameter_plan(), src_module, dst_module, service)

        destination = dict(dst_module.named_parameters())
        assert torch.equal(
            destination["first"], torch.tensor([1.0, 2.0], device=destination["first"].device)
        )
        assert torch.equal(destination["second"], torch.zeros_like(destination["second"]))
        assert service.runs == [([0], [0]), ([1], [1])]
        assert service.sends and service.recvs
        barrier.assert_not_called()
        refresh.assert_not_called()


# ===========================================================================
# Non-collocated mode
# ===========================================================================


class TestNonCollocated:
    """Test non-collocated mode where src_module or dst_module is None."""

    def test_source_only_rank(self):
        """Source-only rank: has src_module, dst_module=None. Should only submit sends."""
        src_data = torch.randn(4, 8, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, s, s, task_id=0)], recv_ops=[]
        )

        service = MockCopyService()
        _run(plan, src_module, None, service)

    def test_destination_only_rank(self):
        """Destination-only rank: src_module=None, has dst_module. Should only submit recvs."""
        dst_data = torch.zeros(4, 8, device="cuda")
        dst_module = _make_module_with_params({"weight": dst_data.clone()})

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[], recv_ops=[_make_transfer_op("weight", 0, False, s, s, task_id=0)]
        )

        service = MockCopyService()
        _run(plan, None, dst_module, service)

    def test_idle_rank(self):
        """Idle rank: both src_module and dst_module are None."""
        plan = ReshardPlan(send_ops=[], recv_ops=[])
        service = MockCopyService()
        _run(plan, None, None, service)


# ===========================================================================
# Transform path
# ===========================================================================


class TestTransformPath:
    """Test that the transform hooks are properly invoked."""

    def test_transform_prepare_send_called(self):
        """Transform's prepare_send should be called for matching params."""
        src_data = torch.randn(4, 8, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})

        transform = MagicMock(spec=ReshardTransform)
        transform.should_transform.return_value = True
        transform.prepare_send.return_value = [torch.randn(4, 8, device="cuda")]

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, s, s, task_id=0)], recv_ops=[]
        )

        service = MockCopyService()
        _run(plan, src_module, None, service, transform=transform)
        transform.prepare_send.assert_called_once()

    def test_transform_prepare_recv_and_finalize(self):
        """Transform's prepare_recv and finalize_recv should be called for matching params."""
        dst_data = torch.zeros(4, 8, device="cuda")
        dst_module = _make_module_with_params({"weight": dst_data.clone()})

        recv_buf = torch.randn(4, 8, device="cuda")
        transform = MagicMock(spec=ReshardTransform)
        transform.should_transform.return_value = True
        transform.prepare_recv.return_value = [recv_buf]

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[], recv_ops=[_make_transfer_op("weight", 0, False, s, s, task_id=0)]
        )

        service = MockCopyService()
        _run(plan, None, dst_module, service, transform=transform)
        transform.prepare_recv.assert_called_once()
        transform.finalize_recv.assert_called_once()

    def test_transform_not_called_for_non_matching(self):
        """Transform should NOT be called for params where should_transform returns False."""
        src_data = torch.randn(4, 8, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})

        transform = MagicMock(spec=ReshardTransform)
        transform.should_transform.return_value = False

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, s, s, task_id=0)], recv_ops=[]
        )

        service = MockCopyService()
        _run(plan, src_module, None, service, transform=transform)
        transform.prepare_send.assert_not_called()


# ===========================================================================
# Edge cases
# ===========================================================================


class TestEdgeCases:
    """Test edge cases in execute_reshard_plan."""

    def test_service_can_skip_process_group_barrier(self):
        """A self-synchronizing backend does not use the executor's barrier."""
        service = MockCopyService()
        service.requires_process_group_barrier = False

        with patch("megatron.core.resharding.execution.dist.barrier") as barrier:
            execute_reshard_plan(ReshardPlan(send_ops=[], recv_ops=[]), None, None, service)

        barrier.assert_not_called()

    def test_empty_plan(self):
        """Empty plan (no ops) should complete without error."""
        plan = ReshardPlan(send_ops=[], recv_ops=[])
        service = MockCopyService()
        _run(plan, None, None, service)

    def test_native_service_bypasses_slice_submission(self):
        src_module = _make_module_with_params({"weight": torch.ones(2, device="cuda")})
        dst_module = _make_module_with_params({"weight": torch.zeros(2, device="cuda")})
        full_slice = _full_slice(1)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, full_slice, full_slice, task_id=0)],
            recv_ops=[_make_transfer_op("weight", 0, False, full_slice, full_slice, task_id=0)],
        )
        service = NativeMockCopyService()

        _run(plan, src_module, dst_module, service)

        assert len(service.native_calls) == 1
        assert service.sends == []
        assert service.recvs == []

    def test_missing_param_in_src(self):
        """Send op referencing nonexistent param should be silently skipped."""
        src_module = _make_module_with_params({"other": torch.randn(4, 8, device="cuda")})

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, s, s, task_id=0)], recv_ops=[]
        )

        service = MockCopyService()
        _run(plan, src_module, None, service)

    def test_missing_param_in_dst(self):
        """Recv op referencing nonexistent param should be silently skipped."""
        dst_module = _make_module_with_params({"other": torch.zeros(4, 8, device="cuda")})

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[], recv_ops=[_make_transfer_op("weight", 0, False, s, s, task_id=0)]
        )

        service = MockCopyService()
        _run(plan, None, dst_module, service)
