# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import math

import pytest
import torch

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed import param_and_grad_buffer as pgb
from megatron.core.distributed.param_and_grad_buffer import (
    _ParamAndGradBucketGroup,
    validate_local_grad_norms,
)


class _RecordingRerunStateMachine:
    """Records each validate_result call with whether its rejection_func rejects the result."""

    def __init__(self):
        self.calls = []

    def validate_result(self, result, rejection_func, message, tolerance, fatal):
        self.calls.append((result.clone(), bool(rejection_func(result)), message, fatal))

    def is_unexpectedly_large(self, result, threshold, context):
        return result.item() > threshold


class _Bucket:
    def __init__(self, grad_data):
        self.grad_data = grad_data


def _bucket_group(*grads):
    group = object.__new__(_ParamAndGradBucketGroup)
    group.buckets = [_Bucket(grad.clone()) for grad in grads]
    group.local_grad_norms = None
    group.is_first_batch = False
    group.per_param_grad_ready_counts = {}
    return group


@pytest.fixture
def rerun_state_machine(monkeypatch):
    recorder = _RecordingRerunStateMachine()
    monkeypatch.setattr(pgb, "get_rerun_state_machine", lambda: recorder)
    return recorder


def _config(nan=True, large=True):
    return DistributedDataParallelConfig(check_for_nan_in_grad=nan, check_for_large_grads=large)


def test_norms_are_validated_after_the_backward_pass(rerun_state_machine):
    grads = [torch.full((4,), 1.0), torch.full((9,), 4.0), torch.full((16,), 0.5)]
    groups = [_bucket_group(grads[0], grads[1]), _bucket_group(grads[2])]

    for group in groups:
        group.check_grads()
    assert rerun_state_machine.calls == []

    validate_local_grad_norms(groups, _config())

    norms = [grad.norm(p=2).float() for grad in grads]
    nan_call, inf_call, *large_calls = rerun_state_machine.calls
    for call, found in ((nan_call, "NaN"), (inf_call, "Inf")):
        result, rejected, message, fatal = call
        assert result.dim() == 0 and torch.equal(result, max(norms))
        assert not rejected and fatal
        assert message.startswith(f"found {found} in local grad norm")
    assert len(large_calls) == len(grads)
    for i, (result, rejected, message, fatal) in enumerate(large_calls):
        assert torch.equal(result, norms[i])
        assert rejected == (norms[i].item() > 10) and not fatal
        assert message.startswith(f"found unexpected large grads in bucket #{i} ")
    assert all(group.local_grad_norms is None for group in groups)


@pytest.mark.parametrize(
    "bad_values, nan_rejected, inf_rejected",
    [((math.nan,), True, False), ((math.inf,), False, True), ((math.inf, math.nan), True, True)],
)
def test_nan_or_inf_in_any_bucket_is_rejected(
    rerun_state_machine, bad_values, nan_rejected, inf_rejected
):
    grads = [torch.ones(4), torch.ones(4), torch.ones(4)]
    for i, value in enumerate(bad_values):
        grads[len(grads) - 1 - i][1] = value
    groups = [_bucket_group(grads[0]), _bucket_group(grads[1], grads[2])]
    for group in groups:
        group.check_grads()

    validate_local_grad_norms(groups, _config(large=False))

    (_, nan_verdict, _, _), (_, inf_verdict, _, _) = rerun_state_machine.calls
    assert nan_verdict == nan_rejected
    # The largest norm is NaN when any norm is NaN, which also hides an Inf.
    assert inf_verdict == (inf_rejected and not nan_rejected)


def test_only_bucket_groups_that_took_norms_are_validated(rerun_state_machine):
    taken, idle = _bucket_group(torch.ones(4)), _bucket_group(torch.full((4,), math.nan))
    taken.check_grads()

    validate_local_grad_norms([idle, taken], _config(large=False))

    assert [rejected for _, rejected, _, _ in rerun_state_machine.calls] == [False, False]
    validate_local_grad_norms([idle, taken], _config(large=False))
    assert len(rerun_state_machine.calls) == 2


def test_norms_left_unvalidated_raise(rerun_state_machine):
    group = _bucket_group(torch.ones(4))
    group.check_grads()
    with pytest.raises(RuntimeError, match="taken twice"):
        group.check_grads()
    with pytest.raises(RuntimeError, match="never validated"):
        group.reset()

    validate_local_grad_norms([group], _config())
    group.reset()
    assert group.per_param_grad_ready_counts == {} and group.is_last_microbatch
