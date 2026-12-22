# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DDP readiness supports None gradients without consuming stale GTP gradients."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel
from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip(
        "GTP requires TransformerEngine with distributed-weight support", allow_module_level=True
    )

from megatron.core.tensor_parallel.generalized_tensor_parallelism import GTPShardedParam


def _make_hook(param):
    """Use the real DDP callback with a mock bucket to observe readiness notifications."""
    bucket = Mock()
    ddp = Mock(
        param_to_bucket_group={param: bucket},
        ddp_config=SimpleNamespace(overlap_grad_reduce=True),
        force_all_reduce=False,
    )
    # The hook only holds a weak reference to its owner.
    return DistributedDataParallel._make_backward_post_hook(ddp, param), bucket, ddp


@pytest.mark.parametrize(
    "gtp,already_added,zero_out,grad_value,ready_event,expected",
    [
        (True, True, True, 2, False, 3),
        (True, True, False, 2, False, 3),
        (False, True, True, 2, False, 5),
        (False, True, False, 2, False, 3),
        (False, False, False, 2, False, 5),
        (False, True, False, None, False, 3),
        (False, True, True, None, False, 3),
        (False, False, False, None, False, None),
        (False, False, False, None, True, 3),
        (True, False, False, None, False, 3),
    ],
)
def test_grad_ready_accumulation(
    gtp, already_added, zero_out, grad_value, ready_event, expected
) -> None:
    """DDP accepts completed fused gradients and rejects missing unaccumulated gradients."""
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    param_type = GTPShardedParam if gtp else torch.nn.Parameter
    param = param_type(torch.ones(4, device="cuda"))
    param.main_grad = torch.full_like(param, 3)
    param.grad = None if grad_value is None else torch.full_like(param, grad_value)
    param.is_gtp_weight_remat = gtp
    param.grad_added_to_main_grad = already_added
    param.zero_out_wgrad = zero_out
    if ready_event:
        param._cudagraph_wgrad_ready_event = torch.cuda.Event()
    hook, bucket, _ddp = _make_hook(param)
    if expected is None:
        with pytest.raises(AssertionError, match="param.grad must not be None"):
            hook()
        torch.testing.assert_close(param.main_grad, torch.full_like(param, 3))
        bucket.register_grad_ready.assert_not_called()
        return
    if gtp and grad_value is not None:
        param.register_grad_accum_hook(None, hook)
        assert GTPShardedParam._handle_megatron_grad_accum(param) is None
    else:
        hook()
    torch.testing.assert_close(param.main_grad, torch.full_like(param, expected))
    assert param.grad is None
    bucket.register_grad_ready.assert_called_once_with(param, False)


class _FusedGradient(torch.autograd.Function):
    """Write fused gradients into main_grad and return None to autograd."""

    @staticmethod
    def forward(ctx, weight, scale):
        ctx.weight = weight
        ctx.save_for_backward(scale)
        return weight * scale

    @staticmethod
    def backward(ctx, grad_output):
        (scale,) = ctx.saved_tensors
        ctx.weight.main_grad.add_(grad_output * scale)
        if isinstance(ctx.weight, GTPShardedParam):
            assert GTPShardedParam._handle_megatron_grad_accum(ctx.weight) is None
        else:
            ctx.weight.grad_added_to_main_grad = True
        return None, None


def test_grad_ready_with_none_autograd_gradient() -> None:
    """An AccumulateGrad node hook publishes a fused None gradient once per backward."""
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    param = torch.nn.Parameter(torch.ones(4, device="cuda"))
    param.main_grad = torch.zeros_like(param)
    scale = torch.full_like(param, 2)
    hook, bucket, _ddp = _make_hook(param)
    grad_acc = param.expand_as(param).grad_fn.next_functions[0][0]
    handle = grad_acc.register_hook(hook)
    try:
        for step in range(3):
            param.grad_added_to_main_grad = False
            bucket.reset_mock()
            _FusedGradient.apply(param, scale).sum().backward()
            torch.testing.assert_close(param.main_grad, scale * (step + 1))
            assert param.grad is None
            assert param.grad_added_to_main_grad
            bucket.register_grad_ready.assert_called_once_with(param, False)
    finally:
        handle.remove()


def test_repeated_gtp_capture_with_stale_grad() -> None:
    """Repeated GTP backward clears stale gradients before captured readiness hooks run."""
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        param = GTPShardedParam(torch.ones(1024, device="cuda"))
        param.main_grad = torch.zeros_like(param)
        param.grad_added_to_main_grad = False
        param.zero_out_wgrad = True
        scale = torch.ones_like(param)
        hook, bucket, _ddp = _make_hook(param)
        grad_acc = param.expand_as(param).grad_fn.next_functions[0][0]
        param.register_grad_accum_hook(grad_acc, hook)

        def step():
            param.main_grad.zero_()
            for _ in range(3):
                _FusedGradient.apply(param, scale).sum().backward()

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        stale_grad = torch.full_like(param, 123)
        param.grad = stale_grad
        bucket.reset_mock()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(param.main_grad, scale * 3)
        assert bucket.register_grad_ready.call_count == 3
        del stale_grad
        torch.cuda.empty_cache()
        for index in range(20):
            scale.fill_(index + 1)
            graph.replay()
            torch.testing.assert_close(param.main_grad, scale * 3)
    torch.cuda.current_stream().wait_stream(stream)


def test_gtp_capture_clears_stale_grad() -> None:
    """A captured GTP readiness hook must not add or retain an ordinary stale gradient."""
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    param = GTPShardedParam(torch.ones(1024, device="cuda"))
    param.main_grad = torch.zeros_like(param)
    stale_grad = torch.full_like(param, 2)
    param.grad = stale_grad
    param.is_gtp_weight_remat = True
    param.grad_added_to_main_grad = True
    param.zero_out_wgrad = True
    real_grad = torch.full_like(param, 3)
    hook, bucket, _ddp = _make_hook(param)
    param.register_grad_accum_hook(None, hook)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        param.main_grad.add_(real_grad)
        assert GTPShardedParam._handle_megatron_grad_accum(param) is None
    assert param.grad is None
    graph.replay()
    torch.testing.assert_close(param.main_grad, real_grad)
    del stale_grad
    torch.cuda.empty_cache()
    for _ in range(3):
        param.main_grad.zero_()
        graph.replay()
        torch.testing.assert_close(param.main_grad, real_grad)
    bucket.register_grad_ready.assert_called_once_with(param, False)
