# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch

from megatron.core.models.common.utils import PostProcessNode
from megatron.core.pipeline_parallel.utils import ScheduleNode, StructuredScheduleOutput

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="ScheduleNode requires CUDA")

def _postprocess():
    node = object.__new__(PostProcessNode)
    node.chunk_state = SimpleNamespace(output_processor=lambda x: x)
    return node


def test_flat_namedtuple_keeps_positional_loss_arguments():
    postprocess = _postprocess()
    pair = namedtuple("Pair", ["log_probs", "entropy"])
    values = pair(torch.tensor(2.0, device="cuda"), torch.tensor(3.0, device="cuda"))
    prepared = postprocess.prepare_output_for_loss(values)
    loss = ScheduleNode(
        lambda log_probs, entropy: log_probs + 2 * entropy,
        torch.cuda.current_stream(),
        torch.cuda.Event(),
    )
    torch.testing.assert_close(loss.forward(prepared), torch.tensor(8.0, device="cuda"))


@pytest.mark.parametrize("unused_leaf", [False, True])
def test_structured_output_matches_eager_gradients(unused_leaf):
    postprocess = _postprocess()

    def processor(x):
        return {
            "log_probs": x.square(),
            "aux": [x * 3, x.sin() if unused_leaf else None],
            "metadata": ("logits", x.detach().sum()),
        }

    def loss_fn(value):
        assert value["metadata"][0] == "logits"
        assert not value["metadata"][1].requires_grad
        return (value["log_probs"] + 0.25 * value["aux"][0]).sum()

    x = torch.tensor([1.25, -0.75], device="cuda", requires_grad=True)
    expected = loss_fn(processor(x))
    (expected_grad,) = torch.autograd.grad(expected, x)
    stream, event = torch.cuda.current_stream(), torch.cuda.Event()
    node = ScheduleNode(
        lambda value: postprocess.prepare_output_for_loss(processor(value)),
        stream,
        event,
    )
    packed = node.forward(x)
    assert isinstance(packed, StructuredScheduleOutput)
    loss_node = ScheduleNode(packed.unpack_fn(loss_fn), stream, event, free_input=True)
    actual = loss_node.forward(packed.tensors)
    actual.backward()
    actual_grad = node.backward(loss_node.get_grad())
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert node._structured_outputs is None
