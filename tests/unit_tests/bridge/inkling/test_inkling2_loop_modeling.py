# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Numerical checks of Mini controllers, query layout and executed-work accounting."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers", minversion="5.24")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from megatron.bridge.models.inkling.inkling2.modeling.loop import (
    Inkling2LoopController,
    Inkling2LoopQueries,
    Inkling2LoopStack,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_controller_matches_native_forward_and_all_gradients(dtype):
    torch.manual_seed(321)
    config = SimpleNamespace(
        hidden_size=16,
        inkling2_loop_gate_rank=4,
        use_cpu_initialization=True,
        params_dtype=dtype,
        perform_initialization=True,
        init_method=lambda value: torch.nn.init.normal_(value, std=0.2),
        layernorm_epsilon=1e-5,
        inkling2_compile_ops=False,
    )
    module = Inkling2LoopController(config)
    native = Inkling2LoopMessageGate(
        Inkling2LoopTextConfig.from_dict(dict(hidden_size=16, loop_gate_rank=4, rms_norm_eps=1e-5))
    )
    native.down_proj.to(dtype)
    pairs = [
        (module.down_weight, native.down_proj.weight),
        (module.gain_weight, native.message_gate_proj.weight),
        (module.forget_weight, native.forget_gate_proj.weight),
    ]
    with torch.no_grad():
        for actual, reference in pairs:
            reference.copy_(actual)
    inputs = [torch.randn(5, 2, 16, requires_grad=True) for _ in range(2)]
    native_inputs = [value.detach().clone().requires_grad_() for value in inputs]
    actual, expected = module(*inputs), native(*native_inputs)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
    coefficient = torch.randn_like(actual)
    (actual * coefficient).sum().backward()
    (expected * coefficient).sum().backward()
    for actual, expected in pairs + list(zip(inputs, native_inputs)):
        torch.testing.assert_close(actual.grad, expected.grad, atol=2e-6, rtol=2e-5)
    assert module.gain_weight.dtype == module.forget_weight.dtype == torch.float32


def test_query_rows_accumulate_into_the_correct_parameters():
    config = SimpleNamespace(
        hidden_size=2,
        inkling2_loop_core_start=2,
        inkling2_loop_core_end=4,
        use_cpu_initialization=True,
    )
    queries = Inkling2LoopQueries(config)
    with torch.no_grad():
        queries.middle_cycle_cross_pass_queries.copy_(torch.arange(8).reshape(4, 2))
        queries.middle_cycle_cross_pass_kv_queries.copy_(torch.arange(8, 16).reshape(4, 2))
    expected = torch.tensor([[4, 5], [12, 13], [14, 15], [6, 7]], dtype=torch.float32)
    torch.testing.assert_close(queries.for_block(3), expected)
    (queries.for_block(3) * torch.tensor([1, 2, 3, 4])[:, None]).sum().backward()
    torch.testing.assert_close(
        queries.middle_cycle_cross_pass_queries.grad,
        torch.tensor([[0, 0], [0, 0], [1, 1], [4, 4]], dtype=torch.float32),
    )
    torch.testing.assert_close(
        queries.middle_cycle_cross_pass_kv_queries.grad,
        torch.tensor([[0, 0], [0, 0], [2, 2], [3, 3]], dtype=torch.float32),
    )


def test_loop_flops_count_visits_and_controllers_without_repeating_the_head():
    class Layer:
        def estimate_flops(self, *, include_backward=False, **kwargs):
            return 30 if include_backward else 10

    config = SimpleNamespace(
        inkling2_loop_core_start=1,
        inkling2_loop_core_end=2,
        inkling2_loop_num_passes=3,
        hidden_size=2,
        inkling2_loop_gate_rank=1,
    )
    stack = SimpleNamespace(config=config, layers=[Layer() for _ in range(6)])
    stats = dict(total_real_tokens_in_batch=1, seqlen_squared_sum_in_batch=1)
    # Five block visits at 20 FLOPs each; eight later-pass controllers at 16 each.
    assert Inkling2LoopStack.estimate_flops(stack, **stats) == 228
    assert Inkling2LoopStack.estimate_flops(stack, **stats, include_backward=True) == 684


def test_loop_rejects_core_record_that_discards_earlier_visits():
    from megatron.bridge.models.inkling.inkling2.modeling.loop import _replay_slice
    from megatron.core.transformer.moe.router_replay import RouterReplayAction

    replay = SimpleNamespace(router_replay_action=RouterReplayAction.RECORD)
    layer = SimpleNamespace(mlp=SimpleNamespace(router=SimpleNamespace(router_replay=replay)))
    with pytest.raises(ValueError, match="external per-visit"):
        _replay_slice(layer, 0)


def test_single_pass_keeps_loop_checkpoint_parameters_frozen():
    config = SimpleNamespace(
        hidden_size=4,
        inkling2_loop_gate_rank=2,
        inkling2_loop_num_passes=1,
        inkling2_loop_core_start=2,
        inkling2_loop_core_end=4,
        use_cpu_initialization=True,
        params_dtype=torch.float32,
        perform_initialization=False,
    )
    for module in (Inkling2LoopController(config), Inkling2LoopQueries(config)):
        assert module.state_dict()
        assert all(not parameter.requires_grad for parameter in module.parameters())
