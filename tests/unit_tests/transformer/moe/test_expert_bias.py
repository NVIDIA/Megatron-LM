# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch
from torch import nn

from megatron.core import parallel_state
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
    finalize_model_grads,
)
from megatron.core.extensions.transformer_engine import (
    HAVE_TE,
    TERowParallelLinear,
    _set_expert_parameter_attributes,
)
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
from megatron.core.tensor_parallel.layers import RowParallelLinear
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize(
    "is_expert,group_size,expected", [(True, 1, False), (False, 1, False), (False, 2, True)]
)
def test_row_parallel_bias_metadata(monkeypatch, is_expert, group_size, expected):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        tensor_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        sequence_parallel=True,
        use_cpu_initialization=True,
        perform_initialization=False,
    )
    monkeypatch.setattr(
        "megatron.core.tensor_parallel.layers.get_pg_size", lambda group: group_size
    )
    layer = RowParallelLinear(
        8,
        8,
        config=config,
        init_method=config.init_method,
        bias=True,
        input_is_parallel=group_size > 1 or is_expert,
        skip_bias_add=True,
        is_expert=is_expert,
    )
    assert layer.sequence_parallel is expected
    assert layer.bias.sequence_parallel is expected


def test_row_parallel_multi_rank_dense_requires_parallel_input(monkeypatch):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        use_cpu_initialization=True,
        perform_initialization=False,
    )
    monkeypatch.setattr("megatron.core.tensor_parallel.layers.get_pg_size", lambda group: 2)
    with pytest.raises(RuntimeError, match="input_is_parallel"):
        RowParallelLinear(
            8,
            8,
            config=config,
            init_method=config.init_method,
            bias=True,
            input_is_parallel=False,
            skip_bias_add=True,
            is_expert=False,
        )


def test_expert_mlp_mixed_precision_bias_preserves_dtype_and_grads():
    from megatron.core.transformer.mlp import MLP, MLPSubmodules

    class _StubFC1(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x):
            return x, None

    class _StubFC2(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.bias = nn.Parameter(torch.linspace(-0.5, 0.5, 8, dtype=torch.bfloat16))

        def forward(self, x):
            return x, self.bias

    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        ffn_hidden_size=8,
        add_bias_linear=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        perform_initialization=False,
    )
    mlp = MLP(
        config,
        MLPSubmodules(linear_fc1=_StubFC1, linear_fc2=_StubFC2),
        is_expert=True,
        ffn_hidden_size=8,
    )
    x = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
    scale = torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float32, requires_grad=True)
    out, out_bias = mlp(x, per_token_scale=scale)
    assert out_bias is None
    assert out.dtype == torch.bfloat16

    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    ref_x = x.detach().clone().requires_grad_(True)
    ref_scale = scale.detach().clone().requires_grad_(True)
    ref_bias = mlp.linear_fc2.bias.detach().clone().requires_grad_(True)
    ref_act = torch.nn.functional.gelu(ref_x) * ref_scale.unsqueeze(-1)
    ref_out = (ref_act.to(torch.bfloat16) + ref_bias.unsqueeze(0) * ref_scale.unsqueeze(-1)).to(
        torch.bfloat16
    )
    ref_out.backward(grad_out)

    torch.testing.assert_close(out, ref_out, atol=0, rtol=0)
    torch.testing.assert_close(mlp.linear_fc2.bias.grad, ref_bias.grad, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(scale.grad, ref_scale.grad, atol=1e-2, rtol=1e-2)


def test_te_expert_parameter_metadata():
    module = nn.Module()
    module.register_parameter("weight0", nn.Parameter(torch.empty(8, 8)))
    module.register_parameter("bias0", nn.Parameter(torch.empty(8)))
    for param in module.parameters():
        param.sequence_parallel = True
    _set_expert_parameter_attributes(module, "row", use_expert_pgs=True)
    for param in module.parameters():
        assert param.sequence_parallel is False


@pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine is required")
@pytest.mark.parametrize("use_cpu_init", [True, False])
def test_te_row_parallel_bias_metadata(use_cpu_init):
    if Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("Requires an even world size >= 2")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=2, expert_model_parallel_size=2, expert_tensor_parallel_size=1
    )
    try:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=4,
            ffn_hidden_size=32,
            num_moe_experts=4,
            tensor_model_parallel_size=2,
            expert_model_parallel_size=2,
            expert_tensor_parallel_size=1,
            sequence_parallel=True,
            add_bias_linear=True,
            use_cpu_initialization=use_cpu_init,
            perform_initialization=False,
        )
        expert = TERowParallelLinear(
            16,
            16,
            config=config,
            init_method=config.init_method,
            bias=True,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=True,
        )
        dense = TERowParallelLinear(
            16,
            16,
            config=config,
            init_method=config.init_method,
            bias=True,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
        )
        assert expert.bias.sequence_parallel is False
        assert dense.bias.sequence_parallel is True
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine is required")
def test_te_grouped_expert_bias_metadata():
    if Utils.world_size < 2 or Utils.world_size % 2:
        pytest.skip("Requires an even world size >= 2")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=2, expert_model_parallel_size=2, expert_tensor_parallel_size=1
    )
    try:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=4,
            ffn_hidden_size=32,
            num_moe_experts=4,
            moe_grouped_gemm=True,
            moe_router_topk=2,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="alltoall",
            tensor_model_parallel_size=2,
            expert_model_parallel_size=2,
            expert_tensor_parallel_size=1,
            sequence_parallel=True,
            add_bias_linear=True,
            perform_initialization=False,
        )
        spec = get_moe_module_spec(use_te=True, num_experts=4, moe_grouped_gemm=True)
        moe = MoELayer(config, get_submodules(spec))
        expert_biases = [p for n, p in moe.experts.named_parameters() if "bias" in n]
        assert expert_biases
        assert all(p.sequence_parallel is False for p in expert_biases)
    finally:
        Utils.destroy_model_parallel()


class _MoEWithDense(MoELayer):
    """Exercise both kinds of row bias in the same DDP gradient finalization."""

    def __init__(self, config):
        spec = get_moe_module_spec(use_te=False, num_experts=4, moe_grouped_gemm=False)
        super().__init__(config, get_submodules(spec))
        self.dense = RowParallelLinear(
            8,
            8,
            config=config,
            init_method=config.init_method,
            bias=True,
            input_is_parallel=True,
            skip_bias_add=False,
            tp_group=self.tp_group,
        )

    def forward(self, tokens, dense_input):
        return super().forward(tokens)[0] + self.dense(dense_input)[0]


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 2), (2, 1), (4, 4), (4, 2)])
def test_expert_bias_gradients(monkeypatch, tp, ep):
    """Compare DDP with an unsharded PyTorch MoE over all ranks' tokens."""
    if Utils.world_size % tp:
        pytest.skip("World size must be divisible by TP")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr("megatron.core.transformer.moe.moe_utils.te_general_gemm", None)
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp, expert_model_parallel_size=ep, expert_tensor_parallel_size=1
    )
    try:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=4,
            ffn_hidden_size=16,
            num_moe_experts=4,
            moe_grouped_gemm=False,
            moe_router_topk=2,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="alltoall",
            tensor_model_parallel_size=tp,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=1,
            sequence_parallel=tp > 1,
            add_bias_linear=True,
            perform_initialization=False,
        )
        layer = _MoEWithDense(config).cuda()
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        dp_rank = parallel_state.get_data_parallel_rank()
        dp = parallel_state.get_data_parallel_world_size()

        # Give all ranks the same full model, including nonzero, distinct biases.
        torch.manual_seed(123)
        router = nn.Linear(8, 4).cuda()
        dense = nn.Linear(8, 8).cuda()
        experts = [
            nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8)).cuda() for _ in range(4)
        ]
        tokens = torch.randn(Utils.world_size * 8, 1, 8, device="cuda")
        grad = torch.randn_like(tokens)
        logits = router(tokens)
        scores, indices = logits.topk(2)
        probs = torch.zeros_like(logits).scatter(-1, indices, scores.softmax(-1))
        reference = dense(tokens) + sum(
            expert(tokens) * probs[..., i : i + 1] for i, expert in enumerate(experts)
        )
        # Megatron DDP scales both dense and expert gradients by the dense DP size.
        reference.backward(grad / dp)

        pairs = [(layer.router, router), (layer.dense, dense)]
        for index, expert in zip(layer.local_expert_indices, layer.experts.local_experts):
            pairs.extend(
                [(expert.linear_fc1, experts[index][0]), (expert.linear_fc2, experts[index][2])]
            )

        def local_shard(param, tensor):
            if param is layer.dense.weight:
                return tensor.chunk(tp, dim=1)[tp_rank]
            return tensor

        expected = {}
        with torch.no_grad():
            for actual, ref in pairs:
                for param, full in [(actual.weight, ref.weight), (actual.bias, ref.bias)]:
                    param.copy_(local_shard(param, full))
                    expected[param] = local_shard(param, full.grad)

        model = DistributedDataParallel(config, DistributedDataParallelConfig(), layer)
        model.zero_grad_buffer()
        # SP shards tokens, whereas the dense row projection takes a hidden-dimension shard.
        local = slice(Utils.rank * 8, (Utils.rank + 1) * 8)
        dense_input = tokens.chunk(dp)[dp_rank].chunk(tp, dim=-1)[tp_rank].contiguous()
        output = model(tokens[local], dense_input)
        output.backward(grad[local])
        finalize_model_grads([model])

        torch.testing.assert_close(output, reference[local], atol=1e-5, rtol=1e-5)
        for name, param in layer.named_parameters():
            torch.testing.assert_close(
                param.main_grad,
                expected[param],
                atol=1e-5,
                rtol=1e-5,
                msg=lambda msg: f"{name}: {msg}",
            )
    finally:
        Utils.destroy_model_parallel()
