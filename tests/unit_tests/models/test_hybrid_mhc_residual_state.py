# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compare a mixed block of Hybrid mHC wrappers with the direct owner schedule."""

import copy
from collections.abc import Callable, Iterator
from functools import partial
from typing import NamedTuple

import pytest
import torch
from torch import Tensor, nn

from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.fusions.fused_mhc_kernels import is_triton_available
from megatron.core.models.hybrid.layers.hybrid_hyper_connection import HyperConnectionHybridLayer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_layer import MambaLayer, MambaLayerSubmodules
from megatron.core.tensor_parallel.random import (
    CheckpointWithoutOutputManager,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.hyper_connection import HyperConnectionResidualConnection
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.test_utilities import Utils


class _SplitLayer(TransformerLayer):
    """A split attention or MLP branch with a separate trainable bias."""

    def __init__(self, config: TransformerConfig, *, attention: bool) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.layer_number = 1 if attention else 3
        self.hidden_dropout = config.hidden_dropout
        projection = nn.Linear(config.hidden_size, config.hidden_size, dtype=config.params_dtype)
        self.self_attention = projection if attention else IdentityOp()
        self.mlp = IdentityOp() if attention else projection
        self.cross_attention = IdentityOp()
        self.recompute_pre_mlp_layernorm = self.mhc_checkpoint_pre_mlp_layernorm = False
        self.mlp_norm_manager = None

    def _forward_self_attention_output_with_bias(
        self, hidden_states: Tensor, **_kwargs: object
    ) -> tuple[tuple[Tensor, Tensor], None, Tensor]:
        value = nn.functional.linear(hidden_states, self.self_attention.weight)
        return (value, self.self_attention.bias), None, hidden_states

    def _group_offload_output_with_bias(
        self, output_with_bias: tuple[Tensor, Tensor], *_args: object, **_kwargs: object
    ) -> tuple[Tensor, Tensor]:
        return output_with_bias

    def _forward_mlp_output_with_bias(
        self, hidden_states: Tensor, **_kwargs: object
    ) -> tuple[tuple[Tensor, Tensor], Tensor]:
        value = nn.functional.linear(hidden_states, self.mlp.weight)
        return (value, self.mlp.bias), hidden_states


class _LinearMixer(nn.Linear):
    def __init__(self, config: TransformerConfig, d_model: int, **_kwargs: object) -> None:
        super().__init__(d_model, d_model, dtype=config.params_dtype)

    def forward(self, value: Tensor, **_kwargs: object) -> tuple[Tensor, None]:
        return super().forward(value), None


def _block(backend: str) -> nn.ModuleList:
    dtype = torch.bfloat16 if backend == "triton" else torch.float32
    config = TransformerConfig(
        num_layers=3,
        hidden_size=16,
        num_attention_heads=2,
        use_cpu_initialization=True,
        params_dtype=dtype,
        bf16=dtype == torch.bfloat16,
        hidden_dropout=0.25,
        bias_dropout_fusion=False,
        enable_mhc_connections=True,
        mhc_num_residual_streams=4,
        mhc_sinkhorn_iterations=3,
        use_fused_mhc=backend == "triton",
        mhc_fused_backend="triton" if backend == "triton" else "auto",
    )
    mamba = MambaLayer(
        config=config,
        submodules=MambaLayerSubmodules(mixer=_LinearMixer, mamba_bda=get_bias_dropout_add),
        layer_number=2,
        pg_collection=ProcessGroupCollection(tp=None),
    )
    inners = (_SplitLayer(config, attention=True), mamba, _SplitLayer(config, attention=False))
    return nn.ModuleList(HyperConnectionHybridLayer(config, inner) for inner in inners).cuda()


def _direct_owner_step(
    wrapper: HyperConnectionHybridLayer,
    hidden: Tensor,
    manager: CheckpointWithoutOutputManager | None,
    last: bool,
) -> Tensor:
    """The wrapper's pre-adapter arithmetic for the three branches in this block."""
    owner = wrapper.hyper_connection
    branch, h_res, h_post, residual = owner(
        hidden, mhc_recompute_manager=manager, return_residual=True
    )
    inner = wrapper.inner_layer
    if isinstance(inner, MambaLayer):
        update = (inner(branch) - branch, None)
        dropout = 0.0  # The complete layer already applied its local BDA.
    else:
        projection = (
            inner.mlp if isinstance(inner.self_attention, IdentityOp) else inner.self_attention
        )
        update = (nn.functional.linear(branch, projection.weight), projection.bias)
        dropout = inner.hidden_dropout
    return owner.fused_h_res_h_post_bda(
        h_res,
        residual,
        h_post,
        update,
        dropout_prob=dropout,
        training=wrapper.training,
        fused=False,
        manager=None if last else manager,
    )


def _wrapper_step(
    wrapper: HyperConnectionHybridLayer,
    hidden: Tensor,
    manager: CheckpointWithoutOutputManager | None,
    last: bool,
) -> Tensor:
    """Set the shared manager's block-end flag, as HybridStack does, then call the wrapper."""
    if manager is not None:
        manager.is_last_layer_in_recompute_block = last
    output, _ = wrapper(hidden, attention_mask=None, mhc_recompute_manager=manager)
    return output


def _negate_owner_residual(
    _owner: nn.Module, _inputs: tuple, outputs: tuple[Tensor, ...]
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # A value-changing owner hook makes accidentally using the raw input observable.
    assert len(outputs) == 4, "the wrapper read must request the owner-selected residual"
    branch, h_res, h_post, residual = outputs
    return branch, h_res, h_post, -residual


def _record_adapter_call(
    calls: list[str], adapter: HyperConnectionResidualConnection, _inputs: tuple, _output: object
) -> None:
    calls.append(adapter.operation)


class _BlockResult(NamedTuple):
    output: Tensor
    input_grad: Tensor
    param_grads: dict[str, Tensor]
    forward_rng: Tensor


_LayerStep = Callable[
    [HyperConnectionHybridLayer, Tensor, CheckpointWithoutOutputManager | None, bool], Tensor
]


def _run_block(
    layers: nn.ModuleList, sample: Tensor, *, replay: bool, step: _LayerStep
) -> _BlockResult:
    model_parallel_cuda_manual_seed(123)
    manager = CheckpointWithoutOutputManager() if replay else None
    value = sample.detach().clone().requires_grad_()
    hidden = value
    outputs = []
    for index, layer in enumerate(layers):
        last = index == len(layers) - 1
        hidden = step(layer, hidden, manager, last)
        outputs.append(hidden)
    forward_rng = torch.cuda.get_rng_state()
    if manager is not None:
        reads, nonterminal_writes = len(layers), len(layers) - 1
        registered = len(manager.checkpoints)
        assert (
            registered == reads + nonterminal_writes
        ), f"expected {reads} reads and {nonterminal_writes} nonterminal writes, got {registered}"
        manager.discard_all_outputs_and_register_unified_recompute(hidden)
        for index, intermediate in enumerate(outputs[:-1]):
            size = intermediate.untyped_storage().nbytes()
            assert size == 0, f"layer {index + 1} retained {size} bytes after discard"
        assert hidden.untyped_storage().nbytes() > 0, "the final write must stay live for backward"

    hidden.float().square().sum().backward()
    assert value.grad is not None, "missing gradient for the block input"
    grads = {}
    for name, parameter in layers.named_parameters():
        assert parameter.grad is not None, f"missing gradient for {name}"
        grads[name] = parameter.grad
    return _BlockResult(hidden.detach(), value.grad, grads, forward_rng)


@pytest.fixture
def model_parallel() -> Iterator[None]:
    Utils.initialize_model_parallel(1, 1)
    yield
    Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Uses CUDA RNG and output-discard replay")
@pytest.mark.usefixtures("model_parallel")
@pytest.mark.parametrize(
    "backend,replay,training",
    [
        pytest.param("native", False, True, id="native-train"),
        pytest.param("native", False, False, id="native-eval"),
        pytest.param("native", True, True, id="native-replay"),
        # Check the BF16 branch input and replay Triton aggregation and the Mamba h_post_bda write.
        pytest.param("triton", True, True, id="triton-bf16-replay"),
    ],
)
@torch.compiler.set_stance("force_eager")
def test_wrapper_matches_direct_owner(backend: str, replay: bool, training: bool) -> None:
    if backend == "triton" and not is_triton_available():
        pytest.skip("Triton mHC kernels unavailable")
    block = _block(backend).train(training)
    reference = copy.deepcopy(block)
    for layer in (*reference, *block):
        layer.hyper_connection.register_forward_hook(_negate_owner_residual)
    # Hooks catch wrappers that bypass either adapter's module call.
    adapter_calls = []
    for layer in block:
        for adapter in (layer.residual_read, layer.residual_write):
            adapter.register_forward_hook(partial(_record_adapter_call, adapter_calls))
    config = block[0].config
    sample = torch.randn(
        4,
        2,
        config.hidden_size * config.mhc_num_residual_streams,
        dtype=config.params_dtype,
        device="cuda",
    )
    # Eager and replay can accumulate gradients differently, so both runs use the same schedule.
    expected = _run_block(reference, sample, replay=replay, step=_direct_owner_step)
    actual = _run_block(block, sample, replay=replay, step=_wrapper_step)
    expected_calls = ["read", "write"] * len(block)
    assert adapter_calls == expected_calls, f"unexpected adapter calls {adapter_calls}"
    torch.testing.assert_close(actual._asdict(), expected._asdict(), rtol=0, atol=0)
