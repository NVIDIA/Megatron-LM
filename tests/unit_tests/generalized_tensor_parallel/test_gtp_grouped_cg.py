# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression coverage for grouped-expert CUDA graphs and asynchronous gather completion."""

import pytest
import torch
import torch.nn.functional as F
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import MXFP8BlockScaling
from transformer_engine.pytorch import fp8_autocast

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp
from megatron.core import parallel_state as ps
from megatron.core.enums import Fp8Recipe
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TERowParallelGroupedLinear,
)
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import gtp_placements
from megatron.core.tensor_parallel.gtp_api import (
    gtp_native_fp8_load_context,
    is_gtp_empty_local_shard,
    register_gtp_symm_pool,
    wrap_module_params_gtp,
)
from megatron.core.tensor_parallel.gtp_symmetric_memory import (
    deregister_and_clear_gtp_symm_pools,
    symmetric_wgrad_pool,
)
from megatron.core.tensor_parallel.random import (
    initialize_rng_tracker,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.cuda_graphs import (
    CudaGraphManager,
    create_cudagraphs,
    delete_cuda_graphs,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules, TEGroupedMLP
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _make_gtp_linear,
    _requires_mxfp8,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)
from tests.unit_tests.test_utilities import (
    require_canonical_grouped_glu,
    te_reads_legacy_grouped_env,
)


@pytest.fixture
def expert_group():
    """Isolate each model's process groups and communication streams."""
    if torch.distributed.get_world_size() != 4:
        pytest.skip("requires torchrun --nproc-per-node=4")
    torch.cuda.synchronize()
    # Full graphs must not join uncaptured streams from earlier test models.
    gtp._AG_STREAMS.clear()
    gtp._RS_STREAMS.clear()
    ps.destroy_model_parallel()
    ps.initialize_model_parallel(gtp_remat_size=4, expert_gtp_remat_size=4)
    initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
    model_parallel_cuda_manual_seed(123)
    try:
        yield ps.get_expert_gtp_weight_remat_group()
    finally:
        torch.cuda.synchronize()
        gtp._AG_STREAMS.clear()
        gtp._RS_STREAMS.clear()
        ps.destroy_model_parallel()
        ps.initialize_model_parallel()


def _whole_matrix_model(group, *, mxfp8: bool, recipe=None, num_experts: int = 8):
    if not mxfp8:
        tokens_per_expert = 8
        total_tokens = num_experts * tokens_per_expert

        class WholeMatrixBF16Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = torch.nn.Module()
                self.mlp.experts = torch.nn.Module()
                for name, output in (("linear_fc1", 256), ("linear_fc2", 128)):
                    op = te.ops.GroupedLinear(
                        num_experts, 128, output, bias=False, device="cuda", dtype=torch.bfloat16
                    )
                    op.gtp_remat_size = group.size()
                    wrap_module_params_gtp(
                        op,
                        [f"weight{i}" for i in range(num_experts)],
                        group,
                        is_grouped=True,
                        replica_group=ps.get_expert_data_parallel_group(),
                    )
                    gtp_placements.WholeMatrixPlacement().initialize_module(op)
                    setattr(self.mlp.experts, name, op)
                self.splits = torch.tensor(
                    [tokens_per_expert] * num_experts, device="cuda", dtype=torch.int64
                )

            def forward(self, x):
                gate, value = self.mlp.experts.linear_fc1(x, self.splits).chunk(2, dim=-1)
                return x + self.mlp.experts.linear_fc2(F.silu(gate) * value, self.splits)

        return torch.nn.Sequential(*[WholeMatrixBF16Block() for _ in range(4)]).cuda(), total_tokens

    config = TransformerConfig(
        num_layers=4,
        hidden_size=256,
        num_attention_heads=4,
        num_moe_experts=num_experts,
        moe_ffn_hidden_size=256,
        moe_grouped_gemm=True,
        params_dtype=torch.bfloat16,
        bf16=True,
        add_bias_linear=False,
        bias_dropout_fusion=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        gated_linear_unit=True,
        activation_func=F.silu,
        use_transformer_engine_op_fuser=True,
        moe_router_padding_for_quantization=True,
        moe_token_dispatcher_type="alltoall",
        fp8="e4m3",
        fp8_recipe=Fp8Recipe.mxfp8,
        fp8_param=True,
        gtp_weight_remat_size=group.size(),
        expert_gtp_weight_remat_size=group.size(),
        gtp_storage_placement="whole_matrix",
        cuda_graph_impl="full_iteration",
        gradient_accumulation_fusion=True,
    )

    tokens_per_expert = 256
    total_tokens = num_experts * tokens_per_expert

    class WholeMatrixBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.experts = TEGroupedMLP(
                num_experts,
                config,
                GroupedMLPSubmodules(TEColumnParallelGroupedLinear, TERowParallelGroupedLinear),
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
            self.splits = torch.tensor(
                [tokens_per_expert] * num_experts, device="cuda", dtype=torch.int64
            )
            self.probs = torch.ones(total_tokens, device="cuda", dtype=torch.float32)

        def forward(self, x):
            output, _ = self.mlp.experts(x, self.splits, self.probs)
            return x + output

    with te.quantized_model_init(
        enabled=True, recipe=recipe, preserve_high_precision_init_val=True
    ):
        model = torch.nn.Sequential(*[WholeMatrixBlock() for _ in range(4)]).cuda()
    return model, total_tokens


@pytest.mark.parametrize(
    "mxfp8, symm_rs, fp32_accum",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
    ],
    ids=["bf16", "native-mxfp8", "native-mxfp8-symm-rs", "native-mxfp8-fp32-accum"],
)
def test_whole_matrix_full_iteration_replay(expert_group, monkeypatch, mxfp8, symm_rs, fp32_accum):
    """Whole-matrix routed experts match eager across FullCudaGraphWrapper replays."""
    if mxfp8:
        _requires_mxfp8()
        if te_reads_legacy_grouped_env():
            monkeypatch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "0")
    monkeypatch.setattr(gtp.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", fp32_accum)
    monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
    if symm_rs:
        register_gtp_symm_pool(expert_group, collectives=("rs",))

    recipe = MXFP8BlockScaling() if mxfp8 else None
    model, total_tokens = _whole_matrix_model(expert_group, mxfp8=mxfp8, recipe=recipe)
    gtp.classify_gtp_remat_chains(model, cuda_graph_impl="full_iteration")

    params = list(model.parameters())
    owned_params = [p for p in params if not is_gtp_empty_local_shard(p)]
    empty_params = [p for p in params if is_gtp_empty_local_shard(p)]
    assert len(owned_params) == 4 * 2 * (8 // expert_group.size())
    assert len(empty_params) == len(params) - len(owned_params)
    assert all(p.numel() == 0 for p in empty_params)
    if mxfp8:
        assert all(getattr(p, "_gtp_native_fp8", False) for p in owned_params)

    masters = [
        torch.nn.Parameter(
            (gtp.dequantize_gtp_native_fp8(p) if mxfp8 else p.detach()).float().clone()
        )
        for p in owned_params
    ]
    initial = [m.detach().clone() for m in masters]
    hidden_size = 256 if mxfp8 else 128
    x = torch.randn(
        total_tokens, hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    inputs = [torch.randn_like(x) for _ in range(6)]
    grad_dtype = torch.float32 if fp32_accum else torch.bfloat16

    def sync_params():
        with gtp_native_fp8_load_context(model):
            _copy_weights(owned_params, [m.to(torch.bfloat16) for m in masters])

    def run_step():
        x.grad = None
        for p in params:
            p.main_grad.zero_()
            p.grad = None
            p.grad_added_to_main_grad = False
        with fp8_autocast(enabled=recipe is not None, fp8_recipe=recipe):
            y = model(x)
        saved_y = y.detach().clone()
        (y.float().square().mean() * (100 if recipe else 1)).backward()
        gtp.wait_for_gtp_grad_reduction_on_current_stream()
        return saved_y

    def trajectory(run, expected=None):
        optimizer = torch.optim.Adam(masters, lr=1e-3)
        snapshots = []
        for i, value in enumerate(inputs):
            _copy_weights([x], [value])
            actual = _snapshot(run(), x, owned_params)
            assert all(p.main_grad.numel() == 0 for p in empty_params)
            if expected is not None:
                _assert_snapshot(actual, expected[i])
            snapshots.append(actual)
            for p, m in zip(owned_params, masters):
                m.grad = p.main_grad.float() / expert_group.size()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sync_params()
        return snapshots

    def forward_backward_func(**_):
        return [{"loss": run_step()}]

    wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=2)
    wrapper.reset_cuda_graph()
    wrapper_kwargs = dict(
        model=[model],
        data_iterator=None,
        num_microbatches=1,
        seq_length=1,
        forward_only=False,
    )

    try:
        for p in params:
            p.main_grad = torch.zeros(p.shape, device=p.device, dtype=grad_dtype)
            p.register_grad_accum_hook(p.expand_as(p).grad_fn.next_functions[0][0], lambda: None)
        _input_grad_node = x.expand_as(x).grad_fn.next_functions[0][0]

        sync_params()
        for _ in range(3):
            run_step()
        expected = trajectory(run_step)
        assert any(not torch.equal(m, value) for m, value in zip(masters, initial))

        _copy_weights(masters, initial)
        sync_params()
        _allow_retained_grad_nodes()
        # Two warmup iterations populate GTPWeightCache and symmetric_wgrad_pool, third captures.
        for _ in range(3):
            _copy_weights([x], [inputs[0]])
            wrapper(**wrapper_kwargs)
        assert FullCudaGraphWrapper.cuda_graph["training"] is not None

        _copy_weights(masters, initial)
        sync_params()
        trajectory(lambda: wrapper(**wrapper_kwargs)[0]["loss"], expected)

        # Resetting the graph must clear captured symmetric reuse events so eager resumes cleanly.
        wrapper.reset_cuda_graph()
        _copy_weights(masters, initial)
        sync_params()
        _copy_weights([x], [inputs[0]])
        eager_after_reset = _snapshot(run_step(), x, owned_params)
        _assert_snapshot(eager_after_reset, expected[0])
        if symm_rs:
            assert any(symmetric_wgrad_pool._free.values())
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()
        if symm_rs:
            deregister_and_clear_gtp_symm_pools()


class _Block(torch.nn.Module):
    def __init__(self, group):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.experts = torch.nn.Module()
        for name, output in (("linear_fc1", 256), ("linear_fc2", 128)):
            op = te.ops.GroupedLinear(
                2, 128, output, bias=False, device="cuda", dtype=torch.bfloat16
            )
            op.gtp_remat_size = group.size()
            wrap_module_params_gtp(op, ["weight0", "weight1"], group, is_grouped=True)
            setattr(self.mlp.experts, name, op)
        # Immutable routing metadata, not a mutable model buffer. The runner restores
        # model buffers between warmup and capture; doing so would bump a saved tensor's version.
        self.splits = torch.tensor([32, 32], device="cuda", dtype=torch.int64)

    def forward(self, x):
        gate, value = self.mlp.experts.linear_fc1(x, self.splits).chunk(2, dim=-1)
        return x + self.mlp.experts.linear_fc2(F.silu(gate) * value, self.splits)


def _initialize_grads(model):
    params = list(model.parameters())
    for p in params:
        p.main_grad = torch.zeros(p.shape, device=p.device, dtype=torch.bfloat16)
        # Retain AccumulateGrad and mirror DDP readiness hooks for local graph replay.
        p.register_grad_accum_hook(p.expand_as(p).grad_fn.next_functions[0][0], lambda: None)
    return params


def _allow_retained_grad_nodes():
    if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
        torch.autograd.graph.set_override_stale_capture_stream(True)


@torch.no_grad()
def _copy_weights(params, values):
    for p, value in zip(params, values):
        p.copy_(value)


def _step(model, x, recipe=None):
    x.grad = None
    for p in model.parameters():
        p.main_grad.zero_()
        p.grad = None
        p.grad_added_to_main_grad = False
    with fp8_autocast(enabled=recipe is not None, fp8_recipe=recipe):
        y = model(x)
    # Local backward graphs can reuse forward output storage.
    saved_y = y.detach().clone()
    (y.float().square().mean() * (100 if recipe else 1)).backward()
    gtp.wait_for_gtp_grad_reduction_on_current_stream()
    return saved_y


def _snapshot(y, x, params):
    torch.cuda.synchronize()
    return y.clone(), x.grad.clone(), [p.main_grad.clone() for p in params]


def _assert_snapshot(actual, expected):
    y, dx, grads = actual
    ref_y, ref_dx, ref_grads = expected
    torch.testing.assert_close(y, ref_y, rtol=0.01, atol=0.01)
    for grad, ref in zip([dx, *grads], [ref_dx, *ref_grads]):
        torch.testing.assert_close(grad, ref, rtol=0.02, atol=2e-5)


def _native_model(group, recipe):
    config = TransformerConfig(
        num_layers=4,
        hidden_size=256,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_ffn_hidden_size=256,
        moe_grouped_gemm=True,
        params_dtype=torch.bfloat16,
        bf16=True,
        add_bias_linear=False,
        bias_dropout_fusion=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        # Upstream prohibits interleaved GLU with GTP. Use the supported,
        # noninterleaved op-fuser path; this does not require a fused MLP kernel.
        gated_linear_unit=True,
        activation_func=F.silu,
        use_transformer_engine_op_fuser=True,
        moe_router_padding_for_quantization=True,
        moe_token_dispatcher_type="alltoall",
        fp8='e4m3',
        fp8_recipe=Fp8Recipe.mxfp8,
        fp8_param=True,
        gtp_weight_remat_size=group.size(),
        expert_gtp_weight_remat_size=group.size(),
        gradient_accumulation_fusion=True,
    )

    class FusedBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.experts = TEGroupedMLP(
                2,
                config,
                GroupedMLPSubmodules(TEColumnParallelGroupedLinear, TERowParallelGroupedLinear),
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
            self.splits = torch.tensor([256, 256], device='cuda', dtype=torch.int64)
            self.probs = torch.ones(512, device='cuda', dtype=torch.float32)

        def forward(self, x):
            output, _ = self.mlp.experts(x, self.splits, self.probs)
            return x + output

    with te.quantized_model_init(enabled=True, recipe=recipe):
        model = torch.nn.Sequential(*[FusedBlock() for _ in range(4)]).cuda()
    return model


@pytest.mark.parametrize("registered", [False, True], ids=["default-chains", "registered-chains"])
@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16", "native-mxfp8"])
def test_grouped_full_iteration_replay(expert_group, monkeypatch, mxfp8, registered):
    _check_grouped_full_iteration_replay(expert_group, monkeypatch, mxfp8, registered)


@pytest.mark.internal
@pytest.mark.launch_on_gb200
def test_canonical_grouped_full_iteration_replay(expert_group, monkeypatch):
    """Native MXFP8 GTP4: fused cuDNN canonical MLPs survive six graph/Adam replays."""
    require_canonical_grouped_glu("mxfp8")
    _check_grouped_full_iteration_replay(
        expert_group, monkeypatch, mxfp8=True, registered=True, fused_canonical=True
    )


def _check_grouped_full_iteration_replay(
    expert_group, monkeypatch, mxfp8, registered, *, fused_canonical=False
):
    if mxfp8:
        _requires_mxfp8()
        if te_reads_legacy_grouped_env():
            monkeypatch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "1" if fused_canonical else "0")
    recipe = MXFP8BlockScaling() if mxfp8 else None
    model = (
        _native_model(expert_group, recipe)
        if mxfp8
        else torch.nn.Sequential(*[_Block(expert_group) for _ in range(4)]).cuda()
    )
    if registered:
        for role in ("linear_fc1", "linear_fc2"):
            gtp.register_prefetch_chain(role, [getattr(b.mlp.experts, role).weight0 for b in model])
    gtp.classify_gtp_remat_chains(model, cuda_graph_impl="full_iteration")
    assert all(hasattr(p, "_gtp_prefetch_chain_name") for p in model.parameters())
    params = list(model.parameters())
    assert len(params) == 16
    if mxfp8:
        assert all(getattr(p, "_gtp_native_fp8", False) for p in params)
    masters = [
        torch.nn.Parameter(
            (gtp.dequantize_gtp_native_fp8(p) if mxfp8 else p.detach()).float().clone()
        )
        for p in params
    ]
    initial = [m.detach().clone() for m in masters]
    shape = (512, 256) if mxfp8 else (64, 128)
    x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    inputs = [torch.randn_like(x) for _ in range(6)]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def sync_params():
        with gtp_native_fp8_load_context(model):
            _copy_weights(params, [m.to(torch.bfloat16) for m in masters])

    def trajectory(run, expected=None):
        optimizer = torch.optim.Adam(masters, lr=1e-3)
        snapshots = []
        for i, value in enumerate(inputs):
            _copy_weights([x], [value])
            actual = _snapshot(run(), x, params)
            if expected is not None:
                _assert_snapshot(actual, expected[i])
            snapshots.append(actual)
            for p, m in zip(params, masters):
                m.grad = p.main_grad.float() / expert_group.size()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sync_params()
        return snapshots

    with torch.cuda.stream(stream):
        # Fused wgrad returns None, so warmup may not move retained AccumulateGrad
        # nodes off their creation stream. Create and retain them on the capture stream.
        _initialize_grads(model)
        input_grad_node = x.expand_as(x).grad_fn.next_functions[0][0]
        sync_params()
        for _ in range(3):
            _step(model, x, recipe)
        # Four blocks exercise alternating buffers and same-role links in both directions.
        roles = [
            [getattr(b.mlp.experts, role).weight0 for b in model]
            for role in ("linear_fc1", "linear_fc2")
        ]
        assert roles[0][0].chain_id != roles[1][0].chain_id
        for leaders in roles:
            assert all(
                gtp._chain_is_grouped(p.chain_id) and gtp._chain_is_graphed(p.chain_id)
                for p in leaders
            )
            for previous, current in zip(leaders, leaders[1:]):
                assert previous.next_w is current and current.prev_w is previous
        if mxfp8:
            assert all(
                b.mlp.experts._with_fused_impl and b.mlp.experts._fused_ops is not None
                for b in model
            )
        if fused_canonical:
            from transformer_engine.pytorch.ops.fused.grouped_mlp import GroupedMLP_CuTeGEMMGLU

            for block in model:
                (ops,) = block.mlp.experts._fused_ops
                forward_ops = ops._module_groups[0]._forward_ops
                assert len(forward_ops) == 1
                assert isinstance(forward_ops[0][0], GroupedMLP_CuTeGEMMGLU)
                assert forward_ops[0][0]._gate_then_up
        expected = trajectory(lambda: _step(model, x, recipe))
        assert any(not torch.equal(m, value) for m, value in zip(masters, initial))
        _copy_weights(masters, initial)
        sync_params()
        _allow_retained_grad_nodes()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                captured_y = _step(model, x, recipe)

            def replay():
                graph.replay()
                return captured_y

            trajectory(replay, expected)
        finally:
            graph.reset()
            torch.cuda.synchronize()


@pytest.mark.parametrize("registered", [False, True], ids=["default-chains", "registered-chains"])
def test_grouped_local_graph_replay(expert_group, registered):
    group = expert_group
    config = TransformerConfig(
        num_layers=4,
        hidden_size=128,
        num_attention_heads=4,
        params_dtype=torch.bfloat16,
        gtp_weight_remat_size=group.size(),
        num_moe_experts=2,
        moe_expert_capacity_factor=1.0,
        moe_pad_expert_input_to_capacity=True,
        moe_token_dispatcher_type="alltoall",
        cuda_graph_impl="local",
        cuda_graph_modules=["moe"],
        cuda_graph_warmup_steps=2,
    )

    class LocalBlock(MegatronModule):
        def __init__(self, index):
            super().__init__(config)
            self.unit = _Block(group)
            self.layer_number = index + 1
            self.is_first_layer = index == 0
            self.is_last_layer = index == 3

        def compute(self, hidden_states):
            return self.unit(hidden_states)

        def forward(self, hidden_states):
            return self.compute(hidden_states=hidden_states)

    model = torch.nn.Sequential(*[LocalBlock(i) for i in range(4)]).cuda()
    if registered:
        for role in ("linear_fc1", "linear_fc2"):
            gtp.register_prefetch_chain(
                role, [getattr(b.unit.mlp.experts, role).weight0 for b in model]
            )
    gtp.classify_gtp_remat_chains(model, cuda_graph_modules=["moe"], cuda_graph_impl="local")
    params = _initialize_grads(model)
    inputs = [torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) for _ in range(6)]
    initial = [p.detach().clone() for p in params]

    def step(x):
        x = x.detach().clone().requires_grad_()
        return _snapshot(_step(model, x), x, params)

    def update():
        with torch.no_grad():
            for p in params:
                p.sub_(0.01 / group.size() * p.main_grad)

    reference = []
    for x in inputs:
        reference.append(step(x))
        update()
    _copy_weights(params, initial)
    for block in model:
        block.manager = CudaGraphManager(config, base_module=block, function_name="compute")
    step(inputs[0])  # Record the cross-block call order without updating weights.
    _allow_retained_grad_nodes()
    create_cudagraphs()
    try:
        for x, expected in zip(inputs, reference):
            _assert_snapshot(step(x), expected)
            update()
        runners = [block.manager.cudagraph_runners[0] for block in model]
        assert any(runner._gtp_wgrad_ring_slots for runner in runners)
        # Cross-graph RS can finalize a block in its predecessor's backward graph.
        finalized = [
            id(p) for r in runners for _, weights in r._gtp_finalize_hook_plan for p in weights
        ]
        assert sorted(finalized) == sorted(map(id, params))
    finally:
        torch.cuda.synchronize()
        for block in model:
            for runner in block.manager.cudagraph_runners:
                for graph in (runner.fwd_graph, runner.bwd_graph):
                    if graph is not None:
                        graph.reset()
        delete_cuda_graphs()


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
@pytest.mark.parametrize("recompute", [False, True])
def test_consumer_does_not_wait_for_later_gather(expert_group, captured, grouped, recompute):
    group = expert_group
    model = _Block(group) if grouped else _make_gtp_linear(128, 128, group)
    gtp.set_cuda_graph_modules([], cuda_graph_impl="full_iteration" if captured else "none")
    gtp.classify_gtp_chains(torch.nn.Sequential(model))
    param = model.mlp.experts.linear_fc2.weight0 if grouped else model.weight
    event = param._recompute_ag_event if recompute else param.ag_event
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    ready = torch.cuda.Event(enable_timing=True, external=True)
    tail = torch.cuda.Event(enable_timing=True, external=True)
    ag_stream = gtp.get_ag_stream(param.chain_id, group)

    def run():
        _, handle = param._all_gather_weight(async_op=True, fwd=True, recompute=recompute)
        if recompute:
            param._recompute_prefetch_handle = handle
        else:
            param._prefetch_handle = handle
        with torch.cuda.stream(ag_stream):
            # Stand in for unrelated work queued after this gather on the AG stream.
            torch.cuda._sleep(100_000_000)
            tail.record()
        if recompute:
            param._wait_recompute_param_gather()
        else:
            param._wait_param_gather()
        event.wait()
        ready.record()
        torch.cuda.current_stream().wait_stream(ag_stream)

    with torch.cuda.stream(stream):
        param._all_gather_weight(async_op=False, fwd=True, recompute=recompute)
    torch.cuda.synchronize()
    if captured:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        graph.replay()
    else:
        with torch.cuda.stream(stream):
            run()
    torch.cuda.synchronize()
    # CUDA timestamps compare device dependencies, not Python launch timings. The
    # consumer must become ready before the unrelated tail, in eager AND replay.
    assert ready.elapsed_time(tail) > 1.0, "consumer incorrectly depends on later AG-stream work"
    if captured:
        graph.reset()


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
def test_sync_fallback_records_completion(expert_group, monkeypatch, recompute, grouped):
    group = expert_group
    if grouped:
        op = te.ops.GroupedLinear(1, 128, 128, bias=False, device="cuda", dtype=torch.bfloat16)
        op.gtp_remat_size = group.size()
        wrap_module_params_gtp(op, ["weight0"], group, is_grouped=True)
        param = op.weight0
        param.chain_id = "GTP_remat_grouped_fc1_ungraphed"
    else:
        op = _make_gtp_linear(128, 128, group)
        param = op.weight
    original_gather = gtp_placements.gather_along_first_dim
    calls = []

    ag_stream = gtp.get_ag_stream(param.chain_id, group)

    def direct_dispatch_gather(*args, **kwargs):
        assert kwargs["async_op"] is False
        assert torch.cuda.current_stream() == ag_stream
        result, handle = original_gather(*args, **kwargs)
        assert handle is None
        calls.append(True)
        return result, handle

    monkeypatch.setattr(gtp_placements, "gather_along_first_dim", direct_dispatch_gather)
    result, handle = param._all_gather_weight(async_op=True, fwd=True, recompute=recompute)
    assert calls == [True]  # Dense and single-expert weights use the non-coalesced path.
    assert handle.handle is None
    if recompute:
        param._recompute_prefetch_handle = handle
        param._wait_recompute_param_gather()
        event = param._recompute_ag_event
    else:
        param._prefetch_handle = handle
        param._wait_param_gather()
        event = param.ag_event
    event.wait()
    torch.cuda.synchronize()
    assert event.query()
    assert (result[0] if grouped else result).shape == (128, 128)
