# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MoE router on shared-prefix packs: token weights, weighted statistics and refusals."""

import itertools
import re
from types import SimpleNamespace

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm import mamba_context_parallel
from megatron.core.tensor_parallel import mappings
from megatron.core.transformer import cuda_graphs
from megatron.core.transformer.moe import router as router_module
from megatron.core.transformer.moe.moe_logging import MoEMetricsTracker, destroy_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.shared_prefix.shared_prefix_test_utils import (
    MIXED_GRADS_TOLERANCE,
    MIXED_LOGITS_TOLERANCE,
    MODEL_SPECS,
    NO_MAMBA_GRADS_TOLERANCE,
    NO_MAMBA_LOGITS_TOLERANCE,
    Problem,
    build_batch,
    build_flat_pack,
    build_model,
    build_shared_pack,
    compare_runs,
    cp_partition_rows,
    device,
    model_parallel,
    requires_gathered_call,
    run_pack,
    unit_loss_scales,
)
from tests.unit_tests.test_utilities import Utils

# Segment 0 holds a prompt; segments 1 and 3 continue its first 5 and 3 tokens. Slots are
# multiples of 4 and segment 4 is empty. WEIGHTS counts the segments that read each row.
REAL_LENGTHS = [9, 4, 3, 6, 0]
SLOT_LENGTHS = [12, 4, 4, 8, 4]
SEQ_PREFIX = [-1, 0, -1, 0, -1]
SEQ_PREFIX_LEN = [0, 5, 0, 3, 0]
WEIGHTS = [3, 3, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0] + [1] * 4 + [1, 1, 1, 0] + [1] * 6 + [0] * 6

# The model of the parity test: an attention and an MoE layer, twice.
MODEL = dict(unit="*E", gqa=True, moe=True, mtp=0, gpt=False)
# Relative tolerances per parameter dtype: logits, gradients, loss and router metrics.
TOLERANCES = {
    torch.float32: (NO_MAMBA_LOGITS_TOLERANCE, NO_MAMBA_GRADS_TOLERANCE, 1e-4),
    torch.bfloat16: (MIXED_LOGITS_TOLERANCE, MIXED_GRADS_TOLERANCE, 1e-2),
}

REFUSALS = {
    "sinkhorn routing": dict(routing_type="sinkhorn"),
    "quantile balancing with the micro_batch estimator": dict(
        routing_type="quantile_balancing", qb_estimation_scope="micro_batch"
    ),
    "expert capacity": dict(moe_expert_capacity_factor=1.0),
    "expert-rank capacity": dict(moe_expert_rank_capacity_factor=1.5),
    "input jitter": dict(moe_input_jitter_eps=0.01),
    "forced load balancing": dict(moe_router_force_load_balancing=True),
    "forced biased routing": dict(moe_router_force_biased=0.1),
    "chunked MLPs": dict(mlp_chunks_for_training=2),
    "tokens_per_sample": dict(tokens_per_sample=16),
    "the contiguous context-parallel layout": dict(cp=(2, 0), attention_cp_layout="contiguous"),
    "CUDA graphs": dict(graph_warmup=True),
    # A capture of a whole iteration sets no flag of the graph manager.
    "a captured iteration": dict(stream_capturing=True, reason="CUDA graphs"),
}


def _group(size=1, rank=0):
    return SimpleNamespace(size=lambda: size, rank=lambda: rank)


def _bare_router(
    cp=(1, 0), tp=(1, 0), routing_type="aux_loss", qb_estimation_scope="global_batch", **config
):
    """A TopKRouter with only what ``_token_weights`` reads: groups of (size, rank) and config."""
    config = SimpleNamespace(
        **{
            "moe_expert_capacity_factor": None,
            "moe_expert_rank_capacity_factor": None,
            "moe_input_jitter_eps": None,
            "moe_router_force_load_balancing": False,
            "moe_router_force_biased": None,
            "mlp_chunks_for_training": 1,
            "attention_cp_layout": "zigzag",
            "linear_cp_layout": "zigzag",
            "sequence_parallel": tp[0] > 1,
            **config,
        }
    )
    router = TopKRouter.__new__(TopKRouter)
    for name, value in (
        ("config", config),
        ("cp_group", _group(*cp)),
        ("tp_group", _group(*tp)),
        ("routing_type", routing_type),
        ("qb_estimation_scope", qb_estimation_scope),
        # The set-up check walks the modules of the router.
        ("_modules", {}),
    ):
        object.__setattr__(router, name, value)
    return router


def _shared_pack(on) -> PackedSeqParams:
    def cumulative(lengths):
        return torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device=on)

    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cumulative(REAL_LENGTHS),
        cu_seqlens_kv=cumulative(REAL_LENGTHS),
        cu_seqlens_q_padded=cumulative(SLOT_LENGTHS),
        cu_seqlens_kv_padded=cumulative(SLOT_LENGTHS),
        total_tokens=sum(SLOT_LENGTHS),
        seq_prefix=torch.tensor(SEQ_PREFIX, dtype=torch.int32, device=on),
        seq_prefix_len=torch.tensor(SEQ_PREFIX_LEN, dtype=torch.int32, device=on),
        seq_prefix_halo=2,
    )


@pytest.mark.parametrize("cp_size,tp_size", [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_token_weights(cp_size, tp_size):
    """Each rank weights its rows by the segments that read them, and a masked row by 0."""
    if cp_size > 1 and mamba_context_parallel.tex is None:
        pytest.skip("the context-parallel partition needs Transformer Engine")
    on = device()
    expected = torch.tensor(WEIGHTS, device=on)
    for cp_rank, tp_rank in itertools.product(range(cp_size), range(tp_size)):
        router = _bare_router(cp=(cp_size, cp_rank), tp=(tp_size, tp_rank))
        rows = torch.arange(len(WEIGHTS))
        if cp_size > 1:
            rows = cp_partition_rows(SLOT_LENGTHS, cp_size, cp_rank)
        rows = rows.view(tp_size, -1)[tp_rank].to(on)
        logits = torch.zeros(rows.numel(), 4, device=on)
        assert torch.equal(router._token_weights(_shared_pack(on), None, logits), expected[rows])
        mask = torch.arange(rows.numel(), device=on) % 3 == 0
        weights = router._token_weights(_shared_pack(on), mask, logits)
        assert torch.equal(weights, expected[rows] * ~mask)


@pytest.mark.parametrize("dense", [False, True])
def test_expert_bias_counts_use_token_weights(dense):
    """Both forms of the routing map add a row's weight to each of its experts."""
    routes = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]])
    weights = torch.tensor([3, 1, 0, 2])
    routing_map = routes if dense else torch.zeros(4, 4, dtype=torch.bool).scatter(1, routes, True)
    router = SimpleNamespace(
        enable_expert_bias=True, local_tokens_per_expert=torch.zeros(4, dtype=torch.int64)
    )
    TopKRouter._apply_expert_bias(router, routing_map, weights == 0, weights)
    assert router.local_tokens_per_expert.tolist() == [5, 4, 1, 2]


@pytest.mark.parametrize("reason", REFUSALS)
def test_router_refuses(monkeypatch, reason):
    """The router refuses a shared-prefix pack where rows would count instead of tokens."""
    setup = dict(REFUSALS[reason])
    reason = setup.pop("reason", reason)
    pack = _shared_pack(torch.device("cpu"))
    pack.tokens_per_sample = setup.pop("tokens_per_sample", None)
    graph_warmup = setup.pop("graph_warmup", False)
    monkeypatch.setattr(cuda_graphs, "is_graph_warmup", lambda: graph_warmup)
    if setup.pop("stream_capturing", False):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    router = _bare_router(**setup)
    logits = torch.zeros(len(WEIGHTS), 4)
    with pytest.raises(NotImplementedError, match=re.escape(reason)):
        router._token_weights(pack, None, logits)
    # A flat pack needs no weights and is not refused.
    assert router._token_weights(PackedSeqParams(qkv_format="thd"), None, logits) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TopKRouter keeps its buffers on CUDA")
@pytest.mark.parametrize(
    "load_balancing_type,per_token_loss,static_cp_size",
    [
        ("aux_loss", False, 1),
        ("seq_aux_loss", True, 1),
        ("global_aux_loss", False, 1),
        # Dynamic context parallelism: the pack runs on one rank of a static group of four.
        ("aux_loss", False, 4),
    ],
)
def test_router_statistics_match_flat_pack(
    monkeypatch, load_balancing_type, per_token_loss, static_cp_size
):
    """Router losses, their gradient, logged metrics and expert-bias counts of a shared pack
    equal those of the flat pack when every token has the same hidden state in both."""
    on, hidden_size, num_experts = device(), 32, 8
    tracker = MoEMetricsTracker()
    monkeypatch.setattr(router_module, "get_moe_metrics_tracker", lambda: tracker)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group=None: None)
    monkeypatch.setattr(mappings, "get_tensor_model_parallel_group_if_none", lambda group: group)
    monkeypatch.setattr(
        MoEAuxLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0, device=on)
    )
    config = TransformerConfig(
        num_layers=1,
        hidden_size=hidden_size,
        num_attention_heads=4,
        num_moe_experts=num_experts,
        moe_router_topk=2,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type=load_balancing_type,
        moe_aux_loss_coeff=1e-2,
        moe_z_loss_coeff=1e-3,
        moe_router_dtype="fp64",
        calculate_per_token_loss=per_token_loss,
        add_bias_linear=False,
    )
    group, static = _group(), _group(static_cp_size)
    router = TopKRouter(
        config,
        pg_collection=SimpleNamespace(
            tp=group, expt_tp=group, cp=static, tp_cp=static, tp_dp_cp=static
        ),
    )
    router.set_layer_number(1)
    torch.manual_seed(0)
    torch.nn.init.normal_(router.weight, std=0.5)

    problem = Problem([(12, (5, 9, 3)), (7, (4, 6))], 64, 0)
    flat, shared = build_flat_pack(problem), build_shared_pack(problem, 2, pad_multiple=4)
    # One hidden state per row of the shared pack and one gradient of the main loss per token.
    # A shared row carries the gradient of every token it stands for.
    shared_hidden = torch.randn(shared.total_tokens, hidden_size)
    token_grad = torch.randn(problem.num_logical, num_experts)
    flat_hidden = torch.empty(flat.total_tokens, hidden_size)
    flat_hidden[flat.logical_rows] = shared_hidden[shared.logical_rows]
    flat_grad = torch.empty(flat.total_tokens, num_experts)
    flat_grad[flat.logical_rows] = token_grad
    shared_grad = torch.zeros(shared.total_tokens, num_experts)
    shared_grad.index_add_(0, shared.logical_rows, token_grad)

    def run(pack, hidden, probs_grad):
        router.zero_grad()
        router.local_tokens_per_expert.zero_()
        router.reset_global_aux_loss_tracker()
        tracker.clear()
        params = pack.packed_seq_params(on)
        if static_cp_size > 1:
            params.local_cp_size, params.cp_group = 1, group
        probs, _ = router(hidden.to(on)[:, None], packed_seq_params=params)
        (probs * probs_grad.to(on)).sum().backward()
        metrics = {name: entry.values.clone() for name, entry in tracker.metrics.items()}
        return router.weight.grad.clone(), router.local_tokens_per_expert.clone(), metrics

    reference_grad, reference_counts, reference_metrics = run(flat, flat_hidden, flat_grad)
    grad, counts, metrics = run(shared, shared_hidden, shared_grad)

    assert torch.equal(counts, reference_counts)
    assert int(counts.sum()) == config.moe_router_topk * problem.num_logical
    assert (grad - reference_grad).norm() < 1e-4 * reference_grad.norm()
    assert len(metrics) == 2 and "z_loss" in metrics
    for name, value in reference_metrics.items():
        torch.testing.assert_close(metrics[name], value, rtol=1e-4, atol=0.0)


@pytest.mark.launch_on_gb200
@requires_gathered_call
@pytest.mark.parametrize(
    "tp,dtype,batch_name",
    [
        (1, torch.float32, "two_prompts_interleaved"),
        (1, torch.float32, "padded_slots"),
        (1, torch.bfloat16, "two_prompts"),
        (2, torch.float32, "tp_even"),
    ],
)
def test_model_parity(monkeypatch, request, tp, dtype, batch_name):
    """A model of attention and MoE layers with router losses and expert bias: the shared pack
    against the flat pack on the same weights.

    Compared: logits, loss, the gradient of every parameter, the logged load-balancing loss and
    z-loss of every layer, and the expert-bias token counts of every router.
    """
    if Utils.world_size % tp:
        pytest.skip(f"needs a multiple of {tp} processes")
    monkeypatch.setitem(MODEL_SPECS, "attn_moe", MODEL)
    # The global tracker sizes its entries for the layer count of the first model it sees.
    destroy_moe_metrics_tracker()
    request.addfinalizer(destroy_moe_metrics_tracker)
    logits_tolerance, grads_tolerance, scalar_tolerance = TOLERANCES[dtype]
    with model_parallel(tp, 1), unit_loss_scales():
        handle = build_model("attn_moe", dtype=dtype)
        problem, flat_pack, shared_pack = build_batch(batch_name, handle.vocab_size, handle.halo)
        flat = run_pack(handle, flat_pack)
        shared = run_pack(handle, shared_pack)
        diff = compare_runs(shared, flat, problem.row_kinds(handle.halo))
        num_routers = len(shared.expert_counts)
        del handle, flat, shared

    assert diff["logits_max_rel"] < logits_tolerance, diff["logits_by_kind"]
    assert diff["grad_max_rel"] < grads_tolerance, diff["grad_worst"]
    assert diff["loss_rel_diff"] < scalar_tolerance
    assert set(diff["moe_metrics"]) == {"load_balancing_loss", "z_loss"}
    for name, metric in diff["moe_metrics"].items():
        assert metric["max_rel_diff"] < scalar_tolerance, (name, metric)
    # Every token of the flat pack is counted once for each of its two experts.
    assert num_routers == 2 and diff["expert_count_max_abs_diff"] == 0
    assert diff["expert_count_totals_candidate"] == [2 * problem.num_logical] * num_routers
