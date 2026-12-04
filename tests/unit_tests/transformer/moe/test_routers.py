# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import dataclasses
from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch

import megatron.core.models.gpt.fine_grained_callables as fine_grained_callables
import megatron.core.parallel_state as parallel_state
import megatron.core.transformer.moe.moe_utils as moe_utils
import megatron.core.transformer.moe.router as router_mod
import megatron.core.transformer.moe.router as router_module
import megatron.core.transformer.moe.token_dispatcher as token_dispatcher_module
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
from megatron.core.models.hybrid.shortcut_block import ShortcutMoEBlock
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_observation import capture_tensor_observations
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.moe_logging import MoEMetricsTracker, get_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    fused_compute_score_for_moe_aux_loss,
    fused_moe_aux_loss,
    get_default_pg_collection,
    get_tokens_per_expert_and_token_count,
    get_updated_expert_bias,
    router_gating_linear,
    topk_routing_with_score_function,
)
from megatron.core.transformer.moe.router import InferenceTopKRouter, Router, TopKRouter
from megatron.core.transformer.moe.router_diagnostics import (
    ROUTER_DIAGNOSTIC_CHANNEL_COUNT,
    RouterDiagnosticChannel,
)
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils

try:
    # Check availability of TE fused router ops
    from megatron.core.extensions.transformer_engine import (
        fused_topk_with_score_function as _fused_topk_with_score_function,
    )

    HAVE_ROUTER_FUSION = _fused_topk_with_score_function is not None
except Exception:  # pragma: no cover - defensive
    HAVE_ROUTER_FUSION = False

HAVE_DENSE_ROUTER_FUSION = (
    HAVE_ROUTER_FUSION and moe_utils.fused_topk_with_score_function_supports_topk_indices
)


@pytest.mark.parametrize(
    "backend,routing_map_mode,num_experts,capacity_factor,expected_dtype",
    [
        ("deepep", "bool", 8, None, torch.int64),
        ("ncclep", "bool", 8, None, torch.int64),
        ("hybridep", "bool", 8, None, None),
        ("hybridep", "indices", 1 << 15, None, torch.int16),
        ("hybridep", "indices", (1 << 15) + 1, None, None),
        ("hybridep", "indices", 8, 1.0, None),
    ],
)
def test_dense_route_indices_dtype(
    monkeypatch, backend, routing_map_mode, num_experts, capacity_factor, expected_dtype
):
    monkeypatch.setattr(router_module, "fused_topk_with_score_function_supports_topk_indices", True)
    monkeypatch.setattr(router_module, "HAVE_HYBRIDEP_DENSE_ROUTING", True)
    router = SimpleNamespace(
        config=SimpleNamespace(
            moe_router_fusion=True,
            moe_token_dispatcher_type="flex",
            moe_expert_capacity_factor=capacity_factor,
            moe_flex_dispatcher_backend=backend,
            moe_hybridep_routing_map_mode=routing_map_mode,
            num_moe_experts=num_experts,
            moe_virtual_expert_load_balance=False,
            moe_megakernel_backend=None,
        ),
        expt_tp_group=SimpleNamespace(size=lambda: 1),
        is_hash_layer=False,
        routing_type="aux_loss",
    )

    assert TopKRouter._dense_route_indices_dtype(router) == expected_dtype

    # MOK always consumes the boolean map, independent of the native dispatcher selection.
    router.config.moe_megakernel_backend = "mok"
    assert TopKRouter._dense_route_indices_dtype(router) is None


@pytest.mark.parametrize("supports_topk_indices", [False, True])
def test_fused_router_only_forwards_supported_topk_indices(monkeypatch, supports_topk_indices):
    received_kwargs = {}

    def fake_fused_router(**kwargs):
        received_kwargs.update(kwargs)
        return torch.zeros_like(kwargs["logits"]), kwargs.get(
            "topk_indices", torch.zeros_like(kwargs["logits"], dtype=torch.bool)
        )

    monkeypatch.setattr(moe_utils, "HAVE_TE", True)
    monkeypatch.setattr(moe_utils, "fused_topk_with_score_function", fake_fused_router)
    monkeypatch.setattr(
        moe_utils, "fused_topk_with_score_function_supports_topk_indices", supports_topk_indices
    )
    logits = torch.randn(4, 8)
    topk_indices = torch.empty(4, 2, dtype=torch.int64)

    topk_routing_with_score_function(logits, 2, fused=True, topk_indices=topk_indices)

    assert ("topk_indices" in received_kwargs) is supports_topk_indices
    if supports_topk_indices:
        assert received_kwargs["topk_indices"] is topk_indices

    received_kwargs.clear()
    topk_routing_with_score_function(logits, 2, fused=True)
    assert "topk_indices" not in received_kwargs


@pytest.mark.parametrize("padding", ["none", "mixed", "all"])
@pytest.mark.parametrize("deterministic", [False, True])
def test_expert_bias_dense_counts_match_bool_path(padding, deterministic):
    """Dense-index expert-bias counting must give the bool-path counts without changing the
    tensor shape (no row filtering): padding tokens and invalid (-1) routes get zero weight."""
    num_tokens, num_experts = 4, 4
    indices = torch.tensor([[0, 1], [1, 2], [2, 3], [3, -1]])  # last token has one invalid route
    valid = indices >= 0
    bool_map = torch.zeros(num_tokens, num_experts, dtype=torch.bool)
    rows = torch.arange(num_tokens).unsqueeze(-1).expand_as(indices)
    bool_map[rows[valid], indices[valid]] = True
    padding_mask = {
        "none": None,
        "mixed": torch.tensor([False, True, False, False]),
        "all": torch.ones(num_tokens, dtype=torch.bool),
    }[padding]

    def count(routing_map):
        router = SimpleNamespace(
            enable_expert_bias=True, local_tokens_per_expert=torch.zeros(num_experts)
        )
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(deterministic)
        try:
            TopKRouter._apply_expert_bias(router, routing_map, padding_mask=padding_mask)
        finally:
            torch.use_deterministic_algorithms(prev)
        return router.local_tokens_per_expert

    keep = torch.ones(num_tokens, dtype=torch.bool) if padding_mask is None else ~padding_mask
    expected = (bool_map & keep.unsqueeze(-1)).sum(dim=0).to(torch.float32)

    assert torch.equal(count(indices), expected)
    assert torch.equal(count(bool_map), expected)


@pytest.mark.parametrize("index_dtype", [torch.int16, torch.int32, torch.int64])
@pytest.mark.parametrize("deterministic", [False, True])
def test_expert_bias_all_valid_dense_counts_accumulate(index_dtype, deterministic):
    """The all-valid fast path (one broadcast count, one index_add_) matches bincount and
    accumulates across micro-batches like the general path."""
    torch.manual_seed(0)
    num_tokens, num_experts, topk, num_microbatches = 64, 12, 3, 3
    router = SimpleNamespace(
        enable_expert_bias=True, local_tokens_per_expert=torch.zeros(num_experts, dtype=torch.int64)
    )
    reference = torch.zeros(num_experts, dtype=torch.int64)
    general = SimpleNamespace(
        enable_expert_bias=True, local_tokens_per_expert=torch.zeros(num_experts, dtype=torch.int64)
    )
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        for _ in range(num_microbatches):
            indices = torch.stack(
                [torch.randperm(num_experts)[:topk] for _ in range(num_tokens)]
            ).to(index_dtype)
            TopKRouter._apply_expert_bias(router, indices, all_routes_valid=True)
            TopKRouter._apply_expert_bias(general, indices)
            reference += torch.bincount(indices.reshape(-1).long(), minlength=num_experts)
    finally:
        torch.use_deterministic_algorithms(prev)

    assert torch.equal(router.local_tokens_per_expert, reference)
    assert torch.equal(general.local_tokens_per_expert, reference)


def test_expert_bias_counts_skip_outside_grad_mode():
    """No accumulation in eval or under no-grad (activation recompute's first pass)."""
    router = SimpleNamespace(
        enable_expert_bias=True, local_tokens_per_expert=torch.zeros(4, dtype=torch.int64)
    )
    with torch.no_grad():
        TopKRouter._apply_expert_bias(router, torch.tensor([[0, 1], [2, 3]]), all_routes_valid=True)
    assert torch.equal(router.local_tokens_per_expert, torch.zeros(4, dtype=torch.int64))


class _ProcessGroup:
    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


@pytest.mark.parametrize("with_padding_mask", [False, True])
def test_tokens_per_expert_without_reduction_reuses_local_counts(with_padding_mask):
    """With only size-1 reduce groups the global counts are the local ones (no clone)."""
    routing_map = torch.tensor(
        [[True, False, True], [False, True, True], [False, False, False], [True, True, False]]
    )
    global_tokens, local_num_tokens, total_num_tokens = get_tokens_per_expert_and_token_count(
        routing_map,
        (_ProcessGroup(1), _ProcessGroup(1)),
        topk=2,
        with_padding_mask=with_padding_mask,
    )
    assert torch.equal(global_tokens, routing_map.sum(dim=0))
    expected_tokens = 3 if with_padding_mask else 4
    assert int(local_num_tokens) == expected_tokens
    assert int(total_num_tokens) == expected_tokens


def test_dynamic_cp_aux_loss_uses_runtime_cp_then_tp_groups():
    router = TopKRouter.__new__(TopKRouter)
    static_tp = object()
    static_tp_cp = object()
    static_tp_dp_cp = object()
    runtime_cp = SimpleNamespace(size=lambda: 2)
    object.__setattr__(router, "tp_group", static_tp)
    object.__setattr__(router, "cp_group", None)
    object.__setattr__(router, "tp_cp_group", static_tp_cp)
    object.__setattr__(router, "tp_dp_cp_group", static_tp_dp_cp)

    packed = PackedSeqParams(qkv_format="thd", local_cp_size=2, cp_group=runtime_cp)
    groups = router._get_aux_loss_groups(packed)

    assert groups.loss_reduce_groups == (runtime_cp, static_tp)
    assert groups.metric_reduce_group is None
    assert groups.metric_avg_group is static_tp_dp_cp
    assert groups.metric_needs_dp_avg is False


def test_dynamic_cp_size_one_aux_loss_uses_tp_group_only():
    router = TopKRouter.__new__(TopKRouter)
    static_tp = object()
    static_tp_cp = object()
    static_tp_dp_cp = object()
    object.__setattr__(router, "tp_group", static_tp)
    object.__setattr__(router, "cp_group", None)
    object.__setattr__(router, "tp_cp_group", static_tp_cp)
    object.__setattr__(router, "tp_dp_cp_group", static_tp_dp_cp)

    runtime_cp = SimpleNamespace(size=lambda: 1)
    packed = PackedSeqParams(qkv_format="thd", local_cp_size=1, cp_group=runtime_cp)
    groups = router._get_aux_loss_groups(packed)

    assert groups.loss_reduce_groups == (static_tp,)
    assert groups.metric_reduce_group is None
    assert groups.metric_avg_group is static_tp_dp_cp
    assert groups.metric_needs_dp_avg is False


def test_static_aux_loss_keeps_tp_cp_group():
    router = TopKRouter.__new__(TopKRouter)
    static_tp_cp = object()
    object.__setattr__(router, "tp_cp_group", static_tp_cp)

    groups = router._get_aux_loss_groups()

    assert groups.loss_reduce_groups == (static_tp_cp,)
    assert groups.metric_reduce_group is static_tp_cp
    assert groups.metric_avg_group is None
    assert groups.metric_needs_dp_avg is True


def test_token_count_reduction_composes_runtime_cp_and_tp(monkeypatch):
    class _Group:
        def __init__(self, size):
            self._size = size

        def size(self):
            return self._size

    cp_group = _Group(2)
    tp_group = _Group(3)
    calls = []

    def _reduce(value, group):
        calls.append(group)
        return value * group.size()

    monkeypatch.setattr(
        "megatron.core.transformer.moe.moe_utils.reduce_from_tensor_model_parallel_region", _reduce
    )
    routing_map = torch.tensor([[True, False], [False, True]])

    tokens_per_expert, local_tokens, total_tokens = get_tokens_per_expert_and_token_count(
        routing_map, reduce_group=(cp_group, tp_group), topk=1
    )

    assert calls == [cp_group, tp_group]
    assert torch.equal(tokens_per_expert, torch.tensor([6, 6]))
    assert local_tokens == 2
    assert total_tokens == 12


def test_token_count_reduction_preserves_positional_api(monkeypatch):
    group = _ProcessGroup(2)
    monkeypatch.setattr(
        "megatron.core.transformer.moe.moe_utils.reduce_from_tensor_model_parallel_region",
        lambda value, pg: value * pg.size(),
    )
    routing_map = torch.tensor([[True, False], [False, False]])
    counts, local_tokens, total_tokens = get_tokens_per_expert_and_token_count(
        routing_map, group, 1, True
    )
    assert torch.equal(counts, torch.tensor([2, 0]))
    assert local_tokens == 1
    assert total_tokens == 2


def test_fine_grained_router_receives_runtime_cp(monkeypatch):
    packed = PackedSeqParams(qkv_format="thd", local_cp_size=2, cp_group=_ProcessGroup(2))
    hidden = torch.randn(4, 1, 8)
    padding_mask = torch.tensor([[False, False, True, True]])
    probs = torch.ones(4, 2)
    mlp = Mock(spec=MoELayer)
    mlp.use_shared_expert = False
    mlp.route.return_value = (probs, probs.bool())
    mlp.preprocess.return_value = (hidden, probs)
    layer = SimpleNamespace(
        mlp=mlp,
        config=SimpleNamespace(moe_token_dispatcher_type="alltoall"),
        _forward_attention=Mock(return_value=(hidden, None)),
        _forward_mlp=lambda hidden_states: hidden_states,
        offload_mlp_norm=False,
        recompute_pre_mlp_layernorm=False,
        _pre_mlp_layernorm_returns_residual=False,
        pre_mlp_layernorm=torch.nn.Identity(),
        init_backward_dw_wrapper=Mock(),
        backward_dw_wrapper=Mock(),
    )
    node = SimpleNamespace(
        chunk_state=SimpleNamespace(
            attention_mask=None,
            rotary_pos_emb=None,
            rotary_pos_cos=None,
            rotary_pos_sin=None,
            packed_seq_params=packed,
            sequence_len_offset=None,
            padding_mask=padding_mask,
        ),
        layer_state=SimpleNamespace(),
        detach=lambda tensor: tensor.detach(),
    )
    monkeypatch.setattr(
        fine_grained_callables, "off_interface", lambda _enabled, tensor, _name: nullcontext(tensor)
    )
    forward_funcs, _ = fine_grained_callables.build_transformer_layer_callables(layer)
    forward_funcs[0](node, hidden)
    mlp.route.assert_called_once_with(hidden, padding_mask, packed_seq_params=packed)


def test_shortcut_router_receives_runtime_cp():
    packed = PackedSeqParams(qkv_format="thd", local_cp_size=2, cp_group=_ProcessGroup(2))
    hidden = torch.randn(4, 1, 8)
    padding_mask = torch.tensor([[False, False, True, True]])
    probs = torch.ones(4, 2)
    mlp = Mock(spec=MoELayer)
    mlp.route.return_value = (probs, probs.bool())
    block = SimpleNamespace(
        recompute_shortcut_pre_mlp_layernorm=False,
        shortcut_pre_mlp_layernorm=torch.nn.Identity(),
        moe_layer=SimpleNamespace(
            mlp=mlp, _maybe_unflatten_for_moe=Mock(return_value=(hidden, padding_mask, None, None))
        ),
    )
    ShortcutMoEBlock._moe_router_preprocess(block, hidden, padding_mask, packed)
    mlp.route.assert_called_once_with(hidden, padding_mask, packed_seq_params=packed)


def test_token_count_reduction_keeps_local_count_with_in_place_reduce(monkeypatch):
    """The TP reduction all-reduces contiguous tensors in place. Local valid-token
    counts must stay per-rank; otherwise downstream per-token-loss scaling re-reduces
    an already-global count (2x at runtime CP2)."""
    import megatron.core.tensor_parallel.mappings as mappings

    class _Group:
        def size(self):
            return 2

    cp_group = _Group()
    # The peer CP rank holds 2 valid tokens (one per expert); this rank holds 1.
    peer_tokens_per_expert = torch.tensor([1, 1])

    def _in_place_all_reduce(tensor, group=None):
        assert group is cp_group
        tensor.add_(peer_tokens_per_expert)

    # Drive the real reduce_from_tensor_model_parallel_region -> _reduce path and fake
    # only the collective, preserving its in-place semantics.
    monkeypatch.setattr(mappings, "get_tensor_model_parallel_group_if_none", lambda g: g)
    monkeypatch.setattr(torch.distributed, "all_reduce", _in_place_all_reduce)
    routing_map = torch.tensor([[True, False], [False, False]])  # second token is padding

    tokens_per_expert, local_tokens, total_tokens = get_tokens_per_expert_and_token_count(
        routing_map, reduce_group=cp_group, topk=1, with_padding_mask=True
    )

    assert torch.equal(tokens_per_expert, torch.tensor([2, 1]))
    assert local_tokens == 1
    assert total_tokens == 3


def test_seq_aux_loss_restores_batch_size_for_per_token_scaling(monkeypatch):
    router = TopKRouter.__new__(TopKRouter)
    object.__setattr__(router, "topk", 2)
    object.__setattr__(
        router,
        "config",
        SimpleNamespace(
            num_moe_experts=2, moe_router_aux_loss_fusion=False, deterministic_mode=False
        ),
    )
    object.__setattr__(router, "get_aux_loss_coeff", lambda _name: 1.0)
    object.__setattr__(
        router,
        "_get_aux_loss_groups",
        lambda _packed=None: SimpleNamespace(
            loss_reduce_groups=(object(),),
            metric_reduce_group=None,
            metric_avg_group=None,
            metric_needs_dp_avg=False,
            metric_pre_reduce_groups=(),
        ),
    )

    monkeypatch.setattr(
        "megatron.core.transformer.moe.router.get_tokens_per_expert_and_token_count",
        lambda **_kwargs: (torch.tensor([4, 6]), 5, 10),
    )
    monkeypatch.setattr(
        "megatron.core.transformer.moe.router.switch_load_balancing_loss_func",
        lambda **_kwargs: torch.tensor(4.0),
    )

    captured = {}

    def _capture_attach(probs, *_args, **kwargs):
        captured.update(kwargs)
        return probs

    object.__setattr__(router, "attach_and_log_load_balancing_loss", _capture_attach)

    seq_length = 5
    batch_size = 2
    probs = torch.zeros(seq_length * batch_size, 2)
    routing_map = torch.zeros(seq_length * batch_size, 2, dtype=torch.bool)
    router._apply_seq_aux_loss(probs, probs, routing_map, seq_length=seq_length, bsz=batch_size)

    assert captured["valid_token_count"] == 10
    assert "aux_loss_scale_num_tokens" not in captured


class TestDynamicCPRouterDistributed:
    """Numerical and gradient coverage using real runtime process groups."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1, dynamic_context_parallel=True)
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            num_moe_experts=4,
            use_cpu_initialization=True,
            moe_router_load_balancing_type="aux_loss",
            moe_router_topk=2,
            moe_aux_loss_coeff=1.0,
            calculate_per_token_loss=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
        )
        submodules = get_submodules(
            get_gpt_layer_local_submodules(num_experts=4, moe_grouped_gemm=False).mlp
        )
        assert isinstance(submodules, MoESubmodules)
        self.router = cast(TopKRouter, MoELayer(config, submodules).router).cuda().train()

    def teardown_method(self, method):
        MoEAuxLossAutoScaler.main_loss_backward_scale = None
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("runtime_cp_size", [1, 2, 4])
    def test_runtime_group_token_counts(self, runtime_cp_size):
        world_size = torch.distributed.get_world_size()
        if world_size < runtime_cp_size or world_size % runtime_cp_size != 0:
            pytest.skip(f"world size {world_size} cannot form CP{runtime_cp_size} groups")

        runtime_cp_group = parallel_state.get_dynamic_data_context_parallel_groups(
            group_size=runtime_cp_size
        )
        runtime_cp_rank = runtime_cp_group.rank()
        local_valid_tokens = runtime_cp_rank + 1
        routing_map = torch.zeros((runtime_cp_size, 2), dtype=torch.bool, device="cuda")
        routing_map[:local_valid_tokens, runtime_cp_rank % 2] = True

        tokens_per_expert, local_tokens, total_tokens = get_tokens_per_expert_and_token_count(
            routing_map,
            reduce_group=(runtime_cp_group, self.router.tp_group),
            topk=1,
            with_padding_mask=True,
        )

        expected_per_expert = [0, 0]
        for cp_rank in range(runtime_cp_size):
            expected_per_expert[cp_rank % 2] += cp_rank + 1
        torch.testing.assert_close(
            tokens_per_expert,
            torch.tensor(expected_per_expert, dtype=tokens_per_expert.dtype, device="cuda"),
        )
        assert local_tokens.item() == local_valid_tokens
        assert total_tokens.item() == runtime_cp_size * (runtime_cp_size + 1) // 2

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("runtime_cp_size", [1, 2, 4])
    @pytest.mark.parametrize(
        "token_count_source,empty_first_rank",
        [
            ("python_int", False),
            ("python_int", True),
            ("tensor", False),
            ("tensor", True),
            ("implicit", False),
        ],
    )
    def test_runtime_group_aux_loss_gradient_scaling(
        self, runtime_cp_size, token_count_source, empty_first_rank, monkeypatch
    ):
        world_size = torch.distributed.get_world_size()
        if world_size < runtime_cp_size or world_size % runtime_cp_size != 0:
            pytest.skip(f"world size {world_size} cannot form CP{runtime_cp_size} groups")

        runtime_cp_group = parallel_state.get_dynamic_data_context_parallel_groups(
            group_size=runtime_cp_size
        )
        runtime_cp_rank = runtime_cp_group.rank()
        packed_seq_params = PackedSeqParams(
            qkv_format="thd", local_cp_size=runtime_cp_size, cp_group=runtime_cp_group
        )
        loss_groups = self.router._get_aux_loss_groups(packed_seq_params).loss_reduce_groups

        activation = torch.zeros(1, device="cuda", requires_grad=True)
        aux_source = torch.tensor(float(runtime_cp_rank + 1), device="cuda", requires_grad=True)
        MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0, device="cuda"))
        local_valid_tokens = runtime_cp_rank + int(not empty_first_rank)
        if token_count_source == "tensor":
            valid_token_count = torch.full(
                (), local_valid_tokens, dtype=torch.long, device=activation.device
            )
        elif token_count_source == "implicit":
            valid_token_count = None
            local_valid_tokens = activation.shape[0]
        else:
            valid_token_count = local_valid_tokens

        # Python counts must be filled on-device rather than copied from a CPU tensor.
        scalar_factory = Mock(wraps=torch.full)
        monkeypatch.setattr(torch, "full", scalar_factory)
        output = self.router.attach_and_log_load_balancing_loss(
            activation,
            aux_loss_coeff=1.0,
            aux_loss=aux_source.square(),
            aux_loss_name="dynamic_cp_gradient_test",
            reduce_group=None,
            needs_dp_avg=False,
            valid_token_count=valid_token_count,
            aux_loss_scale_reduce_groups=loss_groups,
        )
        if token_count_source == "tensor":
            scalar_factory.assert_not_called()
            # The reductions must not modify the caller's local count tensor.
            assert valid_token_count.item() == local_valid_tokens
        else:
            scalar_factory.assert_called_once_with(
                (), local_valid_tokens, dtype=torch.long, device=activation.device
            )
        output.sum().mul_(0).backward()

        if token_count_source == "implicit":
            group_token_count = runtime_cp_size
        else:
            group_token_count = sum(
                rank + int(not empty_first_rank) for rank in range(runtime_cp_size)
            )
        expected_grad = 2 * aux_source.detach() * group_token_count
        torch.testing.assert_close(aux_source.grad, expected_grad)


class TestPerTokenAuxLossCudaGraph:
    """The per-token aux-loss scaling must stay capturable in a moe_router CUDA graph."""

    @pytest.fixture(autouse=True)
    def _private_metrics_tracker(self, monkeypatch):
        # These routers record aux losses for a 2-layer model; keep those entries out of the
        # global MoE metrics tracker that later tests read.
        monkeypatch.setattr(
            "megatron.core.transformer.moe.moe_logging._MOE_METRICS_TRACKER", MoEMetricsTracker()
        )

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        _set_random_seed(seed_=123, data_parallel_random_init=False)

    def teardown_method(self, method):
        MoEAuxLossAutoScaler.main_loss_backward_scale = None
        Utils.destroy_model_parallel()

    def _router(self, load_balancing_type):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            num_moe_experts=4,
            use_cpu_initialization=True,
            moe_router_load_balancing_type=load_balancing_type,
            moe_router_topk=2,
            moe_aux_loss_coeff=1e-2,
            calculate_per_token_loss=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
        )
        submodules = get_submodules(
            get_gpt_layer_local_submodules(num_experts=4, moe_grouped_gemm=False).mlp
        )
        assert isinstance(submodules, MoESubmodules)
        layer = MoELayer(config, submodules, layer_number=1)
        return cast(TopKRouter, layer.router).cuda().train()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("load_balancing_type", ["aux_loss", "seq_aux_loss", "global_aux_loss"])
    def test_router_forward_is_capturable(self, load_balancing_type):
        router = self._router(load_balancing_type)
        hidden = torch.randn((8, 2, 12), device="cuda", dtype=torch.bfloat16, requires_grad=True)

        # Warm up on a side stream first, as graph capture requires (this also creates the
        # NCCL communicators used by the token-count reductions).
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            eager_probs, eager_routing_map = router(hidden)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            graph_probs, graph_routing_map = router(hidden)
        graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(graph_probs, eager_probs)
        assert torch.equal(graph_routing_map, eager_routing_map)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_integer_token_count_scale_is_captured(self, monkeypatch):
        router = self._router("global_aux_loss")
        group = router.tp_dp_cp_group
        scaled_aux_losses = []

        def record_scaled_aux_loss(activation, scaled_aux_loss):
            scaled_aux_losses.append(scaled_aux_loss)
            return activation

        monkeypatch.setattr(MoEAuxLossAutoScaler, "apply", record_scaled_aux_loss)
        activation = torch.zeros(1, device="cuda", requires_grad=True)
        aux_loss = torch.full((), 0.5, device="cuda")

        def attach():
            router.attach_and_log_load_balancing_loss(
                activation,
                aux_loss_coeff=1.0,
                aux_loss=aux_loss,
                aux_loss_name="per_token_graph_test",
                reduce_group=None,
                needs_dp_avg=False,
                valid_token_count=7,
                aux_loss_scale_reduce_groups=(group,),
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            attach()
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            attach()
        scaled_aux_losses[-1].zero_()
        graph.replay()
        torch.cuda.synchronize()

        # The integer count is materialized on device, reduced over the group, and scales the loss.
        expected = torch.full((), 0.5 * 7 * group.size(), device="cuda")
        torch.testing.assert_close(scaled_aux_losses[-1], expected)


class TestTop2Router:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        print("done intializing")
        num_moe_experts = 4
        self.transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            num_moe_experts=num_moe_experts,
            use_cpu_initialization=True,
            moe_router_load_balancing_type="aux_loss",
            moe_router_topk=2,
            moe_aux_loss_coeff=0,
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
        )
        submodules = get_submodules(
            get_gpt_layer_local_submodules(num_experts=num_moe_experts, moe_grouped_gemm=False).mlp
        )
        assert isinstance(submodules, MoESubmodules)
        self.sequential_mlp = MoELayer(self.transformer_config, submodules)
        self.router = cast(Router, self.sequential_mlp.router)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def test_constructor(self):
        assert isinstance(self.router, Router)

        num_weights = sum([p.numel() for p in self.router.parameters()])
        assert num_weights == 12 * 4, num_weights

    @pytest.mark.internal
    def test_skip_muon(self):
        assert getattr(self.router.weight, 'use_muon', True)

        self.transformer_config.moe_router_skip_muon = True
        self.transformer_config.add_bias_linear = True
        submodules = get_submodules(
            get_gpt_layer_local_submodules(num_experts=4, moe_grouped_gemm=False).mlp
        )
        router = cast(Router, MoELayer(self.transformer_config, submodules).router)

        assert getattr(router.weight, 'use_muon', True) is False
        assert router.bias is not None
        assert getattr(router.bias, 'use_muon', True) is False

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("moe_router_pre_softmax", [(True), (False)])
    @pytest.mark.parametrize("score_function", ["sigmoid", "softmax"])
    def test_router_forward(self, moe_router_pre_softmax, score_function):
        with torch.no_grad():
            self.router = self.router.cuda()
            self.router.config.moe_router_pre_softmax = moe_router_pre_softmax
            self.router.config.moe_router_score_function = score_function
            # [num tokens, hidden size]
            hidden_states = torch.randn((32, 2, self.router.config.hidden_size))
            hidden_states = hidden_states.cuda().bfloat16()
            scores, indices = self.router(hidden_states)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("aux_loss_fusion", [False, True])
    def test_router_forward_observes_compact_diagnostics_when_aux_loss_is_disabled(
        self, monkeypatch, aux_loss_fusion
    ):
        self.router = self.router.cuda()
        # A complete sequence may still be marked sequence-parallel when TP has only one rank.
        # The compact diagnostics have batch as dimension zero and therefore remain replicated.
        self.router.config.sequence_parallel = True
        self.router.config.moe_router_fusion = False
        self.router.config.moe_router_aux_loss_fusion = aux_loss_fusion
        self.router.tp_group = _ProcessGroup(1)
        hidden_states = torch.randn((32, 2, self.router.config.hidden_size)).cuda().bfloat16()
        observed = []
        score_grad_modes = []
        compute_scores = router_mod.compute_routing_scores_for_aux_loss

        def record_score_grad_mode(*args, **kwargs):
            score_grad_modes.append(torch.is_grad_enabled())
            assert kwargs["fused"] is aux_loss_fusion
            # Check flag selection independently of whether TE's fused kernel is installed.
            kwargs["fused"] = False
            return compute_scores(*args, **kwargs)

        monkeypatch.setattr(
            router_mod, "compute_routing_scores_for_aux_loss", record_score_grad_mode
        )

        with capture_tensor_observations(
            lambda *args: observed.append(args), frozenset({"router_diagnostics"})
        ):
            self.router(hidden_states)

        assert len(observed) == 1
        assert score_grad_modes == [False]
        owner, name, source_kind, diagnostics, tp_shard_dim, sequence_dim, batch_dim = observed[0]
        assert owner is self.router
        assert name == source_kind == "router_diagnostics"
        assert tp_shard_dim is None
        assert sequence_dim is None
        assert batch_dim == 0
        assert diagnostics.shape == (2, ROUTER_DIAGNOSTIC_CHANNEL_COUNT, 4)
        torch.testing.assert_close(
            diagnostics[:, RouterDiagnosticChannel.VALID_TOKEN_COUNT, 0],
            torch.full((2,), 32.0, device="cuda"),
        )
        torch.testing.assert_close(
            diagnostics[:, RouterDiagnosticChannel.AUX_ACTUAL_OVERLAP, 0],
            torch.ones(2, device="cuda"),
        )

    @pytest.mark.internal
    @pytest.mark.skipif(
        not torch.cuda.is_available() or not HAVE_DENSE_ROUTER_FUSION,
        reason="TE dense fused router output is not available",
    )
    @pytest.mark.parametrize("backend", ["deepep", "ncclep"])
    @pytest.mark.parametrize("topk", [2, 4])
    def test_router_diagnostics_accept_dense_routing_indices(self, monkeypatch, backend, topk):
        """With TE dense fused output, flex deepep/ncclep return int64 [num_tokens, topk]
        indices next to compact probs; the diagnostics need the bool [num_tokens, num_experts]
        map (topk == num_experts used to misread ids as flags)."""
        monkeypatch.setattr(
            router_module, "fused_topk_with_score_function_supports_topk_indices", True
        )
        self.router = self.router.cuda()
        self.router.config.moe_router_fusion = True
        self.router.config.moe_token_dispatcher_type = "flex"
        self.router.config.moe_flex_dispatcher_backend = backend
        self.router.config.moe_expert_capacity_factor = None
        self.router.config.moe_router_topk = topk
        self.router.topk = topk
        self.router.tp_group = _ProcessGroup(1)
        num_experts = self.router.config.num_moe_experts
        hidden_states = torch.randn((32, 2, self.router.config.hidden_size)).cuda().bfloat16()
        observed = []

        with capture_tensor_observations(
            lambda *args: observed.append(args), frozenset({"router_diagnostics"})
        ):
            probs, routing_map = self.router(hidden_states)

        assert routing_map.dtype == torch.int64 and routing_map.shape == (64, topk)
        assert probs.shape == (64, topk)
        assert len(observed) == 1
        diagnostics = observed[0][3]
        assert diagnostics.shape == (2, ROUTER_DIAGNOSTIC_CHANNEL_COUNT, num_experts)
        torch.testing.assert_close(
            diagnostics[:, RouterDiagnosticChannel.VALID_TOKEN_COUNT, 0],
            torch.full((2,), 32.0, device="cuda"),
        )
        # Without expert bias the unbiased aux-loss top-k equals the dispatched top-k.
        torch.testing.assert_close(
            diagnostics[:, RouterDiagnosticChannel.AUX_ACTUAL_OVERLAP, 0],
            torch.ones(2, device="cuda"),
        )

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        ("sequence_parallel", "tp_size", "cp_size", "unsupported_axis"),
        ((True, 2, 1, "tensor"), (False, 1, 2, "context")),
    )
    def test_router_forward_rejects_diagnostics_for_partitioned_sequences(
        self, sequence_parallel, tp_size, cp_size, unsupported_axis
    ):
        self.router = self.router.cuda()
        self.router.config.sequence_parallel = sequence_parallel
        self.router.tp_group = _ProcessGroup(tp_size)
        self.router.cp_group = _ProcessGroup(cp_size)
        hidden_states = torch.randn((32, 2, self.router.config.hidden_size)).cuda().bfloat16()

        with capture_tensor_observations(lambda *args: None, frozenset({"router_diagnostics"})):
            with pytest.raises(
                NotImplementedError,
                match=rf"complete local sequences.*{unsupported_axis} parallel ranks",
            ):
                self.router(hidden_states)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("grad_enabled", [False, True])
    @pytest.mark.parametrize("estimation_scope", ["micro_batch", "global_batch"])
    def test_router_diagnostics_report_quantile_balancing_selection_bias(
        self, grad_enabled, estimation_scope
    ):
        self.transformer_config.moe_router_load_balancing_type = "quantile_balancing"
        self.transformer_config.moe_router_quantile_balancing_estimation_scope = estimation_scope
        self.transformer_config.moe_router_score_function = "sigmoid"
        self.router = type(self.router)(
            self.transformer_config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        beta = torch.tensor([1.0, -2.0, 0.5, 3.0], device="cuda")
        bias_buffer = (
            self.router.qb_beta if estimation_scope == "micro_batch" else self.router.expert_bias
        )
        bias_buffer.copy_(beta)
        logits = torch.arange(64, dtype=torch.float32, device="cuda").reshape(8, 2, 4) / 32
        selection_bias = -beta if estimation_scope == "micro_batch" else beta
        selection_scores = logits if estimation_scope == "micro_batch" else logits.sigmoid()
        expected_indices = (
            (selection_scores.reshape(-1, 4) + selection_bias).topk(2, dim=-1).indices
        )
        expected_map = torch.zeros_like(logits.reshape(-1, 4), dtype=torch.bool)
        expected_map.scatter_(1, expected_indices, True)
        observed = []

        with (
            torch.set_grad_enabled(grad_enabled),
            capture_tensor_observations(
                lambda *args: observed.append(args), frozenset({"router_diagnostics"})
            ),
        ):
            for _ in range(2):
                _, routing_map = self.router.routing(logits)

        assert len(observed) == 2
        assert torch.equal(observed[0][3].view(torch.uint8), observed[1][3].view(torch.uint8))
        torch.testing.assert_close(routing_map, expected_map)
        diagnostics = observed[0][3]
        torch.testing.assert_close(
            diagnostics[:, RouterDiagnosticChannel.EXPERT_BIAS], selection_bias.expand(2, -1)
        )
        expected_load = expected_map.reshape(8, 2, 4).float().sum(dim=0) / 16
        torch.testing.assert_close(
            diagnostics[:, RouterDiagnosticChannel.ACTUAL_LOAD], expected_load
        )
        # The reported correction belongs to this batch, not the accumulated next-batch update.
        torch.testing.assert_close(bias_buffer, beta)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_router_forward_validates_diagnostics_during_no_grad_forward(self):
        self.router = self.router.cuda()
        self.router.config.sequence_parallel = True
        self.router.tp_group = _ProcessGroup(2)
        self.router.cp_group = _ProcessGroup(2)
        hidden_states = torch.randn((32, 2, self.router.config.hidden_size)).cuda().bfloat16()

        with (
            capture_tensor_observations(lambda *args: None, frozenset({"router_diagnostics"})),
            torch.no_grad(),
            pytest.raises(NotImplementedError, match="complete local sequences"),
        ):
            self.router(hidden_states)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not torch.cuda.is_available() or not HAVE_ROUTER_FUSION,
        reason="TE fused router ops not available",
    )
    @pytest.mark.parametrize("score_function", ["sigmoid", "softmax"])
    def test_router_forward_fusion_equivalence(self, score_function):
        with torch.no_grad():
            self.router = self.router.cuda()
            self.router.config.moe_router_score_function = score_function
            hidden_states = torch.randn((32, 2, self.router.config.hidden_size))
            hidden_states = hidden_states.cuda().bfloat16()

            # Unfused
            self.router.config.moe_router_fusion = False
            scores_ref, routing_ref = self.router(hidden_states)

            # Fused
            self.router.config.moe_router_fusion = True
            scores_fused, routing_fused = self.router(hidden_states)

            assert torch.equal(routing_ref, routing_fused), "Routing map mismatch"
            torch.testing.assert_close(scores_ref, scores_fused)
            # restore the config
            self.router.config.moe_router_fusion = False

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_aux_loss(self):
        self.sequential_mlp = self.sequential_mlp.cuda()

        # Without aux loss
        hidden_states = torch.randn((32, 2, self.router.config.hidden_size))
        hidden_states = hidden_states.cuda().bfloat16()
        out = self.sequential_mlp(hidden_states)[0]
        out.sum().mul_(0).backward()
        assert self.sequential_mlp.router.weight.grad.abs().sum() == 0

        # With aux loss
        self.transformer_config.moe_aux_loss_coeff = 1
        out = self.sequential_mlp(hidden_states)[0]
        out.sum().mul_(0).backward()
        assert self.sequential_mlp.router.weight.grad.abs().sum() > 0

        # With Z loss
        self.transformer_config.moe_aux_loss_coeff = 0
        self.transformer_config.moe_z_loss_coeff = 1
        self.sequential_mlp.router.weight.grad.fill_(0)
        out = self.sequential_mlp(hidden_states)[0]
        out.sum().mul_(0).backward()
        assert self.sequential_mlp.router.weight.grad.abs().sum() > 0

    @pytest.mark.internal
    @pytest.mark.parametrize("loss_type", ["aux_loss", "seq_aux_loss", "global_aux_loss"])
    @pytest.mark.parametrize("fused", [False, True])
    @pytest.mark.parametrize("with_history", [False, True])
    def test_aux_loss_with_entirely_padded_input(self, monkeypatch, loss_type, fused, with_history):
        """Zero valid tokens contribute finite zero auxiliary gradients, even with history."""
        if fused and (fused_moe_aux_loss is None or fused_compute_score_for_moe_aux_loss is None):
            pytest.skip("TE fused auxiliary-loss operators are unavailable")
        config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_load_balancing_type=loss_type,
            moe_aux_loss_coeff=0.001,
            moe_router_aux_loss_fusion=fused,
            moe_router_dtype="fp32",
            params_dtype=torch.float32,
            add_bias_linear=False,
        )
        losses = []
        compute_aux_loss = router_mod.switch_load_balancing_loss_func

        def record_aux_loss(*args, **kwargs):
            loss = compute_aux_loss(*args, **kwargs)
            losses.append(loss.detach())
            return loss

        monkeypatch.setattr(router_mod, "switch_load_balancing_loss_func", record_aux_loss)
        router = TopKRouter(config, pg_collection=get_default_pg_collection()).cuda()
        hidden_states = torch.randn(8, 2, 16, device="cuda", requires_grad=True)
        if with_history:
            probs, _ = router(hidden_states)
            # Isolate the attached auxiliary gradient from the routing output loss.
            (probs.sum() * 0).backward()
            assert torch.isfinite(router.weight.grad).all()
            assert torch.count_nonzero(router.weight.grad) > 0
            router.zero_grad(set_to_none=True)
            hidden_states.grad = None
        previous_counts = (
            router.global_tokens_per_expert.clone() if loss_type == "global_aux_loss" else None
        )
        padding_mask = torch.ones(8, 2, dtype=torch.bool, device="cuda")
        probs, _ = router(hidden_states, padding_mask=padding_mask)
        (probs.sum() * 0).backward()
        assert len(losses) == (2 if with_history else 1)
        torch.testing.assert_close(losses[-1], torch.zeros_like(losses[-1]))
        torch.testing.assert_close(router.weight.grad, torch.zeros_like(router.weight.grad))
        torch.testing.assert_close(hidden_states.grad, torch.zeros_like(hidden_states.grad))
        if previous_counts is not None:
            torch.testing.assert_close(router.global_tokens_per_expert, previous_counts)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("router_fusion", [False, True])
    def test_router_with_padding_mask(self, router_fusion):
        """Test that the padding mask leaves HybridEP routing unchanged: the router only feeds
        the mask to the losses, dropless HybridEP excludes padded rows in the dispatcher."""
        if router_fusion and not HAVE_ROUTER_FUSION:
            pytest.skip("TE fused router ops not available")
        self.router = self.router.cuda()
        self.router.config.moe_router_fusion = router_fusion
        self.router.config.moe_token_dispatcher_type = "flex"
        self.router.config.moe_flex_dispatcher_backend = "hybridep"
        self.router.config.moe_hybridep_routing_map_mode = "bool"
        seq_len = 32
        batch_size = 2
        hidden_size = self.router.config.hidden_size

        # Create input with shape [seq_len, batch_size, hidden_size]
        hidden_states = torch.randn((seq_len, batch_size, hidden_size)).cuda().bfloat16()

        # Create padding mask: first half valid, second half padding
        # padding_mask shape: [seq_len, batch_size]
        # Convention: True = padding (exclude), False = valid (include)
        padding_mask = torch.zeros((seq_len, batch_size), dtype=torch.bool, device='cuda')
        padding_mask[seq_len // 2 :, :] = True  # Second half is padding

        # Test forward pass with padding mask
        with torch.no_grad():
            probs_with_mask, routing_map_with_mask = self.router(
                hidden_states, padding_mask=padding_mask
            )

            # Test forward pass without padding mask (only valid tokens)
            hidden_states_valid = hidden_states[: seq_len // 2, :, :]
            probs_without_mask, routing_map_without_mask = self.router(hidden_states_valid)

            # The valid part of routing with mask should match routing without mask
            probs_valid_part = probs_with_mask.reshape(seq_len, batch_size, -1)[
                : seq_len // 2, :, :
            ]
            probs_valid_part = probs_valid_part.reshape(-1, probs_valid_part.shape[-1])

            # Check that shapes are as expected
            assert probs_with_mask.shape == (
                seq_len * batch_size,
                self.router.config.num_moe_experts,
            )
            assert routing_map_with_mask.shape == (
                seq_len * batch_size,
                self.router.config.num_moe_experts,
            )

            # Padded rows stay routed (top-k routes with nonzero weights) like any other row.
            padding_rows = padding_mask.reshape(-1)
            topk = self.router.config.moe_router_topk
            assert torch.all(routing_map_with_mask[padding_rows].sum(dim=-1) == topk)
            assert torch.all(torch.count_nonzero(probs_with_mask[padding_rows], dim=-1) == topk)

            # Verify that probs for valid tokens are similar
            assert torch.equal(probs_valid_part, probs_without_mask)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not torch.cuda.is_available() or not HAVE_DENSE_ROUTER_FUSION,
        reason="TE dense fused router output is not available",
    )
    def test_hybridep_dense_routing_keeps_padding_rows_routed(self, monkeypatch):
        """The router does not drop padded rows for any dispatcher: dropless HybridEP excludes
        them itself in _HybridEPManager.setup_metadata. Here the mask only feeds the losses."""
        monkeypatch.setattr(router_module, "HAVE_HYBRIDEP_DENSE_ROUTING", True)
        self.router = self.router.cuda()
        self.router.config.moe_router_fusion = True
        self.router.config.moe_token_dispatcher_type = "flex"
        self.router.config.moe_flex_dispatcher_backend = "hybridep"
        self.router.config.moe_hybridep_routing_map_mode = "indices"
        hidden_states = torch.randn(
            (8, 2, self.router.config.hidden_size), device="cuda", dtype=torch.bfloat16
        )
        padding_mask = torch.zeros((8, 2), dtype=torch.bool, device="cuda")
        padding_mask[4:, :] = True

        with torch.no_grad():
            probs, routing_map = self.router(hidden_states, padding_mask=padding_mask)
            probs_no_mask, routing_map_no_mask = self.router(hidden_states)

        assert routing_map.dtype == torch.int16
        assert routing_map.shape == (16, self.router.config.moe_router_topk)
        assert torch.all(routing_map >= 0)
        assert torch.equal(routing_map, routing_map_no_mask)
        torch.testing.assert_close(probs, probs_no_mask)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "dispatcher,backend,capacity_factor,rank_capacity_factor",
        [
            ("allgather", "deepep", None, None),
            ("alltoall", "deepep", None, None),
            ("flex", "deepep", None, None),
            ("flex", "deepepv2", None, None),
            ("flex", "hybridep", 1.0, None),
            ("flex", "hybridep", None, 1.0),
            ("flex", "hybridep", None, None),
        ],
    )
    def test_padding_mask_never_changes_routes(
        self, dispatcher, backend, capacity_factor, rank_capacity_factor
    ):
        """The router keeps every route regardless of dispatcher; the padding mask only feeds the
        losses and the expert-bias update. Dropless HybridEP excludes padded rows in its own
        token dispatcher, not here."""
        self.router = self.router.cuda()
        self.router.config.moe_token_dispatcher_type = dispatcher
        self.router.config.moe_flex_dispatcher_backend = backend
        self.router.config.moe_expert_capacity_factor = capacity_factor
        self.router.config.moe_expert_rank_capacity_factor = rank_capacity_factor
        hidden_states = torch.randn(
            (16, 2, self.router.config.hidden_size), device="cuda", dtype=torch.bfloat16
        )
        padding_mask = torch.zeros((16, 2), dtype=torch.bool, device="cuda")
        padding_mask[8:, :] = True

        with torch.no_grad():
            probs_with_mask, routing_map_with_mask = self.router(
                hidden_states, padding_mask=padding_mask
            )
            probs_without_mask, routing_map_without_mask = self.router(hidden_states)

        torch.testing.assert_close(probs_with_mask, probs_without_mask)
        assert torch.equal(routing_map_with_mask, routing_map_without_mask)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("with_padding_mask", [False, True])
    def test_expert_bias_token_counts_with_padding_mask(self, with_padding_mask):
        """Test expert-bias counts in grad-enabled masked and unmasked forwards."""
        config = dataclasses.replace(
            self.transformer_config,
            moe_router_enable_expert_bias=True,
            moe_router_load_balancing_type="none",
            moe_router_score_function="sigmoid",
        )
        submodules = get_submodules(
            get_gpt_layer_local_submodules(
                num_experts=config.num_moe_experts, moe_grouped_gemm=False
            ).mlp
        )
        assert isinstance(submodules, MoESubmodules)
        router = cast(Router, MoELayer(config, submodules).router).cuda().train()

        seq_len = 5
        batch_size = 2
        hidden_states = torch.randn(
            (seq_len, batch_size, config.hidden_size),
            dtype=torch.bfloat16,
            device="cuda",
            requires_grad=True,
        )
        assert seq_len * batch_size != config.num_moe_experts
        padding_mask = None
        if with_padding_mask:
            padding_mask = torch.zeros((seq_len, batch_size), dtype=torch.bool, device="cuda")
            padding_mask[-2:, 0] = True

        probs, routing_map = router(hidden_states, padding_mask=padding_mask)
        valid_routing_map = routing_map
        if padding_mask is not None:
            valid_routing_map = routing_map[~padding_mask.reshape(-1)]

        expected_tokens_per_expert = valid_routing_map.sum(dim=0)
        torch.testing.assert_close(
            router.local_tokens_per_expert,
            expected_tokens_per_expert.to(router.local_tokens_per_expert.dtype),
        )
        expected_valid_tokens = seq_len * batch_size
        if padding_mask is not None:
            expected_valid_tokens -= padding_mask.sum().item()
        assert (
            router.local_tokens_per_expert.sum() == expected_valid_tokens * config.moe_router_topk
        )

        probs.sum().backward()
        assert hidden_states.grad is not None
        assert hidden_states.grad.isfinite().all()
        assert router.weight.grad is not None
        assert router.weight.grad.isfinite().all()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_router_dtype(self):
        self.router = self.router.cuda()
        self.sequential_mlp = self.sequential_mlp.cuda()
        hidden_states = torch.randn((32, 2, self.router.config.hidden_size), dtype=torch.bfloat16)
        hidden_states = hidden_states.cuda()

        # Test with default setting (bf16)
        self.router.config.moe_router_dtype = None
        with torch.no_grad():
            scores, routing_map = self.router(hidden_states)
            out = self.sequential_mlp(hidden_states)
            assert scores.dtype == torch.bfloat16, "Router output should be bf16 by default"
            assert out[0].dtype == torch.bfloat16

        # Test with fp32 enabled
        self.router.config.moe_router_dtype = 'fp32'
        with torch.no_grad():
            scores, routing_map = self.router(hidden_states)
            out = self.sequential_mlp(hidden_states)
            assert scores.dtype == torch.float32, "Router output should be fp32 when enabled"
            assert out[0].dtype == torch.bfloat16
            self.sequential_mlp.config.moe_token_dispatcher_type = "alltoall"
            out = self.sequential_mlp(hidden_states)
            assert out[0].dtype == torch.bfloat16
            self.sequential_mlp.config.moe_token_dispatcher_type = "allgather"

        # Test with fp64 enabled
        self.router.config.moe_router_dtype = 'fp64'
        with torch.no_grad():
            scores, routing_map = self.router(hidden_states)
            out = self.sequential_mlp(hidden_states)
            assert scores.dtype == torch.float64, "Router output should be fp64 when enabled"
            assert out[0].dtype == torch.bfloat16

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_force_load_balancing(self):
        hidden_states = torch.randn(
            (32, 2, self.router.config.hidden_size), device="cuda", dtype=torch.bfloat16
        )
        hidden_states.requires_grad = True

        # First forward pass with normal routing
        normal_scores, normal_routing_map = self.router(hidden_states)

        # Second forward pass with force load balancing
        self.router.config.moe_router_force_load_balancing = True
        force_scores, force_routing_map = self.router(hidden_states)

        assert normal_scores.shape == force_scores.shape
        assert normal_routing_map.shape == force_routing_map.shape
        assert torch.equal(normal_scores, force_scores) == False

        # Backward pass for force load balancing
        self.router.zero_grad()
        force_scores.sum().backward()
        assert hidden_states.grad is not None
        assert self.router.weight.grad.norm() > 0

        self.router.config.moe_router_force_load_balancing = False

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("capacity_factor", [None, 1.0, 2.0])
    @pytest.mark.parametrize("drop_policy", ["probs", "position"])
    @pytest.mark.parametrize("pad_to_capacity", [True, False])
    def test_token_dropping(self, capacity_factor, drop_policy, pad_to_capacity):
        if capacity_factor is None and pad_to_capacity:
            pytest.skip("Capacity factor is None, so no token dropping should be applied")

        num_tokens = 32
        self.router = self.router.cuda()
        self.router.config.moe_expert_capacity_factor = capacity_factor
        self.router.config.moe_token_drop_policy = drop_policy
        self.router.config.moe_pad_expert_input_to_capacity = pad_to_capacity

        hidden_states = torch.randn(
            (num_tokens, self.router.config.hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        hidden_states.requires_grad = True
        probs, routing_map = self.router(hidden_states)

        if capacity_factor is not None:
            if pad_to_capacity:
                assert (
                    routing_map.sum().item()
                    == num_tokens * self.router.config.moe_router_topk * capacity_factor
                )
            else:
                assert (
                    routing_map.sum().item()
                    <= num_tokens * self.router.config.moe_router_topk * capacity_factor
                )
        else:
            assert routing_map.sum().item() == num_tokens * self.router.config.moe_router_topk

        # restore the config
        self.router.config.moe_expert_capacity_factor = None
        self.router.config.moe_token_drop_policy = "probs"
        self.router.config.moe_pad_expert_input_to_capacity = False


class TestGroupLimitedRouter:
    def setup_method(self, method):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=8,
            context_parallel_size=1,
        )
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        print("done intializing")

        num_moe_experts = 16
        self.transformer_config = TransformerConfig(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=8,
            context_parallel_size=1,
            num_moe_experts=num_moe_experts,
            moe_router_topk=4,
            moe_router_group_topk=2,
            moe_router_num_groups=8,
            moe_router_pre_softmax=True,
            moe_router_load_balancing_type="aux_loss",
            moe_aux_loss_coeff=0,
            moe_router_dtype='fp32',
            moe_token_dispatcher_type="alltoall",
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
        )

        # init MoE layer
        submodules = get_submodules(
            get_gpt_layer_local_submodules(num_experts=num_moe_experts, moe_grouped_gemm=False).mlp
        )
        assert isinstance(submodules, MoESubmodules)
        self.moe_layer = MoELayer(self.transformer_config, submodules).cuda()
        self.router = cast(Router, self.moe_layer.router)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def test_constructor(self):
        assert isinstance(self.router, Router)

        num_weights = sum([p.numel() for p in self.router.parameters()])
        assert (
            num_weights
            == self.transformer_config.hidden_size * self.transformer_config.num_moe_experts
        ), num_weights

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("moe_router_group_topk,moe_router_num_groups", [(3, 8), (2, 4)])
    @pytest.mark.parametrize("moe_router_pre_softmax", [(True), (False)])
    @pytest.mark.parametrize("score_function", ["sigmoid", "softmax"])
    def test_router_forward(
        self, moe_router_group_topk, moe_router_num_groups, moe_router_pre_softmax, score_function
    ):
        with torch.no_grad():
            self.router.config.moe_router_group_topk = moe_router_group_topk
            self.router.config.moe_router_num_groups = moe_router_num_groups
            self.router.config.moe_router_pre_softmax = moe_router_pre_softmax
            self.router.config.moe_router_score_function = score_function
            if moe_router_pre_softmax:
                self.router.config.moe_router_topk_scaling_factor = 16.0

            seq_len = 128
            batch_size = 4
            num_tokens = seq_len * batch_size
            # hidden_states shape: [seq_len, batch_size, hidden_size]
            hidden_states = (
                torch.randn((seq_len, batch_size, self.router.config.hidden_size)).cuda().bfloat16()
            )
            scores, routing_map = self.router(hidden_states)
            assert scores.shape == (num_tokens, self.router.config.num_moe_experts), scores.shape
            assert routing_map.shape == (
                num_tokens,
                self.router.config.num_moe_experts,
            ), routing_map.shape

            group_routing_map = (
                routing_map.reshape(num_tokens, moe_router_num_groups, -1).max(dim=-1).values
            )
            assert torch.all(group_routing_map.sum(dim=-1) <= moe_router_group_topk)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not torch.cuda.is_available() or not HAVE_ROUTER_FUSION,
        reason="TE fused router ops not available",
    )
    @pytest.mark.parametrize("score_function", ["sigmoid", "softmax"])
    def test_router_forward_fusion_equivalence(self, score_function):
        with torch.no_grad():
            self.router = self.router.cuda()
            self.router.score_function = score_function
            seq_len = 32
            batch_size = 4
            hidden_states = torch.randn((seq_len, batch_size, self.router.config.hidden_size))
            hidden_states = hidden_states.cuda().bfloat16()

            # Unfused
            self.router.config.moe_router_fusion = False
            scores_ref, routing_ref = self.router(hidden_states)

            # Fused
            self.router.config.moe_router_fusion = True
            scores_fused, routing_fused = self.router(hidden_states)

            assert torch.equal(routing_ref, routing_fused), "Routing map mismatch"
            torch.testing.assert_close(scores_ref, scores_fused)
            # restore the config
            self.router.config.moe_router_fusion = False


class TestAuxLossFreeTop2Router:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=8)
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        print("done intializing")
        num_moe_experts = 8
        self.transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            num_moe_experts=num_moe_experts,
            use_cpu_initialization=True,
            expert_model_parallel_size=8,
            moe_router_load_balancing_type="none",  # No aux loss
            moe_router_score_function="sigmoid",  # Using sigmoid scoring
            moe_router_enable_expert_bias=True,  # Enable expert bias
            moe_router_bias_update_rate=0.1,  # Set bias update rate
            moe_router_topk=2,
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
        )
        submodules = get_submodules(
            get_gpt_layer_local_submodules(num_experts=num_moe_experts, moe_grouped_gemm=False).mlp
        )
        assert isinstance(submodules, MoESubmodules)
        self.moe_layer = MoELayer(self.transformer_config, submodules)
        self.router = cast(Router, self.moe_layer.router)
        assert self.router.expert_bias is not None
        assert self.router.local_tokens_per_expert is not None

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_router_forward_aux_free(self):
        hidden_states = torch.randn((32, 2, self.router.config.hidden_size))
        hidden_states = hidden_states.cuda().bfloat16()
        self.router = self.router.cuda()

        # First forward pass
        initial_bias = self.router.expert_bias.clone()
        scores1, indices1 = self.router(hidden_states)
        initial_tokens = self.router.local_tokens_per_expert.clone()
        updated_bias = get_updated_expert_bias(
            self.router.local_tokens_per_expert,
            self.router.expert_bias,
            self.router.config.moe_router_bias_update_rate,
        )

        # Verify expert bias was updated
        assert not torch.equal(initial_bias, updated_bias), "Expert bias should be updated"

        # Basic output checks
        assert scores1.shape == (64, 8), "Router scores shape mismatch"
        assert indices1.shape == (64, 8), "Router indices shape mismatch"

        # Print some debug info
        print("Updated bias after first forward pass:", updated_bias)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("deterministic", [False, True])
    def test_dense_expert_bias_token_counts(self, deterministic):
        self.router = self.router.cuda()
        self.router.local_tokens_per_expert.zero_()
        topk_indices = torch.tensor(
            [[0, 3], [1, 4], [0, 7], [2, 5]], device="cuda", dtype=torch.int16
        )
        padding_mask = torch.tensor([False, True, False, False], device="cuda")

        previous_deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(deterministic)
        try:
            self.router._apply_expert_bias(topk_indices, padding_mask=padding_mask)
        finally:
            torch.use_deterministic_algorithms(previous_deterministic)

        expected = torch.tensor([2, 0, 1, 1, 0, 1, 0, 1], device="cuda", dtype=torch.int64)
        torch.testing.assert_close(self.router.local_tokens_per_expert, expected)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not torch.cuda.is_available() or not HAVE_DENSE_ROUTER_FUSION,
        reason="TE dense fused router output is not available",
    )
    def test_fused_dense_routing_with_expert_bias(self):
        self.router = self.router.cuda()
        self.router.config.moe_router_fusion = True
        self.router.config.moe_token_dispatcher_type = "flex"
        self.router.config.moe_flex_dispatcher_backend = "deepep"
        self.router.local_tokens_per_expert.zero_()
        self.router.expert_bias.copy_(
            torch.arange(self.router.config.num_moe_experts, device="cuda", dtype=torch.float32)
        )
        hidden_states = torch.randn(
            (4, 2, self.router.config.hidden_size), device="cuda"
        ).bfloat16()
        padding_mask = torch.tensor(
            [[False, True], [False, False], [True, False], [False, False]], device="cuda"
        )

        _, topk_indices = self.router(hidden_states, padding_mask=padding_mask)

        assert topk_indices.dtype == torch.int64
        assert topk_indices.shape == (8, self.router.config.moe_router_topk)
        expected = torch.bincount(
            topk_indices[~padding_mask.reshape(-1)].reshape(-1),
            minlength=self.router.config.num_moe_experts,
        ).to(self.router.local_tokens_per_expert.dtype)
        torch.testing.assert_close(self.router.local_tokens_per_expert, expected)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not torch.cuda.is_available() or not HAVE_ROUTER_FUSION,
        reason="TE fused router ops not available",
    )
    @pytest.mark.parametrize("backend", ["deepep", "ncclep"])
    @pytest.mark.parametrize("dense_te_indices", [False, True])
    def test_flex_dense_backends_get_compact_probs_from_router(
        self, monkeypatch, backend, dense_te_indices
    ):
        """When TE emits dense indices (int64 [num_tokens, topk]) for the deepep/ncclep flex
        backends, the router pairs them with compact [num_tokens, topk] probs: the alltoall
        router's full-width probs gathered at the indices, bit for bit. Without dense indices the
        router returns the alltoall outputs."""
        if dense_te_indices and not HAVE_DENSE_ROUTER_FUSION:
            pytest.skip("TE dense fused router output is not available")
        monkeypatch.setattr(
            router_module, "fused_topk_with_score_function_supports_topk_indices", dense_te_indices
        )
        self.router = self.router.cuda()
        self.router.config.moe_router_fusion = True
        hidden_states = torch.randn(
            (4, 2, self.router.config.hidden_size), device="cuda"
        ).bfloat16()

        # Reference: the alltoall dispatcher path returns full-width probs and a bool map.
        self.router.config.moe_token_dispatcher_type = "alltoall"
        with torch.no_grad():
            full_probs, bool_map = self.router(hidden_states)

        self.router.config.moe_token_dispatcher_type = "flex"
        self.router.config.moe_flex_dispatcher_backend = backend
        self.router.config.moe_expert_capacity_factor = None
        with torch.no_grad():
            probs, routing_map = self.router(hidden_states)

        topk = self.router.config.moe_router_topk
        if dense_te_indices:
            assert routing_map.dtype == torch.int64
            assert routing_map.shape == (8, topk)
            assert bool_map.gather(1, routing_map).all()
            assert torch.equal(probs, full_probs.gather(1, routing_map))
        else:
            assert routing_map.dtype == torch.bool
            assert torch.equal(routing_map, bool_map)
            assert torch.equal(probs, full_probs)

    def test_expert_bias_ignores_2d_padding_mask(self):
        self.router = self.router.cuda()
        routing_map = torch.tensor(
            [
                [True, False, False, False, False, False, False, False],
                [False, True, False, False, False, False, False, False],
                [False, False, True, False, False, False, False, False],
                [False, False, False, True, False, False, False, False],
                [False, False, False, False, True, False, False, False],
                [False, False, False, False, False, True, False, False],
            ],
            device="cuda",
        )
        padding_mask = torch.tensor([[False, True, False], [True, False, True]], device="cuda")
        self.router.local_tokens_per_expert.zero_()

        self.router._apply_expert_bias(routing_map, padding_mask)

        expected = routing_map[~padding_mask.reshape(-1)].sum(dim=0)
        assert torch.equal(self.router.local_tokens_per_expert, expected)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_expert_bias_update_preserves_large_integer_count_ordering(self):
        counts = torch.tensor([2**24 + 1, 2**24], dtype=torch.int64, device="cuda")
        bias = torch.zeros(2, dtype=torch.float32, device="cuda")

        updated_bias = get_updated_expert_bias(
            counts, bias, self.router.config.moe_router_bias_update_rate
        )

        expected = torch.tensor([-0.1, 0.1], dtype=torch.float32, device="cuda")
        torch.testing.assert_close(updated_bias, expected)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_expert_bias_token_counts_survive_float16_module(self):
        wrapped = Float16Module(self.transformer_config, self.moe_layer.cuda())
        router = cast(Router, wrapped.module.router)

        assert router.local_tokens_per_expert.dtype == torch.int64

    @pytest.mark.internal
    @pytest.mark.skipif(
        not torch.cuda.is_available() or not HAVE_ROUTER_FUSION,
        reason="TE fused router ops not available",
    )
    @pytest.mark.parametrize("score_function", ["sigmoid", "softmax"])
    def test_router_forward_fusion_equivalence(self, score_function):
        with torch.no_grad():
            # Build two fresh routers to avoid bias update interference
            submodules = get_submodules(
                get_gpt_layer_local_submodules(
                    num_experts=self.transformer_config.num_moe_experts, moe_grouped_gemm=False
                ).mlp
            )
            assert isinstance(submodules, MoESubmodules)
            moe_layer_ref = MoELayer(self.transformer_config, submodules)
            moe_layer_fused = MoELayer(self.transformer_config, submodules)
            router_ref = moe_layer_ref.router.cuda()
            router_fused = moe_layer_fused.router.cuda()

            # Ensure identical initial parameters/state
            router_fused.weight.copy_(router_ref.weight)
            expert_bias_sample = torch.randn_like(router_ref.expert_bias)
            router_ref.expert_bias.copy_(expert_bias_sample)
            router_fused.expert_bias.copy_(expert_bias_sample)

            router_ref.config.moe_router_score_function = score_function
            router_fused.config.moe_router_score_function = score_function

            hidden_states = torch.randn((32, 2, router_ref.config.hidden_size))
            hidden_states = hidden_states.cuda().bfloat16()

            # Unfused
            router_ref.config.moe_router_fusion = False
            scores_ref, routing_ref = router_ref(hidden_states)

            # Fused
            router_fused.config.moe_router_fusion = True
            scores_fused, routing_fused = router_fused(hidden_states)

            assert torch.equal(routing_ref, routing_fused)
            torch.testing.assert_close(scores_ref, scores_fused)


HAVE_FUSED_AUX_SCORES = HAVE_DENSE_ROUTER_FUSION and (
    moe_utils.fused_topk_with_aux_loss_scores is not None
)


def _float_bits(t: torch.Tensor) -> torch.Tensor:
    """Bit pattern of a floating-point tensor, so that equality also distinguishes -0 and +0."""
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _flex_preprocess(backend, routing_map, probs, num_experts, tp_size=1, ep_size=1):
    """The eager 'deepep' / 'ncclep' dispatch preprocessing (MoEFlexTokenDispatcher's
    _initialize_metadata, then the backend manager's setup_metadata) for dense indices.
    Returns the manager's (token_indices, token_probs)."""
    dispatcher = SimpleNamespace(
        tp_size=tp_size,
        ep_size=ep_size,
        num_local_experts=num_experts // ep_size,
        config=SimpleNamespace(moe_flex_dispatcher_backend=backend),
    )
    init = token_dispatcher_module.MoEFlexTokenDispatcher._initialize_metadata
    routing_map, probs = init(dispatcher, routing_map, probs)
    manager_cls = {
        "deepep": token_dispatcher_module._DeepepManager,
        "ncclep": token_dispatcher_module._NCCLEPManager,
    }[backend]
    manager = SimpleNamespace(capacity_factor=None)
    manager_cls.setup_metadata(manager, routing_map, probs)
    return manager.token_indices, manager.token_probs


def _previous_full_width_routes(full_probs, indices, num_experts, tp_size=1, ep_size=1):
    """The per-route weights of the previous layout, where dense indices came with full-width
    probs: the dispatcher expanded the probs like a bool map and the manager gathered them at
    the expanded indices. Returns (token_indices, token_probs)."""
    num_tokens = indices.shape[0]
    num_local_experts = num_experts // ep_size
    topk_indices = indices.long()
    tp_idx = torch.arange(tp_size, device=indices.device).view(1, 1, tp_size)
    expanded_indices = (
        (topk_indices // num_local_experts).unsqueeze(-1) * tp_size + tp_idx
    ) * num_local_experts + (topk_indices % num_local_experts).unsqueeze(-1)
    expanded_indices = expanded_indices.reshape(num_tokens, -1)
    expanded_probs = (
        full_probs.reshape(num_tokens, ep_size, 1, num_local_experts)
        .expand(-1, -1, tp_size, -1)
        .reshape(num_tokens, -1)
    )
    return expanded_indices, expanded_probs.gather(1, expanded_indices)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAVE_FUSED_AUX_SCORES,
    reason="TE fused_topk_with_aux_loss_scores is not available",
)
class TestFusedAuxScoresRouter:
    """moe_router_fused_aux_scores against moe_router_fusion + moe_router_aux_loss_fusion."""

    num_tokens = 4096

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        _set_random_seed(seed_=123, data_parallel_random_init=False)

    def teardown_method(self, method):
        get_moe_metrics_tracker().clear()
        Utils.destroy_model_parallel()

    def _router(self, **overrides):
        kwargs = dict(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=256,
            moe_router_topk=8,
            moe_router_num_groups=8,
            moe_router_group_topk=4,
            moe_router_score_function="sigmoid",
            moe_router_topk_scaling_factor=2.5,
            moe_router_enable_expert_bias=True,
            moe_router_load_balancing_type="seq_aux_loss",
            moe_aux_loss_coeff=1e-3,
            moe_router_fusion=True,
            moe_router_aux_loss_fusion=True,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="ncclep",
            deterministic_mode=True,
            use_cpu_initialization=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
        )
        kwargs.update(overrides)
        config = TransformerConfig(**kwargs)
        router = TopKRouter(
            config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        router.set_layer_number(1)
        if router.expert_bias is not None:
            with torch.no_grad():
                router.expert_bias.copy_(0.02 * torch.randn_like(router.expert_bias))
        # Count the calls that take the fused path.
        router.fused_calls = []
        fused_routing = router._fused_aux_scores_routing

        def counted_fused_routing(*args, **kwargs):
            router.fused_calls.append(True)
            return fused_routing(*args, **kwargs)

        router._fused_aux_scores_routing = counted_fused_routing
        return router

    def _reset(self, router):
        router.fused_calls.clear()
        router.zero_grad(set_to_none=True)
        if router.local_tokens_per_expert is not None:
            router.local_tokens_per_expert.zero_()
        router.reset_global_aux_loss_tracker()

    def _run(self, router, hidden, grad_probs, fused):
        """One training forward/backward; returns the dispatcher-side per-route weights."""
        router.config.moe_router_fused_aux_scores = fused
        self._reset(router)
        x = hidden.detach().clone().requires_grad_(True)
        probs, routing_map = router(x)
        topk = router.topk
        assert router.fused_calls == [True] * fused
        assert routing_map.dtype == torch.int64 and routing_map.shape == (self.num_tokens, topk)
        # Both paths pair the dense indices with compact probs.
        assert probs.shape == (self.num_tokens, topk)
        if fused:
            assert probs.dtype == torch.float32
        # The deepep / ncclep dispatch casts the probs to float32.
        route_probs = probs.float()
        (route_probs * grad_probs).sum().backward()
        return (
            route_probs.detach(),
            routing_map,
            x.grad,
            router.weight.grad.clone(),
            (
                router.local_tokens_per_expert.clone()
                if router.local_tokens_per_expert is not None
                else None
            ),
        )

    @pytest.mark.parametrize("backend", ["deepep", "ncclep"])
    @pytest.mark.parametrize(
        "balancing",
        ["seq_aux_loss", "aux_loss", "global_aux_loss", "none", ["aux_loss", "seq_aux_loss"]],
        ids=["seq_aux_loss", "aux_loss", "global_aux_loss", "none", "aux+seq_aux"],
    )
    @pytest.mark.parametrize("router_dtype", [None, "fp32"])
    @pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "ungrouped"])
    def test_matches_unfused_router(self, backend, balancing, router_dtype, grouped):
        coeff = [1e-3, 2e-3] if isinstance(balancing, list) else 1e-3
        router = self._router(
            moe_flex_dispatcher_backend=backend,
            moe_router_load_balancing_type=balancing,
            moe_aux_loss_coeff=coeff,
            moe_router_dtype=router_dtype,
            moe_router_num_groups=8 if grouped else None,
            moe_router_group_topk=4 if grouped else None,
        )
        hidden = torch.randn(self.num_tokens, 1, 64, device="cuda", dtype=torch.bfloat16)
        grad_probs = torch.randn(self.num_tokens, 8, device="cuda")
        ref = self._run(router, hidden, grad_probs, fused=False)
        out = self._run(router, hidden, grad_probs, fused=True)
        assert torch.equal(_float_bits(out[0]), _float_bits(ref[0]))
        assert torch.equal(out[1], ref[1])
        assert torch.equal(_float_bits(out[2]), _float_bits(ref[2]))
        assert torch.equal(_float_bits(out[3]), _float_bits(ref[3]))
        assert torch.equal(out[4], ref[4])

    @pytest.mark.parametrize(
        "overrides",
        [
            dict(num_moe_experts=64, moe_router_num_groups=None, moe_router_group_topk=None),
            dict(num_moe_experts=64, moe_router_num_groups=8, moe_router_group_topk=4),
            dict(
                num_moe_experts=64,
                moe_router_topk=4,
                moe_router_score_function="softmax",
                moe_router_topk_scaling_factor=None,
                moe_router_num_groups=None,
                moe_router_group_topk=None,
                moe_router_enable_expert_bias=False,
            ),
        ],
        ids=["sigmoid_64e_top8", "sigmoid_64e_top8_grouped", "softmax_64e_top4"],
    )
    def test_matches_unfused_router_other_configs(self, overrides):
        """Router configurations other than DeepSeek-V3 also take the fused path (TE composes
        them from its separate kernels) and match the unfused router bit for bit."""
        router = self._router(**overrides)
        hidden = torch.randn(self.num_tokens, 1, 64, device="cuda", dtype=torch.bfloat16)
        grad_probs = torch.randn(self.num_tokens, router.topk, device="cuda")
        ref = self._run(router, hidden, grad_probs, fused=False)
        out = self._run(router, hidden, grad_probs, fused=True)
        assert torch.equal(_float_bits(out[0]), _float_bits(ref[0]))
        assert torch.equal(out[1], ref[1])
        assert torch.equal(_float_bits(out[2]), _float_bits(ref[2]))
        assert torch.equal(_float_bits(out[3]), _float_bits(ref[3]))
        assert (out[4] is None and ref[4] is None) or torch.equal(out[4], ref[4])

    def test_aux_loss_metric_matches_unfused_router(self):
        router = self._router()
        hidden = torch.randn(self.num_tokens, 1, 64, device="cuda", dtype=torch.bfloat16)
        grad_probs = torch.randn(self.num_tokens, 8, device="cuda")
        values = []
        for fused in (False, True):
            get_moe_metrics_tracker().clear()
            self._run(router, hidden, grad_probs, fused=fused)
            values.append(
                get_moe_metrics_tracker().metrics["seq_load_balancing_loss"].values.clone()
            )
        assert torch.equal(values[0], values[1])

    @pytest.mark.parametrize("backend", ["deepep", "ncclep"])
    @pytest.mark.parametrize("router_dtype", [None, "fp32"])
    @pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
    def test_route_weights_match_previous_full_width_layout(self, backend, router_dtype, fused):
        """The dispatched per-route weights, and the input and router-weight gradients, are bit
        for bit those of the previous layout, where the unfused router returned full-width probs
        next to the dense indices and the manager gathered the weights."""
        router = self._router(moe_flex_dispatcher_backend=backend, moe_router_dtype=router_dtype)
        num_experts = router.config.num_moe_experts
        hidden = torch.randn(self.num_tokens, 1, 64, device="cuda", dtype=torch.bfloat16)
        grad_probs = torch.randn(self.num_tokens, router.topk, device="cuda")

        def run(previous_layout):
            router.config.moe_router_fused_aux_scores = fused and not previous_layout
            self._reset(router)
            x = hidden.detach().clone().requires_grad_(True)
            if previous_layout:
                # The unfused router before compact probs: full-width probs, dense indices.
                router._compact_route_probs = lambda dense_output: False
            try:
                probs, routing_map = router(x)
            finally:
                router.__dict__.pop("_compact_route_probs", None)
            if previous_layout:
                assert probs.shape == (self.num_tokens, num_experts)
                indices, route_probs = _previous_full_width_routes(probs, routing_map, num_experts)
            else:
                assert router.fused_calls == [True] * fused
                assert probs.shape == (self.num_tokens, router.topk)
                indices, route_probs = _flex_preprocess(backend, routing_map, probs, num_experts)
            # The deepep / ncclep dispatch casts the weights to float32.
            route_probs = route_probs.float()
            (route_probs * grad_probs).sum().backward()
            return indices, route_probs.detach(), x.grad, router.weight.grad.clone()

        ref = run(previous_layout=True)
        out = run(previous_layout=False)
        assert torch.equal(out[0], ref[0])
        for actual, expected in zip(out[1:], ref[1:]):
            assert torch.equal(_float_bits(actual), _float_bits(expected))

    @pytest.mark.parametrize(
        "case", ["padding_mask", "bsz2_seq_aux_loss", "eval", "no_grad", "alltoall"]
    )
    def test_falls_back_to_unfused_path(self, case):
        overrides = {}
        if case == "alltoall":
            # 'ncclep' requires the flex dispatcher; deepep is a no-op setting under alltoall.
            overrides = dict(
                moe_token_dispatcher_type="alltoall", moe_flex_dispatcher_backend="deepep"
            )
        router = self._router(moe_router_fused_aux_scores=True, **overrides)
        bsz = 2 if case == "bsz2_seq_aux_loss" else 1
        hidden = torch.randn(256 // bsz, bsz, 64, device="cuda", dtype=torch.bfloat16)
        kwargs = {}
        if case == "padding_mask":
            kwargs["padding_mask"] = torch.zeros(bsz, 256 // bsz, dtype=torch.bool, device="cuda")
        if case == "eval":
            router.eval()
        context = torch.no_grad() if case == "no_grad" else nullcontext()
        with context:
            probs, routing_map = router(hidden, **kwargs)
        assert not router.fused_calls
        if case == "alltoall":
            assert routing_map.dtype == torch.bool
            assert probs.shape == (256, router.config.num_moe_experts)
        else:
            # The unfused path gives the flex backend the same layout as the fused one.
            assert routing_map.dtype == torch.int64
            assert probs.shape == routing_map.shape == (256, router.topk)

    def test_pre_softmax_router_keeps_unfused_path(self):
        """TE's fused top-k has no pre-softmax option, so moe_router_pre_softmax keeps the unfused
        path, which also gives compact probs. With topk=1 and no scaling the selected expert's
        weight is then its softmax score (not 1), so the task loss gives the router a gradient."""
        router = self._router(
            moe_router_fused_aux_scores=True,
            num_moe_experts=64,
            moe_router_topk=1,
            moe_router_score_function="softmax",
            moe_router_pre_softmax=True,
            moe_router_topk_scaling_factor=None,
            moe_router_num_groups=None,
            moe_router_group_topk=None,
            moe_router_enable_expert_bias=False,
            moe_router_load_balancing_type="none",
            moe_aux_loss_coeff=0.0,
        )
        hidden = torch.randn(256, 1, 64, device="cuda", dtype=torch.bfloat16)
        probs, routing_map = router(hidden)
        assert not router.fused_calls
        assert probs.shape == routing_map.shape == (256, 1)
        assert (probs < 1).all()
        (probs.float() * torch.randn_like(probs, dtype=torch.float32)).sum().backward()
        assert router.weight.grad.abs().sum() > 0

    @pytest.mark.parametrize("backend", ["deepep", "ncclep"])
    def test_te_cuda_graph_of_router_without_preprocess(self, backend):
        """A transformer_engine CUDA graph of moe_router without moe_preprocess keeps the fused
        path. Replay hands the router outputs to the eager preprocessing as new tensors; the
        layout follows from the config, so the dispatched weights and the gradients equal those
        of the eager router."""
        te_pytorch = pytest.importorskip("transformer_engine.pytorch")
        router = self._router(
            moe_router_fused_aux_scores=True,
            moe_flex_dispatcher_backend=backend,
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=["moe_router"],
        )
        num_experts = router.config.num_moe_experts
        hidden = torch.randn(256, 1, 64, device="cuda", dtype=torch.bfloat16)
        grad_probs = torch.randn(256, router.topk, device="cuda")

        def run(module):
            router.zero_grad(set_to_none=True)
            x = hidden.detach().clone().requires_grad_(True)
            probs, routing_map = module(x)
            indices, route_probs = _flex_preprocess(backend, routing_map, probs, num_experts)
            route_probs = route_probs.float()
            (route_probs * grad_probs).sum().backward()
            return indices, route_probs.detach(), x.grad, router.weight.grad.clone()

        eager = run(router)
        assert router.fused_calls
        graphed_router = te_pytorch.make_graphed_callables(
            router, (hidden.detach().clone().requires_grad_(True),), num_warmup_iters=2
        )
        router.fused_calls.clear()
        replay = run(graphed_router)
        assert not router.fused_calls, "replay must not run the router eagerly"
        assert torch.equal(replay[0], eager[0])
        for actual, expected in zip(replay[1:], eager[1:]):
            assert torch.equal(_float_bits(actual), _float_bits(expected))

    def test_requires_router_fusion(self):
        with pytest.raises(ValueError, match="moe_router_fused_aux_scores requires"):
            self._router(moe_router_fused_aux_scores=True, moe_router_aux_loss_fusion=False)


@pytest.mark.parametrize("backend", ["deepep", "ncclep"])
@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("topk", [4, 8], ids=["topk4", "topk_eq_num_experts"])
def test_flex_dispatcher_compact_probs_match_previous_full_width_layout(backend, tp_size, topk):
    """Compact [tokens, topk] probs reach the deepep / ncclep managers as the per-route weights
    the managers used to gather from full-width probs, for any expert TP size and also with
    topk == num_experts and permuted indices; the gradient of the full-width probs is the same
    bit for bit."""
    num_tokens, num_experts, ep_size = 16, 8, 2
    generator = torch.Generator().manual_seed(0)
    dense = torch.rand(num_tokens, num_experts, generator=generator)
    indices = torch.stack(
        [torch.randperm(num_experts, generator=generator)[:topk] for _ in range(num_tokens)]
    )
    grad = torch.randn(num_tokens, topk * tp_size, generator=generator)

    previous_full = dense.clone().requires_grad_(True)
    ref_indices, ref_probs = _previous_full_width_routes(
        previous_full, indices, num_experts, tp_size, ep_size
    )
    (ref_probs * grad).sum().backward()

    full = dense.clone().requires_grad_(True)
    out_indices, out_probs = _flex_preprocess(
        backend, indices, full.gather(1, indices), num_experts, tp_size, ep_size
    )
    (out_probs * grad).sum().backward()

    assert out_indices.dtype == torch.int64
    assert torch.equal(out_indices, ref_indices)
    assert torch.equal(_float_bits(out_probs.detach()), _float_bits(ref_probs.detach()))
    assert torch.equal(_float_bits(full.grad), _float_bits(previous_full.grad))


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("router_dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_router_gating_linear(router_dtype):
    tols = dict(rtol=2.0e-2, atol=1.0e-3)

    ref_inp = torch.randn((4096, 7168), dtype=torch.bfloat16, device="cuda")
    ref_weight = torch.randn((256, 7168), dtype=torch.bfloat16, device="cuda")
    ref_inp.requires_grad = True
    ref_weight.requires_grad = True
    bwd_input = torch.randn((4096, 256), dtype=router_dtype, device="cuda")

    ref_output = torch.nn.functional.linear(ref_inp.to(router_dtype), ref_weight.to(router_dtype))
    ref_output.backward(bwd_input)

    inp = ref_inp.detach()
    weight = ref_weight.detach()
    inp.requires_grad = True
    weight.requires_grad = True
    bias = None
    output = router_gating_linear(inp, weight, bias, router_dtype)
    output.backward(bwd_input)

    assert output.dtype == router_dtype
    assert ref_inp.grad.dtype == ref_inp.dtype
    assert ref_weight.grad.dtype == ref_weight.dtype
    # Relax atol for float32: TE general_gemm produces results ~6.5e-3 away from
    # torch.nn.functional.linear, which exceeds the default 1e-3 atol.
    if router_dtype == torch.float32:
        tols = dict(rtol=2.0e-2, atol=1.0e-2)
    assert torch.allclose(output, ref_output, **tols)
    ref_inp_grad, ref_weight_grad = ref_inp.grad, ref_weight.grad
    if router_dtype == torch.float32:
        # The FP32 backward runs as split-BF16 GEMMs and is more accurate than an FP32 torch
        # reference, which NGC containers run as TF32 (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1).
        # Compare the gradients against FP64 instead.
        ref_inp_grad = (bwd_input.double() @ ref_weight.detach().double()).to(ref_inp.dtype)
        ref_weight_grad = (bwd_input.double().t() @ ref_inp.detach().double()).to(ref_weight.dtype)
    assert torch.allclose(inp.grad, ref_inp_grad, **tols)
    assert torch.allclose(weight.grad, ref_weight_grad, **tols)


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("router_dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_router_gating_linear_bias(router_dtype):
    tols = dict(rtol=2.0e-2, atol=1.0e-3)

    ref_inp = torch.randn((4096, 7168), dtype=router_dtype, device="cuda")
    ref_weight = torch.randn((256, 7168), dtype=router_dtype, device="cuda")
    ref_bias = torch.randn((256,), dtype=router_dtype, device="cuda")
    ref_inp.requires_grad = True
    ref_weight.requires_grad = True
    ref_bias.requires_grad = True
    bwd_input = torch.randn((4096, 256), dtype=router_dtype, device="cuda")

    ref_output = torch.nn.functional.linear(
        ref_inp.to(router_dtype), ref_weight.to(router_dtype), ref_bias.to(router_dtype)
    )
    ref_output.backward(bwd_input)

    inp = ref_inp.detach()
    weight = ref_weight.detach()
    bias = ref_bias.detach()
    inp.requires_grad = True
    weight.requires_grad = True
    bias.requires_grad = True
    output = router_gating_linear(inp, weight, bias, router_dtype)
    output.backward(bwd_input)

    assert output.dtype == router_dtype
    assert ref_inp.grad.dtype == ref_inp.dtype
    assert ref_weight.grad.dtype == ref_weight.dtype
    assert ref_bias.grad.dtype == ref_bias.dtype
    assert torch.allclose(output, ref_output, **tols)
    assert torch.allclose(inp.grad, ref_inp.grad, **tols)
    assert torch.allclose(weight.grad, ref_weight.grad, **tols)
    assert torch.allclose(bias.grad, ref_bias.grad, **tols)


def _round_to_tf32(x: torch.Tensor) -> torch.Tensor:
    """Round FP32 values to TF32 (10 explicit mantissa bits), round-to-nearest-even."""
    bits = x.float().contiguous().view(torch.int32)
    lsb = (bits >> 13) & 1
    bits = (bits + 0x0FFF + lsb) & ~0x1FFF
    return bits.view(torch.float32)


def _attach_main_grad(weight: torch.Tensor, init: torch.Tensor) -> torch.Tensor:
    """Give a leaf weight the attributes Megatron's DDP adds for gradient accumulation fusion."""
    weight.main_grad = init.clone()
    weight.grad_added_to_main_grad = False
    return weight


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(moe_utils.te_general_gemm is None, reason="TE general_gemm not available")
def test_router_gating_linear_fp32_backward_accuracy():
    """The BF16 hi/lo split backward is at least as accurate as the old TF32 one.

    The FP32 router used to up-cast x and W to FP32, which cuBLASLt runs as TF32, so the only
    rounded operand was grad_output (to TF32). The reference model of that path rounds
    grad_output to TF32 and does the math in FP64.
    """
    torch.manual_seed(1234)
    num_tokens, hidden, num_experts = 2048, 1024, 24
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    w = (0.02 * torch.randn((num_experts, hidden), device="cuda")).to(torch.bfloat16)
    g = torch.randn((num_tokens, num_experts), dtype=torch.float32, device="cuda") * 1e-3

    ref_dx = g.double() @ w.double()
    ref_dw = g.double().t() @ x.double()
    g_tf32 = _round_to_tf32(g).double()
    tf32_dx = (g_tf32 @ w.double()).to(torch.bfloat16)
    tf32_dw = g_tf32.t() @ x.double()

    inp = x.clone().requires_grad_(True)
    weight = _attach_main_grad(
        w.clone().requires_grad_(True), torch.zeros(w.shape, dtype=torch.float32, device="cuda")
    )
    out = router_gating_linear(inp, weight, None, torch.float32, fuse_wgrad_accumulation=True)
    out.backward(g)

    assert inp.grad.dtype == torch.bfloat16
    assert weight.grad_added_to_main_grad

    def err(a, b):
        return (a.double() - b).norm().item()

    # dX is rounded to BF16 once in both paths, so that rounding dominates both errors.
    assert err(inp.grad, ref_dx) <= 1.01 * err(tf32_dx, ref_dx)
    # The FP32 wgrad lands in main_grad without a BF16 round trip; it must beat the TF32 model.
    assert err(weight.main_grad, ref_dw) < err(tf32_dw, ref_dw)
    # And the hi/lo representation keeps grad_output to ~2^-17 relative error.
    torch.testing.assert_close(
        weight.main_grad.double(), ref_dw, rtol=4e-5, atol=4e-5 * ref_dw.abs().max().item()
    )


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("router_dtype", [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("fuse_wgrad_accumulation", [True, False])
@pytest.mark.parametrize("num_tokens", [512, 0])
def test_router_gating_linear_main_grad_accumulation(
    router_dtype, fuse_wgrad_accumulation, num_tokens
):
    """Router wgrad goes into ``main_grad`` with gradient accumulation fusion, else to .grad."""
    torch.manual_seed(0)
    hidden, num_experts = 256, 16
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((num_experts, hidden), dtype=torch.bfloat16, device="cuda")
    g = torch.randn((num_tokens, num_experts), dtype=router_dtype, device="cuda")
    ref_dw = g.double().t() @ x.double()
    init = torch.randn((num_experts, hidden), dtype=torch.float32, device="cuda")

    inp = x.clone().requires_grad_(True)
    weight = _attach_main_grad(w.clone().requires_grad_(True), init)
    # Two micro-batches accumulate into the same main_grad.
    for _ in range(2):
        out = router_gating_linear(
            inp, weight, None, router_dtype, fuse_wgrad_accumulation=fuse_wgrad_accumulation
        )
        out.backward(g)

    tols = dict(rtol=2e-2, atol=2e-2 * max(ref_dw.abs().max().item(), 1.0))
    if fuse_wgrad_accumulation:
        assert weight.grad_added_to_main_grad
        assert weight.grad is not None and weight.grad.shape == w.shape
        torch.testing.assert_close(weight.main_grad.double(), init.double() + 2 * ref_dw, **tols)
    else:
        assert not weight.grad_added_to_main_grad
        assert torch.equal(weight.main_grad, init)
        assert weight.grad.dtype == torch.bfloat16
        torch.testing.assert_close(weight.grad.double(), 2 * ref_dw, **tols)
    assert inp.grad.shape == x.shape


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("opt_out", ["__fsdp_param__", "zero_out_wgrad", "no_main_grad"])
def test_router_gating_linear_main_grad_opt_out(opt_out):
    """Megatron-FSDP, zero_out_wgrad and plain modules keep returning the wgrad to autograd."""
    hidden, num_experts = 128, 8
    x = torch.randn((64, hidden), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    weight = torch.randn(
        (num_experts, hidden), dtype=torch.bfloat16, device="cuda", requires_grad=True
    )
    init = torch.zeros((num_experts, hidden), dtype=torch.float32, device="cuda")
    if opt_out != "no_main_grad":
        _attach_main_grad(weight, init)
        setattr(weight, opt_out, True)
    out = router_gating_linear(x, weight, None, torch.float32, fuse_wgrad_accumulation=True)
    out.backward(torch.randn_like(out))

    assert weight.grad is not None
    assert weight.grad.abs().sum() > 0
    if opt_out != "no_main_grad":
        assert not weight.grad_added_to_main_grad
        assert torch.equal(weight.main_grad, init)


@pytest.mark.internal
@pytest.mark.parametrize("score_function", ["softmax", "sigmoid", "sqrtsoftplus"])
@pytest.mark.parametrize("use_pre_softmax", [True, False])
@pytest.mark.parametrize("topk", [1, 2])
def test_topk_routing_precomputed_indices_equivalence(score_function, use_pre_softmax, topk):
    """Passing precomputed_indices that match the function's own selection must reproduce
    the standard output. Guards the shared post-top-k path reused by quantile balancing."""
    if score_function != "softmax" and use_pre_softmax:
        pytest.skip("pre_softmax only applies to softmax scoring")

    torch.manual_seed(123)
    num_tokens, num_experts = 64, 8
    logits = torch.randn(num_tokens, num_experts)

    kwargs = dict(use_pre_softmax=use_pre_softmax, score_function=score_function, fused=False)
    probs_ref, map_ref = topk_routing_with_score_function(logits, topk, **kwargs)
    _, top_indices = topk_routing_with_score_function(logits, topk, dense_output=True, **kwargs)
    probs_pre, map_pre = topk_routing_with_score_function(
        logits, topk, precomputed_indices=top_indices, **kwargs
    )

    # Natural top-k indices reproduce the standard output.
    assert torch.equal(map_ref, map_pre)
    torch.testing.assert_close(probs_ref, probs_pre)

    # Indices that differ from the natural top-k must route to exactly those experts. This
    # catches a regression where the precomputed_indices branch is dropped and the function
    # silently recomputes its own top-k instead of honoring the caller's indices. Bottom-k is
    # disjoint from top-k since 2 * topk <= num_experts.
    alt_indices = logits.topk(topk, dim=1, largest=False).indices
    _, map_alt = topk_routing_with_score_function(
        logits, topk, precomputed_indices=alt_indices, **kwargs
    )
    expected_map = torch.zeros_like(logits, dtype=torch.bool).scatter(1, alt_indices, True)
    assert torch.equal(map_alt, expected_map)


def _hash_routing_config(**overrides):
    """Create a small TransformerConfig for hash-routing tests."""
    defaults = dict(
        num_layers=3,
        hidden_size=16,
        num_attention_heads=8,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=0.0,
        moe_router_dtype="fp32",
        add_bias_linear=False,
        use_cpu_initialization=True,
        moe_num_hash_layers=2,
        hash_moe_vocab_size=128,
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


def _make_hash_router(
    config, layer_number, *, inference=False, is_mtp_layer=False, hash_moe_layer_threshold=None
):
    router_cls = InferenceTopKRouter if inference else TopKRouter
    router = router_cls(
        config=config,
        pg_collection=get_default_pg_collection(),
        is_mtp_layer=is_mtp_layer,
        hash_moe_layer_threshold=hash_moe_layer_threshold,
    )
    router.set_layer_number(layer_number)
    return router


class TestHashRouting:
    """Hash expert selection and generic TransformerLayer integration."""

    def setup_method(self, method):
        RouterReplay.clear_global_router_replay_instances()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=1,
        )
        _set_random_seed(seed_=42, data_parallel_random_init=False)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        RouterReplay.clear_global_router_replay_instances()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "score_function,pre_softmax",
        [("softmax", False), ("softmax", True), ("sigmoid", False), ("sqrtsoftplus", False)],
    )
    def test_hash_routing_correctness(self, score_function, pre_softmax):
        config = _hash_routing_config(
            moe_router_score_function=score_function, moe_router_pre_softmax=pre_softmax
        )
        router = _make_hash_router(config, layer_number=1).cuda()

        logits = torch.randn(16, config.num_moe_experts, device="cuda", requires_grad=True)
        input_ids = torch.randint(0, config.hash_moe_vocab_size, (4, 4), device="cuda")
        routing_probs, routing_map = router._hash_routing(logits, input_ids)

        top_indices = router.tid2eid[input_ids.T.reshape(-1)].long()
        expected_probs, _ = topk_routing_with_score_function(
            logits,
            config.moe_router_topk,
            use_pre_softmax=pre_softmax,
            score_function=score_function,
            precomputed_indices=top_indices,
            dense_output=True,
        )

        expected_map = torch.zeros_like(routing_map).scatter(1, top_indices, True)
        expected_routing_probs = torch.zeros_like(routing_probs).scatter(
            1, top_indices, expected_probs
        )
        assert torch.equal(routing_map, expected_map)
        torch.testing.assert_close(routing_probs, expected_routing_probs)

        grad_output = torch.randn_like(routing_probs)
        actual_grad = torch.autograd.grad(routing_probs, logits, grad_output)[0]
        expected_grad = torch.autograd.grad(expected_routing_probs, logits, grad_output)[0]
        torch.testing.assert_close(actual_grad, expected_grad)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "score_function,pre_softmax",
        [("softmax", False), ("softmax", True), ("sigmoid", False), ("sqrtsoftplus", False)],
    )
    def test_hash_routing_replay_record_forward_and_backward(self, score_function, pre_softmax):
        config = _hash_routing_config(
            moe_enable_routing_replay=True,
            moe_router_score_function=score_function,
            moe_router_pre_softmax=pre_softmax,
        )
        router = _make_hash_router(config, layer_number=1).cuda()
        logits = torch.randn(16, config.num_moe_experts, device="cuda")
        input_ids = torch.randint(0, config.hash_moe_vocab_size, (4, 4), device="cuda")

        default_indices = router.tid2eid[input_ids.T.reshape(-1)].long()

        def expected_probs(indices):
            return topk_routing_with_score_function(
                logits,
                config.moe_router_topk,
                use_pre_softmax=pre_softmax,
                score_function=score_function,
                precomputed_indices=indices,
                dense_output=True,
            )[0]

        router.router_replay.set_router_replay_action(RouterReplayAction.RECORD)
        probs, top_indices = router._hash_routing(logits, input_ids, dense_output=True)
        assert torch.equal(top_indices, default_indices)
        assert torch.equal(router.router_replay.get_recorded_indices(), default_indices)
        recorded_data = RouterReplay.get_recorded_data()
        assert torch.equal(torch.stack(recorded_data, dim=1)[:, 0], default_indices)
        torch.testing.assert_close(probs, expected_probs(default_indices))

        replay_indices_1 = (default_indices + 1) % config.num_moe_experts
        router.router_replay.set_target_indices(replay_indices_1)
        router.router_replay.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
        probs, top_indices = router._hash_routing(logits, input_ids, dense_output=True)
        assert torch.equal(top_indices, replay_indices_1)
        torch.testing.assert_close(probs, expected_probs(replay_indices_1))

        replay_indices_2 = (default_indices + 2) % config.num_moe_experts
        router.router_replay.set_target_indices(replay_indices_2)
        probs, top_indices = router._hash_routing(logits, input_ids, dense_output=True)
        assert torch.equal(top_indices, replay_indices_2)
        torch.testing.assert_close(probs, expected_probs(replay_indices_2))

        router.router_replay.set_router_replay_action(RouterReplayAction.REPLAY_BACKWARD)
        probs, top_indices = router._hash_routing(logits, input_ids, dense_output=True)
        assert torch.equal(top_indices, replay_indices_1)
        torch.testing.assert_close(probs, expected_probs(replay_indices_1))
        probs, top_indices = router._hash_routing(logits, input_ids, dense_output=True)
        assert torch.equal(top_indices, replay_indices_2)
        torch.testing.assert_close(probs, expected_probs(replay_indices_2))
        assert router.router_replay.replay_backward_list == []

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_hash_routing_replay_records_mixed_layers_in_cuda_graph(self):
        config = _hash_routing_config(
            moe_enable_routing_replay=True, moe_router_score_function="softmax"
        )
        hash_router = _make_hash_router(config, layer_number=1).cuda()
        learned_router = _make_hash_router(config, layer_number=3).cuda()
        num_tokens = 16

        token_ids = torch.arange(config.hash_moe_vocab_size, device="cuda")
        hash_router.tid2eid.copy_(
            torch.stack(
                (token_ids % config.num_moe_experts, (token_ids + 1) % config.num_moe_experts),
                dim=1,
            )
        )
        input_ids = torch.zeros((4, 4), dtype=torch.long, device="cuda")
        hash_logits = torch.randn(num_tokens, config.num_moe_experts, device="cuda")
        learned_logits = torch.tensor([0.0, 1.0, 2.0, 3.0], device="cuda").repeat(num_tokens, 1)
        routing_buffer = torch.full(
            (num_tokens + 2, 2, config.moe_router_topk), -1, dtype=torch.int32, device="cuda"
        )
        RouterReplay.set_global_static_buffers(routing_buffer)
        RouterReplay.set_global_router_replay_action(RouterReplayAction.RECORD)

        def run_routers():
            hash_router._hash_routing(hash_logits, input_ids, dense_output=True)
            topk_routing_with_score_function(
                learned_logits,
                config.moe_router_topk,
                use_pre_softmax=config.moe_router_pre_softmax,
                score_function=config.moe_router_score_function,
                router_replay=learned_router.router_replay,
                dense_output=True,
            )

        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                run_routers()
        torch.cuda.current_stream().wait_stream(warmup_stream)
        torch.cuda.synchronize()

        routing_buffer.fill_(-1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_routers()

        input_ids.fill_(2)
        learned_logits.copy_(
            torch.tensor([3.0, 2.0, 1.0, 0.0], device="cuda").expand(num_tokens, -1)
        )
        routing_buffer.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()

        expected_hash = hash_router.tid2eid[input_ids.T.reshape(-1)].to(torch.int32)
        expected_learned = torch.topk(learned_logits, k=config.moe_router_topk, dim=1).indices.to(
            torch.int32
        )
        assert torch.equal(routing_buffer[:num_tokens, 0], expected_hash)
        assert torch.equal(routing_buffer[:num_tokens, 1], expected_learned)
        assert routing_buffer[num_tokens:].eq(-1).all()

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        ("force_option", "force_value"),
        [("moe_router_force_load_balancing", True), ("moe_router_force_biased", 0.5)],
    )
    def test_forced_routing_overrides_hash_table(self, force_option, force_value):
        config = _hash_routing_config(moe_router_score_function="softmax")
        router = _make_hash_router(config, layer_number=1).cuda()
        setattr(router.config, force_option, force_value)

        router.tid2eid.fill_(0)
        logits = torch.tensor([[0.0, 1.0, 8.0, 9.0]], device="cuda").expand(16, -1)
        input_ids = torch.zeros((4, 4), dtype=torch.long, device="cuda")
        _, routing_map = router._hash_routing(logits, input_ids)

        forced_indices = torch.topk(logits, k=router.topk, dim=1).indices
        expected_map = torch.zeros_like(routing_map).scatter(1, forced_indices, True)
        assert torch.equal(routing_map, expected_map)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_hash_layer_selection(self):
        config = _hash_routing_config(
            moe_router_enable_expert_bias=True, moe_router_score_function="sigmoid"
        )
        first = _make_hash_router(config, layer_number=1)
        boundary = _make_hash_router(config, layer_number=2)
        learned = _make_hash_router(config, layer_number=3)
        mtp = _make_hash_router(config, layer_number=1, is_mtp_layer=True)

        assert first.is_hash_layer and first.tid2eid is not None
        assert boundary.is_hash_layer and boundary.tid2eid is not None
        assert not learned.is_hash_layer and learned.tid2eid is None
        assert not mtp.is_hash_layer and mtp.tid2eid is None
        assert "tid2eid" in first.state_dict()
        assert "tid2eid" not in learned.state_dict()
        assert first.enable_expert_bias is False
        assert learned.enable_expert_bias is True

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("aux_loss_type", ["aux_loss", "seq_aux_loss", "global_aux_loss"])
    def test_hash_routing_skips_aux_loss(self, aux_loss_type, monkeypatch):
        """Hash layers must not attach learned-routing aux-loss gradients."""
        config = _hash_routing_config(
            moe_router_load_balancing_type=aux_loss_type, moe_aux_loss_coeff=1.0
        )
        router = _make_hash_router(config, layer_number=1).cuda()

        def fail_if_called(*args, **kwargs):
            pytest.fail("hash routing must not recompute a learned top-k map for aux loss")

        logits = (
            torch.tensor([3.0, 2.0, 1.0, 0.0], device="cuda")
            .expand(4, 2, -1)
            .clone()
            .requires_grad_()
        )
        input_ids = torch.arange(8, device="cuda").reshape(2, 4)

        with monkeypatch.context() as no_diagnostics:
            no_diagnostics.setattr(
                router_mod, "compute_routing_scores_for_aux_loss", fail_if_called
            )
            probs, _ = router.routing(logits, input_ids=input_ids)
        probs.sum().mul_(0).backward()

        assert logits.grad is not None
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits.grad))

        # Optional diagnostics may inspect learned scores without attaching aux losses.
        logits.grad = None
        observed = []
        with capture_tensor_observations(
            lambda *args: observed.append(args), frozenset({"router_diagnostics"})
        ):
            probs, _ = router.routing(logits, input_ids=input_ids)
        probs.sum().mul_(0).backward()
        assert len(observed) == 1
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits.grad))

        metric_name = {
            "aux_loss": "load_balancing_loss",
            "seq_aux_loss": "seq_load_balancing_loss",
            "global_aux_loss": "global_load_balancing_loss",
        }[aux_loss_type]
        for num_hash_layers in (0, 2, 4):
            tracker = MoEMetricsTracker()
            monkeypatch.setattr(tracker, "_sync_metrics", lambda *args: None)
            for layer in range(1, 5):
                value = torch.tensor(4.0, device="cuda")
                tracker.record("z_loss", value, layer, 4)
                if layer > num_hash_layers:
                    tracker.record(metric_name, value, layer, 4)
            losses = {}
            tracker.report(
                loss_scale=0.5,
                iteration=1,
                force_initialize=True,
                track_names=[metric_name, "z_loss"],
                num_layers=4,
                num_moe_layers=4,
                num_hash_layers=num_hash_layers,
                total_loss_dict=losses,
            )
            assert losses["z_loss"].item() == 2.0
            if num_hash_layers < 4:
                assert losses[metric_name].item() == 2.0
            else:
                assert metric_name not in losses

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_hash_layer_selection_uses_explicit_hybrid_threshold(self):
        config = _hash_routing_config(num_layers=8, moe_num_hash_layers=3, is_hybrid_model=True)
        with pytest.raises(ValueError, match="explicit global layer threshold"):
            _make_hash_router(config, layer_number=2)
        routers = [
            _make_hash_router(config, layer_number, hash_moe_layer_threshold=6)
            for layer_number in (2, 4, 6, 8)
        ]
        mtp = _make_hash_router(
            config, layer_number=2, is_mtp_layer=True, hash_moe_layer_threshold=6
        )

        assert [router.is_hash_layer for router in routers] == [True, True, True, False]
        assert not mtp.is_hash_layer

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_inference_router_hash_returns_dense_dispatcher_inputs(self):
        config = _hash_routing_config(moe_router_score_function="sqrtsoftplus")
        router = _make_hash_router(config, layer_number=1, inference=True).cuda()
        hidden_states = torch.randn(4, 4, config.hidden_size, device="cuda")
        input_ids = torch.randint(0, config.hash_moe_vocab_size, (4, 4), device="cuda")

        with InferenceMode.active():
            routing_probs, top_indices = router(hidden_states, input_ids=input_ids)

        assert router.is_hash_layer
        assert routing_probs.shape == top_indices.shape == (16, config.moe_router_topk)
        expected_indices = router.tid2eid[input_ids.T.reshape(-1)].long()
        assert torch.equal(top_indices, expected_indices)

    @pytest.mark.internal
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("moe_layer_recompute", [False, True])
    def test_transformer_layer_hash_routing(self, moe_layer_recompute):
        config = _hash_routing_config(
            moe_num_hash_layers=1, moe_layer_recompute=moe_layer_recompute
        )
        submodules = get_gpt_layer_local_submodules(
            num_experts=config.num_moe_experts, moe_grouped_gemm=False
        )
        layer = TransformerLayer(config, submodules, layer_number=1).cuda()
        hidden_states = torch.randn(8, 2, config.hidden_size, device="cuda", requires_grad=True)
        input_ids = torch.randint(0, config.hash_moe_vocab_size, (2, 8), device="cuda")

        output, _ = layer(hidden_states, attention_mask=None, input_ids=input_ids)

        assert layer.mlp.router.is_hash_layer
        assert output.shape == hidden_states.shape
        assert torch.isfinite(output).all()
        output.sum().backward()
        assert hidden_states.grad is not None
        assert torch.isfinite(hidden_states.grad).all()


def test_moe_router_aux_loss_fusion_defaults_to_router_fusion():
    """Unset resolves to moe_router_fusion; an explicit value is left alone."""
    kwargs = dict(num_layers=1, hidden_size=8, num_attention_heads=1, num_moe_experts=4)

    for routing in (False, True):
        config = TransformerConfig(moe_router_fusion=routing, **kwargs)
        assert config.moe_router_aux_loss_fusion is routing

    for routing, aux in ((True, False), (False, True)):
        config = TransformerConfig(
            moe_router_fusion=routing, moe_router_aux_loss_fusion=aux, **kwargs
        )
        assert config.moe_router_aux_loss_fusion is aux

    # Resolving at construction means the value is concrete afterwards, so a child built
    # by dataclasses.replace inherits it rather than re-deriving from its own flag.
    parent = TransformerConfig(moe_router_fusion=False, **kwargs)
    child = dataclasses.replace(parent, moe_router_fusion=True)
    assert child.moe_router_aux_loss_fusion is False
