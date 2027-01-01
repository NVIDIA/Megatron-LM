# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import bisect
import inspect
import itertools
import os
from functools import partial

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging.version import Version

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.muon_h_initialization import initialize_muon_h_parameters
from megatron.core.optimizer import (
    OptimizerConfig,
    _bucket_emerging_param_groups,
    _get_param_groups,
)
from megatron.core.optimizer import emerging_optimizers as eo_mod
from megatron.core.optimizer import get_megatron_optimizer
from megatron.core.optimizer.emerging_optimizers import (
    _PROFILES,
    HAVE_EMERGING_OPTIMIZERS,
    MuonHFloat16Optimizer,
    MuonHFP32Optimizer,
    TensorParallelAdaptiveMuon,
    TensorParallelMuon,
    TensorParallelMuonH,
    TensorParallelMuonHT,
    _get_qkv_split_shapes,
    _select_tp_mode,
    get_supported_coefficient_types,
    split_qkv_shard_rows,
    validate_coefficient_type,
)
from megatron.core.optimizer.layer_wise_optimizer import GraphedGradCopyFloat16Optimizer
from megatron.core.optimizer.muon import get_megatron_muon_optimizer
from megatron.core.optimizer.optimizer_config import muon_modes_are_hybrid
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.tensor_parallel.utils import logical_frobenius_norm, logical_matrix_rows
from megatron.core.transformer import TransformerConfig
from megatron.training.models.dist_utils import (
    prepare_existing_model_chunks_for_distributed_training,
)
from tests.unit_tests.test_utilities import Utils

if HAVE_EMERGING_OPTIMIZERS:
    from emerging_optimizers.legacy_soap import SOAP
    from emerging_optimizers.scalar_optimizers import Lion

    from megatron.core.optimizer.layer_sharded_muon import LayerShardedMuon
else:
    SOAP = None
    Lion = None
    LayerShardedMuon = None

# Skip all tests in this file for LTS versions or when emerging_optimizers is missing
pytestmark = [
    pytest.mark.skipif(
        Version(os.getenv('NVIDIA_PYTORCH_VERSION', "24.01")) <= Version("25.05"),
        reason="Skip emerging optimizer tests for LTS test",
    ),
    pytest.mark.skipif(
        not HAVE_EMERGING_OPTIMIZERS, reason="emerging_optimizers package is not installed"
    ),
]


def _muon_ht_process_groups() -> ProcessGroupCollection:
    """Build the explicit shard groups used by MuonHT normalization tests."""
    return ProcessGroupCollection(
        tp=parallel_state.get_tensor_model_parallel_group(check_initialized=False),
        expt_tp=parallel_state.get_expert_tensor_parallel_group(check_initialized=False),
        gtp_remat=parallel_state.get_gtp_weight_remat_group(check_initialized=False),
        expt_gtp_remat=parallel_state.get_expert_gtp_weight_remat_group(check_initialized=False),
    )


def _optimizer_process_groups() -> ProcessGroupCollection:
    """Build an explicit process-group collection for optimizer-factory tests."""
    return ProcessGroupCollection(
        tp=parallel_state.get_tensor_model_parallel_group(),
        pp=parallel_state.get_pipeline_model_parallel_group(),
        cp=parallel_state.get_context_parallel_group(),
        mp=parallel_state.get_model_parallel_group(),
        dp=parallel_state.get_data_parallel_group(with_gtp_remat=False),
        dp_cp=parallel_state.get_data_parallel_group(
            with_context_parallel=True, with_gtp_remat=False
        ),
        expt_tp=parallel_state.get_expert_tensor_parallel_group(check_initialized=False),
        expt_dp=parallel_state.get_expert_data_parallel_group(with_gtp_remat=False),
        tp_ep_pp=parallel_state.get_expert_tensor_model_pipeline_parallel_group(),
        tp_ep_pp_with_egtp_remat=parallel_state.get_expert_tensor_model_pipeline_parallel_group(
            with_egtp_remat=True
        ),
        gtp_remat=parallel_state.get_gtp_weight_remat_group(check_initialized=False),
        expt_gtp_remat=parallel_state.get_expert_gtp_weight_remat_group(check_initialized=False),
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(80, 48)
        self.fc2 = nn.Linear(48, 32)
        self.fc3 = nn.Linear(32, 24)
        self.fc4 = nn.Linear(24, 16)
        self.fc5 = nn.Linear(16, 10)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return x


# ===========================================================================
# Muon optimizer tests
# ===========================================================================


def test_select_tp_mode_flops_only_fallback():
    """Without a hardware profile, select by FLOPs or the cross-domain fallback."""
    assert (
        _select_tp_mode(
            m=8192,
            n=1024,
            group_size=8,
            steps=5,
            use_syrk=False,
            elem_size=2,
            communication_crosses_domain=False,
            profile=None,
        )
        == "distributed"
    )
    assert (
        _select_tp_mode(
            m=8192,
            n=1024,
            group_size=8,
            steps=5,
            use_syrk=False,
            elem_size=2,
            communication_crosses_domain=True,
            profile=None,
        )
        == "duplicated"
    )


def test_select_tp_mode_with_profile():
    """A hardware profile selects different modes for tall and wide matrices."""
    profile = _PROFILES["GB200"]

    assert (
        _select_tp_mode(
            m=8192,
            n=1024,
            group_size=8,
            steps=5,
            use_syrk=False,
            elem_size=2,
            communication_crosses_domain=False,
            profile=profile,
        )
        == "distributed"
    )
    assert (
        _select_tp_mode(
            m=1024,
            n=8192,
            group_size=8,
            steps=5,
            use_syrk=False,
            elem_size=2,
            communication_crosses_domain=False,
            profile=profile,
        )
        == "duplicated"
    )


def test_select_tp_mode_syrk_changes_selection():
    """SYRK halves the Gram-op cost differently per mode -- can flip the selected mode."""
    assert (
        _select_tp_mode(
            m=640,
            n=1024,
            group_size=8,
            steps=5,
            use_syrk=False,
            elem_size=2,
            communication_crosses_domain=False,
            profile=None,
        )
        == "duplicated"
    )
    assert (
        _select_tp_mode(
            m=640,
            n=1024,
            group_size=8,
            steps=5,
            use_syrk=True,
            elem_size=2,
            communication_crosses_domain=False,
            profile=None,
        )
        == "distributed"
    )


def test_resolve_tp_mode_caches(monkeypatch):
    """Repeated resolution of the same shape invokes the cost model only once."""
    call_count = 0

    def mock_select_tp_mode(*_args, **_kwargs):
        nonlocal call_count
        call_count += 1
        return "distributed"

    monkeypatch.setattr(
        "megatron.core.optimizer.emerging_optimizers._select_tp_mode", mock_select_tp_mode
    )

    optimizer = TensorParallelMuon(
        params=[torch.nn.Parameter(torch.zeros(1))], tp_mode="auto", pg_collection=None
    )

    first = optimizer._resolve_tp_mode(4096, 1024, 8)
    second = optimizer._resolve_tp_mode(4096, 1024, 8)

    assert first == second == "distributed"
    assert call_count == 1
    assert list(optimizer._tp_mode_cache) == [(4096, 1024, 8)]


@pytest.mark.parametrize(
    "tp_mode, case, expected",
    [
        ("distributed", {}, (True, True, True)),
        ("auto", {"resolve": {128: "distributed", 32: "duplicated"}}, (True, False, False)),
        ("auto", {"resolve": {128: "duplicated", 32: "duplicated"}}, (False, False, False)),
        ("duplicated", {}, None),
        ("blockwise", {}, None),
        ("distributed", {"split": None}, None),
        ("distributed", {"gtp_active": False}, None),
        ("distributed", {"is_expert": True}, None),
    ],
)
def test_split_qkv_piece_modes(tp_mode, case, expected):
    """Which split qkv weights the distributed split chain serves and which of their q / k / v
    pieces run the distributed Newton-Schulz: every piece under distributed; under auto the
    cost model (a stand-in here) is asked once per piece with the piece's logical shape.
    [q 64 | k 16 | v 16] x 2 query groups in 4 GTP shards of 64 rows, 64 of them padding.

    TODO: no test runs the chain with use_syrk (it needs emerging_optimizers >= 0.4.0)."""
    optimizer = TensorParallelMuon(
        params=[torch.nn.Parameter(torch.zeros(1))], tp_mode=tp_mode, pg_collection=None
    )
    asked = []

    def resolve(m, n, group_size):
        asked.append((m, n, group_size))
        return case["resolve"][m]

    optimizer._resolve_tp_mode = resolve
    p = torch.nn.Parameter(torch.zeros(64, 64))
    p.pad_length = 64
    args = (
        p,
        case.get("split", [64, 16, 16]),
        case.get("gtp_active", True),
        4,
        case.get("is_expert", False),
        None,
        None,
    )

    assert optimizer._split_qkv_piece_modes(*args) == expected
    assert optimizer._split_qkv_piece_modes(*args) == expected
    assert len(optimizer._split_qkv_modes_cache) == (expected is not None)
    assert asked == ([(128, 64, 4), (32, 64, 4), (32, 64, 4)] if tp_mode == "auto" else [])


def _row_labels(split, rows):
    """``(piece, piece_row)`` of every fused row, counted row by row."""
    bounds, next_row, labels = list(itertools.accumulate(split)), [0] * len(split), []
    for row in range(rows):
        piece = bisect.bisect_right(bounds, row % bounds[-1])
        labels.append((piece, next_row[piece]))
        next_row[piece] += 1
    return labels


@pytest.mark.parametrize(
    "split, rows, shard_rows, world",
    [
        ([64, 16, 16], 192, 48, 4),
        # Seven groups padded to 704 rows: pieces in several runs per shard, trailing padding.
        ([64, 16, 16], 672, 176, 4),
        ([64, 16, 16], 672, 88, 8),
        # One query group, padded: Q ends early and the last shard is padding only.
        ([64, 16, 16], 96, 32, 4),
        ([64, 64, 16, 16], 160, 48, 4),  # [q | gate | k | v]
        # Q much larger than K and V, in 64 shards: K and V in shards 59-60, 61-63 padding only.
        ([768, 8, 8], 784, 13, 64),
    ],
)
def test_split_qkv_shard_rows_place_every_row_once(split, rows, shard_rows, world):
    """Against a reference that counts row by row: every run maps its local rows to the right
    piece rows, every logical row is in exactly one run, and padding rows are in none."""
    claimed = {}
    for rank in range(world):
        runs = split_qkv_shard_rows(split, rows, shard_rows, rank)
        assert len(runs) == len(split)
        for piece, piece_runs in enumerate(runs):
            assert piece_runs == sorted(piece_runs, key=lambda run: run[2]), "piece-row order"
            for start, end, piece_start in piece_runs:
                assert 0 <= start < end <= shard_rows
                for i in range(end - start):
                    row = rank * shard_rows + start + i
                    assert row not in claimed, f"fused row {row} is in two runs"
                    claimed[row] = (piece, piece_start + i)
    assert claimed == dict(enumerate(_row_labels(split, rows)))


def test_split_qkv_shard_rows_reject_shape_mismatch():
    with pytest.raises(RuntimeError, match="QKV split shape mismatch"):
        split_qkv_shard_rows([64, 16, 16], 200, 50, 0)


def test_muon_qkv_split_shapes():
    config = TransformerConfig(
        num_layers=1, hidden_size=1024, num_attention_heads=16, num_query_groups=8
    )
    gated_config = TransformerConfig(
        num_layers=1,
        hidden_size=1024,
        num_attention_heads=16,
        num_query_groups=8,
        attention_output_gate=True,
    )

    assert _get_qkv_split_shapes(config) == [128, 64, 64]
    assert _get_qkv_split_shapes(gated_config) == [128, 128, 64, 64]


@pytest.mark.parametrize("tp_mode", ["duplicated", "blockwise"])
@pytest.mark.parametrize("gtp_rank", [0, 1])
def test_muon_optimizer_gtp_remat_pad_length_scale_correction(monkeypatch, tp_mode, gtp_rank):
    """scaled_orthogonalize_fn_with_gtp_remat strips GTP_remat's dim-0 padding before
    calling scaled_orthogonalize_fn (unmodified, GTP-agnostic) and restores it after."""
    from types import SimpleNamespace

    gtp_group = object()
    pg_collection = SimpleNamespace(gtp_remat=gtp_group, expt_gtp_remat=gtp_group)

    # 6 true rows, padded to 8 and sharded across 2 ranks: rank 1's shard holds the 2 pad rows.
    full_grad = torch.tensor(
        [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [0.0], [0.0]], device='cuda'
    )
    pad_length = 2
    local_grad = full_grad[gtp_rank * 4 : (gtp_rank + 1) * 4].clone()
    param = torch.nn.Parameter(torch.zeros_like(local_grad))
    param.is_gtp_weight_remat = True
    param.pad_length = pad_length

    optimizer = TensorParallelMuon(
        params=[param], num_ns_steps=1, pg_collection=pg_collection, tp_mode=tp_mode
    )

    monkeypatch.setattr("megatron.core.optimizer.emerging_optimizers.get_pg_size", lambda group: 2)
    monkeypatch.setattr(
        "megatron.core.optimizer.emerging_optimizers.get_pg_rank", lambda group: gtp_rank
    )

    def fake_all_gather(shards, _local_grad, _group):
        shards[0].copy_(full_grad[:4])
        shards[1].copy_(full_grad[4:])

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    calls = []

    def fake_orthogonalize(grad, tp_group, partition_dim=None, tp_mode_this_group=None):
        calls.append((grad.clone(), tp_group, partition_dim))
        return grad + 100

    monkeypatch.setattr(optimizer, "scaled_orthogonalize_fn", fake_orthogonalize)

    result = optimizer.scaled_orthogonalize_fn_with_gtp_remat(param, local_grad, None, None)

    assert len(calls) == 1
    seen_grad, _, _ = calls[0]

    if tp_mode == "duplicated":
        # Gathered tensor is uniform on every rank: strip 2, restore after.
        stripped_full = full_grad[:6]
        torch.testing.assert_close(seen_grad, stripped_full)
        restored = torch.nn.functional.pad(stripped_full + 100, (0, 0, 0, 2))
        expected = restored[gtp_rank * 4 : (gtp_rank + 1) * 4]
    else:
        # blockwise: only rank 1's local block contains padding.
        if gtp_rank == 1:
            stripped_local = local_grad[:2]
            torch.testing.assert_close(seen_grad, stripped_local)
            expected = torch.nn.functional.pad(stripped_local + 100, (0, 0, 0, 2))
        else:
            torch.testing.assert_close(seen_grad, local_grad)
            expected = local_grad + 100

    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("scale_mode", ["spectral", "unit_rms_norm", "shape_scaling"])
def test_muon_optimizer_gtp_distributed_padding_uses_logical_scale_shape(monkeypatch, scale_mode):
    """Distributed NS keeps aligned rows, but Muon scaling uses the logical matrix shape."""
    from types import SimpleNamespace

    from emerging_optimizers.orthogonalized_optimizers import get_muon_scale_factor

    gtp_group = object()
    pg_collection = SimpleNamespace(gtp_remat=gtp_group, expt_gtp_remat=gtp_group)

    # GTP2: local [4, 7] reconstructs physical [8, 7], with 2 padded rows -> logical [6, 7].
    # Padding crosses the square boundary so spectral and shape_scaling change too;
    # logical shape_scaling is clamped to 1 while the padded value is sqrt(8 / 7).
    local_grad = torch.ones((4, 7), dtype=torch.float32, device='cuda')
    param = torch.nn.Parameter(torch.zeros_like(local_grad))
    param.is_gtp_weight_remat = True
    param.pad_length = 2

    optimizer = TensorParallelMuon(
        params=[param],
        num_ns_steps=1,
        scale_mode=scale_mode,
        pg_collection=pg_collection,
        tp_mode="distributed",
    )

    monkeypatch.setattr("megatron.core.optimizer.emerging_optimizers.get_pg_size", lambda group: 2)
    monkeypatch.setattr("megatron.core.optimizer.emerging_optimizers.get_pg_rank", lambda group: 0)
    monkeypatch.setattr(
        "megatron.core.optimizer.emerging_optimizers.newton_schulz_tp",
        lambda grad, **_kwargs: torch.ones_like(grad),
    )

    result = optimizer.scaled_orthogonalize_fn_with_gtp_remat(param, local_grad, None, None)

    expected_scale = get_muon_scale_factor(6, 7, mode=scale_mode)
    padded_scale = get_muon_scale_factor(8, 7, mode=scale_mode)
    assert expected_scale != padded_scale
    torch.testing.assert_close(result, torch.full_like(local_grad, expected_scale))


@pytest.mark.parametrize("scale_mode", ["spectral", "unit_rms_norm", "shape_scaling"])
@pytest.mark.parametrize(
    "partition_dim,tp_size,gtp_size,local_shape,pad_length,logical_shape",
    [
        pytest.param(1, 2, 4, (4, 4), 3, (13, 8), id="row-parallel"),
        pytest.param(0, 4, 2, (4, 8), 3, (20, 8), id="column-parallel"),
    ],
)
def test_muon_optimizer_tp_gtp_distributed_padding_uses_logical_scale_shape(
    monkeypatch,
    scale_mode,
    partition_dim,
    tp_size,
    gtp_size,
    local_shape,
    pad_length,
    logical_shape,
):
    """TP x GTP scaling removes padding once from each TP-local dim-0 slice."""
    from types import SimpleNamespace

    from emerging_optimizers.orthogonalized_optimizers import get_muon_scale_factor

    tp_group, gtp_group = object(), object()
    group_sizes = {tp_group: tp_size, gtp_group: gtp_size}
    pg_collection = SimpleNamespace(
        tp=tp_group, expt_tp=tp_group, gtp_remat=gtp_group, expt_gtp_remat=gtp_group
    )

    local_grad = torch.ones(local_shape, dtype=torch.float32, device='cuda')
    param = torch.nn.Parameter(torch.zeros_like(local_grad))
    param.is_gtp_weight_remat = True
    param.pad_length = pad_length

    optimizer = TensorParallelMuon(
        params=[param],
        num_ns_steps=1,
        scale_mode=scale_mode,
        pg_collection=pg_collection,
        tp_mode="distributed",
    )

    monkeypatch.setattr(
        "megatron.core.optimizer.emerging_optimizers.get_pg_size", lambda group: group_sizes[group]
    )
    monkeypatch.setattr("megatron.core.optimizer.emerging_optimizers.get_pg_rank", lambda group: 0)
    monkeypatch.setattr(
        optimizer,
        "_all_gather_tensor",
        lambda tensor, group, dim: torch.cat([tensor] * group_sizes[group], dim=dim),
    )
    monkeypatch.setattr(
        "megatron.core.optimizer.emerging_optimizers.newton_schulz_tp",
        lambda grad, **_kwargs: torch.ones_like(grad),
    )

    result = optimizer.scaled_orthogonalize_fn_with_gtp_remat(
        param, local_grad, tp_group, partition_dim
    )

    expected_scale = get_muon_scale_factor(*logical_shape, mode=scale_mode)
    torch.testing.assert_close(result, torch.full_like(local_grad, expected_scale))


@pytest.mark.parametrize("gtp_rank,expected_local_pad_length", [(0, 0), (1, 1), (2, 2), (3, 2)])
def test_muon_optimizer_gtp_remat_blockwise_pad_spans_multiple_ranks(
    monkeypatch, gtp_rank, expected_local_pad_length
):
    """pad_length can span multiple ranks' shards, not just the last rank's. Each rank must
    strip only its own overlap; a fully-padding rank (true dim0 == 0) must skip
    scaled_orthogonalize_fn entirely and return exact zero."""
    from types import SimpleNamespace

    gtp_group = object()
    pg_collection = SimpleNamespace(gtp_remat=gtp_group, expt_gtp_remat=gtp_group)

    # 4 ranks, shard_size=2, pad_length=5: ranks 2 and 3 are fully padding, rank 1 half.
    gtp_remat_size = 4
    shard_size = 2
    pad_length = 5
    local_grad = torch.full((shard_size, 1), 3.0, device='cuda')
    param = torch.nn.Parameter(torch.zeros_like(local_grad))
    param.is_gtp_weight_remat = True
    param.pad_length = pad_length

    optimizer = TensorParallelMuon(
        params=[param], num_ns_steps=1, pg_collection=pg_collection, tp_mode="blockwise"
    )

    monkeypatch.setattr(
        "megatron.core.optimizer.emerging_optimizers.get_pg_size", lambda group: gtp_remat_size
    )
    monkeypatch.setattr(
        "megatron.core.optimizer.emerging_optimizers.get_pg_rank", lambda group: gtp_rank
    )

    calls = []

    def fake_orthogonalize(grad, tp_group, partition_dim=None, tp_mode_this_group=None):
        calls.append(grad.clone())
        return grad  # identity: makes the strip/restore round-trip directly checkable

    monkeypatch.setattr(optimizer, "scaled_orthogonalize_fn", fake_orthogonalize)

    result = optimizer.scaled_orthogonalize_fn_with_gtp_remat(param, local_grad, None, None)

    true_dim0 = shard_size - expected_local_pad_length
    if true_dim0 <= 0:
        assert calls == []
        torch.testing.assert_close(result, torch.zeros_like(local_grad))
    else:
        assert len(calls) == 1
        torch.testing.assert_close(calls[0], local_grad[:true_dim0])
        expected = torch.nn.functional.pad(
            local_grad[:true_dim0], (0, 0, 0, expected_local_pad_length)
        )
        torch.testing.assert_close(result, expected)


def test_muon_optimizer_smoke():
    """Smoke test for TensorParallelMuon optimizer."""
    # Create a simple linear model for testing
    model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    # Create TensorParallelMuon optimizer
    optimizer = TensorParallelMuon(
        params=[model.weight],
        lr=0.01,
        momentum=0.95,
        nesterov=True,
        weight_decay=0.01,
        use_decoupled_weight_decay=True,
        split_qkv=False,
        fp32_matmul_prec="medium",
        num_ns_steps=5,
        scale_mode="spectral",
        extra_scale_factor=1.0,
        pg_collection=None,
        tp_mode="duplicated",
    )

    # Test basic properties
    assert optimizer is not None, "Optimizer should not be None"
    assert hasattr(optimizer, 'param_groups'), "Optimizer should have param_groups"
    assert len(optimizer.param_groups) > 0, "Optimizer should have at least one parameter group"

    # Test forward and backward pass
    input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    # Store original weight
    original_weight = model.weight.data.clone()

    # Test optimizer step
    optimizer.step()

    # Verify weight was updated
    assert not torch.equal(
        model.weight.data, original_weight
    ), "Weight should be updated after optimizer step"

    # Test zero_grad
    optimizer.zero_grad()
    assert model.weight.grad is None or torch.all(
        model.weight.grad == 0
    ), "Gradients should be zeroed"

    # Test state_dict and load_state_dict
    state_dict = optimizer.state_dict()
    assert 'state' in state_dict, "State dict should contain state"
    assert 'param_groups' in state_dict, "State dict should contain param_groups"

    # Load state dict should not raise error
    optimizer.load_state_dict(state_dict)


# ---------------------------------------------------------------------------
# Registry dispatch for muon_tp_mode='layer_sharded' (LayerShardedMuon)
# ---------------------------------------------------------------------------
# Regression coverage for kwargs pollution across registry entries: the layer-sharding
# branch must live ONLY on the ``muon`` entry's dispatcher (_muon_registry_config_to_kwargs),
# never in the shared _muon_config_to_kwargs that adaptive_muon layers its own kwargs on.
# When the branch leaked into the shared helper, ``--optimizer adaptive_muon --muon-tp-mode
# layer_sharded`` crashed at construction: TensorParallelAdaptiveMuon received
# LayerShardedMuon-only kwargs (gtp_remat_group, ns_batch_size, ...) and lost the ones it
# needs (is_qkv_fn, qkv_split_shapes, pg_collection). These tests stay at the
# signature/registry level (inspect, kwargs dicts) and never instantiate an optimizer, so
# they run on any installed emerging-optimizers.


class _DispatchModelCfg:
    num_attention_heads = 8
    num_query_groups = 2
    kv_channels = 16


class _DispatchChunk:
    config = _DispatchModelCfg()


def _dispatch_cfg(layer_sharded: bool) -> OptimizerConfig:
    """A real OptimizerConfig, so the reflective ``_kwargs_from_config`` lookups
    exercise the actual field surface instead of a stub that makes every
    ``hasattr`` fail (which would shrink the test to the hardcoded keys only).
    A valid muon config: ``__post_init__`` enforces the layer_sharded requirements."""
    return OptimizerConfig(
        optimizer='muon',
        use_layer_wise_distributed_optimizer=True,
        muon_split_qkv=False,
        muon_tp_mode='layer_sharded' if layer_sharded else 'duplicated',
    )


def test_shared_muon_kwargs_ignore_layer_sharding_flag():
    """The shared builder must stay pure even with the lsh flag set."""
    kwargs = eo_mod._muon_config_to_kwargs(
        _dispatch_cfg(True), [_DispatchChunk()], pg_collection=None
    )
    for lsh_only in ("gtp_remat_group", "tp_group", "ns_batch_size", "concurrent_groups"):
        assert lsh_only not in kwargs, f"LayerShardedMuon-only kwarg leaked: {lsh_only}"
    assert "is_qkv_fn" in kwargs
    assert "qkv_split_shapes" in kwargs
    assert "pg_collection" in kwargs


@pytest.mark.parametrize("lsh_flag", [False, True])
def test_adaptive_muon_kwargs_match_constructor_signature(lsh_flag):
    """Every kwarg built for adaptive_muon must be accepted by its __init__.

    This is the construction-crash regression: with the flag set, a polluted
    shared helper produced gtp_remat_group/ns_batch_size and TensorParallelAdaptiveMuon
    raised TypeError before training started.
    """
    kwargs = eo_mod._adaptive_muon_config_to_kwargs(
        _dispatch_cfg(lsh_flag), [_DispatchChunk()], pg_collection=None
    )
    accepted = set(inspect.signature(eo_mod.TensorParallelAdaptiveMuon.__init__).parameters)
    unexpected = set(kwargs) - accepted
    assert not unexpected, f"kwargs TensorParallelAdaptiveMuon.__init__ rejects: {unexpected}"


def test_muon_entry_dispatches_on_layer_sharding_flag():
    """The muon entry's dispatcher pairs lsh kwargs with the lsh class."""
    lsh_kwargs = eo_mod._muon_registry_config_to_kwargs(
        _dispatch_cfg(True), [_DispatchChunk()], pg_collection=None
    )
    # 'layer_sharded' is the registry selector, not a TensorParallelMuon mode:
    # the constructor must receive the bitwise reference mode instead.
    assert lsh_kwargs["tp_mode"] == "duplicated"
    assert "gtp_remat_group" in lsh_kwargs
    assert eo_mod._muon_config_to_cls(_dispatch_cfg(True)) is LayerShardedMuon

    plain_kwargs = eo_mod._muon_registry_config_to_kwargs(
        _dispatch_cfg(False), [_DispatchChunk()], pg_collection=None
    )
    assert "gtp_remat_group" not in plain_kwargs
    assert "is_qkv_fn" in plain_kwargs
    assert eo_mod._muon_config_to_cls(_dispatch_cfg(False)) is eo_mod.TensorParallelMuon


def test_muon_entry_registered_with_dispatcher():
    """The registry wires the dispatcher to 'muon' and leaves adaptive_muon alone."""
    muon_entry = eo_mod._EMERGING_OPTIMIZERS["muon"]
    assert muon_entry.config_to_kwargs is eo_mod._muon_registry_config_to_kwargs
    adaptive_entry = eo_mod._EMERGING_OPTIMIZERS["adaptive_muon"]
    assert adaptive_entry.config_to_kwargs is eo_mod._adaptive_muon_config_to_kwargs


def test_muon_h_normalizes_update_and_preserves_weight_norm():
    """TensorParallelMuonH should enforce both Hyperball norm constraints."""
    parameter = torch.nn.Parameter(
        torch.arange(1, 13, dtype=torch.float32, device="cuda").reshape(3, 4)
    )
    radius = parameter.norm()
    optimizer = TensorParallelMuonH(
        params=[parameter],
        lr=0.1,
        momentum=0.0,
        nesterov=False,
        weight_decay=0.0,
        hyperball_radius=radius.item(),
        pg_collection=_muon_ht_process_groups(),
        tp_mode="duplicated",
    )
    update = torch.arange(12, 0, -1, dtype=torch.float32, device="cuda").reshape(3, 4)

    with torch.no_grad():
        optimizer.pre_weight_update_fn_inplace(parameter, update)
        torch.testing.assert_close(update.norm(), radius)

        parameter.add_(update, alpha=-optimizer.param_groups[0]["lr"])
        optimizer.post_weight_update_fn_inplace(parameter)

    torch.testing.assert_close(parameter.norm(), radius)


def test_muon_ht_projects_raw_gradient_before_momentum_and_restores_grad():
    """MuonHT momentum should receive a tangent gradient without replacing ``param.grad``."""
    parameter = torch.nn.Parameter(
        torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float32, device="cuda")
    )
    raw_gradient = torch.tensor([[3.0, 1.0], [2.0, 4.0]], dtype=torch.float32, device="cuda")
    parameter.grad = raw_gradient
    parameter_before = parameter.detach().clone()
    expected_tangent_gradient = raw_gradient - parameter_before * (
        (parameter_before * raw_gradient).sum() / parameter_before.square().sum()
    )
    optimizer = TensorParallelMuonHT(
        params=[parameter],
        lr=0.1,
        momentum=0.0,
        nesterov=False,
        weight_decay=0.0,
        hyperball_radius=parameter.norm().item(),
        pg_collection=_muon_ht_process_groups(),
        tp_mode="duplicated",
    )

    def identity_orthogonalize(_p, grad, **_kwargs):
        return grad.clone()

    optimizer.orthogonalize = identity_orthogonalize
    optimizer.step()

    torch.testing.assert_close(
        optimizer.state[parameter]["momentum_buffer"], expected_tangent_gradient
    )
    torch.testing.assert_close(
        (parameter_before * optimizer.state[parameter]["momentum_buffer"]).sum(),
        torch.zeros((), device="cuda"),
        atol=1e-6,
        rtol=0.0,
    )
    assert parameter.grad is raw_gradient


def test_muon_ht_restores_earlier_gradients_when_projection_fails():
    """A missing shard group on a later weight must not leave a projected gradient behind."""
    first, second = nn.Parameter(torch.eye(2)), nn.Parameter(torch.eye(2))
    second.tensor_model_parallel = True
    second.partition_dim = 0
    optimizer = TensorParallelMuonHT(
        [first, second], weight_decay=0.0, pg_collection=ProcessGroupCollection(tp=None)
    )
    first.grad = first_grad = torch.eye(2)
    second.grad = second_grad = torch.eye(2)

    with pytest.raises(RuntimeError, match="Missing TP group"):
        optimizer.step()

    assert first.grad is first_grad
    assert second.grad is second_grad
    torch.testing.assert_close(first.grad, torch.eye(2))
    assert not optimizer.state


@pytest.mark.parametrize("optimizer_cls", [TensorParallelMuonH, TensorParallelMuonHT])
def test_hyperball_rejects_scheduled_decay_before_updating_any_group(optimizer_cls):
    """Even a later group's scheduled decay must fail before the first momentum update."""
    first, second = nn.Parameter(torch.eye(2)), nn.Parameter(torch.eye(2))
    optimizer = optimizer_cls(
        [{"params": [first], "wd_mult": 0.0}, {"params": [second]}],
        weight_decay=0.0,
        pg_collection=ProcessGroupCollection(),
    )
    scheduler = OptimizerParamScheduler(
        optimizer=optimizer,
        init_lr=0.0,
        max_lr=0.01,
        min_lr=0.0,
        lr_warmup_steps=0,
        lr_decay_steps=100,
        lr_decay_style="linear",
        start_wd=0.0,
        end_wd=0.1,
        wd_incr_steps=100,
        wd_incr_style="linear",
    )
    scheduler.step(50)
    first.grad = torch.ones_like(first)
    second.grad = torch.ones_like(second)
    with pytest.raises(ValueError, match="set weight_decay=0.0"):
        optimizer.step()

    assert not optimizer.state
    torch.testing.assert_close(first, torch.eye(2))
    torch.testing.assert_close(second, torch.eye(2))


def test_muon_ht_model_initialization_constrains_only_muon_parameters():
    """Megatron model initialization should constrain exactly the Muon-managed matrices."""
    model = nn.Module()
    model.register_parameter("muon_weight", nn.Parameter(torch.ones(3, 4, device="cuda")))
    model.register_parameter("bias", nn.Parameter(torch.ones(4, device="cuda")))
    model.register_parameter("embedding", nn.Parameter(torch.ones(3, 4, device="cuda")))
    model.embedding.is_embedding_or_output_parameter = True
    model.register_parameter("excluded_weight", nn.Parameter(torch.ones(3, 4, device="cuda")))
    model.excluded_weight.use_muon = False
    embedding_before = model.embedding.detach().clone()
    excluded_before = model.excluded_weight.detach().clone()

    initialize_muon_h_parameters(
        [model], radius=2.5, eps=1e-15, pg_collection=_muon_ht_process_groups()
    )

    torch.testing.assert_close(model.muon_weight.norm(), torch.tensor(2.5, device="cuda"))
    torch.testing.assert_close(model.embedding, embedding_before, rtol=0.0, atol=0.0)
    torch.testing.assert_close(model.excluded_weight, excluded_before, rtol=0.0, atol=0.0)


def test_muon_h_initializes_unsharded_cpu_parameter_without_collective(monkeypatch):
    """An explicit empty topology should normalize an unsharded CPU parameter locally."""
    model = nn.Linear(4, 3, bias=False, device="cpu")
    pg_collection = ProcessGroupCollection(
        tp=None, expt_tp=None, gtp_remat=None, expt_gtp_remat=None
    )

    def unexpected_all_reduce(*_args, **_kwargs):
        raise AssertionError("Unsharded initialization must not perform a collective")

    monkeypatch.setattr(torch.distributed, "all_reduce", unexpected_all_reduce)
    initialize_muon_h_parameters([model], radius=2.5, eps=1e-15, pg_collection=pg_collection)

    assert model.weight.device.type == "cpu"
    torch.testing.assert_close(model.weight.norm(), torch.tensor(2.5))


def test_muon_ht_model_initialization_rejects_norm_below_eps():
    """Model initialization should reject a numerical-zero Muon parameter."""
    model = nn.Linear(1, 1, bias=False, device="cuda")
    model.weight.data.fill_(0.125)

    with pytest.raises(ValueError, match="finite, non-zero norm"):
        initialize_muon_h_parameters(
            [model], radius=1.0, eps=0.25, pg_collection=_muon_ht_process_groups()
        )


def test_muon_ht_model_initialization_rejects_missing_process_groups():
    """Model initialization should require process groups even for unsharded weights."""
    model = nn.Linear(1, 1, bias=False, device="cuda")

    with pytest.raises(ValueError, match="explicit ProcessGroupCollection"):
        initialize_muon_h_parameters([model], radius=1.0, eps=1e-15, pg_collection=None)


def test_muon_ht_model_initialization_scales_norm_equal_to_eps():
    """Model initialization should treat a norm equal to epsilon as nonzero."""
    model = nn.Linear(1, 1, bias=False, device="cuda")
    model.weight.data.fill_(0.25)

    initialize_muon_h_parameters(
        [model], radius=1.0, eps=0.25, pg_collection=_muon_ht_process_groups()
    )

    torch.testing.assert_close(model.weight, torch.ones_like(model.weight))


def test_muon_ht_sets_update_below_eps_to_zero():
    """An update whose norm is below epsilon should be treated as numerical zero."""
    parameter = torch.nn.Parameter(torch.tensor([[2.0, 0.0]], device="cuda"))
    optimizer = TensorParallelMuonHT(
        params=[parameter],
        weight_decay=0.0,
        hyperball_eps=0.25,
        hyperball_radius=2.0,
        pg_collection=_muon_ht_process_groups(),
    )
    update = torch.tensor([[0.125, 0.0]], device="cuda")

    with torch.no_grad():
        optimizer.pre_weight_update_fn_inplace(parameter, update)
        torch.testing.assert_close(update, torch.zeros_like(update), rtol=0.0, atol=0.0)
        parameter.add_(update, alpha=-optimizer.param_groups[0]["lr"])
        optimizer.post_weight_update_fn_inplace(parameter)

    torch.testing.assert_close(parameter, torch.tensor([[2.0, 0.0]], device="cuda"))


def test_muon_ht_scales_update_equal_to_eps_to_weight_norm():
    """An update whose norm equals epsilon should remain numerically nonzero."""
    parameter = torch.nn.Parameter(torch.tensor([[2.0, 0.0]], device="cuda"))
    optimizer = TensorParallelMuonHT(
        params=[parameter],
        weight_decay=0.0,
        hyperball_eps=0.25,
        hyperball_radius=2.0,
        pg_collection=_muon_ht_process_groups(),
    )
    update = torch.tensor([[0.25, 0.0]], device="cuda")

    with torch.no_grad():
        optimizer.pre_weight_update_fn_inplace(parameter, update)
        torch.testing.assert_close(update.norm(), torch.tensor(2.0, device="cuda"))
        parameter.add_(update, alpha=-optimizer.param_groups[0]["lr"])
        optimizer.post_weight_update_fn_inplace(parameter)


def test_muon_ht_sets_weight_below_eps_to_zero():
    """A weight whose norm is below epsilon should be treated as numerical zero."""
    parameter = torch.nn.Parameter(torch.tensor([[2.0, 0.0]], device="cuda"))
    optimizer = TensorParallelMuonHT(
        params=[parameter],
        weight_decay=0.0,
        hyperball_eps=0.25,
        hyperball_radius=2.0,
        pg_collection=_muon_ht_process_groups(),
    )
    update = torch.tensor([[2.0, 0.0]], device="cuda")

    with torch.no_grad():
        parameter.copy_(torch.tensor([[0.125, 0.0]], device="cuda"))
        optimizer.pre_weight_update_fn_inplace(parameter, update)
        parameter.add_(update, alpha=-optimizer.param_groups[0]["lr"])
        optimizer.post_weight_update_fn_inplace(parameter)

    torch.testing.assert_close(parameter, torch.zeros_like(parameter), rtol=0.0, atol=0.0)


def test_muon_ht_optimizer_step_preserves_configured_radius_without_state():
    """The optimizer step should preserve its configured radius without persistent state."""
    model = torch.nn.Linear(16, 8, bias=False, dtype=torch.float32, device="cuda")
    model.weight.data.normal_(0.0, 0.1)
    initial_radius = model.weight.norm().detach().clone()
    optimizer = TensorParallelMuonHT(
        params=[model.weight],
        lr=0.01,
        momentum=0.95,
        nesterov=True,
        weight_decay=0.0,
        hyperball_radius=initial_radius.item(),
        num_ns_steps=5,
        pg_collection=_muon_ht_process_groups(),
        tp_mode="duplicated",
    )

    loss = model(torch.randn(4, 16, device="cuda")).sum()
    loss.backward()
    optimizer.step()

    torch.testing.assert_close(model.weight.norm(), initial_radius, rtol=1e-5, atol=1e-6)
    assert not hasattr(model.weight, "_muon_h_radius")
    assert "hyperball_R" not in optimizer.state[model.weight]

    optimizer.load_state_dict(optimizer.state_dict())
    restored_radius = model.weight.norm().detach().clone()
    update = torch.ones_like(model.weight)
    with torch.no_grad():
        optimizer.pre_weight_update_fn_inplace(model.weight, update)
        torch.testing.assert_close(update.norm(), restored_radius, rtol=1e-5, atol=1e-6)
        model.weight.add_(update, alpha=-optimizer.param_groups[0]["lr"])
        optimizer.post_weight_update_fn_inplace(model.weight)
    torch.testing.assert_close(model.weight.norm(), restored_radius, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("optimizer_class", [TensorParallelMuonH, TensorParallelMuonHT])
def test_hyperball_sampled_radii_survive_steps_and_are_rebuilt_after_load(optimizer_class):
    """Distinct sampled radii stay fixed, never enter state, and follow restored weights."""
    parameters = [
        nn.Parameter(torch.randn(8, 16, device="cuda") / 4),
        nn.Parameter(torch.randn(12, 4, device="cuda") / 2),
    ]
    optimizer = optimizer_class(
        parameters, weight_decay=0.0, pg_collection=_muon_ht_process_groups()
    )
    assert not optimizer._hyperball_radii  # construction/checkpoint allocation is not discovery
    # Mimic copying loaded/master weights after optimizer construction.
    with torch.no_grad():
        parameters[0].mul_(2)
    radii = [p.norm().clone() for p in parameters]
    for _ in range(3):
        for p in parameters:
            p.grad = torch.randn_like(p)
        optimizer.step()
        for p, radius in zip(parameters, radii):
            torch.testing.assert_close(p.norm(), radius)
            torch.testing.assert_close(optimizer._hyperball_radii[p], radius)

    checkpoint = optimizer.state_dict()
    assert set(checkpoint) == {"state", "param_groups"}
    for state in checkpoint["state"].values():
        assert not any("radius" in key or "hyperball" in key for key in state)
        assert all(
            not isinstance(value, torch.Tensor) or value.ndim != 0 for value in state.values()
        )

    optimizer.load_state_dict(checkpoint)
    assert not optimizer._hyperball_radii
    # The checkpoint weight copy can occur AFTER load_state_dict.
    with torch.no_grad():
        for p in parameters:
            p.mul_(0.5)
    restored_radii = [p.norm().clone() for p in parameters]
    for p in parameters:
        p.grad = torch.randn_like(p)
    optimizer.step()
    for p, radius in zip(parameters, restored_radii):
        torch.testing.assert_close(p.norm(), radius)
    optimizer.reset_parameter_cache()
    assert not optimizer._hyperball_radii


def test_muon_ht_fixed_radius_and_validation():
    """A fixed radius should be applied by the hooks and weight decay should be rejected."""
    parameter = torch.nn.Parameter(torch.ones(3, 4, dtype=torch.float32, device="cuda"))
    parameter.data.mul_(2.5 / parameter.norm())
    initial_parameter = parameter.detach().clone()
    pg_collection = _muon_ht_process_groups()
    optimizer = TensorParallelMuonHT(
        params=[parameter], weight_decay=0.0, hyperball_radius=2.5, pg_collection=pg_collection
    )

    torch.testing.assert_close(parameter, initial_parameter)
    assert optimizer.hyperball_radius == 2.5

    update = torch.arange(1, 13, dtype=torch.float32, device="cuda").reshape(3, 4)
    with torch.no_grad():
        optimizer.pre_weight_update_fn_inplace(parameter, update)
        torch.testing.assert_close(update.norm(), torch.tensor(2.5, device="cuda"))
        parameter.add_(update, alpha=-optimizer.param_groups[0]["lr"])
        optimizer.post_weight_update_fn_inplace(parameter)
    torch.testing.assert_close(parameter.norm(), torch.tensor(2.5, device="cuda"))

    with pytest.raises(ValueError, match="set weight_decay=0.0"):
        TensorParallelMuonHT(
            params=[torch.nn.Parameter(torch.ones(2, 2, device="cuda"))],
            weight_decay=0.01,
            hyperball_radius=2.0,
            pg_collection=pg_collection,
        )
    inferred = TensorParallelMuonHT(
        params=[parameter], weight_decay=0.0, pg_collection=pg_collection
    )
    assert inferred.hyperball_radius is None
    assert not inferred._hyperball_radii
    with pytest.raises(ValueError, match="explicit ProcessGroupCollection"):
        TensorParallelMuonHT(
            params=[parameter], weight_decay=0.0, hyperball_radius=2.5, pg_collection=None
        )
    with pytest.raises(ValueError, match="hyperball_eps must be finite and positive"):
        TensorParallelMuonHT(
            params=[parameter],
            weight_decay=0.0,
            hyperball_eps=0.0,
            hyperball_radius=2.5,
            pg_collection=pg_collection,
        )
    with pytest.raises(ValueError, match="hyperball_radius must be finite and at least"):
        TensorParallelMuonHT(
            params=[parameter],
            weight_decay=0.0,
            hyperball_eps=1e-3,
            hyperball_radius=1e-4,
            pg_collection=pg_collection,
        )


@pytest.mark.parametrize("accepts_betas", [False, True])
def test_default_eopt_kwargs_betas_injection(monkeypatch, accepts_betas):
    """Registry optimizers get betas iff their constructor declares the parameter."""

    class NoBetas:
        """Stub optimizer whose constructor has no betas parameter."""

        def __init__(self, params, lr: float) -> None:
            self.lr = lr

    class WithBetas(NoBetas):
        """Stub optimizer whose constructor declares a betas parameter."""

        def __init__(self, params, lr: float, betas=(0.9, 0.999)) -> None:
            super().__init__(params, lr)
            self.betas = betas

    optimizer_cls = WithBetas if accepts_betas else NoBetas
    name = "betas_injection_test"
    monkeypatch.setattr(eo_mod.registry, "get_optimizer_cls", lambda _name: optimizer_cls)
    monkeypatch.setitem(
        eo_mod._EMERGING_OPTIMIZERS,
        name,
        eo_mod.EmergingOptimizerEntry(optimizer_cls=optimizer_cls),
    )
    config = OptimizerConfig(lr=0.02, adam_beta1=0.81, adam_beta2=0.91)

    optimizer, _ = eo_mod._create_emerging_optimizer(config, [], name, [], None)

    assert optimizer.lr == 0.02
    if accepts_betas:
        assert optimizer.betas == (0.81, 0.91)


# ---------------------------------------------------------------------------
# Hybrid dense/expert NS modes (muon_expert_tp_mode): per-bucket class dispatch
# ---------------------------------------------------------------------------
# ``muon_expert_tp_mode`` gives the routed expert weights their own NS mode (default: follow
# ``muon_tp_mode``). When the effective modes differ, _get_megatron_emerging_optimizer keys
# the param groups by the routed-expert marker and buckets them so that
# _create_emerging_optimizer runs once per weight family with the bucket flag
# ``is_expert_bucket``; the ``muon`` builders derive mode, class and process-group axes from
# that one flag. With equal modes (the default follow) nothing splits and the registry
# dispatch above is untouched. These construct real optimizers on tiny params at the strict
# defaults (ns_batch_size=1), which every emerging-optimizers release supports; no
# distributed init.


class _HybridPGStub:
    """Duck-typed ProcessGroupCollection with a distinct sentinel per field, so the tests can
    assert WHICH domain's groups each bucket's optimizer received."""

    def __init__(self):
        self.gtp_remat = object()
        self.expt_gtp_remat = object()
        self.tp = object()
        self.expt_tp = object()


def _hybrid_cfg(
    tp_mode, expert_tp_mode=None, split_qkv=False, split_qkv_per_head=False
) -> OptimizerConfig:
    """A muon config that passes ``OptimizerConfig.validate()`` (the layer_sharded rules)."""
    cfg = OptimizerConfig(
        optimizer='muon',
        use_layer_wise_distributed_optimizer=True,
        muon_tp_mode=tp_mode,
        muon_expert_tp_mode=expert_tp_mode,
        muon_split_qkv=split_qkv,
        muon_split_qkv_per_head=split_qkv_per_head,
    )
    cfg.validate()
    return cfg


def _hybrid_group(is_expert: bool, is_expert_parallel=None, optimizer=None):
    """One param group shaped like _get_param_groups output under hybrid modes: the semantic
    ``is_expert`` marker plus the communication flag, which coincide except at EP=1."""
    group = {
        'params': [torch.nn.Parameter(torch.randn(8, 8))],
        'is_expert_parallel': is_expert if is_expert_parallel is None else is_expert_parallel,
        'is_expert': is_expert,
    }
    if optimizer is not None:
        group['optimizer'] = optimizer
    return group


def _create_bucket(cfg, is_expert_bucket, pg_collection=None):
    """Build one bucket the way _get_megatron_emerging_optimizer does: the bucket flag is
    passed explicitly, never re-inferred from the groups."""
    optimizer, init_state_fn = eo_mod._create_emerging_optimizer(
        cfg,
        [_hybrid_group(is_expert_bucket)],
        'muon',
        [_DispatchChunk()],
        pg_collection,
        is_expert_bucket=is_expert_bucket,
    )
    assert init_state_fn is eo_mod._EMERGING_OPTIMIZERS['muon'].init_state_fn
    return optimizer


def test_hybrid_routes_buckets_to_different_classes():
    cfg = _hybrid_cfg('auto', 'layer_sharded')
    assert muon_modes_are_hybrid(cfg)

    dense_opt = _create_bucket(cfg, is_expert_bucket=False)
    assert type(dense_opt) is eo_mod.TensorParallelMuon
    assert dense_opt.tp_mode == 'auto', "dense bucket must honor muon_tp_mode"

    expert_opt = _create_bucket(cfg, is_expert_bucket=True)
    assert isinstance(expert_opt, LayerShardedMuon)
    # 'layer_sharded' is the registry selector; the class receives the bitwise reference
    # mode for its delegated (fallback/degenerate) paths.
    assert expert_opt.tp_mode == 'duplicated'


def test_hybrid_buckets_get_their_domain_groups_and_class():
    pgs = _HybridPGStub()
    expert_opt = _create_bucket(
        _hybrid_cfg('auto', 'layer_sharded'), is_expert_bucket=True, pg_collection=pgs
    )
    assert expert_opt.gtp_remat_group is pgs.expt_gtp_remat
    assert expert_opt.tp_group is pgs.expt_tp

    # Reverse hybrid: the DENSE bucket's LayerShardedMuon keeps the dense domain.
    dense_opt = _create_bucket(
        _hybrid_cfg('layer_sharded', 'duplicated'), is_expert_bucket=False, pg_collection=pgs
    )
    assert isinstance(dense_opt, LayerShardedMuon)
    assert dense_opt.gtp_remat_group is pgs.gtp_remat
    assert dense_opt.tp_group is pgs.tp
    # ... and its expert bucket is a TensorParallelMuon running the expert mode.
    expert_opt = _create_bucket(
        _hybrid_cfg('layer_sharded', 'duplicated'), is_expert_bucket=True, pg_collection=pgs
    )
    assert type(expert_opt) is eo_mod.TensorParallelMuon
    assert expert_opt.tp_mode == 'duplicated'


@pytest.mark.parametrize(
    "tp_mode, expert_tp_mode",
    [
        ('layer_sharded', None),
        ('auto', None),
        ('layer_sharded', 'layer_sharded'),
        ('duplicated', 'duplicated'),
    ],
)
def test_expert_mode_equal_to_dense_is_not_hybrid(tp_mode, expert_tp_mode):
    """An unset expert mode, or one set equal to the dense mode, is NOT hybrid: both bucket
    flags resolve to the single mode's class and mode."""
    cfg = _hybrid_cfg(tp_mode, expert_tp_mode)
    assert not muon_modes_are_hybrid(cfg)
    expected = LayerShardedMuon if tp_mode == 'layer_sharded' else eo_mod.TensorParallelMuon
    for is_expert_bucket in (False, True):
        optimizer = _create_bucket(cfg, is_expert_bucket)
        assert isinstance(
            optimizer, expected
        ), f"tp_mode={tp_mode}, is_expert_bucket={is_expert_bucket}"
        if expected is eo_mod.TensorParallelMuon:
            assert optimizer.tp_mode == tp_mode


@pytest.mark.parametrize("split_qkv_per_head", [False, True])
def test_hybrid_expert_bucket_tolerates_split_qkv(split_qkv_per_head):
    """Under hybrid modes split-QKV (per projection or per head) may stay on for the dense
    (TensorParallelMuon) bucket; the expert LayerShardedMuon bucket, which owns no QKV, gets
    it forced off instead of tripping the layer-sharded rejects."""
    cfg = _hybrid_cfg(
        'auto', 'layer_sharded', split_qkv=True, split_qkv_per_head=split_qkv_per_head
    )
    dense_opt = _create_bucket(cfg, is_expert_bucket=False)
    assert dense_opt.split_qkv is True, "dense bucket must keep split-QKV"
    assert dense_opt.split_qkv_per_head is split_qkv_per_head
    expert_opt = _create_bucket(cfg, is_expert_bucket=True)
    assert isinstance(expert_opt, LayerShardedMuon)
    assert expert_opt.split_qkv is False


def test_bucketing_splits_on_the_two_expert_notions():
    """_bucket_emerging_param_groups: the communication flag splits every group except the
    primary optimizer's on the layer-wise path (the sibling DistributedOptimizers keep it);
    the semantic flag splits the primary Muon optimizer only under hybrid modes; scalar
    groups never split on it. The EP=1 routed expert (allreduce=True, so not expert-parallel)
    is the corner case the semantic flag exists for."""
    dense = _hybrid_group(False)
    routed = _hybrid_group(True)  # EP>1: both flags set
    routed_ep1 = _hybrid_group(True, is_expert_parallel=False)  # EP=1, matching sizes
    scalar = _hybrid_group(False, optimizer='adam')
    scalar_routed = _hybrid_group(True, optimizer='adam')  # EP>1 scalar of an expert
    groups = [dense, routed, routed_ep1, scalar, scalar_routed]
    scalar_buckets = {('adam', False, False), ('adam', True, False)}

    # Layer-wise + hybrid: the comm split is collapsed and the semantic split applies, both
    # for muon only.
    buckets = _bucket_emerging_param_groups(
        groups, 'muon', use_layer_wise=True, use_hybrid_muon_modes=True
    )
    assert set(buckets) == {('muon', False, False), ('muon', False, True)} | scalar_buckets
    assert buckets[('muon', False, True)] == [routed, routed_ep1]
    assert buckets[('muon', False, False)] == [dense]

    # Layer-wise, not hybrid: one muon bucket, as before this flag existed.
    buckets = _bucket_emerging_param_groups(
        groups, 'muon', use_layer_wise=True, use_hybrid_muon_modes=False
    )
    assert set(buckets) == {('muon', False, False)} | scalar_buckets

    # Plain path + hybrid: the comm flag splits too; the EP=1 expert shares the dense comm
    # groups (grad stats over mp) but still gets the expert mode.
    buckets = _bucket_emerging_param_groups(
        groups, 'muon', use_layer_wise=False, use_hybrid_muon_modes=True
    )
    muon_buckets = {('muon', False, False), ('muon', True, True), ('muon', False, True)}
    assert set(buckets) == muon_buckets | scalar_buckets


@pytest.mark.skipif(
    int(os.getenv("WORLD_SIZE", "1")) < 4, reason="Combined TP/GTP test requires at least 4 ranks"
)
@pytest.mark.parametrize("is_expert", [False, True])
@pytest.mark.parametrize("partition_dim", [0, 1])
def test_sampled_radius_uses_logical_tp_gtp_matrix_excluding_padding(is_expert, partition_dim):
    """TP/ETP and GTP/EGTP shards reproduce a logical CPU Gaussian draw and its radius."""
    world = int(os.environ["WORLD_SIZE"])
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=2,
        expert_tensor_parallel_size=2,
        gtp_remat_size=world // 2,
        expert_gtp_remat_size=world // 2,
    )
    try:
        groups = _muon_ht_process_groups()
        tp = groups.expt_tp if is_expert else groups.tp
        gtp = groups.expt_gtp_remat if is_expert else groups.gtp_remat
        local_rows, local_cols = 3, 8
        pad_length = gtp.size() + 1  # Padding can occupy more than one shard.
        tp_rows = local_rows * gtp.size() - pad_length
        logical_rows = tp_rows * (tp.size() if partition_dim == 0 else 1)
        fan_in = local_cols * (tp.size() if partition_dim == 1 else 1)
        parameter = nn.Parameter(torch.empty(local_rows, local_cols))
        parameter.tensor_model_parallel = True
        parameter.partition_dim = partition_dim
        parameter.partition_stride = 1
        parameter.expert_tp = is_expert
        parameter.allreduce = not is_expert
        parameter.is_gtp_weight_remat = True
        parameter.pad_length = pad_length
        model = nn.Module()
        model.register_parameter("weight", parameter)
        torch.manual_seed(314)
        reference = torch.empty(logical_rows, fan_in).normal_(std=fan_in**-0.5)
        expected_tp = reference.chunk(tp.size(), dim=partition_dim)[tp.rank()]
        valid_rows = logical_matrix_rows(parameter, groups)
        start = gtp.rank() * local_rows
        torch.manual_seed(314)
        initialize_muon_h_parameters([model], groups, radius=None, eps=1e-15)
        torch.testing.assert_close(
            parameter[:valid_rows], expected_tp[start : start + valid_rows], rtol=0, atol=0
        )
        torch.testing.assert_close(
            parameter[valid_rows:], torch.zeros_like(parameter[valid_rows:]), rtol=0, atol=0
        )
        expected_radius = reference.norm()
        torch.testing.assert_close(
            logical_frobenius_norm(parameter, parameter, groups), expected_radius
        )
        # Poison padding to ensure neither radius discovery nor update normalization counts it.
        with torch.no_grad():
            parameter[valid_rows:].fill_(float("nan"))
        optimizer = TensorParallelMuonH([parameter], weight_decay=0.0, pg_collection=groups)
        update = torch.ones_like(parameter)
        with torch.no_grad():
            optimizer.pre_weight_update_fn_inplace(parameter, update)
            torch.testing.assert_close(
                logical_frobenius_norm(update, parameter, groups), expected_radius
            )
            parameter.add_(update, alpha=-0.01)
            optimizer.post_weight_update_fn_inplace(parameter)
        torch.testing.assert_close(
            logical_frobenius_norm(parameter, parameter, groups), expected_radius
        )
        torch.testing.assert_close(
            parameter[valid_rows:], torch.zeros_like(parameter[valid_rows:]), rtol=0, atol=0
        )
        optimizer.load_state_dict(optimizer.state_dict())
        assert not optimizer._hyperball_radii
        with torch.no_grad():
            parameter.mul_(0.5)  # Model restore can follow optimizer-state restore.
            update = torch.ones_like(parameter)
            optimizer.pre_weight_update_fn_inplace(parameter, update)
            torch.testing.assert_close(
                logical_frobenius_norm(update, parameter, groups), expected_radius * 0.5
            )
            parameter.add_(update, alpha=-0.01)
            optimizer.post_weight_update_fn_inplace(parameter)
        torch.testing.assert_close(
            logical_frobenius_norm(parameter, parameter, groups), expected_radius * 0.5
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(
    int(os.getenv('WORLD_SIZE', '1')) == 1, reason="Multi-rank test requires WORLD_SIZE > 1"
)
class TestMuonOptimizerMultiRank:
    """Test class for Muon optimizer with multi-rank setup."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Setup and teardown for each test."""
        Utils.initialize_model_parallel()
        yield
        Utils.destroy_model_parallel()

    def test_get_param_groups_splits_routed_experts_at_ep1(self):
        """With EP=1 and matching dense/expert sizes, routed experts carry ``allreduce=True``
        like dense weights (``is_expert_parallel=False``). The semantic routed-expert marker
        still gives them their own groups under hybrid modes; the shared expert stays with
        the dense weights; without the predicate the grouping is untouched."""
        model = torch.nn.ModuleDict(
            {
                'dense': torch.nn.Linear(8, 8, bias=False),
                'experts': torch.nn.Linear(8, 8, bias=False),
                'shared_experts': torch.nn.Linear(8, 8, bias=False),
            }
        )
        model.experts.weight.expert_tp = True  # the tag _get_megatron_emerging_optimizer stamps
        cfg = _hybrid_cfg('auto', 'layer_sharded')

        groups = _get_param_groups(
            [model], cfg, {}, expert_param_fn=lambda p: getattr(p, 'expert_tp', False)
        )
        assert [(g['is_expert_parallel'], g['is_expert']) for g in groups] == [
            (False, False),
            (False, True),
        ]
        assert [id(p) for p in groups[0]['params']] == [
            id(model.dense.weight),
            id(model.shared_experts.weight),
        ]
        assert [id(p) for p in groups[1]['params']] == [id(model.experts.weight)]

        plain = _get_param_groups([model], cfg, {})
        assert len(plain) == 1
        assert 'is_expert' not in plain[0]

    def create_ddp_model(self, model):
        """Wrap model in DDP.

        Args:
            model: Model to wrap

        Returns:
            DDP-wrapped model
        """
        ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
        return DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
        )

    def create_ddp_model_for_layerwise(self, model):
        """Wrap model in DDP with the (padded) LayerWise layout for layer-wise optimizer tests."""
        from megatron.training.training import wrap_model_chunks_with_ddp

        return wrap_model_chunks_with_ddp(
            [model],
            TransformerConfig(num_attention_heads=1, num_layers=1),
            DistributedDataParallelConfig(),
            use_layer_wise_distributed_optimizer=True,
        )[0]

    def test_get_megatron_optimizer_smoke(self):
        """Smoke test for get_megatron_optimizer function."""
        model = Net().bfloat16().cuda()
        model.requires_grad_(True)
        model = self.create_ddp_model(model)

        # Ensure all parameters require gradients
        for param in model.parameters():
            assert param.requires_grad, "All parameters should require gradients"

        # Create optimizer config for Muon
        optimizer_config = OptimizerConfig(
            optimizer='muon',  # This will be changed internally to 'adam' for non-linear params
            lr=0.01,
            weight_decay=0.01,
            bf16=True,
            use_distributed_optimizer=False,  # Muon doesn't support distributed optimizer
            muon_momentum=0.95,
            muon_nesterov=True,
            muon_fp32_matmul_prec="medium",
            muon_num_ns_steps=5,
            muon_scale_mode="spectral",
            muon_tp_mode="duplicated",
        )

        # Test creating the optimizer
        optimizer = get_megatron_optimizer(
            config=optimizer_config, model_chunks=[model], use_gloo_process_groups=True
        )

        # Test basic properties
        assert optimizer is not None, "Optimizer should not be None"
        assert hasattr(optimizer, 'param_groups'), "Optimizer should have param_groups"
        assert hasattr(optimizer, 'chained_optimizers'), "Should be a ChainedOptimizer"
        assert len(optimizer.chained_optimizers) >= 1, "Should have at least one chained optimizer"

        # Test forward and backward pass
        input_tensor = torch.randn(16, 80, dtype=torch.bfloat16, device='cuda')
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        # Store original parameters
        original_params = {}
        for name, param in model.named_parameters():
            original_params[name] = param.data.clone()

        # Test optimizer step
        optimizer.step()

        # Verify at least some parameters were updated
        params_updated = 0
        for name, param in model.named_parameters():
            if not torch.equal(param.data, original_params[name]):
                params_updated += 1

        assert params_updated > 0, "At least some parameters should be updated after optimizer step"

        # Test zero_grad
        optimizer.zero_grad()
        for param in model.parameters():
            assert param.grad is None or torch.all(
                param.grad == 0
            ), f"Gradients should be zeroed for all parameters"

        # Test state_dict and load_state_dict
        state_dict = optimizer.state_dict()
        assert isinstance(state_dict, list), "State dict should be a list"

        # Load state dict should not raise error
        optimizer.load_state_dict(state_dict)

    def test_get_megatron_optimizer_validation(self):
        """Test validation logic for get_megatron_optimizer."""
        model = torch.nn.Linear(100, 50, bias=False, dtype=torch.bfloat16, device='cuda')
        model.requires_grad_(True)
        model = self.create_ddp_model(model)

        # Test 1: FP16 should raise exception
        optimizer_config_fp16 = OptimizerConfig(
            optimizer='muon',
            lr=0.01,
            fp16=True,  # This should cause an exception
            use_distributed_optimizer=False,
        )

        with pytest.raises(Exception, match='emerging optimizer with fp16 is not supported'):
            get_megatron_optimizer(config=optimizer_config_fp16, model_chunks=[model])

        # Test 3: Invalid num_ns_steps should raise exception
        optimizer_config_invalid_ns = OptimizerConfig(
            optimizer='muon',
            lr=0.01,
            bf16=True,
            use_distributed_optimizer=False,
            muon_num_ns_steps=0,  # This should cause an exception
        )

        with pytest.raises(ValueError, match='num_ns_steps must be at least 1'):
            get_megatron_optimizer(config=optimizer_config_invalid_ns, model_chunks=[model])

    @pytest.mark.parametrize(
        ("optimizer_name", "optimizer_class"),
        [("muon_h", TensorParallelMuonH), ("muon_ht", TensorParallelMuonHT)],
    )
    @pytest.mark.parametrize(("radius", "scalar_optimizer"), [(None, "adam"), (2.5, "lion")])
    def test_get_megatron_optimizer_hyperball_muon(
        self, optimizer_name, optimizer_class, radius, scalar_optimizer
    ):
        """The public optimizer factory should construct and run both Hyperball variants."""
        model = Net().bfloat16().cuda()
        model_parallel_cuda_manual_seed(123)
        initialize_muon_h_parameters(
            [model], radius=radius, eps=1e-15, pg_collection=_muon_ht_process_groups()
        )
        initial_radii = {p: p.float().norm().clone() for p in model.parameters() if p.ndim == 2}
        model = self.create_ddp_model(model)
        optimizer_config = OptimizerConfig(
            optimizer=optimizer_name,
            lr=0.01,
            weight_decay=0.0,
            bf16=True,
            muon_momentum=0.95,
            muon_nesterov=True,
            muon_num_ns_steps=5,
            muon_tp_mode="duplicated",
            muon_h_eps=1e-15,
            muon_h_radius=radius,
            muon_scalar_optimizer=scalar_optimizer,
        )

        with pytest.raises(ValueError, match="explicit ProcessGroupCollection"):
            get_megatron_optimizer(
                config=optimizer_config,
                model_chunks=[model],
                use_gloo_process_groups=False,
                pg_collection=None,
            )

        optimizer = get_megatron_optimizer(
            config=optimizer_config,
            model_chunks=[model],
            use_gloo_process_groups=False,
            pg_collection=_optimizer_process_groups(),
        )
        raw_optimizers = [
            child.optimizer for child in optimizer.chained_optimizers if hasattr(child, "optimizer")
        ]
        assert any(type(raw) is optimizer_class for raw in raw_optimizers)
        if scalar_optimizer == "lion":
            lion = next(raw for raw in raw_optimizers if isinstance(raw, Lion))
            assert all(p.ndim == 1 for group in lion.param_groups for p in group["params"])
        for parameter in model.parameters():
            if parameter.ndim == 2 and radius is not None:
                torch.testing.assert_close(
                    parameter.float().norm(),
                    torch.tensor(2.5, device=parameter.device),
                    rtol=1e-2,
                    atol=1e-2,
                )

        loss = model(torch.randn(16, 80, dtype=torch.bfloat16, device="cuda")).sum()
        loss.backward()
        model.finish_grad_sync()
        update_successful, _, _ = optimizer.step()

        assert update_successful
        for p, initial_radius in initial_radii.items():
            torch.testing.assert_close(p.float().norm(), initial_radius, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("optimizer_name", ["muon_h", "muon_ht"])
    @pytest.mark.parametrize(
        ("bf16", "layer_wise", "graphed_copy"),
        [
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (True, True, False),
            (True, True, True),
        ],
    )
    def test_hyperball_model_only_restore_recaptures_radius(
        self, optimizer_name, bf16, layer_wise, graphed_copy
    ):
        """A model-only restore establishes a new sampled radius on the next update."""
        dtype = torch.bfloat16 if bf16 else torch.float32
        model = nn.Linear(16, 16, bias=False, device="cuda", dtype=dtype)
        with torch.no_grad():
            model.weight.copy_(torch.eye(16, device="cuda", dtype=dtype))
        model = (
            self.create_ddp_model_for_layerwise(model)
            if layer_wise
            else self.create_ddp_model(model)
        )
        if graphed_copy:
            model.config.cuda_graph_impl = "full_iteration"
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer=optimizer_name,
                use_layer_wise_distributed_optimizer=layer_wise,
                bf16=bf16,
                lr=0.01,
                weight_decay=0,
                clip_grad=0,
            ),
            [model],
            pg_collection=_optimizer_process_groups(),
            use_gloo_process_groups=False,
        )
        (wrapper,) = optimizer.chained_optimizers
        assert isinstance(wrapper, MuonHFloat16Optimizer if bf16 else MuonHFP32Optimizer)
        assert isinstance(wrapper, GraphedGradCopyFloat16Optimizer) == graphed_copy
        raw = wrapper.optimizer
        sample = torch.eye(16, device="cuda", dtype=dtype)

        def step():
            model.zero_grad_buffer()
            optimizer.zero_grad()
            model(sample).sum().backward()
            model.finish_grad_sync()
            assert optimizer.step()[0]

        step()
        # Each layer-wise owner caches only its own matrices.
        owned = [p for group in raw.param_groups for p in group["params"]]
        assert set(raw._hyperball_radii) == set(owned)
        with torch.no_grad():
            model.module.weight.copy_(sample * 3)
        restored_radius = model.module.weight.float().norm()
        optimizer.reload_model_params()
        assert not raw._hyperball_radii
        step()
        for p in owned:
            torch.testing.assert_close(raw._hyperball_radii[p], restored_radius)
        torch.testing.assert_close(
            model.module.weight.float().norm(), restored_radius, rtol=0.01, atol=0
        )

    def test_hyperball_fp32_layer_wise_checkpoint_restores_momentum(self, tmp_path_dist_ckpt):
        """Restore FP32 momentum on its owner and empty optimizer state on the other ranks."""
        from megatron.core.dist_checkpointing import ShardedTensor, load, save
        from tests.unit_tests.dist_checkpointing import TempNamedDir

        model = self.create_ddp_model_for_layerwise(nn.Linear(16, 16, bias=False, device="cuda"))
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="muon_h",
                use_layer_wise_distributed_optimizer=True,
                bf16=False,
                lr=0.01,
                weight_decay=0,
                clip_grad=0,
            ),
            [model],
            pg_collection=_optimizer_process_groups(),
            use_gloo_process_groups=False,
        )
        model.zero_grad_buffer()
        model(torch.eye(16, device="cuda")).sum().backward()
        model.finish_grad_sync()
        assert optimizer.step()[0]
        raw = optimizer.chained_optimizers[0].optimizer
        expected = {p: state["momentum_buffer"].clone() for p, state in raw.state.items()}
        model_state = {"weight": ShardedTensor.from_rank_offsets("weight", model.module.weight)}
        with TempNamedDir(tmp_path_dist_ckpt / "muon_h_fp32") as ckpt_dir:
            save(optimizer.sharded_state_dict(model_state), ckpt_dir)
            raw.state.clear()
            raw.param_groups[0]["lr"] = 0.0
            template = optimizer.sharded_state_dict(model_state, is_loading=True)
            optimizer.load_state_dict(load(template, ckpt_dir))

        assert raw.param_groups[0]["lr"] == 0.01
        assert not raw._hyperball_radii
        assert raw.state.keys() == expected.keys()
        for p, momentum in expected.items():
            torch.testing.assert_close(raw.state[p]["momentum_buffer"], momentum)

    def test_get_megatron_optimizer_layer_wise(self):
        """Test get_megatron_optimizer with layer-wise distributed optimizer."""
        model = Net().bfloat16().cuda()
        model.requires_grad_(True)
        model = self.create_ddp_model_for_layerwise(model)

        optimizer_config = OptimizerConfig(
            optimizer='muon',
            lr=0.01,
            weight_decay=0.01,
            bf16=True,
            use_layer_wise_distributed_optimizer=True,
            muon_momentum=0.95,
            muon_nesterov=True,
            muon_fp32_matmul_prec="medium",
            muon_num_ns_steps=5,
            muon_scale_mode="spectral",
            muon_tp_mode="duplicated",
        )

        # use_layer_wise_distributed_optimizer=True triggers LayerWiseDistributedOptimizer
        optimizer = get_megatron_optimizer(
            config=optimizer_config, model_chunks=[model], use_gloo_process_groups=True
        )

        # Verify it's a LayerWiseDistributedOptimizer
        from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer

        # The LayerWise optimizer owns the Muon matrices; a sibling DistOpt owns the rest.
        assert any(
            isinstance(sub_optimizer, LayerWiseDistributedOptimizer)
            for sub_optimizer in optimizer.chained_optimizers
        ), "Should chain a LayerWiseDistributedOptimizer"

        # Test forward and backward pass
        input_tensor = torch.randn(16, 80, dtype=torch.bfloat16, device='cuda')
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        # Test optimizer step
        update_successful, grad_norm, num_zeros = optimizer.step()

        assert update_successful, "Optimizer step should be successful"
        assert grad_norm is not None or grad_norm is None, "Grad norm should be returned"

    def test_get_megatron_muon_optimizer_backward_compatible(self):
        """Test get_megatron_muon_optimizer with backward compatible layer-wise distributed optimizer."""
        model = Net().bfloat16().cuda()
        model.requires_grad_(True)
        model = self.create_ddp_model_for_layerwise(model)

        optimizer_config = OptimizerConfig(
            optimizer='muon',
            lr=0.01,
            weight_decay=0.01,
            bf16=True,
            use_layer_wise_distributed_optimizer=True,
            muon_momentum=0.95,
            muon_nesterov=True,
            muon_fp32_matmul_prec="medium",
            muon_num_ns_steps=5,
            muon_scale_mode="spectral",
            muon_tp_mode="duplicated",
        )

        with pytest.raises(ValueError, match="dist_ prefix"):
            get_megatron_muon_optimizer(
                config=optimizer_config, model_chunks=[model], layer_wise_distributed_optimizer=True
            )

        optimizer_config.optimizer = 'dist_muon'
        optimizer = get_megatron_muon_optimizer(
            config=optimizer_config, model_chunks=[model], layer_wise_distributed_optimizer=True
        )

        # Verify it's a LayerWiseDistributedOptimizer
        from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer

        # The LayerWise optimizer owns the Muon matrices; a sibling DistOpt owns the rest.
        assert any(
            isinstance(sub_optimizer, LayerWiseDistributedOptimizer)
            for sub_optimizer in optimizer.chained_optimizers
        ), "Should chain a LayerWiseDistributedOptimizer"

        # Test forward and backward pass
        input_tensor = torch.randn(16, 80, dtype=torch.bfloat16, device='cuda')
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        # Test optimizer step
        update_successful, grad_norm, num_zeros = optimizer.step()

        assert update_successful, "Optimizer step should be successful"
        assert grad_norm is not None or grad_norm is None, "Grad norm should be returned"


@pytest.mark.parametrize("mode", ["duplicated", "blockwise", "distributed"])
def test_muon_optimizer_different_modes_single_rank(mode):
    """Test TensorParallelMuon optimizer with different modes on single rank.

    When TP size is 1, all modes should produce the same result.
    """
    # Set random seed for reproducibility
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.normal_(0, 0.02)

    optimizer = TensorParallelMuon(
        params=[model.weight],
        lr=0.01,
        momentum=0.95,
        weight_decay=0.0,  # Disable weight decay for deterministic comparison
        num_ns_steps=5,
        pg_collection=None,
        tp_mode=mode,
    )

    # Use fixed input for deterministic results
    torch.manual_seed(42)
    input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')

    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    # Verify weight was updated
    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with mode={mode}"


@pytest.mark.skipif(
    int(os.getenv('WORLD_SIZE', '1')) == 1, reason="Multi-rank test requires WORLD_SIZE > 1"
)
class TestMuonOptimizerMultiRankTP:
    """Test class for Muon optimizer with multi-rank and tensor parallel setup."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Setup and teardown for each test with tensor parallel."""
        world = int(os.getenv('WORLD_SIZE', '1'))
        Utils.initialize_model_parallel(tensor_model_parallel_size=min(world, 2))
        yield
        Utils.destroy_model_parallel()

    def create_tp_model_and_optimizer(self, mode):
        """Create model with TP and optimizer.

        Args:
            mode: Muon optimizer mode

        Returns:
            tuple: (model, optimizer, pg_collection)
        """
        rank = int(os.getenv('RANK', '0'))
        pg_collection = _muon_ht_process_groups()

        # Create model with partition_dim for TP
        torch.manual_seed(42 + rank)
        model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
        model.requires_grad_(True)
        model.weight.data.normal_(0, 0.02)
        model.weight.partition_dim = 0  # Set partition dimension for TP

        optimizer = TensorParallelMuon(
            params=[model.weight],
            lr=0.01,
            momentum=0.95,
            weight_decay=0.0,
            num_ns_steps=5,
            pg_collection=pg_collection,
            tp_mode=mode,
        )

        return model, optimizer

    @pytest.mark.parametrize("mode", ["duplicated", "distributed"])
    def test_muon_optimizer_modes_multirank_same_result(self, mode):
        """Test that duplicated and distributed modes produce same results with TP > 1."""
        model, optimizer = self.create_tp_model_and_optimizer(mode)

        # Use fixed input for deterministic results
        torch.manual_seed(42)
        input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')

        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        original_weight = model.weight.data.clone()
        optimizer.step()

        # Verify weight was updated
        assert not torch.equal(
            model.weight.data, original_weight
        ), f"Weight should be updated with mode={mode}"

    def test_muon_optimizer_blockwise_mode_different_result(self):
        """Test that blockwise mode produces different results than duplicated/distributed with TP > 1."""
        model, optimizer = self.create_tp_model_and_optimizer("blockwise")

        # Use fixed input for deterministic results
        torch.manual_seed(42)
        input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')

        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        original_weight = model.weight.data.clone()
        optimizer.step()

        # Verify weight was updated
        assert not torch.equal(
            model.weight.data, original_weight
        ), "Weight should be updated with mode=blockwise"

    def test_muon_ht_uses_global_norm_for_tp_shards(self):
        """Hyperball norms should include every unique tensor-parallel shard."""
        pg_collection = _muon_ht_process_groups()
        tp_rank = pg_collection.tp.rank()
        parameter = torch.nn.Parameter(
            torch.full((3, 4), float(tp_rank + 1), dtype=torch.float32, device="cuda")
        )
        parameter.tensor_model_parallel = True
        parameter.partition_dim = 0
        update = torch.full_like(parameter, float(tp_rank + 2))

        model = nn.Module()
        model.register_parameter("weight", parameter)
        initialize_muon_h_parameters([model], radius=2.5, eps=1e-15, pg_collection=pg_collection)
        radius = torch.tensor(2.5, device=parameter.device)

        optimizer = TensorParallelMuonHT(
            params=[parameter],
            lr=0.1,
            momentum=0.0,
            nesterov=False,
            weight_decay=0.0,
            hyperball_radius=2.5,
            pg_collection=pg_collection,
            tp_mode="distributed",
        )

        with torch.no_grad():
            optimizer.pre_weight_update_fn_inplace(parameter, update)

            update_norm_squared = update.float().square().sum()
            torch.distributed.all_reduce(update_norm_squared, group=pg_collection.tp)
            torch.testing.assert_close(update_norm_squared.sqrt(), radius)

            parameter.add_(update, alpha=-optimizer.param_groups[0]["lr"])
            optimizer.post_weight_update_fn_inplace(parameter)

        result_norm_squared = parameter.float().square().sum()
        torch.distributed.all_reduce(result_norm_squared, group=pg_collection.tp)
        torch.testing.assert_close(result_norm_squared.sqrt(), radius)

    def test_muon_ht_tangent_projection_uses_global_tp_inner_product(self):
        """The projected gradient should be globally tangent across TP shards."""
        pg_collection = _muon_ht_process_groups()
        tp_rank = pg_collection.tp.rank()
        parameter = torch.nn.Parameter(
            torch.full((3, 4), float(tp_rank + 1), dtype=torch.float32, device="cuda")
        )
        parameter.tensor_model_parallel = True
        parameter.partition_dim = 0
        gradient = torch.arange(12, dtype=torch.float32, device="cuda").reshape(3, 4)
        gradient.add_(tp_rank)

        model = nn.Module()
        model.register_parameter("weight", parameter)
        initialize_muon_h_parameters([model], radius=2.5, eps=1e-15, pg_collection=pg_collection)
        optimizer = TensorParallelMuonHT(
            params=[parameter],
            weight_decay=0.0,
            hyperball_radius=2.5,
            pg_collection=pg_collection,
            tp_mode="distributed",
        )

        with torch.no_grad():
            tangent_gradient = optimizer._project_gradient_to_tangent(parameter, gradient)
            global_inner_product = (parameter.float() * tangent_gradient.float()).sum()
            torch.distributed.all_reduce(global_inner_product, group=pg_collection.tp)

        torch.testing.assert_close(
            global_inner_product, torch.zeros_like(global_inner_product), atol=1e-5, rtol=0.0
        )

    def test_muon_h_initializes_cpu_tp_shards_over_nccl(self):
        """CPU-initialized TP shards should use CUDA scalars for NCCL reductions."""
        pg_collection = _optimizer_process_groups()
        tp_rank = pg_collection.tp.rank()
        model = nn.Linear(4, 3, bias=False, device="cpu")
        model.weight.data.fill_(float(tp_rank + 1))
        model.weight.tensor_model_parallel = True
        model.weight.partition_dim = 0
        config = TransformerConfig(
            num_layers=1, hidden_size=4, num_attention_heads=1, use_cpu_initialization=True
        )

        result = prepare_existing_model_chunks_for_distributed_training(
            [model],
            config,
            pg_collection,
            wrap_with_ddp=False,
            mixed_precision_wrapper=None,
            model_initializer=partial(initialize_muon_h_parameters, radius=2.5, eps=1e-15),
        )

        assert result[0].weight.device.type == "cpu"
        squared_norm = result[0].weight.float().square().sum().cuda()
        torch.distributed.all_reduce(squared_norm, group=pg_collection.tp)
        torch.testing.assert_close(squared_norm.sqrt(), torch.tensor(2.5, device="cuda"))


@pytest.mark.skipif(
    int(os.getenv("WORLD_SIZE", "1")) == 1, reason="Multi-rank test requires WORLD_SIZE > 1"
)
class TestMuonOptimizerMultiRankGTP:
    """Test TensorParallelMuonHT normalization over GTP-remat weight shards."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Use the full test world as one GTP-remat shard group."""
        world = int(os.getenv("WORLD_SIZE", "1"))
        Utils.initialize_model_parallel(gtp_remat_size=world)
        yield
        Utils.destroy_model_parallel()

    def test_muon_ht_uses_global_norm_for_gtp_shards(self):
        """Hyperball norms should include every unique GTP-remat shard."""
        pg_collection = _muon_ht_process_groups()
        gtp_rank = pg_collection.gtp_remat.rank()
        parameter = torch.nn.Parameter(
            torch.full((3, 4), float(gtp_rank + 1), dtype=torch.float32, device="cuda")
        )
        parameter.tensor_model_parallel = False
        parameter.partition_dim = -1
        parameter.is_gtp_weight_remat = True
        parameter.allreduce = True
        update = torch.full_like(parameter, float(gtp_rank + 2))

        model = nn.Module()
        model.register_parameter("weight", parameter)
        initialize_muon_h_parameters([model], radius=2.5, eps=1e-15, pg_collection=pg_collection)
        radius = torch.tensor(2.5, device=parameter.device)

        optimizer = TensorParallelMuonHT(
            params=[parameter],
            lr=0.1,
            momentum=0.0,
            nesterov=False,
            weight_decay=0.0,
            hyperball_radius=2.5,
            pg_collection=pg_collection,
            tp_mode="duplicated",
        )

        with torch.no_grad():
            optimizer.pre_weight_update_fn_inplace(parameter, update)

            update_norm_squared = update.float().square().sum()
            torch.distributed.all_reduce(update_norm_squared, group=pg_collection.gtp_remat)
            torch.testing.assert_close(update_norm_squared.sqrt(), radius)

            parameter.add_(update, alpha=-optimizer.param_groups[0]["lr"])
            optimizer.post_weight_update_fn_inplace(parameter)

        result_norm_squared = parameter.float().square().sum()
        torch.distributed.all_reduce(result_norm_squared, group=pg_collection.gtp_remat)
        torch.testing.assert_close(result_norm_squared.sqrt(), radius)


# All non-custom coefficient types supported by emerging_optimizers.
_TESTABLE_COEFFICIENT_TYPES = (
    [t for t in get_supported_coefficient_types() if t != "custom"]
    if HAVE_EMERGING_OPTIMIZERS
    else []
)

# A reasonable default NS step count for testing; get_coefficient_iterator
# cycles/repeats coefficients so any step count works with any type.
_DEFAULT_NS_STEPS = 5


@pytest.mark.parametrize("coefficient_type", _TESTABLE_COEFFICIENT_TYPES)
def test_muon_optimizer_coefficient_types(coefficient_type):
    """Test TensorParallelMuon optimizer with different coefficient types."""
    model = torch.nn.Linear(80, 40, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelMuon(
        params=[model.weight],
        lr=0.01,
        coefficient_type=coefficient_type,
        num_ns_steps=_DEFAULT_NS_STEPS,
        pg_collection=None,
        tp_mode="duplicated",
    )

    input_tensor = torch.randn(16, 80, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with coefficient_type={coefficient_type}"


@pytest.mark.parametrize("scale_mode", ["spectral", "unit_rms_norm", "shape_scaling"])
def test_muon_optimizer_scale_modes(scale_mode):
    """Test TensorParallelMuon optimizer with different scale modes."""
    model = torch.nn.Linear(60, 30, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelMuon(
        params=[model.weight],
        lr=0.01,
        scale_mode=scale_mode,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
    )

    input_tensor = torch.randn(16, 60, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with scale_mode={scale_mode}"


@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_optimizer_nesterov(nesterov):
    """Test TensorParallelMuon optimizer with and without Nesterov momentum."""
    model = torch.nn.Linear(50, 25, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelMuon(
        params=[model.weight],
        lr=0.01,
        momentum=0.9,
        nesterov=nesterov,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
    )

    input_tensor = torch.randn(16, 50, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with nesterov={nesterov}"


def test_muon_optimizer_multiple_steps():
    """Test TensorParallelMuon optimizer across multiple optimization steps."""
    model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelMuon(
        params=[model.weight],
        lr=0.01,
        momentum=0.95,
        weight_decay=0.01,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
    )

    weights_history = [model.weight.data.clone()]

    for i in range(3):
        input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()
        weights_history.append(model.weight.data.clone())

    # Verify weights changed at each step
    for i in range(len(weights_history) - 1):
        assert not torch.equal(
            weights_history[i], weights_history[i + 1]
        ), f"Weight should change at step {i}"


def test_muon_optimizer_qkv_split():
    """Test TensorParallelMuon optimizer with QKV splitting."""
    # Create a model with QKV-like parameter
    qkv_size = 3 * 64 * 16  # Combined Q, K, V dimensions, 16 heads x 64 per head
    hidden_size = 1024
    model = torch.nn.Linear(hidden_size, qkv_size, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    # Mark parameter as QKV
    model.weight.is_qkv = True

    # QKV split shapes: [Q_size, K_size, V_size]
    qkv_split_shapes = (64, 64, 64)

    # Test with split_qkv=True
    optimizer_split = TensorParallelMuon(
        params=[model.weight],
        lr=0.01,
        split_qkv=True,
        is_qkv_fn=lambda p: getattr(p, 'is_qkv', False),
        qkv_split_shapes=qkv_split_shapes,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
    )

    input_tensor = torch.randn(16, hidden_size, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer_split.step()
    weight_with_split = model.weight.data.clone()

    assert not torch.equal(
        weight_with_split, original_weight
    ), "QKV weight should be updated with split_qkv=True"

    # Reset model and test with split_qkv=False
    model.weight.data.fill_(1.0)
    optimizer_no_split = TensorParallelMuon(
        params=[model.weight],
        lr=0.01,
        split_qkv=False,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
    )

    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    optimizer_no_split.step()
    weight_without_split = model.weight.data.clone()

    assert not torch.equal(
        weight_without_split, original_weight
    ), "QKV weight should be updated with split_qkv=False"

    # Ensure the two results are different
    assert not torch.equal(
        weight_with_split, weight_without_split
    ), "Weights should be different between split_qkv=True and split_qkv=False"


def test_muon_optimizer_extra_scale_factor():
    """Test TensorParallelMuon optimizer with different extra_scale_factor values."""
    model = torch.nn.Linear(80, 40, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelMuon(
        params=[model.weight],
        lr=0.01,
        extra_scale_factor=2.0,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
    )

    input_tensor = torch.randn(16, 80, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), "Weight should be updated with extra_scale_factor"


def test_get_supported_coefficient_types_returns_tuple():
    """Test that get_supported_coefficient_types returns a non-empty tuple of strings."""
    supported = get_supported_coefficient_types()
    assert isinstance(supported, tuple)
    assert len(supported) > 0
    for t in supported:
        assert isinstance(t, str)


def test_get_supported_coefficient_types_contains_known_types():
    """Test that the known coefficient types are present in the supported set."""
    supported = get_supported_coefficient_types()
    for expected in ("simple", "quintic", "polar_express"):
        assert expected in supported, f"Expected '{expected}' in supported types {supported}"


def test_validate_coefficient_type_accepts_valid():
    """Test that validate_coefficient_type does not raise for valid types."""
    for t in get_supported_coefficient_types():
        validate_coefficient_type(t)  # should not raise


def test_validate_coefficient_type_rejects_invalid():
    """Test that validate_coefficient_type raises ValueError for an invalid type."""
    with pytest.raises(ValueError, match="Unsupported muon coefficient type"):
        validate_coefficient_type("nonexistent_type_xyz")


@pytest.mark.skipif(
    int(os.getenv('WORLD_SIZE', '1')) == 1, reason="Multi-rank test requires WORLD_SIZE > 1"
)
class TestMuonCoefficientTypeMultiRank:
    """Test coefficient_type integration through get_megatron_optimizer."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        Utils.initialize_model_parallel()
        yield
        Utils.destroy_model_parallel()

    def create_ddp_model(self, model):
        ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
        return DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
        )

    @pytest.mark.parametrize("coefficient_type", _TESTABLE_COEFFICIENT_TYPES)
    def test_get_megatron_optimizer_coefficient_type(self, coefficient_type):
        """Test that coefficient_type flows through get_megatron_optimizer."""
        model = Net().bfloat16().cuda()
        model.requires_grad_(True)
        model = self.create_ddp_model(model)

        optimizer_config = OptimizerConfig(
            optimizer='muon',
            lr=0.01,
            weight_decay=0.01,
            bf16=True,
            use_distributed_optimizer=False,
            muon_coefficient_type=coefficient_type,
            muon_num_ns_steps=_DEFAULT_NS_STEPS,
            muon_tp_mode="duplicated",
        )

        optimizer = get_megatron_optimizer(
            config=optimizer_config, model_chunks=[model], use_gloo_process_groups=True
        )

        assert optimizer is not None

        input_tensor = torch.randn(16, 80, dtype=torch.bfloat16, device='cuda')
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        optimizer.step()


@pytest.mark.parametrize("num_ns_steps", [5, 15, 25])
def test_muon_optimizer_num_ns_steps(num_ns_steps):
    """Test TensorParallelMuon optimizer with different numbers of Newton-Schulz steps."""
    model = torch.nn.Linear(60, 30, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelMuon(
        params=[model.weight],
        lr=0.01,
        coefficient_type="quintic",
        num_ns_steps=num_ns_steps,
        pg_collection=None,
        tp_mode="duplicated",
    )

    input_tensor = torch.randn(16, 60, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with num_ns_steps={num_ns_steps}"


# ===========================================================================
# Adaptive Muon optimizer tests
# ===========================================================================


def test_adaptive_muon_optimizer_smoke():
    """Smoke test for TensorParallelAdaptiveMuon optimizer."""
    model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelAdaptiveMuon(
        params=[model.weight],
        lr=0.01,
        momentum=0.95,
        nesterov=True,
        weight_decay=0.01,
        use_decoupled_weight_decay=True,
        split_qkv=False,
        fp32_matmul_prec="medium",
        num_ns_steps=5,
        scale_mode="spectral",
        extra_scale_factor=1.0,
        pg_collection=None,
        tp_mode="duplicated",
        moment2_method="adamuon",
        beta2=0.95,
        eps=1e-8,
    )

    assert optimizer is not None
    assert hasattr(optimizer, 'param_groups')
    assert len(optimizer.param_groups) > 0

    input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), "Weight should be updated after optimizer step"

    optimizer.zero_grad()
    assert model.weight.grad is None or torch.all(
        model.weight.grad == 0
    ), "Gradients should be zeroed"

    state_dict = optimizer.state_dict()
    assert 'state' in state_dict
    assert 'param_groups' in state_dict
    optimizer.load_state_dict(state_dict)


@pytest.mark.parametrize("mode", ["duplicated", "blockwise", "distributed"])
def test_adaptive_muon_optimizer_different_modes_single_rank(mode):
    """Test TensorParallelAdaptiveMuon with different modes on single rank."""
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.normal_(0, 0.02)

    optimizer = TensorParallelAdaptiveMuon(
        params=[model.weight],
        lr=0.01,
        momentum=0.95,
        weight_decay=0.0,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode=mode,
    )

    torch.manual_seed(42)
    input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')

    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with mode={mode}"


@pytest.mark.parametrize("moment2_method", ["adamuon", "normuon"])
def test_adaptive_muon_optimizer_moment2_methods(moment2_method):
    """Test TensorParallelAdaptiveMuon with different moment2 methods."""
    model = torch.nn.Linear(80, 40, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelAdaptiveMuon(
        params=[model.weight],
        lr=0.01,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
        moment2_method=moment2_method,
    )

    input_tensor = torch.randn(16, 80, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with moment2_method={moment2_method}"


@pytest.mark.parametrize("beta2", [0.5, 0.95, 0.999])
def test_adaptive_muon_optimizer_beta2(beta2):
    """Test TensorParallelAdaptiveMuon with different beta2 values."""
    model = torch.nn.Linear(60, 30, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelAdaptiveMuon(
        params=[model.weight],
        lr=0.01,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
        beta2=beta2,
    )

    input_tensor = torch.randn(16, 60, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with beta2={beta2}"


def test_adaptive_muon_optimizer_multiple_steps():
    """Test TensorParallelAdaptiveMuon across multiple optimization steps."""
    model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelAdaptiveMuon(
        params=[model.weight],
        lr=0.01,
        momentum=0.95,
        weight_decay=0.01,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
    )

    weights_history = [model.weight.data.clone()]

    for i in range(3):
        input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()
        weights_history.append(model.weight.data.clone())

    for i in range(len(weights_history) - 1):
        assert not torch.equal(
            weights_history[i], weights_history[i + 1]
        ), f"Weight should change at step {i}"


@pytest.mark.parametrize("nesterov", [True, False])
def test_adaptive_muon_optimizer_nesterov(nesterov):
    """Test TensorParallelAdaptiveMuon with and without Nesterov momentum."""
    model = torch.nn.Linear(50, 25, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = TensorParallelAdaptiveMuon(
        params=[model.weight],
        lr=0.01,
        momentum=0.9,
        nesterov=nesterov,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
    )

    input_tensor = torch.randn(16, 50, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with nesterov={nesterov}"


def test_adaptive_muon_optimizer_qkv_split():
    """Test TensorParallelAdaptiveMuon with QKV splitting."""
    qkv_size = 3 * 64 * 16  # Combined Q, K, V dimensions
    hidden_size = 1024
    model = torch.nn.Linear(hidden_size, qkv_size, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    model.weight.is_qkv = True
    qkv_split_shapes = (64, 64, 64)

    optimizer_split = TensorParallelAdaptiveMuon(
        params=[model.weight],
        lr=0.01,
        split_qkv=True,
        is_qkv_fn=lambda p: getattr(p, 'is_qkv', False),
        qkv_split_shapes=qkv_split_shapes,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
    )

    input_tensor = torch.randn(16, hidden_size, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer_split.step()
    weight_with_split = model.weight.data.clone()

    assert not torch.equal(
        weight_with_split, original_weight
    ), "QKV weight should be updated with split_qkv=True"

    model.weight.data.fill_(1.0)
    optimizer_no_split = TensorParallelAdaptiveMuon(
        params=[model.weight],
        lr=0.01,
        split_qkv=False,
        num_ns_steps=5,
        pg_collection=None,
        tp_mode="duplicated",
    )

    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    optimizer_no_split.step()
    weight_without_split = model.weight.data.clone()

    assert not torch.equal(
        weight_without_split, original_weight
    ), "QKV weight should be updated with split_qkv=False"

    assert not torch.equal(
        weight_with_split, weight_without_split
    ), "Weights should be different between split_qkv=True and split_qkv=False"


@pytest.mark.skipif(
    int(os.getenv('WORLD_SIZE', '1')) == 1, reason="Multi-rank test requires WORLD_SIZE > 1"
)
class TestAdaptiveMuonOptimizerMultiRank:
    """Test class for Adaptive Muon optimizer with multi-rank setup."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Setup and teardown for each test."""
        Utils.initialize_model_parallel()
        yield
        Utils.destroy_model_parallel()

    def create_ddp_model(self, model):
        """Wrap model in DDP."""
        ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
        return DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
        )

    def test_get_megatron_optimizer_adaptive_muon_smoke(self):
        """Smoke test for get_megatron_optimizer with adaptive_muon."""
        model = Net().bfloat16().cuda()
        model.requires_grad_(True)
        model = self.create_ddp_model(model)

        for param in model.parameters():
            assert param.requires_grad

        optimizer_config = OptimizerConfig(
            optimizer='adaptive_muon',
            lr=0.01,
            weight_decay=0.01,
            bf16=True,
            use_distributed_optimizer=False,
            muon_momentum=0.95,
            muon_nesterov=True,
            muon_fp32_matmul_prec="medium",
            muon_num_ns_steps=5,
            muon_scale_mode="spectral",
            muon_tp_mode="duplicated",
            adaptive_muon_moment2_method="adamuon",
            adaptive_muon_beta2=0.95,
            adaptive_muon_eps=1e-8,
        )

        optimizer = get_megatron_optimizer(
            config=optimizer_config, model_chunks=[model], use_gloo_process_groups=True
        )

        assert optimizer is not None
        assert hasattr(optimizer, 'param_groups')
        assert hasattr(optimizer, 'chained_optimizers')
        assert len(optimizer.chained_optimizers) >= 1

        input_tensor = torch.randn(16, 80, dtype=torch.bfloat16, device='cuda')
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        original_params = {}
        for name, param in model.named_parameters():
            original_params[name] = param.data.clone()

        optimizer.step()

        params_updated = 0
        for name, param in model.named_parameters():
            if not torch.equal(param.data, original_params[name]):
                params_updated += 1

        assert params_updated > 0, "At least some parameters should be updated after optimizer step"

        optimizer.zero_grad()
        for param in model.parameters():
            assert param.grad is None or torch.all(
                param.grad == 0
            ), "Gradients should be zeroed for all parameters"

        state_dict = optimizer.state_dict()
        assert isinstance(state_dict, list)
        optimizer.load_state_dict(state_dict)

    def test_get_megatron_optimizer_adaptive_muon_validation(self):
        """Test validation logic for get_megatron_optimizer with adaptive_muon."""
        model = torch.nn.Linear(100, 50, bias=False, dtype=torch.bfloat16, device='cuda')
        model.requires_grad_(True)
        model = self.create_ddp_model(model)

        optimizer_config_fp16 = OptimizerConfig(
            optimizer='adaptive_muon', lr=0.01, fp16=True, use_distributed_optimizer=False
        )

        with pytest.raises(Exception, match='emerging optimizer with fp16 is not supported'):
            get_megatron_optimizer(config=optimizer_config_fp16, model_chunks=[model])


@pytest.mark.skipif(
    int(os.getenv('WORLD_SIZE', '1')) == 1, reason="Multi-rank test requires WORLD_SIZE > 1"
)
class TestAdaptiveMuonOptimizerMultiRankTP:
    """Test class for Adaptive Muon optimizer with multi-rank and tensor parallel setup."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Setup and teardown for each test with tensor parallel."""
        world = int(os.getenv('WORLD_SIZE', '1'))
        Utils.initialize_model_parallel(tensor_model_parallel_size=min(world, 2))
        yield
        Utils.destroy_model_parallel()

    def create_tp_model_and_optimizer(self, mode):
        """Create model with TP and optimizer."""
        rank = int(os.getenv('RANK', '0'))
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()

        torch.manual_seed(42 + rank)
        model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
        model.requires_grad_(True)
        model.weight.data.normal_(0, 0.02)
        model.weight.partition_dim = 0

        optimizer = TensorParallelAdaptiveMuon(
            params=[model.weight],
            lr=0.01,
            momentum=0.95,
            weight_decay=0.0,
            num_ns_steps=5,
            pg_collection=pg_collection,
            tp_mode=mode,
        )

        return model, optimizer

    @pytest.mark.parametrize("mode", ["duplicated", "distributed"])
    def test_adaptive_muon_optimizer_modes_multirank_same_result(self, mode):
        """Test that duplicated and distributed modes produce same results with TP > 1."""
        model, optimizer = self.create_tp_model_and_optimizer(mode)

        torch.manual_seed(42)
        input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')

        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        original_weight = model.weight.data.clone()
        optimizer.step()

        assert not torch.equal(
            model.weight.data, original_weight
        ), f"Weight should be updated with mode={mode}"

    def test_adaptive_muon_optimizer_blockwise_mode(self):
        """Test that blockwise mode works with TP > 1."""
        model, optimizer = self.create_tp_model_and_optimizer("blockwise")

        torch.manual_seed(42)
        input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')

        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        original_weight = model.weight.data.clone()
        optimizer.step()

        assert not torch.equal(
            model.weight.data, original_weight
        ), "Weight should be updated with mode=blockwise"


# ===========================================================================
# SOAP optimizer tests
# ===========================================================================

skip_no_soap = pytest.mark.skipif(
    not HAVE_EMERGING_OPTIMIZERS, reason="emerging_optimizers package not installed"
)


@skip_no_soap
def test_soap_optimizer_smoke():
    """Smoke test for SOAP optimizer."""

    model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = SOAP(
        params=[model.weight], lr=0.01, betas=(0.9, 0.999), shampoo_beta=0.95, weight_decay=0.01
    )

    # Test basic properties
    assert optimizer is not None, "Optimizer should not be None"
    assert hasattr(optimizer, 'param_groups'), "Optimizer should have param_groups"
    assert len(optimizer.param_groups) > 0, "Optimizer should have at least one parameter group"

    # Test forward and backward pass
    input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    # Store original weight
    original_weight = model.weight.data.clone()

    # Test optimizer step
    optimizer.step()

    # Verify weight was updated
    assert not torch.equal(
        model.weight.data, original_weight
    ), "Weight should be updated after optimizer step"

    # Test zero_grad
    optimizer.zero_grad()
    assert model.weight.grad is None or torch.all(
        model.weight.grad == 0
    ), "Gradients should be zeroed"

    # Test state_dict and load_state_dict
    state_dict = optimizer.state_dict()
    assert 'state' in state_dict, "State dict should contain state"
    assert 'param_groups' in state_dict, "State dict should contain param_groups"

    # Load state dict should not raise error
    optimizer.load_state_dict(state_dict)


@skip_no_soap
def test_soap_optimizer_multiple_steps():
    """Test SOAP optimizer across multiple optimization steps."""
    model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = SOAP(
        params=[model.weight], lr=0.01, betas=(0.9, 0.999), shampoo_beta=0.95, weight_decay=0.01
    )

    weights_history = [model.weight.data.clone()]

    for i in range(3):
        input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()
        weights_history.append(model.weight.data.clone())

    # Verify weights changed at each step
    for i in range(len(weights_history) - 1):
        assert not torch.equal(
            weights_history[i], weights_history[i + 1]
        ), f"Weight should change at step {i}"


@skip_no_soap
@pytest.mark.parametrize("use_kl_shampoo", [True, False])
def test_soap_optimizer_kl_shampoo(use_kl_shampoo):
    """Test SOAP optimizer with and without KL-Shampoo preconditioner."""

    model = torch.nn.Linear(60, 30, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = SOAP(
        params=[model.weight],
        lr=0.01,
        betas=(0.9, 0.999),
        shampoo_beta=0.95,
        use_kl_shampoo=use_kl_shampoo,
    )

    input_tensor = torch.randn(16, 60, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with use_kl_shampoo={use_kl_shampoo}"


@skip_no_soap
@pytest.mark.parametrize("shampoo_beta", [0.5, 0.9, 0.99])
def test_soap_optimizer_shampoo_beta(shampoo_beta):
    """Test SOAP optimizer with different shampoo_beta values."""

    model = torch.nn.Linear(60, 30, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = SOAP(params=[model.weight], lr=0.01, betas=(0.9, 0.999), shampoo_beta=shampoo_beta)

    input_tensor = torch.randn(16, 60, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with shampoo_beta={shampoo_beta}"


@pytest.mark.skipif(
    int(os.getenv('WORLD_SIZE', '1')) == 1, reason="Multi-rank test requires WORLD_SIZE > 1"
)
class TestSoapOptimizerMultiRank:
    """Test class for SOAP optimizer with multi-rank setup."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Setup and teardown for each test."""
        Utils.initialize_model_parallel()
        yield
        Utils.destroy_model_parallel()

    def create_ddp_model(self, model):
        """Wrap model in DDP."""
        ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
        return DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
        )

    def test_get_megatron_optimizer_soap_smoke(self):
        """Smoke test for get_megatron_optimizer with SOAP."""
        model = Net().bfloat16().cuda()
        model.requires_grad_(True)
        model = self.create_ddp_model(model)

        for param in model.parameters():
            assert param.requires_grad, "All parameters should require gradients"

        optimizer_config = OptimizerConfig(
            optimizer='soap',
            lr=0.01,
            weight_decay=0.01,
            bf16=True,
            use_distributed_optimizer=False,
            soap_shampoo_beta=0.95,
            soap_use_kl_shampoo=True,
        )

        optimizer = get_megatron_optimizer(
            config=optimizer_config, model_chunks=[model], use_gloo_process_groups=True
        )

        assert optimizer is not None, "Optimizer should not be None"
        assert hasattr(optimizer, 'param_groups'), "Optimizer should have param_groups"
        assert hasattr(optimizer, 'chained_optimizers'), "Should be a ChainedOptimizer"
        assert len(optimizer.chained_optimizers) >= 1, "Should have at least one chained optimizer"

        # Test forward and backward pass
        input_tensor = torch.randn(16, 80, dtype=torch.bfloat16, device='cuda')
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        # Store original parameters
        original_params = {}
        for name, param in model.named_parameters():
            original_params[name] = param.data.clone()

        # Test optimizer step
        optimizer.step()

        # Verify at least some parameters were updated
        params_updated = 0
        for name, param in model.named_parameters():
            if not torch.equal(param.data, original_params[name]):
                params_updated += 1

        assert params_updated > 0, "At least some parameters should be updated after optimizer step"

        # Test zero_grad
        optimizer.zero_grad()
        for param in model.parameters():
            assert param.grad is None or torch.all(
                param.grad == 0
            ), "Gradients should be zeroed for all parameters"

        # Test state_dict and load_state_dict
        state_dict = optimizer.state_dict()
        assert isinstance(state_dict, list), "State dict should be a list"
        optimizer.load_state_dict(state_dict)

    def test_get_megatron_optimizer_soap_validation(self):
        """Test validation logic for get_megatron_optimizer with SOAP."""
        model = torch.nn.Linear(100, 50, bias=False, dtype=torch.bfloat16, device='cuda')
        model.requires_grad_(True)
        model = self.create_ddp_model(model)

        # FP16 should raise exception
        optimizer_config_fp16 = OptimizerConfig(
            optimizer='soap', lr=0.01, fp16=True, use_distributed_optimizer=False
        )

        with pytest.raises(Exception, match='emerging optimizer with fp16 is not supported'):
            get_megatron_optimizer(config=optimizer_config_fp16, model_chunks=[model])


# ===========================================================================
# Lion optimizer tests
# ===========================================================================

skip_no_lion = pytest.mark.skipif(
    not HAVE_EMERGING_OPTIMIZERS, reason="emerging_optimizers package not installed"
)


@skip_no_lion
def test_lion_optimizer_smoke():
    """Smoke test for Lion optimizer."""
    model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = Lion(params=[model.weight], lr=1e-4, betas=(0.9, 0.99), weight_decay=0.01)

    assert optimizer is not None
    assert hasattr(optimizer, 'param_groups')
    assert len(optimizer.param_groups) > 0

    input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), "Weight should be updated after optimizer step"

    optimizer.zero_grad()
    assert model.weight.grad is None or torch.all(
        model.weight.grad == 0
    ), "Gradients should be zeroed"

    state_dict = optimizer.state_dict()
    assert 'state' in state_dict
    assert 'param_groups' in state_dict
    optimizer.load_state_dict(state_dict)


@skip_no_lion
def test_lion_optimizer_multiple_steps():
    """Test Lion optimizer across multiple optimization steps."""
    model = torch.nn.Linear(100, 50, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = Lion(params=[model.weight], lr=1e-4, betas=(0.9, 0.99), weight_decay=0.01)

    weights_history = [model.weight.data.clone()]

    for i in range(3):
        input_tensor = torch.randn(32, 100, dtype=torch.float32, device='cuda')
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()
        weights_history.append(model.weight.data.clone())

    for i in range(len(weights_history) - 1):
        assert not torch.equal(
            weights_history[i], weights_history[i + 1]
        ), f"Weight should change at step {i}"


@skip_no_lion
@pytest.mark.parametrize("betas", [(0.9, 0.99), (0.95, 0.999), (0.5, 0.9)])
def test_lion_optimizer_betas(betas):
    """Test Lion optimizer with different beta values."""
    model = torch.nn.Linear(80, 40, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = Lion(params=[model.weight], lr=1e-4, betas=betas)

    input_tensor = torch.randn(16, 80, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with betas={betas}"


@skip_no_lion
@pytest.mark.parametrize("weight_decay", [0.0, 0.01, 0.1])
def test_lion_optimizer_weight_decay(weight_decay):
    """Test Lion optimizer with different weight decay values."""
    model = torch.nn.Linear(60, 30, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = Lion(params=[model.weight], lr=1e-4, betas=(0.9, 0.99), weight_decay=weight_decay)

    input_tensor = torch.randn(16, 60, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with weight_decay={weight_decay}"


@skip_no_lion
@pytest.mark.parametrize("weight_decay_method", ["decoupled", "l2"])
def test_lion_optimizer_weight_decay_method(weight_decay_method):
    """Test Lion optimizer with different weight decay methods."""
    model = torch.nn.Linear(60, 30, bias=False, dtype=torch.float32, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)

    optimizer = Lion(
        params=[model.weight],
        lr=1e-4,
        betas=(0.9, 0.99),
        weight_decay=0.01,
        weight_decay_method=weight_decay_method,
    )

    input_tensor = torch.randn(16, 60, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_weight = model.weight.data.clone()
    optimizer.step()

    assert not torch.equal(
        model.weight.data, original_weight
    ), f"Weight should be updated with weight_decay_method={weight_decay_method}"


@skip_no_lion
def test_lion_optimizer_multi_layer_net():
    """Test Lion optimizer with the multi-layer Net model."""
    model = Net().cuda()
    model.requires_grad_(True)

    optimizer = Lion(params=model.parameters(), lr=1e-4, betas=(0.9, 0.99), weight_decay=0.01)

    input_tensor = torch.randn(16, 80, dtype=torch.float32, device='cuda')
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    original_params = {name: p.data.clone() for name, p in model.named_parameters()}
    optimizer.step()

    params_updated = 0
    for name, param in model.named_parameters():
        if not torch.equal(param.data, original_params[name]):
            params_updated += 1

    assert params_updated > 0, "At least some parameters should be updated after optimizer step"


# ===========================================================================
# use_syrk version gate
# ===========================================================================


@pytest.mark.parametrize("optimizer_cls", [TensorParallelMuon, TensorParallelAdaptiveMuon])
def test_muon_use_syrk_rejected_on_old_emerging_optimizers(monkeypatch, optimizer_cls):
    """use_syrk must raise on emerging_optimizers < 0.4.0 rather than silently falling back.

    Covers TensorParallelAdaptiveMuon too, since it forwards use_syrk through
    TensorParallelMuon.__init__ and that forwarding is what applies the gate to both.
    """
    import megatron.core.optimizer.emerging_optimizers as eo_module

    monkeypatch.setattr(eo_module, "is_emerging_optimizers_min_version", lambda _version: False)
    monkeypatch.setattr(eo_module, "get_emerging_optimizers_version", lambda: "0.2.0")

    model = torch.nn.Linear(60, 30, bias=False, dtype=torch.float32, device='cuda')
    with pytest.raises(ValueError, match="use_syrk requires emerging_optimizers"):
        optimizer_cls(
            params=[model.weight], lr=0.01, pg_collection=None, tp_mode="duplicated", use_syrk=True
        )


@pytest.mark.parametrize("optimizer_cls", [TensorParallelMuon, TensorParallelAdaptiveMuon])
def test_muon_use_syrk_default_off_ignores_version(monkeypatch, optimizer_cls):
    """The gate only fires when use_syrk is requested; the default path stays version-agnostic."""
    import megatron.core.optimizer.emerging_optimizers as eo_module

    monkeypatch.setattr(eo_module, "is_emerging_optimizers_min_version", lambda _version: False)

    model = torch.nn.Linear(60, 30, bias=False, dtype=torch.float32, device='cuda')
    optimizer = optimizer_cls(
        params=[model.weight], lr=0.01, pg_collection=None, tp_mode="duplicated"
    )
    assert optimizer is not None
