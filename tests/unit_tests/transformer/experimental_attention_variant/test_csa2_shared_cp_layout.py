# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCORE_CSA2_SHARED_CP_LAYOUT (csa_utils/csa2_shared_layouts.py) against the default path.

With the switch (csa2.SHARED_CP_LAYOUT, read once at import; the tests set the module attribute),
the first KV-source (Full) layer of a forward builds its ratio's compression layout (under CP the
CP compression layout with its gather map, and the compressor's CP projection maps) and keeps it
on the forward's CSA2State; later KV sources of that ratio take the same tensors instead of
building equal ones. Checked:

* the helpers (CPU and GPU; packed documents with padding rows, unassigned capacity and odd
  lengths; CP 1, 2 and 4 with stand-in groups; ratio 1 and 2; MCORE_CSA2_COPY_KERNELS off and on):
  the shared layouts and maps equal the per-layer builds field by field, later layers get the
  first layer's objects, other token layouts, ratios, halo or local row counts and other states
  build their own, and the cache dies with its state;
* test_csa2's CSA2 stacks (Full, Reindex, SWA, Reuse, Full, Reindex, Reuse: two KV sources of one
  ratio; the real kernels, cuDNN's deterministic backward) at CP 1 and 2 with the measured
  config's CSA2 switches, with the copy-kernel switches (MCORE_CSA2_COPY_KERNELS,
  MCORE_CSA2_FUSED_GROUP_MASKS) and the KV gather overlap (MCORE_CSA2_DEFER_KV_GATHER_WAIT,
  MCORE_CSA2_EARLY_KV_REDUCE_SCATTER) off and on: every attention kernel call gets the same
  inputs; outputs, losses, selections and all gradients match the switch off bit for bit; the
  layouts and maps are built once per ratio and forward; and every built tensor still holds its
  values after the backward (no consumer wrote one in place);
* chained V4.1 TransformerLayers (TE norms and MXFP8 linears with FP32 main_grad, DSv4 attention
  with the CSA2 core and the measured CP halo switches) with the model's layer kinds and both
  ratios (SWA; r2 Full, Reuse, second r2 Full, Reuse; r1 Full candidate source, Reindex, Reuse)
  on packed documents with padding rows at CP 1, 2 and 4, with the measured CSA2 switches, the
  copy-kernel switches and the KV gather overlap off and on: outputs, indexer losses, parameter
  gradients, main_grads and the input gradient match the switch off bit for bit, eagerly and
  replayed from one CUDA graph, with the same build counts and untouched cached tensors.

The compressor of every KV source takes the forward's first token layout (CSA2State.thd_layout).

Run with 4 ranks (the CP 2 and CP 4 cases skip with fewer).
"""

import contextlib
import gc
import traceback
import weakref

import pytest
import torch

from megatron.core.env_flags import env_flag
from megatron.core.ops.attention.csa import compressor_projection
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.experimental_attention_variant import csa2
from megatron.core.transformer.experimental_attention_variant.csa2 import CSA2State
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    csa2_context_parallel,
    csa2_kv_gather,
    csa2_shared_layouts,
)
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossAutoScaler
from tests.unit_tests.determinism.kernels.harness import bytes_equal
from tests.unit_tests.test_utilities import Utils


def _copy_nodes():
    """test_csa2_copy_nodes (its packings, field comparison, switch setters, chained-layer stack
    and collective checks)."""
    from tests.unit_tests.transformer.experimental_attention_variant import test_csa2_copy_nodes

    return test_csa2_copy_nodes


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    """Start from the switch off (also when exported), the copy-kernel switches off and a unit loss
    scale. One process runs stacks of many shapes (CP 1, 2 and 4, two windows, both ratios), each
    a new specialization of the compiled packed-index builders (fullgraph=True, which raise once
    dynamo's recompile limit of 8 is hit); raise the limit so that no rank stops halfway."""
    monkeypatch.setattr(csa2, "SHARED_CP_LAYOUT", False)
    _copy_nodes()._set(monkeypatch, "off")
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))
    for name in ("recompile_limit", "accumulated_recompile_limit"):
        if hasattr(torch._dynamo.config, name):
            monkeypatch.setattr(
                torch._dynamo.config, name, max(getattr(torch._dynamo.config, name), 64)
            )


def test_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv("MCORE_CSA2_SHARED_CP_LAYOUT", raising=False)
    assert env_flag("MCORE_CSA2_SHARED_CP_LAYOUT", False) is False
    monkeypatch.setenv("MCORE_CSA2_SHARED_CP_LAYOUT", "1")
    assert env_flag("MCORE_CSA2_SHARED_CP_LAYOUT", False) is True


# ---- the helpers: shared layouts and maps against per-layer builds -------------------------------


def _per_layer(tokens, ratio, halo, inplace):
    """What every KV-source layer built before: the compression layout (CP 1), or the CP
    compression layout and its projection maps."""
    if tokens.cp_size == 1:
        return tokens.for_compression(ratio)
    layout = csa2_context_parallel.build_csa2_cp_compression_layout(tokens, ratio, halo)
    maps = compressor_projection.cp_projection_maps(
        layout.local.source_indices,
        layout.local.valid_groups,
        halo,
        ratio,
        tokens.total_tokens,
        inplace=inplace,
    )
    return layout, maps


def _shared(state, tokens, ratio, halo, inplace):
    """The same through the shared-layout helpers, as CSA2Compressor calls them."""
    if tokens.cp_size == 1:
        return csa2_shared_layouts.shared_compression_layout(state, tokens, ratio)
    layout = csa2_shared_layouts.shared_cp_compression_layout(state, tokens, ratio, halo)
    maps = csa2_shared_layouts.shared_projection_maps(
        state,
        layout.local.source_indices,
        layout.local.valid_groups,
        halo,
        ratio,
        tokens.total_tokens,
        inplace=inplace,
    )
    return layout, maps


def _objects(value):
    """The layout and map objects of a _shared/_per_layer result."""
    return value if isinstance(value, tuple) else (value,)


@pytest.mark.parametrize("copy", [False, True], ids=["default", "copy-kernels"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cp", [1, 2, 4])
@pytest.mark.parametrize("packing", ["two-docs", "tail", "odd"])
def test_shared_layouts_equal_per_layer_builds(monkeypatch, packing, cp, ratio, device, copy):
    """Three KV-source layers of one state: the shared layouts and maps equal each layer's own
    build field by field, and the second and third layer get the first layer's objects."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    copy_nodes = _copy_nodes()
    copy_nodes._set(monkeypatch, "copy" if copy else "off")
    halo = 8
    for rank in range(cp):
        tokens = copy_nodes._layout(packing, cp, rank, device)
        state = CSA2State(thd_layout=tokens)
        shared = [_shared(state, tokens, ratio, halo, copy) for _ in range(3)]
        for layer, value in enumerate(shared):
            want = _per_layer(tokens, ratio, halo, copy)
            copy_nodes._assert_same(value, want, f"cp{cp} rank {rank} layer {layer}")
            for got, first in zip(_objects(value), _objects(shared[0])):
                assert got is first, f"cp{cp} rank {rank} layer {layer}: rebuilt"
        # Without a state (the switch off) every call builds.
        again = _shared(None, tokens, ratio, halo, copy)
        assert all(a is not b for a, b in zip(_objects(again), _objects(shared[0])))
        copy_nodes._assert_same(again, shared[0], f"cp{cp} rank {rank} no state")
        if cp > 1:
            assert bool((shared[0][0].local.valid_groups == 0).any()), "no invalid local group"


def _counting_builders(monkeypatch):
    """Count the builds behind the helpers per kind."""
    counts = {"compression": 0, "cp_compression": 0, "projection_maps": 0}
    original = csa2_shared_layouts._cached

    def counting(state, key, inputs, build):
        def counted():
            counts[key[0]] += 1
            return build()

        return original(state, key, inputs, counted)

    monkeypatch.setattr(csa2_shared_layouts, "_cached", counting)
    return counts


def test_cache_is_keyed_by_inputs_and_lives_with_its_state(monkeypatch):
    """Entries are per ratio and halo/local row count and hold their inputs by identity: an equal
    but distinct token layout, another ratio or row count, and another state build their own;
    deleting the state frees what only it holds."""
    copy_nodes = _copy_nodes()
    counts = _counting_builders(monkeypatch)
    tokens = copy_nodes._layout("tail", 4, 3, "cpu")
    twin = copy_nodes._layout("tail", 4, 3, "cpu")
    state = CSA2State()
    first = csa2_shared_layouts.shared_cp_compression_layout(state, tokens, 2, 8)
    assert csa2_shared_layouts.shared_cp_compression_layout(state, tokens, 2, 8) is first
    assert counts["cp_compression"] == 1
    # Another ratio and another halo are other entries; the first stays cached.
    r1 = csa2_shared_layouts.shared_cp_compression_layout(state, tokens, 1, 8)
    assert csa2_shared_layouts.shared_cp_compression_layout(state, tokens, 2, 8) is first
    assert csa2_shared_layouts.shared_cp_compression_layout(state, tokens, 1, 8) is r1
    halo16 = csa2_shared_layouts.shared_cp_compression_layout(state, tokens, 2, 16)
    assert halo16 is not first and counts["cp_compression"] == 3
    # An equal but distinct token layout rebuilds (and replaces the entry).
    other = csa2_shared_layouts.shared_cp_compression_layout(state, twin, 2, 8)
    assert other is not first and counts["cp_compression"] == 4
    copy_nodes._assert_same(other, first, "twin")
    # Maps: per (halo, local rows) and source tensors.
    local = first.local
    maps = csa2_shared_layouts.shared_projection_maps(
        state, local.source_indices, local.valid_groups, 8, 2, tokens.total_tokens
    )
    assert (
        csa2_shared_layouts.shared_projection_maps(
            state, local.source_indices, local.valid_groups, 8, 2, tokens.total_tokens
        )
        is maps
    )
    assert counts["projection_maps"] == 1
    csa2_shared_layouts.shared_projection_maps(
        state, local.source_indices, local.valid_groups, 8, 2, tokens.total_tokens + 2
    )
    csa2_shared_layouts.shared_projection_maps(
        state, local.source_indices.clone(), local.valid_groups, 8, 2, tokens.total_tokens
    )
    assert counts["projection_maps"] == 3
    # Another state shares nothing.
    fresh = CSA2State()
    assert csa2_shared_layouts.shared_cp_compression_layout(fresh, tokens, 2, 8) is not first
    assert not hasattr(CSA2State(), csa2_shared_layouts.CACHE_ATTRIBUTE)
    # CP 1: the compression layout.
    single = copy_nodes._layout("tail", 1, 0, "cpu")
    compression = csa2_shared_layouts.shared_compression_layout(state, single, 2)
    assert csa2_shared_layouts.shared_compression_layout(state, single, 2) is compression
    assert counts["compression"] == 1
    # The cache lives exactly as long as its state.
    held = weakref.ref(csa2_shared_layouts.shared_cp_compression_layout(fresh, tokens, 1, 8))
    del fresh
    gc.collect()
    assert held() is None, "the cached layout outlived its state"


# ---- builds and untouched cached tensors in the stacks -------------------------------------------


def _record_builds(monkeypatch):
    """Record every build behind the helpers as (key, inputs, value)."""
    builds = []
    original = csa2_shared_layouts._cached

    def recording(state, key, inputs, build):
        def recorded():
            value = build()
            builds.append((key, inputs, value))
            return value

        return original(state, key, inputs, recorded)

    monkeypatch.setattr(csa2_shared_layouts, "_cached", recording)
    return builds


def _rebuild(key, inputs):
    kind = key[0]
    if kind == "compression":
        return inputs[0].for_compression(key[1])
    if kind == "cp_compression":
        return csa2_context_parallel.build_csa2_cp_compression_layout(inputs[0], key[1], key[2])
    return compressor_projection.cp_projection_maps(*inputs, *key[1:])


def _changed(builds, what):
    """Built tensors whose values differ from a fresh build from the same inputs (a consumer
    wrote them in place)."""
    bad = []
    fields = _copy_nodes()._fields
    for index, (key, inputs, value) in enumerate(builds):
        got, want = fields(value, str(key)), fields(_rebuild(key, inputs), str(key))
        for name, tensor in want.items():
            if isinstance(tensor, torch.Tensor):
                if not bytes_equal(got[name], tensor):
                    bad.append(f"{what}: build {index} {name} changed")
            elif got[name] != tensor:
                bad.append(f"{what}: build {index} {name} changed")
    return bad


def _expected_builds(kv_ratios, cp_size, shared):
    """Builds per forward: one per KV source, or one per ratio with the switch."""
    count = len(set(kv_ratios)) if shared else len(kv_ratios)
    if cp_size == 1:
        return {"compression": count}
    return {"cp_compression": count, "projection_maps": count}


def _build_counts(builds):
    counts = {}
    for key, _, _ in builds:
        counts[key[0]] = counts.get(key[0], 0) + 1
    return counts


# (the copy-kernel switches MCORE_CSA2_COPY_KERNELS and MCORE_CSA2_FUSED_GROUP_MASKS; the KV gather
# overlap MCORE_CSA2_DEFER_KV_GATHER_WAIT and MCORE_CSA2_EARLY_KV_REDUCE_SCATTER)
SETTINGS = {
    "copy_kernels+gather": (True, True),
    "copy_kernels": (True, False),
    "gather": (False, True),
    "plain": (False, False),
}


def _settings(cp_size):
    """The settings of a stack: SETTINGS, at CP 1 without those that differ only in the KV gather
    overlap (which acts only under CP)."""
    return [name for name, (_, gather) in SETTINGS.items() if gather or cp_size > 1]


def _set_context(monkeypatch, name):
    copy_kernels, gather = SETTINGS[name]
    _copy_nodes()._set(monkeypatch, "both" if copy_kernels else "off")
    monkeypatch.setattr(csa2_kv_gather, "DEFER_KV_GATHER_WAIT", gather)
    monkeypatch.setattr(csa2_kv_gather, "EARLY_KV_REDUCE_SCATTER", gather)


# ---- test_csa2's CSA2 stacks with the real kernels and the measured switches ---------------------


def _core_stack_off_vs_on(monkeypatch, *, cp=None, **case):
    """For each setting, with test_csa2_copy_nodes._set_measured's switches: the switch off, off
    again, on, on again; every attention kernel call gets the same inputs, outputs, losses,
    selections and gradients match, the builds drop to one per ratio, and no built tensor changed
    by the end of the backward."""
    from tests.unit_tests.transformer.experimental_attention_variant import test_csa2 as base

    copy_nodes = _copy_nodes()
    cp_size = 1 if cp is None else cp.cp.size()
    run = base._stack_case(monkeypatch, cp=cp, **case)
    copy_nodes._set_measured(monkeypatch)
    builds = _record_builds(monkeypatch)
    kv_ratios = [case["ratio"]] * len(base._KV_SOURCES)
    bad = []
    for setting in _settings(cp_size):
        _set_context(monkeypatch, setting)
        results = {}
        for name in ("off", "off again", "on", "on again"):
            monkeypatch.setattr(csa2, "SHARED_CP_LAYOUT", name.startswith("on"))
            builds.clear()
            results[name] = run()
            counts = _build_counts(builds)
            want = _expected_builds(kv_ratios, cp_size, name.startswith("on"))
            if counts != want:
                bad.append(f"{setting} {name}: builds {counts}, expected {want}")
            bad += _changed(builds, f"{setting} {name}")
        reference = results["off"]
        for selected in reference[0][len(base._RATIOS) + len(base._INDEX_SOURCES) :]:
            if not bool((selected >= 0).any()):
                bad.append(f"{setting}: degenerate test, nothing selected")
        unstable = {
            key
            for key, grad in reference[1].items()
            if not bytes_equal(grad, results["off again"][1][key])
        }
        if unstable:
            print(
                f"{setting}: gradients not reproducible with the switch fixed: {sorted(unstable)}"
            )
        for name, result in results.items():
            forward, grads, recorded, compactify, asserts = result
            what = f"{setting} {name}"
            if len(forward) != len(reference[0]):
                bad.append(f"{what}: {len(forward)} forward tensors")
                continue
            bad += [
                f"{what}: forward tensor {i}"
                for i, (got, want) in enumerate(zip(forward, reference[0]))
                if not bytes_equal(got, want)
            ]
            if [c[0] for c in recorded] != [c[0] for c in reference[2]]:
                bad.append(f"{what}: kernel calls")
            for index, (got, want) in enumerate(zip(recorded, reference[2])):
                for position, (a, b) in enumerate(zip(got[2], want[2])):
                    if not ((a is None and b is None) or bytes_equal(a, b)):
                        bad.append(f"{what}: kernel call {index} ({got[0]}) input {position}")
            if (compactify, asserts) != (reference[3], reference[4]):
                bad.append(f"{what}: compactify/assert counts")
            if grads.keys() != reference[1].keys():
                bad.append(f"{what}: gradient keys")
                continue
            for key, want in reference[1].items():
                if key in unstable:
                    error = (grads[key].float() - want.float()).norm() / want.float().norm()
                    if error >= 1e-2:
                        bad.append(f"{what}: gradient {key}")
                elif not bytes_equal(grads[key], want):
                    bad.append(f"{what}: gradient {key}")
    return bad


@pytest.mark.parametrize(
    "ratio,candidates", [(2, False), (1, True)], ids=["r2-mxfp8", "r1-mxfp8-candidates"]
)
def test_core_stack_bit_identical(monkeypatch, ratio, candidates):
    """CP 1: the compression layout (for_compression) built once per ratio."""
    bad = _core_stack_off_vs_on(
        monkeypatch,
        ratio=ratio,
        precision="mxfp8",
        candidates=candidates,
        cudnn_loss=True,
        output_rope=True,
    )
    assert not bad, bad


@pytest.mark.parametrize("ratio", [1, 2])
def test_core_cp2_stack_bit_identical(monkeypatch, ratio):
    """CP 2: the CP compression layout and projection maps built once per ratio (left halo, a
    sequence across the CP cut, all-gathered shared K)."""
    copy_nodes = _copy_nodes()
    if Utils.world_size < 2:
        pytest.skip("requires 2 ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        with _reported():
            groups = ProcessGroupCollection.use_mpu_process_groups()
            bad = _core_stack_off_vs_on(
                monkeypatch,
                ratio=ratio,
                precision="mxfp8",
                candidates=ratio == 1,
                cudnn_loss=True,
                output_rope=True,
                cp=groups,
            )
            assert copy_nodes._all_ranks_ok(not bad), f"rank {groups.cp.rank()}: {bad}"
    finally:
        Utils.destroy_model_parallel()


# ---- chained V4.1 TransformerLayers with both ratios ---------------------------------------------

# SWA; r2 Full (KV and index source), Reuse, second r2 Full, Reuse; r1 Full (candidate source),
# Reindex, Reuse: the model's layer kinds, with two ratio-2 KV sources (the proxy has three) and
# one ratio-1 KV source.
_RATIOS = (0, 2, 2, 2, 2, 1, 1, 1)
_KV_SOURCES, _INDEX_SOURCES, _CANDIDATE_SOURCE = [1, 3, 5], [1, 3, 5, 6], 5


def _layer_stack(monkeypatch, groups):
    """test_csa2_copy_nodes' chained layers with the layer kinds above and the measured switches
    (as test_csa2_copy_nodes.test_layer_stack_bit_identical sets them)."""
    stack = _copy_nodes()
    stack._require_kernels()
    monkeypatch.setattr(stack, "_RATIOS", _RATIOS)
    monkeypatch.setattr(stack, "_KV_SOURCES", _KV_SOURCES)
    monkeypatch.setattr(stack, "_INDEX_SOURCES", _INDEX_SOURCES)
    monkeypatch.setattr(stack, "_CANDIDATE_SOURCE", _CANDIDATE_SOURCE)
    stack._set_measured(monkeypatch)
    stack._set_halo(monkeypatch, "async+buffer")
    stack._set_csa2(monkeypatch, True)
    return stack._stack_case(monkeypatch, groups, ratio=1, mxfp8=True)


def _layer_kv_ratios():
    return [_RATIOS[i] for i in _KV_SOURCES]


def _initialize(cp_size):
    if Utils.world_size < cp_size:
        pytest.skip(f"requires {cp_size} ranks")
    Utils.initialize_model_parallel(1, 1, context_parallel_size=cp_size)
    return ProcessGroupCollection.use_mpu_process_groups()


@contextlib.contextmanager
def _reported():
    """Print an exception with this rank's traceback at once: a rank that raises inside the stack
    leaves its CP peers in a collective until the NCCL timeout, before pytest reports it."""
    try:
        yield
    except BaseException:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        print(f"rank {rank} raised:\n{traceback.format_exc()}", flush=True)
        raise


@pytest.mark.parametrize("cp_size", [1, 2, 4])
def test_layer_stack_bit_identical(monkeypatch, cp_size):
    """Each setting: the switch off, off again, on, on again, eagerly; outputs, indexer losses,
    parameter gradients, main_grads and the input gradient match the first run bit for bit."""
    stack = _copy_nodes()
    groups = _initialize(cp_size)
    try:
        with _reported():
            run = _layer_stack(monkeypatch, groups)
            builds = _record_builds(monkeypatch)
            bad = []
            for setting in _settings(cp_size):
                _set_context(monkeypatch, setting)
                results = {}
                for name in ("off", "off again", "on", "on again"):
                    monkeypatch.setattr(csa2, "SHARED_CP_LAYOUT", name.startswith("on"))
                    builds.clear()
                    results[name] = run()
                    counts = _build_counts(builds)
                    want = _expected_builds(_layer_kv_ratios(), cp_size, name.startswith("on"))
                    if counts != want:
                        bad.append(f"{setting} {name}: builds {counts}, expected {want}")
                    bad += _changed(builds, f"{setting} {name}")
                reference = results.pop("off")
                unstable = stack._unstable(reference, results["off again"])
                if unstable:
                    print(f"{setting}: gradients not reproducible: {sorted(unstable)}")
                for name, result in results.items():
                    bad += stack._mismatches(f"{setting} {name}", result, reference, unstable)
            assert stack._all_ranks_ok(not bad), f"rank {groups.cp.rank()}: {bad}"
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("setting", ["copy_kernels", "plain", "copy_kernels+gather"])
@pytest.mark.parametrize("cp_size", [1, 2, 4])
def test_layer_stack_captures_in_one_cuda_graph(monkeypatch, cp_size, setting):
    """With the switch on, the stack's forward and backward capture in one CUDA graph (as with
    ``--cuda-graph-impl full_iteration``; the first KV source of each ratio builds the layouts
    inside the capture) and two replays reproduce the eager run with the switch off."""
    stack = _copy_nodes()
    groups = _initialize(cp_size)
    try:
        with _reported():
            run = _layer_stack(monkeypatch, groups)
            _set_context(monkeypatch, setting)
            reference, again = run(), run()
            unstable = stack._unstable(reference, again)
            monkeypatch.setattr(csa2, "SHARED_CP_LAYOUT", True)
            run()  # eager warmup with the switch
            torch.cuda.synchronize()
            if cp_size > 1:
                torch.distributed.barrier()
            builds = _record_builds(monkeypatch)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.stream(stream),
                torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"),
            ):
                captured = run(sync=False)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            bad = []
            counts = _build_counts(builds)
            want = _expected_builds(_layer_kv_ratios(), cp_size, True)
            if counts != want:
                bad.append(f"capture: builds {counts}, expected {want}")
            for index in range(2):
                graph.replay()
                torch.cuda.synchronize()
                replay = (
                    [t.clone() for t in captured[0]],
                    {k: g.clone() for k, g in captured[1].items()},
                )
                bad += stack._mismatches(f"replay {index}", replay, reference, unstable)
                bad += _changed(builds, f"replay {index}")
            del graph
            assert stack._all_ranks_ok(not bad), f"rank {groups.cp.rank()}: {bad}"
    finally:
        Utils.destroy_model_parallel()


def test_cache_does_not_cross_token_layouts():
    """A state handed another token layout (another CP rank's, say) rebuilds instead of returning
    the first layout's groups."""
    copy_nodes = _copy_nodes()
    state = CSA2State()
    first = csa2_shared_layouts.shared_cp_compression_layout(
        state, copy_nodes._layout("two-docs", 2, 0, "cpu"), 2, 8
    )
    second_tokens = copy_nodes._layout("two-docs", 2, 1, "cpu")
    second = csa2_shared_layouts.shared_cp_compression_layout(state, second_tokens, 2, 8)
    assert second is not first
    copy_nodes._assert_same(
        second,
        csa2_context_parallel.build_csa2_cp_compression_layout(second_tokens, 2, 8),
        "rank 1",
    )
