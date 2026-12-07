# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Split MTP/loss placement with shifted and ordinary four-visit ring schedules."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.loop.guards import validate_ring_layout
from megatron.core.transformer.loop.ring_pp import (
    LoopRingRoundView,
    _ring_view_layout,
    ring_physical_chunks,
)
from tests.unit_tests.transformer.loop.test_glm_dsa_loop_ring_layout import _config_and_pattern


def _shifted_pattern():
    # In physical (VPP3) construction order. The last rank owns the first
    # core group and first coda group, and its final chunk owns only heads.
    sections = ((6, 4, 4, 4, 4, 4, 4), (4,) * 7, (4, 4, 4, 4, 4, 0, 0))
    cfg, pattern = _config_and_pattern(sections)
    return replace(cfg, loop_ring_shifted_heads=True, mtp_num_layers=7), pattern


def _split_pattern():
    sections = ((6, 8, 8, 4), (8, 8, 8, 4), (8, 12, 4, 0))
    cfg, pattern = _config_and_pattern(sections)
    return replace(cfg, loop_ring_split_heads=True, mtp_num_layers=7), pattern


@pytest.mark.parametrize(
    "build,gate_stage,expected_laps",
    [
        (_shifted_pattern, 5, [0] * 6 + [1] * 7 + [2] * 7 + [3] * 8),
        (_split_pattern, 3, [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4),
    ],
)
def test_executes_global_layers_in_order_with_local_reuse(build, gate_stage, expected_laps):
    cfg, pattern = build()
    chunks = validate_ring_layout(cfg, pattern, None)
    stages = cfg.pipeline_model_parallel_size
    layers = []
    positions = []
    visits = []
    prelude_publishers = []
    gates = []
    core_owners = {}
    for stage in range(stages):
        layout = _ring_view_layout(cfg, stage)
        physical = []
        for owner in range(3):
            spec = chunks[owner * stages + stage]
            model = torch.nn.Module()
            model.decoder = SimpleNamespace(
                config=cfg, loop_ring=spec, watch_ring_mtp=lambda x: None
            )
            model.pre_process = stage == 0 and owner == 0
            model.post_process = stage == stages - 1 and owner == 2
            model.mtp_process = stage == stages - 2 and owner == 2
            model.mtp = torch.nn.Identity() if model.mtp_process else None
            physical.append(model)
        views = [
            LoopRingRoundView(
                physical[owner],
                cfg,
                round_index=r,
                chunk_index=owner,
                chunks=3,
                checkpoint=False,
                lap=visit,
                gate_banks={},
            )
            for visit, (owner, r) in enumerate(layout)
        ]
        assert ring_physical_chunks(views) == physical
        for visit, view in enumerate(views):
            spec = view._decoder.loop_ring
            call = view.roles_for(0)
            assert view.view_index == visit
            execution_order = visit * stages + stage
            n = spec.local.prelude + spec.local.core + spec.local.coda
            blocks = list(range(spec.offset // 2 + 1, (spec.offset + n) // 2 + 1))
            layers.append((execution_order, blocks))
            if spec.role == "core":
                for block in blocks:
                    core_owners.setdefault(block, []).append((call.lap, stage, view.module))
            if spec.role == "prelude" and spec.round_end:
                prelude_publishers.append(stage)
            if spec.role == "core" and spec.round_end:
                gates.append((call.lap, stage))
            if call.pre_process or call.mtp_process or call.post_process:
                positions.append(
                    (execution_order, call.pre_process, call.mtp_process, call.post_process)
                )
            visits.append((execution_order, call.lap))
    assert [b for _, blocks in sorted(layers) for b in blocks] == (
        list(range(1, 55)) + list(range(27, 79))
    )
    assert set(core_owners) == set(range(27, 55))
    assert all(a[0] == 1 and b[0] == 2 and a[1:] == b[1:] for a, b in core_owners.values())
    assert [lap for _, lap in sorted(visits)] == expected_laps
    assert prelude_publishers == [gate_stage]
    assert gates == [(1, gate_stage), (2, gate_stage)]
    assert sorted(positions) == [
        (0, True, False, False),
        (4 * stages - 2, False, True, False),
        (4 * stages - 1, False, False, True),
    ]


def test_nonempty_shifted_head_is_rejected():
    cfg, pattern = _shifted_pattern()
    segments = pattern.split("|")
    segments[-2], segments[-3] = segments[-3], ""
    with pytest.raises(ValueError, match="split-head layout"):
        validate_ring_layout(cfg, "|".join(segments), None)


def test_split_loss_rank_rejects_decoder_layers_after_mtp():
    config, pattern = _split_pattern()
    chunks = pattern.split("|")
    chunks[-1], chunks[-2] = chunks[-2], ""
    with pytest.raises(ValueError, match="empty final decoder chunk"):
        validate_ring_layout(config, "|".join(chunks), None)


@pytest.mark.parametrize("build,gate_chunk", [(_shifted_pattern, 12), (_split_pattern, 7)])
def test_checkpoint_keys_and_selector_groups_match_serial_decoder(monkeypatch, build, gate_chunk):
    from megatron.core.models.hybrid import hybrid_block
    from megatron.core.transformer.torch_norm import WrappedTorchNorm
    from tests.unit_tests.transformer.loop.hybrid_loop_utils import CUDA, model_parallel_once
    from tests.unit_tests.transformer.loop.test_glm_dsa_loop_model_gpu import _config
    from tests.unit_tests.transformer.loop.test_glm_dsa_loop_ring_checkpoint_cpu import (
        _local_dsa_submodules,
        _selectors,
        _shards,
        _stack,
    )

    if CUDA:
        pytest.skip("CPU decoder construction with local dense FFNs and Gloo")
    cfg, pattern = build()
    stages = cfg.pipeline_model_parallel_size
    norm_chunk = 3 * stages - 2
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(hybrid_block, "TENorm", WrappedTorchNorm)
    with model_parallel_once(), torch.random.fork_rng(devices=[]):
        serial = _config(True, False, num_layers=156, prelude=52, coda=48)
        modules = _local_dsa_submodules(serial)
        reference = _stack(serial, modules, pattern.replace("|", ""), 0, 0, True, True)
        expected = {entry.key: entry.data for entry in _shards(reference).values()}
        seen = set()
        selectors = []
        offset = 0
        for i, symbols in enumerate(pattern.split("|")):
            chunk = _stack(cfg, modules, symbols, offset, i % stages, i == 0, i == norm_chunk)
            assert len(chunk.loop_gates) == (2 if i == gate_chunk else 0)
            assert hasattr(chunk, "final_norm") == (i == norm_chunk)
            weights = {}
            for key, shard in _shards(chunk).items():
                assert shard.key not in seen
                seen.add(shard.key)
                weights[key.removeprefix("decoder.")] = expected[shard.key]
            chunk.load_state_dict(weights, strict=True)
            selectors.extend(_selectors(chunk, offset))
            offset += len(symbols)
        assert seen == set(expected)
        assert selectors == _selectors(reference)


@pytest.mark.parametrize("loss_type", ["e2e_tv", "cross_entropy"])
def test_head_work_follows_the_mtp_compute_and_keeps_the_serial_flop_total(loss_type):
    from megatron.core.transformer.loop import flops
    from megatron.core.transformer.loop.glm_ring_stack import GLMRingStack

    cfg = SimpleNamespace(
        loop_iterations=2,
        loop_ring_split_heads=True,
        mtp_loss_type=loss_type,
        mtp_recompute_tv_heads=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="linear",
    )
    terms = [(11, 2)]
    if loss_type == "e2e_tv":
        terms.append((11, 0))
    terms += [(13, 2), (17, 0), (19, 2), (77, 1)]
    stack = SimpleNamespace(
        config=cfg,
        loop_ring=SimpleNamespace(round_end=False),
        head_work_terms=lambda *_: terms,
        _loop_head=(1, (), 7),
    )
    expected = list(flops.head_schedule_work(stack, 8, 64, 8))
    # PP2 has four real coda blocks (eight sublayers) before MTP. The same
    # nonempty chunk on an earlier rank must contribute only its decoder work.
    stack._lap_uses_checkpoint = lambda *_: False
    stack.range_forward_flops = lambda *args, **kwargs: len(stack.layers) * 100
    stack._shifted_head_work = GLMRingStack._shifted_head_work.__get__(stack)
    stack.layers = range(8)
    stack.post_process = False
    assert list(GLMRingStack._ring_lap_work(stack, 3, False, 8, 1)) == [(800, 2, False)]
    stack.post_process = True
    decoder_term, *mtp_work = GLMRingStack._ring_lap_work(stack, 3, False, 8, 1)
    assert decoder_term == (800, 2, False)
    stack.layers = []
    stack.post_process = False
    stack.loop_ring.round_end = True
    decoder_term, *output_work = GLMRingStack._ring_lap_work(stack, 3, False, 8, 1)
    assert decoder_term == (0, 2, False)
    assert [w for w, _, _ in mtp_work] == [13, 17, 19]
    assert [w for w, _, _ in output_work] == ([11, 11, 77] if loss_type == "e2e_tv" else [11, 77])
    assert sorted(mtp_work + output_work) == sorted(expected)
