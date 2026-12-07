# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.moe import paged_stash


def _config(**kwargs):
    return TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4, **kwargs)


def test_paged_stash_scheduling_defaults():
    cfg = _config()
    assert cfg.moe_paged_stash_offload_factor == 0
    assert cfg.moe_paged_stash_stash_first is True
    assert cfg.moe_paged_stash_max_inflight_stashes == 0
    assert cfg.moe_paged_stash_restore_lookahead == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("moe_paged_stash_restore_lookahead", -1),
        ("moe_paged_stash_restore_lookahead", False),
        ("moe_paged_stash_max_inflight_stashes", -1),
        ("moe_paged_stash_max_inflight_stashes", 1.5),
    ],
)
def test_paged_stash_schedule_requires_nonnegative_integer(field, value):
    with pytest.raises(ValueError, match=field):
        _config(**{field: value})


@pytest.mark.parametrize("value", [-0.5, float("nan"), float("inf"), float("-inf")])
def test_paged_stash_offload_factor_requires_finite_nonnegative_value(value):
    with pytest.raises(ValueError, match="moe_paged_stash_offload_factor"):
        _config(moe_paged_stash_offload_factor=value)


@pytest.mark.parametrize("has_backward", [True, False], ids=["matched", "forward-only"])
def test_restore_first_scans_once(monkeypatch, has_backward):
    manager = object.__new__(paged_stash.PagedStashManager)
    manager.status = 'captured'
    manager.current_vp_stage = 0
    manager.current_schedule_index = 1
    manager._pp_schedule = [1, 2, 3, -3, -2, -1] if has_backward else [1, 2, -1]
    manager._groups_with_backward = {-entry for entry in manager._pp_schedule if entry < 0}
    manager.stash_first = False
    manager.restore_lookahead = 4
    manager.paged_tensors_to_stash = []
    manager.paged_tensors_to_reload = {1: []}
    manager._pending_reloads = {}
    monkeypatch.setattr(manager, "update_pp_schedule", lambda *_: (2, 1))
    monkeypatch.setattr(manager, "get_schedule_layer", lambda *_: 2)

    operations = []
    prefetch = manager.prefetch_reloads
    stash = manager.stash_paged_tensors
    reload = manager.reload_paged_tensors

    def track_prefetch(next_index, **kwargs):
        operations.append(("scan", next_index))
        return prefetch(next_index, **kwargs)

    def track_stash(group):
        operations.append(("stash", group))
        stash(group)

    def track_reload(group):
        operations.append(("restore", group))
        reload(group)

    monkeypatch.setattr(manager, "prefetch_reloads", track_prefetch)
    monkeypatch.setattr(manager, "stash_paged_tensors", track_stash)
    monkeypatch.setattr(manager, "reload_paged_tensors", track_reload)
    paged_stash.PipelinePostScheduleFunction.forward(SimpleNamespace(), None, manager)

    expected = [("scan", 2), ("restore", 1), ("stash", 2)]
    if has_backward:
        expected.append(("restore", 2))
    assert operations == expected
    assert not manager.paged_tensors_to_reload
    assert manager._pending_reloads == ({1: None, 2: None} if has_backward else {1: None})


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("offload_factor", [0.0, 0.5])
@pytest.mark.parametrize("columnwise_scale", [False, True], ids=["activation", "scale"])
def test_recording_retains_only_gpu_suffix(monkeypatch, offload_factor, columnwise_scale):
    """Recording stores valid bytes only and restores the original FP8 shape."""
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    block = paged_stash.SCALE_INV_BLOCK_SIZE
    max_tokens, avg_tokens = 512, 256
    split = avg_tokens // 2
    if columnwise_scale:
        dtype, divisor, width = torch.float8_e8m0fnu, block, 16
    else:
        dtype, divisor, width = torch.float8_e4m3fn, 1, 64
    prefix = int(offload_factor * (avg_tokens // divisor))
    manager = paged_stash.PagedStashManager()
    monkeypatch.setattr(paged_stash.PagedStashManager, "STASH_MGR", manager)
    paged_stash.paged_stash_reset(config=_config(moe_paged_stash_offload_factor=offload_factor))
    assert manager.status == "capture"
    generator = torch.Generator(device="cuda").manual_seed(1979)
    compute_stream = torch.cuda.Stream()
    reuse_stream = torch.cuda.Stream()

    def save(count):
        reference = torch.randint(
            0,
            256,
            (max_tokens // divisor, width),
            generator=generator,
            dtype=torch.uint8,
            device="cuda",
        )
        # Exercise the copy of a non-contiguous grouped tensor as well as the partial
        # scale block when the real token count is not a multiple of the scale divisor.
        source = reference.t().contiguous().view(dtype).t()
        source.grouped_tensor_scale_inv = columnwise_scale
        assert not source.is_contiguous()
        paged_stash.get_paged_stash_context(
            max_num_tokens=max_tokens,
            num_tokens_tensor=torch.tensor([count], dtype=torch.int64, device="cuda"),
            avg_num_tokens=avg_tokens,
            paged_stash_offload_factor=offload_factor,
        )
        state = manager.on_save_for_backward(source)
        valid_rows = count // divisor
        prefix_rows = min(valid_rows, prefix)
        assert state.offload_tokens == prefix
        assert state._tensor.is_cuda
        assert state._tensor.untyped_storage().nbytes() == (valid_rows - prefix_rows) * width
        return reference, state, valid_rows, prefix_rows

    # Cover below, at, and above the nominal prefix length, including zero rows.
    with torch.cuda.stream(compute_stream):
        cases = [save(count) for count in (0, split - block + 3, split, split + block + 5)]
    torch.cuda.synchronize()

    pinned_addresses = set()
    for reference, state, valid_rows, prefix_rows in cases:
        suffix = state._tensor.view(torch.uint8).reshape(-1, width)
        assert torch.equal(suffix, reference[prefix_rows:valid_rows])
        pinned = state._pinned_offload_buffer
        if offload_factor:
            assert pinned.is_pinned() and pinned.shape == (prefix, width)
            assert torch.equal(
                pinned.view(torch.uint8)[:prefix_rows], reference[:prefix_rows].cpu()
            )
            pinned_addresses.add(pinned.data_ptr())
        else:
            assert pinned is None
    assert len(pinned_addresses) == (len(cases) if offload_factor else 0)
    assert (manager.offload_stream is not None) == bool(offload_factor)

    def unpack(state):
        restored = manager.on_get_saved_tensor(state)
        assert restored.dtype == dtype
        # Consume on the caller's stream before the test synchronizes the device.
        return restored.view(torch.uint8).clone().view(dtype)

    def check(restored, reference, valid_rows):
        assert restored.shape == reference.shape and restored.dtype == dtype
        actual = restored.view(torch.uint8)
        assert torch.equal(actual[:valid_rows], reference[:valid_rows])
        assert torch.count_nonzero(actual[valid_rows:]) == 0

    with torch.cuda.stream(compute_stream):
        if offload_factor:
            # Leave prior copies in flight when the second stream reuses their storage.
            torch.cuda._sleep(10_000_000)
        outputs = [unpack(state) for _, state, _, _ in cases]
    # Reuse from a distinct stream without synchronizing the prior restore, then
    # read the new tensor from the original stream as well.
    with torch.cuda.stream(reuse_stream):
        reused_case = save(split + 2 * block + 3)
        reused_state = reused_case[1]
        if offload_factor:
            assert reused_state._pinned_offload_buffer.data_ptr() in pinned_addresses
    with torch.cuda.stream(compute_stream):
        if not offload_factor:
            # The GPU-only path uses the caller's ordinary producer ordering.
            compute_stream.wait_stream(reuse_stream)
        reused_output = unpack(reused_state)
        repeated = [unpack(state) for _, state, _, _ in cases]
    torch.cuda.synchronize()

    for output, repeat, (reference, state, valid_rows, _) in zip(outputs, repeated, cases):
        check(output, reference, valid_rows)
        check(repeat, reference, valid_rows)
        assert state._pinned_offload_buffer is None
    check(reused_output, reused_case[0], reused_case[2])
    assert reused_state._pinned_offload_buffer is None
    assert not any(manager.temp_tokens_across_vp_stages.values())
    assert not any(manager.temp_avg_tokens_across_vp_stages.values())


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("offload_factor", [0.0, 0.5, 0.75])
@pytest.mark.parametrize(
    "stash_first,limit,lookahead", [(True, 0, 1), (False, 1, 1), (True, 0, 0), (False, 1, 2)]
)
def test_paged_stash_round_trip_across_graph_replays(
    monkeypatch, offload_factor, stash_first, limit, lookahead
):
    """Drive the real per-group hooks and compare saved FP8 data before and after replay."""
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    scale = paged_stash.SCALE_INV_BLOCK_SIZE
    page_size, max_tokens = 1024, 4096
    # The first group distinguishes rounding scale rows before applying the factor.
    recorded_averages = (63, 1024, 63, 768, 1600)
    geometry = ((torch.float8_e4m3fn, 1, 128), (torch.float8_e8m0fnu, scale, 16))
    # Covers forward-to-backward transitions, adjacent backward groups, and a kept
    # activation (group 2 immediately goes backward without a stash or restore).
    schedule = (
        (True, 0),
        (True, 1),
        (False, 0),
        (True, 2),
        (False, 2),
        (False, 1),
        (True, 3),
        (True, 4),
        (False, 3),
        (False, 4),
    )
    inputs = [
        [
            torch.empty((max_tokens // divisor, width), dtype=torch.uint8, device="cuda")
            for _, divisor, width in geometry
        ]
        for _ in range(5)
    ]
    outputs = [[torch.empty_like(t) for t in group] for group in inputs]
    tokens = [torch.empty(1, dtype=torch.int64, device="cuda") for _ in inputs]
    # Reserve full pages for each live group even for the short scale metadata.
    cfg = _config(
        num_moe_experts=2,
        moe_grouped_gemm=True,
        moe_paged_stash=True,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_expert_rank_capacity_factor=4.0,
        use_transformer_engine_op_fuser=True,
        moe_paged_stash_page_size=page_size,
        moe_paged_stash_buffer_size_factor_cuda=64.0,
        moe_paged_stash_buffer_size_factor_cpu=0.0,
        moe_paged_stash_offload_factor=offload_factor,
        moe_paged_stash_stash_first=stash_first,
        moe_paged_stash_max_inflight_stashes=limit,
        moe_paged_stash_restore_lookahead=lookahead,
    )
    manager = paged_stash.PagedStashManager()
    monkeypatch.setattr(paged_stash.PagedStashManager, "STASH_MGR", manager)
    manager.device = torch.device("cuda", torch.cuda.current_device())
    cue = torch.zeros(1, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(1979)
    submissions, pending_restores, stash_at_boundary = [], [], []
    stash_batch = manager.stash_paged_tensors
    restore_batch = manager.reload_paged_tensors

    def observe_stash(batch):
        submissions.append((index, "stash", batch))
        stash_batch(batch)

    def observe_restore(batch):
        restore_batch(batch)
        submissions.append((index, "restore", batch))
        pending_restores.append(len(manager._pending_reloads))

    monkeypatch.setattr(manager, "stash_paged_tensors", observe_stash)
    monkeypatch.setattr(manager, "reload_paged_tensors", observe_restore)

    def run():
        nonlocal index
        submissions.clear()
        pending_restores.clear()
        stash_at_boundary.clear()
        paged_stash.paged_stash_reset(config=cfg)
        paged_stash.paged_stash_init_chunk_handler(1, 0)
        saved = {}
        for index, (forward, group) in enumerate(schedule):
            if forward:
                manager.current_layer[0] = group + 1
                before, after = SimpleNamespace(), SimpleNamespace()
                paged_stash.PipelinePreScheduleFunction.forward(before, cue, manager)
                stash_at_boundary.append(len(manager.paged_tensors_stash_in_progress))
                average_tokens = recorded_averages[group]
                paged_stash.get_paged_stash_context(
                    max_num_tokens=max_tokens,
                    num_tokens_tensor=tokens[group],
                    avg_num_tokens=(
                        average_tokens if manager.status == "capture" else 2 * average_tokens
                    ),
                    paged_stash_offload_factor=cfg.moe_paged_stash_offload_factor,
                )
                states = []
                for data, (dtype, divisor, _) in zip(inputs[group], geometry):
                    source = data.clone().view(dtype)
                    source.grouped_tensor_scale_inv = divisor != 1
                    state = manager.on_save_for_backward(source)
                    assert state.offload_tokens == int(offload_factor * (average_tokens // divisor))
                    if state.offload_tokens:
                        assert state._pinned_offload_buffer.is_pinned()
                    else:
                        assert state._pinned_offload_buffer is None
                    states.append(state)
                    del source
                saved[group] = before, after, states
                paged_stash.PipelinePostScheduleFunction.forward(after, cue, manager)
            else:
                before, after, states = saved.pop(group)
                paged_stash.PipelinePostScheduleFunction.backward(after, cue)
                stash_at_boundary.append(len(manager.paged_tensors_stash_in_progress))
                for dst, state in zip(outputs[group], states):
                    dst.copy_(manager.on_get_saved_tensor(state).view(torch.uint8))
                paged_stash.PipelinePreScheduleFunction.backward(before, cue)
        assert not saved

    def prepare(counts):
        for count, token_count, tensors in zip(counts, tokens, inputs):
            token_count.fill_(count)
            for tensor in tensors:
                tensor.random_(0, 256, generator=generator)

    def check_bytes(counts):
        torch.cuda.synchronize()
        for count, expected, actual in zip(counts, inputs, outputs):
            for src, dst, (_, divisor, _) in zip(expected, actual, geometry):
                rows = count // divisor
                assert torch.equal(src[:rows], dst[:rows])

    index = 0
    # Recording uses full tensors; eager and replay exercise both sides of the split.
    counts = [max_tokens] * len(inputs)
    prepare(counts)
    run()
    check_bytes(counts)
    counts = [0, 511, 512, 513, 1537]
    prepare(counts)
    run()
    check_bytes(counts)
    assert (manager.offload_stream is not None) == bool(offload_factor)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    assert max(stash_at_boundary) == limit
    assert max(pending_restores) == max(1, lookahead)
    assert len(submissions) == 8
    boundary = [action for at, action, _ in submissions if at == 1]
    if lookahead == 0:
        assert [at for at, action, _ in submissions if action == "restore"] == [2, 5, 8, 9]
    elif lookahead == 1:
        assert boundary == (["stash", "restore"] if stash_first else ["restore", "stash"])
    else:
        # Prefetch from group 0's forward across the intervening group 1.
        first_batch = manager.get_schedule_layer(1, 1, 1)
        assert (0, "restore", first_batch) in submissions

    for counts in ([4096, 512, 511, 0, 768], [1, 4096, 1536, 2049, 511]):
        prepare(counts)
        graph.replay()
        check_bytes(counts)
        assert not paged_stash.check_paged_stash_overflow().item()
        assert not paged_stash.check_paged_stash_host_spill().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("offload_tokens", [0, 256], ids=["gpu", "host-prefix"])
def test_joined_stash_source_is_reused_while_copy_streams_are_busy(offload_tokens):
    """Joining a stash batch on the compute stream lets it reuse the source immediately.

    The copy streams keep running later work, which must not delay that reuse, and the
    reused memory must not change what the restore returns.
    """
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    device = torch.device("cuda", torch.cuda.current_device())
    # Above 10 MiB, so the source has a segment of its own that only it can satisfy.
    page_size, tokens, width, dtype = 64, 4096, 2048, torch.bfloat16
    manager = paged_stash.PagedStashManager()
    manager.status = 'captured'
    manager._groups_with_backward = {1}
    manager.max_inflight_stashes = 0
    if offload_tokens:
        manager._offload_stream = torch.cuda.Stream()
    overflow = torch.zeros(1, dtype=torch.int64, device=device)
    stash = paged_stash.PagedStashBuffer(
        tokens, width, page_size, device, overflow, torch.zeros_like(overflow), dtype
    )
    manager.stash_buffers = {dtype: {width: stash}}
    source = torch.randn(tokens, width, device=device, dtype=dtype)
    reference = source.clone()
    paged = paged_stash.PagedTensor(
        source,
        num_tokens_tensor=torch.tensor([tokens], dtype=torch.int64, device=device),
        max_num_tokens=tokens,
        hidden_size=width,
        page_size=page_size,
        offload_tokens=offload_tokens,
        pinned_offload_buffer=(
            torch.empty((offload_tokens, width), dtype=dtype, pin_memory=True)
            if offload_tokens
            else None
        ),
    )
    del source
    # Leave the source as the only block the allocation below could reuse.
    torch.cuda.empty_cache()

    manager.paged_tensors_to_stash = [paged]
    manager.stash_paged_tensors(1)
    # Stand-in for later stash batches queued behind this one.
    for stream in manager._copy_streams():
        with torch.cuda.stream(stream):
            torch.cuda._sleep(200_000_000)
    manager.wait_for_stash_to_complete()

    reserved = torch.cuda.memory_reserved(device)
    # Overwrite the freed memory before the restore reads the stash.
    torch.empty(tokens, width, device=device, dtype=dtype).fill_(0)
    assert torch.cuda.memory_reserved(device) == reserved, "the released source was not reused"

    paged._tensor = torch.empty_like(reference)
    manager._wait_for_compute()
    with torch.cuda.stream(manager.pack_stream):
        paged.reload_from_stash(stash, offload_stream=manager.offload_stream)
    torch.cuda.synchronize()
    assert overflow.item() == 0
    assert torch.equal(paged._tensor, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("offload_tokens", [0, 256], ids=["gpu", "host-prefix"])
@pytest.mark.parametrize("use_graph", [False, True], ids=["eager", "graph"])
def test_stash_source_on_another_stream(offload_tokens, use_graph):
    """The allocation stream must not reuse a stash source before the copy joins compute."""
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if torch.cuda.memory.get_allocator_backend() != "native":
        pytest.skip("requires native CUDA allocator stream reuse")

    device = torch.device("cuda", torch.cuda.current_device())
    compute_stream, source_stream = torch.cuda.Stream(), torch.cuda.Stream()
    # A 16 MiB allocation has a dedicated segment in the native allocator.
    page_size, tokens, width = 64, 4096, 2048
    reference = torch.full((tokens, width), 1, device=device, dtype=torch.bfloat16)
    output = torch.empty_like(reference)
    num_tokens = torch.tensor([tokens], device=device)
    overflow = torch.zeros(1, dtype=torch.int64, device=device)
    buffer = paged_stash.PagedStashBuffer(
        tokens, width, page_size, device, overflow, torch.zeros_like(overflow), reference.dtype
    )
    manager = paged_stash.PagedStashManager()
    manager.status = 'captured'
    manager._groups_with_backward = {1}
    manager.stash_buffers = {reference.dtype: {width: buffer}}
    pinned = None
    if offload_tokens:
        manager._offload_stream = torch.cuda.Stream()
        pinned = torch.empty((offload_tokens, width), dtype=reference.dtype, pin_memory=True)

    def round_trip(check_reuse):
        buffer.reset()
        source_stream.wait_stream(compute_stream)
        with torch.cuda.stream(source_stream):
            source = reference.clone()
        compute_stream.wait_stream(source_stream)
        source_address = source.data_ptr()
        state = paged_stash.PagedTensor(
            source,
            num_tokens_tensor=num_tokens,
            max_num_tokens=tokens,
            hidden_size=width,
            page_size=page_size,
            offload_tokens=offload_tokens,
            pinned_offload_buffer=pinned,
        )
        del source
        if check_reuse:
            # Give the allocation-stream overwrite a chance to run before either copy.
            manager._wait_for_compute()
            for stream in manager._copy_streams():
                with torch.cuda.stream(stream):
                    torch.cuda._sleep(100_000_000)
        manager.add_paged_tensor_to_stash(state)
        manager.stash_paged_tensors(1)
        stash_events = manager.paged_tensors_stash_in_progress[0].events
        manager.wait_for_stash_to_complete()

        # The source stream has no explicit dependency on the stash completing.
        with torch.cuda.stream(source_stream):
            replacement = torch.empty_like(reference)
            reused_too_early = (
                check_reuse
                and replacement.data_ptr() == source_address
                and (
                    torch.cuda.is_current_stream_capturing()
                    or not all(event.query() for event in stash_events)
                )
            )
            replacement.zero_()
        manager.reload_paged_tensors(1)
        manager.wait_for_reload_to_complete(1)
        output.copy_(manager.on_get_saved_tensor(state))
        compute_stream.wait_stream(source_stream)
        manager.assert_copy_schedule_drained()
        return reused_too_early

    torch.cuda.synchronize()
    with torch.cuda.stream(compute_stream):
        round_trip(check_reuse=False)  # Warm up Triton before measuring allocator reuse.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=compute_stream):
            reused_too_early = round_trip(check_reuse=True)
        assert not reused_too_early, "the graph reused the source block on its allocation stream"
        for value in (2, 3):
            reference.fill_(value)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(output, reference)
    else:
        with torch.cuda.stream(compute_stream):
            reused_too_early = round_trip(check_reuse=True)
        torch.cuda.synchronize()
        assert not reused_too_early, "the source block was reused before its stash copies finished"
        assert torch.equal(output, reference)
    assert overflow.item() == 0
