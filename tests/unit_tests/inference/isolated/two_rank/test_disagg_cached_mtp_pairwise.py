# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Imported prefix reuse and speculative decode continuation on real engines."""

from dataclasses import replace
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from megatron.core.inference.config import PrefixCachingEvictionPolicy
from tests.unit_tests.inference.engines.disagg_test_utils import (
    ForwardWitness,
    admit_import,
    assert_import_equal,
    assert_released,
    collocated_reference,
    complete_transfer,
    disagg_config,
    exchange,
    prompt,
    real_engine,
    requires_nixl,
    run_to_completion,
    sampling,
    snapshot_source,
)
from tests.unit_tests.inference.isolated.two_rank.test_disagg_pairwise import (  # noqa: F401
    transport_world,
)


@pytest.mark.parametrize(
    "mode",
    [pytest.param("cached-prefix", marks=requires_nixl), "mtp-depth-two", "mtp-kv-depth-two"],
)
@torch.inference_mode()
def test_cached_prefix_and_mtp_handoff(transport_world, mode):
    cached = mode == "cached-prefix"
    depth = 0 if cached else 2
    mtp_kv = mode == "mtp-kv-depth-two"
    config = disagg_config(
        prefix_caching_eviction_policy=PrefixCachingEvictionPolicy.LRU,
        num_speculative_tokens=depth,
        mtp_use_repeated_layer=mtp_kv,
    )
    tokens = prompt(33 if cached else 31)
    weights, expected = collocated_reference(config, tokens, sampling(7))
    source = dist.get_rank() % 2 == 0
    with real_engine(
        config,
        role="prefill" if source else "decode",
        backend="nixl" if cached else "nccl",
        weights=weights,
    ) as engine:
        assert engine.context.enable_mtp_kv_cache == mtp_kv
        inner_calls = [0] * (1 if mtp_kv else depth)
        hooks = []
        if depth:
            model = engine.controller.inference_wrapped_model.model
            assert len(model.mtp.layers) == len(inner_calls)
            for index, layer in enumerate(model.mtp.layers):

                def record_inner(module, args, output, index=index):
                    ids = engine.context.request_ids[: engine.context.total_request_count]
                    if 101 in ids.tolist():
                        inner_calls[index] += 1

                hooks.append(layer.mtp_model_layer.register_forward_hook(record_inner))
        try:
            metadata = state = None
            if source:
                request = run_to_completion(
                    engine, engine.add_request(101, tokens, sampling(1, do_kv_handoff=True))
                )
                assert request.generated_tokens == expected[:1]
                metadata, state = snapshot_source(engine, request)
                assert len(metadata["kv_meta"]["resume_tokens"]) == depth + 1
                if mtp_kv:
                    slot = engine.context.mtp_kv_layer_slot
                    assert metadata["kv_meta"]["num_layers_global"] == slot + 1
                    plane = state["kv"][:, slot].flatten(1, 2)[:, : len(tokens)]
                    assert torch.isfinite(plane).all() and plane.count_nonzero() > 0
            peer = exchange((metadata, state) if source else None, transport_world)
            if not source:
                metadata, state = peer
            for iteration in range(2 if cached else 1):
                agent = engine._kv_transfer_agent
                method = "prepare_pull_blocks" if agent.is_push else "begin_pull_blocks"
                with mock.patch.object(agent, method, wraps=getattr(agent, method)) as pull:
                    pending, future = complete_transfer(
                        engine, metadata, tokens, sampling(7), transport_world
                    )
                if not source:
                    assert pull.call_count == 1
                    sent_source_blocks, imported_blocks = pull.call_args.args[1:]
                    expected_cached = 2 if cached and iteration else 0
                    assert pending.cached_prefix_block_count == expected_cached
                    assert len(imported_blocks) == len(metadata["block_ids"]) - expected_cached
                    assert sent_source_blocks == metadata["block_ids"][expected_cached:]
                    if expected_cached:
                        assert len(imported_blocks) == 1, "Only the uncached tail should transfer"
                        assert pending.local_blocks[:2] == previously_imported_prefix
                    assert_import_equal(engine, pending, state, len(tokens))
                    if mtp_kv:
                        assert state["kv"].shape[1] == engine.context.mtp_kv_layer_slot + 1
                    if iteration == 0:
                        value = engine.context.memory_buffer[0, 0, pending.local_blocks[0], 0, 0, 0]
                        saved = value.clone()
                        value.copy_(saved + 1)
                        with pytest.raises(AssertionError):
                            assert_import_equal(engine, pending, state, len(tokens))
                        value.copy_(saved)
                        assert_import_equal(engine, pending, state, len(tokens))
                    previously_imported_prefix = list(pending.local_blocks[:2])
                    transferred_inputs = list(pending.resume_tokens)
                    assert transferred_inputs == metadata["kv_meta"]["resume_tokens"]
                    if depth:
                        assert len(transferred_inputs) == 3
                        assert len(pending.continuation_blocks) == 1
                        expected_resume_blocks = [
                            pending.local_blocks[-1],
                            *pending.continuation_blocks * 2,
                        ]
                    admit_import(engine)
                    context = engine.context
                    assert context.request_query_lengths[0].item() == depth + 1
                    assert context.token_to_input_ids[: depth + 1].tolist() == transferred_inputs
                    assert context.token_to_pos_ids[: depth + 1].tolist() == list(
                        range(len(tokens), len(tokens) + depth + 1)
                    )
                    if depth:
                        assert context.token_to_block_idx[:3].tolist() == expected_resume_blocks
                    with ForwardWitness(engine) as witness:
                        actual = run_to_completion(engine, future)
                    assert actual.generated_tokens == expected
                    if depth:
                        # The imported first token counts as the prefill engine's step.
                        steps = actual.acceptance_step_lengths
                        assert steps[0] == 1 and sum(steps) == len(actual.generated_tokens)
                    assert witness.steps and all(not step[2] for step in witness.steps)
                    assert witness.steps[0][0] == len(tokens)
                    assert_released(engine)
                dist.barrier(group=transport_world)
            if depth:
                assert all(inner_calls), "Every inner MTP layer must execute for the handoff target"
                if mtp_kv:
                    assert inner_calls[0] >= depth, "Shared MTP head must execute every draft depth"
            if source:
                engine._poll_pending_kv_pushes()
                engine.release_handoff_blocks(101)
                assert_released(engine)
        finally:
            for hook in hooks:
                hook.remove()


@torch.inference_mode()
def test_imports_during_steady_decode_stay_on_the_fused_graph(transport_world):
    """A decode engine with CUDA graphs keeps every decode step, including an imported
    request's first one (which verifies the prefill engine's drafts), on the fixed-shape fused
    commit + draft-0 graph.

    Request 101 is imported and decodes for a few steps; request 102 is imported while 101 is
    still decoding. Every decode step must replay the ("mtp_commit_d0", n) graph, never the
    varlen fused forward, and the outputs must match a collocated run. The prefill engine's
    steps take the varlen layout.
    """
    depth = 2
    config = disagg_config(
        num_speculative_tokens=depth,
        mtp_use_repeated_layer=True,
        num_cuda_graphs=4,
        force_build_cuda_graphs=True,
    )
    prompts = {101: prompt(31), 102: [5 + (index * 11) % 79 for index in range(27)]}
    weights, expected_101 = collocated_reference(config, prompts[101], sampling(12))
    with real_engine(
        replace(config, num_cuda_graphs=None, force_build_cuda_graphs=False), weights=weights
    ) as reference:
        expected_102 = list(
            run_to_completion(
                reference, reference.add_request(102, prompts[102], sampling(12))
            ).generated_tokens
        )
    expected = {101: expected_101, 102: expected_102}
    source = dist.get_rank() % 2 == 0
    with real_engine(
        config, role="prefill" if source else "decode", backend="nccl", weights=weights
    ) as engine:
        assert engine.context.enable_mtp_kv_cache
        controller = engine.controller
        calls = {"fixed": 0, "varlen": 0}
        for name in ("_mtp_fused_forward_fixed", "_mtp_fused_forward_varlen"):
            real = getattr(controller, name)

            def counted(*args, _real=real, _key=name.rsplit("_", 1)[1], **kwargs):
                calls[_key] += 1
                return _real(*args, **kwargs)

            setattr(controller, name, counted)

        handoffs = {}
        if source:
            for request_id in (101, 102):
                request = run_to_completion(
                    engine,
                    engine.add_request(
                        request_id, prompts[request_id], sampling(1, do_kv_handoff=True)
                    ),
                )
                handoffs[request_id] = snapshot_source(engine, request, request_id)
            # Prefill steps take the varlen fused forward.
            assert calls["varlen"] > 0 and calls["fixed"] == 0
        peer = exchange(handoffs if source else None, transport_world)
        if not source:
            handoffs = peer

        steps = []

        def step():
            before = dict(calls)
            active = engine.context.request_ids[: engine.context.total_request_count].tolist()
            engine.step_modern()
            steps.append(
                (
                    tuple(active),
                    calls["fixed"] - before["fixed"],
                    calls["varlen"] - before["varlen"],
                )
            )

        futures = {}
        for request_id in (101, 102):
            metadata, state = handoffs[request_id]
            pending, future = complete_transfer(
                engine,
                metadata,
                prompts[request_id],
                sampling(12),
                transport_world,
                request_id=request_id,
            )
            if source:
                # Settle this push before the next one; `complete_transfer` checks the newest.
                assert engine._poll_pending_kv_pushes() == 1
            else:
                assert_import_equal(engine, pending, state, len(prompts[request_id]))
                admit_import(engine)
                futures[request_id] = future
                if request_id == 101:
                    # Steady decode before the next import arrives.
                    for _ in range(3):
                        step()
        if not source:
            for _ in range(256):
                if all(future.done() for future in futures.values()):
                    break
                step()
            for request_id, future in futures.items():
                result = future.result()
                assert list(result.generated_tokens) == expected[request_id], request_id
                lengths = result.acceptance_step_lengths
                assert lengths[0] == 1 and sum(lengths) == len(result.generated_tokens)
            decode_steps = [s for s in steps if s[0]]
            assert decode_steps
            assert all(fixed == 1 and varlen == 0 for _, fixed, varlen in decode_steps), steps
            # The step after 102's admission ran with both requests on the fused graph.
            assert any(set(active) == {101, 102} for active, _, _ in decode_steps)
            accepted = sum(
                sum(futures[r].result().acceptance_step_lengths)
                - len(futures[r].result().acceptance_step_lengths)
                for r in futures
            )
            print(
                "DISAGG_FUSED_STATS",
                dict(
                    decode_steps=len(decode_steps),
                    fixed=calls["fixed"],
                    varlen=calls["varlen"],
                    accepted_drafts=accepted,
                ),
            )
            assert_released(engine)
        dist.barrier(group=transport_world)
        if source:
            for request_id in (101, 102):
                engine.release_handoff_blocks(request_id)
            assert_released(engine)
