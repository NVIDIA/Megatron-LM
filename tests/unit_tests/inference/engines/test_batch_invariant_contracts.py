# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Output, terminal, residency, and explicit unsupported BI contracts."""

from functools import partial

import pytest
import torch

from megatron.core.inference.config import KVCacheManagementMode as KVMode
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.inference.engines import batch_invariant_test_utils as fixture

pytestmark = pytest.mark.single_rank


@pytest.mark.parametrize(
    "invalid,reason",
    [
        ({"params_dtype": torch.float16}, "BF16 model parameters"),
        ({"flash_attention_version": 2}, "flash-attention-version 3 or 4"),
        ({"context_parallel_size": 2, "cp_comm_type": "p2p"}, "cp_comm_type='all_gather'"),
        ({"attention_dropout": 0.1}, "does not support attention dropout"),
    ],
)
def test_batch_invariant_support_boundary(invalid, reason):
    # Negative support-only: deliberately no model execution or positive pair credit.
    kwargs = dict(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        batch_invariant_mode=True,
        params_dtype=torch.bfloat16,
        attention_backend=AttnBackend.flash,
        flash_attention_version=3,
        attention_dropout=0.0,
    )
    kwargs.update(invalid)
    with pytest.raises(AssertionError, match=reason):
        TransformerConfig(**kwargs)


def test_batch_invariant_rejects_flashinfer_rope():
    # Main rejects this numerical path; it is no longer a supported positive pair.
    case = fixture.Case("fused-rope", context={"use_flashinfer_fused_rope": True})
    with fixture.invariant_runtime(case) as (backend, version):
        with pytest.raises(ValueError, match="does not support FlashInfer fused RoPE"):
            fixture.build_engine(case, backend, version)


def _check_output_contract(run, output):
    options = dict(top_n_logprobs=3)
    if output == "skip-prompt":
        options["skip_prompt_log_probs"] = True
    if output == "total-length":
        options.update(num_tokens_to_generate=None, num_tokens_total=23)
    if output == "bos":
        options["add_BOS"] = True
    with pytest.MonkeyPatch.context() as patch:
        if output == "bos":
            original_prompt = fixture.target_prompt
            patch.setattr(
                fixture, "target_prompt", lambda n: " ".join(map(str, original_prompt(n)))
            )
        reference = run("solo", sampling=options)
        actual = run("back", sampling=options)
        fixture.assert_same_target(reference, actual)
        request = actual[0]
        assert request.succeeded() and request.generated_length == 6
        assert len(request.generated_tokens) == len(request.generated_log_probs) == 6
        assert len(request.generated_top_n_logprobs) == 6
        assert all(len(row) == 3 for row in request.generated_top_n_logprobs)
        assert [step["token"] for step in actual[1].sample_steps] == request.generated_tokens
        for token, score, top_n in zip(
            request.generated_tokens, request.generated_log_probs, request.generated_top_n_logprobs
        ):
            assert top_n[str(token)] == score
        if output == "skip-prompt":
            assert not request.prompt_log_probs and not request.prompt_top_n_logprobs
        else:
            assert len(request.prompt_log_probs) == len(request.prompt_tokens) - 1
            assert len(request.prompt_top_n_logprobs) == len(request.prompt_tokens) - 1
        if output == "bos":
            assert request.prompt_tokens[0] == 1 and len(request.prompt_tokens) == 18
        if output == "total-length":
            assert len(request.prompt_tokens) + request.generated_length == 23
        assert actual[1].sample_steps[0]["requests"] == 65


def test_batch_invariant_output_contract():
    # Output forms are request options, so every form runs on one engine.
    case = fixture.Case("output")
    with fixture.invariant_runtime(case) as (backend, version):
        engine = fixture.new_engine(case, backend, version)
        run = partial(fixture.run_order, case, backend, version, engine=engine)
        for output in ("top-n", "skip-prompt", "total-length", "bos"):
            with fixture.labeled(output):
                _check_output_contract(run, output)


def _check_terminal_contract(run, options, baseline, terminal):
    skip_prompt = options["skip_prompt_log_probs"]
    tokens = baseline[0].generated_tokens
    # Stop words match the text, so the stop-prefix token's text must not occur earlier.
    prefix = next(
        (i for i in range(1, len(tokens)) if str(tokens[i]) not in " ".join(map(str, tokens[:i]))),
        None,
    )
    if terminal == "stop-prefix":
        assert prefix is not None, "need a real later token with no earlier stop match"
    if terminal == "eos":
        params = dict(termination_id=tokens[0])
    else:
        # A stop is derived from an unmodified real greedy forward, never by
        # replacing model logits or forcing the sampler's returned token.
        stop = tokens[prefix : prefix + 1] if terminal == "stop-prefix" else tokens[:2]
        params = dict(
            stop_words=[" ".join(map(str, stop))], detokenize_stop_sequence=terminal == "stop-kept"
        )
    reference = run("solo", sampling={**options, **params})
    actual = run("back", sampling={**options, **params})
    fixture.assert_same_target(reference, actual)
    fixture.assert_same_target(baseline, actual, require_trajectory=False)
    expected_count = {"eos": 1, "stop-kept": 2, "stop-trimmed": 0, "stop-prefix": prefix}[terminal]
    assert actual[0].succeeded() and len(actual[0].generated_tokens) == expected_count
    assert len(actual[0].generated_log_probs or []) == expected_count
    for field in ("generated_tokens", "generated_log_probs", "generated_top_n_logprobs"):
        assert getattr(actual[0], field) == getattr(baseline[0], field)[:expected_count]
    for field in ("prompt_log_probs", "prompt_top_n_logprobs"):
        assert getattr(actual[0], field) == getattr(baseline[0], field)
        assert len(getattr(actual[0], field) or []) == (0 if skip_prompt else 16)
    terminal_length = 1 if terminal == "eos" else prefix + 1 if terminal == "stop-prefix" else 2
    sampled = [step["token"] for step in actual[1].sample_steps]
    assert sampled[:terminal_length] == tokens[:terminal_length]
    assert actual[1].sample_steps[0]["requests"] == 65


def test_batch_invariant_terminal_contract():
    # Terminal conditions are request options, so every case runs on one engine, and the
    # cases of one skip-prompt setting share its unterminated baseline.
    case = fixture.Case("terminal")
    with fixture.invariant_runtime(case) as (backend, version):
        engine = fixture.new_engine(case, backend, version)
        run = partial(fixture.run_order, case, backend, version, engine=engine)
        for skip_prompt in (False, True):
            options = dict(top_n_logprobs=3, skip_prompt_log_probs=skip_prompt)
            with fixture.labeled(f"baseline, skip_prompt={skip_prompt}"):
                baseline = run("solo", sampling=options)
                assert len(baseline[0].generated_tokens) == 6
            for terminal in ("eos", "stop-kept", "stop-trimmed", "stop-prefix"):
                with fixture.labeled(f"{terminal}, skip_prompt={skip_prompt}"):
                    _check_terminal_contract(run, options, baseline, terminal)


# PERSIST never reads static_kv_memory_pointers, and OFFLOAD requires them.
@pytest.mark.parametrize(
    "mode,static_pointers",
    [
        (KVMode.PERSIST, False),
        (KVMode.OFFLOAD, True),
        (KVMode.RECOMPUTE, False),
        (KVMode.RECOMPUTE, True),
    ],
)
def test_batch_invariant_suspend_resume(mode, static_pointers):
    # Production RL validation rejects OFFLOAD without persistent graph pointers.
    uses_uvm = static_pointers and mode == KVMode.RECOMPUTE
    case = fixture.Case(
        "suspend",
        context={
            "kv_cache_management_mode": mode,
            "static_kv_memory_pointers": static_pointers,
            "unified_memory_level": int(uses_uvm),
            "num_cuda_graphs": 4,
            "max_tokens": 128,
        },
    )
    forwards = []
    with (
        fixture.invariant_runtime(case) as (backend, version),
        pytest.MonkeyPatch.context() as patch,
    ):
        # The resumed run differs from the reference only in its requests and the suspension
        # its step wrapper adds, so both run on one engine.
        engine = fixture.new_engine(case, backend, version)
        reference = fixture.run_order(case, backend, version, "solo", engine=engine)
        original = engine.step_modern
        context = engine.context
        suspended = False
        resumed = False

        def active_ids():
            active = context.request_ids[context.paused_request_count : context.total_request_count]
            return tuple(map(int, active.tolist()))

        def observe_forward():
            ids = active_ids()
            if fixture.TARGET in ids and context.is_decode_only():
                forwards.append((resumed, ids))

        engine._bi_after_forward = observe_forward

        def step(*args, **kwargs):
            nonlocal resumed, suspended
            result = original(*args, **kwargs)
            if not suspended and forwards and fixture.TARGET in engine.requests:
                request = engine.get_request(fixture.TARGET)
                if len(request.generated_tokens or []) >= 2:
                    before = tuple(request.generated_tokens)
                    live = forwards[-1][1]
                    assert fixture.TARGET in live and set(live) - {fixture.TARGET}
                    assert set(active_ids()) - {fixture.TARGET}
                    pointer = context.memory_buffer.data_ptr()
                    record = engine.requests[fixture.TARGET].record
                    segments = len(record.requests)
                    target_idx = int((context.request_ids == fixture.TARGET).nonzero()[0])
                    block = int(context.request_to_kv_block_ids[target_idx, 0])
                    stored = len(request.prompt_tokens) + len(before) - 1
                    kv = context.memory_buffer[:, :, block, :stored].cpu().clone()
                    physical = torch.cuda.mem_get_info()[0]
                    engine.suspend()
                    torch.cuda.synchronize()
                    suspended_free = torch.cuda.mem_get_info()[0]
                    assert not context.is_tensor_state_allocated
                    if mode == KVMode.OFFLOAD:
                        assert context._uses_torch_memory_saver
                        assert suspended_free > physical
                        print("BI_OFFLOAD_WITNESS", block, stored, suspended_free)
                    if mode == KVMode.RECOMPUTE:
                        assert len(record.requests) == segments + 1
                    engine.resume()
                    resumed = True
                    merged = record.merge()
                    assert tuple(merged.generated_tokens or []) == before
                    if mode == KVMode.RECOMPUTE:
                        assert fixture.TARGET in engine.waiting_request_ids
                        assert not engine.get_request(fixture.TARGET).generated_tokens
                    else:
                        assert torch.equal(context.memory_buffer[:, :, block, :stored].cpu(), kv)
                    if static_pointers or mode == KVMode.PERSIST:
                        assert context.memory_buffer.data_ptr() == pointer
                    print("BI_RESIDENCY_WITNESS", mode.value, live, len(before))
                    suspended = True
            return result

        patch.setattr(engine, "step_modern", step)
        actual = fixture.run_order(case, backend, version, "back", engine=engine)
        fixture.assert_same_target(reference, actual)
        decode_steps = [step for step in actual[1].steps if step["decode"]]
        assert len(forwards) == len(decode_steps), "missing target residency forward observation"
        assert any(
            resumed and step["replay"] and step["captured_graphs"]
            for (resumed, _), step in zip(forwards, decode_steps)
        ), "no target-owned resumed replay with captured backend provenance"
