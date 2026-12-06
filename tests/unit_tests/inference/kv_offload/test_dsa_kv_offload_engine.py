# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The dynamic engine with the DSA K/V offload (``dsa_kv_offload``) reproduces the engine without
it, bit for bit, across parallel layouts, CUDA graphs, MTP and MXFP8.

Uses the small hybrid DSA model and request schedule of ``test_dsa_gqa_tensor_parallel``: prompts
longer than the top-k, a request arriving during decode (a mixed step), greedy decoding with
prompt and generated log-probs. Each case serves the same model in the same layout with the
offload off, off again (to measure the layout's own run-to-run determinism) and on; with
deterministic selection the offload must match exactly whenever the two plain runs do. A tight
variant (hot buffers at the (1 + k) * top-k minimum and at most 64 misses filled per request and
layer) forces evictions and direct host reads inside the engine.

The default selection is a CI-sized subset (one case per failure mode: CUDA graphs, hot-buffer
eviction and overflow, TP+SP, an idle EP rank, MTP, MCore MXFP8) plus the lifecycle cases; the
full layout matrix runs with ``-m dsa_kv_offload_matrix``.
"""

import types
from dataclasses import astuple

import pytest
import torch

from megatron.core.inference.kv_offload import dsa_kv_offload
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.tuning.policy import set_deterministic_mode
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.experimental_attention_variant import (
    test_dsa_gqa_tensor_parallel as tp,
)

pytestmark = [*tp.pytestmark[:2], pytest.mark.launch_on_gb200]

MATRIX = pytest.mark.dsa_kv_offload_matrix


@pytest.fixture(autouse=True)
def _full_matrix_on_request(request):
    """Run the full layout matrix only when ``-m dsa_kv_offload_matrix`` selects it."""
    if request.node.get_closest_marker("dsa_kv_offload_matrix") and "dsa_kv_offload_matrix" not in (
        request.config.getoption("markexpr") or ""
    ):
        pytest.skip("full DSA K/V offload matrix: run with -m dsa_kv_offload_matrix")


Layout = tp.Layout
TIGHT = dict(
    dsa_kv_offload_hot_multiplier=3,
    dsa_kv_offload_hot_multiplier_first=3,
    dsa_kv_offload_max_misses=64,
)

CASES = [
    pytest.param(Layout(), False, False, {}, id="tp1-eager", marks=MATRIX),
    pytest.param(Layout(), True, False, {}, id="tp1-cuda_graphs"),
    pytest.param(Layout(), True, False, TIGHT, id="tp1-cuda_graphs-tight"),
    pytest.param(Layout(tp=2, sequence_parallel=True), True, False, {}, id="tp2-sp"),
    pytest.param(
        Layout(tp=2, sequence_parallel=True, moe=True, etp=2, nvls=True),
        True,
        False,
        {},
        id="moe-tp2-etp2-sp-nvls",
        marks=MATRIX,
    ),
    pytest.param(
        Layout(tp=2, sequence_parallel=True, moe=True, etp=2, nvls=False),
        True,
        False,
        {},
        id="moe-tp2-etp2-sp-nccl",
        marks=MATRIX,
    ),
    pytest.param(
        Layout(moe=True, ep=2, dispatcher="nvls"),
        True,
        False,
        {},
        id="moe-ep2-dp2-nvls",
        marks=MATRIX,
    ),
    pytest.param(
        Layout(moe=True, ep=2, dispatcher="nvls", idle_ep_rank=True),
        True,
        False,
        {},
        id="moe-ep2-idle_rank-nvls",
    ),
    pytest.param(
        Layout(moe=True, ep=4, dispatcher="nvls"), True, False, {}, id="moe-ep4-nvls", marks=MATRIX
    ),
    pytest.param(
        Layout(moe=True, ep=4, dispatcher="nvls", mtp=True, accept_drafts=True),
        True,
        True,
        {},
        id="mxfp8-mtp-moe-ep4-nvls-accepted",
        marks=MATRIX,
    ),
    pytest.param(
        Layout(mtp=True, accept_drafts=True), True, False, {}, id="mtp-tp1-accepted", marks=MATRIX
    ),
    pytest.param(
        Layout(mtp=True, accept_drafts=True), True, False, TIGHT, id="mtp-tp1-accepted-tight"
    ),
    pytest.param(Layout(mtp=True), True, False, {}, id="mtp-tp1-rejected", marks=MATRIX),
    pytest.param(
        Layout(tp=2, sequence_parallel=True, mtp=True, accept_drafts=True),
        True,
        False,
        {},
        id="mtp-tp2-sp-accepted",
        marks=MATRIX,
    ),
    pytest.param(
        Layout(moe=True, ep=2, dispatcher="nvls", idle_ep_rank=True, mtp=True, accept_drafts=True),
        True,
        False,
        {},
        id="mtp-moe-ep2-idle_rank-accepted",
        marks=MATRIX,
    ),
    pytest.param(Layout(moe=True), False, True, {}, id="mxfp8-moe-tp1-eager", marks=MATRIX),
    pytest.param(Layout(moe=True), True, True, {}, id="mxfp8-moe-tp1-cuda_graphs"),
    pytest.param(
        Layout(moe=True, mtp=True, accept_drafts=True),
        True,
        True,
        TIGHT,
        id="mxfp8-mtp-moe-tp1-tight",
        marks=MATRIX,
    ),
]


def _key(served):
    return {
        rid: (tuple(r.generated_tokens), tuple(r.generated_log_probs), tuple(r.prompt_log_probs))
        for rid, r in served.items()
    }


def _first_difference(a, b):
    for rid in a:
        if a[rid] != b.get(rid):
            return rid
    return None


@pytest.mark.parametrize("layout, cuda_graphs, mxfp8, offload", CASES)
def test_offload_matches_no_offload(
    tmp_path_dist_ckpt, monkeypatch, layout, cuda_graphs, mxfp8, offload
):
    tp._skip_without_backend("flashinfer", layout.index_key_dtype)
    if Utils.world_size % max(layout.tp, layout.ep) or Utils.world_size < max(layout.tp, layout.ep):
        pytest.skip("ranks do not split into the layout")
    instances = []
    init = dsa_kv_offload.DSAKVOffload.__init__

    def recording_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(dsa_kv_offload.DSAKVOffload, "__init__", recording_init)
    set_deterministic_mode(True)
    try:
        prompts = tp._prompts()
        Utils.initialize_model_parallel(
            layout.tp,
            1,
            expert_model_parallel_size=layout.ep,
            expert_tensor_parallel_size=layout.etp,
        )
        runs = {}
        for arm in ("off", "off2", "on"):
            # A fresh model (same seed, same weights) per serve: CUDA graphs are bound to a context.
            model_parallel_cuda_manual_seed(
                123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
            )
            torch.manual_seed(123)
            config = tp._config(layout, cuda_graphs, mxfp8=mxfp8)
            model = tp._model(config)
            if mxfp8:
                quantize_model_to_mxfp8(model, backend="triton")
                stored = [
                    value
                    for module in model.modules()
                    for value in vars(module).values()
                    if isinstance(value, MXFP8Tensor)
                ]
                assert stored, "MXFP8 weight storage is not in use"
            extra = {}
            if arm == "on":
                extra = dict(dsa_kv_offload=True, dsa_kv_offload_host_gb=1.0, **offload)
            runs[arm] = _key(
                tp._serve(model, config, prompts, "flashinfer", cuda_graphs, layout, **extra)
            )
            del model
        assert len(instances) == 1
        stats = instances[0].stats_dict()
        print(f"{layout} graphs={cuda_graphs} mxfp8={mxfp8} {offload}: offload stats {stats}")
        assert stats["union_rows"] > 0 or not runs["on"], "the offload decode path never ran"
        if offload:
            assert stats["misses"] > 0
        deterministic = runs["off"] == runs["off2"]
        print(f"plain runs identical: {deterministic}")
        if deterministic:
            diff = _first_difference(runs["off"], runs["on"])
            assert diff is None, f"request {diff}: {runs['off'][diff]} != {runs['on'].get(diff)}"
        else:
            pytest.xfail("this layout is not run-to-run deterministic without the offload")
    finally:
        set_deterministic_mode(None)
        for inst in instances:
            inst.close()
        Utils.destroy_model_parallel()


# ------------------------------------------------------------------ engine lifecycle with the offload
def _fresh_model(layout, cuda_graphs, mxfp8=False):
    model_parallel_cuda_manual_seed(
        123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
    )
    torch.manual_seed(123)
    config = tp._config(layout, cuda_graphs, mxfp8=mxfp8)
    return tp._model(config), config


def _prompts_of(lengths, shared_prefix=0, seed=11):
    g = torch.Generator().manual_seed(seed)
    prefix = torch.randint(tp.VOCAB_SIZE, (shared_prefix,), generator=g)
    return [
        torch.cat((prefix, torch.randint(tp.VOCAB_SIZE, (n - shared_prefix,), generator=g)))
        for n in lengths
    ]


@pytest.fixture
def offload_instances(monkeypatch):
    instances = []
    init = dsa_kv_offload.DSAKVOffload.__init__

    def recording_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(dsa_kv_offload.DSAKVOffload, "__init__", recording_init)
    set_deterministic_mode(True)
    Utils.initialize_model_parallel(1, 1)
    yield instances
    set_deterministic_mode(None)
    for inst in instances:
        inst.close()
    Utils.destroy_model_parallel()


def _compare_off_on(prompts, cuda_graphs, overrides, offload=None, instances=None):
    runs = {}
    for arm in ("off", "off2", "on"):
        model, config = _fresh_model(Layout(), cuda_graphs)
        extra = dict(overrides)
        if arm == "on":
            extra.update(dsa_kv_offload=True, dsa_kv_offload_host_gb=1.0, **(offload or {}))
        runs[arm] = _key(
            tp._serve(model, config, prompts, "flashinfer", cuda_graphs, Layout(), **extra)
        )
        del model
    assert runs["off"] == runs["off2"], "the plain engine is not run-to-run deterministic here"
    diff = _first_difference(runs["off"], runs["on"])
    assert diff is None, f"request {diff} differs with the offload"
    if instances is not None:
        print("offload stats", instances[-1].stats_dict())
    return runs


@pytest.mark.parametrize("prefix_caching", [False, True], ids=["no_prefix_cache", "prefix_cache"])
def test_chunked_prefill_and_prefix_caching(offload_instances, prefix_caching):
    """Chunked prefill (512-token steps: the 1100-token prompt's later chunks stage its earlier
    chunks' K/V history) and prefix caching (prompts sharing a 512-token prefix reuse its host
    blocks) match the engine without the offload."""
    tp._skip_without_backend("flashinfer")
    prompts = _prompts_of((700, 600, 1100), shared_prefix=512 if prefix_caching else 0)
    overrides = dict(enable_chunked_prefill=True, max_tokens=512)
    if prefix_caching:
        overrides.update(enable_prefix_caching=True)
    _compare_off_on(prompts, cuda_graphs=True, overrides=overrides, instances=offload_instances)
    stats = offload_instances[-1].stats_dict()
    assert stats["stage_tokens_peak"] >= 1024  # a later chunk staged its earlier chunks


@pytest.mark.parametrize("paused_limit", [0, 5], ids=["evict", "pause"])
def test_pause_and_evict_match(offload_instances, monkeypatch, paused_limit):
    """With the same small number of usable blocks in both engines (the rest held back), requests
    crossing block boundaries in decode are paused (paused_limit > 0) or evicted and re-prefilled
    (0); the offload engine's tokens and log-probs match the plain engine's."""
    tp._skip_without_backend("flashinfer")
    from megatron.core.inference.contexts import dynamic_context as dcm
    from megatron.core.inference.contexts import kv_block_allocator as kba

    usable = 7
    init = kba.KVBlockAllocator.__init__
    events = {"paused": 0, "evicted": 0}

    def tight_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        # At most usable - 2 (the allocator's own invariant, on the blocks left usable).
        self.paused_limit = paused_limit
        self._held = self.allocate_memory_blocks(self.pool_avail - usable)

    reset = kba.KVBlockAllocator.reset

    def tight_reset(self, *args, **kwargs):
        reset(self, *args, **kwargs)
        self._held = self.allocate_memory_blocks(self.pool_avail - usable)

    evict = dcm.DynamicInferenceContext.evict_overflow_paused_requests

    def counting_evict(self, *args, **kwargs):
        if self.paused_request_count:
            events["paused"] += 1
        out = evict(self, *args, **kwargs)
        if out is not None and len(out):
            events["evicted"] += len(out)
        return out

    monkeypatch.setattr(kba.KVBlockAllocator, "__init__", tight_init)
    monkeypatch.setattr(kba.KVBlockAllocator, "reset", tight_reset)
    monkeypatch.setattr(
        dcm.DynamicInferenceContext, "evict_overflow_paused_requests", counting_evict
    )
    # Prompts end just before a block boundary, so decode needs new blocks.
    prompts = _prompts_of((508, 252, 1020))
    _compare_off_on(prompts, cuda_graphs=False, overrides={}, instances=offload_instances)
    print(f"paused_limit={paused_limit}: {events}")
    assert events["paused"] > 0
    if paused_limit == 0:
        assert events["evicted"] > 0


@pytest.mark.parametrize(
    "mode, cuda_graphs",
    # OFFLOAD re-captures CUDA graphs on resume, which the engine cannot do with requests resident
    # (with or without the K/V offload), so it runs eagerly here.
    [("persist", True), ("offload", False), ("recompute", True)],
)
def test_suspend_resume_mid_decode(offload_instances, mode, cuda_graphs):
    """Suspend and resume the engine (``kv_cache_management_mode``) in the middle of decode: the
    host pool stays mapped, the hot-buffer state is invalidated (or reset for recompute), and the
    outputs match the plain engine's through the same suspend/resume."""
    tp._skip_without_backend("flashinfer")
    from megatron.core.inference.config import KVCacheManagementMode
    from megatron.core.inference.engines import dynamic_engine as de_mod

    prompts = tp._prompts()
    step_modern = de_mod.DynamicInferenceEngine.step_modern
    calls = {"n": 0}

    def suspending_step(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 4:
            self.suspend()
            self.resume()
        return step_modern(self, *args, **kwargs)

    de_mod.DynamicInferenceEngine.step_modern = suspending_step
    try:
        runs = {}
        for arm in ("off", "on"):
            calls["n"] = 0
            model, config = _fresh_model(Layout(), cuda_graphs=cuda_graphs)
            extra = dict(kv_cache_management_mode=KVCacheManagementMode(mode))
            if arm == "on":
                extra.update(dsa_kv_offload=True, dsa_kv_offload_host_gb=1.0)
            runs[arm] = _key(
                tp._serve(model, config, prompts, "flashinfer", cuda_graphs, Layout(), **extra)
            )
            del model
    finally:
        de_mod.DynamicInferenceEngine.step_modern = step_modern
    diff = _first_difference(runs["off"], runs["on"])
    assert diff is None, f"request {diff} differs with the offload after a {mode} suspend"


@pytest.mark.parametrize(
    "admission, mtp",
    [(True, True), (False, False), (False, True)],
    ids=["admission-mtp", "no_admission-no_mtp", "no_admission-mtp"],
)
def test_small_pool_makes_progress(offload_instances, monkeypatch, admission, mtp):
    """A 16-32 block host pool serves eight requests that need about 70 blocks at their final
    lengths. With admission control (the default) requests wait until the pool can hold every
    resident request at its final length, so none is ever paused. Without it, the offload's
    retention policy (paused requests keep their host blocks, less a reserve for one decode step
    of every request) must still make progress: whenever every active request pauses at once,
    the reserve lets them resume or eviction frees blocks. (Regression: retaining up to the
    whole pool left every request paused with MTP's two-block lookahead.)"""
    tp._skip_without_backend("flashinfer")
    from megatron.core.inference.config import InferenceConfig
    from megatron.core.inference.contexts import DynamicInferenceContext
    from megatron.core.inference.contexts import dynamic_context as dcm
    from megatron.core.inference.engines import DynamicInferenceEngine
    from megatron.core.inference.inference_request import DynamicInferenceRequest
    from megatron.core.inference.kv_offload.context import DSAKVOffloadManager
    from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
        GPTInferenceWrapper,
    )
    from megatron.core.inference.sampling_params import SamplingParams
    from megatron.core.inference.text_generation_controllers.text_generation_controller import (
        TextGenerationController,
    )

    events = {"paused": 0, "evicted": 0}
    evict = dcm.DynamicInferenceContext.evict_overflow_paused_requests

    def counting_evict(self, *args, **kwargs):
        if self.paused_request_count:
            events["paused"] += 1
        out = evict(self, *args, **kwargs)
        if out is not None and len(out):
            events["evicted"] += len(out)
        return out

    monkeypatch.setattr(
        dcm.DynamicInferenceContext, "evict_overflow_paused_requests", counting_evict
    )
    if not admission:
        monkeypatch.setattr(DSAKVOffloadManager, "admits", lambda self, req: True)
    layout = Layout(mtp=mtp, accept_drafts=mtp)
    model, config = _fresh_model(layout, cuda_graphs=False)

    def make_context(host_gb):
        return DynamicInferenceContext(
            model_config=config,
            inference_config=InferenceConfig(
                max_sequence_length=4096,
                max_requests=4,
                max_tokens=2048,
                block_size_tokens=256,
                buffer_size_gb=0.2,
                unified_memory_level=0,
                materialize_only_last_token_logits=False,
                use_flashinfer_fused_rope=False,
                dsa_backend="flashinfer",
                num_speculative_tokens=2 if mtp else 0,
                dsa_kv_offload=True,
                dsa_kv_offload_host_gb=host_gb,
                dsa_kv_offload_hot_multiplier=3 if mtp else 1,
                dsa_kv_offload_hot_multiplier_first=3 if mtp else 1,
                # A chunked re-prefill stages its history beside new prompts (the default
                # covers max_sequence_length; this pool is too small for it).
                dsa_kv_offload_stage_tokens=4096 if mtp else 8192,
                # An evicted request re-prefills prompt + generated tokens (> max_tokens here).
                enable_chunked_prefill=True,
            ),
        )

    # Size the host pool to 32 blocks (the VMM page alignment may round it down to 16).
    probe = make_context(1.0)
    block_bytes = probe.kv_offload.kv_block_bytes
    probe.dsa_kv_offload.close()
    del probe
    context = make_context(32.5 * block_bytes / 1024**3)
    allocator = context.kv_block_allocator
    assert 16 <= allocator.pool_size <= 32, allocator.pool_size
    assert allocator.paused_limit < allocator.pool_size - 2
    controller = TextGenerationController(
        inference_wrapped_model=GPTInferenceWrapper(model, context),
        tokenizer=types.SimpleNamespace(
            vocab_size=tp.VOCAB_SIZE, detokenize=lambda tokens, **kwargs: str(tokens[0])
        ),
    )
    if mtp:
        tp._favor_token_zero(controller)
    engine = DynamicInferenceEngine(controller, context)
    # Prompts that end just before a block boundary; decode grows each by about two blocks.
    GEN = 300
    prompts = _prompts_of([1790, 1785, 1780, 1530, 1525, 1520, 1270, 1275])
    for i, prompt in enumerate(prompts):
        engine._add_request(
            DynamicInferenceRequest(
                request_id=i,
                prompt_tokens=prompt,
                sampling_params=SamplingParams(
                    num_tokens_to_generate=GEN, termination_id=-1, top_k=1, return_log_probs=True
                ),
            )
        )
    finished, steps = {}, 0
    while engine.has_unfinished_requests():
        for request in engine.step_modern()["finished_requests"]:
            finished[request.request_id] = request
        steps += 1
        assert steps < 3000, (
            f"the engine stopped making progress: finished {sorted(finished)}, active "
            f"{context.total_request_count - context.paused_request_count}, paused "
            f"{context.paused_request_count}, waiting {len(engine.waiting_request_ids)}, free "
            f"{allocator.pool_avail}, events {events}"
        )
    tp._release_inference_buffers()
    assert sorted(finished) == list(range(len(prompts)))
    assert all(len(r.generated_tokens) == GEN for r in finished.values())
    waits = context.kv_offload.admission_waits
    print(
        f"admission={admission} mtp={mtp}: paused limit {allocator.paused_limit} of "
        f"{allocator.pool_size}: {events}, admission waits {waits}"
    )
    if admission:
        assert events["paused"] == 0 and waits > 0
    else:
        assert events["paused"] > 0


def test_nvfp4_index_keys_within_tolerance(offload_instances):
    """NVFP4 index keys are rejected in deterministic mode (tied NVFP4 scores make the top-k
    run-dependent), so the offload is compared with a tolerance: the offload engine must agree
    with the plain engine as closely as the plain engine agrees with itself (tokens of most
    requests identical, generated log-probs within a small mean difference on the common
    prefix)."""
    tp._skip_without_backend("flashinfer", "nvfp4")
    set_deterministic_mode(None)
    layout = Layout(index_key_dtype="nvfp4")
    prompts = tp._prompts()
    runs = {}
    for arm in ("off", "off2", "on"):
        model, config = _fresh_model(layout, cuda_graphs=True)
        extra = {}
        if arm == "on":
            extra = dict(dsa_kv_offload=True, dsa_kv_offload_host_gb=1.0)
        runs[arm] = tp._serve(model, config, prompts, "flashinfer", True, layout, **extra)
        del model
    assert offload_instances and offload_instances[-1].stats_dict()["union_rows"] > 0

    def agreement(a, b):
        same, dlogp = 0, []
        for rid, ra in a.items():
            rb = b[rid]
            ta, tb = list(ra.generated_tokens), list(rb.generated_tokens)
            same += ta == tb
            n = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), len(ta))
            dlogp += [
                abs(x - y) for x, y in zip(ra.generated_log_probs[:n], rb.generated_log_probs[:n])
            ]
        return same / len(a), (sum(dlogp) / len(dlogp) if dlogp else 0.0)

    base_same, base_dlogp = agreement(runs["off"], runs["off2"])
    same, dlogp = agreement(runs["off"], runs["on"])
    print(
        f"nvfp4: off/off2 same {base_same:.2f} dlogp {base_dlogp:.4f}; off/on {same:.2f} {dlogp:.4f}"
    )
    assert same >= min(base_same, 2 / 3)
    assert dlogp <= max(2 * base_dlogp, 0.02)
