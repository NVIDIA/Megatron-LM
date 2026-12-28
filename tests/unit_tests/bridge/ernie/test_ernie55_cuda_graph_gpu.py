# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_cuda_graph_gpu.py
# Source license: Apache-2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Validate H-layer CUDA graph replay at CP2 and CP4 on four GPUs.

Compare eager and replay gradients, new packed rows, rejected layouts, VHA mixing
and RoPE cache eviction. Set ERNIE55_GPU_STRICT=1 to require all kernel dependencies."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import logging
import os

import pytest
import torch

from tests.unit_tests.bridge.ernie.ernie55_test_utils import (
    GraphRecord,
    assert_all_ranks,
    capture_graphs,
    compare_graph_tensors,
    compare_mhc_gate_samples,
    eager_wrappers,
    graph_model_config,
    graph_row,
    missing_graph_dependencies,
    release_graphs,
    run_graph_wrapper,
    skip_unavailable_gpu,
)
from tests.unit_tests.test_utilities import Utils

logger = logging.getLogger(__name__)

_STRICT = os.environ.get("ERNIE55_GPU_STRICT") == "1"
_WORLD_SIZE = 4

pytestmark = [
    pytest.mark.unit,
    pytest.mark.run_only_on("GPU"),
    pytest.mark.skipif(
        not torch.cuda.is_available() and not _STRICT,
        reason="the ERNIE 5.5 CUDA graph GPU tests need CUDA devices",
    ),
]

_LOCAL_ROWS = 1024
_STREAMS = 4
_VOCAB = 512
_SEED = 1234


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


@dataclasses.dataclass
class _Setup:
    cp: int
    cp_group: object
    cp_rank: int


@pytest.fixture(scope="module")
def distributed():
    """Share the test session's default process group and run capture on a side stream."""
    missing = missing_graph_dependencies(_WORLD_SIZE, require_hadamard=False)
    if missing:
        skip_unavailable_gpu("the ERNIE 5.5 CUDA graph GPU tests need " + "; ".join(missing))
    # Recreating WORLD in another module can reuse stale rendezvous keys. The
    # session fixture in tests/unit_tests/conftest.py tears it down after all modules.
    Utils.initialize_distributed()
    # Eager AccumulateGrad nodes and graph capture must share a non-default stream.
    # A backward wait on the legacy default stream fails during CUDA graph capture.
    with torch.cuda.stream(torch.cuda.Stream()):
        yield


@pytest.fixture(scope="module", params=[2, 4], ids=["cp2", "cp4"])
def cp_setup(request, distributed):
    """Megatron-Core's model-parallel state at TP = PP = 1 and the parametrized CP size."""
    from megatron.core import parallel_state

    cp = request.param
    try:
        Utils.initialize_model_parallel(context_parallel_size=cp)
        yield _Setup(
            cp=cp,
            cp_group=parallel_state.get_context_parallel_group(),
            cp_rank=parallel_state.get_context_parallel_rank(),
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.fixture(autouse=True)
def _fresh_dsa_state():
    from megatron.core.transformer.experimental_attention_variant import dsa

    def reset() -> None:
        dsa.DSAIndexerLossLoggingHelper.tracker.clear()
        dsa.DSAIndexerLossAutoScaler.main_loss_backward_scale = None

    reset()
    yield
    reset()


def _build(setup: _Setup, *, documents: int, seed: int = _SEED, **overrides):
    """A one-H-layer ERNIE 5.5 model with H-layer graphs; returns its decoder's H wrapper (weights equal over CP).

    ``overrides`` are further config fields (e.g. ``ernie_vha_batched_mix``).
    """
    import torch.distributed as dist
    import torch.nn.functional as F

    from megatron.bridge.models.ernie.ernie55_config import Ernie55TransformerConfig
    from megatron.bridge.models.ernie.modeling_ernie55 import (
        Ernie55HCAHyperConnectionHybridLayer,
        Ernie55HybridModel,
        ernie55_hybrid_stack_spec,
    )
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    values = graph_model_config(local_rows=_LOCAL_ROWS, streams=_STREAMS)
    values.update(
        num_layers=2,
        csa_compress_ratios=[128, 0],
        context_parallel_size=setup.cp,
        thd_max_packed_sequences=documents,
        activation_func=F.silu,
    )
    values.update(overrides)
    config = Ernie55TransformerConfig(**values)
    config.finalize()
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed, te_rng_tracker=True, force_reset_rng=True)
    model = Ernie55HybridModel(
        config=config,
        hybrid_stack_spec=ernie55_hybrid_stack_spec(config),
        vocab_size=_VOCAB,
        max_sequence_length=_LOCAL_ROWS * setup.cp,
        hybrid_layer_pattern="H-",
        position_embedding_type="none",
    )
    model = model.to(_device()).train()
    wrapper = model.decoder.layers[0]
    assert type(wrapper) is Ernie55HCAHyperConnectionHybridLayer, type(wrapper).__name__
    core = wrapper.inner_layer.self_attention.core_attention
    generator = torch.Generator(device=_device()).manual_seed(seed + 1)
    source = dist.get_global_rank(setup.cp_group, 0)
    with torch.no_grad():
        # Move the sink and the VHA factors away from their init so the comparison exercises them.
        for param, std in (
            (core.attn_sink, 1.0),
            (core.vha_postmix_u, 0.3),
            (core.vha_postmix_v, 0.3),
        ):
            param.copy_(std * torch.randn(param.shape, generator=generator, device=param.device))
        for param in wrapper.parameters():
            dist.broadcast(param.data, src=source, group=setup.cp_group)
    return model, wrapper


def _documents(setup: _Setup, fractions: tuple[float, ...]) -> list[int]:
    """Document lengths of a full row, multiples of 2 * CP (the ERNIE 5.5 padding), the last taking the rest."""
    total, multiple = _LOCAL_ROWS * setup.cp, 2 * setup.cp
    lengths = [
        max(multiple, round(total * fraction / multiple) * multiple) for fraction in fractions
    ]
    return [*lengths, total - sum(lengths)]


def _packed_seq_params(setup: _Setup, document_lengths: list[int]):
    """Packed metadata like ``build_ernie55_thd_cp_batch``'s: one int32 tensor in all four fields, prebuilt routes."""
    from megatron.bridge.models.ernie.modeling_ernie55 import context_parallel
    from megatron.core.packed_seq_params import PackedSeqParams

    cu_seqlens = torch.tensor(
        [0, *itertools.accumulate(document_lengths)], dtype=torch.int32, device=_device()
    )
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens,
        cu_seqlens_kv_padded=cu_seqlens,
        max_seqlen_q=max(document_lengths),
        max_seqlen_kv=max(document_lengths),
        cp_partition_mode="contiguous",
    )
    context_parallel.require_cp_layout_api("tests").prebuild_thd_cp_partition_routes(
        params, setup.cp_group
    )
    return params


def _report(label: str, **metrics) -> None:
    import torch.distributed as dist

    text = ", ".join(
        f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()
    )
    logger.info("[ernie55-cuda-graph-gpu rank %d] %s: %s", dist.get_rank(), label, text)


def _graph_against_eager(
    setup: _Setup, wrapper, captured: GraphRecord, params, *, seed: int, label: str
) -> list[str]:
    """Compare each tensor and verify exactly one replay per graph execution."""
    hidden, grad_output = graph_row(setup, wrapper, seed=seed)
    failures = []

    def run(use_graph):
        before = len(captured.replays)
        with contextlib.nullcontext() if use_graph else eager_wrappers(wrapper):
            result = run_graph_wrapper(wrapper, hidden, grad_output, params)
        if len(captured.replays) - before != int(use_graph):
            failures.append(
                f"{label}: expected {int(use_graph)} graph calls, got {len(captured.replays) - before}"
            )
        return result

    graph, eager, rerun = run(True), run(False), run(False)
    gate_failures, gates = compare_mhc_gate_samples(
        graph,
        eager,
        run_candidate=lambda: run(True),
        run_reference=lambda: run(False),
        cp_group=setup.cp_group,
        label=label,
        report=_report,
    )
    others = [
        {k: v for k, v in sample.items() if k not in gates} for sample in (graph, eager, rerun)
    ]
    return failures + gate_failures + compare_graph_tensors(*others, label, bitwise=())


@pytest.mark.parametrize("documents", [1, 2])
def test_graph_replays_new_rows(cp_setup, documents):
    """Replay different inputs, moving the document boundary on two-document rows."""
    failures = []
    _, wrapper = _build(cp_setup, documents=documents)
    (captured,) = capture_graphs(cp_setup, [wrapper])
    try:
        rows = [((), 21), ((), 22)] if documents == 1 else [((0.3,), 31), ((0.62,), 32)]
        for fractions, seed in rows:
            lengths = _documents(cp_setup, fractions)
            params = _packed_seq_params(cp_setup, lengths)
            label = f"CP{cp_setup.cp}, documents {lengths}, row {seed}"
            failures += _graph_against_eager(
                cp_setup, wrapper, captured, params, seed=seed, label=label
            )
    finally:
        release_graphs([wrapper], [captured])
    assert_all_ranks(failures, f"new rows at CP = {cp_setup.cp}")


def test_graph_rejects_rows_it_cannot_replay(cp_setup):
    """G3: a two-document row raises before the one-document graph runs; rows of its shape still replay."""
    _, wrapper = _build(cp_setup, documents=1)
    (captured,) = capture_graphs(cp_setup, [wrapper])
    failures = []
    try:
        hidden, _ = graph_row(cp_setup, wrapper, seed=41)
        two_documents = _packed_seq_params(cp_setup, _documents(cp_setup, (0.5,)))
        try:
            wrapper(
                hidden_states=hidden.clone().requires_grad_(True), packed_seq_params=two_documents
            )
        except ValueError as error:
            if "thd_max_packed_sequences=1" not in str(error):
                failures.append(f"unexpected error for a two-document row: {error}")
        else:
            failures.append("the one-document graph accepted a two-document row")
        if captured.replays:
            failures.append("the graph ran for a row it cannot replay")
        failures += _graph_against_eager(
            cp_setup,
            wrapper,
            captured,
            _packed_seq_params(cp_setup, _documents(cp_setup, ())),
            seed=42,
            label=f"G3 CP{cp_setup.cp} one document after a rejected row",
        )
    finally:
        release_graphs([wrapper], [captured])
    assert_all_ranks(failures, f"G3 rejected rows at CP = {cp_setup.cp}")


def test_batched_vha_graph_matches_eager(cp_setup, monkeypatch):
    """Check batched dispatch, the matmul reference, then real replay on fresh rows."""
    from tests.unit_tests.bridge.ernie.ernie55_test_utils import record_batched_vha_mixes

    _, wrapper = _build(cp_setup, documents=1, ernie_vha_batched_mix=True)
    core = wrapper.inner_layer.self_attention.core_attention
    params = _packed_seq_params(cp_setup, _documents(cp_setup, ()))
    hidden, grad_output = graph_row(cp_setup, wrapper, seed=51)
    label = f"G5 CP{cp_setup.cp}"
    failures = (
        []
        if core.vha_batched_mix is True
        else [f"{label}: the H core did not take ernie_vha_batched_mix"]
    )
    # Both mixes compute the same output, so the comparisons below cannot show which one ran: count the batched mix's
    # calls against the core's forwards in each phase (the capture's warmup and capture forwards included).
    mixes, forwards = record_batched_vha_mixes(monkeypatch), []
    hook = core.register_forward_hook(lambda module, args, output: forwards.append(1))
    head_shape = (core.vha_postmix_u.size(0), wrapper.config.v_head_dim)

    def check_mixes(phase: str, *, batched: bool) -> None:
        """One batched mix of ``[t, H, D]`` rows per core forward since the last check, or none."""
        expected = len(forwards) if batched else 0
        if (
            not forwards
            or len(mixes) != expected
            or any(shape[1:] != head_shape for shape in mixes)
        ):
            failures.append(
                f"{label} {phase}: batched VHA mixes of rows {mixes} in {len(forwards)} core forwards, expected "
                f"{expected} of rows [t, {head_shape[0]}, {head_shape[1]}]"
            )
        mixes.clear()
        forwards.clear()

    try:
        batched = run_graph_wrapper(wrapper, hidden, grad_output, params)
        check_mixes("eager run", batched=True)
        core.vha_batched_mix = False
        try:
            matmul = run_graph_wrapper(wrapper, hidden, grad_output, params)
            rerun = run_graph_wrapper(wrapper, hidden, grad_output, params)
        finally:
            core.vha_batched_mix = True
        check_mixes("eager runs with the flag cleared", batched=False)
        failures += compare_graph_tensors(batched, matmul, rerun, f"{label} batched vs matmul")
        (captured,) = capture_graphs(cp_setup, [wrapper])
        try:
            check_mixes("capture", batched=True)
            for seed in (52, 53):
                problems = _graph_against_eager(
                    cp_setup,
                    wrapper,
                    captured,
                    params,
                    seed=seed,
                    label=f"{label} batched VHA graph, row {seed}",
                )
                failures += [f"{label} row {seed}: {problem}" for problem in problems]
            check_mixes("eager runs of the graph rows", batched=True)
        finally:
            release_graphs([wrapper], [captured])
    finally:
        hook.remove()
    assert_all_ranks(failures, f"G5 batched VHA at CP = {cp_setup.cp}")


def test_graph_outlives_the_shared_rope_cache(cp_setup):
    """G4: the graph keeps reading a live RoPE table after Megatron-Core's shared RoPE cache drops it."""
    import gc
    import weakref

    from megatron.bridge.models.ernie.modeling_ernie55 import cuda_graph
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding

    _, wrapper = _build(cp_setup, documents=1)
    params = _packed_seq_params(cp_setup, _documents(cp_setup, ()))
    (captured,) = capture_graphs(cp_setup, [wrapper])
    failures = []
    try:
        # Keep only weak references, integer addresses and independent CPU bytes.
        # A detached CUDA view would itself keep the capture's storage alive.
        def snapshot(table):
            return table.detach().to("cpu", copy=True).contiguous().view(torch.uint8)

        tables = [
            (weakref.ref(table), table.data_ptr(), snapshot(table))
            for table in getattr(wrapper, cuda_graph._ROPE_TABLES, {}).values()
        ]
        if not tables:
            failures.append("the capture kept no RoPE table")
        # In training the eager D and MTP layers' lookups evict the H tables from the 32-entry cache; eval CP
        # rebinding and YaRN's constructor clear it. Then hand the freed memory to other tensors.
        RotaryEmbedding.forward.cache_clear()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        shape = (_LOCAL_ROWS * cp_setup.cp, 1, 1, wrapper.config.qk_pos_emb_head_dim)
        garbage = [torch.full(shape, float("nan"), device=_device()) for _ in range(8)]
        for ref, address, original in tables:
            table = ref()
            if table is None:
                failures.append("a RoPE table the graph reads was freed with the shared cache")
            elif table.data_ptr() != address:
                failures.append("the captured RoPE table changed its storage address")
            elif not torch.equal(snapshot(table), original):
                failures.append("the captured RoPE table changed contents after eviction")
            del table
        label = f"G4 CP{cp_setup.cp} after the shared RoPE cache was cleared"
        failures += _graph_against_eager(cp_setup, wrapper, captured, params, seed=51, label=label)
        del garbage
    finally:
        release_graphs([wrapper], [captured])
    if getattr(wrapper, cuda_graph._ROPE_TABLES, None) is not None:
        failures.append("deleting the graph did not release its RoPE tables")
    assert_all_ranks(failures, f"G4 RoPE tables at CP = {cp_setup.cp}")
