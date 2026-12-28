# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_cp_model.py
# Source license: Apache-2.0.

"""Check unaligned packed rows, fp32 mHC streams and D-layer recompute at CP2/CP4.

The CP1 run uses the same padding. The mixed H/D stack shares these row and gradient checks."""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass

import pytest
import torch

from megatron.bridge.models.ernie.ernie55_context_parallel import (
    IGNORE_LABEL,
    build_ernie55_thd_cp_batch,
)
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.experimental_attention_variant import dsa
from tests.unit_tests.bridge.ernie.ernie55_test_utils import (  # noqa: F401
    CPURotaryTorch,
    assert_cp_case,
    cp_results,
    cpu_current_device,
)
from tests.unit_tests.bridge.ernie.test_ernie55_cp import (
    _cpu_pos_emb_on_this_cp_rank,
    _rows_of_rank,
)
from tests.unit_tests.bridge.ernie.test_ernie55_mhc_mtp import (
    VOCAB,
    _build_model,
    _hadamard,
    _LocalLinear,
    _StackNorm,
)

pytestmark = pytest.mark.unit

# D, dense, D, MoE: two D layers whose CP conversions meet hyper-connection streams.
PATTERN = "D-DE"
# Unaligned samples: padded to 2 * CP, their boundaries cut the ranks' contiguous chunks at CP = 2 and 4.
SAMPLE_LENS = (37, 21, 50)
PAD_TOKEN = 0
# At least every remote candidate of the longest padded document: selection is not ranking.
TOPK = 64
# fp32 CP > 1 against fp32 CP = 1 differs only in summation order. Gradients, sums over every row of
# the pack, get a wider bar (the worst measured on CPU was about 1e-5).
ROW_TOL = 2e-5
GRAD_TOL = 1e-4


@dataclass
class _Rank:
    rank: int
    world_size: int


def setup_rank(world_size: int) -> _Rank:
    """The CPU stand-ins the ERNIE 5.5 model needs on a spawned rank (those of ``test_ernie55_mhc_mtp.py``)."""
    from megatron.core.models.common.embeddings import (
        rotary_pos_embedding,
        yarn_rotary_pos_embedding,
    )
    from megatron.core.models.hybrid import hybrid_block
    from megatron.core.tensor_parallel import random as tensor_parallel_random
    from megatron.core.transformer import multi_latent_attention
    from megatron.core.transformer import multi_token_prediction as mtp_module
    from megatron.core.transformer.experimental_attention_variant import absorbed_mla
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4,
    )

    # Router buffers, RoPE tables and the loss trackers are allocated on torch.cuda.current_device();
    # the router's expert-bias update is torch.compile'd, whose device probes need the real device.
    torch.cuda.current_device = cpu_current_device
    rotary_pos_embedding.torch = CPURotaryTorch()
    torch.cuda.is_current_stream_capturing = lambda: False
    dsv4.TELinear = _LocalLinear
    dsv4._q_rms_norm = lambda q, eps: q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
    dsa.rotate_activation = _hadamard
    for module in (absorbed_mla, multi_latent_attention):
        module.TELinear = _LocalLinear
    # HybridStack builds its final norm as TENorm directly, not from the spec.
    hybrid_block.TENorm = _StackNorm
    mtp_module.is_inference_column_parallel_linear = lambda module: False
    # Megatron-Core's hyper-connection forward opens NVTX ranges, which need a CUDA build.
    torch.cuda.nvtx.range = lambda *args, **kwargs: contextlib.nullcontext()
    # The unpacked CP slice of a RoPE table copies through pinned CUDA memory; YaRN builds one at construction.
    for module in (rotary_pos_embedding, yarn_rotary_pos_embedding):
        if hasattr(module, "get_pos_emb_on_this_cp_rank"):
            module.get_pos_emb_on_this_cp_rank = _cpu_pos_emb_on_this_cp_rank
    # Megatron-Core's checkpoint keeps the CUDA RNG state for the recompute; CPU has none.
    tensor_parallel_random._get_cuda_rng_state = lambda *args, **kwargs: torch.zeros(
        1, dtype=torch.uint8
    )
    tensor_parallel_random._set_cuda_rng_state = lambda *args, **kwargs: None
    return _Rank(torch.distributed.get_rank(), world_size)


def _samples(seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """``(input_ids, labels)`` of unaligned samples; each sample's last token has no target."""
    generator = torch.Generator().manual_seed(seed)
    samples = []
    for length in SAMPLE_LENS:
        tokens = torch.randint(1, VOCAB, (length,), generator=generator)
        labels = tokens.roll(-1)
        labels[-1] = IGNORE_LABEL
        samples.append((tokens, labels))
    return samples


def _padded(
    samples: list[tuple[torch.Tensor, torch.Tensor]], multiple: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The samples padded to a multiple of ``multiple`` the way ``build_ernie55_thd_cp_batch`` pads them."""
    padded = []
    for tokens, labels in samples:
        pad = -tokens.numel() % multiple
        padded.append(
            (
                torch.cat([tokens, tokens.new_full((pad,), PAD_TOKEN)]),
                torch.cat([labels, labels.new_full((pad,), IGNORE_LABEL)]),
            )
        )
    return padded


def _model_parallel(cp_size: int) -> ProcessGroupCollection:
    """Model-parallel state with ``CP = cp_size`` (the rest of the ranks is data parallelism)."""
    if parallel_state.model_parallel_is_initialized():
        parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=cp_size
    )
    return ProcessGroupCollection.use_mpu_process_groups()


@dataclass
class _Run:
    losses: torch.Tensor
    final_norm: torch.Tensor
    grads: dict[str, torch.Tensor]
    indexer_loss: torch.Tensor


def _run(model, batch, *, scale: float) -> _Run:
    """Forward and backward of ``sum(losses * mask) * scale`` with the indexer-loss scale ``scale``."""
    tracker = dsa.DSAIndexerLossLoggingHelper.tracker
    tracker.clear()
    dsa.DSAIndexerLossAutoScaler.set_loss_scale(torch.tensor(scale))
    model.zero_grad(set_to_none=True)
    final_norm = []
    handle = model.decoder.final_norm.register_forward_hook(
        lambda module, args, output: final_norm.append(output.detach().clone())
    )
    try:
        losses = model(
            input_ids=batch.tokens,
            position_ids=batch.position_ids,
            attention_mask=None,
            labels=batch.labels,
            packed_seq_params=batch.packed_seq_params,
        )
    finally:
        handle.remove()
    (losses * batch.loss_mask * scale).sum().backward()
    grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    return _Run(losses.detach(), final_norm[-1], grads, tracker["values"].detach().clone())


def _error(actual: torch.Tensor, expected: torch.Tensor, scale: float | None = None) -> float:
    """``max|a - e|`` over ``scale`` (default ``max|e|``)."""
    expected = expected.double()
    scale = expected.abs().max().item() if scale is None else scale
    return (actual.double() - expected).abs().max().item() / max(scale, 1e-30)


def _all_reduce_sum(tensor: torch.Tensor, group) -> torch.Tensor:
    tensor = tensor.detach().clone()
    torch.distributed.all_reduce(tensor, group=group)
    return tensor


def _stack_errors(actual, expected, batch, rows, cp_group):
    """Compare rank-local rows and gradients averaged as in DDP to the whole pack at CP1."""
    mask = batch.loss_mask[0].bool()
    errors = {
        "loss rows": _error(actual.losses[0][mask], expected.losses[0, rows][mask]),
        "final-norm rows": _error(actual.final_norm, expected.final_norm[rows]),
        "indexer loss": _error(
            _all_reduce_sum(actual.indexer_loss, cp_group), expected.indexer_loss
        ),
    }
    assert actual.grads.keys() == expected.grads.keys(), sorted(
        actual.grads.keys() ^ expected.grads.keys()
    )

    # First-layer mHC gates can have near-zero gradients. Use the largest value for
    # the same parameter across layers as the scale, including for those gates.
    def kind(name):
        return re.sub(r"\.layers\.\d+\.", ".layers.*.", name)

    scales = {}
    for name, grad in expected.grads.items():
        key = kind(name)
        scales[key] = max(scales.get(key, 0.0), grad.double().abs().max().item())
    grad_errors = {
        name: _error(
            _all_reduce_sum(grad, cp_group) / cp_group.size(),
            expected.grads[name],
            scales[kind(name)],
        )
        for name, grad in actual.grads.items()
    }
    return errors, grad_errors


def _assert_stack_errors(errors, grad_errors):
    for values, limit in ((errors, ROW_TOL), (grad_errors, GRAD_TOL)):
        failures = [
            f"{name}: {error:.3e} > {limit:.0e}"
            for name, error in values.items()
            if not error <= limit
        ]
        assert not failures, "\n".join(failures)


def case_model_full_recompute(rank: _Rank) -> None:
    """Check D-layer routing at the no-grad forward and the full recompute replay."""
    seed = 5
    cp_size = rank.world_size
    samples = _samples(seed)
    values = dict(
        params_dtype=torch.float32,
        dsa_indexer_topk=TOPK,
        cp_comm_type="all_gather",
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
    )

    # CP = 1 on every rank: the other ranks are data parallel, and nothing communicates in the forward.
    reference = _build_model(
        _model_parallel(1), pattern=PATTERN, seed=seed, context_parallel_size=1, **values
    )
    reference_batch = build_ernie55_thd_cp_batch(
        _padded(samples, 2 * cp_size), pad_token_id=PAD_TOKEN, cp_group=None
    )
    expected = _run(reference, reference_batch, scale=1.0)
    parallel_state.destroy_model_parallel()

    pg_collection = _model_parallel(cp_size)
    cp_group = pg_collection.cp
    model = _build_model(
        pg_collection,
        pattern=PATTERN,
        seed=seed,
        context_parallel_size=cp_size,
        cp_partition_mode="contiguous",
        **values,
    )
    try:
        batch = build_ernie55_thd_cp_batch(
            samples, pad_token_id=PAD_TOKEN, cp_group=cp_group, cp_partition_mode="contiguous"
        )
        lengths = [int(n) for n in batch.packed_seq_params.thd_cp_host_cu_seqlens_q]
        rows = _rows_of_rank(
            dict(doc_lens=[b - a for a, b in zip(lengths, lengths[1:])]),
            cp_size,
            rank.rank,
            "contiguous",
        )
        for field in ("tokens", "labels", "position_ids"):
            assert torch.equal(
                getattr(batch, field)[0], getattr(reference_batch, field)[0, rows]
            ), field
        actual = _run(model, batch, scale=float(cp_size))
        # Every D layer restored the stack partition after its forward and its recompute.
        assert batch.packed_seq_params.cp_partition_mode == "contiguous"

        errors, grad_errors = _stack_errors(actual, expected, batch, rows, cp_group)
    finally:
        parallel_state.destroy_model_parallel()

    _assert_stack_errors(errors, grad_errors)


CASES = ["case_model_full_recompute"]


def test_context_parallel_model(cp_results):
    assert_cp_case(cp_results[CASES[0]])
