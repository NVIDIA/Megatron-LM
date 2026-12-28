# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_cp_h_zigzag.py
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

"""Compare the H/D stack with SD-MTP at CP2/CP4 to CP1 under full recompute.

Check that zigzag eliminates conversions using contiguous execution as a positive
control. CPU uses Core's host layout references. CP4 GPU tests run the CuTe kernels."""

from __future__ import annotations

import contextlib
import dataclasses
import types

import pytest
import torch

from megatron.bridge.models.ernie.ernie55_context_parallel import (
    IGNORE_LABEL,
    ernie55_per_row_lm_loss,
)
from megatron.bridge.models.ernie.modeling_ernie55 import (
    PER_ROW_MTP_LOSS_SUPPORTED,
    context_parallel,
)
from megatron.core import parallel_state
from megatron.core.transformer.experimental_attention_variant import dsa
from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler, MTPLossLoggingHelper
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.bridge.ernie.ernie55_test_utils import (  # noqa: F401
    assert_cp_case,
    cp_results,
)
from tests.unit_tests.bridge.ernie.test_ernie55_cp import _rows_of_rank
from tests.unit_tests.bridge.ernie.test_ernie55_cp_model import (
    PAD_TOKEN,
    _all_reduce_sum,
    _assert_stack_errors,
    _error,
    _model_parallel,
    _Rank,
    _stack_errors,
)
from tests.unit_tests.bridge.ernie.test_ernie55_cp_model import setup_rank as _setup_cp_model_rank
from tests.unit_tests.bridge.ernie.test_ernie55_mhc_mtp import VOCAB, _build_model

_HAS_H_ZIGZAG = "dsv4_cp_zigzag" in {field.name for field in dataclasses.fields(TransformerConfig)}

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        not _HAS_H_ZIGZAG, reason="needs Megatron-Core's dsv4_cp_zigzag (H-layer zigzag CP)"
    ),
    pytest.mark.skipif(
        not PER_ROW_MTP_LOSS_SUPPORTED, reason="needs Megatron-Core dev's grouped MTP roll"
    ),
]

# H, dense, D, MoE and one SD-MTP depth (D, MoE).
PATTERN = "H-DE/DE"
# One document padded by the batch builder to 1024 rows: 2 * CP chunks of 256 rows (two compression blocks) at CP = 2
# and of 128 rows (one block, the H layers' 128-row window) at CP = 4.
DOCUMENT_LEN = 987
PADDED_LEN = 1024
PROMPT_LEN = 50
# The D layers select every candidate of the document: selection, not ranking, so CP cannot change it.
TOPK = PADDED_LEN


def _cpu_build_attention_indices(
    *args, compressed_base=None, compressed_is_sequence_major=False, **kwargs
):
    """``thd_layout_kernels.build_attention_indices`` through Megatron-Core's host oracle (default layouts only)."""
    from megatron.core.transformer.experimental_attention_variant.csa_utils import packed_layout

    if compressed_base is not None or compressed_is_sequence_major:
        raise NotImplementedError("the CPU stand-in supports the default compressed layout only")
    return packed_layout._build_attention_indices(*args, **kwargs)


def _cpu_projection_compact(local_kv, local_score, boundary_kv, boundary_score, layout):
    """``CompressorProjectionCompact``: compact row ``i`` is source row ``compact_to_source[i]`` of
    ``[boundary | local]``, zeros where it is -1; autograd scatters the gradients back."""
    rows = layout.compact_to_source.long() + 1

    def compact(local, boundary):
        source = torch.cat((local.new_zeros((1,) + tuple(local.shape[1:])), boundary, local))
        return source.index_select(0, rows)

    return compact(local_kv, boundary_kv), compact(local_score, boundary_score)


def setup_rank(world_size: int) -> _Rank:
    """The CPU stand-ins of ``test_ernie55_cp_model.py`` plus host versions of DSv4's CP layout kernels."""
    from megatron.core.transformer.experimental_attention_variant.csa_utils import (
        packed_layout,
        thd_layout_kernels,
    )

    rank = _setup_cp_model_rank(world_size)
    thd_layout_kernels._require_cute = lambda *args, **kwargs: None
    thd_layout_kernels._compressor_row_maps = packed_layout.compressor_row_maps_reference
    thd_layout_kernels._compressor_rank_rows = packed_layout.compressor_rank_rows_reference
    thd_layout_kernels.build_attention_indices = _cpu_build_attention_indices
    thd_layout_kernels.CompressorProjectionCompact = types.SimpleNamespace(
        apply=_cpu_projection_compact
    )
    return rank


def _document(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(input_ids, labels)`` of one document whose prompt carries no loss and whose last token has no target."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(1, VOCAB, (DOCUMENT_LEN,), generator=generator)
    labels = tokens.roll(-1)
    labels[-1] = IGNORE_LABEL
    labels[:PROMPT_LEN] = IGNORE_LABEL
    return tokens, labels


def _micro_batch(tokens: torch.Tensor, labels: torch.Tensor) -> dict:
    """The training step's batch contract: one row, one document, with the pad token."""
    return dict(
        tokens=tokens.unsqueeze(0),
        labels=labels.unsqueeze(0),
        cu_seqlens=torch.tensor([0, tokens.numel()]),
        pad_token_id=PAD_TOKEN,
    )


@dataclasses.dataclass
class _Run:
    losses: torch.Tensor
    final_norm: torch.Tensor
    grads: dict[str, torch.Tensor]
    mtp_logged: torch.Tensor
    indexer_loss: torch.Tensor
    conversions: int


@contextlib.contextmanager
def _count_conversions():
    """Count the rows Megatron-Core's CP partition converter moves (every call of its ``convert``)."""
    api = context_parallel.require_cp_layout_api("test")
    module = __import__(api.module, fromlist=["CpPartitionModeConverter"])
    converter = getattr(module, "CpPartitionModeConverter", None)
    if converter is None:
        from megatron.core.context_parallel_layout.conversion import (
            CpPartitionModeConverter as converter,
        )
    counter = {"calls": 0}
    original = converter.convert

    def counting(self, *args, **kwargs):
        counter["calls"] += 1
        return original(self, *args, **kwargs)

    converter.convert = counting
    try:
        yield counter
    finally:
        converter.convert = original


def _run(model, batch, *, cp_group, cp_size: int) -> _Run:
    """One per-row training micro-batch: forward, per-row LM loss, backward."""
    MTPLossLoggingHelper.tracker.clear()
    dsa.DSAIndexerLossLoggingHelper.tracker.clear()
    # The schedule's scales for one micro-batch with calculate_per_token_loss=False.
    MTPLossAutoScaler.set_loss_scale(torch.tensor(1.0))
    dsa.DSAIndexerLossAutoScaler.set_loss_scale(torch.tensor(float(cp_size)))
    model.zero_grad(set_to_none=True)
    final_norm = []
    handle = model.decoder.final_norm.register_forward_hook(
        lambda module, args, output: final_norm.append(output.detach().clone())
    )
    try:
        with _count_conversions() as counter:
            losses = model(
                input_ids=batch.tokens,
                position_ids=batch.position_ids,
                attention_mask=None,
                labels=batch.labels.clamp(min=0),
                loss_mask=batch.loss_mask,
                packed_seq_params=batch.packed_seq_params,
            )
            loss, num_tokens, _ = ernie55_per_row_lm_loss(
                batch.loss_mask, losses, cp_group=cp_group
            )
            assert int(num_tokens) == 1
            loss.backward()
    finally:
        handle.remove()
    grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    return _Run(
        losses=losses.detach(),
        final_norm=final_norm[0],
        grads=grads,
        mtp_logged=MTPLossLoggingHelper.tracker["loss_sums"].detach().clone(),
        indexer_loss=dsa.DSAIndexerLossLoggingHelper.tracker["values"].detach().clone(),
        conversions=counter["calls"],
    )


def _get_batch(config, cp_group, document):
    from megatron.bridge.models.ernie.ernie55_step import get_batch

    return get_batch(iter([_micro_batch(*document)]), config, cp_group=cp_group, device="cpu")


def case_h_zigzag_stack_full_recompute(rank: _Rank) -> None:
    """Check mixed-stack dispatch and gradients through the forward and the recompute replay."""
    cp_size = rank.world_size
    seed = 23
    document = _document(seed)
    values = dict(
        params_dtype=torch.float32,
        dsa_indexer_topk=TOPK,
        cp_comm_type="all_gather",
        ernie_per_row_loss=True,
        calculate_per_token_loss=False,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
    )

    # CP = 1 on every rank, on the document padded as the CP > 1 batches pad it (the indexer loss counts pad rows).
    reference = _build_model(
        _model_parallel(1), pattern=PATTERN, seed=seed, context_parallel_size=1, **values
    )
    padded = (
        torch.cat([document[0], document[0].new_full((PADDED_LEN - DOCUMENT_LEN,), PAD_TOKEN)]),
        torch.cat([document[1], document[1].new_full((PADDED_LEN - DOCUMENT_LEN,), IGNORE_LABEL)]),
    )
    reference_batch = _get_batch(reference.config, None, padded)
    expected = _run(reference, reference_batch, cp_group=None, cp_size=1)
    parallel_state.destroy_model_parallel()

    errors, grad_errors, conversions = {}, {}, {}
    for mode in ("zigzag", "contiguous"):
        pg_collection = _model_parallel(cp_size)
        cp_group = pg_collection.cp
        try:
            model = _build_model(
                pg_collection,
                pattern=PATTERN,
                seed=seed,
                context_parallel_size=cp_size,
                cp_partition_mode=mode,
                dsv4_cp_zigzag=mode == "zigzag",
                **values,
            )
            # The zigzag batch pads the document itself; the contiguous partition would pad it only to 2 * CP rows,
            # so it gets the document padded alike.
            batch = _get_batch(model.config, cp_group, document if mode == "zigzag" else padded)
            params = batch.packed_seq_params
            assert params.cp_partition_mode == mode
            assert [int(n) for n in params.thd_cp_host_cu_seqlens_q] == [0, PADDED_LEN]
            rows = _rows_of_rank(dict(doc_lens=[PADDED_LEN]), cp_size, rank.rank, mode)
            for field in ("tokens", "labels", "position_ids"):
                assert torch.equal(
                    getattr(batch, field)[0], getattr(reference_batch, field)[0, rows]
                ), (mode, field)
            actual = _run(model, batch, cp_group=cp_group, cp_size=cp_size)
            assert (
                params.cp_partition_mode == mode
            ), f"{mode}: cp_partition_mode left at {params.cp_partition_mode!r}"
            conversions[mode] = actual.conversions

            row_errors, parameter_errors = _stack_errors(actual, expected, batch, rows, cp_group)
            errors.update({f"{mode} {name}": error for name, error in row_errors.items()})
            grad_errors.update(
                {f"{mode} {name}": error for name, error in parameter_errors.items()}
            )
            errors[f"{mode} MTP loss"] = _error(
                _all_reduce_sum(actual.mtp_logged, cp_group) / cp_size, expected.mtp_logged
            )
        finally:
            parallel_state.destroy_model_parallel()

    _assert_stack_errors(errors, grad_errors)
    assert conversions["zigzag"] == 0, conversions
    assert conversions["contiguous"] > 0, "the counter did not detect the D layer conversions"


CASES = ["case_h_zigzag_stack_full_recompute"]


def test_h_layer_zigzag_stack_under_context_parallelism(cp_results):
    assert_cp_case(cp_results[CASES[0]])
