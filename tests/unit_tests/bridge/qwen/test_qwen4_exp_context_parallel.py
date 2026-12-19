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

"""Row bookkeeping of Qwen4-Exp context parallelism; the collectives are simulated on one rank."""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.qwen.qwen4_exp.modeling import qsa
from megatron.bridge.models.qwen.qwen4_exp.modeling.context_parallel import (
    build_context_parallel_layout,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.per_layer_embedding import PerLayerEmbedding

pytestmark = pytest.mark.unit


def _boundaries(lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])


@pytest.mark.parametrize("lengths,cp_size", [([16], 2), ([24, 8, 40], 4)])
def test_layout_gives_each_rank_its_two_chunks_of_every_document(lengths, cp_size):
    boundaries = _boundaries(lengths)
    rows = []
    for rank in range(cp_size):
        layout = build_context_parallel_layout(boundaries, cp_size, rank)
        expected = []
        for start, length in zip(boundaries[:-1].tolist(), lengths):
            chunks = torch.arange(start, start + length).chunk(2 * cp_size)
            expected += [chunks[rank], chunks[2 * cp_size - 1 - rank]]
        assert torch.equal(layout.local_to_global, torch.cat(expected))
        rows.append(layout.local_to_global)
    # Indexing the rank-major all-gather with gathered_index restores the sequence order.
    assert torch.equal(torch.cat(rows)[layout.gathered_index], torch.arange(sum(lengths)))


def test_layout_rejects_a_document_that_does_not_split_evenly():
    with pytest.raises(ValueError, match="divisible by 4"):
        build_context_parallel_layout(_boundaries([8, 10]), 2, 0)


@pytest.mark.parametrize("lengths", [[32], [8, 24]], ids=("one-document", "chunks-under-halo"))
def test_ple_conv_taps_read_the_rows_of_the_whole_sequence(lengths):
    """Every tap of a rank reads the row ``offset`` tokens back in the document, held anywhere.

    With 8 tokens over 4 ranks a chunk is one token: taps reach several chunks back.
    """
    cp_size, kernel_size, dilation = 4, 3, 2
    module = SimpleNamespace(
        conv_kernel_size=kernel_size, conv_dilation=dilation, halo=(kernel_size - 1) * dilation
    )
    boundaries = _boundaries(lengths)
    positions = torch.cat([torch.arange(length) for length in lengths])
    sequence = torch.randn(sum(lengths), 3)
    layouts = [build_context_parallel_layout(boundaries, cp_size, r) for r in range(cp_size)]
    plans = [
        PerLayerEmbedding._context_parallel_conv_rows(module, layout, positions, rank)
        for rank, layout in enumerate(layouts)
    ]
    # The all-gather needs the same number of rows from every rank and delivers them rank-major.
    assert len({tail_rows.numel() for tail_rows, _ in plans}) == 1
    tails = torch.cat(
        [sequence[layout.local_to_global][rows] for layout, (rows, _) in zip(layouts, plans)]
    )
    for layout, (_, tap_rows) in zip(layouts, plans):
        extended = torch.cat([sequence[layout.local_to_global], tails])
        for tap in range(kernel_size):
            offset = (kernel_size - 1 - tap) * dilation
            valid = positions[layout.local_to_global] >= offset
            expected = sequence[(layout.local_to_global - offset).clamp_min(0)]
            assert torch.equal(extended[tap_rows[tap]][valid], expected[valid])


def test_selection_for_a_ranks_queries_masks_like_the_whole_sequence():
    """A rank's queries over the keys of the whole sequence see that rank's rows of the mask."""
    torch.manual_seed(0)
    lengths, cp_size, ratio = [16, 8], 2, 2
    total = sum(lengths)
    doc_ids = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)])[None].int()
    positions = torch.cat([torch.arange(n) for n in lengths])[None].int()
    bytes_per_row = (max(lengths) // ratio + 1 + 7) // 8
    bits = torch.randint(0, 256, (total, bytes_per_row), dtype=torch.uint8)

    def selection(rows, **keys):
        return qsa.QSASelection(
            doc_ids=doc_ids[:, rows],
            positions=positions[:, rows],
            selected_bits=bits[rows].reshape(-1),
            bits_per_row=bytes_per_row,
            bits_per_row_t=torch.tensor(bytes_per_row),
            compress_ratio=ratio,
            all_selected=False,
            **keys,
        )

    whole = qsa.build_qsa_dense_mask(selection(torch.arange(total)), total)
    for rank in range(cp_size):
        rows = build_context_parallel_layout(_boundaries(lengths), cp_size, rank).local_to_global
        local = selection(rows, key_doc_ids=doc_ids, key_positions=positions)
        assert torch.equal(qsa.build_qsa_dense_mask(local, rows.numel()), whole[:, rows])
        flex_mask = qsa._qsa_mask_mod_factory(local)(
            torch.tensor(0),
            torch.tensor(0),
            torch.arange(rows.numel())[:, None],
            torch.arange(total),
        )
        assert torch.equal(flex_mask, whole[0, rows])
