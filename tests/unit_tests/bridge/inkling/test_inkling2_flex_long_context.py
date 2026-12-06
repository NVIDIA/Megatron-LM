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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a9d1d072c04458cf1e670bb57e0b8421e138aff5/tests/unit_tests/models/inkling/test_inkling2_flex_long_context.py
# Source license: Apache-2.0.

"""Inkling2 FlexAttention at long context: the block mask built from per-block bounds and the
dynamic-shape compile."""

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, create_mask

pytest.importorskip("transformers", minversion="5.23")

from megatron.bridge.models.inkling.modeling_inkling2 import attention
from megatron.bridge.models.inkling.modeling_inkling2.ops import document_ids

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention runs on CUDA"),
]
CUDA = torch.device("cuda")
BLOCK = 128


def _mask_mod(docs, window):
    seq_len = docs.numel()

    def mask_mod(b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        visible = (
            (distance >= 0)
            & (docs[q_idx] == docs[torch.clamp(kv_idx, max=seq_len - 1)])
            & (kv_idx < seq_len)
        )
        if window is not None:
            visible = visible & (distance < window)
        return visible

    return mask_mod


def _block_classes(mask) -> torch.Tensor:
    """``[q blocks, kv blocks]``: 0 skipped, 1 partial, 2 full."""
    num_q = mask.kv_num_blocks.shape[-1]
    num_kv = -(-mask.seq_lengths[1] // BLOCK)
    out = torch.zeros(num_q, num_kv, dtype=torch.int8, device=CUDA)
    for name, value in (("kv", 1), ("full_kv", 2)):
        count = getattr(mask, f"{name}_num_blocks")[0, 0]
        indices = getattr(mask, f"{name}_indices")[0, 0]
        for row in range(num_q):
            out[row, indices[row, : count[row]].long()] = value
    return out


@pytest.mark.parametrize("window", [None, 1024, 300, BLOCK, 1])
def test_block_mask_matches_create_block_mask(window):
    generator = torch.Generator().manual_seed(0 if window is None else window)
    for _ in range(12):
        seq_len = int(torch.randint(1, 24 * BLOCK, (), generator=generator))
        cuts = sorted(
            set(
                torch.randint(
                    1,
                    seq_len + 1,
                    (int(torch.randint(0, 5, (), generator=generator)),),
                    generator=generator,
                ).tolist()
            )
        )
        cu_seqlens = torch.tensor([0, *cuts, seq_len], device=CUDA).unique()
        docs = document_ids(seq_len, CUDA, cu_seqlens)
        mask_mod = _mask_mod(docs, window)

        expected = _block_classes(
            create_block_mask(mask_mod, None, None, seq_len, seq_len, device=CUDA)
        )
        actual = _block_classes(attention.document_causal_block_mask(docs, window, mask_mod))
        assert torch.equal(expected > 0, actual > 0), "kept block pairs differ"

        num_blocks = actual.shape[0]
        dense = torch.zeros(num_blocks * BLOCK, num_blocks * BLOCK, dtype=torch.bool, device=CUDA)
        dense[:seq_len, :seq_len] = create_mask(
            mask_mod, None, None, seq_len, seq_len, device=CUDA
        )[0, 0]
        expand = lambda m: m.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)  # noqa: E731
        assert not (dense & ~expand(actual > 0)).any(), "a visible pair falls in a skipped block"
        assert dense[expand(actual == 2)].all(), "a full block holds a masked pair"


def test_long_context_block_mask_memory():
    seq_len = 256 * 1024
    docs = document_ids(seq_len, CUDA, torch.tensor([0, 100_000, 200_000, seq_len], device=CUDA))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for window in (1024, None):
        attention._block_mask(seq_len, window, docs, ("memory-test",))
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - base < 2**30


def test_new_lengths_do_not_recompile():
    from torch._dynamo.utils import counters

    heads, kv_heads, dim, extent = 2, 1, 64, 128

    def run(seq_len):
        cu_seqlens = torch.tensor([0, seq_len // 3, seq_len], device=CUDA)
        for window in (1024, None):
            query, key, value = (
                torch.randn(seq_len, 1, h, dim, device=CUDA, dtype=torch.bfloat16)
                .mul(0.3)
                .requires_grad_()
                for h in (heads, kv_heads, kv_heads)
            )
            rel_logits = torch.randn(1, heads, seq_len, extent, device=CUDA).requires_grad_()
            sink = torch.randn(1, heads, seq_len, device=CUDA).requires_grad_()
            output = attention.relative_sink_attention(
                query, key, value, rel_logits, sink, window=window, cu_seqlens=cu_seqlens
            )
            output.float().square().sum().backward()

    run(3000)
    run(
        9001
    )  # the second length recompiles once with the length symbolic (automatic dynamic shapes)
    graphs = counters["stats"]["unique_graphs"]
    for seq_len in (17_003, 33_000, 70_017):
        run(seq_len)
    assert counters["stats"]["unique_graphs"] == graphs, "FlexAttention recompiled for a new length"
