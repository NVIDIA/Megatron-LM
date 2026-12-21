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

# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/tests/unit_tests/models/ernie/test_ernie55_step.py
# Source license: Apache-2.0.

"""CPU tests of the ERNIE 5.5 training step, its SFT data and its metric logging.

* The batch contract: documents from ``cu_seqlens``, labels masked by ``loss_mask``, padding rows dropped.
* The batch of the H layers' zigzag partition (Megatron-Core's ``dsv4_cp_zigzag``): whole compression blocks for
  one-document batches, per-document ``2 * CP`` alignment for packed batches and the rows of each zigzag segment.
* The loss pairing: ``ernie_per_row_loss`` selects the per-row loss and requires
  ``calculate_per_token_loss=False``; at CP > 1 anything else must be per-token.
* The SFT data: Hugging Face labels shifted per sample (after splitting long samples), right truncation,
  first-fit packing, synthetic rows, and the collate contract the step consumes.
* The native forward step labels expert-load records with the current iteration and microbatch.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.ernie import ernie55_step
from megatron.bridge.models.ernie.ernie55_context_parallel import (
    IGNORE_LABEL,
    ernie55_per_row_lm_loss,
)
from megatron.bridge.models.ernie.ernie55_data import Ernie55SFTDatasetConfig, collate_ernie55_rows
from megatron.bridge.models.ernie.ernie55_step import (
    ernie55_documents_from_batch,
    ernie55_loss_function,
    forward_step,
    get_batch,
)
from tests.unit_tests.bridge.ernie.ernie55_test_utils import SINGLE_PROCESS_SKIP
from tests.unit_tests.bridge.ernie.test_ernie55_builder import _build, _tiny_config
from tests.unit_tests.bridge.ernie.test_ernie55_mhc_mtp import (  # noqa: F401 - pytest fixtures
    _cpu_nvtx,
    _fresh_trackers,
    _randomize_,
    needs_hook,
    pg_collection,
)

pytestmark = [pytest.mark.unit, SINGLE_PROCESS_SKIP]


class _FakeGroup:
    def __init__(self, size: int, rank: int = 0):
        self._size, self._rank = size, rank

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


@pytest.fixture
def fake_group_sizes(monkeypatch):
    """Let the step read the size of a :class:`_FakeGroup` without an initialized process group."""
    monkeypatch.setattr(
        ernie55_step, "get_pg_size", lambda group: 1 if group is None else group.size()
    )


class TestBatchContract:
    def test_documents_from_cu_seqlens(self):
        batch = dict(
            tokens=torch.arange(10).unsqueeze(0),
            labels=torch.arange(100, 110).unsqueeze(0),
            cu_seqlens=torch.tensor([0, 3, 7]),
        )
        documents = ernie55_documents_from_batch(batch)
        assert [tokens.tolist() for tokens, _ in documents] == [[0, 1, 2], [3, 4, 5, 6]]
        assert [labels.tolist() for _, labels in documents] == [
            [100, 101, 102],
            [103, 104, 105, 106],
        ]

    def test_rows_are_documents_without_cu_seqlens_and_loss_mask_drops_targets(self):
        batch = dict(
            tokens=torch.arange(6).view(2, 3),
            labels=torch.arange(10, 16).view(2, 3),
            loss_mask=torch.tensor([[1, 0, 1], [0, 1, 1]]),
        )
        documents = ernie55_documents_from_batch(batch)
        assert [labels.tolist() for _, labels in documents] == [
            [10, IGNORE_LABEL, 12],
            [IGNORE_LABEL, 14, 15],
        ]

    @pytest.mark.parametrize(
        "batch, message",
        [
            (dict(tokens=torch.zeros(1, 4), labels=torch.zeros(1, 3)), "one \\[b, T\\] shape"),
            (
                dict(
                    tokens=torch.zeros(2, 4),
                    labels=torch.zeros(2, 4),
                    cu_seqlens=torch.tensor([0, 4]),
                ),
                "one packed",
            ),
            (
                dict(
                    tokens=torch.zeros(1, 4),
                    labels=torch.zeros(1, 4),
                    cu_seqlens=torch.tensor([0, 5]),
                ),
                "increase",
            ),
            (
                dict(
                    tokens=torch.zeros(1, 4),
                    labels=torch.zeros(1, 4),
                    cu_seqlens=torch.tensor([0, 2, 2]),
                ),
                "increase",
            ),
            (
                dict(
                    tokens=torch.zeros(1, 4),
                    labels=torch.zeros(1, 4),
                    cu_seqlens=torch.tensor([1, 4]),
                ),
                "increase",
            ),
        ],
    )
    def test_malformed_batches(self, batch, message):
        with pytest.raises(ValueError, match=message):
            ernie55_documents_from_batch(batch)

    # 6 tokens are a multiple of CP = 2 but not of 2 * CP: the zigzag halves still need padding.
    @pytest.mark.parametrize("length", [7, 6])
    def test_unaligned_documents_need_a_pad_token(self, fake_group_sizes, length):
        batch = dict(
            tokens=torch.zeros(1, length, dtype=torch.long),
            labels=torch.zeros(1, length, dtype=torch.long),
        )
        with pytest.raises(ValueError, match="pad_token_id"):
            get_batch(
                iter([batch]),
                SimpleNamespace(cp_partition_mode="contiguous"),
                cp_group=_FakeGroup(2),
                device="cpu",
            )

    def test_aligned_pack_too_short_for_the_boundary_exchange_needs_a_pad_token(
        self, fake_group_sizes
    ):
        # 8 aligned tokens at CP = 2 with an H layer (128 rows per rank): the pack must grow to 256 rows.
        batch = dict(
            tokens=torch.zeros(1, 8, dtype=torch.long), labels=torch.zeros(1, 8, dtype=torch.long)
        )
        config = SimpleNamespace(
            cp_partition_mode="contiguous", csa_compress_ratios=[128, 0], csa_window_size=128
        )
        with pytest.raises(ValueError, match="pad_token_id"):
            get_batch(iter([batch]), config, cp_group=_FakeGroup(2), device="cpu")

    @pytest.mark.parametrize("switch", [False, True])
    def test_cp_batch_prebuilds_the_inverse_key_permutation_with_the_switch(
        self, pg_collection, switch
    ):
        # pg_collection initializes torch.distributed, so the batch builder reads the fake group's size.
        from megatron.bridge.models.ernie.modeling_ernie55 import context_parallel

        if context_parallel.load_cp_layout_api() is None:
            pytest.skip("Megatron-Core main has no zigzag CP helpers")
        tokens = torch.arange(1, 9).view(1, 8)
        config = SimpleNamespace(
            cp_partition_mode="contiguous", ernie_cp_key_gather_inverse_grad=switch
        )
        batch = get_batch(
            iter([dict(tokens=tokens, labels=tokens + 1)]),
            config,
            cp_group=_FakeGroup(2, 1),
            device="cpu",
        )
        _, geometry = getattr(batch.packed_seq_params, context_parallel._GEOMETRY_CACHE_ATTR)
        # ernie_cp_key_gather_inverse_grad: the D layers' key-gather backward reads the prebuilt inverse.
        assert (geometry.key_reorder_inverse is not None) is switch

    def test_cp1_batch_ignores_the_h_layer_zigzag_rules(self):
        """At CP = 1 there is no partition: several documents, no block padding."""
        collated = collate_ernie55_rows(
            [[([5, 6, 7], [6, 7, IGNORE_LABEL]), ([8, 9], [9, IGNORE_LABEL])]], pad_token_id=0
        )
        batch = get_batch(iter([collated]), _H_ZIGZAG_CONFIG, cp_group=None, device="cpu")
        assert batch.packed_seq_params.cu_seqlens_q.tolist() == [0, 3, 5]

    def test_cp1_batch(self):
        collated = collate_ernie55_rows(
            [[([5, 6, 7], [6, 7, IGNORE_LABEL]), ([8, 9], [9, IGNORE_LABEL])]], pad_token_id=0
        )
        batch = get_batch(
            iter([collated]),
            SimpleNamespace(cp_partition_mode="zigzag"),
            cp_group=None,
            device="cpu",
        )
        assert batch.tokens.tolist() == [[5, 6, 7, 8, 9]]
        assert batch.position_ids.tolist() == [[0, 1, 2, 0, 1]]
        assert batch.loss_mask.tolist() == [[1, 1, 0, 1, 0]]
        assert batch.packed_seq_params.cu_seqlens_q.tolist() == [0, 3, 5]
        assert batch.packed_seq_params.cu_seqlens_kv is batch.packed_seq_params.cu_seqlens_q_padded


# A stack with an H layer whose H layers run Megatron-Core's opt-in zigzag partition (dsv4_cp_zigzag).
_H_ZIGZAG_CONFIG = SimpleNamespace(
    cp_partition_mode="zigzag",
    dsv4_cp_zigzag=True,
    csa_compress_ratios=[128, 0, 0, 0],
    csa_window_size=5,
)


def _zigzag_rows(total: int, cp_size: int, cp_rank: int) -> list[int]:
    """Rows of rank ``cp_rank``: chunks ``r`` and ``2 * CP - 1 - r`` of one ``total``-row document."""
    chunk = total // (2 * cp_size)
    second = 2 * cp_size - 1 - cp_rank
    return [
        *range(cp_rank * chunk, (cp_rank + 1) * chunk),
        *range(second * chunk, (second + 1) * chunk),
    ]


class TestHLayerZigzagBatch:
    """Verify the single-document and packed input geometry of the H layers' zigzag partition."""

    def test_chunk_rules(self):
        from megatron.bridge.models.ernie.ernie55_context_parallel import (
            ernie55_cp_zigzag_chunk_rows,
            uses_h_layer_zigzag,
        )

        # Whole compression blocks of at least D_window = max(csa_window_size, ratio) rows.
        assert ernie55_cp_zigzag_chunk_rows(_H_ZIGZAG_CONFIG) == (128, 128)
        assert ernie55_cp_zigzag_chunk_rows(
            SimpleNamespace(csa_compress_ratios=[128, 0], csa_window_size=300)
        ) == (128, 300)
        assert ernie55_cp_zigzag_chunk_rows(
            SimpleNamespace(csa_compress_ratios=[0, 0], csa_window_size=128)
        ) == (1, 1)
        assert uses_h_layer_zigzag(_H_ZIGZAG_CONFIG, cp_size=2)
        assert not uses_h_layer_zigzag(_H_ZIGZAG_CONFIG, cp_size=1)
        assert not uses_h_layer_zigzag(
            SimpleNamespace(**{**vars(_H_ZIGZAG_CONFIG), "csa_compress_ratios": [0]}), cp_size=2
        )
        assert not uses_h_layer_zigzag(
            SimpleNamespace(**{**vars(_H_ZIGZAG_CONFIG), "cp_partition_mode": "contiguous"})
        )
        assert uses_h_layer_zigzag(
            SimpleNamespace(**vars(_H_ZIGZAG_CONFIG), context_parallel_size=4)
        )

    @pytest.mark.parametrize(
        "cp_size, length, padded",
        [
            (2, 300, 512),  # 75-row chunks grow to one 128-row block
            (2, 700, 1024),  # 175-row chunks grow to two blocks
            (2, 2, 512),  # a tiny document still gets chunks of the 128-row window
            (2, 512, 512),  # already whole blocks: no padding
            (4, 987, 1024),  # 124-row chunks grow to one block
        ],
    )
    def test_one_document_is_padded_to_whole_blocks_per_chunk(
        self, pg_collection, cp_size, length, padded
    ):
        from megatron.bridge.models.ernie.modeling_ernie55 import context_parallel

        if context_parallel.load_cp_layout_api() is None:
            pytest.skip("Megatron-Core main has no zigzag CP helpers")
        tokens = torch.arange(1, length + 1)
        labels = torch.where(torch.arange(length) < 3, IGNORE_LABEL, tokens + 1000)
        full_tokens = torch.cat([tokens, tokens.new_full((padded - length,), 0)])
        full_labels = torch.cat([labels, labels.new_full((padded - length,), IGNORE_LABEL)])
        seen = []
        for rank in range(cp_size):
            batch_dict = dict(
                tokens=tokens.unsqueeze(0), labels=labels.unsqueeze(0), pad_token_id=0
            )
            batch = get_batch(
                iter([batch_dict]),
                _H_ZIGZAG_CONFIG,
                cp_group=_FakeGroup(cp_size, rank),
                device="cpu",
            )
            params = batch.packed_seq_params
            assert params.cp_partition_mode == "zigzag"
            assert (
                params.cu_seqlens_q.tolist() == [0, padded]
                and params.cu_seqlens_kv is params.cu_seqlens_q_padded
            )
            assert [int(n) for n in params.thd_cp_host_cu_seqlens_q] == [0, padded]
            assert params.max_seqlen_q == params.max_seqlen_kv == padded
            rows = _zigzag_rows(padded, cp_size, rank)
            assert batch.tokens[0].tolist() == full_tokens[rows].tolist()
            assert batch.labels[0].tolist() == full_labels[rows].tolist()
            assert batch.position_ids[0].tolist() == rows
            assert (
                batch.loss_mask[0].tolist() == (full_labels[rows] != IGNORE_LABEL).float().tolist()
            )
            seen += rows
        # Every row of the padded document lives on exactly one rank.
        assert sorted(seen) == list(range(padded))

    def test_rows_are_megatron_cores_zigzag_segments(self, pg_collection):
        """The batch's rows are the two segments Megatron-Core's zigzag H layers expect."""
        cp_utils = pytest.importorskip(
            "megatron.core.transformer.experimental_attention_variant.csa_utils.cp_utils"
        )
        if not hasattr(cp_utils, "thd_cp_zigzag_segments"):
            pytest.skip("Megatron-Core without dsv4_cp_zigzag (H-layer zigzag CP)")
        cp_size, length = 4, 2048
        tokens = torch.arange(length)
        for rank in range(cp_size):
            batch = get_batch(
                iter([dict(tokens=tokens.unsqueeze(0), labels=tokens.unsqueeze(0))]),
                _H_ZIGZAG_CONFIG,
                cp_group=_FakeGroup(cp_size, rank),
                device="cpu",
            )
            segment_rows, starts = cp_utils.thd_cp_zigzag_segments(
                batch.tokens.size(1), rank, cp_size
            )
            expected = [row for start in starts for row in range(start, start + segment_rows)]
            assert batch.position_ids[0].tolist() == expected

    @pytest.mark.parametrize("cp_size", [2, 16])
    def test_packed_documents_use_only_cp_alignment(self, pg_collection, cp_size):
        from megatron.bridge.models.ernie.modeling_ernie55 import context_parallel

        if context_parallel.load_cp_layout_api() is None:
            pytest.skip("Megatron-Core main has no zigzag CP helpers")
        lengths = [117, 2 * cp_size * 129, 1]
        multiple = 2 * cp_size
        padded = [(n + multiple - 1) // multiple * multiple for n in lengths]
        bounds = [0, *torch.tensor(padded).cumsum(0).tolist()]
        samples = [
            (list(range(i * 10000, i * 10000 + n)), list(range(n))) for i, n in enumerate(lengths)
        ]
        collated = collate_ernie55_rows([samples], pad_token_id=99999)
        seen = []
        for rank in range(cp_size):
            batch = get_batch(
                iter([collated]), _H_ZIGZAG_CONFIG, cp_group=_FakeGroup(cp_size, rank), device="cpu"
            )
            params = batch.packed_seq_params
            assert params.cp_partition_mode == "zigzag" and params.cu_seqlens_q.tolist() == bounds
            assert list(params.thd_cp_host_cu_seqlens_q) == bounds
            expected_tokens, expected_labels, positions = [], [], []
            for document, (n, width) in enumerate(zip(lengths, padded)):
                rows = _zigzag_rows(width, cp_size, rank)
                positions.extend(rows)
                seen.extend(bounds[document] + row for row in rows)
                expected_tokens.extend(document * 10000 + row if row < n else 99999 for row in rows)
                expected_labels.extend(row if row < n else IGNORE_LABEL for row in rows)
            assert batch.tokens[0].tolist() == expected_tokens
            assert batch.labels[0].tolist() == expected_labels
            assert batch.position_ids[0].tolist() == positions
            assert batch.loss_mask[0].tolist() == [
                label != IGNORE_LABEL for label in expected_labels
            ]
        assert sorted(seen) == list(range(bounds[-1]))

    def test_packed_document_needing_cp_padding_requires_pad_token(self, fake_group_sizes):
        collated = collate_ernie55_rows([[([5] * 7, [6] * 7), ([7] * 8, [8] * 8)]], pad_token_id=0)
        del collated["pad_token_id"]
        with pytest.raises(
            ValueError, match=r"multiple of 2 \* context_parallel_size = 4.*no pad_token_id"
        ):
            get_batch(iter([collated]), _H_ZIGZAG_CONFIG, cp_group=_FakeGroup(2), device="cpu")

    @pytest.mark.parametrize("length", [300, 8, 640])
    def test_document_off_the_chunk_rules_needs_a_pad_token(self, fake_group_sizes, length):
        # 640 rows are whole 128-row blocks, but not 2 * CP = 4 chunks of whole blocks (a multiple of 512).
        batch = dict(
            tokens=torch.zeros(1, length, dtype=torch.long),
            labels=torch.zeros(1, length, dtype=torch.long),
        )
        with pytest.raises(
            ValueError, match="whole 128-row blocks of at least 128 rows.*no pad_token_id"
        ):
            get_batch(iter([batch]), _H_ZIGZAG_CONFIG, cp_group=_FakeGroup(2), device="cpu")

    def test_document_on_the_chunk_rules_needs_no_pad_token(self, pg_collection):
        from megatron.bridge.models.ernie.modeling_ernie55 import context_parallel

        if context_parallel.load_cp_layout_api() is None:
            pytest.skip("Megatron-Core main has no zigzag CP helpers")
        tokens = torch.arange(1, 1025).unsqueeze(0)
        batch = get_batch(
            iter([dict(tokens=tokens, labels=tokens + 1)]),
            _H_ZIGZAG_CONFIG,
            cp_group=_FakeGroup(2, 1),
            device="cpu",
        )
        assert batch.tokens.size(1) == 512 and batch.packed_seq_params.cu_seqlens_q.tolist() == [
            0,
            1024,
        ]

    def test_d_only_zigzag_stack_keeps_its_rules(self, pg_collection):
        """Without H layers the zigzag partition keeps the 2 * CP padding and several documents per micro-batch."""
        from megatron.bridge.models.ernie.modeling_ernie55 import context_parallel

        if context_parallel.load_cp_layout_api() is None:
            pytest.skip("Megatron-Core main has no zigzag CP helpers")
        config = SimpleNamespace(
            cp_partition_mode="zigzag", csa_compress_ratios=[0, 0], csa_window_size=128
        )
        collated = collate_ernie55_rows([[([5] * 7, [6] * 7), ([7] * 5, [8] * 5)]], pad_token_id=0)
        batch = get_batch(iter([collated]), config, cp_group=_FakeGroup(2, 0), device="cpu")
        assert batch.packed_seq_params.cu_seqlens_q.tolist() == [0, 8, 16]

    def test_builder_checks_the_chunk_rules(self):
        from megatron.bridge.models.ernie.ernie55_context_parallel import build_ernie55_thd_cp_batch

        sample = (torch.arange(4), torch.arange(4))
        for name in ("zigzag_chunk_multiple", "zigzag_min_chunk_rows"):
            with pytest.raises(ValueError, match=f"{name} must be a positive int"):
                build_ernie55_thd_cp_batch([sample], pad_token_id=0, cp_group=None, **{name: 0})


class TestLossPairing:
    def test_per_row(self):
        config = SimpleNamespace(ernie_per_row_loss=True, calculate_per_token_loss=False)
        loss_function = ernie55_loss_function(
            torch.ones(1, 4),
            config=config,
            cp_group=None,
            check_for_nan_in_loss=True,
            check_for_spiky_loss=False,
        )
        assert loss_function.func is ernie55_per_row_lm_loss
        loss, num_tokens, report = loss_function(torch.tensor([[1.0, 2.0, 3.0, 6.0]]))
        assert float(loss) == pytest.approx(3.0) and int(num_tokens) == 1
        assert report["lm loss"].tolist() == pytest.approx([3.0, 1.0])

    def test_per_row_requires_micro_batch_normalization(self):
        config = SimpleNamespace(ernie_per_row_loss=True, calculate_per_token_loss=True)
        with pytest.raises(ValueError, match="calculate_per_token_loss=False"):
            ernie55_loss_function(
                torch.ones(1, 4),
                config=config,
                cp_group=None,
                check_for_nan_in_loss=True,
                check_for_spiky_loss=False,
            )

    def test_context_parallelism_without_per_row_loss_must_be_per_token(self, fake_group_sizes):
        config = SimpleNamespace(ernie_per_row_loss=False, calculate_per_token_loss=False)
        with pytest.raises(ValueError, match="per-row loss"):
            ernie55_loss_function(
                torch.ones(1, 4),
                config=config,
                cp_group=_FakeGroup(2),
                check_for_nan_in_loss=True,
                check_for_spiky_loss=False,
            )
        config.calculate_per_token_loss = True
        loss_function = ernie55_loss_function(
            torch.ones(1, 4),
            config=config,
            cp_group=_FakeGroup(2),
            check_for_nan_in_loss=True,
            check_for_spiky_loss=False,
        )
        loss, count, report = loss_function(torch.tensor([[1.0, 2.0, 3.0, 6.0]]))
        assert loss.item() == 12 and count.item() == 4
        assert report["lm loss"].tolist() == [12.0, 4.0]


def _write_jsonl(path: Path, samples: list[tuple[list[int], list[int]]]) -> str:
    path.write_text(
        "".join(json.dumps({"input_ids": ids, "labels": labels}) + "\n" for ids, labels in samples)
    )
    return str(path)


class TestSFTData:
    def test_hugging_face_labels_are_shifted_per_sample(self, tmp_path):
        path = _write_jsonl(tmp_path / "data.jsonl", [([1, 2, 3, 4], [-100, -100, 3, 4])])
        config = Ernie55SFTDatasetConfig(seq_length=16, pad_token_id=0, path=path)
        config.finalize()
        train, valid, test = config.build_datasets((2, 0, 0))
        assert valid is None and test is None and len(train) == 2
        # The target of position t is the HF label of t + 1; the last token has none.
        assert train[0] == [([1, 2, 3, 4], [-100, 3, 4, -100])]
        assert train[1] == train[0]

    def test_split_and_right_truncation(self, tmp_path):
        sample = (list(range(1, 11)), list(range(1, 11)))
        path = _write_jsonl(tmp_path / "data.jsonl", [sample])
        split = Ernie55SFTDatasetConfig(seq_length=4, pad_token_id=0, path=path, truncation="split")
        rows = split.build_datasets((3, 0, 0))[0]
        # Split before the shift: every chunk's last token has no target, as in the reference.
        assert [rows[index] for index in range(3)] == [
            [([1, 2, 3, 4], [2, 3, 4, -100])],
            [([5, 6, 7, 8], [6, 7, 8, -100])],
            [([9, 10], [10, -100])],
        ]
        right = Ernie55SFTDatasetConfig(seq_length=4, pad_token_id=0, path=path, truncation="right")
        rows = right.build_datasets((1, 0, 0))[0]
        assert len(rows) == 1 and rows[0] == [([1, 2, 3, 4], [2, 3, 4, -100])]

    def test_aligned_labels_are_kept(self, tmp_path):
        path = _write_jsonl(tmp_path / "data.jsonl", [([1, 2, 3], [2, 3, -100])])
        config = Ernie55SFTDatasetConfig(
            seq_length=8, pad_token_id=0, path=path, labels_are_shifted=True
        )
        train = config.build_datasets((1, 0, 0))[0]
        assert train[0] == [([1, 2, 3], [2, 3, -100])]

    def test_packing_fills_rows_with_padded_lengths(self, tmp_path):
        samples = [([1] * length, [1] * length) for length in (6, 5, 3, 2, 2)]
        path = _write_jsonl(tmp_path / "data.jsonl", samples)
        config = Ernie55SFTDatasetConfig(
            seq_length=8, pad_token_id=0, path=path, pack=True, pad_to_multiple_of=2
        )
        train = config.build_datasets((1, 0, 0))[0]
        rows = [[len(ids) for ids, _ in train[index]] for index in range(len(train))]
        # Padded to 2: 6, 6, 4, 2, 2 -> first fit longest first into rows of 8.
        assert sorted(sorted(row) for row in rows) == [[2, 5], [2, 6], [3]]
        for row in rows:
            assert sum(math.ceil(length / 2) * 2 for length in row) <= 8

    def test_synthetic_rows(self):
        config = Ernie55SFTDatasetConfig(
            seq_length=32,
            pad_token_id=0,
            mock_document_lengths=(10, 7),
            mock_prompt_fraction=0.5,
            seed=3,
        )
        config.finalize()
        train = config.build_datasets((4, 0, 0))[0]
        row = train[1]
        assert [len(ids) for ids, _ in row] == [10, 7]
        ids, labels = row[0]
        assert (
            labels[:4] == [IGNORE_LABEL] * 4
            and labels[4:9] == ids[5:10]
            and labels[9] == IGNORE_LABEL
        )
        assert train[1] == row and train[2] != row

    def test_synthetic_rows_must_fit(self):
        with pytest.raises(ValueError, match="more than seq_length"):
            Ernie55SFTDatasetConfig(
                seq_length=16, pad_token_id=0, mock_document_lengths=(9, 7), pad_to_multiple_of=4
            ).finalize()

    def test_collate_feeds_the_step(self, tmp_path):
        config = Ernie55SFTDatasetConfig(
            seq_length=64, pad_token_id=0, mock_document_lengths=(9, 5)
        )
        config.finalize()
        train = config.build_datasets((2, 0, 0))[0]
        collated = train.collate_fn([train[0], train[1]])
        assert collated["tokens"].shape == (1, 28)
        assert collated["cu_seqlens"].tolist() == [0, 9, 14, 23, 28]
        assert collated["pad_token_id"] == 0
        documents = ernie55_documents_from_batch(collated)
        assert [len(tokens) for tokens, _ in documents] == [9, 5, 9, 5]


class _StepTorch:
    """``torch`` as ``ernie55_step`` sees it in these CPU tests: ``torch.cuda.current_device()`` answers ``"cpu"``."""

    class _Cuda:
        @staticmethod
        def current_device():
            return "cpu"

        def __getattr__(self, name):
            return getattr(torch.cuda, name)

    cuda = _Cuda()

    def __getattr__(self, name):
        return getattr(torch, name)


def _run_the_step_on_the_cpu(monkeypatch):
    """Run ``forward_step`` with the CPU model of these tests as on a machine without CUDA.

    ``forward_step`` asks ``torch.cuda.current_device()`` for the batch's device, so the step module's view of
    ``torch`` answers ``"cpu"``; ``torch.cuda.current_device`` itself is left alone, because with a GPU present
    ``torch.compile`` asks it for a device index. CUDA is reported unavailable, so code that checks
    takes the CPU path it takes on a machine without CUDA (e.g. ``torch.compile``'s Triton probe).
    """
    monkeypatch.setattr(ernie55_step, "torch", _StepTorch())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@needs_hook
def test_forward_step_numbers_micro_batches_for_the_expert_load_diagnostic(
    pg_collection, monkeypatch, tmp_path
):
    """With ERNIE55_LOG_EXPERT_LOAD=1, the step labels every MoE layer's record with its step and micro-batch.

    Two iterations of two micro-batches through ``forward_step`` on a model with one decoder and one MTP MoE layer;
    the window holds the second iteration only, and the first micro-batch after it writes the file.
    """
    import atexit

    from megatron.bridge.models.ernie.modeling_ernie55 import expert_load

    monkeypatch.setattr(expert_load, "_RECORDER", None)
    monkeypatch.setenv(expert_load.ENV_SWITCH, "1")
    monkeypatch.setenv(expert_load.ENV_DIR, str(tmp_path))
    monkeypatch.setenv(expert_load.ENV_STEPS, "1:2")
    model = _build(
        pg_collection,
        _tiny_config(hybrid_layer_pattern="D-DE/DE", num_layers=4, csa_compress_ratios=None),
    )
    recorder = expert_load.expert_load_recorder()
    atexit.unregister(recorder._dump_at_exit)
    _randomize_(model, seed=6)
    from megatron.training import training

    monkeypatch.setattr(training, "update_seqlen_stats_from_cu_seqlens", lambda cu_seqlens: None)
    _run_the_step_on_the_cpu(monkeypatch)
    rows = [
        [
            ([3, 4, 5, 6, 7, 8], [4, 5, 6, 7, 8, IGNORE_LABEL]),
            ([9, 10, 11, 12], [10, 11, 12, IGNORE_LABEL]),
        ]
    ]
    collated = collate_ernie55_rows(rows, pad_token_id=0)

    class _Context:
        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def start(self):
            return None

        def stop(self):
            return None

    state = SimpleNamespace(
        timers=_Context(),
        straggler_timer=_Context(),
        train_state=SimpleNamespace(iteration=0),
        cfg=SimpleNamespace(
            profiling=None,
            rerun_state_machine=SimpleNamespace(
                check_for_nan_in_loss=True, check_for_spiky_loss=False, spiky_loss_factor=10.0
            ),
        ),
    )
    monkeypatch.setattr(ernie55_step, "get_timers", lambda: state.timers)
    monkeypatch.setattr(ernie55_step, "get_train_state", lambda: state.train_state)
    monkeypatch.setattr(ernie55_step, "get_run_config", lambda: state.cfg)
    monkeypatch.setattr(ernie55_step, "_stimer", state.straggler_timer)
    for step in (0, 1, 2):
        state.train_state.iteration = step
        for _ in range(1 if step == 2 else 2):
            output, loss_function = forward_step(iter([collated]), model)
            loss_function(output)[0].backward()
    payload = json.loads((tmp_path / "expert_load_rank00000.json").read_text())
    assert payload["window"] == [1, 2]
    assert [layer["is_mtp_layer"] for layer in payload["layers"]] == [False, True]
    assert [(r["step"], r["microbatch"], r["slot"]) for r in payload["records"]] == [
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
    ]
    # Ten tokens (no padding) per micro-batch reach the experts of each MoE layer, top-k times each.
    topk = model.config.moe_router_topk
    assert all(
        sum(r["routed"]) == 10 * topk and r["received"] == r["routed"] for r in payload["records"]
    )
