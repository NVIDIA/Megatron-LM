# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for the THD full-iteration CUDA graph static-input contract.

Covers the fixed-``num_microbatches`` contract from the THD full-iteration
plan: batch canonicalization outside the captured region, the captured
``get_batch`` fast path, capture-signature enforcement, static PP
communication shapes, and eager-vs-graph loss equality on replay.
"""

import functools
import itertools
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core import ModelParallelConfig, parallel_state
from megatron.core.context_parallel_layout import finalize_packed_seq_params
from megatron.core.context_parallel_layout.routes import build_thd_cp_partition_route
from megatron.core.datasets import data_schedule
from megatron.core.datasets.data_schedule import (
    THD_FULL_ITERATION_STATIC_BATCH_KEY,
    get_batch_on_this_rank_for_sequence_packing,
    prepare_thd_static_batch_for_full_iteration_cuda_graph,
)
from megatron.core.full_cuda_graph import (
    FULL_CUDA_GRAPH_STATIC_METADATA_KEY,
    FullCudaGraphWrapper,
    StaticBufferLoader,
)
from megatron.core.packed_seq_params import PackedSeqParams, pad_sequence_for_thd, resolve_cp_group
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.pipeline_parallel.schedules import get_tensor_shapes
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection,
    ProcessGroupCollection,
)
from megatron.core.tensor_parallel.random import (
    HAVE_TE,
    convert_cuda_rng_state,
    get_cuda_rng_tracker,
    initialize_rng_tracker,
)
from megatron.core.transformer.mtp_sequence_roll import (
    MTPSequenceRollField,
    ZigzagPackedCPRollContext,
    prepare_mtp_sequence_roll_context,
    prepare_mtp_sequence_roll_fields,
)
from megatron.core.utils import is_te_min_version
from megatron.training.training import _resolve_thd_static_batch_pg_collection
from tests.unit_tests.test_utilities import Utils

TOKEN_CAPACITY = 64
MAX_PACKED_SEQS = 8
VOCAB_SIZE = 1024
HIDDEN_SIZE = 32

GRAPH_SAFE_RNG_AVAILABLE = all(
    (
        hasattr(torch.cuda.CUDAGraph, 'register_generator_state'),
        hasattr(torch.Generator, 'graphsafe_set_state'),
        hasattr(torch.Generator, 'graphsafe_get_state'),
        hasattr(torch.Generator, 'clone_state'),
    )
)


def _make_thd_full_iter_config(**overrides):
    """Minimal config namespace satisfying the THD full-iteration batch path."""
    config = SimpleNamespace(
        cuda_graph_impl='full_iteration',
        sequence_packing_scheduler='dp_balanced',
        pad_packed_seq_alignment='max',
        max_seqlen_per_dp_cp_rank=TOKEN_CAPACITY,
        thd_max_packed_sequences=MAX_PACKED_SEQS,
        thd_tail_padding_policy=None,
        cp_partition_mode='zigzag',
        dynamic_context_parallel=False,
        cuda_graph_static_dynamic_cp=False,
        pipeline_model_parallel_layout=None,
        mtp_num_layers=None,
        virtual_pipeline_model_parallel_size=None,
        # Derived field; TransformerConfig.__post_init__ sets it for
        # full_iteration + sequence packing.
        pipeline_p2p_fixed_shape=True,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def _mpu_pg_collection():
    """The language-model process groups pretrain_gpt.get_batch falls back to."""
    return ProcessGroupCollection.use_mpu_process_groups(
        required_pgs=['tp', 'pp', 'cp', 'tp_cp', 'dynamic_cp', 'dynamic_tp_cp']
    )


def _make_raw_packed_batch(sequence_lengths, seed, device='cuda', with_tokens=True):
    """Build one raw scheduler-style packed batch with the given seqlens."""
    generator = torch.Generator(device='cpu').manual_seed(seed)
    total = sum(sequence_lengths)
    tokens = torch.randint(0, VOCAB_SIZE - 2, (total,), generator=generator, dtype=torch.int64).to(
        device
    )
    position_ids = torch.cat(
        [torch.arange(length, dtype=torch.int64) for length in sequence_lengths]
    ).to(device)
    cu_seqlens = torch.tensor(
        [0] + list(itertools.accumulate(sequence_lengths)), dtype=torch.int32, device=device
    )
    batch = {
        'tokens': tokens if with_tokens else None,
        'position_ids': position_ids if with_tokens else None,
        'labels': tokens + 1 if with_tokens else None,
        'loss_mask': torch.ones(total, dtype=torch.float32, device=device) if with_tokens else None,
        'cu_seqlens': cu_seqlens,
        'cu_seqlens_padded': cu_seqlens.clone(),
        'max_seqlen': torch.tensor([max(sequence_lengths)], dtype=torch.int32, device=device),
    }
    return batch


class _FakeCPGroup:
    """Two-rank CP geometry for single-rank static-metadata lifecycle tests."""

    def __init__(self, size=2, rank=0, global_ranks=None):
        self._size = size
        self._rank = rank
        self.global_ranks = tuple(range(size)) if global_ranks is None else tuple(global_ranks)

    def size(self):
        return self._size

    def rank(self):
        return self._rank


_FAKE_CP_GROUP = _FakeCPGroup()


def _pad_boundaries(boundaries):
    """Pad one boundary list to the configured graph-static metadata width."""
    return list(boundaries) + [boundaries[-1]] * (MAX_PACKED_SEQS + 1 - len(boundaries))


def _make_dynamic_cp_batch_outputs(
    group,
    boundaries,
    *,
    seed,
    cp_partition_mode='zigzag',
    host_boundaries=None,
    split_mismatch=False,
    zigzag_cp_min_chunk_size=None,
    device='cuda',
):
    """Build already-sliced outputs for certificate-only dynamic-CP tests.

    Follows dev #7045's PackedSeqParams form: an effective CP1 microbatch carries
    ``cp_group=None`` and its realized size-1 group in ``cp_singleton_group``. Since
    DCP V2 the eager path passes that group as ``cp_group`` instead and
    ``finalize_packed_seq_params`` moves it; callers can switch the form.
    """
    generator = torch.Generator(device='cpu').manual_seed(seed)
    tokens = torch.randint(0, VOCAB_SIZE - 2, (1, TOKEN_CAPACITY), generator=generator).to(device)
    labels = (tokens + 1).clone()
    loss_mask = torch.ones((1, TOKEN_CAPACITY), dtype=torch.float32, device=device)
    position_ids = torch.arange(TOKEN_CAPACITY, dtype=torch.int64, device=device).unsqueeze(0)
    padding_mask = torch.zeros((1, TOKEN_CAPACITY), dtype=torch.bool, device=device)
    cu_seqlens = torch.tensor(_pad_boundaries(boundaries), dtype=torch.int32, device=device)
    packed_seq_params = PackedSeqParams(
        qkv_format='thd',
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens,
        cu_seqlens_kv_padded=cu_seqlens,
        max_seqlen_q=int(boundaries[-1]),
        max_seqlen_kv=int(boundaries[-1]),
        local_cp_size=group.size(),
        cp_group=group if group.size() > 1 else None,
        cp_singleton_group=group if group.size() == 1 else None,
        cp_partition_mode=cp_partition_mode,
        pad_between_seqs=True,
        zigzag_cp_min_chunk_size=zigzag_cp_min_chunk_size,
    )
    if group.size() > 1:
        packed_seq_params.cp_partition_route = build_thd_cp_partition_route(
            cu_seqlens, cp_size=group.size(), cp_rank=group.rank(), device=cu_seqlens.device
        )
        if split_mismatch:
            split_sizes = packed_seq_params.cp_partition_route.zigzag_split_sizes
            assert len(split_sizes) >= 2 and split_sizes[1] > 0
            split_sizes[0] += 1
            split_sizes[1] -= 1
    if host_boundaries is not None:
        packed_seq_params.thd_cp_host_cu_seqlens_q = list(host_boundaries)
        packed_seq_params.thd_cp_host_cu_seqlens_kv = list(host_boundaries)
    return (tokens, labels, loss_mask, None, position_ids, packed_seq_params, padding_mask)


def _finalize_with_fake_cp(packed_seq_params):
    """Attach representative CP>1 metadata without requiring a second process."""
    packed_seq_params.cp_group = _FAKE_CP_GROUP
    cu_seqlens = packed_seq_params.cu_seqlens_q_padded
    packed_seq_params.cp_partition_route = build_thd_cp_partition_route(
        cu_seqlens,
        cp_size=_FAKE_CP_GROUP.size(),
        cp_rank=_FAKE_CP_GROUP.rank(),
        device=cu_seqlens.device,
    )
    host_cu = []
    for value in cu_seqlens.cpu().tolist():
        if not host_cu or value != host_cu[-1]:
            host_cu.append(value)
    packed_seq_params.thd_cp_host_cu_seqlens_q = host_cu
    packed_seq_params.thd_cp_host_cu_seqlens_kv = host_cu
    return packed_seq_params


def _reset_full_cuda_graph_state():
    FullCudaGraphWrapper.reset_cuda_graph()


@pytest.fixture(autouse=True)
def _clean_wrapper_state():
    """Class-level graph/buffer state must not leak across tests."""
    _reset_full_cuda_graph_state()
    yield
    _reset_full_cuda_graph_state()


class TestThdStaticBatchPreparation:
    """Canonicalization outside the graph produces one fixed static spec."""

    def setup_method(self, method):
        Utils.initialize_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _prepare_dynamic_cp_batch(
        self,
        monkeypatch,
        group,
        boundaries,
        *,
        seed,
        cp_partition_mode='zigzag',
        host_boundaries=None,
        split_mismatch=False,
        local_cp_size=None,
        zigzag_cp_min_chunk_size=None,
        mtp_num_layers=None,
    ):
        outputs = _make_dynamic_cp_batch_outputs(
            group,
            boundaries,
            seed=seed,
            cp_partition_mode=cp_partition_mode,
            host_boundaries=host_boundaries,
            split_mismatch=split_mismatch,
            zigzag_cp_min_chunk_size=zigzag_cp_min_chunk_size,
        )
        if local_cp_size is not None:
            outputs[5].local_cp_size = local_cp_size

        def _get_batch(*args, dynamic_cp=False, **kwargs):
            assert dynamic_cp, "Static-certified preparation must preserve dynamic-CP batch mode."
            return outputs

        monkeypatch.setattr(
            data_schedule, 'get_batch_on_this_rank_for_sequence_packing', _get_batch
        )
        monkeypatch.setattr(data_schedule, 'finalize_packed_seq_params', lambda params: params)
        monkeypatch.setattr(
            torch.distributed,
            'get_process_group_ranks',
            lambda process_group: list(process_group.global_ranks),
        )
        config = _make_thd_full_iter_config(
            dynamic_context_parallel=True,
            cuda_graph_static_dynamic_cp=True,
            sequence_packing_scheduler='default_dynamic_cp',
            cp_partition_mode=cp_partition_mode,
            mtp_num_layers=mtp_num_layers,
        )
        return prepare_thd_static_batch_for_full_iteration_cuda_graph(iter([{}]), config=config)

    def test_dynamic_cp_static_slot_preserves_graph_safe_zigzag_mtp_certificate(self, monkeypatch):
        group = _FakeCPGroup(size=2, global_ranks=(4, 9))
        batch = self._prepare_dynamic_cp_batch(
            monkeypatch,
            group,
            [0, 32, 64, 2 * TOKEN_CAPACITY],
            seed=73,
            zigzag_cp_min_chunk_size=8,
            mtp_num_layers=7,
        )
        metadata = batch[FULL_CUDA_GRAPH_STATIC_METADATA_KEY]
        assert metadata['thd_dynamic_cp']['validation_error'] is None
        assert metadata['thd_cp_layout']['zigzag_cp_min_chunk_size'] == 8

        static_batch = StaticBufferLoader()(batch, 'training', 0)
        packed_seq_params = get_batch_on_this_rank_for_sequence_packing(
            iter([static_batch]), config=_make_thd_full_iter_config(mtp_num_layers=7)
        )[5]
        assert packed_seq_params.zigzag_cp_min_chunk_size == 8
        context = prepare_mtp_sequence_roll_context(
            static_batch['tokens'], group, packed_seq_params
        )
        assert isinstance(context, ZigzagPackedCPRollContext)
        assert context.min_chunk_size == 8

        monkeypatch.setattr(
            torch.distributed,
            'get_rank',
            lambda group=None: group.rank() if isinstance(group, _FakeCPGroup) else 0,
        )
        monkeypatch.setattr(
            'megatron.core.transformer.mtp_sequence_roll.'
            '_exchange_zigzag_packed_cp_roll_field_halos',
            lambda fields, transport, **kwargs: {
                field.key: field.source.new_full(
                    (2 * transport.front_prefix_rows.numel(), *field.source.shape[1:]),
                    field.fill_value,
                )
                for field in fields
            },
        )
        fields = [MTPSequenceRollField('input_ids', static_batch['tokens'], -1, 0, 0)]
        prepared = prepare_mtp_sequence_roll_fields(context, fields, max_offset=8)
        assert prepared is not None
        assert prepared.max_offset == 8
        assert prepared.materialize('input_ids', 8).shape == static_batch['tokens'].shape

    @pytest.mark.parametrize('certificate', [None, 0, 7])
    def test_dynamic_cp_defers_unsafe_zigzag_mtp_certificate_to_consensus(
        self, monkeypatch, certificate
    ):
        group = _FakeCPGroup(size=2, global_ranks=(4, 9))
        batch = self._prepare_dynamic_cp_batch(
            monkeypatch,
            group,
            [0, 32, 64, 2 * TOKEN_CAPACITY],
            seed=74,
            zigzag_cp_min_chunk_size=certificate,
            mtp_num_layers=7,
        )
        metadata = batch[FULL_CUDA_GRAPH_STATIC_METADATA_KEY]
        assert 'mtp_num_layers + 1 (8)' in metadata['thd_dynamic_cp']['validation_error']
        assert 'thd_cp_layout' not in metadata

        wrapper = FullCudaGraphWrapper(
            lambda **kwargs: None, require_global_static_metadata_consensus=True
        )
        wrapper.static_loader.begin_batch('training', defer_static_metadata_mismatch=True)
        wrapper.static_loader(batch, 'training', 0)
        with pytest.raises(RuntimeError, match='legacy cumulative-roll fallback'):
            wrapper._check_global_static_metadata_consensus('training')

        assert StaticBufferLoader.static_buffers['training'] == []

    def test_dynamic_cp_rejects_certificate_tightened_by_final_padding(self, monkeypatch):
        """The full-iteration gate consumes the post-padding scheduler certificate."""
        group = _FakeCPGroup(size=2, global_ranks=(4, 9))
        cu_seqlens = torch.tensor([0, 32], dtype=torch.int32, device='cuda')
        packed_seq_params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens,
            cu_seqlens_kv_padded=cu_seqlens,
            max_seqlen_q=32,
            max_seqlen_kv=32,
            local_cp_size=2,
            cp_group=group,
            cp_partition_mode='zigzag',
            zigzag_cp_min_chunk_size=8,
        )
        tokens = torch.ones((1, 16), dtype=torch.int64, device='cuda')
        _, _, _, _, padded_params, _ = pad_sequence_for_thd(
            tokens,
            None,
            None,
            None,
            packed_seq_params,
            target_len=30,
            tail_padding_policy='append_dummy_seq',
            cp_size=2,
            cp_rank=0,
        )
        assert padded_params.zigzag_cp_min_chunk_size == 7

        monkeypatch.setattr(
            torch.distributed,
            'get_process_group_ranks',
            lambda process_group: list(process_group.global_ranks),
        )
        signature = data_schedule._build_thd_full_iteration_dynamic_cp_signature(
            padded_params, config=_make_thd_full_iter_config(mtp_num_layers=7)
        )
        assert 'mtp_num_layers + 1 (8)' in signature['validation_error']

    def test_dynamic_cp_rejects_certificate_tightened_by_pre_slice_padding(self, monkeypatch):
        """DCP V2 pads before the CP slice; the refreshed certificate reaches the gate."""
        group = _FakeCPGroup(size=2, global_ranks=(4, 9))
        cu_seqlens = torch.tensor([0, 32, 32], dtype=torch.int32, device='cuda')
        # A 28-token dummy tail appended before the CP slice caps the certificate at 7.
        cu_seqlens_padded = torch.tensor([0, 32, 60], dtype=torch.int32, device='cuda')
        certificate = data_schedule._refresh_zigzag_cp_certificate(
            torch.tensor(8, dtype=torch.int32), cu_seqlens_padded, cp_size=2
        )
        assert certificate.item() == 7
        packed_seq_params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens_padded,
            cu_seqlens_kv_padded=cu_seqlens_padded,
            max_seqlen_q=32,
            max_seqlen_kv=32,
            local_cp_size=2,
            cp_group=group,
            cp_partition_mode='zigzag',
            # The batch's scalar D2H hands PackedSeqParams a host int.
            zigzag_cp_min_chunk_size=int(certificate),
        )

        monkeypatch.setattr(
            torch.distributed,
            'get_process_group_ranks',
            lambda process_group: list(process_group.global_ranks),
        )
        signature = data_schedule._build_thd_full_iteration_dynamic_cp_signature(
            packed_seq_params, config=_make_thd_full_iter_config(mtp_num_layers=7)
        )
        assert 'mtp_num_layers + 1 (8)' in signature['validation_error']

    @pytest.mark.parametrize(
        'sequence_lengths', [[10, 20, 5], [TOKEN_CAPACITY], [3, 3, 3, 3], [1, TOKEN_CAPACITY - 1]]
    )
    def test_different_seq_distributions_same_static_spec(self, sequence_lengths):
        config = _make_thd_full_iter_config()
        batch = prepare_thd_static_batch_for_full_iteration_cuda_graph(
            iter([_make_raw_packed_batch(sequence_lengths, seed=17)]),
            config=config,
            pg_collection=_mpu_pg_collection(),
        )

        assert batch[THD_FULL_ITERATION_STATIC_BATCH_KEY]
        for key in ('tokens', 'labels', 'loss_mask', 'position_ids', 'padding_mask'):
            assert batch[key].shape == (1, TOKEN_CAPACITY), key
        assert batch['cu_seqlens'].numel() == MAX_PACKED_SEQS + 1
        assert batch['cu_seqlens_padded'].numel() == MAX_PACKED_SEQS + 1
        # Unused tail entries must repeat the final cumulative length.
        num_real = len(sequence_lengths)
        total = sum(sequence_lengths)
        cu = batch['cu_seqlens'].cpu()
        assert cu[num_real].item() == total
        assert (cu[num_real + 1 :] == TOKEN_CAPACITY).all()
        # max_seqlen must be the static config upper bound, not the batch max.
        assert batch['max_seqlen'] == TOKEN_CAPACITY

        # Real tokens keep their positions; the tail is masked as padding.
        padding_mask = batch['padding_mask'][0].cpu()
        assert not padding_mask[:total].any()
        assert padding_mask[total:].all()

    @pytest.mark.parametrize('tail_padding_policy', ['append_dummy_seq', 'extend_last'])
    def test_fast_path_preserves_padding_contract(self, tail_padding_policy):
        config = _make_thd_full_iter_config(thd_tail_padding_policy=tail_padding_policy)
        batch = prepare_thd_static_batch_for_full_iteration_cuda_graph(
            iter([_make_raw_packed_batch([7, 9], seed=3)]),
            config=config,
            pg_collection=_mpu_pg_collection(),
        )

        tokens, labels, loss_mask, attention_mask, position_ids, psp, padding_mask = (
            get_batch_on_this_rank_for_sequence_packing(iter([batch]), config=config)
        )

        # The captured path must return the static buffer tensors themselves.
        assert tokens is batch['tokens']
        assert labels is batch['labels']
        assert loss_mask is batch['loss_mask']
        assert position_ids is batch['position_ids']
        assert padding_mask is batch['padding_mask']
        assert attention_mask is None
        assert psp.qkv_format == 'thd'
        assert psp.cu_seqlens_q is batch['cu_seqlens']
        assert psp.cu_seqlens_kv is batch['cu_seqlens']
        assert psp.cu_seqlens_q_padded is batch['cu_seqlens_padded']
        assert psp.cu_seqlens_kv_padded is batch['cu_seqlens_padded']
        assert psp.max_seqlen_q == TOKEN_CAPACITY
        assert psp.max_seqlen_kv == TOKEN_CAPACITY
        assert batch['pad_between_seqs'] is True
        assert psp.pad_between_seqs is True
        assert padding_mask[0, :16].logical_not().all()
        assert padding_mask[0, 16:].all()

        if tail_padding_policy == 'append_dummy_seq':
            assert batch['cu_seqlens'][:4].tolist() == [0, 7, 16, TOKEN_CAPACITY]
            assert batch['cu_seqlens_padded'][:4].tolist() == [0, 7, 16, TOKEN_CAPACITY]
            assert (batch['cu_seqlens'][3:] == TOKEN_CAPACITY).all()
            assert (batch['cu_seqlens_padded'][3:] == TOKEN_CAPACITY).all()
        else:
            assert batch['cu_seqlens'][:3].tolist() == [0, 7, 16]
            assert batch['cu_seqlens_padded'][:3].tolist() == [0, 7, TOKEN_CAPACITY]
            assert (batch['cu_seqlens'][2:] == 16).all()
            assert (batch['cu_seqlens_padded'][2:] == TOKEN_CAPACITY).all()

    def test_oversized_pack_is_rejected(self):
        config = _make_thd_full_iter_config()
        too_many_seqs = [4] * (MAX_PACKED_SEQS + 1)
        with pytest.raises(AssertionError):
            prepare_thd_static_batch_for_full_iteration_cuda_graph(
                iter([_make_raw_packed_batch(too_many_seqs, seed=5)]),
                config=config,
                pg_collection=_mpu_pg_collection(),
            )

    def test_prepare_is_repeatable_on_same_raw_batch(self):
        """The PagedStashRunner overflow fallback replays the same raw batches,
        so canonicalizing one raw batch twice must work and be deterministic."""
        config = _make_thd_full_iter_config()
        raw = _make_raw_packed_batch([7, 9], seed=3)
        first = prepare_thd_static_batch_for_full_iteration_cuda_graph(
            iter([raw]), config=config, pg_collection=_mpu_pg_collection()
        )
        second = prepare_thd_static_batch_for_full_iteration_cuda_graph(
            iter([raw]), config=config, pg_collection=_mpu_pg_collection()
        )
        for key in (
            'tokens',
            'labels',
            'loss_mask',
            'position_ids',
            'padding_mask',
            'cu_seqlens',
            'cu_seqlens_padded',
        ):
            assert torch.equal(first[key], second[key]), key
        assert first['max_seqlen'] == second['max_seqlen']
        assert first['pad_between_seqs'] is second['pad_between_seqs']

    def test_cp1_static_slot_rebuilds_packed_params_when_boundaries_change(self):
        """CP1 keeps dynamic packed boundaries and must not retain layout caches."""
        config = _make_thd_full_iter_config()
        loader = StaticBufferLoader()

        first = prepare_thd_static_batch_for_full_iteration_cuda_graph(
            iter([_make_raw_packed_batch([7, 9], seed=3)]),
            config=config,
            pg_collection=_mpu_pg_collection(),
        )
        static_batch = loader(first, 'training', 0)
        first_params = get_batch_on_this_rank_for_sequence_packing(
            iter([static_batch]), config=config
        )[5]

        second = prepare_thd_static_batch_for_full_iteration_cuda_graph(
            iter([_make_raw_packed_batch([8, 8], seed=4)]),
            config=config,
            pg_collection=_mpu_pg_collection(),
        )
        static_batch = loader(second, 'training', 0)
        second_params = get_batch_on_this_rank_for_sequence_packing(
            iter([static_batch]), config=config
        )[5]

        assert second_params is not first_params
        assert second_params.cu_seqlens_q is static_batch['cu_seqlens']
        assert second_params.cu_seqlens_q_padded is static_batch['cu_seqlens_padded']
        assert torch.equal(
            second_params.cu_seqlens_q[:3],
            torch.tensor([0, 8, 16], device='cuda', dtype=torch.int32),
        )

    def test_cp_metadata_uses_stable_slot_and_rejects_geometry_change(self, monkeypatch):
        """CP>1 Python route metadata is fixed while tensor payloads remain updateable."""
        monkeypatch.setattr(data_schedule, 'finalize_packed_seq_params', _finalize_with_fake_cp)
        config = _make_thd_full_iter_config()
        loader = StaticBufferLoader()

        first = prepare_thd_static_batch_for_full_iteration_cuda_graph(
            iter([_make_raw_packed_batch([8, 8], seed=3)]),
            config=config,
            pg_collection=_mpu_pg_collection(),
        )
        assert FULL_CUDA_GRAPH_STATIC_METADATA_KEY in first
        static_batch = loader(first, 'training', 0)
        first_tokens = static_batch['tokens'].clone()
        first_outputs = get_batch_on_this_rank_for_sequence_packing(
            iter([static_batch]), config=config
        )
        first_params = first_outputs[5]
        first_route = first_params.cp_partition_route
        assert sum(first_route.zigzag_split_sizes) == TOKEN_CAPACITY // 2
        assert sum(first_route.contiguous_split_sizes) == TOKEN_CAPACITY // 2
        assert first_route.contiguous_index is not None
        assert first_route.contiguous_index.numel() == TOKEN_CAPACITY // 2
        first_route_ptr = first_route.contiguous_index.data_ptr()
        assert first_params.thd_cp_host_cu_seqlens_q == [0, 8, 16, TOKEN_CAPACITY]
        assert first_params.thd_cp_host_cu_seqlens_kv == [0, 8, 16, TOKEN_CAPACITY]

        # The ordinary pretrain get_batch finalizer must recognize that the
        # static fast path already finalized the metadata outside capture.
        from megatron.core.context_parallel_layout import routes

        monkeypatch.setattr(
            routes,
            'prebuild_thd_cp_partition_routes',
            lambda *args, **kwargs: pytest.fail('CP route rebuilt on the captured path'),
        )
        assert finalize_packed_seq_params(first_params) is first_params

        second = prepare_thd_static_batch_for_full_iteration_cuda_graph(
            iter([_make_raw_packed_batch([8, 8], seed=4)]),
            config=config,
            pg_collection=_mpu_pg_collection(),
        )
        static_batch_again = loader(second, 'training', 0)
        second_outputs = get_batch_on_this_rank_for_sequence_packing(
            iter([static_batch_again]), config=config
        )
        second_params = second_outputs[5]
        assert second_params is first_params
        assert second_params.cp_partition_route.contiguous_index.data_ptr() == first_route_ptr
        assert not torch.equal(static_batch_again['tokens'], first_tokens)

        changed_geometry = prepare_thd_static_batch_for_full_iteration_cuda_graph(
            iter([_make_raw_packed_batch([4, 12], seed=5)]),
            config=config,
            pg_collection=_mpu_pg_collection(),
        )
        with pytest.raises(RuntimeError, match='static input metadata changed'):
            loader(changed_geometry, 'training', 0)

    def test_dynamic_cp1_restores_topology_while_valid_boundaries_change(self, monkeypatch):
        """Effective CP1 keeps its certified group while token boundaries remain inputs."""
        group = _FakeCPGroup(size=1, global_ranks=(7,))
        loader = StaticBufferLoader()

        first = self._prepare_dynamic_cp_batch(
            monkeypatch, group, [0, 7, 16, TOKEN_CAPACITY], seed=31
        )
        static_batch = loader(first, 'training', 0)
        first_params = get_batch_on_this_rank_for_sequence_packing(
            iter([static_batch]), config=_make_thd_full_iter_config()
        )[5]
        topology = first[FULL_CUDA_GRAPH_STATIC_METADATA_KEY]['thd_dynamic_cp']
        assert topology['local_cp_size'] == 1
        assert topology['cp_group_global_ranks'] == (7,)
        assert first_params.local_cp_size == 1
        assert first_params.cp_group is None
        assert first_params.cp_singleton_group is group

        second = self._prepare_dynamic_cp_batch(
            monkeypatch, group, [0, 8, 16, TOKEN_CAPACITY], seed=32
        )
        static_batch = loader(second, 'training', 0)
        second_params = get_batch_on_this_rank_for_sequence_packing(
            iter([static_batch]), config=_make_thd_full_iter_config()
        )[5]

        assert second_params is not first_params
        assert second_params.local_cp_size == 1
        assert second_params.cp_group is None
        assert second_params.cp_singleton_group is group
        assert second_params.cu_seqlens_q[:4].tolist() == [0, 8, 16, TOKEN_CAPACITY]

    def test_dynamic_cp2_stable_certificate_reuses_route_and_metadata(self, monkeypatch):
        group = _FakeCPGroup(size=2, global_ranks=(4, 9))
        loader = StaticBufferLoader()
        boundaries = [0, 16, 32, 2 * TOKEN_CAPACITY]
        host_boundaries = [0, 16, 32, 2 * TOKEN_CAPACITY]

        first = self._prepare_dynamic_cp_batch(
            monkeypatch, group, boundaries, seed=41, host_boundaries=host_boundaries
        )
        static_batch = loader(first, 'training', 0)
        first_params = get_batch_on_this_rank_for_sequence_packing(
            iter([static_batch]), config=_make_thd_full_iter_config()
        )[5]
        first_route_ptr = first_params.cp_partition_route.contiguous_index.data_ptr()

        second = self._prepare_dynamic_cp_batch(
            monkeypatch, group, boundaries, seed=42, host_boundaries=host_boundaries
        )
        static_batch = loader(second, 'training', 0)
        second_params = get_batch_on_this_rank_for_sequence_packing(
            iter([static_batch]), config=_make_thd_full_iter_config()
        )[5]

        assert second_params is first_params
        assert second_params.local_cp_size == 2
        assert second_params.cp_group is group
        assert second_params.cp_partition_route.contiguous_index.data_ptr() == first_route_ptr

    @pytest.mark.parametrize(
        'mismatch', ['bucket', 'boundary', 'host_boundary', 'group', 'partition', 'split']
    )
    def test_dynamic_cp_certificate_rejects_realized_schedule_mismatch(self, monkeypatch, mismatch):
        group = _FakeCPGroup(size=2, global_ranks=(4, 9))
        loader = StaticBufferLoader()
        first = self._prepare_dynamic_cp_batch(
            monkeypatch,
            group,
            [0, 16, 32, 2 * TOKEN_CAPACITY],
            seed=51,
            host_boundaries=[0, 16, 32, 2 * TOKEN_CAPACITY],
        )
        loader(first, 'training', 0)

        next_group = group
        next_boundaries = [0, 16, 32, 2 * TOKEN_CAPACITY]
        next_host_boundaries = list(next_boundaries)
        next_partition_mode = 'zigzag'
        split_mismatch = False
        if mismatch == 'bucket':
            next_group = _FakeCPGroup(size=1, global_ranks=(4,))
            next_boundaries = [0, 16, 32, TOKEN_CAPACITY]
            next_host_boundaries = list(next_boundaries)
        elif mismatch == 'boundary':
            next_boundaries = [0, 8, 32, 2 * TOKEN_CAPACITY]
            next_host_boundaries = list(next_boundaries)
        elif mismatch == 'host_boundary':
            next_host_boundaries = [0, 8, 32, 2 * TOKEN_CAPACITY]
        elif mismatch == 'group':
            # Same membership is still a mismatch: the captured collective is
            # bound to the original ProcessGroup object.
            next_group = _FakeCPGroup(size=2, global_ranks=(4, 9))
        elif mismatch == 'partition':
            next_partition_mode = 'contiguous'
        elif mismatch == 'split':
            split_mismatch = True

        changed = self._prepare_dynamic_cp_batch(
            monkeypatch,
            next_group,
            next_boundaries,
            seed=52,
            cp_partition_mode=next_partition_mode,
            host_boundaries=next_host_boundaries,
            split_mismatch=split_mismatch,
        )
        with pytest.raises(RuntimeError, match='static input metadata changed'):
            loader(changed, 'training', 0)

    def test_dynamic_cp_mismatch_consensus_fails_every_rank_before_replay(self):
        wrapper = FullCudaGraphWrapper(
            lambda **kwargs: None, require_global_static_metadata_consensus=True
        )
        wrapper.static_loader.begin_batch('training', defer_static_metadata_mismatch=True)
        if torch.distributed.get_rank() == 0:
            wrapper.static_loader.static_metadata_mismatch = 'rank-local layout mismatch.'

        with pytest.raises(RuntimeError, match='before capture or replay'):
            wrapper._check_global_static_metadata_consensus('training')

    def test_invalid_dynamic_cp_topology_is_deferred_to_global_consensus(self, monkeypatch):
        group = _FakeCPGroup(size=2, global_ranks=(4, 9))
        invalid = self._prepare_dynamic_cp_batch(
            monkeypatch, group, [0, 16, 32, 2 * TOKEN_CAPACITY], seed=61, local_cp_size=1
        )
        wrapper = FullCudaGraphWrapper(
            lambda **kwargs: None, require_global_static_metadata_consensus=True
        )
        wrapper.static_loader.begin_batch('training', defer_static_metadata_mismatch=True)
        wrapper.static_loader(invalid, 'training', 0)

        with pytest.raises(RuntimeError, match='inconsistent topology'):
            wrapper._check_global_static_metadata_consensus('training')

        assert StaticBufferLoader.static_buffers['training'] == []

    def test_dynamic_cp_certificate_rejects_missing_raw_group_before_finalize(self, monkeypatch):
        """The ordinary static-CP fallback must not manufacture a DCP certificate."""
        group = _FakeCPGroup(size=2, global_ranks=(4, 9))
        outputs = _make_dynamic_cp_batch_outputs(group, [0, 16, 32, 2 * TOKEN_CAPACITY], seed=62)
        outputs[5].cp_group = None

        def _get_batch(*args, dynamic_cp=False, **kwargs):
            assert dynamic_cp
            return outputs

        monkeypatch.setattr(
            data_schedule, 'get_batch_on_this_rank_for_sequence_packing', _get_batch
        )
        monkeypatch.setattr(
            data_schedule,
            'finalize_packed_seq_params',
            lambda params: pytest.fail('invalid raw DCP metadata must not be finalized'),
        )
        config = _make_thd_full_iter_config(
            dynamic_context_parallel=True,
            cuda_graph_static_dynamic_cp=True,
            sequence_packing_scheduler='default_dynamic_cp',
        )

        batch = prepare_thd_static_batch_for_full_iteration_cuda_graph(iter([{}]), config=config)
        topology = batch[FULL_CUDA_GRAPH_STATIC_METADATA_KEY]['thd_dynamic_cp']
        assert 'realized CP process group' in topology['validation_error']
        assert topology['cp_group_identity'] is None
        assert topology['cp_group_global_ranks'] == ()

    @pytest.mark.parametrize('mismatch', ['current_signature', 'captured_signature'])
    def test_signature_consensus_fails_before_data_read(self, monkeypatch, mismatch):
        wrapper = FullCudaGraphWrapper(
            lambda **kwargs: None, require_global_static_metadata_consensus=True
        )
        data_read_called = False

        def _data_read(*args, **kwargs):
            nonlocal data_read_called
            data_read_called = True
            raise AssertionError('signature consensus must run before data_read')

        def _all_gather_into_tensor(output, local_state):
            gathered = local_state.repeat(2, 1)
            if mismatch == 'current_signature':
                gathered[1, 0] += 1
            else:
                gathered[1, -1] = 1
            output.copy_(gathered.flatten())

        monkeypatch.setattr(wrapper, 'data_read', _data_read)
        monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: 2)
        monkeypatch.setattr(torch.distributed, 'all_gather_into_tensor', _all_gather_into_tensor)

        with pytest.raises(RuntimeError, match='before reading data, capture, or replay'):
            wrapper(
                model=torch.nn.Identity().cuda(),
                data_iterator=None,
                num_microbatches=2,
                seq_length=TOKEN_CAPACITY,
                forward_only=False,
            )

        assert not data_read_called


def test_resolve_thd_static_batch_pg_collection(monkeypatch):
    language_model_pgs = ProcessGroupCollection()
    model_pgs = ProcessGroupCollection()
    mpu_pgs = ProcessGroupCollection()
    multimodule_pgs = MultiModuleProcessGroupCollection(
        module_pgs={'language_model': language_model_pgs},
        language_model_module_name='language_model',
    )
    assert _resolve_thd_static_batch_pg_collection(language_model_pgs) is language_model_pgs
    assert (
        _resolve_thd_static_batch_pg_collection(language_model_pgs, model_pgs) is language_model_pgs
    )
    # Without a schedule carrier, use the model's groups, as the eager get_batch does.
    assert _resolve_thd_static_batch_pg_collection(None, model_pgs) is model_pgs
    # Since DCP V2 the packed-batch path requires a collection: fall back to MPU's groups.
    requested = []

    def use_mpu_process_groups(required_pgs=None):
        requested.append(required_pgs)
        return mpu_pgs

    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", use_mpu_process_groups)
    assert _resolve_thd_static_batch_pg_collection(None) is mpu_pgs
    assert requested == [["tp", "pp", "cp", "tp_cp", "dynamic_cp", "dynamic_tp_cp"]]
    with pytest.raises(ValueError, match='does not support MultiModuleProcessGroupCollection'):
        _resolve_thd_static_batch_pg_collection(None, multimodule_pgs)

    with pytest.raises(ValueError, match='does not support MultiModuleProcessGroupCollection'):
        _resolve_thd_static_batch_pg_collection(multimodule_pgs)

    no_language_model_pgs = MultiModuleProcessGroupCollection(
        module_pgs={'encoder': ProcessGroupCollection()}, language_model_module_name=None
    )
    with pytest.raises(ValueError, match='does not support MultiModuleProcessGroupCollection'):
        _resolve_thd_static_batch_pg_collection(no_language_model_pgs)


def test_stage_specific_reset_preserves_other_graph_state():
    FullCudaGraphWrapper.result = {'training': object(), 'validation': object()}
    FullCudaGraphWrapper.capture_signature = {
        'training': {'num_microbatches': 2},
        'validation': {'num_microbatches': 1},
    }
    StaticBufferLoader.static_buffers = {
        'training': [{'tokens': object()}],
        'validation': [{'tokens': object()}],
    }

    validation_result = FullCudaGraphWrapper.result['validation']
    validation_signature = FullCudaGraphWrapper.capture_signature['validation']
    validation_buffers = StaticBufferLoader.static_buffers['validation']
    FullCudaGraphWrapper.reset_cuda_graph(stage='training')

    assert FullCudaGraphWrapper.result['training'] is None
    assert FullCudaGraphWrapper.capture_signature['training'] is None
    assert StaticBufferLoader.static_buffers['training'] == []
    assert FullCudaGraphWrapper.result['validation'] is validation_result
    assert FullCudaGraphWrapper.capture_signature['validation'] is validation_signature
    assert StaticBufferLoader.static_buffers['validation'] is validation_buffers


@pytest.mark.parametrize("dcp_v2_form", [False, True], ids=["cp_singleton_group", "cp_group"])
def test_dynamic_cp1_dev_contract_certifies_and_finalizes_after_static_round_trip(
    monkeypatch, dcp_v2_form
):
    """CPU regression for the CP1 forms of a dynamic-CP microbatch.

    Dev #7045 represented an effective CP1 microbatch as cp_group=None plus
    cp_singleton_group; since DCP V2 (#7047) the eager path passes the realized size-1
    group as cp_group and finalize_packed_seq_params moves it to cp_singleton_group.
    The certificate, the static slot's CP metadata, the captured get_batch fast path and
    the finalization in pretrain_{gpt,hybrid}.get_batch must all keep the realized
    singleton group; none of them may fall back to the model's static CP group.
    """
    singleton = _FakeCPGroup(size=1, global_ranks=(7,))
    static_cp_group = _FakeCPGroup(size=4, global_ranks=(0, 1, 2, 3))
    outputs = _make_dynamic_cp_batch_outputs(
        singleton, [0, 7, 16, TOKEN_CAPACITY], seed=34, device='cpu'
    )
    assert outputs[5].cp_group is None and outputs[5].cp_singleton_group is singleton
    if dcp_v2_form:
        outputs[5].cp_group = singleton
        outputs[5].cp_singleton_group = None

    def _get_batch(*args, dynamic_cp=False, **kwargs):
        assert dynamic_cp
        return outputs

    monkeypatch.setattr(data_schedule, 'get_batch_on_this_rank_for_sequence_packing', _get_batch)
    # Since DCP V2, data_schedule imports mtp_on_this_rank under this alias.
    monkeypatch.setattr(data_schedule, 'mtp_on_this_pipeline_rank', lambda *args, **kwargs: False)
    monkeypatch.setattr(
        parallel_state, 'get_context_parallel_group', lambda *args, **kwargs: static_cp_group
    )
    monkeypatch.setattr(
        torch.distributed, 'get_process_group_ranks', lambda group: list(group.global_ranks)
    )
    config = _make_thd_full_iter_config(
        dynamic_context_parallel=True,
        cuda_graph_static_dynamic_cp=True,
        sequence_packing_scheduler='default_dynamic_cp',
    )

    static_batch = prepare_thd_static_batch_for_full_iteration_cuda_graph(iter([{}]), config=config)

    static_metadata = static_batch[FULL_CUDA_GRAPH_STATIC_METADATA_KEY]
    topology = static_metadata['thd_dynamic_cp']
    assert topology['validation_error'] is None
    assert topology['local_cp_size'] == 1
    assert topology['cp_group_identity'] == id(singleton)
    assert topology['cp_group_global_ranks'] == (7,)
    assert 'thd_cp_layout' not in static_metadata

    # The module-level import is the real function: the static-batch fast path.
    packed_seq_params = get_batch_on_this_rank_for_sequence_packing(
        iter([static_batch]), config=config
    )[5]
    assert packed_seq_params.local_cp_size == 1
    assert packed_seq_params.cp_group is None
    assert packed_seq_params.cp_singleton_group is singleton

    finalize_packed_seq_params(packed_seq_params)
    assert packed_seq_params.cp_group is None
    assert packed_seq_params.cp_singleton_group is singleton
    assert resolve_cp_group(static_cp_group, packed_seq_params) is singleton

    config.linear_cp_layout = config.attention_cp_layout = "zigzag"
    hybrid_batch = get_batch_on_this_rank_for_sequence_packing(
        iter([static_batch]), config=config, return_context_parallel_batch=True
    )
    assert hybrid_batch.get_batch()["tokens"] is static_batch["tokens"]
    assert hybrid_batch.get_packed_seq_params().cp_singleton_group is singleton
    assert (
        hybrid_batch.get_batch()["cu_seqlens"].data_ptr() == static_batch["cu_seqlens"].data_ptr()
    )


class TestThdStaticPPCommunicationShapes:
    """Full-iteration THD mode replaces the P2P shape handshake with static shapes."""

    def setup_method(self, method):
        Utils.initialize_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_get_tensor_shapes_uses_static_thd_width(self):
        config = _make_thd_full_iter_config(
            variable_seq_lengths=True,
            sequence_parallel=False,
            hidden_size=HIDDEN_SIZE,
            pipeline_model_parallel_size=1,
            enable_mhc_connections=False,
        )
        shapes = get_tensor_shapes(
            seq_length=8192,  # nominal value; must be ignored in THD static mode
            micro_batch_size=4,
            decoder_seq_length=None,
            config=config,
            tp_group=parallel_state.get_tensor_model_parallel_group(),
            cp_group=parallel_state.get_context_parallel_group(),
            pp_group=parallel_state.get_pipeline_model_parallel_group(),
        )
        assert shapes == [(TOKEN_CAPACITY, 1, HIDDEN_SIZE)]

        # Without full-iteration graphs, variable-seq-length negotiation remains.
        config.pipeline_p2p_fixed_shape = False
        shapes = get_tensor_shapes(
            seq_length=8192,
            micro_batch_size=4,
            decoder_seq_length=None,
            config=config,
            tp_group=parallel_state.get_tensor_model_parallel_group(),
            cp_group=parallel_state.get_context_parallel_group(),
            pp_group=parallel_state.get_pipeline_model_parallel_group(),
        )
        assert shapes == [()]


class _ThdToyModel(torch.nn.Module):
    """Deterministic THD consumer: one-hot projection + head (no atomics)."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(VOCAB_SIZE, HIDDEN_SIZE, bias=False)
        self.head = torch.nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False)
        self.model_type = 'unit-test'

    def set_input_tensor(self, input_tensor):
        pass

    def forward(self, tokens):
        one_hot = F.one_hot(tokens, VOCAB_SIZE).to(self.proj.weight.dtype)
        return self.head(self.proj(one_hot))


def _make_masked_loss_func(labels, loss_mask, padding_mask):
    """Padding-aware cross-entropy loss over the static [1, T] batch tensors."""

    def loss_func(output_tensor):
        losses = F.cross_entropy(
            output_tensor.view(-1, VOCAB_SIZE), labels.view(-1), reduction='none'
        )
        mask = loss_mask.view(-1) * (~padding_mask.view(-1)).to(loss_mask.dtype)
        loss = (losses * mask).sum() / mask.sum().clamp(min=1.0)
        return loss, {'loss': loss.detach().clone()}

    return loss_func


def _forward_backward_kwargs(forward_step, data_iterator, model, num_microbatches, seq_length):
    return dict(
        forward_step_func=forward_step,
        data_iterator=data_iterator,
        model=[model],
        num_microbatches=num_microbatches,
        seq_length=seq_length,
        micro_batch_size=1,
        forward_only=False,
    )


def _make_forward_step(config, call_counter):
    def forward_step(data_iterator, model):
        call_counter['calls'] += 1
        tokens, labels, loss_mask, _, _, packed_seq_params, padding_mask = (
            get_batch_on_this_rank_for_sequence_packing(data_iterator, config=config)
        )
        assert packed_seq_params.max_seqlen_q == TOKEN_CAPACITY
        logits = model(tokens)
        return logits, _make_masked_loss_func(labels, loss_mask, padding_mask)

    return forward_step


def _step_sequence_lengths(step, microbatch):
    """A different real packing layout per (step, microbatch)."""
    layouts = [
        [10, 20, 5],
        [TOKEN_CAPACITY],
        [3, 3, 3, 3],
        [1, 40],
        [30, 30],
        [8, 8, 8, 8, 8],
        [50],
        [2, 60, 2],
    ]
    return layouts[(2 * step + microbatch) % len(layouts)]


def _raw_batches_for_step(step, num_microbatches, seed_base=1000):
    return [
        _make_raw_packed_batch(_step_sequence_lengths(step, mb), seed=seed_base + 10 * step + mb)
        for mb in range(num_microbatches)
    ]


@pytest.mark.skipif(
    not (HAVE_TE and is_te_min_version("1.5.0") and GRAPH_SAFE_RNG_AVAILABLE),
    reason="full-iteration TE RNG capture requires TE >= 1.5 and graph-safe PyTorch RNG APIs",
)
class TestThdFullIterationWrapper:
    """End-to-end capture/replay with a fixed num_microbatches."""

    NUM_MICROBATCHES = 2
    NUM_STEPS = 4

    def setup_method(self, method):
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel()
        tracker = get_cuda_rng_tracker()
        tracker.add('model-parallel-rng', 1234 + Utils.rank)
        tracker.set_states(
            {
                name: convert_cuda_rng_state(state, to_graphable=False)
                for name, state in tracker.get_states().items()
            }
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_graphable_rng_states_are_accepted_and_consumed(self):
        initialize_rng_tracker(use_cudagraphable_rng=True, force_reset=True)
        tracker = get_cuda_rng_tracker()
        tracker.add('model-parallel-rng', 1234)

        states = FullCudaGraphWrapper._get_graphable_rng_states()

        assert isinstance(states['model-parallel-rng'], torch.Generator)
        assert tracker.get_states()['model-parallel-rng'] is states['model-parallel-rng']
        with tracker.fork('model-parallel-rng'):
            torch.rand(1, device='cuda')

    def test_non_graphable_rng_tracker_fails_before_capture(self):
        initialize_rng_tracker(use_cudagraphable_rng=False, force_reset=True)
        tracker = get_cuda_rng_tracker()
        tracker.add('model-parallel-rng', 1234)

        with pytest.raises(RuntimeError, match='requires a graph-safe CUDA RNG tracker'):
            FullCudaGraphWrapper._get_graphable_rng_states()

    def test_te_tensor_rng_states_are_converted_and_consumed(self):
        tracker = get_cuda_rng_tracker()
        assert tracker.get_states()
        assert all(isinstance(state, torch.Tensor) for state in tracker.get_states().values())

        states = FullCudaGraphWrapper._get_graphable_rng_states()

        assert all(isinstance(state, torch.Generator) for state in states.values())
        for name, state in states.items():
            assert tracker.get_states()[name] is state
        with tracker.fork(next(iter(states))):
            torch.rand(1, device='cuda')

    def _make_models(self):
        torch.manual_seed(1234 + Utils.rank)
        model_graph = _ThdToyModel().cuda()
        model_eager = _ThdToyModel().cuda()
        model_eager.load_state_dict(model_graph.state_dict())
        mp_config = ModelParallelConfig(pipeline_model_parallel_size=1)
        model_graph.config = mp_config
        model_eager.config = mp_config
        return model_graph, model_eager

    def _run_kwargs(self, forward_step, data_iterator, model, num_microbatches):
        return _forward_backward_kwargs(
            forward_step, data_iterator, model, num_microbatches, seq_length=None
        )

    def test_capture_replay_matches_eager(self):
        thd_config = _make_thd_full_iter_config()
        model_graph, model_eager = self._make_models()

        graph_counter = {'calls': 0}
        eager_counter = {'calls': 0}
        forward_step_graph = _make_forward_step(thd_config, graph_counter)
        forward_step_eager = _make_forward_step(thd_config, eager_counter)

        prepare_fn = functools.partial(
            prepare_thd_static_batch_for_full_iteration_cuda_graph,
            config=thd_config,
            pg_collection=_mpu_pg_collection(),
        )
        wrapped = FullCudaGraphWrapper(
            get_forward_backward_func(), cuda_graph_warmup_steps=1, batch_preparation_fn=prepare_fn
        )
        eager_fbf = get_forward_backward_func()

        graph_losses, eager_losses = [], []
        for step in range(self.NUM_STEPS):
            raw = _raw_batches_for_step(step, self.NUM_MICROBATCHES)
            losses = wrapped(
                **self._run_kwargs(
                    forward_step_graph, [iter(raw)], model_graph, self.NUM_MICROBATCHES
                )
            )
            graph_losses.append([d['loss'].item() for d in losses])

            raw = _raw_batches_for_step(step, self.NUM_MICROBATCHES)
            static_batches = [prepare_fn(iter([b])) for b in raw]
            losses = eager_fbf(
                **self._run_kwargs(
                    forward_step_eager, [iter(static_batches)], model_eager, self.NUM_MICROBATCHES
                )
            )
            eager_losses.append([d['loss'].item() for d in losses])

        # Graph must be captured after the warmup step and replayed afterwards:
        # Python-side forward_step stops running once replay begins.
        assert FullCudaGraphWrapper.cuda_graph['training'] is not None
        assert graph_counter['calls'] == 2 * self.NUM_MICROBATCHES
        assert eager_counter['calls'] == self.NUM_STEPS * self.NUM_MICROBATCHES

        # Per-step, per-microbatch losses must match eager execution bitwise,
        # including replay steps that saw packing layouts never captured.
        assert graph_losses == eager_losses

        # Gradients accumulate identically inside and outside the graph.
        for p_graph, p_eager in zip(model_graph.parameters(), model_eager.parameters()):
            assert torch.equal(p_graph.grad, p_eager.grad)

    def test_cp_metadata_is_prebuilt_before_capture_and_reused(self, monkeypatch):
        """A CP>1 static slot never rebuilds host-derived metadata in capture."""
        monkeypatch.setattr(data_schedule, 'finalize_packed_seq_params', _finalize_with_fake_cp)
        from megatron.core.context_parallel_layout import routes

        monkeypatch.setattr(
            routes,
            'prebuild_thd_cp_partition_routes',
            lambda *args, **kwargs: pytest.fail('CP route rebuilt in forward/capture'),
        )

        config = _make_thd_full_iter_config()
        model, _ = self._make_models()
        seen_params = []

        def forward_step(data_iterator, model):
            tokens, labels, loss_mask, _, _, packed_seq_params, padding_mask = (
                get_batch_on_this_rank_for_sequence_packing(data_iterator, config=config)
            )
            finalize_packed_seq_params(packed_seq_params)
            seen_params.append(packed_seq_params)
            # Consume a route tensor so capture also pins the static tensor input,
            # not only the Python metadata wrapper around it.
            tokens = tokens + packed_seq_params.cp_partition_route.contiguous_index[0]
            logits = model(tokens)
            return logits, _make_masked_loss_func(labels, loss_mask, padding_mask)

        prepare_fn = functools.partial(
            prepare_thd_static_batch_for_full_iteration_cuda_graph,
            config=config,
            pg_collection=_mpu_pg_collection(),
        )
        wrapped = FullCudaGraphWrapper(
            get_forward_backward_func(), cuda_graph_warmup_steps=1, batch_preparation_fn=prepare_fn
        )

        for step in range(3):
            raw = [_make_raw_packed_batch([8, 8], seed=800 + step)]
            wrapped(**self._run_kwargs(forward_step, [iter(raw)], model, num_microbatches=1))

        assert FullCudaGraphWrapper.cuda_graph['training'] is not None
        assert len(seen_params) == 2  # eager warmup + capture; replay runs no Python
        assert seen_params[0] is seen_params[1]

    def test_num_microbatches_change_after_capture_raises(self):
        thd_config = _make_thd_full_iter_config()
        model_graph, _ = self._make_models()

        prepare_fn = functools.partial(
            prepare_thd_static_batch_for_full_iteration_cuda_graph,
            config=thd_config,
            pg_collection=_mpu_pg_collection(),
        )
        wrapped = FullCudaGraphWrapper(
            get_forward_backward_func(), cuda_graph_warmup_steps=1, batch_preparation_fn=prepare_fn
        )
        forward_step = _make_forward_step(thd_config, {'calls': 0})

        for step in range(2):
            raw = _raw_batches_for_step(step, self.NUM_MICROBATCHES)
            wrapped(
                **self._run_kwargs(forward_step, [iter(raw)], model_graph, self.NUM_MICROBATCHES)
            )
        assert FullCudaGraphWrapper.cuda_graph['training'] is not None

        raw = _raw_batches_for_step(2, self.NUM_MICROBATCHES + 1)
        with pytest.raises(RuntimeError, match='signature mismatch'):
            wrapped(
                **self._run_kwargs(
                    forward_step, [iter(raw)], model_graph, self.NUM_MICROBATCHES + 1
                )
            )


class _ThdToyFirstStage(torch.nn.Module):
    """First PP stage: embeds tokens into the static [T, 1, H] PP shape."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(VOCAB_SIZE, HIDDEN_SIZE, bias=False)
        self.model_type = 'unit-test'

    def set_input_tensor(self, input_tensor):
        pass

    def forward(self, tokens):
        one_hot = F.one_hot(tokens, VOCAB_SIZE).to(self.proj.weight.dtype)
        return self.proj(one_hot).transpose(0, 1).contiguous()


class _ThdToyLastStage(torch.nn.Module):
    """Last PP stage: consumes the received [T, 1, H] activation."""

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False)
        self.model_type = 'unit-test'
        self.input_tensor = None

    def set_input_tensor(self, input_tensor):
        if isinstance(input_tensor, list):
            input_tensor = input_tensor[0]
        self.input_tensor = input_tensor

    def forward(self):
        return self.head(self.input_tensor.transpose(0, 1))


@pytest.mark.skipif(
    not (HAVE_TE and is_te_min_version("1.5.0") and GRAPH_SAFE_RNG_AVAILABLE),
    reason="full-iteration TE RNG capture requires TE >= 1.5 and graph-safe PyTorch RNG APIs",
)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="PP2 requires at least 2 GPUs")
class TestThdFullIterationWrapperPP2:
    """PP2 1F1B with graph-captured NCCL P2P and static THD shapes."""

    NUM_MICROBATCHES = 4
    NUM_STEPS = 4

    def setup_method(self, method):
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(1, 2)
        tracker = get_cuda_rng_tracker()
        tracker.add('model-parallel-rng', 1234 + Utils.rank)
        tracker.set_states(
            {
                name: convert_cuda_rng_state(state, to_graphable=False)
                for name, state in tracker.get_states().items()
            }
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _make_config(self):
        config = ModelParallelConfig(
            pipeline_model_parallel_size=2, pipeline_dtype=torch.float32, variable_seq_lengths=True
        )
        for key, value in vars(_make_thd_full_iter_config()).items():
            setattr(config, key, value)
        config.hidden_size = HIDDEN_SIZE
        return config

    def _make_stage_models(self, config):
        torch.manual_seed(4321)  # identical init across the DP group per stage
        if parallel_state.is_pipeline_first_stage():
            model_graph, model_eager = _ThdToyFirstStage().cuda(), _ThdToyFirstStage().cuda()
        else:
            model_graph, model_eager = _ThdToyLastStage().cuda(), _ThdToyLastStage().cuda()
        model_eager.load_state_dict(model_graph.state_dict())
        model_graph.config = config
        model_eager.config = config
        return model_graph, model_eager

    def _raw_batches(self, step):
        # The two PP ranks of one pipeline must see identical raw batches.
        dp_rank = parallel_state.get_data_parallel_rank()
        return [
            _make_raw_packed_batch(
                _step_sequence_lengths(step, mb), seed=5000 + 100 * step + 10 * mb + dp_rank
            )
            for mb in range(self.NUM_MICROBATCHES)
        ]

    def _make_forward_step(self, config):
        def forward_step(data_iterator, model):
            tokens, labels, loss_mask, _, _, _, padding_mask = (
                get_batch_on_this_rank_for_sequence_packing(data_iterator, config=config)
            )
            if parallel_state.is_pipeline_first_stage():
                output = model(tokens)
            else:
                output = model()
            return output, _make_masked_loss_func(labels, loss_mask, padding_mask)

        return forward_step

    def test_pp2_capture_replay_matches_eager(self):
        config = self._make_config()
        model_graph, model_eager = self._make_stage_models(config)
        forward_step = self._make_forward_step(config)

        prepare_fn = functools.partial(
            prepare_thd_static_batch_for_full_iteration_cuda_graph,
            config=config,
            pg_collection=_mpu_pg_collection(),
        )
        wrapped = FullCudaGraphWrapper(
            get_forward_backward_func(), cuda_graph_warmup_steps=1, batch_preparation_fn=prepare_fn
        )
        eager_fbf = get_forward_backward_func()

        def run_kwargs(data_iterator, model):
            return _forward_backward_kwargs(
                forward_step, data_iterator, model, self.NUM_MICROBATCHES, seq_length=TOKEN_CAPACITY
            )

        graph_losses, eager_losses = [], []
        for step in range(self.NUM_STEPS):
            losses = wrapped(**run_kwargs([iter(self._raw_batches(step))], model_graph))
            graph_losses.append([d['loss'].item() for d in losses])

            static_batches = [prepare_fn(iter([b])) for b in self._raw_batches(step)]
            losses = eager_fbf(**run_kwargs([iter(static_batches)], model_eager))
            eager_losses.append([d['loss'].item() for d in losses])

        # The PP2 1F1B schedule, including its NCCL P2P, must have been captured.
        assert FullCudaGraphWrapper.cuda_graph['training'] is not None
        # Losses exist on the last stage only and must match eager bitwise.
        if parallel_state.is_pipeline_last_stage():
            assert all(len(step_losses) == self.NUM_MICROBATCHES for step_losses in graph_losses)
            assert graph_losses == eager_losses
        for p_graph, p_eager in zip(model_graph.parameters(), model_eager.parameters()):
            assert torch.equal(p_graph.grad, p_eager.grad)


# =============================================================================
# E2E eager vs full-iteration bitwise loss/grad_norm match.
#    Subprocess-launches `torchrun pretrain_gpt.py` twice (same recipe style as
#    test_thd_cuda_graph.py::TestE2EBitwise) and asserts per-iteration metrics
#    are byte-identical. Data uses fixed-length sequences so the packing
#    scheduler emits a constant num_microbatches per step, as required by the
#    full-iteration graph contract.
# =============================================================================

_E2E_TRAIN_ITERS = 8

# Every sequence is exactly max_seqlen_per_dp_cp_rank tokens: one sequence per
# pack, GBS 16 / dp 4 = 4 microbatches per rank per step, constant.
_FIXED_LEN_VARLEN_JSON = (
    '{"mode":"distribution","type":"lognormal",'
    '"format":"thd","min_seq_len":4096,"max_seq_len":4096,'
    '"mean_seq_len":4096,"lognormal_sigma":0.1}'
)

_E2E_COMMON_ARGS = [
    "--seq-length",
    "4096",
    "--max-position-embeddings",
    "8192",
    "--micro-batch-size",
    "1",
    "--global-batch-size",
    "16",
    "--train-iters",
    str(_E2E_TRAIN_ITERS),
    "--lr",
    "1e-5",
    "--min-lr",
    "1e-6",
    "--lr-decay-style",
    "cosine",
    "--lr-warmup-iters",
    "1",
    "--weight-decay",
    "0.01",
    "--clip-grad",
    "1.0",
    "--seed",
    "1234",
    "--te-rng-tracker",
    "--bf16",
    "--tensor-model-parallel-size",
    "1",
    "--pipeline-model-parallel-size",
    "2",
    "--swiglu",
    "--disable-bias-linear",
    "--use-varlen-dataset",
    "--mock-data",
    "--tokenizer-type",
    "NullTokenizer",
    "--varlen-mock-dataset-config-json",
    _FIXED_LEN_VARLEN_JSON,
    "--sequence-packing-scheduler",
    "dp_balanced",
    "--max-seqlen-per-dp-cp-rank",
    "4096",
    "--pad-packed-seq-alignment",
    "max",
    "--thd-max-packed-sequences",
    "8",
    "--calculate-per-token-loss",
    "--transformer-impl",
    "transformer_engine",
    "--attention-dropout",
    "0",
    "--hidden-dropout",
    "0",
    "--no-bias-swiglu-fusion",
    "--no-gradient-accumulation-fusion",
    "--no-save-optim",
    "--no-save-rng",
    "--save-interval",
    "999999",
    "--eval-interval",
    "999999",
    "--eval-iters",
    "1",
    "--log-interval",
    "1",
    "--no-check-for-nan-in-loss-and-grad",
    "--deterministic-mode",
]

_DENSE_E2E_ARGS = _E2E_COMMON_ARGS + [
    "--num-layers",
    "8",
    "--hidden-size",
    "512",
    "--ffn-hidden-size",
    "1376",
    "--num-attention-heads",
    "8",
    "--vocab-size",
    "32000",
]

_DENSE_CP2_E2E_ARGS = _DENSE_E2E_ARGS + ["--context-parallel-size", "2"]

# Moonlight-style MLA + MoE, downsized, with STATIC expert shapes: alltoall
# dispatcher + capacity factor + pad-to-capacity (the v1 full-iteration MoE
# contract). Router fusion exercises TE's fused_moe_aux_loss with a tensor
# total_num_tokens inside the captured region. Native dropless HybridEP has
# dynamic expert shapes and stays out of full-iteration scope.
_MOONLIGHT_STATIC_E2E_ARGS = _E2E_COMMON_ARGS + [
    "--num-layers",
    "13",
    "--hidden-size",
    "1024",
    "--ffn-hidden-size",
    "5632",
    "--num-attention-heads",
    "16",
    "--decoder-first-pipeline-num-layers",
    "6",
    "--decoder-last-pipeline-num-layers",
    "7",
    "--expert-model-parallel-size",
    "4",
    "--expert-tensor-parallel-size",
    "1",
    "--multi-latent-attention",
    "--kv-lora-rank",
    "512",
    "--qk-head-dim",
    "128",
    "--qk-pos-emb-head-dim",
    "64",
    "--v-head-dim",
    "128",
    "--num-experts",
    "64",
    "--moe-ffn-hidden-size",
    "704",
    "--moe-router-topk",
    "6",
    "--moe-shared-expert-intermediate-size",
    "1408",
    "--moe-layer-freq",
    "([0]+[1]*12)",
    "--moe-token-dispatcher-type",
    "alltoall",
    "--moe-expert-capacity-factor",
    "1.5",
    "--moe-pad-expert-input-to-capacity",
    "--moe-router-fusion",
    "--moe-router-score-function",
    "sigmoid",
    "--moe-router-topk-scaling-factor",
    "2.446",
    "--moe-router-load-balancing-type",
    "aux_loss",
    "--moe-aux-loss-coeff",
    "0.001",
    "--normalization",
    "RMSNorm",
    "--norm-epsilon",
    "1e-5",
    "--rotary-base",
    "50000",
    "--vocab-size",
    "32000",
]

_FULL_ITER_ARGS = ["--cuda-graph-impl", "full_iteration", "--cuda-graph-warmup-steps", "3"]

# Subprocess timeout: two full pretrain runs of ~2 min each plus slack.
_E2E_RUN_TIMEOUT = 1500


def _wait_for_idle_gpus(timeout_s=90):
    """Wait until no compute process holds a GPU.

    Back-to-back parametrized cases each spawn 8-rank torchrun subprocesses;
    the previous case's workers may still be tearing down when the next case
    launches, which fails CUDA initialization.
    """
    import subprocess
    import time

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return
        time.sleep(2)


@pytest.mark.internal
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="requires 8 GPUs")
@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE", "1") != "1",
    reason="spawns its own torchrun; run under plain pytest, not torch.distributed.run",
)
@pytest.mark.parametrize(
    "model_name,model_args,base_port",
    [
        ("dense", _DENSE_E2E_ARGS, 29720),
        ("dense_cp2", _DENSE_CP2_E2E_ARGS, 29722),
        ("moonlight_static_capacity", _MOONLIGHT_STATIC_E2E_ARGS, 29724),
    ],
)
class TestE2EFullIterationBitwise:
    """End-to-end bitwise comparison: pretrain_gpt.py eager vs full_iteration.

    Fixed num_microbatches per step (fixed-length packed data), THD sequence
    packing, PP2. The full-iteration run enables the CUDA allocator's
    graph_capture_record_stream_reuse option. Asserts per-iteration
    `lm loss / grad norm` metrics are byte-identical and that the graph was
    actually captured and replayed.

    Slow (several minutes per model). Marked `internal` so CI can opt-in.
    """

    def test_eager_vs_full_iteration(self, model_name, model_args, base_port):
        from tests.unit_tests.transformer.test_thd_cuda_graph import _extract_metrics, _run_pretrain

        _wait_for_idle_gpus()
        r1 = _run_pretrain(model_args, [], master_port=base_port, timeout=_E2E_RUN_TIMEOUT)
        assert r1.returncode == 0, (
            f"[{model_name}] eager pretrain failed (rc={r1.returncode})\n"
            f"--- stdout (tail) ---\n{r1.stdout[-4000:]}\n"
            f"--- stderr (tail) ---\n{r1.stderr[-2000:]}"
        )
        metrics_eager = _extract_metrics(r1.stdout)
        assert len(metrics_eager) == _E2E_TRAIN_ITERS, (
            f"[{model_name}] eager: expected {_E2E_TRAIN_ITERS} metric lines, "
            f"got {len(metrics_eager)}\n--- stdout (tail) ---\n{r1.stdout[-2000:]}"
        )

        r2 = _run_pretrain(
            model_args,
            _FULL_ITER_ARGS,
            master_port=base_port + 1,
            extra_env={"PYTORCH_CUDA_ALLOC_CONF": "graph_capture_record_stream_reuse:True"},
            timeout=_E2E_RUN_TIMEOUT,
        )
        assert r2.returncode == 0, (
            f"[{model_name}] full_iteration pretrain failed (rc={r2.returncode})\n"
            f"--- stdout (tail) ---\n{r2.stdout[-4000:]}\n"
            f"--- stderr (tail) ---\n{r2.stderr[-2000:]}"
        )
        assert "Capture CUDA graph for training" in (
            r2.stdout + r2.stderr
        ), f"[{model_name}] full_iteration run never captured a CUDA graph"
        metrics_graph = _extract_metrics(r2.stdout)
        assert len(metrics_graph) == _E2E_TRAIN_ITERS, (
            f"[{model_name}] full_iteration: expected {_E2E_TRAIN_ITERS} metric lines, "
            f"got {len(metrics_graph)}\n--- stdout (tail) ---\n{r2.stdout[-2000:]}"
        )

        assert metrics_eager == metrics_graph, (
            f"[{model_name}] eager vs full_iteration metrics diverge\n"
            f"--- eager ---\n" + "\n".join(metrics_eager) + "\n"
            f"--- full_iteration ---\n" + "\n".join(metrics_graph)
        )
