# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""``clip_qk`` reduces the maximum attention logits over the group its caller passes."""

import warnings
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core import parallel_state, process_groups_config
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.optimizer.qk_clip import clip_qk
from megatron.core.process_groups_config import ProcessGroupFallbackWarning
from megatron.core.transformer.attention import Attention
from tests.unit_tests.test_utilities import Utils, forbid_global_process_groups


class _FakeCoreAttention(torch.nn.Module):
    def __init__(self, max_logits):
        super().__init__()
        self.current_max_attn_logits = torch.tensor(max_logits, dtype=torch.float32)


class _FakeAttention(Attention):
    def __init__(self, max_logits):
        torch.nn.Module.__init__(self)
        self.core_attention = _FakeCoreAttention(max_logits)
        self.clip_calls = 0

    def clip_qk(self):
        self.clip_calls += 1
        self.core_attention.current_max_attn_logits = None

    def get_query_key_value_tensors(self, *args, **kwargs):
        raise NotImplementedError


class _FakeQKLikeModule(torch.nn.Module):
    """A non-Attention module that happens to expose the same attribute names."""

    def __init__(self):
        super().__init__()
        self.core_attention = _FakeCoreAttention([1000.0])
        self.clip_calls = 0

    def clip_qk(self):
        self.clip_calls += 1


class _FakeHybridModel(HybridModel):
    def __init__(self, decoder_attention, mtp_attention):
        torch.nn.Module.__init__(self)
        self.decoder = torch.nn.ModuleList([decoder_attention])
        self.mtp = torch.nn.Module()
        self.mtp.mtp_model_layer = torch.nn.ModuleList([mtp_attention])
        self.unrelated = _FakeQKLikeModule()


class _ModelWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.module = torch.nn.Module()
        self.module.module = model


def test_clip_qk_reaches_nested_mtp(monkeypatch):
    decoder_attention = _FakeAttention([80.0, 120.0])
    mtp_attention = _FakeAttention([150.0, 90.0])
    model = _FakeHybridModel(decoder_attention, mtp_attention)
    model_chunk = _ModelWrapper(model)
    all_reduce_calls = []

    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, **kwargs: all_reduce_calls.append((tensor, kwargs)),
    )

    assert clip_qk([model_chunk], dp_cp_group=object()) == 150.0
    assert decoder_attention.clip_calls == 1
    assert mtp_attention.clip_calls == 1
    assert model.unrelated.clip_calls == 0
    assert len(all_reduce_calls) == 2


def test_clip_qk_log_only_resets_nested_mtp(monkeypatch):
    decoder_attention = _FakeAttention([80.0])
    mtp_attention = _FakeAttention([150.0])
    model = _FakeHybridModel(decoder_attention, mtp_attention)
    model_chunk = _ModelWrapper(model)

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)

    assert clip_qk([model_chunk], log_max_only=True, dp_cp_group=object()) == 150.0
    assert decoder_attention.clip_calls == 0
    assert mtp_attention.clip_calls == 0
    assert decoder_attention.core_attention.current_max_attn_logits is None
    assert mtp_attention.core_attention.current_max_attn_logits is None


class _SelfAttention:
    """The parts of an attention module that ``clip_qk`` touches."""

    def __init__(self, max_attn_logits):
        self.core_attention = SimpleNamespace(current_max_attn_logits=max_attn_logits)
        self.clipped_with = None

    def clip_qk(self):
        self.clipped_with = self.core_attention.current_max_attn_logits.clone()


def _model_with_logits(max_attn_logits):
    """One model chunk, wrapped like the training loop's, with one attention layer."""
    self_attention = _SelfAttention(max_attn_logits)
    layer = SimpleNamespace(self_attention=self_attention)
    decoder = SimpleNamespace(layers=[layer])
    chunk = SimpleNamespace(module=SimpleNamespace(module=SimpleNamespace(decoder=decoder)))
    return [chunk], self_attention


def _rank_logits():
    """Per-head maxima that differ on every rank: [rank, -rank]."""
    rank = torch.distributed.get_rank()
    return torch.tensor([float(rank), -float(rank)], device='cuda')


@pytest.fixture
def fresh_warning_registry(monkeypatch):
    """The test observes the first fallback warning of clip_qk in this process."""
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())


class TestClipQKGroup:

    def setup_method(self, method):
        Utils.initialize_model_parallel()
        self.created_groups = []

    def teardown_method(self, method):
        if self.created_groups:
            # Every rank finishes its collectives before any communicator goes away.
            torch.cuda.synchronize()
            torch.distributed.barrier()
            for group in self.created_groups:
                torch.distributed.destroy_process_group(group)
        Utils.destroy_model_parallel()

    def test_reduces_over_the_given_group_without_global_reads(self, fresh_warning_registry):
        world_size = Utils.world_size
        if world_size % 2 != 0:
            pytest.skip(f"world size {world_size} must be even to form pairs")

        # The global DP x CP group spans every rank; the model's group pairs neighbours.
        pair_group, _ = torch.distributed.new_subgroups_by_enumeration(
            [[r, r + 1] for r in range(0, world_size, 2)]
        )
        self.created_groups.append(pair_group)
        model, self_attention = _model_with_logits(_rank_logits())

        with forbid_global_process_groups(), warnings.catch_warnings():
            warnings.simplefilter("error", ProcessGroupFallbackWarning)
            log_max = clip_qk(model, dp_cp_group=pair_group)

        rank = torch.distributed.get_rank()
        low, high = rank - rank % 2, rank - rank % 2 + 1
        expected = torch.tensor([float(high), -float(low)], device='cuda')
        assert torch.equal(self_attention.clipped_with, expected)
        assert log_max == float(high)

    def test_without_a_group_warns_and_reduces_over_the_global_dp_cp_group(
        self, fresh_warning_registry
    ):
        model, self_attention = _model_with_logits(_rank_logits())

        with (
            mock.patch.object(
                torch.distributed, 'all_reduce', wraps=torch.distributed.all_reduce
            ) as all_reduce,
            pytest.warns(
                ProcessGroupFallbackWarning, match="clip_qk was called without `dp_cp_group`"
            ),
        ):
            log_max = clip_qk(model)

        # The fallback reduces over the global DP x CP group, GTP-remat peers included.
        global_dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
        assert all_reduce.call_args.kwargs['group'] is global_dp_cp_group
        world_size = Utils.world_size
        expected = torch.tensor([float(world_size - 1), 0.0], device='cuda')
        assert torch.equal(self_attention.clipped_with, expected)
        assert log_max == float(world_size - 1)

    def test_without_a_group_reduces_over_the_gtp_remat_peers_too(self, fresh_warning_registry):
        world_size = Utils.world_size
        if world_size % 2 != 0:
            pytest.skip(f"world size {world_size} must be even for a GTP-remat axis of 2")
        # With GTP remat on, the global DP x CP group no longer holds a rank's GTP-remat peer.
        Utils.initialize_model_parallel(gtp_remat_size=2)
        model, self_attention = _model_with_logits(_rank_logits())

        with (
            mock.patch.object(
                torch.distributed, 'all_reduce', wraps=torch.distributed.all_reduce
            ) as all_reduce,
            pytest.warns(
                ProcessGroupFallbackWarning, match="clip_qk was called without `dp_cp_group`"
            ),
        ):
            log_max = clip_qk(model)

        group = all_reduce.call_args.kwargs['group']
        assert group is parallel_state.get_data_parallel_group(with_context_parallel=True)
        assert group is not parallel_state.get_data_parallel_group(
            with_context_parallel=True, with_gtp_remat=False
        )
        # The group with the GTP-remat peers spans every rank of this grid.
        expected = torch.tensor([float(world_size - 1), 0.0], device='cuda')
        assert torch.equal(self_attention.clipped_with, expected)
        assert log_max == float(world_size - 1)

    def test_without_logits_needs_no_group(self, fresh_warning_registry):
        model, self_attention = _model_with_logits(None)

        with forbid_global_process_groups(), warnings.catch_warnings():
            warnings.simplefilter("error", ProcessGroupFallbackWarning)
            log_max = clip_qk(model)

        assert log_max == 0
        assert self_attention.clipped_with is None
