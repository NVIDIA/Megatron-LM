# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""setup_gradient_callbacks binds the schedule callbacks from model chunks, optimizer and groups."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import (
    FullyShardedDataParallelV1,
    FullyShardedDataParallelV2,
)
from megatron.training.utils import gradient_callbacks
from megatron.training.utils.gradient_callbacks import setup_gradient_callbacks


def _config(**overrides):
    fields = dict(
        grad_scale_func=None,
        no_sync_func=None,
        grad_sync_func=None,
        param_sync_func=None,
        finalize_model_grads_func=None,
    )
    return SimpleNamespace(**{**fields, **overrides})


def _ddp_config(overlap_grad_reduce=False, overlap_param_gather=False, align_param_gather=False):
    return SimpleNamespace(
        overlap_grad_reduce=overlap_grad_reduce,
        overlap_param_gather=overlap_param_gather,
        align_param_gather=align_param_gather,
    )


def _chunks(wrapper, count, config):
    chunks = [Mock(spec=wrapper) for _ in range(count)]
    for chunk in chunks:
        chunk.config = config
    return chunks


def _expected(chunks, method):
    funcs = [getattr(chunk, method) for chunk in chunks]
    return funcs[0] if len(funcs) == 1 else funcs


@pytest.mark.parametrize("count", [1, 2], ids=["one_chunk", "virtual_pipeline"])
@pytest.mark.parametrize("align_grad_reduce", [True, False])
@pytest.mark.parametrize(
    "wrapper,overlap_grad_reduce",
    [(DDP, True), (FullyShardedDataParallelV1, True), (FullyShardedDataParallelV2, False)],
    ids=["ddp_overlap", "mfsdp_v1_overlap", "mfsdp_v2"],
)
def test_wrappers_that_reduce_during_backward_get_no_sync(
    wrapper, overlap_grad_reduce, align_grad_reduce, count
):
    config = _config()
    chunks = _chunks(wrapper, count, config)

    setup_gradient_callbacks(
        chunks,
        None,
        _ddp_config(overlap_grad_reduce=overlap_grad_reduce),
        align_grad_reduce=align_grad_reduce,
    )

    assert config.no_sync_func == _expected(chunks, "no_sync")
    if align_grad_reduce:
        assert config.grad_sync_func == _expected(chunks, "start_grad_sync")
    else:
        assert config.grad_sync_func is None


@pytest.mark.parametrize("wrapper", [DDP, FullyShardedDataParallelV1])
def test_no_sync_is_left_unset_without_overlapped_grad_reduce(wrapper):
    config = _config()

    setup_gradient_callbacks(_chunks(wrapper, 2, config), None, _ddp_config())

    assert config.no_sync_func is None
    assert config.grad_sync_func is None


def test_a_custom_no_sync_func_is_rejected_when_the_wrapper_supplies_one():
    config = _config(no_sync_func=Mock())

    with pytest.raises(AssertionError, match="custom no_sync_func"):
        setup_gradient_callbacks(
            _chunks(DDP, 1, config), None, _ddp_config(overlap_grad_reduce=True)
        )


@pytest.mark.parametrize("count", [1, 2], ids=["one_chunk", "virtual_pipeline"])
@pytest.mark.parametrize(
    "overlap_param_gather,align_param_gather,bound",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_param_sync_needs_overlapped_and_aligned_param_gather(
    overlap_param_gather, align_param_gather, bound, count
):
    config = _config()
    chunks = _chunks(DDP, count, config)

    setup_gradient_callbacks(
        chunks,
        None,
        _ddp_config(
            overlap_param_gather=overlap_param_gather, align_param_gather=align_param_gather
        ),
    )

    assert config.param_sync_func == (_expected(chunks, "start_param_sync") if bound else None)


def test_grad_scale_func_follows_the_optimizer():
    config = _config(grad_scale_func=Mock())
    chunks = _chunks(DDP, 1, config)
    optimizer = Mock()

    setup_gradient_callbacks(chunks, optimizer, _ddp_config())
    assert config.grad_scale_func == optimizer.scale_loss

    setup_gradient_callbacks(chunks, None, _ddp_config())
    assert config.grad_scale_func is None


def test_the_default_finalizer_is_unbound_without_process_groups():
    config = _config()

    setup_gradient_callbacks(_chunks(DDP, 1, config), None, _ddp_config())

    assert config.finalize_model_grads_func is finalize_model_grads


def test_explicit_process_groups_reach_a_direct_finalizer_call(monkeypatch):
    finalize = Mock(spec=finalize_model_grads)
    monkeypatch.setattr(gradient_callbacks, "finalize_model_grads", finalize)
    config = _config()
    chunks = _chunks(DDP, 1, config)
    groups, schedule_groups = Mock(), Mock()

    setup_gradient_callbacks(chunks, None, _ddp_config(), pg_collection=groups)

    assert isinstance(config.finalize_model_grads_func, partial)
    # An external loop calling the finalizer itself gets the groups it set up with.
    config.finalize_model_grads_func(chunks, None)
    finalize.assert_called_with(chunks, None, pg_collection=groups)
    # The schedules pass their own groups by keyword; those win.
    config.finalize_model_grads_func(
        chunks, None, pg_collection=schedule_groups, force_all_reduce=False
    )
    finalize.assert_called_with(chunks, None, pg_collection=schedule_groups, force_all_reduce=False)


def test_an_installed_finalizer_is_kept():
    custom = Mock()
    config = _config(finalize_model_grads_func=custom)

    setup_gradient_callbacks(_chunks(DDP, 1, config), None, _ddp_config(), pg_collection=Mock())

    assert config.finalize_model_grads_func is custom


def test_an_explicit_model_config_is_updated_instead_of_the_chunks_config():
    chunk_config, explicit = _config(), _config()
    optimizer = Mock()

    setup_gradient_callbacks(
        _chunks(DDP, 1, chunk_config), optimizer, _ddp_config(), model_config=explicit
    )

    assert explicit.grad_scale_func == optimizer.scale_loss
    assert chunk_config.grad_scale_func is None
