# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Plumbing of ``quantize_and_sync_model_params_from_main_params``.

Chained optimizers (dense + expert, or a LayerWise/DistOpt pair) commonly own the *same*
DDP model chunk, so the per-chunk work has to happen exactly once and in a fixed order:
every optimizer stages its own shards, then the chunk is gathered once.

The refresh must not zero whole gradient buffers before staging. Publication clears only
its resolved borrowed receive region, after the gathered source has been consumed. These
ordering checks use small real tensors so an early stage is observable as a wrong update.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer, MegatronOptimizer


class _FakeModelChunk:
    """Records the per-chunk calls the refresh is supposed to make."""

    def __init__(self, log, name):
        self._log = log
        self._name = name

    def zero_grad_buffer(self):
        self._log.append(('zero', self._name))

    def start_param_sync(self, *unused, force_sync=False, force_dispatch=False):
        self._log.append(('sync', self._name, force_sync))


class _FakeOptimizer:
    """Minimal stand-in for a chained member optimizer."""

    def __init__(self, log, name, config, model_chunks, is_stub_optimizer=False):
        self._log = log
        self._name = name
        self.config = config
        self.model_chunks = model_chunks
        self.is_stub_optimizer = is_stub_optimizer

    def _stage_model_params_from_main_params(self):
        if self.is_stub_optimizer:
            return
        self._log.append(('stage', self._name))

    def _sync_unbuffered_model_params(self):
        if self.is_stub_optimizer:
            return
        self._log.append(('own_gather', self._name))


def _build(reuse_grad_buf, share_chunk=True, with_stub=False):
    log = []
    config = SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=reuse_grad_buf)
    chunk_a = _FakeModelChunk(log, 'chunk_a')
    chunk_b = chunk_a if share_chunk else _FakeModelChunk(log, 'chunk_b')
    members = [
        _FakeOptimizer(log, 'dense', config, [chunk_a]),
        _FakeOptimizer(log, 'expert', config, [chunk_b]),
    ]
    if with_stub:
        stub_chunk = _FakeModelChunk(log, 'stub_chunk')
        members.append(_FakeOptimizer(log, 'stub', config, [stub_chunk], is_stub_optimizer=True))
    return ChainedOptimizer(members), log


def test_shared_model_chunk_is_gathered_once():
    """Two optimizers, one shared chunk: one gather, not one per optimizer."""
    optimizer, log = _build(reuse_grad_buf=True)

    optimizer.quantize_and_sync_model_params_from_main_params()

    assert log.count(('sync', 'chunk_a', True)) == 1, log
    assert [entry for entry in log if entry[0] == 'stage'] == [
        ('stage', 'dense'),
        ('stage', 'expert'),
    ], log


def test_every_optimizer_stages_before_the_gather():
    """Gathering early would broadcast shards a sibling optimizer has not written yet."""
    optimizer, log = _build(reuse_grad_buf=True)

    optimizer.quantize_and_sync_model_params_from_main_params()

    order = [entry[0] for entry in log]
    assert max(i for i, k in enumerate(order) if k == 'stage') < order.index('sync'), log
    # Standalone optimizers without DDP buffers retain their own gather entry point.
    # They also wait for staging before DDP's buffered gathers.
    first_own_gather = order.index('own_gather')
    assert max(i for i, k in enumerate(order) if k == 'stage') < first_own_gather, log
    assert max(i for i, k in enumerate(order) if k == 'own_gather') < order.index('sync'), log


def test_distinct_model_chunks_are_each_gathered():
    optimizer, log = _build(reuse_grad_buf=True, share_chunk=False)

    optimizer.quantize_and_sync_model_params_from_main_params()

    for name in ('chunk_a', 'chunk_b'):
        assert log.count(('sync', name, True)) == 1, log


@pytest.mark.parametrize("reuse_grad_buf", [True, False])
def test_the_refresh_never_zeroes_the_grad_buffer(reuse_grad_buf):
    """Whole-buffer clearing belongs to gradient preparation, not parameter refresh."""
    optimizer, log = _build(reuse_grad_buf=reuse_grad_buf)

    optimizer.quantize_and_sync_model_params_from_main_params()

    assert not [entry for entry in log if entry[0] == 'zero'], log
    assert log.count(('sync', 'chunk_a', True)) == 1, log


def test_stub_optimizers_stage_nothing():
    """A stub member has no main params to re-derive from, so it must not stage."""
    optimizer, log = _build(reuse_grad_buf=True, with_stub=True)

    optimizer.quantize_and_sync_model_params_from_main_params()

    assert ('stage', 'stub') not in log, log
    assert [entry[1] for entry in log if entry[0] == 'stage'] == ['dense', 'expert'], log


def test_gather_uses_the_chain_s_own_model_chunks():
    """The gather must read self.model_chunks, not re-walk the members.

    ChainedOptimizer.__init__ collects chunks only from members exposing a model_chunks
    attribute. LayerWiseDistributedOptimizer's members are Float16OptimizerWithFloat16Params,
    which do not have one, so __init__ leaves the list empty and LayerWise reassigns
    self.model_chunks afterwards. Recomputing from the members here would discard that
    and silently gather nothing on the whole Muon path.
    """
    log = []
    config = SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=True)

    class _MemberWithoutChunks:
        """Stands in for Float16OptimizerWithFloat16Params: no model_chunks attribute."""

        def __init__(self, name):
            self._name = name
            self.config = config
            self.is_stub_optimizer = False

        def _stage_model_params_from_main_params(self):
            log.append(('stage', self._name))

        def _sync_unbuffered_model_params(self):
            log.append(('own_gather', self._name))

    chained = ChainedOptimizer([_MemberWithoutChunks('a'), _MemberWithoutChunks('b')])
    assert chained.model_chunks == [], "members expose no chunks, so __init__ finds none"

    # What LayerWiseDistributedOptimizer.__init__ does after super().__init__().
    chunk = _FakeModelChunk(log, 'layerwise_chunk')
    chained.model_chunks = [chunk]

    chained.quantize_and_sync_model_params_from_main_params()

    assert [e[1] for e in log if e[0] == 'stage'] == ['a', 'b'], log
    assert log.count(('sync', 'layerwise_chunk', True)) == 1, log


def test_a_nested_chained_optimizer_stages_its_own_members():
    """LayerWiseDistributedOptimizer is a ChainedOptimizer nested inside the outer one.

    Without ChainedOptimizer._stage_model_params_from_main_params the nested chain inherits
    the base no-op, and its params -- the quantized weights under Muon -- are never
    re-derived. That is silent: no error, just weights that did not get refreshed.
    """
    log = []
    config = SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=True)
    chunk = _FakeModelChunk(log, 'chunk')
    inner = ChainedOptimizer(
        [
            _FakeOptimizer(log, 'inner_a', config, [chunk]),
            _FakeOptimizer(log, 'inner_b', config, [chunk]),
        ]
    )
    outer = ChainedOptimizer([inner, _FakeOptimizer(log, 'outer', config, [chunk])])

    outer.quantize_and_sync_model_params_from_main_params()

    staged = [entry[1] for entry in log if entry[0] == 'stage']
    assert staged == ['inner_a', 'inner_b', 'outer'], log
    assert log.count(('sync', 'chunk', True)) == 1, log


def test_an_empty_chain_refreshes_without_touching_config():
    """A rank with no trainable parameters gets ChainedOptimizer([]).

    __init__ takes the else branch there and never assigns self.config, and it does not
    call super().__init__(), so the attribute does not exist rather than holding None.
    Any config read added to the refresh would raise AttributeError on exactly those
    ranks, which is what the is_stub_optimizer guard and this test exist to prevent.
    """
    chained = ChainedOptimizer([])
    assert chained.is_stub_optimizer
    assert not hasattr(chained, 'config')

    chained.quantize_and_sync_model_params_from_main_params()
    chained._stage_model_params_from_main_params()


def test_a_chain_of_only_stubs_stages_nothing():
    """Every member being a stub makes the chain itself a stub."""
    log = []
    config = SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=True)
    stub = _FakeOptimizer(log, 'stub', config, [], is_stub_optimizer=True)
    chained = ChainedOptimizer([stub])
    assert chained.is_stub_optimizer

    chained.quantize_and_sync_model_params_from_main_params()

    assert log == []


def test_base_optimizer_refresh_is_a_no_op():
    """Optimizers with no main params inherit a no-op rather than failing."""

    class _Bare(MegatronOptimizer):
        def __init__(self):  # deliberately skips MegatronOptimizer.__init__
            pass

        def prepare_grads(self) -> bool: ...
        def step_with_ready_grads(self) -> bool: ...
        def zero_grad(self, set_to_none=True): ...
        def get_loss_scale(self): ...
        def reload_model_params(self, state_dict=None): ...
        def state_dict(self): ...
        def load_state_dict(self, state_dict): ...
        def step(self): ...
        def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, metadata=None): ...

    _Bare().quantize_and_sync_model_params_from_main_params()


@pytest.mark.parametrize("nested", [False, True])
def test_chained_steps_consume_gradients_before_any_shared_storage_is_staged(nested):
    """Earlier leaves must not overwrite borrowed storage still read by a later leaf."""
    log = []
    shared_grad = torch.tensor([2.0, 3.0])
    config = SimpleNamespace(overlap_param_gather_with_optimizer_step=False, timers=None)
    chunk = _FakeModelChunk(log, "shared")
    chunk.ddp_config = SimpleNamespace(overlap_param_gather=False, use_megatron_fsdp=False)

    class _Leaf(_FakeOptimizer):
        def __init__(self, index):
            super().__init__(log, f"leaf_{index}", config, [chunk])
            self.index = index
            self.updated = torch.tensor(10.0)
            self._defer_param_sync = False

        def step_with_ready_grads(self):
            self.updated.sub_(shared_grad[self.index])
            log.append(("step", self._name))
            if not self._defer_param_sync:
                self._stage_model_params_after_step()
                self._sync_model_params_after_step()
            return True

        def _stage_model_params_after_step(self):
            # Both optimizers use different logical gradients in the same receive allocation.
            # Publishing the first leaf early corrupts the second leaf's input.
            shared_grad.fill_(100)
            log.append(("stage", self._name))

        def _sync_model_params_after_step(self):
            chunk.start_param_sync()

    leaves = [_Leaf(0), _Leaf(1)]
    members = [ChainedOptimizer([leaves[0]]), leaves[1]] if nested else leaves
    optimizer = ChainedOptimizer(members)
    assert optimizer.step_with_ready_grads()
    torch.testing.assert_close(
        torch.stack([leaf.updated for leaf in leaves]), torch.tensor([8.0, 7.0]), rtol=0, atol=0
    )
    steps = [index for index, event in enumerate(log) if event[0] == "step"]
    stages = [index for index, event in enumerate(log) if event[0] == "stage"]
    syncs = [index for index, event in enumerate(log) if event[0] == "sync"]
    assert len(steps) == len(stages) == 2
    assert len(syncs) == 1
    assert max(steps) < min(stages) < max(stages) < syncs[0]
    assert not any(leaf._defer_param_sync for leaf in leaves)


@pytest.mark.parametrize("owns_local_shard", [False, True])
@pytest.mark.parametrize("in_flight", [False, True])
def test_staging_refresh_includes_padding_only_peer(owns_local_shard, in_flight):
    """Repeated force-sync must include a peer with no local master in a staged bucket."""

    class _Group:
        param_sync_via_bucket_group = True

        def __init__(self, handle=None):
            self.param_gather_handle = handle
            self.param_gather_dispatched = True
            self.sync_count = 0

        def start_param_sync(self, force_sync=False):
            assert force_sync
            self.sync_count += 1
            self.param_gather_handle = None
            self.param_gather_dispatched = True

    class _Chunk:
        ddp_config = SimpleNamespace(overlap_param_gather=True)
        reset_param_sync_dispatch_state = DistributedDataParallel.reset_param_sync_dispatch_state
        _start_bucket_group_param_sync = DistributedDataParallel._start_bucket_group_param_sync

    param, native_param, sibling_param = (object() for _ in range(3))
    handle = object() if in_flight else None
    group, native_group, sibling_group = _Group(handle), _Group(), _Group()
    chunk = _Chunk()
    chunk.param_to_bucket_group = {
        param: group,
        native_param: native_group,
        sibling_param: sibling_group,
    }
    chunk.bucket_groups = [group, native_group, sibling_group]
    chunk.expert_parallel_bucket_groups = []
    receive = torch.full((4,), -1.0)
    master = torch.arange(4, dtype=torch.float32)
    bucket = SimpleNamespace(requires_param_staging=True, param_data=receive)
    optimizer = SimpleNamespace(
        # Empty local ownership still has a real optimizer; only no logical parameters is stub.
        is_stub_optimizer=False,
        ddp_config=SimpleNamespace(use_megatron_fsdp=False),
        buffers=[
            SimpleNamespace(requires_param_staging=True, params=[param], buckets=[bucket]),
            SimpleNamespace(requires_param_staging=False, params=[native_param]),
        ],
        model_chunks=[chunk],
        gbuf_idx_to_model_idx_map={0: 0, 1: 0},
        shard_fp32_from_float16_groups=[[master]] if owns_local_shard else [[]],
        model_float16_groups=[[param]] if owns_local_shard else [[]],
        shard_fp32_groups=[],
        model_fp32_groups=[],
        model_param_gbuf_map={param: (0, torch.bfloat16, 0)} if owns_local_shard else {},
        _get_model_param_range_map=lambda _: {
            "gbuf_world_in_bucket": SimpleNamespace(start=0, end=4)
        },
    )

    for attempt in range(2):
        active = in_flight and attempt == 0
        DistributedOptimizer._copy_main_params_to_param_buffer(optimizer)
        assert group.param_gather_handle is (handle if active else None)
        assert group.param_gather_dispatched is active
        expected = master if owns_local_shard and not active else torch.full((4,), -1.0)
        torch.testing.assert_close(receive, expected, rtol=0, atol=0)
        # Existing native storage and another optimizer's buffers remain untouched.
        assert native_group.param_gather_dispatched and sibling_group.param_gather_dispatched
        chunk._start_bucket_group_param_sync(group, force_sync=True)
        assert group.sync_count == attempt + 1
        assert group.param_gather_dispatched
