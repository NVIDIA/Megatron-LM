# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Packed metadata-only stages must plan the same buffers as data-owning stages."""

import tempfile
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from megatron.core.context_parallel import ContextParallelBatch
from megatron.core.models.deepseek_v41.model import DeepSeekV41Model
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.datasets.v41_pipeline import (
    batch_shape,
    normalize_v41_batch,
    prepare_v41_full_graph_inputs,
    prepare_v41_pipeline_inputs,
)


@pytest.mark.parametrize("scheduled", [False, True])
def test_packed_plans_preserve_logical_lengths_and_consume_batches_once(scheduled):
    logical = torch.tensor([0, 5, 11], dtype=torch.int32)
    padded = torch.tensor([0, 8, 16], dtype=torch.int32)
    params = PackedSeqParams(
        qkv_format='thd',
        cu_seqlens_q=padded,
        cu_seqlens_kv=padded,
        cu_seqlens_q_padded=padded,
        cu_seqlens_kv_padded=padded,
        max_seqlen_q=8,
        max_seqlen_kv=8,
        total_tokens=16,
    )
    args = SimpleNamespace(
        context_parallel_size=2,
        sft=not scheduled,
        dataloader_inter_document_masking=False,
        sequence_packing_scheduler='dp_balanced' if scheduled else None,
    )
    batches = []
    for owns_data in (True, False):
        batch = ContextParallelBatch.from_single_layout(
            'contiguous',
            dict(
                cu_seqlens=logical, tokens=torch.ones(1, 8, dtype=torch.long) if owns_data else None
            ),
            params,
        )
        batches.append(normalize_v41_batch(batch))
    assert batch_shape(batches[0], args) == batch_shape(batches[1], args)
    assert torch.equal(batches[0].get_packed_seq_params().cu_seqlens_q, logical)
    model = SimpleNamespace(
        config=SimpleNamespace(engram_config=None),
        vp_stage=0,
        pipeline_payload_spec=lambda shape: (shape, shape),
    )
    reads = []

    def get_batch(iterator, stage):
        reads.append(stage)
        return next(iterator)

    prepared = prepare_v41_pipeline_inputs(iter(batches), model, 2, args=args, get_batch=get_batch)
    assert reads == [0, 0]
    assert prepared.pipeline_payload_plan.incoming[0] == prepared.pipeline_payload_plan.incoming[1]
    assert list(prepared) == batches
    assert reads == [0, 0]


def test_pp1_without_prefetch_keeps_batch_loading_lazy():
    iterator = iter([object()])
    model = SimpleNamespace(
        config=SimpleNamespace(engram_config=None, pipeline_model_parallel_size=1)
    )
    prepared = prepare_v41_pipeline_inputs(iterator, model, 1, args=None, get_batch=None)
    assert prepared is iterator


def test_pipeline_lookahead_keeps_ticket_with_its_microbatch():
    from megatron.core.pipeline_parallel.pipeline_payload import (
        PipelineDataIterator,
        PipelinePayloadPlan,
    )

    prepared = []

    def prepare(index):
        prepared.append(index)
        return {'lookup_ticket': object()}

    iterator = PipelineDataIterator(
        ['a', 'b', 'c'], PipelinePayloadPlan((None,) * 3, (None,) * 3), prepare_batch=prepare
    )
    assert prepared == [0]
    ticket = iterator._next_kwargs['lookup_ticket']
    batch, kwargs = iterator.next_with_model_kwargs()
    assert batch == 'a' and kwargs['lookup_ticket'] is ticket
    assert prepared == [0, 1]
    batch, second = iterator.next_with_model_kwargs()
    assert batch == 'b' and second['lookup_ticket'] is not ticket
    assert prepared == [0, 1, 2]
    assert iterator.next_with_model_kwargs()[0] == 'c'
    with pytest.raises(StopIteration):
        iterator.next_with_model_kwargs()


def _engram_pipeline_inputs_worker(rank, path):
    dist.init_process_group(
        'gloo', init_method='file://' + path, rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    try:
        pp = cp = None
        for members in ([0, 2], [1, 3], [0, 1], [2, 3]):
            group = dist.new_group(members, backend='gloo')
            if rank in members:
                if members[1] - members[0] == 2:
                    pp = group
                else:
                    cp = group
        logical = torch.tensor([0, 3, 6], dtype=torch.int32)
        padded = torch.tensor([0, 4, 8], dtype=torch.int32)
        packed = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=logical,
            cu_seqlens_kv=logical,
            cu_seqlens_q_padded=padded,
            cu_seqlens_kv_padded=padded,
            max_seqlen_q=3,
            max_seqlen_kv=3,
            cp_group=cp,
        )
        tokens = torch.tensor([[1, 2, 3, 0]]) + cp.rank() * 10
        batches = [
            ContextParallelBatch.from_single_layout(
                'contiguous',
                {'tokens': tokens + index if pp.rank() == 0 else None},
                packed if pp.rank() == 0 else None,
            )
            for index in range(2)
        ]
        calls, cache, received = [], {}, []
        embed = object()

        def hasher(local_tokens, valid, sequence, *, cp_group):
            assert cp_group is cp
            torch.testing.assert_close(valid, torch.tensor([[True, True, True, False]]))
            torch.testing.assert_close(sequence, torch.full((1, 4), cp.rank(), dtype=torch.long))
            return local_tokens[..., None, None]

        def prepare(lookups, *, hold_table_reads=False):
            assert not hold_table_reads
            calls.append('prepare')
            result = []
            for module, hashes in lookups:
                assert module is embed
                received.append(hashes)
                result.append(object())
            return result

        runtime = SimpleNamespace(
            reset=lambda: calls.append('reset'),
            prepare=prepare,
            prefetch_ticket=lambda ticket: calls.append('prefetch'),
        )
        model = SimpleNamespace(
            vp_stage=0,
            pg_collection=ProcessGroupCollection(pp=pp, cp=cp),
            pipeline_control_group=pp,
            parameters=lambda: iter([torch.zeros(1)]),
            engram_input_cache=cache,
            engram_runtime=runtime,
            engram_hash=hasher,
            decoder=SimpleNamespace(
                layers=[
                    SimpleNamespace(
                        layer_number=3, engram=SimpleNamespace(hash_index=0, embed=embed)
                    )
                ]
            ),
        )
        model._prepare_engram_routes = DeepSeekV41Model._prepare_engram_routes.__get__(model)
        DeepSeekV41Model.stage_engram_inputs(model, batches)
        assert calls == ['reset', 'prepare']
        assert len(received) == 2
        for index in range(2):
            torch.testing.assert_close(cache[index][0], tokens + index)
            torch.testing.assert_close(cache[index][1].cu_seqlens_q, logical)
            torch.testing.assert_close(cache[index][1].cu_seqlens_q_padded, padded)
        # A later virtual chunk reuses the first chunk's PP broadcasts and buffers.
        shared_tokens = cache[0][0]
        model.vp_stage = 1
        DeepSeekV41Model.stage_engram_inputs(model, batches)
        assert cache[0][0] is shared_tokens and calls == ['reset', 'prepare', 'prepare']
        kwargs = DeepSeekV41Model.prefetch_engram_batch(model, 1)
        assert set(kwargs['engram_tickets']) == {2}
        torch.testing.assert_close(received[1], (tokens + 1)[..., None, None])
        assert calls[-1] == 'prefetch'
    finally:
        dist.destroy_process_group()


def test_engram_lookahead_pp2_cp2_and_shared_vpp_metadata():
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(_engram_pipeline_inputs_worker, args=(directory + '/rendezvous',), nprocs=4)


@pytest.mark.parametrize('forward_only', [False, True])
def test_schedule_finishes_input_reads_after_all_microbatches(monkeypatch, forward_only):
    """An optimizer may start only after the last reader, including evaluation."""
    from megatron.core import ModelParallelConfig
    from megatron.core.pipeline_parallel import schedules

    events = []
    config = ModelParallelConfig(pipeline_model_parallel_size=1)
    config.calculate_per_token_loss = False
    config.finalize_model_grads_func = lambda *args, **kwargs: events.append('grad-finalize')
    model = SimpleNamespace(config=config, model_type='test')
    prepared = object()

    def step(*args, **kwargs):
        raise AssertionError('The schedule should call its forward computation boundary')

    def prepare(iterator, actual_model, count, *, forward_only):
        assert actual_model is model and count == 3
        events.append('prepare')
        return prepared

    def finish(iterator, actual_model):
        assert iterator is prepared and actual_model is model
        events.append('release')

    step.prepare_pipeline_inputs = prepare
    step.finish_pipeline_inputs = finish

    def forward(*args, **kwargs):
        assert args[1] is prepared
        events.append('forward')
        return None, 0

    monkeypatch.setattr(schedules, 'forward_step', forward)
    monkeypatch.setattr(schedules, 'backward_step', lambda *args: events.append('backward'))
    schedules.forward_backward_no_pipelining(
        forward_step_func=step,
        data_iterator=iter(()),
        model=model,
        num_microbatches=3,
        seq_length=1,
        micro_batch_size=1,
        forward_only=forward_only,
        pg_collection=ProcessGroupCollection(tp=None, cp=SimpleNamespace(size=lambda: 1)),
    )
    expected = ['prepare'] + (['forward'] if forward_only else ['forward', 'backward']) * 3
    expected += ['release'] + ([] if forward_only else ['grad-finalize'])
    assert events == expected


@pytest.mark.parametrize('vp_stage', [None, 0, 1])
@pytest.mark.parametrize('fsdp', [None, 'use_megatron_fsdp', 'use_torch_fsdp2', 'use_custom_fsdp'])
def test_table_read_scope_requires_stable_schedule_publication(monkeypatch, vp_stage, fsdp):
    """VPP/FSDP may republish serving weights inside a schedule, so keep fences."""
    from megatron.training.datasets import v41_pipeline

    holds = []
    batch = ContextParallelBatch.from_single_layout(
        'contiguous', {'tokens': torch.ones(1, 4, dtype=torch.long)}, None
    )
    model = SimpleNamespace(
        config=SimpleNamespace(engram_config=SimpleNamespace(prefetch=True)),
        vp_stage=vp_stage,
        pipeline_payload_spec=lambda shape: (None, None),
        stage_engram_inputs=lambda batches, *, hold_table_reads: holds.append(hold_table_reads),
        prefetch_engram_batch=lambda index: {},
    )
    args = SimpleNamespace(context_parallel_size=1)
    if fsdp is not None:
        setattr(args, fsdp, True)
    iterator = v41_pipeline.prepare_v41_pipeline_inputs(
        iter([batch]),
        model,
        1,
        args=args,
        get_batch=lambda iterator, stage: next(iterator),
        hold_table_reads=True,
    )
    assert list(iterator) == [batch]
    assert holds == [vp_stage is None and fsdp is None]


@pytest.fixture
def full_graph_inputs(monkeypatch):
    """Exercise the static-copy contract on CPU without creating a CUDA stream."""
    from copy import deepcopy

    from megatron.core.full_cuda_graph import clone_tensors_in_struct

    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    buffers, events, selected = {}, [], []

    def loader(payload, stage, index):
        events.append(('copy', stage, index))
        key = (stage, index)
        if key not in buffers:
            buffers[key] = deepcopy(payload)
        else:
            clone_tensors_in_struct(buffers[key], payload)
        return buffers[key]

    def prepare(batches, stage):
        events.append(('prepare', stage))
        created = stage not in selected
        selected.append(stage)
        return created

    model = SimpleNamespace(
        config=SimpleNamespace(
            cuda_graph_impl='full_iteration',
            pipeline_model_parallel_size=1,
            tensor_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            hybrid_context_parallel=False,
            engram_config=SimpleNamespace(communication_backend='symmetric', prefetch=False),
        ),
        vp_stage=None,
        prepare_engram_graph_inputs=prepare,
        finish_pending_param_sync=lambda: events.append('finish-param-sync'),
        reset_param_sync_dispatch_state=lambda: events.append('reset-param-sync'),
        pipeline_payload_spec=lambda shape: (shape, shape),
        stage_engram_inputs=lambda batches, **kwargs: events.append(('stage', kwargs)),
        prefetch_engram_batch=lambda index: {'engram_tickets': {index: object()}},
    )
    args = SimpleNamespace(context_parallel_size=1)

    def run(batches, **kwargs):
        return prepare_v41_full_graph_inputs(
            iter(batches),
            [model],
            len(batches),
            args=args,
            get_batch=lambda iterator, vp_stage: next(iterator),
            static_loader=loader,
            **kwargs,
        )[0]

    return model, args, buffers, events, run


def _full_graph_input_batch(value=1, *, logical=(0, 3, 6), max_seqlen=4):
    logical = torch.tensor(logical, dtype=torch.int32)
    padded = torch.tensor([0, 4, 8], dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format='thd',
        cu_seqlens_q=logical,
        cu_seqlens_kv=logical,
        cu_seqlens_q_padded=padded,
        cu_seqlens_kv_padded=padded,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
        total_tokens=8,
    )
    return ContextParallelBatch.from_single_layout(
        'contiguous',
        {'tokens': torch.full((1, 8), value, dtype=torch.long), 'cu_seqlens': logical},
        packed,
    )


def test_full_graph_inputs_refresh_tensor_values_at_fixed_addresses(full_graph_inputs):
    model, args, buffers, events, run = full_graph_inputs
    first = list(run([_full_graph_input_batch()]))[0]
    tokens = first.get_batch()['tokens']
    packed = first.get_packed_seq_params()
    pointers = tokens.data_ptr(), packed.cu_seqlens_q.data_ptr(), packed.seq_idx.data_ptr()
    source = _full_graph_input_batch(9, logical=(0, 2, 5))
    second = list(run([source]))[0]
    assert pointers == (
        second.get_batch()['tokens'].data_ptr(),
        second.get_packed_seq_params().cu_seqlens_q.data_ptr(),
        second.get_packed_seq_params().seq_idx.data_ptr(),
    )
    torch.testing.assert_close(tokens, source.get_batch()['tokens'])
    torch.testing.assert_close(packed.cu_seqlens_q, source.get_batch()['cu_seqlens'])
    assert tokens.data_ptr() != source.get_batch()['tokens'].data_ptr()
    assert events.count('finish-param-sync') == events.count('reset-param-sync') == 1
    assert events.count(('prepare', 'training')) == 2


@pytest.mark.parametrize('changed', ['max_seqlen', 'prefix_shape', 'microbatches', 'layout'])
def test_full_graph_inputs_reject_changes_before_any_static_copy(full_graph_inputs, changed):
    model, args, buffers, events, run = full_graph_inputs
    list(run([_full_graph_input_batch()]))
    original = buffers[('training', 0)]['batch']['tokens'].clone()
    batch = _full_graph_input_batch(9)
    batches = [batch]
    if changed == 'max_seqlen':
        batch.get_packed_seq_params().max_seqlen_q = 8
    elif changed == 'prefix_shape':
        batch.get_batch()['cu_seqlens'] = torch.tensor([0, 6], dtype=torch.int32)
    elif changed == 'microbatches':
        batches.append(_full_graph_input_batch(10))
    else:
        batch.thd_plan = object()
    events.clear()
    with pytest.raises(ValueError, match='fixed|layout'):
        run(batches)
    assert events == []
    torch.testing.assert_close(buffers[('training', 0)]['batch']['tokens'], original)


def test_full_graph_inputs_train_eval_train_and_capture_boundary(full_graph_inputs):
    model, args, buffers, events, run = full_graph_inputs
    first = list(run([_full_graph_input_batch(), _full_graph_input_batch(2)]))
    validation = list(run([_full_graph_input_batch(3)], forward_only=True))
    events.clear()
    resumed = list(
        run([_full_graph_input_batch(4), _full_graph_input_batch(5)], capture_pending=True)
    )
    assert len(validation) == 1 and len(resumed) == 2
    assert first[0].get_batch()['tokens'] is resumed[0].get_batch()['tokens']
    assert first[0].get_batch()['tokens'] is not validation[0].get_batch()['tokens']
    assert events[-3:] == [('prepare', 'training'), 'finish-param-sync', 'reset-param-sync']
    events.clear()
    list(run([_full_graph_input_batch(6), _full_graph_input_batch(7)]))
    assert 'reset-param-sync' not in events


@pytest.mark.parametrize('capture_pending', [False, True])
@pytest.mark.parametrize('external', ['staging', 'gather'])
def test_full_graph_inputs_reject_external_publication_before_copy(
    full_graph_inputs, capture_pending, external
):
    model, args, buffers, events, run = full_graph_inputs
    if capture_pending:
        list(run([_full_graph_input_batch()]))
        original = buffers[('training', 0)]['batch']['tokens'].clone()
        events.clear()
    model.all_bucket_groups = [
        SimpleNamespace(
            buckets=[
                SimpleNamespace(
                    reuse_grad_buffer_for_param_ag=external == 'staging',
                    params_list=[SimpleNamespace(is_managed_by_layer_wise_optimizer=False)],
                )
            ]
        )
    ]
    model.overlap_param_gather_with_optimizer_step = external == 'gather'
    with pytest.raises(ValueError, match='LayerWise|overlap_param_gather_with_optimizer_step'):
        run([_full_graph_input_batch(9)], capture_pending=capture_pending)
    assert events == []
    if capture_pending:
        torch.testing.assert_close(buffers[('training', 0)]['batch']['tokens'], original)
    else:
        assert not buffers


@pytest.mark.parametrize('reuse,layerwise', [(False, False), (True, True)])
def test_full_graph_inputs_accept_self_contained_publication(full_graph_inputs, reuse, layerwise):
    model, args, buffers, events, run = full_graph_inputs
    model.all_bucket_groups = [
        SimpleNamespace(
            buckets=[
                SimpleNamespace(
                    reuse_grad_buffer_for_param_ag=reuse,
                    params_list=[SimpleNamespace(is_managed_by_layer_wise_optimizer=layerwise)],
                )
            ]
        )
    ]
    list(run([_full_graph_input_batch()]))
    list(run([_full_graph_input_batch(9)], capture_pending=True))
    assert events.count('finish-param-sync') == events.count('reset-param-sync') == 2


@pytest.mark.parametrize('prefetch', [False, True])
def test_full_graph_ready_inputs_stage_without_loading_twice(full_graph_inputs, prefetch):
    model, args, buffers, events, run = full_graph_inputs
    model.config.engram_config.prefetch = prefetch
    ready = run([_full_graph_input_batch(), _full_graph_input_batch(2)])

    def forbidden_load(*args):
        raise AssertionError('get_batch already ran outside the graph')

    iterator = prepare_v41_pipeline_inputs(ready, model, 2, args=args, get_batch=forbidden_load)
    first, first_kwargs = iterator.next_with_model_kwargs()
    second, second_kwargs = iterator.next_with_model_kwargs()
    assert first.get_batch()['tokens'][0, 0] == 1
    assert second.get_batch()['tokens'][0, 0] == 2
    assert first_kwargs['engram_tickets'] is not second_kwargs['engram_tickets']
    assert ('stage', {'graph_schedule': 'training'}) in events


@pytest.mark.parametrize(
    'field,value',
    [
        ('pipeline_model_parallel_size', 2),
        ('tensor_model_parallel_size', 2),
        ('hybrid_context_parallel', True),
    ],
)
def test_full_graph_inputs_reject_unsupported_parallelism(full_graph_inputs, field, value):
    model, args, buffers, events, run = full_graph_inputs
    setattr(model.config, field, value)
    with pytest.raises(ValueError, match='PP1|fixed'):
        run([_full_graph_input_batch()])
    assert events == []


@pytest.mark.parametrize('backend', ['nccl', 'static'])
def test_full_graph_inputs_leave_other_backends_to_default_loader(full_graph_inputs, backend):
    model, args, buffers, events, run = full_graph_inputs
    model.config.engram_config.communication_backend = backend

    def forbidden(*args):
        raise AssertionError('The default loader owns these inputs')

    assert (
        prepare_v41_full_graph_inputs(
            iter(()), model, 1, args=args, get_batch=forbidden, static_loader=forbidden
        )
        is None
    )
    assert events == []


@pytest.mark.parametrize('mode', ['absent', 'fallback', 'prepared'])
def test_full_graph_wrapper_preparation_hook_preserves_fallback(monkeypatch, mode):
    import sys

    from megatron.core.full_cuda_graph import FullCudaGraphWrapper

    module = sys.modules[FullCudaGraphWrapper.__module__]
    loader, original, prepared, fallback = object(), object(), [iter(())], [iter(())]
    events = []
    monkeypatch.setattr(module, 'StaticBufferLoader', lambda: loader)
    monkeypatch.setattr(
        module,
        'get_rerun_state_machine',
        lambda: SimpleNamespace(run_deferred_validations=lambda stage: None),
    )
    monkeypatch.setattr(FullCudaGraphWrapper, 'cuda_graph', {'training': None, 'validation': None})
    monkeypatch.setattr(FullCudaGraphWrapper, 'curr_iteration', {'training': 0, 'validation': 0})
    monkeypatch.setattr(FullCudaGraphWrapper, 'result', {'training': None, 'validation': None})

    def step(*args):
        pass

    def hook(iterator, model, count, **kwargs):
        events.append('prepare')
        assert iterator is original and count == 2
        assert kwargs == dict(static_loader=loader, forward_only=False, capture_pending=False)
        return prepared if mode == 'prepared' else None

    if mode != 'absent':
        step.prepare_full_graph_inputs = hook
    wrapper = FullCudaGraphWrapper(
        lambda **kwargs: kwargs['data_iterator'], cuda_graph_warmup_steps=2
    )
    wrapper.data_read = lambda *args: events.append('default') or fallback
    result = wrapper(
        forward_step_func=step,
        model=object(),
        data_iterator=original,
        num_microbatches=2,
        seq_length=8,
        forward_only=False,
    )
    assert result is (prepared if mode == 'prepared' else fallback)
    assert events == (
        {'absent': ['default'], 'fallback': ['prepare', 'default'], 'prepared': ['prepare']}[mode]
    )


def test_full_graph_wrapper_marks_capture_boundary_before_loading(monkeypatch):
    import sys

    from megatron.core.full_cuda_graph import FullCudaGraphWrapper

    module = sys.modules[FullCudaGraphWrapper.__module__]
    monkeypatch.setattr(module, 'StaticBufferLoader', lambda: object())
    monkeypatch.setattr(FullCudaGraphWrapper, 'curr_iteration', {'training': 1, 'validation': 1})

    def hook(iterator, model, count, **kwargs):
        assert kwargs['capture_pending'] and kwargs['forward_only']
        raise RuntimeError('input hook precedes capture')

    step = SimpleNamespace(prepare_full_graph_inputs=hook)
    wrapper = FullCudaGraphWrapper(None, cuda_graph_warmup_steps=1)
    with pytest.raises(RuntimeError, match='input hook precedes capture'):
        wrapper(
            forward_step_func=step,
            model=object(),
            data_iterator=object(),
            num_microbatches=1,
            seq_length=8,
            forward_only=True,
        )
