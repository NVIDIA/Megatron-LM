# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Prepare V4.1 typed-pipeline plans from main's ContextParallelBatch contract."""

from copy import copy
from dataclasses import fields, replace
from functools import partial

import torch

from megatron.core.context_parallel import ContextParallelBatch
from megatron.core.models.deepseek_v41.state import BatchShape
from megatron.core.pipeline_parallel.pipeline_payload import (
    PipelineDataIterator,
    PipelinePayloadPlan,
)
from megatron.core.utils import get_attr_wrapped_model


class _V41GraphInputIterator:
    """Already-normalized static inputs, consumed once by the pipeline hook."""

    def __init__(self, batches, stage):
        self._batches = iter(batches)
        self.graph_schedule = stage

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._batches)


def _graph_input_signature(value):
    """Describe graph-visible geometry and host constants without reading tensors."""
    if isinstance(value, torch.Tensor):
        return ('tensor', tuple(value.shape), value.dtype, value.device, value.stride())
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError('V4.1 fixed graph inputs require string dictionary keys')
        return ('dict', tuple((key, _graph_input_signature(item)) for key, item in value.items()))
    if isinstance(value, list):
        return ('list', tuple(_graph_input_signature(item) for item in value))
    if value is None or type(value) in (bool, int, float, str):
        return (type(value), value)
    raise ValueError(f'Unsupported V4.1 fixed graph input metadata: {type(value).__name__}')


def _graph_input_payload(cp_batch):
    """Flatten the supported CP contract; never pass dataclasses to static loading."""
    if (
        not isinstance(cp_batch, ContextParallelBatch)
        or cp_batch.boundary_layout != 'contiguous'
        or set(cp_batch.batches_by_layout) != {'contiguous'}
        or set(cp_batch.packed_seq_params_by_layout) != {'contiguous'}
        or cp_batch.thd_plan is not None
    ):
        raise ValueError('V4.1 fixed graph inputs require one contiguous CP layout without a plan')
    packed = cp_batch.get_packed_seq_params()
    if packed is not None and (
        packed.local_cp_size is not None or packed.cp_scatter_cache is not None
    ):
        raise ValueError('V4.1 fixed graph inputs do not support dynamic CP metadata')
    return {
        'batch': dict(cp_batch.get_batch()),
        'packed': (
            {
                field.name: getattr(packed, field.name)
                for field in fields(packed)
                if field.name != 'cp_group'
            }
            if packed is not None
            else None
        ),
    }


def prepare_v41_full_graph_inputs(
    data_iterator,
    model,
    num_microbatches,
    *,
    args,
    get_batch,
    static_loader,
    forward_only=False,
    capture_pending=False,
):
    """Preprocess fixed V4.1 inputs and bind their static storage outside capture.

    A stage's tensor values may change on every replay. Shapes, packed host
    metadata and CP group identity must remain fixed, checked before any copy.
    Returning None preserves the ordinary full-iteration loader for other backends.
    """
    models = model if isinstance(model, list) else [model]
    config = get_attr_wrapped_model(models[0], 'config')
    options = getattr(config, 'engram_config', None)
    if (
        getattr(config, 'cuda_graph_impl', None) != 'full_iteration'
        or options is None
        or options.communication_backend != 'symmetric'
    ):
        return None
    if (
        len(models) != 1
        or config.pipeline_model_parallel_size != 1
        or config.tensor_model_parallel_size != 1
        or getattr(config, 'virtual_pipeline_model_parallel_size', None) is not None
        or getattr(config, 'hybrid_context_parallel', False)
    ):
        raise ValueError('V4.1 fixed graph inputs require PP1/TP1, no VPP and fixed CP')
    model = models[0]
    stage = 'validation' if forward_only else 'training'
    # Eval may construct another wrapper while its graph and loader storage persist.
    # Keep this contract with the model, independently of the wrapper instance.
    stage_signatures = getattr(model, '_v41_full_graph_input_signatures', {})
    publication_wrapper = None
    if stage not in stage_signatures or capture_pending:
        wrapper = model
        while wrapper is not None:
            if getattr(wrapper, 'overlap_param_gather_with_optimizer_step', False):
                raise ValueError(
                    'Symmetric Engram full graphs do not support '
                    'overlap_param_gather_with_optimizer_step: external gather handles '
                    'cannot be finalized by graph replay'
                )
            if hasattr(wrapper, 'finish_pending_param_sync') and hasattr(
                wrapper, 'reset_param_sync_dispatch_state'
            ):
                # Preparing/capturing may republish weights after a previous gather
                # cleared its reused storage. LayerWise stages masters inside each
                # gather; standard DistOpt stages externally, before this hook.
                for group in getattr(wrapper, 'all_bucket_groups', ()):
                    for bucket in group.buckets:
                        if bucket.reuse_grad_buffer_for_param_ag and any(
                            not getattr(param, 'is_managed_by_layer_wise_optimizer', False)
                            for param in bucket.params_list
                        ):
                            raise ValueError(
                                'Symmetric Engram full graphs require LayerWise ownership '
                                'for FP8 parameters reusing gradient storage for parameter gather'
                            )
                publication_wrapper = wrapper
                break
            wrapper = getattr(wrapper, 'module', None)
    if isinstance(data_iterator, list):
        if len(data_iterator) != 1:
            raise ValueError('V4.1 fixed graph inputs require one data iterator')
        data_iterator = data_iterator[0]
    if data_iterator is None or num_microbatches < 1:
        raise ValueError('V4.1 fixed graph inputs require a nonempty local batch schedule')
    vp_stage = get_attr_wrapped_model(model, 'vp_stage')
    batches = [
        normalize_v41_batch(get_batch(data_iterator, vp_stage)) for _ in range(num_microbatches)
    ]
    payloads = [_graph_input_payload(batch) for batch in batches]
    signatures = tuple(
        (
            _graph_input_signature(payload),
            (
                id(batch.get_packed_seq_params().cp_group)
                if batch.get_packed_seq_params() is not None
                else None
            ),
        )
        for payload, batch in zip(payloads, batches)
    )
    if stage in stage_signatures and stage_signatures[stage] != signatures:
        raise ValueError(f'V4.1 {stage} graph requires fixed batch and packed metadata signatures')
    static_batches = []
    for index, (batch, payload) in enumerate(zip(batches, payloads)):
        loaded = static_loader(payload, stage, index)
        packed = copy(batch.get_packed_seq_params())
        if packed is not None:
            # Calling the dataclass constructor would replace the bound seq_idx.
            for name, value in loaded['packed'].items():
                setattr(packed, name, value)
        static_batches.append(
            ContextParallelBatch.from_single_layout('contiguous', dict(loaded['batch']), packed)
        )
    prepare = get_attr_wrapped_model(model, 'prepare_engram_graph_inputs')
    created = prepare(static_batches, stage)
    if (created or capture_pending) and publication_wrapper is not None:
        # Preparation can publish initial serving parameters. Drain that work and
        # let begin_graph_step record the actual publication in the captured DAG.
        publication_wrapper.finish_pending_param_sync()
        publication_wrapper.reset_param_sync_dispatch_state()
    stage_signatures[stage] = signatures
    model._v41_full_graph_input_signatures = stage_signatures
    return [_V41GraphInputIterator(static_batches, stage)]


def normalize_v41_batch(cp_batch):
    """Keep logical lengths distinct from storage padding for attention and Engram."""
    batch = cp_batch.get_batch()
    packed = cp_batch.get_packed_seq_params()
    logical = batch.get('cu_seqlens')
    if packed is not None and logical is not None:
        packed = replace(
            packed, cu_seqlens_q=logical.reshape(-1).int(), cu_seqlens_kv=logical.reshape(-1).int()
        )
        cp_batch.packed_seq_params_by_layout[cp_batch.boundary_layout] = packed
    # Token padding is represented by packed logical/physical lengths. Dense masks
    # are not needed, and are not silently substituted for the packed contract.
    if batch.get('padding_mask') is not None:
        if packed is None or logical is None:
            raise ValueError('V4.1 padded batches require original logical sequence prefixes')
        batch['padding_mask'] = None
    return cp_batch


def batch_shape(cp_batch, args):
    """Derive the same capacity on data-owning and metadata-only PP stages."""
    batch, packed = cp_batch.get_batch(), cp_batch.get_packed_seq_params()
    data = next((batch.get(k) for k in ('tokens', 'labels') if batch.get(k) is not None), None)
    if data is not None:
        return BatchShape.from_batch(data, packed, args.context_parallel_size)
    if packed is not None:
        if (
            not isinstance(packed.total_tokens, int)
            or packed.total_tokens % args.context_parallel_size
        ):
            raise ValueError('Packed PP metadata must expose an aligned host token capacity')
        return BatchShape(
            packed.total_tokens // args.context_parallel_size,
            1,
            packed.max_seqlen_q,
            packed.cu_seqlens_q.numel() - 1,
            args.context_parallel_size,
        )
    return BatchShape(args.seq_length, args.micro_batch_size)


def prepare_v41_pipeline_inputs(
    iterator,
    model,
    num_microbatches,
    *,
    args,
    get_batch,
    forward_only=False,
    hold_table_reads=False,
):
    """Stage variable shapes before P2P; keep fixed SBHD batches lazy."""
    config = get_attr_wrapped_model(model, 'config')
    options = getattr(config, 'engram_config', None)
    prefetch = options is not None and options.prefetch
    ready = isinstance(iterator, _V41GraphInputIterator)
    if not ready and not prefetch and getattr(config, 'pipeline_model_parallel_size', None) == 1:
        # The no-pipeline schedule only needs lookahead for an enabled prefetcher.
        # Preserve lazy batch loading (including packed batches) otherwise.
        return iterator
    describe = get_attr_wrapped_model(model, 'pipeline_payload_spec')
    vp_stage = get_attr_wrapped_model(model, 'vp_stage')
    load = partial(next, iterator) if ready else partial(get_batch, iterator, vp_stage)
    if (
        not ready
        and not prefetch
        and not (
            args.sft
            or args.dataloader_inter_document_masking
            or getattr(args, 'sequence_packing_scheduler', None) is not None
        )
    ):
        incoming, outgoing = describe(BatchShape(args.seq_length, args.micro_batch_size))
        return PipelineDataIterator(
            load,
            PipelinePayloadPlan((incoming,) * num_microbatches, (outgoing,) * num_microbatches),
        )
    batches, incoming, outgoing = [], [], []
    for _ in range(num_microbatches):
        batch = load() if ready else normalize_v41_batch(load())
        recv, send = describe(batch_shape(batch, args))
        batches.append(batch)
        incoming.append(recv)
        outgoing.append(send)
    prepare_batch = None
    if ready or prefetch:
        stage_inputs = get_attr_wrapped_model(model, 'stage_engram_inputs')
        # Interleaved schedules may republish parameters after preparation.
        # Keep their per-lookup fences until publication has a read-lease contract.
        hold = (
            hold_table_reads
            and vp_stage is None
            and not getattr(args, 'use_megatron_fsdp', False)
            and not getattr(args, 'use_torch_fsdp2', False)
            and not getattr(args, 'use_custom_fsdp', False)
        )
        if ready:
            stage_inputs(batches, graph_schedule=iterator.graph_schedule)
        else:
            stage_inputs(batches, hold_table_reads=hold)
        prepare_batch = get_attr_wrapped_model(model, 'prefetch_engram_batch')
    return PipelineDataIterator(
        batches, PipelinePayloadPlan(tuple(incoming), tuple(outgoing)), prepare_batch=prepare_batch
    )


def finish_v41_pipeline_inputs(iterator, model):
    """Release staged table readers before training updates, also after evaluation."""
    runtime = get_attr_wrapped_model(model, 'engram_runtime')
    if runtime is not None:
        runtime.finish_table_reads()
