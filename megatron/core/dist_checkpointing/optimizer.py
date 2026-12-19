# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2022-2023, NVIDIA CORPORATION.  All rights reserved.

"""Helpers for defining sharding for optimizer states based on existing sharding
for model parameters.
"""

import logging
import math
from copy import deepcopy
from dataclasses import replace
from typing import Dict, Iterable, Tuple, Union

logger = logging.getLogger(__name__)

import torch

from megatron.core.utils import log_single_rank, to_local_if_dtensor

from .dict_utils import nested_values
from .mapping import (
    LocalNonpersistentObject,
    ReplicaId,
    ShardedStateDict,
    ShardedTensor,
    ShardedTensorFactory,
    StateDict,
    get_checkpoint_parameter_id,
)
from .utils import extract_sharded_tensors_and_factories

KEEP_VARS_HINT = (
    " Make sure state dict contains original torch.nn.Parameters (not pure torch.Tensors)"
    " by passing `keep_vars=True` to `.state_dict()`. If any transformation of the original"
    " parameter is needed, use a ShardedTensorFactory."
)


def get_optim_param_to_id_map(optim_params_iter: Iterable[torch.nn.Parameter]) -> Dict[int, int]:
    """Generate mapping from optimizer param to optimizer state id."""
    param_mappings = {}
    for i, param in enumerate(optim_params_iter):
        param = to_local_if_dtensor(param)
        if id(param) not in param_mappings:
            param_mappings[id(param)] = i
    return param_mappings


def get_param_id_to_sharded_param_map(
    model_sharded_state_dict: ShardedStateDict, optim_params_iter: Iterable[torch.nn.Parameter]
) -> Dict[int, Union[ShardedTensor, ShardedTensorFactory]]:
    """Generate mapping from optimizer state ids to model sharded parameters.

    Args:
        model_sharded_state_dict: sharded state dict with all model sharded tensors
            (can have any structure)
        optim_params_iter: iterable which iterates over model parameters tracked by the optimizer.
            The iteration must be in the same order as in the optimizer parameters.

    Returns:
        Dict[int, Union[ShardedTensor, ShardedTensorFactory]]: mapping from optimizer state ids
            to model sharded parameters.
    """
    model_sharded_state_dict, _ = extract_sharded_tensors_and_factories(model_sharded_state_dict)
    id_to_sharded_param_map = {}
    param_to_id_map = get_optim_param_to_id_map(optim_params_iter)
    # If using PyTorch FSDP2 the values in model_sharded_state_dict would
    # have been converted to local tensors during initialization.
    # See the make_(tp)_sharded_tensor_for_checkpoint functions.
    for ten in nested_values(model_sharded_state_dict):
        param_id = get_checkpoint_parameter_id(ten.data)
        if param_id in param_to_id_map:
            id_to_sharded_param_map[param_to_id_map[param_id]] = ten
        else:
            logger.debug('%s is not tracked by the optimizer', ten)

    if not id_to_sharded_param_map:
        log_single_rank(
            logger,
            logging.WARNING,
            "Sharded parameters mapping is empty. It means tensors in model state dict"
            " do not correspond to tensors in optimizer parameters map."
            " Make sure to call state_dict with `keep_vars=True`.",
        )
    return id_to_sharded_param_map


def make_sharded_optimizer_tensor(
    model_param: Union[ShardedTensor, ShardedTensorFactory], optim_param: torch.Tensor, prefix: str
) -> Union[ShardedTensor, ShardedTensorFactory]:
    """Build a ShardedTensor or ShardedTensorFactory for optimizer param based on model param

    Args:
        model_param (Union[ShardedTensor, ShardedTensorFactory]): model param
        optim_param (torch.Tensor): corresponding optimizer param
        prefix (str): optimizer prefix for the ShardedTensor or ShardedTensorFactory

    Returns:
        Union[ShardedTensor, ShardedTensorFactory]: wrapped optimizer parameter
    """
    optim_param = to_local_if_dtensor(optim_param)
    if isinstance(model_param, ShardedTensorFactory):
        return replace(model_param, key=f'{prefix}.{model_param.key}', data=optim_param)

    assert tuple(optim_param.shape) == model_param.local_shape, (
        f'Optimizer shape ({tuple(optim_param.shape)} does not match model shape '
        f'({model_param.local_shape})'
    )
    sh_ten = replace(
        model_param, key=f'{prefix}.{model_param.key}', data=optim_param, dtype=optim_param.dtype
    )
    sh_ten.validate_metadata_integrity()
    return sh_ten


def make_sharded_optimizer_fragment(
    model_param: ShardedTensor | ShardedTensorFactory,
    optim_param: torch.Tensor,
    prefix: str,
    flattened_range: slice,
    *,
    replica_id: ReplicaId | None = None,
) -> ShardedTensorFactory:
    """Map a flat optimizer slice into model checkpoint coordinates.

    Preserve an existing factory's layout. For ordinary tensors, tile the slice
    into rectangular shards and restore the local optimizer buffer on load.
    """
    key = f'{prefix}.{model_param.key}'
    if replica_id is None:
        replica_id = model_param.replica_id
    if isinstance(model_param, ShardedTensorFactory):
        return replace(
            model_param,
            key=key,
            data=optim_param,
            replica_id=replica_id,
            flattened_range=flattened_range,
        )

    template = model_param.without_data()

    def build(key, data, replica_id, flattened_range):
        start = _fragment_start(flattened_range, data.numel(), math.prod(template.local_shape))
        flat = data.detach().reshape(-1)
        chunks = _optimizer_fragment_chunks(template, key, replica_id, flat, start)
        return _fragment_state(flat.view(data.shape), chunks)

    return ShardedTensorFactory(
        key, optim_param, build, _merge_optimizer_fragment, replica_id, flattened_range
    )


def _fragment_start(span: slice, size: int, limit: int) -> int:
    """Validate the DP interval before taking any views of the state."""
    if (
        span.step not in (None, 1)
        or span.start is None
        or span.stop is None
        or not 0 <= span.start <= span.stop <= limit
    ):
        raise ValueError(f'Invalid optimizer fragment: {span}')
    if size != span.stop - span.start:
        raise ValueError('Optimizer data size does not match its physical parameter slice')
    return span.start


def _optimizer_fragment_chunks(
    template: ShardedTensor, key: str, replica_id: ReplicaId, flat: torch.Tensor, start: int
) -> list[ShardedTensor]:
    """Tile one local row-major interval with the largest aligned rectangles."""
    shape = template.local_shape
    strides = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
    chunks = []
    cursor, end = start, start + flat.numel()
    while cursor < end:
        coords = tuple((cursor // stride) % size for stride, size in zip(strides, shape))
        chunk_shape, count = (), 1  # Scalar.
        for axis, stride in enumerate(strides):
            if cursor % stride or end - cursor < stride:
                continue
            extent = min(shape[axis] - coords[axis], (end - cursor) // stride)
            chunk_shape = (1,) * axis + (extent,) + shape[axis + 1 :]
            count = extent * stride
            break
        offset = list(template.global_offset)
        for axis, coord in enumerate(coords, template.prepend_axis_num):
            offset[axis] += coord
        chunk_shape = (1,) * template.prepend_axis_num + chunk_shape
        chunks.append(
            replace(
                template,
                key=key,
                data=flat.narrow(0, cursor - start, count).view(chunk_shape),
                dtype=flat.dtype,
                local_shape=chunk_shape,
                global_offset=tuple(offset),
                axis_fragmentations=None,
                prepend_axis_num=0,
                replica_id=replica_id,
            )
        )
        cursor += count
    return chunks


def _fragment_state(
    destination: torch.Tensor, chunks: list[ShardedTensor], padding: int = 0
) -> ShardedStateDict:
    """Keep the local destination out of the serialized checkpoint."""
    state = {'layout': LocalNonpersistentObject((destination, padding))}
    # An empty dict would be persisted as common state and collide with a dense load.
    if chunks:
        state['chunks'] = dict(enumerate(chunks))
    return state


@torch.no_grad()
def _merge_optimizer_fragment(state: ShardedStateDict) -> torch.Tensor:
    """Reuse the destination views filled by DCP, copying only separately loaded chunks."""
    destination, padding = state['layout']
    flat = destination.view(-1)
    chunks = state.get('chunks', {})
    if sum(t.numel() for t in chunks.values()) + padding != flat.numel():
        raise ValueError('Optimizer checkpoint is missing logical fragment data')
    cursor = 0
    for index in range(len(chunks)):
        chunk = chunks[index].reshape(-1)
        target = flat.narrow(0, cursor, chunk.numel())
        if not target.is_set_to(chunk):
            target.copy_(chunk)
        cursor += chunk.numel()
    if padding:
        flat[cursor:].zero_()
    return destination


def attach_optimizer_factory(
    factory: ShardedTensorFactory, source: ShardedTensor, *, shard_offset: int = 0
) -> ShardedTensorFactory:
    """Bind physical Adam data without changing when the model factory is built.

    Sample section metadata on a storage-free tensor when optimizer fragments
    are built. Model values never supply optimizer values, and model validation
    keeps its existing build-time behavior. Retain a raw template only for
    explicitly identified legacy unsplit checkpoints.
    """
    metadata = replace(
        factory,
        data=torch.empty(factory.data.shape, dtype=factory.data.dtype, device='meta'),
        optimizer_factory=None,
        optimizer_legacy_shard=None,
    )
    physical_numel = source.data.numel()

    @torch.no_grad()
    def build(key, data, replica_id, flattened_range):
        parts = metadata.build()
        if not isinstance(parts, list) or not parts:
            raise ValueError('Optimizer section metadata must be a nonempty ordered list')
        if any(not isinstance(p, (ShardedTensor, LocalNonpersistentObject)) for p in parts):
            raise ValueError('Unexpected optimizer section metadata')
        span = flattened_range if flattened_range is not None else slice(0, physical_numel)
        start = shard_offset + _fragment_start(span, data.numel(), physical_numel)
        flat = data.detach().reshape(-1)
        stop = start + flat.numel()
        chunks = []
        # Intersect the DP interval with each section before tiling in section coordinates.
        section_start = 0
        for part in parts:
            if isinstance(part, LocalNonpersistentObject):
                continue
            if not part.key.startswith(metadata.key):
                raise ValueError('Optimizer section keys must share the model factory key prefix')
            section_stop = section_start + math.prod(part.local_shape)
            left, right = max(start, section_start), min(stop, section_stop)
            if left < right:
                chunks.extend(
                    _optimizer_fragment_chunks(
                        part,
                        key + part.key[len(metadata.key) :],
                        replica_id,
                        flat[left - start : right - start],
                        left - section_start,
                    )
                )
            section_start = section_stop
        padding = max(0, stop - max(start, section_start))
        return _fragment_state(flat.view(data.shape), chunks, padding)

    companion = ShardedTensorFactory(
        factory.key, source.data, build, _merge_optimizer_fragment, source.replica_id
    )
    return replace(factory, optimizer_factory=companion, optimizer_legacy_shard=source)


def optim_state_to_sharding_state(
    optim_state_dict: StateDict,
    id_to_sharded_param_map: Dict[int, ShardedTensor],
    exclude_keys: Tuple[str] = (),
):
    """Turn optimizer state dict to sharded state dict based on model state dict *in-place*.

    Can be used to add sharding information to most common optimizer state dict.
    Creates separate ShardedTensors for each key in `optim_state_dict['state']`
    (e.g. for torch.optim.Adam there will be separate tensors for `exp_avg` and `exp_avg_sq`)

    Args:
        optim_state_dict (StateDict): optimizer state dict with
            state parameters under `state` key and group hyperparameters under
            `param_groups` -> `params` key.
        id_to_sharded_param_map (Dict[int, ShardedTensor]): mapping from optimizer param ids
            to model sharded tensors. Can be generated with `get_param_id_to_sharded_param_map`
            function.
        exclude_keys (Tuple[str]): optimizer state keys to exclude from the final state dict.

    Returns:
        None: state dict is modified in place
    """
    sharded_state = {}
    for param_id, param_state in optim_state_dict['state'].items():
        sharded_state[param_id] = {}
        for state_key, param in param_state.items():
            if state_key in exclude_keys:
                continue
            if param_id in id_to_sharded_param_map:
                sharded_state[param_id][state_key] = make_sharded_optimizer_tensor(
                    id_to_sharded_param_map[param_id], param, prefix=f'optimizer.state.{state_key}'
                )
            else:
                raise ValueError(f'Param id {param_id} does not match any model sharded param')

    optim_state_dict['param_groups'] = deepcopy(optim_state_dict['param_groups'])
    for group in optim_state_dict['param_groups']:
        group['params'] = LocalNonpersistentObject(group['params'])
    optim_state_dict['state'] = sharded_state
