# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Translate MoE and grouped dense FC1 checkpoint rows between contiguous and runtime GLU layouts.

Model weights are saved as [all gate rows, all up rows]. Optimizer tensors keep
their runtime layout: changing that layout on resume would also require moving
FP32 master weights and moments across distributed-optimizer shard boundaries.
The existing checkpoint configuration describes the optimizer layout; no extra
layout metadata is added to the checkpoint.
"""

import re
from copy import copy
from dataclasses import replace

import torch

from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory

_FC1_KEY = re.compile(r'(?:^|\.)(experts|shared_experts)\.linear_fc1\.(weight|bias)\d*$')
# TEFusedMLPWithGroupedLinear.GLU_INTERLEAVE_SIZE, without importing Transformer Engine.
_DENSE_GLU_INTERLEAVE_SIZE = 32
# Marks checkpoints that store interleaved dense FC1 rows as [gate; up]. Older checkpoints of
# grouped dense runs store them interleaved, as the run used them.
_DENSE_ROWS_KEY = 'glu_dense_fc1_rows'


def _config_value(config, name, default=None):
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _interleave_sizes(config):
    # Core/Bridge configs store the resolved flag; MLM saves CLI activation flags.
    # Match the CLI builder's precedence: squared_relu takes priority over quick_geglu.
    gated_linear_unit = (
        _config_value(config, "gated_linear_unit", False)
        or _config_value(config, "swiglu", False)
        or (
            _config_value(config, "quick_geglu", False)
            and not _config_value(config, "squared_relu", False)
        )
        or _config_value(config, "activation_func") == "swiglu"
    )
    if not gated_linear_unit:
        return {"routed": None, "shared": None, "dense": None}
    sizes = {
        'routed': _config_value(config, 'moe_mlp_glu_interleave_size'),
        'shared': (
            _config_value(config, 'moe_shared_expert_glu_interleave_size')
            if _config_value(config, 'use_grouped_gemm_for_shared_expert', False)
            else None
        ),
    }
    # use_grouped_gemm_for_dense_mlp builds TEFusedMLPWithGroupedLinear, whose FC1 rows are
    # interleaved on its tensor-parallel-1 path only; larger TP falls back to TEFusedMLP.
    sizes['dense'] = (
        _DENSE_GLU_INTERLEAVE_SIZE
        if _config_value(config, 'use_grouped_gemm_for_dense_mlp', False)
        and _config_value(config, 'use_transformer_engine_op_fuser', False)
        and _config_value(config, 'transformer_impl', 'transformer_engine') == 'transformer_engine'
        and _config_value(config, 'tensor_model_parallel_size', 1) == 1
        else None
    )
    for size in sizes.values():
        if size is not None and (not isinstance(size, int) or size <= 0):
            raise ValueError(f'GLU interleave size must be a positive integer, got {size!r}')
    return sizes


def _checkpoint_config(state_dict):
    if 'args' in state_dict:
        return state_dict['args']
    # Bridge stores its model configuration under cfg.model instead of args.
    return _config_value(state_dict.get('cfg'), 'model')


def _source_config(state_dict, checkpoint_config):
    config = _config_value(_config_value(checkpoint_config, 'model'), 'transformer')
    return _checkpoint_config(state_dict) if config is None else config


def _saved_dense_rows(state_dict, checkpoint_config):
    """Block size of the interleaved dense FC1 rows an older checkpoint stores, else None."""
    if state_dict.get(_DENSE_ROWS_KEY) == 'gate_up':
        return None
    return _interleave_sizes(_source_config(state_dict, checkpoint_config))['dense']


def _parallel_sizes(config):
    tp = _config_value(config, 'tensor_model_parallel_size', 1)
    etp = _config_value(config, 'expert_tensor_parallel_size') or tp
    return {'routed': etp, 'shared': tp, 'dense': tp}


def validate_glu_optimizer_layout(
    state_dict, args, *, loading_optimizer, checkpoint_config=None
):
    """Reject incompatible runtime optimizer rows before loading any tensor storage.

    Saved configuration describes the optimizer's runtime layout. Model weights
    are always contiguous and can be loaded with a different runtime layout or TP
    size when optimizer state is not restored.
    """
    if not loading_optimizer:
        return
    source_config = _source_config(state_dict, checkpoint_config)
    source_optimizer = _interleave_sizes(source_config)
    target = _interleave_sizes(args)
    source_parallel = _parallel_sizes(source_config)
    target_parallel = _parallel_sizes(args)
    for kind in target:
        if source_optimizer[kind] != target[kind] or (
            source_optimizer[kind] is not None and source_parallel[kind] != target_parallel[kind]
        ):
            raise ValueError(
                f'Cannot restore {kind} GLU optimizer state with a different interleave '
                'size or TP/ETP partitioning: FP32 master weights and optimizer moments '
                'use the saved runtime layout. Keep the saved configuration or use '
                '--finetune / --no-load-optim to initialize a new optimizer.'
            )


def _permute_glu_rows(tensor, size, axis, *, interleave):
    """Permute channels independently for each expert, before weight quantization."""
    if hasattr(tensor, 'placements'):
        raise NotImplementedError('GLU checkpoint conversion does not support DTensor weights.')
    # TE quantized Tensor subclasses must be unpacked before reshaping. Calling
    # torch.Tensor.dequantize() on an ordinary BF16 tensor would promote it to FP32.
    if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
        tensor = tensor.dequantize().to(dtype=tensor.dtype)
    shape = tensor.shape
    if shape[axis] % (2 * size):
        raise ValueError(
            f'FC1 shape {tuple(shape)} has an invalid GLU channel dimension for block size {size}'
        )
    blocks = shape[axis] // (2 * size)
    split_shape = (2, blocks, size) if interleave else (blocks, 2, size)
    tensor = tensor.reshape(*shape[:axis], *split_shape, *shape[axis + 1 :])
    return tensor.transpose(axis, axis + 1).contiguous().reshape(shape)


def _dense_fc1_rows(model):
    """Interleaved dense FC1 weights per model section: {section: {state-dict key: block size}}.

    Vision towers and other MLPs share the ``mlp.linear_fc1`` key names, so the modules, not the
    keys or the config, say which dense FC1 weights are interleaved. ``model`` is the list of
    unwrapped model chunks whose state dicts fill the ``model``/``model<i>`` sections.
    """
    sections = {}
    for index, chunk in enumerate(model or ()):
        rows = {}
        for name, module in chunk.named_modules():
            size_of = getattr(module, 'fc1_glu_interleave_size', None)
            size = size_of() if callable(size_of) else None
            if size is not None:
                rows[f'{name}.linear_fc1.weight' if name else 'linear_fc1.weight'] = size
        sections['model' if len(model) == 1 else f'model{index}'] = rows
    return sections


def _convert_model_rows(model_state_dict, sizes, *, interleave, dense_rows):
    def convert(value, key):
        if isinstance(value, dict):
            result = copy(value)
            for name, entry in value.items():
                result[name] = convert(entry, f'{key}.{name}' if key else name)
            return result
        if isinstance(value, list):
            return [convert(entry, key) for entry in value]
        if key in dense_rows:
            size, is_weight = dense_rows[key], True
        else:
            match = _FC1_KEY.search(key)
            if match is None:
                return value
            size = sizes['routed' if match[1] == 'experts' else 'shared']
            is_weight = match[2] == 'weight'
        if size is None:
            return value
        sharded = isinstance(value, (ShardedTensor, ShardedTensorFactory))
        tensor = value.data if sharded else value
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'Expected a tensor for GLU FC1 checkpoint entry {key}')
        if sharded and value.flattened_range is not None:
            raise NotImplementedError(
                'GLU model checkpoint conversion requires unflattened weights.'
            )
        # Indexed and dense weights are [2F, H]; a single grouped weight is [E, 2F, H].
        # Bias has the same channel axis but no final H dimension.
        axis = tensor.ndim - (2 if is_weight else 1)
        if axis not in (0, 1):
            raise ValueError(
                f'Unexpected GLU FC1 checkpoint shape for {key}: {tuple(tensor.shape)}'
            )
        tensor = _permute_glu_rows(tensor, size, axis, interleave=interleave)
        # Never mutate the model, its parameter aliases, or the optimizer's factory.
        return replace(value, data=tensor) if sharded else tensor

    return convert(model_state_dict, '')


def _convert_model_sections(state_dict, sizes, *, interleave, model):
    result = copy(state_dict)
    dense = _dense_fc1_rows(model)
    if any(size is not None for size in sizes.values()) or any(dense.values()):
        for key, value in state_dict.items():
            if key == 'model' or (key.startswith('model') and key[5:].isdigit()):
                result[key] = _convert_model_rows(
                    value, sizes, interleave=interleave, dense_rows=dense.get(key, {})
                )
    return result


@torch.no_grad()
def prepare_glu_checkpoint_for_save(state_dict, args, model=None):
    """Canonicalize model sections after optimizer state has been constructed.

    Keeping this outside generate_state_dict preserves Parameter identity while the
    optimizer matches model parameters to sharding metadata. A new factory is made
    for each converted model weight; optimizer factories retain their runtime data.
    ``model`` (unwrapped chunks) locates interleaved dense FC1 weights; without it, none are.
    """
    sizes = _interleave_sizes(args)
    result = _convert_model_sections(state_dict, sizes, interleave=False, model=model)
    if sizes['dense'] is not None:
        result[_DENSE_ROWS_KEY] = 'gate_up'
    return result


@torch.no_grad()
def prepare_glu_checkpoint_for_load(state_dict, args, model=None, checkpoint_config=None):
    """Interleave contiguous model entries before model and master-weight loading.

    Saved runtime settings apply only to the optimizer, never to model rows.
    Legacy interleaved model checkpoints must be canonicalized before loading.
    ``model`` (unwrapped chunks) locates interleaved dense FC1 weights; without it, none are.
    Older grouped dense checkpoints already hold this run's dense rows (validate_glu_dense_rows).
    """
    if _saved_dense_rows(state_dict, checkpoint_config) is not None:
        model = None
    return _convert_model_sections(
        state_dict, _interleave_sizes(args), interleave=True, model=model
    )


def validate_glu_dense_rows(state_dict, args, *, checkpoint_config=None):
    """Older grouped dense checkpoints store interleaved FC1 rows; load them only as they are."""
    saved = _saved_dense_rows(state_dict, checkpoint_config)
    if saved is not None and saved != _interleave_sizes(args)['dense']:
        raise ValueError(
            'This checkpoint stores its use_grouped_gemm_for_dense_mlp FC1 rows interleaved, '
            'as saved before Megatron-LM stored them as [gate; up]. Load it with the same '
            'use_grouped_gemm_for_dense_mlp, op fuser and tensor-parallel size-1 setup, then save '
            'it again to convert it.'
        )


def validate_glu_checkpoint_backend(args, *, ckpt_format, skip_load_to_model_and_opt=False):
    """Require the explicit load-state-dict path used for GLU layout conversion."""
    if not any(size is not None for size in _interleave_sizes(args).values()):
        return
    if ckpt_format not in ('torch', 'torch_dist') or skip_load_to_model_and_opt:
        raise NotImplementedError(
            'GLU checkpoint layout conversion requires torch or torch_dist checkpoints '
            'with explicit model loading; in-place FSDP checkpoint loading is not supported.'
        )
