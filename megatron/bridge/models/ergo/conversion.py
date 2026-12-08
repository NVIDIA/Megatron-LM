# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Read a rank's output rows directly from Ergo's serving checkpoint.

Dense projections use PyTorch layout. Shared experts and routers are transposed.
Routed BF16 experts are stored [expert, in, out]; their MXFP4 counterparts
are stored [expert, out, packed in] with one E8M0 exponent per 32 input values.
"""

from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import torch

from megatron.bridge.models.conversion.quantization_utils import dequantize_mxfp4_e2m1_packed
from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.utils.common import extract_expert_number_from_param


class ErgoWeightShapeError(ValueError):
    """A source weight cannot supply the declared model shape."""


@contextmanager
def _tensor_slice(state: Mapping, key: str):
    """Keep the safetensors mapping open while extracting only requested rows."""
    source = getattr(state, "source", None)
    if isinstance(source, SafeTensorsStateSource):
        from safetensors import safe_open

        filename = source.key_to_filename_map[key]
        path = source.path / filename
        if not path.is_file() and not Path(source.model_name_or_path).is_dir():
            path = source._download_file(filename)
        with safe_open(path, framework="pt", device="cpu") as shard:
            yield shard.get_slice((source.key_prefix or "") + key)
    else:
        yield state[key]


def _shape(tensor):
    return tuple(tensor.shape if isinstance(tensor, torch.Tensor) else tensor.get_shape())


def _verify_shape(key, source, expected):
    actual = _shape(source)
    if actual != expected:
        raise ErgoWeightShapeError(f"{key} has shape {actual}, expected {expected}")


def _row_tiles(offset, count, width):
    """Keep temporary storage independent of expert count and context size."""
    step = max(1, 1_048_576 // width)
    for start in range(0, count, step):
        end = min(start + step, count)
        yield slice(start, end), slice(offset + start, offset + end)


def _copy_packed_expert(target, offset, shape, key, expert, num_experts, source, scale):
    rows, width = shape
    if width % 32:
        raise ErgoWeightShapeError(f"MXFP4 input width must be divisible by 32 for {key}")
    geometry = _shape(source)
    if geometry not in ((num_experts, rows, width // 2), (num_experts, rows, width // 32, 16)):
        raise ErgoWeightShapeError(f"Invalid MXFP4 packed geometry for {key}: {geometry}")
    _verify_shape(key + "_scale", scale, (num_experts, rows, width // 32))
    for local_rows, src_rows in _row_tiles(offset, target.size(0), width):
        codes = source[expert, src_rows].reshape(-1, width // 2)
        exponents = scale[expert, src_rows]
        if codes.element_size() != 1 or exponents.element_size() != 1:
            raise ValueError(f"Expected packed bytes and E8M0 scales for {key}")
        target[local_rows].copy_(dequantize_mxfp4_e2m1_packed(codes, exponents.view(torch.uint8)))


def _copy_qkv(target, offset, source, config):
    """Map contiguous raw Q, K, V heads to interleaved MCore query groups."""
    head_size = config.kv_channels
    q_size = config.num_attention_heads * head_size
    kv_size = config.num_query_groups * head_size
    group_q = q_size // config.num_query_groups
    group_width = group_q + 2 * head_size
    pos = offset
    limit = offset + target.size(0)
    while pos < limit:
        group, within_group = divmod(pos, group_width)
        if within_group < group_q:
            src = group * group_q + within_group
            count = group_q - within_group
        else:
            kv, within_head = divmod(within_group - group_q, head_size)
            src = q_size + kv * kv_size + group * head_size + within_head
            count = head_size - within_head
        count = min(count, limit - pos)
        target[pos - offset : pos - offset + count].copy_(source[src : src + count])
        pos += count


def copy_ergo_rows(target, offset, shape, hf_key, global_name, config, state):
    """Copy an uneven MFSDPv2 shard or ordinary parameter from the raw serving layout."""
    if target.device.type == "meta":
        raise ValueError("Load Ergo weights after MFSDPv2 wrapping when initializing on meta.")
    if tuple(target.shape[1:]) != tuple(shape[1:]) or offset + target.size(0) > shape[0]:
        raise ValueError(
            f"Invalid local shard of {global_name}: offset={offset}, shape={target.shape}"
        )

    expert = (
        extract_expert_number_from_param(global_name) if ".mlp.experts." in global_name else None
    )
    num_experts = config.num_moe_experts
    with _tensor_slice(state, hf_key) as source:
        if expert is not None and hf_key + "_scale" in state:
            with _tensor_slice(state, hf_key + "_scale") as scale:
                _copy_packed_expert(
                    target, offset, shape, hf_key, expert, num_experts, source, scale
                )
            return
        transposed = (expert is not None and len(shape) == 2) or hf_key.endswith(
            (".shared_up_proj", ".shared_down_proj", ".gate_kernel")
        )
        source_shape = tuple(reversed(shape)) if transposed else tuple(shape)
        if expert is not None:
            source_shape = (num_experts, *source_shape)
        _verify_shape(hf_key, source, source_shape)
        if hf_key.endswith(".attention.wqkv.weight"):
            _copy_qkv(target, offset, source, config)
            return

        width = shape[1] if len(shape) == 2 else 1
        for local_rows, src_rows in _row_tiles(offset, target.size(0), width):
            index = (slice(None), src_rows) if transposed else (src_rows,)
            if expert is not None:
                index = (expert, *index)
            tile = source[index]
            target[local_rows].copy_(tile.T if transposed else tile)


def validate_source_keys(tasks, keys, *, mxfp4):
    """Require every released model tensor, including each MXFP4 exponent tensor."""
    actual = set(keys)
    required = {task.mapping.hf_param for task in tasks}
    if mxfp4:
        required.update(
            key + "_scale"
            for key in tuple(required)
            if key.endswith((".feed_forward.up_proj", ".feed_forward.down_proj"))
        )
    missing = sorted(required - actual)
    unexpected = sorted(actual - required)
    if missing or unexpected:
        raise ValueError(
            f"Incomplete Ergo checkpoint mapping: missing={missing}, unexpected={unexpected}"
        )
    return len(required)
