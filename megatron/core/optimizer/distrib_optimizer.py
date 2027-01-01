# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Megatron distributed optimizer."""

import functools
import gc
import itertools
import logging
import re
from collections import ChainMap, defaultdict
from dataclasses import replace
from logging import getLogger
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional

from megatron.core.fusions.fused_float_upcast import upcast_storage_range_to_fp32
from megatron.core.utils import get_model_config, log_single_rank

from ..dist_checkpointing.optimizer import KEEP_VARS_HINT

HAVE_APEX_OR_TE = True
USING_TE_OPTIMIZER = False
USING_APEX_OPTIMIZER = False
try:
    from transformer_engine.pytorch.optimizers import FusedAdam as Adam

    USING_TE_OPTIMIZER = True
except ImportError:
    try:
        from apex.optimizers import FusedAdam as Adam

        USING_APEX_OPTIMIZER = True
    except ImportError:
        from torch.optim import Adam as Adam

        HAVE_APEX_OR_TE = False

from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer

from .. import tensor_parallel
from ..config_logger import has_config_logger_enabled, log_config_to_disk
from ..dist_checkpointing import ShardedTensor
from ..dist_checkpointing.dict_utils import nested_values
from ..dist_checkpointing.mapping import (
    LocalNonpersistentObject,
    ShardedObject,
    ShardedStateDict,
    ShardedTensorFactory,
    get_checkpoint_parameter_id,
)
from ..dist_checkpointing.utils import extract_sharded_tensors_and_factories
from ..distributed.param_and_grad_buffer import (
    _ParamAndGradBuffer,
    group_params_for_buffers,
    partition_buckets,
)
from ..fp4_utils import is_grouped_nvfp4tensor, is_nvfp4tensor, quantize_nvfp4_param_shard
from ..fp8_utils import (
    dequantize_fp8_tensor,
    get_grouped_quantized_members,
    is_float8tensor,
    is_grouped_tensor_with_quantized_storage,
    is_mxfp8tensor,
    quantize_param_shard,
)
from ..full_cuda_graph import FullIterationGradCopy
from ..transformer.fsdp_dtensor_checkpoint import (
    get_model_ep_rank_and_size,
    get_pp_global_layer_prefixes,
    handle_experts_in_state_dict,
    rename_pp_layer_keys,
)
from ..transformer.module import MegatronModule
from . import rounding
from .grad_scaler import MegatronGradScaler
from .optimizer import (
    MixedPrecisionOptimizer,
    _missing_param_group_message,
    _zero_grad_group_helper,
    copy_optimizer_param_metadata,
    find_saved_param_group,
    get_param_group_identifier_tuple,
)
from .optimizer_config import OptimizerConfig
from .param_layout import FullParamLayout, PerBufferParamLayout, pad_bucket_end, pad_param_start
from .param_norm_constraints import (
    ParamNormCheck,
    ParamNormPlan,
    _collect_param_norm_constraints,
    get_param_norm_recipe,
)

logger = getLogger(__name__)

_FQN_SAFE_DTYPE_KEY_VERSION = 3.1

# Pre-3.1 optimizer FQNs spell the buffer dtype as the `(param_dtype, grad_dtype)` tuple, e.g.
# `...gbuf_idx_0.dtype_(torch.uint8, torch.bfloat16).bucket_idx_0.exp_avg`.
_LEGACY_DTYPE_FQN_PATTERN = re.compile(r'\.dtype_\((torch\.\w+), (torch\.\w+)\)\.')


def _get_dtype_key(param_dtype):
    """Return the checkpoint-safe key of a parameter buffer with the given storage dtype.

    dp_reshardable checkpoints spell it as `dtype_{key}` in every optimizer FQN, e.g.
    `optimizer.distributed.dp_group_idx_0.gbuf_idx_0.dtype_param_torch:uint8.bucket_idx_0.exp_avg`.
    The key deliberately excludes the gradient dtype: the distributed optimizer state (main
    params and moments) does not depend on it, and encoding it would tie a checkpoint to the
    main-grad dtype of the run that saved it (e.g. bf16 vs fp32 main grads).
    """
    return f'param_{param_dtype}'.replace('.', ':')


def get_legacy_grad_dtypes(sharded_keys) -> Dict[str, str]:
    """Recover the grad dtype spelled in pre-3.1 optimizer FQNs, per param dtype.

    Loading a pre-3.1 checkpoint requires reproducing its `(param_dtype, grad_dtype)` FQNs, but
    only the checkpoint knows which grad dtype the saving run used. This scans the checkpoint's
    ShardedTensor keys (e.g. `dist_checkpointing.load_tensors_metadata(ckpt_dir).keys()`) and
    maps `str(param_dtype)` to `str(grad_dtype)`. Param dtypes found with more than one grad
    dtype are omitted; the loader then falls back to its own grad dtype.
    """
    grad_dtypes = defaultdict(set)
    for key in sharded_keys:
        for param_dtype, grad_dtype in _LEGACY_DTYPE_FQN_PATTERN.findall(key):
            grad_dtypes[param_dtype].add(grad_dtype)
    return {
        param_dtype: next(iter(found))
        for param_dtype, found in grad_dtypes.items()
        if len(found) == 1
    }


def _check_reuse_grad_buf_config(ddp_config, config) -> None:
    """Reject a DDP config that reuses the grad buffer for the MXFP8 param all-gather while the
    optimizer config does not.

    With that mismatch the optimizer never stages its main params into the grad buffer, and the
    param all-gather quantizes whatever the grad buffer holds.
    """
    if ddp_config.use_megatron_fsdp:
        return
    if (
        ddp_config.reuse_grad_buf_for_mxfp8_param_ag
        and not config.reuse_grad_buf_for_mxfp8_param_ag
    ):
        raise ValueError(
            "DistributedDataParallelConfig.reuse_grad_buf_for_mxfp8_param_ag is set but "
            "OptimizerConfig.reuse_grad_buf_for_mxfp8_param_ag is not; set both."
        )


def _is_trailing_padding_only_shard(
    data_parallel_rank: int, gbuf_local_numel: int, gbuf_world_numel_unpadded: int
) -> bool:
    """Whether a DP-local bucket shard starts after the checkpointed buffer payload."""
    return data_parallel_rank * gbuf_local_numel >= gbuf_world_numel_unpadded


# Elements that the helpers below take at a time, so that their int32 temporaries stay small
# next to the shard of a large param, such as an embedding shard of a billion elements.
_REMAINDER_CHUNK_NUMEL = 1 << 22


def _chunks(numel: int):
    """The slices of `[0, numel)` that the remainder helpers take at a time."""
    return (
        slice(start, min(start + _REMAINDER_CHUNK_NUMEL, numel))
        for start in range(0, numel, _REMAINDER_CHUNK_NUMEL)
    )


def join_param_remainder(
    param: torch.Tensor, remainder: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """The fp32 main weight that Transformer Engine's FusedAdam keeps, under
    `store_param_remainders`, as a bf16 param and an int16 remainder. It is joined a chunk at a
    time on the device of `remainder`, into `out` where given, a contiguous fp32 tensor of their
    size on any device, else into a new tensor there.

    The remainder is the low 16 bits of the fp32 bits. The bf16 param is the high 16 bits, their
    magnitude rounded up when the low half is 0x8000 or more, which is when the int16 remainder is
    negative.
    """
    device = remainder.device
    if out is None:
        out = torch.empty(remainder.shape, dtype=torch.float32, device=device)
    flat_out, flat_param = out.view(-1), param.reshape(-1).view(torch.int16)
    flat_remainder = remainder.reshape(-1)
    for chunk in _chunks(flat_out.numel()):
        part_remainder = flat_remainder[chunk]
        part = flat_param[chunk].to(device=device, dtype=torch.int32)
        part -= part_remainder.lt(0).to(torch.int32)
        part <<= 16
        part |= part_remainder.to(torch.int32).bitwise_and_(0xFFFF)
        flat_out[chunk].copy_(part.view(torch.float32))
    return out


def split_main_param(main: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The bf16 param and the int16 remainder that FusedAdam keeps, under
    `store_param_remainders`, for the fp32 main weight `main`: the inverse of
    `join_param_remainder`, bit for bit."""
    high = torch.empty(main.shape, dtype=torch.int16, device=main.device)
    low = torch.empty_like(high)
    bits, flat_high, flat_low = main.reshape(-1).view(torch.int32), high.view(-1), low.view(-1)
    for chunk in _chunks(bits.numel()):
        part_low = bits[chunk] << 16
        part_low >>= 16
        part_high = bits[chunk] >> 16
        part_high += part_low.lt(0).to(torch.int32)
        flat_high[chunk] = part_high
        flat_low[chunk] = part_low
    return high.view(torch.bfloat16), low


def _bf16_steps(param: torch.Tensor) -> torch.Tensor:
    """The bf16 values of `param` as signed int32 counts of units in the last place from zero:
    -0 and +0 are both 0, and neighbouring values differ by one, also across zero."""
    bits = param.view(torch.int16).to(torch.int32)
    return torch.where(bits.lt(0), bits.bitwise_and(0x7FFF).neg(), bits)


def _are_int16_integers(main: torch.Tensor) -> torch.Tensor:
    """Whether the fp32 tensor `main` is all integers in the int16 range, as int16 remainders cast
    to fp32 are, as a bool tensor on the device of `main`."""
    return (main.eq(main.trunc()) & main.ge(-32768) & main.le(32767)).all()


def _remainders_in(main: torch.Tensor) -> torch.Tensor:
    """The int16 remainders that the fp32 tensor `main` holds where it is integers in the int16
    range. Other values are clamped into that range, for a `torch.where` that discards them."""
    return main.clamp(-32768, 32767).to(torch.int16)


def holds_param_remainders(mains_and_params: Iterable[Tuple[torch.Tensor, torch.Tensor]]) -> bool:
    """Whether fp32 tensors loaded together as the main weights of bf16 params, given as pairs of
    such a tensor and its param (or a shard of it), hold the int16 remainders of
    `store_param_remainders` cast to fp32 instead: all of them integers in the int16 range, some
    of which are not a main weight of their param. A load reads its states this way where its
    checkpoint does not record how it holds the master copies (`param_state_param_remainders`).

    Remainders are integers wherever they are saved, and main weights are not, but where a param
    keeps integer values, as an untouched norm weight or bias does: one state that is not all
    integers shows main weights for all of them. A param that FusedAdam steps is its main weight
    rounded to nearest even, or, under `store_param_remainders`, rounded away from zero on a tie
    (`split_main_param`), so a main weight and its param differ by at most one unit in the last
    place; non-finite params are not compared. Integer states within one unit in the last place of
    their params, as main weights of integer values loaded over the model weights they were saved
    with, are main weights; joined with the params, they would give the params.

    Each pair is read once, a chunk at a time on the device of its param, so the pairs can come
    from a generator, and the result is read back once per device, after the last pair.
    """
    integers, differs = {}, {}
    for main, param in mains_and_params:
        device = param.device
        if device not in integers:
            integers[device] = torch.ones((), dtype=torch.bool, device=device)
            differs[device] = torch.zeros((), dtype=torch.bool, device=device)
        flat_main, flat_param = main.reshape(-1), param.reshape(-1)
        for chunk in _chunks(flat_main.numel()):
            part, part_param = flat_main[chunk].to(device), flat_param[chunk]
            integers[device] &= _are_int16_integers(part)
            distance = _bf16_steps(split_main_param(part)[0]) - _bf16_steps(part_param)
            differs[device] |= (distance.abs().gt(1) & torch.isfinite(part_param)).any()
    return all(bool(flag) for flag in integers.values()) and any(
        bool(flag) for flag in differs.values()
    )


class _MainParamLoad:
    """A load of main params in progress (`_main_param_load`): whether its format holds the
    "param" states of bf16 params as fp32 main weights whatever the optimizer keeps
    (`fp32_param_states`), which a load into an optimizer that keeps remainders splits into
    params; what the checkpoint records those states hold (`param_remainders`: True for int16
    remainders, False for fp32 main weights, None where it records nothing), which the loader
    sets; what the states being set hold (`holds_remainders`); and whether this rank found
    remainders that nothing recorded."""

    def __init__(self, fp32_param_states: bool):
        self.fp32_param_states = fp32_param_states
        self.param_remainders: Optional[bool] = None
        self.holds_remainders = False
        self.found = False


def _main_param_load(*, fp32_param_states: bool):
    """Run the decorated loader method as one load of main params (`_MainParamLoad`) of a format
    that holds the "param" states of bf16 params as fp32 main weights whatever the optimizer keeps
    (`fp32_param_states`), as the formats that gather them into fp32 buffers do, or in the dtype
    the optimizer keeps them in. The optimizer holds the load as `_load_in_progress` only while
    the loader runs, also when it raises, so nothing of a load reaches the next one, and states set
    outside a load are set as given."""

    def decorate(loader):
        @functools.wraps(loader)
        def load(self, *args, **kwargs):
            self._load_in_progress = _MainParamLoad(fp32_param_states)
            try:
                result = loader(self, *args, **kwargs)
                self._finish_main_param_load()
                return result
            finally:
                self._load_in_progress = None

        return load

    return decorate


class Range:
    """
    A range represents a start and end points for indexing a shard
    from a full tensor.

    Args:
        start (int): Start index.
        end (int): End index.
    """

    def __init__(self, start: int, end: int):
        self.start = start
        self.end = end
        self.size = end - start

    def normalize(self, start: int = 0):
        """Shift start/end indexes to start at new start index.

        Both start and end indexes will be shifted by [new start] - [old start].

        Args:
            start (int): New start index.
        """
        return Range(start, start + self.size)

    def __str__(self):
        return "%d,%d [%d]" % (self.start, self.end, self.size)

    def __repr__(self):
        return str(self)

    def __len__(self):
        return self.end - self.start


class DistributedOptimizer(MixedPrecisionOptimizer):
    """Optimizer that shards state across data-parallel ranks.

    This class reduces memory usage by distributing optimizer states (like
    momentum and variance buffers) across GPUs in the data-parallel group.

    Attributes:
        model_chunks (List[MegatronModule]): Model segments being optimized.
        per_model_buffers (Dict): Buffers managing contiguous params/grads.
        data_parallel_group (ProcessGroup): Group for sharding and all-gathers.
    """

    # enumerates fully reshardable optimizer formats (as opposed to formats
    # which depend on the internal optimizer buffers structure)
    checkpoint_fully_reshardable_formats: set[str] = {
        'fully_reshardable',
        'fully_sharded_model_space',
        'fsdp_dtensor',
    }

    # The load of main params in progress (`_main_param_load`), None outside a load, also for an
    # optimizer built without __init__.
    _load_in_progress = None

    def _back_compat_normalize_loaded_dtype_keys(
        self,
        state_dict: Optional[dict],
        checkpoint_version: Optional[float],
        legacy_grad_dtypes: Optional[Dict[str, str]] = None,
    ) -> None:
        """Adapt optimizer state generated before version 3.1 for loading.

        Args:
            state_dict: loading template (ShardedTensors) or loaded state, normalized in place.
            checkpoint_version: version stored in the checkpoint; nothing is done for >= 3.1.
            legacy_grad_dtypes: `str(param_dtype) -> str(grad_dtype)` as spelled in the
                checkpoint's FQNs (see `get_legacy_grad_dtypes`). Without it the current run's
                grad dtype is assumed, which only matches checkpoints saved with the same
                main-grad dtype.
        """
        if (
            state_dict is None
            or checkpoint_version is None
            or checkpoint_version >= _FQN_SAFE_DTYPE_KEY_VERSION
        ):
            return

        legacy_grad_dtypes = legacy_grad_dtypes or {}
        dtype_fqn_replacements = {}
        for buffer in self.buffers:
            grad_dtype = legacy_grad_dtypes.get(str(buffer.param_dtype), str(buffer.grad_dtype))
            dtype_fqn_replacements[f'.dtype_{_get_dtype_key(buffer.param_dtype)}.'] = (
                f'.dtype_({buffer.param_dtype}, {grad_dtype}).'
            )
        for value in nested_values(state_dict):
            if not isinstance(value, ShardedTensor):
                continue
            for current_dtype_fqn, legacy_dtype_fqn in dtype_fqn_replacements.items():
                if current_dtype_fqn in value.key:
                    value.key = value.key.replace(current_dtype_fqn, legacy_dtype_fqn, 1)
                    break

        def normalize_dtype_keys(dtype_state):
            if not isinstance(dtype_state, dict):
                return
            for dtype in list(dtype_state):
                if not isinstance(dtype, tuple):
                    continue
                assert len(dtype) == 2, dtype
                dtype_state[_get_dtype_key(dtype[0])] = dtype_state.pop(dtype)

        for gbuf_idx, dtype_state in state_dict.items():
            if isinstance(gbuf_idx, int):
                normalize_dtype_keys(dtype_state)

        for per_bucket_key in ('per_bucket_numel', 'per_bucket_numel_unpadded'):
            per_bucket_values = state_dict.get(per_bucket_key)
            if not isinstance(per_bucket_values, list):
                continue
            for dtype_state in per_bucket_values:
                normalize_dtype_keys(dtype_state)

    @classmethod
    def _build_model_gbuf_param_range_map(
        cls,
        param_world_index_map: Dict[torch.nn.Parameter, Tuple],
        gbuf_world_range: Range,
        bucket_offset: int,
    ):
        """Build mapping from param reference to grad buffer shard ranges.

        This method builds a mapping from parameter references to grad
        buffer shard ranges, specific to each data-parallel (DP) rank's
        set of 'owned' parameters. Each grad buffer (padded to be an even
        multiple of DP-world-size) is conceptually divided into DP-world-size
        contiguous regions, where each DP rank 'owns' a contiguous region.
        Ownership in this sense means DP rank is responsible for reducing
        the relevant subset of grads, and updating the relevant subset of
        params.

        This conceptual partitioning of the grad buffer does NOT respect
        parameter boundaries, and as such it is assumed that each created
        range references a shard (or subset) of the full parameter. It is
        easiest to think of each DP rank as operating (i.e., reducing,
        gathering) purely on views into the grad buffer, for all model-to-
        main & main-to-model operations.

        This method creates four ranges:
          - gbuf_world: The param's range within the entire grad buffer (world index).
          - gbuf_world_in_bucket: The param's range within the relevant grad bucket's buffer.
          - gbuf_local: The param's range within the DP rank's local view of the grad buffer.
          - param: The param's range within itself (i.e., its shard).

        Args:
            param_world_index_map (Dict): Mapping from parameter to its world indexes.
            gbuf_world_range (Range): The range of the grad buffer owned by this rank.
            bucket_offset (int): The offset of the current bucket within the grad buffer.
        """

        # Param range map.
        param_range_map = {}
        for param, param_world_indexes in param_world_index_map.items():

            # Param range.
            param_world_start, param_world_end, _ = param_world_indexes
            param_local_start = max(0, param_world_start - gbuf_world_range.start)
            param_local_end = min(gbuf_world_range.size, param_world_end - gbuf_world_range.start)

            # Add param, if within local gbuf range.
            if param_local_end > param_local_start:
                param_local_range = Range(param_local_start, param_local_end)
                param_world_range = param_local_range.normalize(
                    param_local_start + gbuf_world_range.start
                )
                param_world_range_in_bucket = Range(
                    param_world_range.start - bucket_offset, param_world_range.end - bucket_offset
                )
                sub_param_start = max(0, gbuf_world_range.start - param_world_start)
                sub_param_range = param_local_range.normalize(sub_param_start)
                param_range_map[param] = {
                    "gbuf_world": param_world_range,
                    "gbuf_world_in_bucket": param_world_range_in_bucket,
                    "gbuf_local": param_local_range,
                    "param": sub_param_range,
                }

        return param_range_map

    @classmethod
    def _build_model_gbuf_range(cls, param_and_grad_buffer: _ParamAndGradBuffer, bucket_index: int):
        """
        Build mapping between params and their grad buffers.

        This method does the initial setup for the method above. This setup
        includes determining this data-parallel (DP) rank's shard range into
        the param_and_grad_buffer. The range comes from
        _ParamAndGradBucket.get_shard_range, which also gives the local views
        for the reduce-scatter and all-gather.
        """

        data_parallel_rank = param_and_grad_buffer.data_parallel_group.rank()
        data_parallel_world_size = param_and_grad_buffer.data_parallel_group.size()

        # The layout records how many shards it was built for. That count has to match the group
        # the reduce-scatter and all-gather run over, which is the intra-instance group when
        # there are several optimizer instances. If the layout was sized by a larger group, the
        # trailing shards of every bucket belong to no rank: those params are never updated and
        # drop out of grad-norm, num-zeros and params-norm, which sum over owned shards only.
        num_optimizer_shards = param_and_grad_buffer.num_optimizer_shards
        assert num_optimizer_shards is None or num_optimizer_shards == data_parallel_world_size, (
            f"Parameter layout was built for {num_optimizer_shards} optimizer shards but the "
            f"buffer's data-parallel group has {data_parallel_world_size} ranks. Size the layout "
            f"by the group the optimizer shards over."
        )

        # Local DP rank's shard of this bucket; the reduce-scatter and all-gather use the same one.
        bucket = param_and_grad_buffer.buckets[bucket_index]
        gbuf_world_start, gbuf_world_end = bucket.get_shard_range(
            data_parallel_rank, data_parallel_world_size
        )
        # Add bucket's offset in grad buffer.
        gbuf_world_range = Range(gbuf_world_start + bucket.offset, gbuf_world_end + bucket.offset)

        # Get each param's ranges.
        param_range_map = cls._build_model_gbuf_param_range_map(
            param_and_grad_buffer.param_index_map, gbuf_world_range, bucket.offset
        )

        # Group into dict.
        data = {"param_map": param_range_map}

        return data

    @classmethod
    def _build_gbuf_range_map(cls, param_and_grad_buffer: _ParamAndGradBuffer):
        """Builds a map between parameters and their ranges in the grad buffer.

        These mappings are partitioned according to data type. This method
        iterates through all buckets of a grad buffer to construct param
        ranges that this rank "owns" (the dp_rank'th shard of each bucket,
        where each shard is 1/dp_world_size of the bucket).

        Args:
            param_and_grad_buffer (_ParamAndGradBuffer): The buffer to map.

        Returns:
            Dict: Mapping of parameter dtypes to bucket ranges.
        """
        return {
            _get_dtype_key(param_and_grad_buffer.param_dtype): [
                cls._build_model_gbuf_range(param_and_grad_buffer, bucket_index)
                for bucket_index in range(len(param_and_grad_buffer.buckets))
            ]
        }

    @classmethod
    def _build_model_param_gbuf_map(
        cls, gbuf_ranges: List[Dict]
    ) -> Dict[torch.nn.Parameter, Tuple]:
        """
        Create a reverse of the gbuf_ranges, for referencing in opposite direction.
        """
        param_gbuf_map = {}
        for gbuf_index, gbuf_range_map in enumerate(gbuf_ranges):
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_map.items():
                for bucket_index, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    for param, _ in gbuf_range_map["param_map"].items():
                        assert param not in param_gbuf_map, (
                            "Param should not be in param_gbuf_map; each param only belongs "
                            "to a single bucket."
                        )
                        param_gbuf_map[param] = (gbuf_index, dtype, bucket_index)
        return param_gbuf_map

    @classmethod
    def _build_optimizer_group_ranges(cls, param_groups: List[Dict], gbuf_ranges: List[Dict]):
        """
        Create optimizer groups.

        Given the set of parameter shard ranges that are owned by the current
        data-parallel (DP) rank, gather the set of parameters that will be
        used (in the method below) to create the current DP's optimizer
        groups.
        """

        # Param group map.
        # World param group map.
        # - Store a mapping of <model_parameter:group_index> for all parameters
        #   across all DP ranks. This is necessary because it is our first
        #   cross reference between the DDP mappings and the optimizer group
        #   parameters. This mapping only for use in the next step of building
        #   the local mapping over this DP rank's parameters.
        world_param_group_map = {}
        for group_index, group in enumerate(param_groups):
            for param in group["params"]:
                assert param.requires_grad
                world_param_group_map[param] = group_index

        # Optimizer group ranges & param-group mapping.
        # - Build a mapping from groups to their contained parameters, and also
        #   from parameters to their containing group index and order within
        #   the group. The group index and order are particularly important for
        #   saving and loading checkpoints.
        local_param_group_map = {}
        group_ranges = [{"params": []} for _ in param_groups]
        for gbuf_range_map in gbuf_ranges:
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_map.items():
                for gbuf_range_map in gbuf_range_map_for_all_buckets:
                    for param in gbuf_range_map["param_map"]:
                        group_index = world_param_group_map[param]
                        group_range = group_ranges[group_index]
                        group_range["params"].append(param)

        # Finalize group ranges and checkpoint indices.
        for group_index, group_range in enumerate(group_ranges):
            # Optimizer parameter groups put shards of FP32 model parameters before
            # those derived from FP16/BF16 model parameters. Checkpoint lookups use this order,
            # even when gradient buffers encountered the low-precision dtype first.
            # Keep this partition in sync with both orig_group["params"] branches
            # in _build_model_and_main_param_groups.
            main_param_order = [
                param for param in group_range["params"] if param.dtype == torch.float32
            ] + [param for param in group_range["params"] if param.dtype != torch.float32]
            for group_order, param in enumerate(main_param_order):
                local_param_group_map[param] = (group_index, group_order)
            group_range["orig_group"] = param_groups[group_index]
            group_range["orig_group_idx"] = param_groups[group_index]

        return local_param_group_map, group_ranges

    @classmethod
    def _build_model_and_main_param_groups(
        cls,
        gbuf_ranges: List[Dict],
        param_gbuf_map: Dict[torch.nn.Parameter, Tuple],
        opt_group_ranges: List,
        config: OptimizerConfig,
    ):
        """
        Create main parameter groups needed for the optimizer step.

        These groups encompass both: 1) groups used by this class, for
        reducing/gather, and 2) groups used by the inner optimizer for the
        parameter update. Given that the conceptual grad buffer partitioning
        (created in earlier method) doesn't respect parameter boundaries,
        the optimizer operates on shards of the model parameters, rather than
        the full parameters.
        """

        # Parameter groups:
        #   model_float16_groups: original float16 parameters
        #   model_fp32_groups: original fp32 parameters
        #   shard_float16_groups: shards of original float16 parameters
        #   shard_fp32_groups: shards of original fp32 parameters
        #   shard_fp32_from_float16_groups: fp32 copy of float16 parameters
        model_float16_groups = []
        model_fp32_groups = []
        shard_float16_groups = []
        shard_fp32_groups = []
        shard_fp32_from_float16_groups = []

        # Allocate (or slice) each group's param shard.
        for group_range in opt_group_ranges:

            # Params of this group.
            model_float16_params_this_group = []
            model_fp32_params_this_group = []
            shard_float16_params_this_group = []
            shard_fp32_params_this_group = []
            shard_fp32_from_float16_params_this_group = []
            model_float16_groups.append(model_float16_params_this_group)
            model_fp32_groups.append(model_fp32_params_this_group)
            shard_float16_groups.append(shard_float16_params_this_group)
            shard_fp32_groups.append(shard_fp32_params_this_group)
            shard_fp32_from_float16_groups.append(shard_fp32_from_float16_params_this_group)

            for model_param in group_range["params"]:

                assert model_param.requires_grad

                gbuf_index, dtype, bucket_index = param_gbuf_map[model_param]
                gbuf_range = gbuf_ranges[gbuf_index][dtype][bucket_index]
                param_range = gbuf_range["param_map"][model_param]["param"]

                # fp16, bf16 params.
                if model_param.type() in ['torch.cuda.HalfTensor', 'torch.cuda.BFloat16Tensor']:

                    # Generate sharded model param.
                    if cls._quantized_param_lacks_flat_view(model_param, config.fp8_recipe):
                        # MXFP8Tensor, BlockwiseQTensor, grouped quantized tensors, and NVFP4Tensor
                        # don't support view(-1): it would dequantize the whole tensor.
                        shard_model_param = None
                    else:
                        shard_model_param = model_param.detach().view(-1)[
                            param_range.start : param_range.end
                        ]
                        tensor_parallel.copy_tensor_model_parallel_attributes(
                            shard_model_param, model_param
                        )
                        tensor_parallel.copy_gtp_attributes(shard_model_param, model_param)
                        copy_optimizer_param_metadata(shard_model_param, model_param)
                        shard_model_param.gtp_pad_zeros = tensor_parallel.gtp_local_pad_zero_count(
                            model_param, param_range.start, param_range.end
                        )

                    # Generate main param.
                    if not config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                        # If we use FP8 params to initialize FP32 main params (compared to using the
                        # bf16/fp16 params to initialize the main params), there will be a loss of
                        # precision at the beginning of training (this problem will not occur if the
                        # training is long enough or if the main params are loaded from a
                        # checkpoint).
                        if is_nvfp4tensor(model_param) or cls._is_distopt_quantized_param(
                            model_param
                        ):
                            if hasattr(model_param, 'get_high_precision_init_val'):
                                shard_main_param = (
                                    model_param.get_high_precision_init_val()
                                    .view(-1)[param_range.start : param_range.end]
                                    .clone()
                                    .to(model_param.device)
                                    .float()
                                )
                                model_param.clear_high_precision_init_val()
                            else:
                                shard_main_param = model_param.float().view(-1)[
                                    param_range.start : param_range.end
                                ]
                        else:
                            shard_main_param = shard_model_param.clone().float()

                        tensor_parallel.copy_tensor_model_parallel_attributes(
                            shard_main_param, model_param
                        )
                        tensor_parallel.copy_gtp_attributes(shard_main_param, model_param)
                        copy_optimizer_param_metadata(shard_main_param, model_param)
                        shard_main_param.gtp_pad_zeros = tensor_parallel.gtp_local_pad_zero_count(
                            model_param, param_range.start, param_range.end
                        )
                    else:
                        # When using precision-aware optimizer, main params are held by FusedAdam.
                        shard_main_param = None

                    # Store handle to main_param.
                    model_param.main_param = shard_main_param
                    model_param.main_param_sharded = True

                    # Add to group.
                    model_float16_params_this_group.append(model_param)
                    shard_float16_params_this_group.append(shard_model_param)
                    shard_fp32_from_float16_params_this_group.append(shard_main_param)

                # fp32 params.
                elif model_param.type() == 'torch.cuda.FloatTensor':
                    shard_model_param = model_param.detach().view(-1)[
                        param_range.start : param_range.end
                    ]
                    model_fp32_params_this_group.append(model_param)
                    shard_fp32_params_this_group.append(shard_model_param)
                    tensor_parallel.copy_tensor_model_parallel_attributes(
                        shard_model_param, model_param
                    )
                    tensor_parallel.copy_gtp_attributes(shard_model_param, model_param)
                    copy_optimizer_param_metadata(shard_model_param, model_param)
                    shard_model_param.gtp_pad_zeros = tensor_parallel.gtp_local_pad_zero_count(
                        model_param, param_range.start, param_range.end
                    )

                else:
                    raise TypeError(
                        'Wrapped parameters must be one of '
                        'torch.cuda.FloatTensor,  '
                        'torch.cuda.HalfTensor, or '
                        'torch.cuda.BFloat16Tensor. '
                        'Received {}'.format(model_param.type())
                    )

            # Update optimizer's params.
            # _build_optimizer_group_ranges assigns checkpoint indices in this order.
            if not config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                group_range["orig_group"]["params"] = [
                    *shard_fp32_params_this_group,
                    *shard_fp32_from_float16_params_this_group,
                ]
            else:
                group_range["orig_group"]["params"] = [
                    *shard_fp32_params_this_group,
                    *shard_float16_params_this_group,
                ]

        return (
            model_float16_groups,
            model_fp32_groups,
            shard_float16_groups,
            shard_fp32_groups,
            shard_fp32_from_float16_groups,
        )

    @staticmethod
    def _compute_per_buffer_param_layout(
        params: List[torch.nn.Parameter],
        bucket_size: Optional[int],
        data_parallel_world_size: int,
        ddp_config,
        param_indices: Optional[List[int]] = None,
    ) -> 'PerBufferParamLayout':
        """Compute how parameters should be laid out in the contiguous buffer.

        Iterates params in reverse order (backprop order), applies 64-byte param
        alignment, bucket-end padding for DP divisibility, and shared-embedding
        bucket splitting.

        Args:
            params: List of parameters to lay out.
            bucket_size: Approximate number of elements per bucket, or None for single bucket.
            data_parallel_world_size: Size of the data-parallel group.
            ddp_config: DistributedDataParallel config object.
            param_indices: Optional indices for each param among same-dtype params.

        Returns:
            PerBufferParamLayout with the computed mapping.
        """

        def _does_param_require_new_bucket(param):
            return getattr(param, "shared_embedding", False)

        param_index_map = {}
        bucket_indices = []
        per_bucket_numel_unpadded = []

        param_start_index = 0
        bucket_start_index = 0
        bucket_params = set()
        bucket_id = 0

        def _finalize_bucket(param_end_index, bucket_start_index, bucket_id):
            per_bucket_numel_unpadded.append(param_end_index - bucket_start_index)
            bucket_end_index = pad_bucket_end(
                param_end_index,
                data_parallel_world_size,
                ddp_config.pad_buckets_for_high_nccl_busbw,
            )
            bucket_indices.append((bucket_start_index, bucket_end_index))
            return bucket_end_index, bucket_id + 1

        for param in params[::-1]:
            param_start_index = pad_param_start(param_start_index)

            # Split shared embedding params into separate bucket.
            if _does_param_require_new_bucket(param) and len(bucket_params) > 0:
                bucket_start_index, bucket_id = _finalize_bucket(
                    param_start_index, bucket_start_index, bucket_id
                )
                bucket_params = set()
                param_start_index = bucket_start_index

            param_numel = param.data.nelement()
            param_end_index = param_start_index + param_numel
            param_index_map[param] = (param_start_index, param_end_index, bucket_id)
            bucket_params.add(param)

            if (
                bucket_size is not None and (param_end_index - bucket_start_index) >= bucket_size
            ) or _does_param_require_new_bucket(param):
                bucket_start_index, bucket_id = _finalize_bucket(
                    param_end_index, bucket_start_index, bucket_id
                )
                bucket_params = set()
                param_start_index = bucket_start_index
            else:
                param_start_index = param_end_index

        if len(bucket_params) > 0:
            _finalize_bucket(param_end_index, bucket_start_index, bucket_id)

        return PerBufferParamLayout(
            param_index_map=param_index_map,
            bucket_indices=bucket_indices,
            per_bucket_numel_unpadded=per_bucket_numel_unpadded,
            param_indices=param_indices if param_indices is not None else [],
            num_optimizer_shards=data_parallel_world_size,
        )

    @staticmethod
    def compute_full_param_layout(
        params: List[torch.nn.Parameter],
        bucket_size: Optional[int],
        data_parallel_world_size: int,
        ddp_config,
        expert_data_parallel_world_size: Optional[int] = None,
    ) -> 'FullParamLayout':
        """Compute parameter layouts for all buffer groups.

        Groups parameters by (param_dtype, grad_dtype, is_expert_parallel), then
        computes a padded PerBufferParamLayout for each group. Expert-parallel groups use
        expert_data_parallel_world_size for padding alignment.

        Args:
            params: List of all parameters to lay out.
            bucket_size: Approximate number of elements per bucket, or None for single bucket.
            data_parallel_world_size: Size of the data-parallel group for dense params.
            ddp_config: DistributedDataParallel config object.
            expert_data_parallel_world_size: Size of the expert data-parallel group.
                Required if any expert-parallel params are present. Defaults to
                data_parallel_world_size if not provided.

        Returns:
            FullParamLayout with a PerBufferParamLayout per buffer group.
        """
        buffer_groups = group_params_for_buffers(params, ddp_config.grad_reduce_in_fp32)
        layouts = {}
        for buffer_key, (group_params, param_indices) in buffer_groups.items():
            if buffer_key.is_expert_parallel:
                dp_world_size = (
                    expert_data_parallel_world_size
                    if expert_data_parallel_world_size is not None
                    else data_parallel_world_size
                )
            else:
                dp_world_size = data_parallel_world_size
            layout = DistributedOptimizer._compute_per_buffer_param_layout(
                group_params, bucket_size, dp_world_size, ddp_config, param_indices
            )
            layouts[buffer_key] = layout
        return FullParamLayout(layouts=layouts)

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: OptimizerConfig,
        grad_scaler: MegatronGradScaler,
        init_state_fn: Optional[Callable],
        model_chunks: List[MegatronModule],
        per_model_buffers: Dict[int, List[_ParamAndGradBuffer]],
        data_parallel_group: torch.distributed.ProcessGroup,
        data_parallel_group_gloo: Optional[torch.distributed.ProcessGroup],
        data_parallel_group_idx: int,
        distributed_optimizer_instance_id: int,
        param_norm_check: Optional[ParamNormCheck] = None,
    ):
        """Initializes the distributed optimizer for FP16, BF16, and FP32.

        The steps in this method create the core mapping between param and grad
        buffers, parameters, and parameter shard ranges, that is needed for
        converting between model param indexes and main parameter shard indexes.
        This method also updates the optimizer parameter groups with the
        newly created shards.

        Args:
            optimizer (torch.optim.Optimizer): Base optimizer such as Adam or SGD.
            config (OptimizerConfig): Configuration object for the optimizer.
            grad_scaler (MegatronGradScaler): Used for scaling gradients. Note that
                this can be None for BF16 training if no loss scale is used.
                For FP16, a grad scaler is always required.
            init_state_fn (Callable, optional): Function to initialize state in
                the optimizer.
            model_chunks (List[MegatronModule]): List of model chunks to optimize.
            per_model_buffers (Dict[int, List[_ParamAndGradBuffer]]): The
                implementation of the distributed optimizer is centered on using
                a contiguous buffer for communicating grads & params between
                the model state and the optimizer state. For a detailed
                description, see `docs/source/distrib_optimizer.md`.
            data_parallel_group (ProcessGroup): Data-parallel group used to
                all-gather params after optimizer.step().
            data_parallel_group_gloo (ProcessGroup, optional): Gloo data-parallel
                group used specifically for checkpoint loading and saving.
            data_parallel_group_idx (int): Index in the data-parallel group
                used by distributed checkpointing logic.
            distributed_optimizer_instance_id (int): Unique identifier for the
                distributed optimizer instance.
            param_norm_check (ParamNormCheck, optional): Receives local plan setup errors so
                get_megatron_optimizer can raise them on every construction peer. Direct callers
                receive binding errors immediately and must supply matching configs, parameter
                groups and buffers on DP peers.
        """

        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        super().__init__(optimizer, config, grad_scaler, init_state_fn)
        self.model_chunks = model_chunks
        self.ddp_config = self.model_chunks[0].ddp_config
        for model_chunk in self.model_chunks:
            assert self.ddp_config == model_chunk.ddp_config
        _check_reuse_grad_buf_config(self.ddp_config, config)
        self.distributed_optimizer_instance_id = distributed_optimizer_instance_id
        self._param_norm_plan = None
        # Retained only between loading-template creation and load_state_dict().
        self._checkpoint_version_for_load = None

        assert (
            isinstance(optimizer, (Adam, torch.optim.AdamW, HybridDeviceOptimizer))
            or optimizer is None
            or init_state_fn is not None
        ), (
            "Only Adam, HybridDeviceOptimizer, and optimizers with an init_state_fn "
            "(e.g., Lion) are currently supported, due to checkpointing requirements."
        )

        # when freezing sub-models we have no real optimizer
        # but still need a stub DistributedOptimizer class
        if optimizer is None:
            self.is_stub_optimizer = True
            return

        self.is_stub_optimizer = False
        if self.ddp_config.use_megatron_fsdp:
            if get_param_norm_recipe(config) is not None:
                raise ValueError("embedding_min_norm is not supported with Megatron FSDP")
            # Megatron-FSDP will manage optimizer weights and gradients.
            return

        self._cudagraphed_grad_copy = None
        if (
            getattr(get_model_config(self.model_chunks[0]), "cuda_graph_impl", "none")
            == "full_iteration"
            and not config.optimizer_cuda_graph
            and not config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
            and not config.optimizer_cpu_offload
        ):
            self._cudagraphed_grad_copy = FullIterationGradCopy()

        # Model grad buffer ranges.
        assert per_model_buffers is not None, "per_model_buffers must be provided"
        self.buffers = list(itertools.chain(*per_model_buffers.values()))
        self.per_model_buffers = per_model_buffers
        self.data_parallel_group = data_parallel_group
        self.data_parallel_group_gloo = data_parallel_group_gloo
        self.data_parallel_group_idx = data_parallel_group_idx

        self.gbuf_idx_to_model_idx_map = {}
        gbuf_idx = 0
        for model_idx, buffers in self.per_model_buffers.items():
            for _ in buffers:
                self.gbuf_idx_to_model_idx_map[gbuf_idx] = model_idx
                gbuf_idx += 1

        self.per_model_bucket_groups = {}
        for model_idx, buffers in self.per_model_buffers.items():
            self.per_model_bucket_groups[model_idx] = partition_buckets(buffers)

        self.gbuf_ranges = []
        self.per_bucket_numel = []
        self.per_bucket_numel_unpadded = []
        for buffer in self.buffers:

            self.per_bucket_numel.append(
                {
                    _get_dtype_key(buffer.param_dtype): [
                        bucket.grad_data.numel() for bucket in buffer.buckets
                    ]
                }
            )
            self.per_bucket_numel_unpadded.append(
                {
                    _get_dtype_key(buffer.param_dtype): [
                        bucket.numel_unpadded for bucket in buffer.buckets
                    ]
                }
            )
            self.gbuf_ranges.append(self._build_gbuf_range_map(buffer))
        self.model_param_gbuf_map = self._build_model_param_gbuf_map(self.gbuf_ranges)

        self._configure_param_norm_constraints(param_norm_check)

        # Add main_param field to each parameter. We will use this fp32 copy to compute
        # the param norm.
        # For parameters with optimizer state on this rank, None will be overwritten by
        # the corresponding sharded main_param tensor.
        for param_group in self.optimizer.param_groups:
            # For all the parameters in this group.
            for param in param_group['params']:
                if param.requires_grad:
                    # fp32 copy only needed for 16-bit parameters.
                    if param.type() in ['torch.cuda.HalfTensor', 'torch.cuda.BFloat16Tensor']:
                        param.main_param = None
                        param.main_param_sharded = True

        # Optimizer ranges.
        self.model_param_group_index_map, self.opt_group_ranges = (
            self._build_optimizer_group_ranges(self.optimizer.param_groups, self.gbuf_ranges)
        )

        # Allocate main param shards.
        (
            self.model_float16_groups,
            self.model_fp32_groups,
            self.shard_float16_groups,
            self.shard_fp32_groups,
            self.shard_fp32_from_float16_groups,
        ) = self._build_model_and_main_param_groups(
            self.gbuf_ranges, self.model_param_gbuf_map, self.opt_group_ranges, config
        )

        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer = HybridDeviceOptimizer(
                params=[g["orig_group"] for g in self.opt_group_ranges], **self.optimizer.defaults
            )
        else:
            self.optimizer.param_groups = [g["orig_group"] for g in self.opt_group_ranges]
            self.optimizer.load_state_dict(self.optimizer.state_dict())

    def _get_model_param_range_map(self, param: torch.nn.Parameter):
        """
        Given a model param, get the index sub-range of the param that this
        data-parallel rank owns.
        """
        gbuf_index, dtype, bucket_index = self.model_param_gbuf_map[param]
        gbuf_range_map = self.gbuf_ranges[gbuf_index][dtype][bucket_index]
        param_range_map = gbuf_range_map["param_map"][param]
        return param_range_map

    def _local_param_range(self, param: torch.nn.Parameter) -> Tuple[int, int]:
        """Return this rank's flat [start, end) within a model parameter, or (0, 0) if none."""
        if param not in self.model_param_gbuf_map:
            return 0, 0
        param_range = self._get_model_param_range_map(param)["param"]
        return param_range.start, param_range.end

    def _configure_param_norm_constraints(self, param_norm_check: Optional[ParamNormCheck]) -> None:
        """Build the local plan and report setup errors to the factory check, if supplied."""
        # The check carries any caller-supplied recipe. Direct construction uses the config.
        recipe = (
            param_norm_check.recipe
            if param_norm_check is not None
            else get_param_norm_recipe(self.config)
        )
        if recipe is not None:
            try:
                if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                    selector = (
                        "embedding_min_norm"
                        if self.config.embedding_min_norm is not None
                        else "param_norm_recipe"
                    )
                    raise ValueError(
                        f"{selector} requires optimizer-managed FP32 master parameters"
                    )
                buffered = {param for buffer in self.buffers for param in buffer.params}
                owned = [
                    p
                    for group in self.optimizer.param_groups
                    for p in group["params"]
                    if p in buffered
                ]
                # The builder evaluates the recipe once per chunk. Each optimizer takes its
                # own parameters' constraints from that list. Direct callers collect them here.
                constraints = (
                    param_norm_check.constraints_for(owned)
                    if param_norm_check is not None
                    else _collect_param_norm_constraints(self.model_chunks, recipe, owned)
                )
                self._param_norm_plan = ParamNormPlan.build(
                    constraints,
                    self.model_chunks,
                    local_range=self._local_param_range,
                    data_parallel_group=self.data_parallel_group,
                    report_metrics=self.distributed_optimizer_instance_id == 0,
                )
            except Exception as error:  # Peers wait for this rank in the factory's check.
                if param_norm_check is None:
                    raise
                param_norm_check.record_error(error)

    @torch.no_grad()
    def _post_optimizer_step(self) -> None:
        """Apply parameter norm constraints before the updated parameters are published."""
        if self._param_norm_plan is not None:
            self._param_norm_plan.apply_()

    @torch.no_grad()
    def _consume_embedding_min_norm_stats(self) -> Optional[torch.Tensor]:
        """Return and clear ``[scaled, checked, delta squared, zero]`` interval stats."""
        if self._param_norm_plan is None:
            return None
        return self._param_norm_plan.consume_stats()

    def get_grad_stats_parallel_group(self) -> torch.distributed.ProcessGroup:
        """
        With the distributed optimizer, gradient statistics (num_zeros & norm) are reduced over
        all ranks in the distributed optimizer instance (versus only the model-parallel ranks
        with the non-distributed optimizer).
        """
        return getattr(self, 'grad_stats_parallel_group', None)

    @property
    def optimizer_state_keys(self):
        """Return the optimizer's tensor state keys, e.g., ('exp_avg', 'exp_avg_sq') for Adam
        or ('exp_avg',) for Lion."""
        _OPTIMIZER_STATE_KEYS = {"lion": ("exp_avg",)}
        optimizer_name = self.config.optimizer
        # When Muon is the top-level optimizer, the DistributedOptimizer wrapping
        # scalar parameters uses muon_scalar_optimizer (e.g., Lion) as the actual
        # optimizer, so look up state keys by that name instead.
        if optimizer_name in ("muon", "muon_h", "muon_ht"):
            optimizer_name = self.config.muon_scalar_optimizer
        return _OPTIMIZER_STATE_KEYS.get(optimizer_name, ("exp_avg", "exp_avg_sq"))

    def _get_state_key_dtype(self, key):
        """Return the dtype for a given optimizer state key."""
        dtype_map = {
            "exp_avg": self.config.exp_avg_dtype,
            "exp_avg_sq": self.config.exp_avg_sq_dtype,
        }
        return dtype_map.get(key, torch.float32)

    @staticmethod
    def _common_group_step(param_groups):
        """Return the step shared by non-empty groups, or None if none has a step."""
        steps = {group["step"] for group in param_groups if group["params"] and "step" in group}
        assert len(steps) <= 1, f"steps: {steps}"
        return next(iter(steps), None)

    def state_dict(self):
        """
        The state dict contains all non-DP-rank-dependent (i.e., non-parameter-
        related) optimizer variables. The returned state dict can be stored in
        the standard model/RNG checkpoint file. The parameter and dependent
        optimizer state (e.g., exp_avg, exp_avg_sq) are stored in a separate
        checkpoint file by calling 'save_parameter_state()'.
        """
        inner_state_dict = self.optimizer.state_dict()
        state_dict = {}

        # Extract 'step', for non-Apex/TE support.
        if not HAVE_APEX_OR_TE:
            steps = list(set([s["step"].item() for s in inner_state_dict["state"].values()]))
            assert len(steps) == 1
            step = steps[0]
        elif isinstance(self.optimizer, HybridDeviceOptimizer):
            step = None
            for optimizer in self.optimizer.sub_optimizers:
                if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
                    if len(optimizer.state) == 0:
                        continue
                    steps = list(set([s["step"].item() for s in optimizer.state.values()]))
                    assert len(steps) == 1, f"steps: {optimizer.state}"
                    step = steps[0]
                    break
            if step is None:
                # No CPU-owned state on this rank: use the FusedAdam counters that
                # the hybrid optimizer mirrors into its groups, so that groups that
                # are empty on this rank are still saved with the current step.
                step = self._common_group_step(self.optimizer.param_groups)
        elif USING_TE_OPTIMIZER or USING_APEX_OPTIMIZER:
            # Extract 'step', for TE FusedAdam support.
            step = self._common_group_step(inner_state_dict["param_groups"])

        # Optimizer state (do not store parameter state here).
        state_dict['optimizer'] = {k: v for k, v in inner_state_dict.items() if k != "state"}
        for param_group in state_dict["optimizer"]["param_groups"]:
            del param_group["params"]
            if not HAVE_APEX_OR_TE:
                # Native PyTorch param group requires step (i.e., iteration).
                param_group["step"] = step
            elif (
                USING_TE_OPTIMIZER
                or USING_APEX_OPTIMIZER
                or isinstance(self.optimizer, HybridDeviceOptimizer)
            ) and step is not None:
                # TE FusedAdam will not accumulate step for empty param groups, so we need to
                # align the step across param groups.
                param_group["step"] = int(step)

        # Grad scaler state.
        if self.grad_scaler:
            state_dict['grad_scaler'] = self.grad_scaler.state_dict()

        return state_dict

    def load_state_dict(self, state_dict):
        """Load the state dict.

        As detailed in state_dict(), the state dict contains all non-
        parameter-related variables. This method is notably longer than
        state_dict(), because the Torch optimizers state has yet to be
        allocated at this point, and so we must do a cross referencing between
        the optimizers state (and the ordering it expects for parameter state)
        and this DP rank's shards. The optimizer at this point does not contain
        any tensor dimension information, so we must get these dimensions from
        the DP shards mapped during DistributedOptimizer.__init__().

        The tensor parameter state is loaded via load_parameter_state(), and
        so this method also must populate the loaded state dict with dummy
        tensor data (i.e., via torch.empty() below). This will be overwritten
        during load_parameter_state().

        ** Note: Torch optimizer's state structure. **
        The Torch optimizer stores its state in two levels. The top level is a
        list of groups, where each group contains a list of integer indexes
        (corresponding to parameters) that index into a master parameter list
        that is shared by all groups. As such, three values are necessary for
        maintaining this ordering:

        - group_index : The group to which a parameter belongs.
        - group_order : The index of a parameter within its group.
        - state_order : The index of a parameter within the shared parameter
            list.
        """
        if self.ddp_config.use_megatron_fsdp:
            # When using Megatron-FSDP, directly load the optimizer state
            # into the wrapped optimizer.
            if "param_to_group_meta" in state_dict:
                state_dict["param_groups"] = self._param2group_meta_to_param_groups(
                    state_dict["param_to_group_meta"], self.optimizer.param_groups
                )
                del state_dict["param_to_group_meta"]
            self.optimizer.load_state_dict(state_dict)
            return

        if len(self.optimizer.state) == 0:
            if isinstance(self.optimizer, HybridDeviceOptimizer):
                self.optimizer.dummy_step()

        # What the param state holds as the master copies of bf16 params, and the loads that would
        # truncate them, rejected before any state is set (`_param_remainders_in_param_state`).
        param_remainders = None
        if 'param_state' in state_dict:
            param_remainders = self._param_remainders_in_param_state(
                state_dict.get('param_state_sharding_type'),
                state_dict.get('param_state_param_remainders'),
            )

        # Get the Torch optimizer's state dict.
        # - This 'inner' optimizer at this point is unallocated, and only
        #   contains an integer ordering of parameters within each group, and
        #   the ordering of parameters within its flattened parameter state
        #   list.

        # Pair each current param_group with its saved counterpart by identifier tuple.
        # Construction order isn't part of the checkpoint, so we match by a tuple of
        # per-group config (``param_group_identifier_keys``) rather than by position.

        def make_needed_groups(param_group):
            return get_param_group_identifier_tuple(param_group)

        # Duplicate identifiers here silently clobber: two saved groups with the same tuple
        # collapse to whichever was inserted last, and one current group inherits the wrong
        # override state (``max_lr`` etc.). Params are unaffected — they come from the
        # inner optimizer below — but the next step runs at the wrong LR / WD. Adding the
        # distinguishing field to ``param_group_identifier_keys`` is the fix. See
        # ``test_filter_reorder_distinguishes_groups_by_max_lr``.
        param_groups_map = {}
        for param_group in state_dict["optimizer"]["param_groups"]:
            needed_groups = make_needed_groups(param_group)
            param_groups_map[needed_groups] = param_group
        inner_state_dict = self.optimizer.state_dict()
        state_dict_param_groups = []
        for inner_param_group in inner_state_dict["param_groups"]:
            needed_groups = make_needed_groups(inner_param_group)
            # Grandfathers checkpoints written before the DSA indexer split
            saved_param_group = find_saved_param_group(needed_groups, param_groups_map)
            if saved_param_group is None:
                raise ValueError(_missing_param_group_message(needed_groups, param_groups_map))
            state_dict_param_groups.append(
                {**saved_param_group, "params": inner_param_group['params']}
            )

        # Allocate or retrieve optimizer state (i.e., tensors).
        if len(self.optimizer.state) == 0:
            # Allocate empty optimizer state if not previously initialized.
            # - If len(self.optimizer.state) == 0, this means that the optimizer
            #   state has not been previously initialized. Once it has been
            #   initialized, we skip this code block to avoid reallocating
            #   empty tensors (i.e., torch.empty), which in turn reduces memory
            #   fragmentation.
            # - Real data is overwritten during load_parameter_state().
            state_dict_state = []
            for gbuf_range_maps in self.gbuf_ranges:
                for gbuf_range_map_for_all_buckets in gbuf_range_maps.values():
                    for gbuf_range_map in gbuf_range_map_for_all_buckets:
                        for model_param, param_range_map in gbuf_range_map["param_map"].items():

                            # Get parameter ordering information (see method docstring
                            # for details).
                            group_index, group_order = self.model_param_group_index_map[model_param]
                            state_order = inner_state_dict["param_groups"][group_index]["params"][
                                group_order
                            ]

                            # Allocate the states as FusedAdam initializes them: zero moments,
                            # and master copies of the params, which int16 remainders of zero
                            # complete exactly. A load overwrites them, but a row that the
                            # checkpoint does not provide keeps them through the loading template
                            # (`get_parameter_state_dp_zero` with `empty_data`).
                            numel = len(param_range_map["gbuf_world"])
                            init_shard = lambda dtype=torch.float32: torch.zeros(
                                (numel,), dtype=dtype, device=torch.cuda.current_device()
                            )

                            # For precision_aware_optimizer, the tensors should also be
                            #  initialized with the correct dtype.
                            tensors = {
                                key: init_shard(self._get_state_key_dtype(key))
                                for key in self.optimizer_state_keys
                            }
                            if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                                if self._records_param_remainders():
                                    tensors["master_param"] = init_shard(torch.int16)
                                else:
                                    tensors["master_param"] = init_shard(
                                        self.config.main_params_dtype
                                    ).copy_(self._model_param_shard(model_param).reshape(-1))
                            state_dict_state.append((state_order, tensors))

            # Sort by state order (see method docstring for details).
            state_dict_state.sort(key=lambda s: s[0])
            state_dict_state = {s[0]: s[1] for s in state_dict_state}

        else:
            # Retrieve existing optimizer state.
            state_dict_state = inner_state_dict["state"]

        # Extract 'step', for non-Apex/TE support.
        if not HAVE_APEX_OR_TE:
            steps = list(set([g["step"] for g in state_dict["optimizer"]["param_groups"]]))
            assert len(steps) == 1
            step = torch.tensor(steps[0], dtype=torch.float)

            for s in state_dict_state.values():
                # Native PyTorch state dict requires step (i.e., iteration).
                s["step"] = step.detach().clone()
        elif isinstance(self.optimizer, HybridDeviceOptimizer):
            # Handle Torch AdamW special case, which, unlike FusedAdam, Torch AdamW
            # has an extra optimizer state "step".
            steps = list(
                set([g["step"] for g in state_dict["optimizer"]["param_groups"] if "step" in g])
            )
            if len(steps) != 0:
                assert len(steps) == 1, f"steps: {steps}"
                step = torch.tensor(steps[0], dtype=torch.float32, device="cpu")
                for v in state_dict_state.values():
                    if "step" in v:
                        v["step"] = step.detach().clone()

        # Optimizer.
        self.optimizer.load_state_dict(
            {"state": state_dict_state, "param_groups": state_dict_param_groups}
        )

        # Grad scaler.
        if 'grad_scaler' not in state_dict:
            if self.config.fp16:
                log_single_rank(
                    logger,
                    logging.INFO,
                    '***WARNING*** found an old checkpoint, will not load grad scaler ...',
                )
        else:
            if self.grad_scaler:
                self.grad_scaler.load_state_dict(state_dict['grad_scaler'])
            else:
                log_single_rank(
                    logger,
                    logging.INFO,
                    '***WARNING*** fould the grad scaler in the '
                    'checkpoint but it is None in the class. '
                    'Skipping loading grad scaler ...',
                )

        if 'param_state' in state_dict:
            assert 'param_state_sharding_type' in state_dict, state_dict.keys()
            param_state = state_dict['param_state']
            sharding_type = state_dict['param_state_sharding_type']
            self._back_compat_normalize_loaded_dtype_keys(
                param_state, self._checkpoint_version_for_load
            )
            self._checkpoint_version_for_load = None
            log_single_rank(
                logger,
                logging.INFO,
                f'Loading distributed optimizer sharded state of type {sharding_type}',
            )
            if sharding_type == 'dp_zero_gather_scatter':
                self.load_parameter_state_from_dp_zero(param_state)
            elif sharding_type == 'fully_reshardable':
                self.load_parameter_state_from_fully_reshardable(
                    param_state, param_remainders=param_remainders
                )
            elif sharding_type == 'dp_reshardable':
                self.load_parameter_state_from_dp_reshardable(
                    param_state, param_remainders=param_remainders
                )
            elif sharding_type == 'fully_sharded_model_space':
                self.load_parameter_state_from_fs_model_space(
                    param_state, param_remainders=param_remainders
                )
            else:
                raise NotImplementedError(f'Unknown sharding_type: {sharding_type}')

    def _get_main_param_and_optimizer_states(self, model_param):
        """Return a dict containing the main param and optimizer states corresponding to the input
        model_param.

        The returned dict always contains "param" and one entry per optimizer state tensor
        (e.g., "exp_avg" and "exp_avg_sq" for Adam, or just "exp_avg" for Lion).
        """
        group_index, group_order = self.model_param_group_index_map[model_param]
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            sharded_model_param = self.optimizer.param_groups[group_index]["params"][group_order]
            tensors = {}
            for k in self.optimizer.state[sharded_model_param]:
                if not isinstance(self.optimizer.state[sharded_model_param][k], torch.Tensor):
                    continue
                if isinstance(self.optimizer, HybridDeviceOptimizer):
                    tensors[k] = self.optimizer.state[sharded_model_param][k]
                    continue

                tensors[k] = self.optimizer.get_unscaled_state(sharded_model_param, k)
            tensors["param"] = tensors.pop("master_param")
        else:
            main_param = self.optimizer.param_groups[group_index]["params"][group_order]
            optim_state = self.optimizer.state[main_param]
            tensors = {"param": main_param}
            for k, v in optim_state.items():
                if isinstance(v, torch.Tensor):
                    tensors[k] = v
        return tensors

    @staticmethod
    def _is_grouped_quantized_tensor(tensor: torch.Tensor) -> bool:
        """Check if tensor is a TE GroupedTensor using quantized storage."""
        return is_grouped_tensor_with_quantized_storage(tensor)

    @classmethod
    def _quantized_param_lacks_flat_view(cls, model_param: torch.Tensor, fp8_recipe) -> bool:
        """Whether a quantized model param has no cheap flat view for its shard.

        Decided by the param's own type, not only by the global fp8_recipe: an FP4 model whose
        quant_recipe gives some linears MXFP8 params has the default "delayed" fp8_recipe.
        """
        if is_nvfp4tensor(model_param):
            return True
        if not cls._is_distopt_quantized_param(model_param):
            return False
        return (
            fp8_recipe != "delayed"
            or is_mxfp8tensor(model_param)
            or cls._is_grouped_quantized_tensor(model_param)
        )

    @classmethod
    def _is_distopt_quantized_param(cls, tensor: torch.Tensor) -> bool:
        """Check if tensor should follow quantized parameter path in dist optimizer."""
        return is_float8tensor(tensor) or cls._is_grouped_quantized_tensor(tensor)

    @classmethod
    def _get_grouped_quantized_members(cls, tensor: torch.Tensor) -> List[torch.Tensor]:
        """Return cached member tensors from a grouped quantized parameter."""
        return get_grouped_quantized_members(tensor, create_if_missing=True)

    @classmethod
    def _is_grouped_nvfp4_param(cls, tensor: torch.Tensor) -> bool:
        """Check if a grouped quantized parameter stores NVFP4 member tensors."""
        return is_grouped_nvfp4tensor(tensor)

    @classmethod
    def _is_fp8_param_for_param_gather(cls, tensor: torch.Tensor) -> bool:
        """Check if a quantized param should use the FP8/MXFP8 param-gather cast path."""
        return cls._is_distopt_quantized_param(tensor) and not cls._is_grouped_nvfp4_param(tensor)

    @classmethod
    def _expand_quantized_param_shard_for_cast(
        cls,
        model_param: torch.Tensor,
        shard_main_param: Optional[torch.Tensor],
        start_offset: Optional[int],
    ):
        """Expand one quantized model param to cast-ready entries.

        For grouped quantized tensors, split into member quantized tensors and map the sharded
        master slice to per-member offset ranges, while preserving deterministic ordering across
        DP ranks.
        """
        if not cls._is_grouped_quantized_tensor(model_param):
            return [model_param], [shard_main_param], [start_offset]

        quantized_members = cls._get_grouped_quantized_members(model_param)

        shard_start = 0 if start_offset is None else start_offset
        shard_size = 0 if shard_main_param is None else shard_main_param.numel()
        shard_end = shard_start + shard_size
        shard_flat = None if shard_main_param is None else shard_main_param.view(-1)

        expanded_model_params = []
        expanded_shard_main_params = []
        expanded_start_offsets = []
        member_offset = 0
        for member in quantized_members:
            member_numel = member.numel()
            member_start = member_offset
            member_end = member_start + member_numel
            overlap_start = max(member_start, shard_start)
            overlap_end = min(member_end, shard_end)

            member_master = None
            member_start_offset = None
            if overlap_start < overlap_end:
                local_start = overlap_start - shard_start
                local_end = overlap_end - shard_start
                member_master = shard_flat[local_start:local_end]
                member_start_offset = overlap_start - member_start

            expanded_model_params.append(member)
            expanded_shard_main_params.append(member_master)
            expanded_start_offsets.append(member_start_offset)
            member_offset = member_end

        return expanded_model_params, expanded_shard_main_params, expanded_start_offsets

    def _keeps_master_remainders(self):
        """Whether the optimizer keeps the master copies of its bf16 params as the int16
        remainders of `store_param_remainders` (Transformer Engine's FusedAdam)."""
        return bool(
            self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
            and getattr(self.optimizer, "store_param_remainders", False)
        )

    def _has_bf16_buffers(self):
        """Whether this optimizer has bf16 params, alike on every DP rank."""
        return any(buffer.param_dtype == torch.bfloat16 for buffer in self.buffers)

    def _records_param_remainders(self):
        """Whether a bf16 run keeps the master copies of its bf16 params as int16 remainders, as
        `sharded_state_dict` records it (`param_state_param_remainders`). Global rank 0 saves the
        common state that holds it for every rank. It depends on the configuration only, which
        every rank of a chained position shares: FusedAdam derives `store_param_remainders` from
        it, and a stub optimizer saves no optimizer state (its `state_dict` needs the optimizer,
        and the checkpoint save skips it). So it is alike on every rank, also on one whose params
        are all quantized; FusedAdam keeps the master copy of a quantized param in fp32
        nonetheless."""
        return bool(self._keeps_master_remainders() and self.config.bf16)

    def _has_fp32_master_copies(self):
        """Whether this optimizer keeps the master copies of its bf16 params in fp32, as every
        optimizer but a precision-aware one with another `main_params_dtype` does. The
        configuration alone decides it, alike on every rank."""
        return not (
            self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
            and not isinstance(self.optimizer, HybridDeviceOptimizer)
            and self.optimizer.name_to_dtype_map["master_param"] != torch.float32
        )

    def _param_remainders_in_param_state(self, sharding_type, saved_remainders):
        """Whether the param state of a `sharding_type` checkpoint, saved by an optimizer that kept
        the master copies of its bf16 params as int16 remainders or not (`saved_remainders`, the
        checkpoint's `param_state_param_remainders`), holds those remainders as their "param"
        states (True) or fp32 main weights (False). None for a checkpoint that does not record it.

        The formats that gather the state into fp32 buffers hold main weights in either case. The
        others hold each master copy in the dtype it was kept in, which torch DCP casts to the
        dtype of this optimizer's: remainders cast to fp32 are exact and join with the params into
        main weights, but fp32 main weights cast to int16 are truncated, so such a load is
        rejected, as is one of remainders into an optimizer whose master copies are not fp32
        (`_has_fp32_master_copies`), which they are not exact in. The record and the
        configuration decide either, so every rank loads or rejects alike. A checkpoint without
        the record loads as before; where the format holds the master copies in the dtype they
        were kept in and this optimizer keeps int16 remainders, DP rank 0 warns that only the
        record could tell remainders from truncated main weights.
        """
        keeps_saved_dtype = sharding_type in ('dp_reshardable', 'fully_sharded_model_space')
        if saved_remainders is None:
            if (
                keeps_saved_dtype
                and self._records_param_remainders()
                and self.data_parallel_group.rank() == 0
            ):
                logger.warning(
                    f"This {sharding_type} checkpoint does not record whether it holds the master "
                    f"copies of its bf16 params as int16 remainders, as checkpoints saved before "
                    f"they recorded it do. Torch DCP casts them to the int16 remainders that this "
                    f"optimizer keeps under store_param_remainders, which keeps remainders exact "
                    f"and truncates fp32 main weights: the load is right only if the checkpoint "
                    f"was saved with store_param_remainders on."
                )
            return None
        if not keeps_saved_dtype:
            return False
        if not saved_remainders and self._records_param_remainders():
            raise RuntimeError(
                f"This {sharding_type} checkpoint holds the fp32 main weights of an optimizer "
                f"without store_param_remainders, and torch DCP has cast them to the int16 master "
                f"copies that this optimizer keeps under store_param_remainders, which truncates "
                f"them. Load it with store_param_remainders off, or without its optimizer state."
            )
        if saved_remainders and not self._has_fp32_master_copies():
            raise RuntimeError(
                f"This {sharding_type} checkpoint holds the master copies of its bf16 params as "
                f"the int16 remainders of store_param_remainders. Only an optimizer with fp32 "
                f"master copies loads them exactly and joins them with the params into main "
                f"weights, and torch DCP has cast them to the master copies of this optimizer, "
                f"which are not fp32. Load it with such an optimizer, or without its optimizer "
                f"state."
            )
        return bool(saved_remainders)

    def _loads_fp32_state_of_bf16_param(self, model_param, loaded):
        """Whether a load in progress sets `loaded`, an fp32 state of the bf16, not quantized,
        `model_param` (or a shard of it): a main weight, or int16 remainders cast to fp32 in its
        place. Outside a load, as for a caller that sets the states itself, they are set as given,
        neither read for remainders nor split."""
        return (
            self._load_in_progress is not None
            and model_param.dtype == torch.bfloat16
            and not self._is_distopt_quantized_param(model_param)
            and loaded.dtype == torch.float32
        )

    def _joins_loaded_remainders_of(self, model_param, loaded):
        """Whether `loaded` is the fp32 "param" state of the bf16, not quantized, `model_param` (or
        a shard of it) in a load whose param states hold int16 remainders in place of main
        weights, which `_main_weights_from_param_state` joins with the param."""
        return (
            self._loads_fp32_state_of_bf16_param(model_param, loaded)
            and self._load_in_progress.holds_remainders
        )

    def _model_param_shard(self, model_param):
        """The shard of `model_param` that this rank's optimizer state covers. The precision-aware
        optimizer steps that shard itself, so it is read from the optimizer's params, as
        `_set_main_param_and_optimizer_states` reads it, also of a `HybridDeviceOptimizer`."""
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            group_index, group_order = self.model_param_group_index_map[model_param]
            return self.optimizer.param_groups[group_index]["params"][group_order].detach()
        param_range = self._get_model_param_range_map(model_param)["param"]
        return model_param.detach().view(-1)[param_range.start : param_range.end]

    def _join_main_param(self, model_param, remainder, out=None):
        """The fp32 main weights of the bf16 `model_param`, joined from its param shard and the
        int16 remainders `remainder` that the precision-aware optimizer keeps for it under
        `store_param_remainders`, into `out` (`join_param_remainder`). The join runs on the device
        the remainders come back on, so a caller that stages the states on the CPU
        (Megatron-Bridge's `stage_precision_aware_optimizer_state_on_cpu`) joins there."""
        return join_param_remainder(self._model_param_shard(model_param), remainder, out=out)

    def _main_weights_from_param_state(self, param, loaded):
        """The fp32 main weights of the bf16 `param` for its loaded fp32 "param" state `loaded`:
        `loaded` itself where the load's param states hold main weights, else, on the device of
        `param`, the int16 remainders that `loaded` holds cast to fp32, joined with the param a
        chunk at a time. A shard of recorded remainders that is not all integers in the int16
        range holds an fp32 master copy, as FusedAdam keeps it for a quantized param, and loads as
        it is; that is chosen on the device, so the load does not wait for each shard."""
        if not self._load_in_progress.holds_remainders:
            return loaded
        main = torch.empty(loaded.shape, dtype=torch.float32, device=param.device)
        integers = torch.ones((), dtype=torch.bool, device=param.device)
        flat_main, flat_loaded, flat_param = main.view(-1), loaded.reshape(-1), param.reshape(-1)
        for chunk in _chunks(flat_main.numel()):
            part = flat_loaded[chunk].to(param.device)
            integers &= _are_int16_integers(part)
            join_param_remainder(flat_param[chunk], _remainders_in(part), out=flat_main[chunk])
        for chunk in _chunks(flat_main.numel()):
            part = flat_loaded[chunk].to(param.device)
            flat_main[chunk] = torch.where(integers, flat_main[chunk], part)
        return main

    def _fp32_main_param_to_set(self, sharded_model_param, loaded):
        """The master copy that the precision-aware optimizer sets for the fp32 "param" state
        `loaded` of the bf16 `sharded_model_param`: fp32 main weights
        (`_main_weights_from_param_state`), which `set_scaled_state` casts to master copies of
        another dtype, or under `store_param_remainders` their int16 remainders. Main weights
        split into the remainders and the param, which is written; remainders loaded in their
        place stay with the param the model weights loaded. Either runs a chunk at a time on the
        device of the param."""
        param = sharded_model_param.detach()
        if not self._keeps_master_remainders():
            return self._main_weights_from_param_state(param, loaded)
        holds_remainders = self._load_in_progress.holds_remainders
        remainder = torch.empty(param.shape, dtype=torch.int16, device=param.device)
        flat_remainder, flat_param = remainder.view(-1), param.view(-1)
        flat_loaded = loaded.reshape(-1)
        for chunk in _chunks(flat_remainder.numel()):
            part = flat_loaded[chunk].to(param.device)
            if holds_remainders:
                flat_remainder[chunk] = _remainders_in(part)
                continue
            # The remainders complete the main weights only with the param they were split from,
            # which differs from a param rounded to nearest even on a tie.
            flat_param[chunk], flat_remainder[chunk] = split_main_param(part)
        return remainder

    def _set_states_of_params(self, states):
        """Set the main params and optimizer states of a load from `states`, a function that
        returns the pairs of a model param and the states this rank loads for it, alike each time
        it is called. Where the checkpoint does not record what its "param" states hold, the
        states of the whole load decide it (`holds_param_remainders`), as the fp32-gathered
        formats saved int16 remainders cast to fp32 in place of main weights under
        `store_param_remainders` before they recorded it: the model weights load before the
        optimizer state, so the params show it. That reads the pairs before it sets them, so a
        loader can build the states of one param at a time and hold none of them past that param.

        In a load of a format that gathers the states into fp32 buffers
        (`_MainParamLoad.fp32_param_states`) from a checkpoint without the record, a param whose
        "param" state is the main weight this optimizer holds for it, as in a row of the loading
        template that the checkpoint does not provide, is set as given
        (`_params_holding_their_main_weights`): it neither hides the remainders of the other params
        from the content check nor is joined as remainders. The formats that keep the saved dtype
        are read into the optimizer's own states, which every param would then match."""
        load = self._load_in_progress
        holds_remainders = load.param_remainders
        kept = set()
        if holds_remainders is None and load.fp32_param_states:
            kept = self._params_holding_their_main_weights(states)
        if holds_remainders is None:
            holds_remainders = holds_param_remainders(
                (tensors["param"], self._model_param_shard(model_param))
                for model_param, tensors in states()
                if model_param not in kept
                and isinstance(tensors.get("param"), torch.Tensor)
                and self._loads_fp32_state_of_bf16_param(model_param, tensors["param"])
            )
            load.found = load.found or holds_remainders
        for model_param, tensors in states():
            load.holds_remainders = holds_remainders and model_param not in kept
            self._set_main_param_and_optimizer_states(model_param, tensors)
        load.holds_remainders = holds_remainders

    def _params_holding_their_main_weights(self, states):
        """The model params whose fp32 "param" state in a load from `states`
        (`_set_states_of_params`) is bit for bit the main weight that this optimizer holds for
        them (`_holds_current_main_weight`), read back once per device after the last param."""
        flags = {}
        for model_param, tensors in states():
            loaded = tensors.get("param")
            if isinstance(loaded, torch.Tensor) and self._loads_fp32_state_of_bf16_param(
                model_param, loaded
            ):
                flag = self._holds_current_main_weight(model_param, loaded)
                flags.setdefault(flag.device, []).append((model_param, flag))
        kept = set()
        for params_and_flags in flags.values():
            held = torch.stack([flag for _, flag in params_and_flags]).tolist()
            kept.update(
                model_param for (model_param, _), holds in zip(params_and_flags, held) if holds
            )
        return kept

    def _holds_current_main_weight(self, model_param, loaded):
        """Whether `loaded`, an fp32 "param" state of the bf16 `model_param` (or of its shard) in
        a load, is bit for bit the main weight that this optimizer holds for it, as a row of a
        loading template that the checkpoint does not provide holds (`get_parameter_state_dp_zero`
        with `empty_data`): a bool on the device of the param, compared a chunk at a time, so the
        load does not wait for each param."""
        held = self._get_main_param_and_optimizer_states(model_param)["param"]
        shard = self._model_param_shard(model_param)
        device = shard.device
        same = torch.ones((), dtype=torch.bool, device=device)
        flat_loaded, flat_held, flat_shard = loaded.reshape(-1), held.reshape(-1), shard.reshape(-1)
        for chunk in _chunks(flat_loaded.numel()):
            part, part_held = flat_loaded[chunk].to(device), flat_held[chunk].to(device)
            if part_held.dtype == torch.int16:
                part_held = join_param_remainder(flat_shard[chunk], part_held)
            part_held = part_held.to(torch.float32)
            same &= part.view(torch.int32).eq(part_held.view(torch.int32)).all()
        return same

    def _finish_main_param_load(self):
        """Once a load has set every state, all-gather the params of this optimizer's buffers if
        the load can have split main weights into params (`_fp32_main_param_to_set`), which a
        rank writes into its own shard only: a load of a format that holds the "param" states of
        bf16 params as fp32 main weights (`_MainParamLoad.fp32_param_states`) into an optimizer
        that keeps remainders. The format and the configuration decide it, alike on every DP rank
        without a collective of their own, also where the split gave back the params the model
        weights loaded. Then warn on a rank that found remainders that the checkpoint did not
        record."""
        load = self._load_in_progress
        if load.fp32_param_states and self._keeps_master_remainders() and self._has_bf16_buffers():
            self._gather_params_split_on_load()
        if load.found:
            logger.warning(
                "The optimizer state loaded on this rank held the int16 remainders of "
                "store_param_remainders, cast to fp32, in place of the fp32 main weights of its "
                "bf16 params, as a checkpoint saved under store_param_remainders before "
                "checkpoints recorded how they hold the master copies does. They were joined with "
                "the loaded model weights into the main weights. Main weights look the same only "
                "where every one that this rank loads together is an integer in the int16 range, "
                "as untouched norm weights or biases are, and they are loaded over other model "
                "weights than they were saved with."
            )

    def _gather_params_split_on_load(self):
        """All-gather the model params of this optimizer's buffers after a load that split fp32
        main weights into params. `_fp32_main_param_to_set` writes them into this rank's shard
        only, and every other DP rank still holds the params it loaded for that shard until the
        next step gathers the params. The bucket groups of other
        optimizers of a chain (dense or expert, layer-wise) are left to those optimizers. A gather
        still in flight, which a forced sync only waits for, carries the params from before the
        load, so it lands first and the params are gathered again."""
        own_buckets = {id(bucket) for buffer in self.buffers for bucket in buffer.buckets}
        for model_chunk in self.model_chunks:
            for bucket_group in (
                model_chunk.bucket_groups + model_chunk.expert_parallel_bucket_groups
            ):
                if any(id(bucket) in own_buckets for bucket in bucket_group.buckets):
                    if bucket_group.param_gather_handle is not None:
                        model_chunk._start_bucket_group_param_sync(bucket_group, force_sync=True)
                    model_chunk._start_bucket_group_param_sync(bucket_group, force_sync=True)

    def _set_main_param_and_optimizer_states(self, model_param, tensors):
        """Set the main param and optimizer states corresponding to the input model_param.

        The input `tensors` dict contains "param" and one entry per optimizer state tensor
        (e.g., "exp_avg" and "exp_avg_sq" for Adam, or just "exp_avg" for Lion).
        """
        group_index, group_order = self.model_param_group_index_map[model_param]
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            sharded_model_param = self.optimizer.param_groups[group_index]["params"][group_order]
            for k, v in tensors.items():
                if k == "step" or not isinstance(v, torch.Tensor):
                    # Scalar counters are restored separately from param_groups.
                    continue
                if isinstance(self.optimizer, HybridDeviceOptimizer):
                    if k == "param":
                        k = "master_param"
                        if self._joins_loaded_remainders_of(sharded_model_param, v):
                            v = self._main_weights_from_param_state(
                                sharded_model_param.detach(), v
                            ).to(v.device)
                    self.optimizer.state[sharded_model_param][k] = v
                    continue

                if k == "param":
                    if self._loads_fp32_state_of_bf16_param(sharded_model_param, v):
                        v = self._fp32_main_param_to_set(sharded_model_param, v)
                    self.optimizer.set_scaled_state(sharded_model_param, "master_param", v)
                else:
                    self.optimizer.set_scaled_state(sharded_model_param, k, v)
        else:
            main_param = self.optimizer.param_groups[group_index]["params"][group_order]
            loaded = tensors.get("param")
            if isinstance(loaded, torch.Tensor) and self._joins_loaded_remainders_of(
                model_param, loaded
            ):
                main_weights = self._main_weights_from_param_state(
                    self._model_param_shard(model_param), loaded
                )
                # A state handed the same tensor, as a caller can for the master copy of a
                # HybridDeviceOptimizer, takes the main weights too.
                tensors = {
                    key: main_weights if value is loaded else value
                    for key, value in tensors.items()
                }
            optim_state = self.optimizer.state[main_param]
            dst_tensors = {"param": main_param}
            for k, v in optim_state.items():
                if isinstance(v, torch.Tensor):
                    dst_tensors[k] = v
            for key in dst_tensors:
                if key == "step":
                    # Scalar counters are restored separately from param_groups.
                    continue
                source_key = key
                if (
                    isinstance(self.optimizer, HybridDeviceOptimizer)
                    and key == "master_param"
                    and key not in tensors
                ):
                    # Fully reshardable checkpoints store the FP32 main weight
                    # once, under "param", including the CPU-owned master copy.
                    source_key = "param"
                if not isinstance(tensors[source_key], torch.Tensor):
                    continue
                dst_tensors[key].copy_(tensors[source_key])

    def get_parameter_state_dp_reshardable(self):
        """Get internal representation of parameter state without any copies and modifications.

        This is referred to as "fully sharded bucket space" because the optimizer state is
        fully sharded (e.g. no gather involved) and bucket-centric (the state
        follows the internal structure of the Distributed Optimizer buckets)
        as opposed to model-centric (typical structure of PyT optimizers)
        """
        state = {
            "per_bucket_numel": self.per_bucket_numel,
            "per_bucket_numel_unpadded": self.per_bucket_numel_unpadded,
        }
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):

            # Iterate grad buffers (by data type).
            dtype_state = {}
            assert len(gbuf_range_maps) == 1, "single dtype supported, for now."
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                buckets_state = []
                for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    bucket_state = []
                    for model_param, param_range_map in gbuf_range_map["param_map"].items():
                        tensors = self._get_main_param_and_optimizer_states(model_param)
                        tensors.update(
                            {
                                "gbuf_local_start": param_range_map["gbuf_local"].start,
                                "gbuf_local_end": param_range_map["gbuf_local"].end,
                            }
                        )
                        bucket_state.append(tensors)
                    buckets_state.append(bucket_state)
                dtype_state[dtype] = buckets_state
            state[gbuf_idx] = dtype_state
        return state

    def get_parameter_state_dp_zero(
        self,
        use_gloo_comm: bool = True,
        empty_data: bool = False,
        return_on_all_ranks: bool = False,
    ):
        """Get parameter state (i.e., parameter & optimizer tensors).

        This method performs two steps:
        - For each DP rank, copy param & optimizer shards to contiguous CPU
          buffers (e.g., one buffer each for main_param, exp_avg, and
          exp_avg_sq).
        - Gather contiguous buffers on DP rank 0 and concatenate to world
          buffers.


        Args:
            use_gloo_comm (bool, optional): Whether to use Gloo communication for tensors
                gather. Defaults to True. Has effect only for non-FSDP case.
            empty_data (bool, optional): Whether the world tensors are a checkpoint loading
                template instead of the gathered state: no data is exchanged, and each rank
                fills only its own rows, with its current states, which a load keeps where the
                checkpoint provides none. Defaults to False. Has effect only for non-FSDP case.
            return_on_all_ranks (bool, optional): Whether to return the state dict on all ranks.
                If False, DP != 0 ranks will return None. Defaults to False.
                Has effect only for non-FSDP case. Returning the whole state dict on all ranks
                allows to utilize parallel saving and loading when used for sharded state dict
                creation.

        Returns:
            dict or None: optimizer state dict on DP rank 0, or all ranks if return_on_all_ranks.
                Returns None on non-zero DP ranks when return_on_all_ranks=False.
        """
        # Data parallelism variables.
        if use_gloo_comm:
            data_parallel_group = self.data_parallel_group_gloo
        else:
            data_parallel_group = self.data_parallel_group
        assert data_parallel_group is not None
        data_parallel_world_size = data_parallel_group.size()
        data_parallel_rank = data_parallel_group.rank()
        data_parallel_global_ranks = torch.distributed.get_process_group_ranks(data_parallel_group)

        # Collect param states.
        state = {"buckets_coalesced": True}
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):

            # Iterate grad buffers (by data type).
            dtype_state = {}
            assert len(gbuf_range_maps) == 1, "single dtype supported, for now."
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                buffer_numel_unpadded = self.buffers[gbuf_idx].numel_unpadded
                # Create coalesced tensors for all state related to parameters in this buffer.
                # These are sized to the compact (bucket-end padding stripped) layout, which is
                # exactly what the loop below fills and what the load paths read back.
                world_tensors = {}
                if data_parallel_rank == 0 or return_on_all_ranks:
                    world_tensors = {
                        key: torch.zeros(
                            (buffer_numel_unpadded,), dtype=torch.float32, device="cpu"
                        )
                        for key in ("param",) + self.optimizer_state_keys
                    }
                    world_tensors["numel_unpadded"] = buffer_numel_unpadded
                    # "param" holds the fp32 main weights, also of an optimizer that keeps int16
                    # remainders (`_param_remainders_in_dp_zero_state`).
                    world_tensors["param_remainders"] = False

                if world_tensors or not empty_data:
                    offset_in_world_tensors = 0
                    for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):

                        # Compute local DP contiguous shard's size.
                        gbuf_world_numel = (
                            self.buffers[gbuf_idx].buckets[bucket_idx].grad_data.numel()
                        )
                        assert gbuf_world_numel % data_parallel_world_size == 0
                        gbuf_local_numel = gbuf_world_numel // data_parallel_world_size

                        gbuf_world_numel_unpadded = (
                            self.buffers[gbuf_idx].buckets[bucket_idx].numel_unpadded
                        )
                        assert gbuf_world_numel_unpadded <= gbuf_world_numel

                        local_shards = {
                            key: torch.zeros((gbuf_local_numel,), dtype=torch.float32, device="cpu")
                            for key in ("param",) + self.optimizer_state_keys
                        }

                        # Build contiguous DP rank shards (for param + optim states).
                        for model_param, param_range_map in gbuf_range_map["param_map"].items():
                            tensors = self._get_main_param_and_optimizer_states(model_param)

                            # Copy states into contiguous shard.
                            gbuf_local_start = param_range_map["gbuf_local"].start
                            gbuf_local_end = param_range_map["gbuf_local"].end
                            for key in local_shards:
                                if key == "param" and tensors[key].dtype == torch.int16:
                                    # The fp32 main weights, joined from the params and the int16
                                    # remainders of store_param_remainders into the buffer.
                                    self._join_main_param(
                                        model_param,
                                        tensors[key],
                                        local_shards[key][gbuf_local_start:gbuf_local_end],
                                    )
                                    continue
                                local_shards[key][gbuf_local_start:gbuf_local_end].data.copy_(
                                    tensors[key].detach().cpu()
                                )

                        if empty_data:
                            # A loading template: this rank's own rows hold its current states,
                            # so a row the checkpoint does not provide keeps them, as the fresh
                            # layers of a GPT checkpoint loaded into a hybrid model do
                            # (`retarget_sharded_state_dict_to_gpt_checkpoint`).
                            start = offset_in_world_tensors + min(
                                data_parallel_rank * gbuf_local_numel, gbuf_world_numel_unpadded
                            )
                            end = offset_in_world_tensors + min(
                                (data_parallel_rank + 1) * gbuf_local_numel,
                                gbuf_world_numel_unpadded,
                            )
                            for key, local_shard in local_shards.items():
                                world_tensors[key][start:end].copy_(local_shard[: end - start])
                            offset_in_world_tensors += gbuf_world_numel_unpadded
                            continue

                        # Gather contiguous shards on DP rank 0.
                        for key, send_tensor in local_shards.items():

                            # Gather tensor list.
                            if data_parallel_rank == 0 or return_on_all_ranks:
                                device = "cpu" if use_gloo_comm else torch.cuda.current_device()
                                recv_tensors = [
                                    torch.zeros(
                                        (gbuf_local_numel,), dtype=torch.float32, device=device
                                    )
                                    for _ in range(data_parallel_world_size)
                                ]
                            else:
                                recv_tensors = None

                            # Gather.
                            if not use_gloo_comm:
                                send_tensor = send_tensor.cuda()
                            if return_on_all_ranks:
                                torch.distributed.all_gather(
                                    recv_tensors, send_tensor, data_parallel_group
                                )
                            else:
                                torch.distributed.gather(
                                    send_tensor,
                                    recv_tensors,
                                    data_parallel_global_ranks[0],
                                    data_parallel_group,
                                )

                            send_tensor = None  # allow mem deallocation

                            # Concatenate.
                            if data_parallel_rank == 0 or return_on_all_ranks:
                                if not use_gloo_comm:
                                    recv_tensors = [t.cpu() for t in recv_tensors]
                                recv_tensors_concatenated = torch.cat(recv_tensors)
                                # Copy this bucket's collected all-gather tensors into the right
                                # place in the tensor for the buffer. The tensor for the buffer
                                # gets rid of the padding between buckets.
                                start = offset_in_world_tensors
                                end = offset_in_world_tensors + gbuf_world_numel_unpadded
                                world_tensors[key][start:end].copy_(
                                    recv_tensors_concatenated[:gbuf_world_numel_unpadded]
                                )

                        offset_in_world_tensors += gbuf_world_numel_unpadded

                # Collect world state.
                dtype_state[dtype] = world_tensors
            state[gbuf_idx] = dtype_state

        return state if data_parallel_rank == 0 or return_on_all_ranks else None

    def save_parameter_state(self, filename: str):
        """Save the distributed parameter state on DP rank 0.

        Args:
            filename (str): path to save parameter state to.
        """

        state_dict = self.get_parameter_state_dp_zero()
        if self.data_parallel_group.rank() == 0:
            torch.save(state_dict, filename)

    def _init_optimizer_states_with_dummy_values(self):
        # Initializes optimizer states with dummy values.

        # This is necessary to ensure that the optimizer's states are
        # initialized correctly. These dummy states will be replaced in-place
        # during the loading of distributed checkpoints.
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                if param.numel() == 0 or (
                    hasattr(param, "_local_tensor") and param._local_tensor.numel() == 0
                ):
                    # Avoid FusedAdam errors on empty tensor input.
                    continue
                param.grad = torch.zeros_like(param)
        self.optimizer.step()
        self.optimizer.zero_grad()

    def _param_name(self, param: torch.nn.Parameter) -> str:
        """Get the name of the parameter.

        Names use global pipeline-parallel layer and expert indices, like
        :func:`~megatron.core.transformer.fsdp_dtensor_checkpoint.get_global_unique_param_name`,
        so that they are unique across ranks.
        """
        if not hasattr(self, "param_to_name"):
            name_to_param = {}
            for model_chunk in self.model_chunks:
                _name_to_param = rename_pp_layer_keys(
                    dict(model_chunk.named_parameters()), get_pp_global_layer_prefixes(model_chunk)
                )
                common_keys = name_to_param.keys() & _name_to_param.keys()
                if common_keys:
                    raise ValueError(
                        f"Parameter names conflict between model chunks: {common_keys}. "
                        "Ensure that each model chunk has unique parameter names."
                    )
                name_to_param.update(_name_to_param)
            num_experts = self.model_chunks[0].config.num_moe_experts if self.model_chunks else None
            ep_rank = ep_size = None
            if num_experts:
                # Name experts by the model's own expert-parallel layout, as the checkpoint
                # handlers in fsdp_dtensor_checkpoint resolve them.
                ep_rank, ep_size = get_model_ep_rank_and_size(self.model_chunks[0])
            name_to_param = handle_experts_in_state_dict(
                name_to_param, num_experts, ep_rank=ep_rank, ep_size=ep_size
            )
            self.param_to_name = {param: name for name, param in name_to_param.items()}
        assert (
            param in self.param_to_name
        ), f"Parameter {param} not found in param_to_name mapping. "
        return self.param_to_name[param]

    def sharded_state_dict(
        self,
        model_sharded_state_dict: ShardedStateDict = {},
        is_loading: bool = False,
        sharding_type: Optional[str] = None,
        metadata: Optional[dict] = None,
    ):
        """
        Chooses between 3 param state sharding implementations as requested by
        `metadata['distrib_optim_sharding_type']`.

        Sharding type can be one of:
        - 'dp_reshardable': Sharded state dict where each noncontiguous buffer is a
            separate ShardedTensor. Results in fully parallel save and load without any
            inter-process communication or intermediate buffers/copies. Since the format relies
            on the internal DistributedOptimizer structure, it allows checkpoint resharding
            only in DP dimension.
        - 'fully_reshardable': During checkpoint save (`is_loading=False`) gathers all
            DistributedOptimizer buffers on DP rank 0 and transforms them into a canonical state
            representation similar to a regular optimizer where each model param corresponds to
            one or more optimizer state tensors of the same shape (possibly different precision).
            During checkpoint load each rank loads a superset of the required state and does
            rank specific flattening and slicing.
        - 'fsdp_dtensor': Sharded state dict where each parameter is a separate
            PyTorch DTensor. This is the default and recommended implementation for the distributed
            optimizer when using the megatron fsdp training.

        Deprecated sharding formats:
        - 'dp_zero_gather_scatter': Naive implementation which reuses gather/scatter from the
            legacy ckpt format. During saving, gathers the parameters state on DP rank 0 and saves
            a ShardedObject with fixed TPxPP structure. During loading, loads the saved data on DP
            rank 0 (None on other ranks). Relies on the parameters scatter done in load_state_dict.
        - 'fully_sharded_model_space': Sharded state dict where each parameter is a separate
            ShardedTensor, which is a flattened subset of the canonical state representation.
            Results in fully parallel save and load without any inter-process communication or
            intermediate buffers/copies.


        Regular state dict parameters are saved on DP rank 0 and loaded on all ranks.
        """
        if sharding_type is not None:
            log_single_rank(
                logger,
                logging.WARNING,
                'DistributedOptimizer.sharded_state_dict parameter `sharding_type`'
                ' is deprecated and will be removed.'
                ' Use `metadata["distrib_optim_sharding_type"] instead`.',
            )
        else:
            sharding_type = (metadata or {}).get(
                'distrib_optim_sharding_type', 'fully_sharded_model_space'
            )

        if is_loading:
            checkpoint_version = (metadata or {}).get('checkpoint_version')
            if checkpoint_version is None:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    "DistributedOptimizer.sharded_state_dict(is_loading=True) was called without "
                    "metadata['checkpoint_version']: the loading template uses the current "
                    f"(version {_FQN_SAFE_DTYPE_KEY_VERSION}) optimizer keys. A checkpoint written "
                    "before that version keeps (param_dtype, grad_dtype) tuples in its keys and "
                    "will fail to load with missing optimizer tensors. Pass the version stored in "
                    "the checkpoint's common state (as load_checkpoint does) to enable the legacy "
                    "key mapping.",
                )
            self._checkpoint_version_for_load = checkpoint_version

        # Handle FSDP DistributedOptimizer States
        if self.ddp_config.use_megatron_fsdp and sharding_type != "fsdp_dtensor":
            raise NotImplementedError(
                f"sharding_type {sharding_type} is not supported with Megatron FSDP."
            )
        if sharding_type == "fsdp_dtensor":
            # Megatron-FSDP custom sharded state dict construction.
            state_dict = self.sharded_param_state_fsdp_dtensor(is_loading)
            return state_dict

        if not is_loading and sharding_type == 'fully_sharded_bucket_space':
            log_single_rank(
                logger,
                logging.WARNING,
                '`fully_sharded_bucket_space` sharding for DistributedOptimizer'
                ' checkpoint is deprecated and will be removed in the future.'
                ' Please switch to `full_sharded_model_space`.',
            )

        state_dict = self.state_dict()
        if sharding_type not in self.checkpoint_fully_reshardable_formats:
            # State dict differs between different model parallel groups
            state_dict = {
                k: ShardedObject(
                    f'optimizer.distributed.dp_group_idx_{self.data_parallel_group_idx}.{k}',
                    v,
                    (1,),
                    (0,),
                    replica_id=(
                        self.distributed_optimizer_instance_id,
                        0,
                        self.data_parallel_group.rank(),
                    ),
                )
                for k, v in state_dict.items()
            }

        if is_loading:
            # Call the distributed optimizer's specialized load_state_dict(),
            # which conditionally skips re-allocating the optimizer's state if
            # already initialized, which in turn reduces memory fragmentation.
            self.load_state_dict(self.state_dict())
        if sharding_type == 'dp_reshardable':
            param_state = self.sharded_param_state_dp_reshardable(
                model_sharded_state_dict, is_loading, metadata
            )
        elif sharding_type == 'dp_zero_gather_scatter':
            # NOTE: this format will be deprecated
            param_state = self.sharded_param_state_dp_zero(
                model_sharded_state_dict, is_loading, metadata
            )
            gc.collect()  # Prevent memory leaks with GC disabled
        elif sharding_type == 'fully_reshardable':
            param_state = self.sharded_param_state_fully_reshardable(
                model_sharded_state_dict, is_loading, metadata
            )
            gc.collect()  # Prevent memory leaks with GC disabled
        elif sharding_type == 'fully_sharded_model_space':
            # NOTE: this format will be deprecated
            param_state = self.sharded_param_state_fs_model_space(
                model_sharded_state_dict, is_loading, metadata
            )
        else:
            raise NotImplementedError(f'Unknown sharding_type: {sharding_type}')

        state_dict['param_state'] = param_state
        state_dict['param_state_sharding_type'] = sharding_type
        # What the param state holds as the master copies of bf16 params
        # (`_param_remainders_in_param_state`). It is kept in the common state, where a
        # checkpoint saved without it still loads (torch DCP fails on a missing ShardedObject).
        # A module whose common state is not saved, as in non-colocated MIMO, loads as such a
        # checkpoint.
        state_dict['param_state_param_remainders'] = self._records_param_remainders()
        return state_dict

    def _param_groups_to_param2group_meta(
        self, param_groups: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Convert a parameter group to a mapping of parameter names to group metadata."""
        param_to_group_meta = {}
        for group in param_groups:
            group_meta = group.copy()
            del group_meta["params"]
            for p in group["params"]:
                param_to_group_meta[self._param_name(p)] = group_meta
        return param_to_group_meta

    def _param2group_meta_to_param_groups(
        self,
        param_to_group_meta: dict[str, Any],
        param_groups: list[dict[str, Any]],
        strict: bool = True,
    ) -> list[dict[str, Any]]:
        """Convert a mapping of parameter names to group metadata to a list of parameter groups."""
        new_param_groups = []
        for group in param_groups:
            new_group = {"params": []}
            for param in group["params"]:
                param_name = self._param_name(param)
                if param_name not in param_to_group_meta:
                    if strict:
                        raise ValueError(
                            f"Parameter {param_name} not found in param_to_group_meta mapping."
                        )
                    continue
                group_meta = param_to_group_meta[param_name]
                new_group_wo_params = new_group.copy()
                del new_group_wo_params["params"]
                if new_group_wo_params and new_group_wo_params != group_meta:
                    error_info = (
                        f"Parameter {param_name} and the parameters in the same group "
                        f"{new_group['params']} have different metadata. Please check "
                        "that whether the checkpoint and current param_groups match. "
                        f"Parameter {param_name} has metadata {group_meta}, "
                        f"while others group metadata is {new_group}."
                    )
                    if strict:
                        raise ValueError(error_info)
                    else:
                        logger.warning(error_info)
                        continue
                new_group["params"].append(param_name)
                new_group.update(group_meta)
            new_param_groups.append(new_group)
        return new_param_groups

    def sharded_param_state_fsdp_dtensor(self, is_loading: bool = False):
        """
        Sharded state dict where each parameter is a separate PyTorch DTensor.
        """
        assert (
            self.ddp_config.use_megatron_fsdp
        ), "fsdp_dtensor sharding type is only supported with Megatron FSDP."

        # Initialize optimizer states with dummy values if loading.
        if is_loading:
            self._init_optimizer_states_with_dummy_values()

        # Get the optimizer's parameter groups in distributed key value format.
        param_to_group_meta = self._param_groups_to_param2group_meta(self.optimizer.param_groups)

        # Remap state to use order indices as keys
        packed_state = {
            (self._param_name(k) if isinstance(k, torch.Tensor) else k): v
            for k, v in self.state.items()
        }

        state_dict = {"state": packed_state, "param_to_group_meta": param_to_group_meta}
        return state_dict

    def sharded_param_state_dp_zero(
        self,
        model_sharded_state_dict: ShardedStateDict,
        is_loading: bool = False,
        metadata: Optional[dict] = None,
    ):
        """Naive implementation which reuses gather/scatter from the legacy ckpt format.

        During saving, gathers the parameters state on DP rank 0 and saves a ShardedObject
        with fixed TPxPP structure. During loading, loads the saved data on DP rank 0
        (None on other ranks). Relies on the parameters scatter done in load_state_dict.
        """
        if is_loading:
            param_state_data = None
        else:
            if self.distributed_optimizer_instance_id == 0:
                # Gather on rank 0
                param_state_data = self.get_parameter_state_dp_zero(use_gloo_comm=False)

        if self.data_parallel_group.rank() == 0 and self.distributed_optimizer_instance_id == 0:
            # Fixed TPxPP. Save on DP rank 0 only
            param_state = ShardedObject(
                f'optimizer.distributed.dp_group_idx_{self.data_parallel_group_idx}.param_state',
                param_state_data,  # pylint: disable=E0606
                (1,),
                (0,),
            )
        else:
            # DP ranks > 0 don't save. During loading, the param_state needs to be None.
            param_state = LocalNonpersistentObject(None)

        return param_state

    def sharded_param_state_fully_reshardable(
        self,
        model_sharded_state_dict: ShardedStateDict,
        is_loading: bool = False,
        metadata: Optional[dict] = None,
    ):
        """Exchange based format in model space representation.

        `fully_reshardable` format involves gathering the tensors on DP rank 0 during save.
        Flat DistOpt buffers are unflattened and reshaped into model param like sizes.
        This results in a state dict similar to a regular optimizer one, where each
        param of shape (X, Y, Z) has corresponding 'param' and optimizer state
        tensors (e.g., 'exp_avg', 'exp_avg_sq') of shape (X, Y, Z) in the optimizer state dict.

        During loading there is no data exchange - each rank requests to load the whole
        state dict (and flattens and trims the tensors afterwards). It is recommended
        to use fully parallel loading which will parallelize the load and avoid duplicated
        read from storage.

        Args:
            model_sharded_state_dict (ShardedStateDict): model sharded state dict
            is_loading (bool, optional): Whether the optimizer sharded state dict
                is used for loading or saving. Defaults to False.
            metadata (dict, optional): metadata passed to sharded_state_dict method.
                Allows some detailed control over the sharded state dict creation with
                `distrib_optim_fully_reshardable_mem_efficient` flag which enables memory
                efficient exchange. By default (False), data will be all_gathered with NCCL
                to all ranks which allows to further parallelize the save and load, but can
                use more memory. In memory efficient version (True) data is gather with Gloo
                and returned only on DP rank 0 (which prevent save/load parallelization along DP).
                The checkpoint storage structure can differ between those two flags, but from
                MCore perspective they are interchangeable.

        Returns:
            ShardedStateDict or None: optimizer sharded state dict if memory efficient mode is off
                (see flag `distrib_optim_fully_reshardable_mem_efficient` explanation above)
                or during checkpoint loading (`is_loading`). Otherwise, the sharded state dict
                is returned only on DP rank 0 (None on other ranks).
        """
        if metadata.get('distrib_optim_fully_reshardable_mem_efficient', False):
            use_gloo_comm = True
            return_on_all_ranks = False
        else:
            use_gloo_comm = False
            return_on_all_ranks = True
        dp_zero_state_dict = self.get_parameter_state_dp_zero(
            use_gloo_comm=use_gloo_comm,
            empty_data=is_loading,
            return_on_all_ranks=return_on_all_ranks or is_loading,
        )

        param_to_sharded_metadata = {}
        model_sharded_state_dict, _ = extract_sharded_tensors_and_factories(
            model_sharded_state_dict
        )
        for sh_base in nested_values(model_sharded_state_dict):
            param_to_sharded_metadata[get_checkpoint_parameter_id(sh_base.data)] = sh_base

        prefix = 'optimizer.state'
        model_space_state = {}
        param_idx = 0

        if dp_zero_state_dict is None:
            return None

        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            buffer = self.buffers[gbuf_idx]
            assert len(gbuf_range_maps) == 1, "single dtype supported, for now."
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                world_tensors = dp_zero_state_dict[gbuf_idx][dtype]
                world_tensor_keys = world_tensors.keys()
                # Note: for NVFP4, param_index_map uses unpacked (full numel)
                # offsets, which is correct here since optimizer states
                # (fp32_param, exp_avg, exp_avg_sq) are in unpacked space.

                # Compute cumulative bucket-end padding stripped before each bucket.
                # world_tensors has bucket-end padding stripped, but param_index_map
                # indices include bucket-end padding. We need to adjust indices.
                cumulative_padding_stripped = [0]  # For bucket 0, no prior padding stripped
                for bucket in buffer.buckets[:-1]:  # All but last bucket
                    bucket_padding = bucket.grad_data.numel() - bucket.numel_unpadded
                    cumulative_padding_stripped.append(
                        cumulative_padding_stripped[-1] + bucket_padding
                    )

                for model_param, (
                    param_world_start,
                    param_world_end,
                    bucket_id,
                ) in buffer.param_index_map.items():
                    try:
                        sharded_metadata = param_to_sharded_metadata[id(model_param)]
                    except KeyError as e:
                        raise ValueError(
                            f"Model param {model_param} not in model_sharded_state_dict."
                            f" Hint: {KEEP_VARS_HINT}"
                        ) from e
                    assert (
                        sharded_metadata.flattened_range is None
                    ), f"Flattened model tensor not supported ({sharded_metadata})"

                    # Note: replica_id is exactly the same as in the model param
                    replica_id = sharded_metadata.replica_id

                    # Adjust indices to account for stripped bucket-end padding.
                    # param_world_start/end are indices in the buffer (with padding),
                    # but world_tensors has the bucket-end padding stripped.
                    padding_adjustment = cumulative_padding_stripped[bucket_id]
                    adjusted_start = param_world_start - padding_adjustment
                    adjusted_end = param_world_end - padding_adjustment

                    tensors = {}
                    for state_key in world_tensor_keys:
                        if state_key in ('step', 'numel_unpadded', 'param_remainders'):
                            # The optimizer state of STEP is handled
                            # specifically and is read from param_groups.
                            # Numel unpadded is not needed, nor what "param" holds.
                            continue
                        assert adjusted_end <= world_tensors[state_key].numel(), (
                            f"'{sharded_metadata.key}' range [{adjusted_start}, {adjusted_end})"
                            f" runs past the coalesced buffer"
                            f" ({world_tensors[state_key].numel()} elements);"
                            f" bucket-padding adjustment is wrong."
                        )
                        state_ten = world_tensors[state_key][adjusted_start:adjusted_end]

                        assert len(state_ten) == (param_world_end - param_world_start), (
                            len(state_ten),
                            param_world_end - param_world_start,
                        )
                        state_ten = state_ten.reshape(sharded_metadata.data.shape)
                        replace_kwargs = dict(
                            key=f'{prefix}.{state_key}.{sharded_metadata.key}',
                            data=state_ten,
                            dtype=state_ten.dtype,
                            replica_id=replica_id,
                        )
                        if isinstance(sharded_metadata, ShardedTensorFactory):
                            replace_kwargs.pop('dtype')
                        tensors[state_key] = replace(sharded_metadata, **replace_kwargs)
                        tensors[state_key].validate_metadata_integrity()
                    model_space_state[param_idx] = tensors
                    param_idx += 1

        return model_space_state

    def sharded_param_state_dp_reshardable(
        self,
        model_sharded_state_dict: ShardedStateDict,
        is_loading: bool = False,
        metadata: Optional[dict] = None,
    ):
        """Sharded state dict where each noncontiguous buffer is a separate ShardedTensor.

        Results in fully parallel save and load without any inter-process
        communication or intermediate buffers/copies.

        Stores optimizer state in the format that corresponds to the internal Distributed
        Optimizer format, i.e. in buckets. Each buckets consists of state parameters and
        potentially some padding:
        - intra-param padding
        - param 1
        - intra-param padding
        - param 2
        - intra-param padding
        - param ...
        - intra-param padding
        - param N
        - intra-param padding
        - bucket padding to some DP multiple

        Different buckets are assigned a different ShardedTensor key. Within each bucket,
        each param and each padding above is represented with a different ShardedTensor object
        sharing the same key (so, corresponding to the same tensor in the checkpoint).

        For checkpointing, we include the intra-param padding for correctness
        but we must discard the last padding to DP multiple, because that might
        change during DP resharding - we want the checkpoint tensor to always have size
        `gbuf_world_numel_unpadded` which means everything except for the last padding above.
        """
        data_parallel_rank = self.data_parallel_group.rank()
        data_parallel_world_size = self.data_parallel_group.size()

        state = self.get_parameter_state_dp_reshardable()
        # per_bucket_numel metadata is saved separately for each TPxPP domain.
        for per_bucket_key in ('per_bucket_numel', 'per_bucket_numel_unpadded'):
            key = (
                f'optimizer.distributed.dp_group_idx_{self.data_parallel_group_idx}'
                f'.{per_bucket_key}'
            )
            state[per_bucket_key] = ShardedObject(
                key,
                state[per_bucket_key],
                (1,),
                (0,),
                replica_id=(self.distributed_optimizer_instance_id, 0, data_parallel_rank),
            )

        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for dtype, gbuf_range_map_for_all_buckets in state[gbuf_idx].items():
                for bucket_idx, bucket_state in enumerate(gbuf_range_map_for_all_buckets):
                    # Compute local DP contiguous shard's size.
                    gbuf_world_numel_unpadded = (
                        self.buffers[gbuf_idx].buckets[bucket_idx].numel_unpadded
                    )
                    gbuf_world_numel = self.buffers[gbuf_idx].buckets[bucket_idx].grad_data.numel()
                    assert gbuf_world_numel_unpadded <= gbuf_world_numel
                    assert gbuf_world_numel % data_parallel_world_size == 0
                    gbuf_local_numel = gbuf_world_numel // data_parallel_world_size

                    sharded_bucket_key = (
                        f'optimizer.distributed.dp_group_idx_{self.data_parallel_group_idx}'
                        f'.gbuf_idx_{gbuf_idx}.dtype_{dtype}.bucket_idx_{bucket_idx}'
                    )

                    # A highly padded bucket can assign a DP rank only trailing padding.
                    # Trailing bucket padding is deliberately excluded from the checkpoint,
                    # so that rank has no optimizer state to contribute. An empty shard that
                    # intersects the unpadded payload is still a real coverage error.
                    if not bucket_state:
                        assert _is_trailing_padding_only_shard(
                            data_parallel_rank, gbuf_local_numel, gbuf_world_numel_unpadded
                        ), 'empty bucket intersects unpadded optimizer state'
                        continue

                    # Insert padding between parameter tensors to ensure full coverage as needed.
                    all_pad_tensors = {}
                    for i in range(-1, len(bucket_state)):
                        if i == len(bucket_state) - 1:
                            # Include intra-bucket padding, but exclude the tail
                            # used only to divide the buffer across DP ranks.
                            next_param_start = max(
                                0,
                                min(
                                    gbuf_local_numel,
                                    gbuf_world_numel_unpadded
                                    - data_parallel_rank * gbuf_local_numel,
                                ),
                            )
                        else:
                            next_param_start = bucket_state[i + 1]['gbuf_local_start']
                        if i == -1:
                            # Potential padding at the front
                            cur_param_end = 0
                        else:
                            cur_param_end = bucket_state[i]['gbuf_local_end']
                        world_param_end = data_parallel_rank * gbuf_local_numel + cur_param_end
                        # Insert padding if there is a gap between next param,
                        # but not exceeding unpadded gbuf size
                        if (
                            next_param_start != cur_param_end
                            and world_param_end < gbuf_world_numel_unpadded
                        ):
                            pad_tensors = {
                                k: torch.empty(
                                    next_param_start - cur_param_end, dtype=v.dtype, device=v.device
                                )
                                for k, v in bucket_state[i].items()
                                if isinstance(v, torch.Tensor)
                            }
                            all_pad_tensors[i + 1] = {
                                **pad_tensors,
                                'gbuf_local_start': cur_param_end,
                                'gbuf_local_end': next_param_start,
                                'padding': True,
                            }

                    # Insert from end so that insertion positions are still correct.
                    indices_to_insert = sorted(list(all_pad_tensors.keys()))
                    for index_to_insert in reversed(indices_to_insert):
                        bucket_state.insert(index_to_insert, all_pad_tensors[index_to_insert])

                    # Each tensor is mapped to a slice
                    # of a DP-local shard of size `gbuf_local_numel`.
                    for bucket_params_idx in range(len(bucket_state)):
                        tensors = bucket_state[bucket_params_idx]
                        gbuf_local_start = tensors.pop('gbuf_local_start')
                        gbuf_local_end = tensors.pop('gbuf_local_end')
                        if 'padding' not in tensors:
                            tensors['padding'] = False

                        for key in tensors:
                            if key == 'padding':
                                tensors[key] = LocalNonpersistentObject(tensors[key])
                                continue
                            if key == 'step':
                                # The optimizer state of STEP is a 0-dim tensor and is handled
                                # separately via param_groups, not as part of the gradient buffer.
                                tensors[key] = LocalNonpersistentObject(tensors[key])
                                continue
                            assert tensors[key].shape == (gbuf_local_end - gbuf_local_start,), (
                                tensors[key].shape,
                                gbuf_local_start,
                                gbuf_local_end,
                            )

                            tensors[key] = ShardedTensor(
                                f'{sharded_bucket_key}.{key}',
                                tensors[key],
                                tensors[key].dtype,
                                tensors[key].shape,
                                (gbuf_world_numel_unpadded,),
                                (data_parallel_rank * gbuf_local_numel + gbuf_local_start,),
                                axis_fragmentations=None,
                                flattened_range=None,
                                allow_shape_mismatch=False,
                                replica_id=(self.distributed_optimizer_instance_id, 0, 0),
                            )
        if is_loading:
            self._back_compat_normalize_loaded_dtype_keys(
                state,
                checkpoint_version=(metadata or {}).get('checkpoint_version'),
                legacy_grad_dtypes=(metadata or {}).get('legacy_grad_dtypes'),
            )
        return state

    def sharded_param_state_fs_model_space(
        self,
        model_sharded_state_dict: ShardedStateDict,
        is_loading: bool = False,
        metadata: Optional[dict] = None,
    ):
        """Sharded state dict where each buffer is mapped to corresponding model param.

        In this approach the optimizer state tensors are directly related to model parameters
        by linking them with metadata from `model_sharded_state_dict`.
        This will allow changing TP and PP while using DistOpt (as with other optimizers).
        """

        param_to_sharded_metadata = {}
        model_sharded_state_dict, _ = extract_sharded_tensors_and_factories(
            model_sharded_state_dict
        )
        for sh_base in nested_values(model_sharded_state_dict):
            param_to_sharded_metadata[get_checkpoint_parameter_id(sh_base.data)] = sh_base

        prefix = 'optimizer.state'
        state = {}

        # Not stored in the checkpoint, used only to identify params in
        # `sharded_param_state_fs_model_space`.
        def _get_param_state_sharded_tensors(model_param, item_slice):
            # Main param & optimizer states.
            tensors = self._get_main_param_and_optimizer_states(model_param)
            tensors["fp32_param"] = tensors.pop("param")

            # Match optimizer parameter with model ShardedTensor (or
            # ShardedTensorFactory).
            try:
                sharded_metadata = param_to_sharded_metadata[id(model_param)]
            except KeyError as e:
                raise ValueError(
                    f"Model param {model_param} not in model_sharded_state_dict"
                    f" Hint: {KEEP_VARS_HINT}"
                ) from e

            # Set DP corresponding replica_id coordinate to 0.
            assert (
                len(sharded_metadata.replica_id) == 3
            ), f'Expected replica_id format (PP, TP, DP), got: {sharded_metadata}'
            replica_id = (*sharded_metadata.replica_id[:2], self.distributed_optimizer_instance_id)

            # Instantiate ShardedTensor (or ShardedTensorFactory) for optimizer
            # params.
            for state_key, state_ten in tensors.items():
                if state_key == 'step':
                    # Note that step is a 0-dim tensor, unlike other
                    # states have the same size as the parameter.
                    # The optimizer state of STEP is handled
                    # specifically and is read from param_groups.
                    continue
                replace_kwargs = dict(
                    key=f'{prefix}.{state_key}.{sharded_metadata.key}',
                    data=state_ten,
                    dtype=state_ten.dtype,
                    flattened_range=item_slice,
                    replica_id=replica_id,
                )
                if isinstance(sharded_metadata, ShardedTensorFactory):
                    replace_kwargs.pop('dtype')
                tensors[state_key] = replace(sharded_metadata, **replace_kwargs)
                tensors[state_key].validate_metadata_integrity()
            return tensors

        # Not stored in the checkpoint, used only to identify params in
        # `sharded_param_state_fs_model_space`.
        param_idx = 0
        for gbuf_range_maps in self.gbuf_ranges:
            for gbuf_range_map_for_all_buckets in gbuf_range_maps.values():
                for gbuf_range_map in gbuf_range_map_for_all_buckets:
                    for model_param, param_range_map in gbuf_range_map["param_map"].items():
                        param_range = param_range_map['param']
                        tensors = _get_param_state_sharded_tensors(
                            model_param, slice(param_range.start, param_range.end)
                        )
                        state[param_idx] = tensors
                        param_idx += 1
        return state

    @_main_param_load(fp32_param_states=False)
    def load_parameter_state_from_dp_reshardable(self, state_dict, *, param_remainders=None):
        """Loads the parameter state from an internal representation.

        Inverse of the `get_parameter_state_dp_reshardable` method.

        `param_remainders` is what the checkpoint records its "param" states of bf16 params hold
        (`_param_remainders_in_param_state`), None where it records nothing.
        """
        self._load_in_progress.param_remainders = param_remainders
        data_parallel_rank = self.data_parallel_group.rank()
        data_parallel_world_size = self.data_parallel_group.size()

        if state_dict is not None and "per_bucket_numel_unpadded" in state_dict:
            per_bucket_numel_unpadded_in_checkpoint = state_dict["per_bucket_numel_unpadded"]
            assert self.per_bucket_numel_unpadded == per_bucket_numel_unpadded_in_checkpoint, (
                f"Number of unpadded elements in each bucket need to be the same in current run "
                f"({self.per_bucket_numel_unpadded}) and checkpoint "
                f"({per_bucket_numel_unpadded_in_checkpoint})"
            )

        params_and_tensors = []
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            assert len(gbuf_range_maps) == 1, "single dtype supported, for now."
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    if not gbuf_range_map["param_map"]:
                        bucket = self.buffers[gbuf_idx].buckets[bucket_idx]
                        gbuf_world_numel = bucket.grad_data.numel()
                        assert gbuf_world_numel % data_parallel_world_size == 0
                        assert _is_trailing_padding_only_shard(
                            data_parallel_rank,
                            gbuf_world_numel // data_parallel_world_size,
                            bucket.numel_unpadded,
                        ), 'empty bucket intersects unpadded optimizer state'
                        continue
                    bucket_state = state_dict[gbuf_idx][dtype][bucket_idx]
                    bucket_state = [
                        bucket_state_elem
                        for bucket_state_elem in bucket_state
                        if not bucket_state_elem['padding']
                    ]

                    assert len(bucket_state) == len(gbuf_range_map["param_map"]), (
                        len(bucket_state),
                        len(gbuf_range_map["param_map"]),
                    )
                    for src_tensors, (model_param, param_range_map) in zip(
                        bucket_state, gbuf_range_map["param_map"].items()
                    ):
                        # Main param & optimizer states.
                        params_and_tensors.append((model_param, src_tensors))

        self._set_states_of_params(lambda: params_and_tensors)
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer._sync_hdo_state_to_sub_optimizers()

    @torch.no_grad()
    @_main_param_load(fp32_param_states=False)
    def load_parameter_state_from_fs_model_space(self, state_dict, *, param_remainders=None):
        """Loads the parameter state from a "model space" representation.

        Inverse of the `sharded_param_state_fs_model_space` method.

        `param_remainders` is what the checkpoint records its "param" states of bf16 params hold
        (`_param_remainders_in_param_state`), None where it records nothing.
        """
        self._load_in_progress.param_remainders = param_remainders

        param_idx = 0  # matching order with `sharded_param_state_fs_model_space`
        params_and_tensors = []
        for gbuf_range_maps in self.gbuf_ranges:
            for gbuf_range_map_for_all_buckets in gbuf_range_maps.values():
                for gbuf_range_map in gbuf_range_map_for_all_buckets:
                    for model_param, param_range_map in gbuf_range_map["param_map"].items():
                        src_tensors = {}
                        for k, v in state_dict[param_idx].items():
                            if k == "step":
                                # Handle torch Adam "step" state separately.
                                continue
                            if k == "fp32_param":
                                src_tensors["param"] = v
                            else:
                                src_tensors[k] = v
                        params_and_tensors.append((model_param, src_tensors))
                        param_idx += 1
        self._set_states_of_params(lambda: params_and_tensors)
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer._sync_hdo_state_to_sub_optimizers()

    @classmethod
    def _update_legacy_world_tensors(cls, old_tensors, new_numels):
        '''Reshard buckets (where each bucket is a tensor) to new target
        numels, where the total numel remains the same.'''

        old_total = sum([t.numel() for t in old_tensors])
        new_total = sum(new_numels)

        assert old_total == new_total

        unified_tensor = torch.cat(old_tensors, dim=0)

        new_tensors = []
        start_idx = 0
        for new_numel in new_numels:
            new_tensors.append(unified_tensor[start_idx : (start_idx + new_numel)])
            start_idx += new_numel

        return new_tensors

    def load_parameter_state_from_dp_zero_legacy(self, state_dict):
        """Load parameter state (i.e., parameter & optimizer tensors) from DP 0 rank,
        using the legacy checkpoint format as described below.

        The difference between this method and `load_parameter_state_from_dp_zero_modern()`
        is that this method is used for updating the format of checkpoints that
        were saved using code from before Feb 13, 2024. Starting on this date, a
        new format was used (i.e., different format for the parameter mapping and
        bucket sharding).

        Use arg `--ckpt-convert-update-legacy-dist-opt-format` to call this
        method, along with `--ckpt-convert-format` and `--ckpt-convert-save` to
        update a legacy-format checkpoint to the modern format.
        """

        # Data parallelism variables.
        assert self.data_parallel_group_gloo is not None
        data_parallel_world_size = self.data_parallel_group_gloo.size()
        data_parallel_rank = self.data_parallel_group_gloo.rank()
        data_parallel_group_gloo = self.data_parallel_group_gloo
        data_parallel_global_ranks = torch.distributed.get_process_group_ranks(
            self.data_parallel_group_gloo
        )

        # Scatter tensors to all DP ranks.
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                if data_parallel_rank == 0:
                    buffer_numel_unpadded = self.buffers[gbuf_idx].numel_unpadded
                    model_numels = [b.numel_unpadded for b in self.buffers[gbuf_idx].buckets]
                    checkpoint_numels = [
                        t.numel() for t in state_dict[gbuf_idx][torch.float32]["param"]
                    ]
                    assert sum(model_numels) == sum(checkpoint_numels)
                for key in ("param",) + self.optimizer_state_keys:
                    legacy_world_tensors = None
                    if data_parallel_rank == 0:
                        legacy_world_tensors = self._update_legacy_world_tensors(
                            state_dict[gbuf_idx][torch.float32][key],
                            [
                                self.buffers[gbuf_idx].buckets[bi].numel_unpadded
                                for bi in range(len(gbuf_range_map_for_all_buckets))
                            ],
                        )
                    offset_in_world_tensors = 0
                    for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                        # Compute local DP contiguous shard's size.
                        gbuf_world_numel = (
                            self.buffers[gbuf_idx].buckets[bucket_idx].grad_data.numel()
                        )
                        assert gbuf_world_numel % data_parallel_world_size == 0
                        gbuf_local_numel = gbuf_world_numel // data_parallel_world_size
                        gbuf_world_numel_unpadded = (
                            self.buffers[gbuf_idx].buckets[bucket_idx].numel_unpadded
                        )
                        assert gbuf_world_numel_unpadded <= gbuf_world_numel

                        # Contiguous local shards (received from DP rank 0).
                        recv_tensor = torch.zeros(
                            (gbuf_local_numel,), dtype=torch.float32, device="cpu"
                        )

                        # Scatter tensor list.
                        if data_parallel_rank == 0:

                            start = offset_in_world_tensors
                            end = offset_in_world_tensors + gbuf_world_numel_unpadded

                            world_tensor = legacy_world_tensors[bucket_idx]
                            assert (
                                world_tensor.numel() == gbuf_world_numel_unpadded
                            ), "%d vs. %d." % (world_tensor.numel(), gbuf_world_numel_unpadded)
                            offset_in_world_tensors += gbuf_world_numel_unpadded

                            # Pad world_tensor to gbuf_world_numel. Don't pad at the front,
                            # pad at the back.
                            world_tensor = torch.nn.functional.pad(
                                world_tensor, (0, gbuf_world_numel - gbuf_world_numel_unpadded)
                            )
                            assert world_tensor.numel() == gbuf_world_numel
                            gbuf_start_idxs = list(range(0, gbuf_world_numel, gbuf_local_numel))
                            send_tensors = [
                                world_tensor[i : (i + gbuf_local_numel)] for i in gbuf_start_idxs
                            ]
                        else:
                            send_tensors = None

                        # Scatter.
                        torch.distributed.scatter(
                            recv_tensor,
                            send_tensors,
                            data_parallel_global_ranks[0],
                            data_parallel_group_gloo,
                        )

                        # Copy local contiguous shards to param/optim shards.
                        for model_param, param_range_map in gbuf_range_map["param_map"].items():

                            # Main param & optimizer states.
                            group_index, group_order = self.model_param_group_index_map[model_param]
                            main_param = self.optimizer.param_groups[group_index]["params"][
                                group_order
                            ]
                            if key == "param":
                                tensor_to_copy_into = main_param
                            else:
                                optim_state = self.optimizer.state[main_param]
                                tensor_to_copy_into = optim_state[key]

                            # Copy states into contiguous shard.
                            gbuf_local_start = param_range_map["gbuf_local"].start
                            gbuf_local_end = param_range_map["gbuf_local"].end
                            tensor_to_copy_into.data.copy_(
                                recv_tensor[gbuf_local_start:gbuf_local_end]
                            )
                            if key == "param" and isinstance(self.optimizer, HybridDeviceOptimizer):
                                # Legacy conversion also needs the FP32 owner copy;
                                # the model/main parameter alone can be lower precision.
                                master = self.optimizer.state[main_param].get("master_param")
                                if master is not None:
                                    master.copy_(recv_tensor[gbuf_local_start:gbuf_local_end])

        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer._sync_hdo_state_to_sub_optimizers()

    def load_parameter_state_from_dp_zero(self, state_dict, *, update_legacy_format=False):
        """Load parameter state (i.e., parameter & optimizer tensors) from DP 0 rank,
        using the new checkpoint format with coalesced state across buckets.

        This method performs the reverse of get_parameter_state_dp_zero():
        - Scatter contiguous buffers from DP rank 0 to each DP rank (each DP
          rank receives its relevant subset of the world buffers).
        - For each DP rank, copy param & optimizer shards from contiguous CPU
          buffers. (e.g., one buffer each for main_param, exp_avg, and
          exp_avg_sq).
        """
        # Selectively load from a legacy checkpoint. The legacy format was used
        # prior to Feb 13, 2024.
        if update_legacy_format:
            return self.load_parameter_state_from_dp_zero_legacy(state_dict)
        self._load_parameter_state_from_dp_zero(state_dict)

    @_main_param_load(fp32_param_states=True)
    def _load_parameter_state_from_dp_zero(self, state_dict):
        """`load_parameter_state_from_dp_zero` from the current format, a load of main params; the
        legacy loader copies the states itself."""
        # Data parallelism variables.
        assert self.data_parallel_group_gloo is not None
        data_parallel_world_size = self.data_parallel_group_gloo.size()
        data_parallel_rank = self.data_parallel_group_gloo.rank()
        data_parallel_group_gloo = self.data_parallel_group_gloo
        data_parallel_global_ranks = torch.distributed.get_process_group_ranks(
            self.data_parallel_group_gloo
        )
        self._load_in_progress.param_remainders = self._param_remainders_in_dp_zero_state(
            state_dict, data_parallel_rank, data_parallel_global_ranks[0]
        )

        if data_parallel_rank == 0:
            # Do nothing if "--fp8-param-gather" is not used.
            self.split_state_dict_if_needed(state_dict)

        # Scatter tensors to all DP ranks.
        recv_tensors = {}
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                if data_parallel_rank == 0:
                    buffer_numel_unpadded = self.buffers[gbuf_idx].numel_unpadded
                    checkpoint_numel_unpadded = state_dict[gbuf_idx][dtype]["numel_unpadded"]
                    assert buffer_numel_unpadded == checkpoint_numel_unpadded, (
                        f"Number of unpadded elements must be same in current run "
                        f"({buffer_numel_unpadded}) and checkpoint ({checkpoint_numel_unpadded})"
                    )
                for key in ("param",) + self.optimizer_state_keys:
                    offset_in_world_tensors = 0
                    for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                        # Compute local DP contiguous shard's size.
                        gbuf_world_numel = (
                            self.buffers[gbuf_idx].buckets[bucket_idx].grad_data.numel()
                        )
                        assert gbuf_world_numel % data_parallel_world_size == 0
                        gbuf_local_numel = gbuf_world_numel // data_parallel_world_size
                        gbuf_world_numel_unpadded = (
                            self.buffers[gbuf_idx].buckets[bucket_idx].numel_unpadded
                        )
                        assert gbuf_world_numel_unpadded <= gbuf_world_numel

                        # Contiguous local shards (received from DP rank 0).
                        recv_tensor = torch.zeros(
                            (gbuf_local_numel,), dtype=torch.float32, device="cpu"
                        )

                        # Scatter tensor list.
                        if data_parallel_rank == 0:
                            world_tensors = state_dict[gbuf_idx][dtype][key]

                            start = offset_in_world_tensors
                            end = offset_in_world_tensors + gbuf_world_numel_unpadded
                            assert 0 <= start < end <= world_tensors.numel()
                            world_tensor = world_tensors[start:end]
                            offset_in_world_tensors += gbuf_world_numel_unpadded

                            # Pad world_tensor to gbuf_world_numel. Don't pad at the front,
                            # pad at the back.
                            world_tensor = torch.nn.functional.pad(
                                world_tensor, (0, gbuf_world_numel - gbuf_world_numel_unpadded)
                            )
                            assert world_tensor.numel() == gbuf_world_numel
                            gbuf_start_idxs = list(range(0, gbuf_world_numel, gbuf_local_numel))
                            send_tensors = [
                                world_tensor[i : (i + gbuf_local_numel)] for i in gbuf_start_idxs
                            ]
                        else:
                            send_tensors = None

                        # Scatter.
                        torch.distributed.scatter(
                            recv_tensor,
                            send_tensors,
                            data_parallel_global_ranks[0],
                            data_parallel_group_gloo,
                        )

                        for model_param, param_range_map in gbuf_range_map["param_map"].items():
                            # Copy states into contiguous shard.
                            gbuf_local_start = param_range_map["gbuf_local"].start
                            gbuf_local_end = param_range_map["gbuf_local"].end
                            if model_param not in recv_tensors:
                                recv_tensors[model_param] = {}
                            recv_tensors[model_param][key] = recv_tensor[
                                gbuf_local_start:gbuf_local_end
                            ]

        self._set_states_of_params(recv_tensors.items)

        # ChainedOptimizer's legacy loader calls this method directly, bypassing
        # load_state_dict. Refresh the child owners only after every shard is loaded.
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer._sync_hdo_state_to_sub_optimizers()

    @torch.no_grad()
    @_main_param_load(fp32_param_states=True)
    def load_parameter_state_from_fully_reshardable(
        self, state_dict: dict, *, param_remainders: Optional[bool] = None
    ):
        """Load counterpart of sharded_param_state_fully_reshardable.

        Iterates over the `state_dict` tensors (in the same order as
        `sharded_param_state_fully_reshardable` which determines the state dict tensors
        order), flattens and trims them according to local param ranges.

        Args:
            state_dict (dict): loaded optimizer state dict
            param_remainders (bool, optional): what the checkpoint records its "param" states of
                bf16 params hold (`_param_remainders_in_param_state`), None where it records
                nothing.
        """
        self._load_in_progress.param_remainders = param_remainders

        def states():
            param_idx = -1
            for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
                assert len(gbuf_range_maps) == 1, "single dtype supported, for now."
                for gbuf_range_map_for_all_buckets in gbuf_range_maps.values():
                    all_buckets_param_range_map = ChainMap(
                        *(
                            gbuf_range_map["param_map"]
                            for gbuf_range_map in gbuf_range_map_for_all_buckets
                        )
                    )
                    # We only need locally tracked params, but we must match iteration order
                    # (`param_idx`) with `sharded_param_state_fully_reshardable` order
                    for model_param, (param_world_start, param_world_end, _) in self.buffers[
                        gbuf_idx
                    ].param_index_map.items():
                        param_idx += 1  # increment even if skip param update
                        if model_param not in all_buckets_param_range_map:
                            continue
                        param_range_map = all_buckets_param_range_map[model_param]
                        src_tensors = {}
                        for k, v in state_dict[param_idx].items():
                            if k == "step":
                                # Handle torch Adam "step" state separately.
                                continue
                            v_flat = v.flatten()
                            v_flat = v_flat[
                                param_range_map["param"].start : param_range_map["param"].end
                            ]
                            assert (
                                len(v_flat)
                                == param_range_map["param"].end - param_range_map["param"].start
                            ), (len(v_flat), param_range_map["param"])
                            if k == "fp32_param":
                                src_tensors["param"] = v_flat
                            else:
                                src_tensors[k] = v_flat
                        yield model_param, src_tensors

        self._set_states_of_params(states)
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer._sync_hdo_state_to_sub_optimizers()

    def _param_remainders_in_dp_zero_state(self, state_dict, data_parallel_rank, source_rank):
        """What a state that `get_parameter_state_dp_zero` gathered, which DP rank 0 alone holds,
        records its "param" states hold (`_MainParamLoad.param_remainders`): False where it
        records the fp32 main weights, None where it was saved before it recorded that, under
        `store_param_remainders` with the int16 remainders cast to fp32 in their place. DP rank 0
        tells the other DP ranks. Only bf16 params read it, and an optimizer without them, alike
        on every DP rank, skips the broadcast."""
        if not self._has_bf16_buffers():
            return None
        recorded = torch.zeros(1, dtype=torch.int32)
        if data_parallel_rank == 0:
            recorded[0] = all(
                dtype_state.get("param_remainders") is False
                for key, gbuf_state in state_dict.items()
                if key != "buckets_coalesced"
                for dtype_state in gbuf_state.values()
            )
        torch.distributed.broadcast(recorded, source_rank, group=self.data_parallel_group_gloo)
        return False if recorded.item() else None

    def split_state_dict_if_needed(self, state_dict):
        """Check that a dp_zero parameter state matches this run's parameter-buffer layout.

        A dp_zero checkpoint stores one flat tensor per parameter buffer, laid out with the
        bucketing and padding of the run that saved it. Quantized parameters (fp8 / fp4 param
        gather) live in their own torch.uint8 buffers, and an FP4 model whose quant_recipe gives
        some linears MXFP8 parameters has two of them (NVFP4 and MXFP8).

        A checkpoint saved without quantized param storage keeps the quantized params and the
        high-precision params in one buffer, and is split into this run's buffers when the run has
        a single quantized buffer. With several quantized buffers, or when the checkpoint's buffers
        differ in another way (for example NVFP4 experts but BF16 non-expert linears), the flat
        tensors cannot be split: the per-parameter padding of the saving run is not recorded.
        Such checkpoints must be loaded with a resharding format (dp_reshardable or
        fully_reshardable), which store the state per parameter.
        """
        if not any(buffer.param_dtype == torch.uint8 for buffer in self.buffers):
            return

        checkpoint_layout = sorted(
            (key, tuple(sorted(state_dict[key].keys())))
            for key in state_dict.keys()
            if key != 'buckets_coalesced'
        )
        run_layout = sorted(
            (gbuf_idx, tuple(sorted(gbuf_range_maps.keys())))
            for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges)
        )
        if checkpoint_layout == run_layout:
            return

        # A checkpoint saved without quantized param storage keeps the quantized params and the
        # high-precision params in one buffer; it can be split into a run with a single quantized
        # buffer, whose params the checkpoint's buffer layout identifies. With several quantized
        # buffers (e.g. NVFP4 and MXFP8) the split is ambiguous, and a checkpoint that already
        # holds quantized buffers differs in some other way.
        saved_has_quantized_buffer = any(
            isinstance(dtype, str) and dtype.startswith('param_torch:uint8')
            for _, dtypes in checkpoint_layout
            for dtype in dtypes
        )
        if (
            sum(buffer.param_dtype == torch.uint8 for buffer in self.buffers) != 1
            or saved_has_quantized_buffer
        ):
            raise ValueError(
                "The dp_zero optimizer checkpoint was saved with a different parameter-buffer "
                f"layout ({checkpoint_layout}) than this run ({run_layout}), e.g. with a different "
                "fp8/fp4 param gather setting or different quantized parameter formats. Load it "
                "with a resharding distributed-optimizer checkpoint format (dp_reshardable or "
                "fully_reshardable) instead."
            )

        fp8_gbuf_indices = [
            gbuf_idx
            for gbuf_idx in range(len(self.gbuf_ranges))
            if self._is_distopt_quantized_param(self.buffers[gbuf_idx].params[0])
        ]
        dtype_to_gbuf_idx = {}
        for key in state_dict.keys():
            if key != 'buckets_coalesced':
                for dtype in state_dict[key].keys():
                    assert dtype not in dtype_to_gbuf_idx
                    dtype_to_gbuf_idx[dtype] = key

        # 1. Replace the gbuf_idx in the checkpoint with the new gbuf_idx.
        # 2. Copy the non-tensor data (i.e., the "buckets_coalesced") to `new_state_dict`.
        new_state_dict = {'buckets_coalesced': state_dict['buckets_coalesced']}
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for dtype, _ in gbuf_range_maps.items():
                if not self._is_distopt_quantized_param(self.buffers[gbuf_idx].params[0]):
                    new_state_dict[gbuf_idx] = state_dict[dtype_to_gbuf_idx[dtype]]

        for fp8_gbuf_idx in fp8_gbuf_indices:
            # Note that `self.buffers[fp8_gbuf_idx].params[0].dtype` is the dummy dtype of
            # `Float8Tensor`, not torch.uint8.
            non_fp8_dtype_key = _get_dtype_key(self.buffers[fp8_gbuf_idx].params[0].dtype)

            # Iterate through all buffers to find the one that needs to be split.
            non_fp8_gbuf_idx = None
            for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
                for dtype, _ in gbuf_range_maps.items():
                    if dtype == non_fp8_dtype_key:
                        non_fp8_gbuf_idx = gbuf_idx
            assert non_fp8_gbuf_idx is not None

            # We need the fp8_flags to determine the order of weight (fp8) and bias (fp16/bf16) in
            # the buffer.
            index_to_fp8_map = {}
            for index in self.buffers[fp8_gbuf_idx].param_indices:
                assert index not in index_to_fp8_map
                index_to_fp8_map[index] = True
            for index in self.buffers[non_fp8_gbuf_idx].param_indices:
                assert index not in index_to_fp8_map
                index_to_fp8_map[index] = False
            param_indices = (
                self.buffers[fp8_gbuf_idx].param_indices
                + self.buffers[non_fp8_gbuf_idx].param_indices
            )
            assert min(param_indices) == 0
            assert max(param_indices) == len(param_indices) - 1
            fp8_flags = []
            for i in range(len(param_indices)):
                fp8_flags.append(index_to_fp8_map[i])

            fp8_buffer = self.buffers[fp8_gbuf_idx]
            non_fp8_buffer = self.buffers[non_fp8_gbuf_idx]

            fp8_idx = len(fp8_buffer.params) - 1
            non_fp8_idx = len(non_fp8_buffer.params) - 1
            offsets, fp8_offsets, non_fp8_offsets = [0], [0], [0]

            # Because the parameters in `_ParamAndGradBuffer` are traversed in reverse order, the
            # flag here also needs to be traversed in reverse order.
            for fp8_flag in fp8_flags[::-1]:
                if fp8_flag:
                    numel = fp8_buffer.params[fp8_idx].nelement()
                    fp8_idx -= 1
                    offsets.append(offsets[-1] + numel)
                    fp8_offsets.append(fp8_offsets[-1] + numel)
                else:
                    numel = non_fp8_buffer.params[non_fp8_idx].nelement()
                    non_fp8_idx -= 1
                    offsets.append(offsets[-1] + numel)
                    non_fp8_offsets.append(non_fp8_offsets[-1] + numel)

            # Split the target buffer into two separate buffers.
            fp8_state_dict, non_fp8_state_dict = {}, {}
            for key in ('param',) + self.optimizer_state_keys:
                # Read the source at its checkpoint index; the outputs keep the current one.
                tensor = state_dict[dtype_to_gbuf_idx[non_fp8_dtype_key]][non_fp8_dtype_key][key]
                fp8_tensor = torch.empty([fp8_offsets[-1]], dtype=tensor.dtype)
                non_fp8_tensor = torch.empty([non_fp8_offsets[-1]], dtype=tensor.dtype)

                fp8_idx, non_fp8_idx = 0, 0
                for i in range(len(offsets) - 1):
                    if fp8_flags[-(i + 1)]:
                        fp8_tensor[fp8_offsets[fp8_idx] : fp8_offsets[fp8_idx + 1]].copy_(
                            tensor[offsets[i] : offsets[i + 1]]
                        )
                        fp8_idx += 1
                    else:
                        non_fp8_tensor[
                            non_fp8_offsets[non_fp8_idx] : non_fp8_offsets[non_fp8_idx + 1]
                        ].copy_(tensor[offsets[i] : offsets[i + 1]])
                        non_fp8_idx += 1

                fp8_state_dict[key] = fp8_tensor
                non_fp8_state_dict[key] = non_fp8_tensor

            fp8_state_dict['numel_unpadded'] = fp8_offsets[-1]
            non_fp8_state_dict['numel_unpadded'] = non_fp8_offsets[-1]

            # Add the two separate buffers into `new_state_dict`.
            fp8_dtype_key = _get_dtype_key(torch.uint8)
            new_state_dict[fp8_gbuf_idx] = {fp8_dtype_key: fp8_state_dict}
            new_state_dict[non_fp8_gbuf_idx] = {non_fp8_dtype_key: non_fp8_state_dict}

        # Inplace update state_dict
        state_dict.clear()
        for key, value in new_state_dict.items():
            state_dict[key] = value

    def load_parameter_state(self, filename: str, *, update_legacy_format=False):
        """Load the distributed parameter state from disk.

        Args:
            filename (str): path to load parameter state from.
        """
        if self.is_stub_optimizer:
            return
        state_dict = None
        if self.data_parallel_group.rank() == 0:
            state_dict = torch.load(filename)

        self.load_parameter_state_from_dp_zero(
            state_dict, update_legacy_format=update_legacy_format
        )

    def zero_grad(self, set_to_none: bool = True):
        """
        Zeroes grads for the model related parameters, i.e., model_float16_groups
        and model_fp32_groups. We additionally zero the remaining groups as a
        memory optimization to reduce fragmentation; in the case of
        set_to_none==True, the space used by this field can be safely deallocated.

        Args:
            set_to_none (bool): if true, set grads to None.
        """
        if self.ddp_config.use_megatron_fsdp:
            for model_chunk in self.model_chunks:
                # Zero gradients managed by Megatron-FSDP.
                model_chunk.zero_grad_buffer()
            return

        if self.is_stub_optimizer:
            return
        total_groups = [
            self.model_float16_groups,
            self.model_fp32_groups,
            self.shard_float16_groups,  # grad empty/unused here?
            self.shard_fp32_groups,  # throws grad-access warning
        ]
        if not self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            total_groups.append(self.shard_fp32_from_float16_groups)
        for groups in total_groups:
            for group in groups:
                _zero_grad_group_helper(
                    group, set_to_none, self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
                )

    def _collect_main_grad_data_for_unscaling(self):
        """
        Note: this should be equivalent to the float-16 optimizer's method,
        but written differently, so the two should be combined.
        """
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            return [
                param.decoupled_grad.data
                for group in self.optimizer.param_groups
                for param in group["params"]
            ]
        else:
            return [
                param.grad.data
                for group in self.optimizer.param_groups
                for param in group["params"]
            ]

    def _get_model_and_main_params_data_float16(self):
        """
        Get aligned list of model and main params.
        """
        model_data = []
        main_data = []
        for model_group, main_group in zip(
            self.shard_float16_groups, self.shard_fp32_from_float16_groups
        ):
            for model_param, main_param in zip(model_group, main_group):
                model_data.append(model_param.data)
                if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                    main_data.append(None)
                else:
                    main_data.append(main_param.data)
        return model_data, main_data

    def _get_fp8_params_and_shard_fp32_from_fp8(self):
        """
        Get lists of FP8 model params, corresponding shard main params, and the starting index of
        the shard main param in the FP8 param. Parameters in all three lists are in the same order.
        """
        fp8_params = []
        shard_fp32_from_fp8 = []
        shard_offsets_in_fp8 = []

        if self.ddp_config.use_megatron_fsdp:
            # Retrieve Megatron-FSDP compute weights.
            buffers = []
            for m in self.model_chunks:
                for group in m.param_and_grad_buffer.parameter_groups:
                    mbuf = group.model_weight_buffer
                    buffers.append(mbuf)
        else:
            buffers = self.buffers

        # Iterate over all parameters inside this optimizer to find FP8 parameters.
        fp8_param_to_idx_map = {}
        idx = 0
        for buffer in buffers:
            for param in buffer.params:
                if self._is_fp8_param_for_param_gather(param):
                    fp8_params.append(param)
                    shard_fp32_from_fp8.append(None)
                    shard_offsets_in_fp8.append(None)
                    fp8_param_to_idx_map[param] = idx
                    idx += 1

        def get_shard_fp32_from_fp8(shard_main_groups, model_groups):
            """
            Traverse the param groups and collect the fp8 params, their corresponding main params
            and the starting offsets of the main params in the model params. Store them into three
            different lists.
            """
            for shard_main_group, model_group in zip(shard_main_groups, model_groups):
                for shard_main_param, model_param in zip(shard_main_group, model_group):
                    if self._is_fp8_param_for_param_gather(model_param):
                        param_range_map = self._get_model_param_range_map(model_param)
                        param_range = param_range_map["param"]
                        assert param_range.size == shard_main_param.nelement()
                        idx = fp8_param_to_idx_map[model_param]
                        shard_fp32_from_fp8[idx] = shard_main_param
                        shard_offsets_in_fp8[idx] = param_range.start

        get_shard_fp32_from_fp8(self.shard_fp32_from_float16_groups, self.model_float16_groups)
        get_shard_fp32_from_fp8(self.shard_fp32_groups, self.model_fp32_groups)

        return fp8_params, shard_fp32_from_fp8, shard_offsets_in_fp8

    def _get_nvfp4_params_and_shard_fp32_from_nvfp4(self):
        """
        Get lists of NVFP4 model params, corresponding shard main params, and the starting index of
        the shard main param in the NVFP4 param.
        """
        nvfp4_params = []
        shard_fp32_from_nvfp4 = []
        shard_offsets_in_nvfp4 = []

        buffers = self.buffers if not self.ddp_config.use_megatron_fsdp else []

        # Map param to index in lists
        nvfp4_param_to_idx_map = {}
        idx = 0
        for buffer in buffers:
            for param in buffer.params:
                if is_nvfp4tensor(param):
                    nvfp4_params.append(param)
                    shard_fp32_from_nvfp4.append(None)
                    shard_offsets_in_nvfp4.append(None)
                    nvfp4_param_to_idx_map[param] = idx
                    idx += 1
                elif self._is_grouped_nvfp4_param(param):
                    members = self._get_grouped_quantized_members(param)
                    nvfp4_params.extend(members)
                    shard_fp32_from_nvfp4.extend([None] * len(members))
                    shard_offsets_in_nvfp4.extend([None] * len(members))
                    nvfp4_param_to_idx_map[param] = list(range(idx, idx + len(members)))
                    idx += len(members)

        def _get_shard_fp32_from_nvfp4(shard_main_groups, model_groups):
            """Populate shard_fp32_from_nvfp4 and shard_offsets_in_nvfp4 for NVFP4 params."""
            for shard_main_group, model_group in zip(shard_main_groups, model_groups):
                for shard_main_param, model_param in zip(shard_main_group, model_group):
                    if is_nvfp4tensor(model_param):
                        param_range_map = self._get_model_param_range_map(model_param)
                        param_range = param_range_map["param"]
                        assert param_range.size == shard_main_param.nelement()
                        idx = nvfp4_param_to_idx_map[model_param]
                        shard_fp32_from_nvfp4[idx] = shard_main_param
                        shard_offsets_in_nvfp4[idx] = param_range.start
                    elif self._is_grouped_nvfp4_param(model_param):
                        param_range_map = self._get_model_param_range_map(model_param)
                        param_range = param_range_map["param"]
                        assert param_range.size == shard_main_param.nelement()
                        (
                            expanded_model_params,
                            expanded_shard_main_params,
                            expanded_start_offsets,
                        ) = self._expand_quantized_param_shard_for_cast(
                            model_param, shard_main_param, param_range.start
                        )
                        indices = nvfp4_param_to_idx_map[model_param]
                        assert len(indices) == len(expanded_model_params)
                        for idx, member, member_master, member_offset in zip(
                            indices,
                            expanded_model_params,
                            expanded_shard_main_params,
                            expanded_start_offsets,
                        ):
                            assert nvfp4_params[idx] is member
                            shard_fp32_from_nvfp4[idx] = member_master
                            shard_offsets_in_nvfp4[idx] = member_offset

        _get_shard_fp32_from_nvfp4(self.shard_fp32_from_float16_groups, self.model_float16_groups)
        _get_shard_fp32_from_nvfp4(self.shard_fp32_groups, self.model_fp32_groups)

        return nvfp4_params, shard_fp32_from_nvfp4, shard_offsets_in_nvfp4

    def _copy_model_grads_to_main_grads(self):
        """
        Copy model grads to main grads.

        Since this step follows a reduce-scatter through the DDP's grad
        buffer, this method is responsible for copying the updated grads
        from the grad buffer to the main shard's grad field.
        """
        if self.is_stub_optimizer:
            return

        if self.ddp_config.use_megatron_fsdp:
            # Megatron-FSDP manages unsharded gradient buffer allocation
            # (with zero-copy if using NCCL UB and wgrad accum fusion)
            # during the backward pass.
            return

        if self._cudagraphed_grad_copy is None:
            return self._copy_model_grads_to_main_grads_eager()

        self._cudagraphed_grad_copy.copy(
            self._copy_model_grads_to_main_grads_eager,
            itertools.chain(
                zip(self.model_float16_groups, self.shard_fp32_from_float16_groups),
                zip(self.model_fp32_groups, self.shard_fp32_groups),
            ),
            source_fn=self._model_grad_shard,
        )

    def _model_grad_shard(self, model_param: torch.nn.Parameter) -> torch.Tensor:
        """This rank's shard of ``model_param.main_grad``, as read by the conversion."""
        span = self._get_model_param_range_map(model_param)["param"]
        return model_param.main_grad.view(-1)[span.start : span.end]

    def _copy_model_grads_to_main_grads_eager(self):
        """Convert model gradient shards without graph capture or replay."""

        # Utility method for copying group grads.
        def copy_group_grads(model_groups, shard_main_groups):
            for model_group, shard_main_group in zip(model_groups, shard_main_groups):
                for model_param, shard_main_param in zip(model_group, shard_main_group):

                    param_range_map = self._get_model_param_range_map(model_param)
                    param_range = param_range_map["param"]
                    assert param_range.size == shard_main_param.nelement()

                    model_grad = model_param.main_grad
                    shard_model_grad = model_grad.view(-1)[param_range.start : param_range.end]
                    if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                        # Pytorch requires a param and its' grad to be the same dtype, but we want
                        # their types to be different in precision-aware optimizer. So we use
                        # ".decoupled_grad" to replace ".grad".
                        # Note that this requires corresponding modifications in the optimizer (Let
                        # the optimizer read gradients from ".decoupled_grad" instead of ".grad").
                        shard_main_param.decoupled_grad = shard_model_grad
                    else:
                        shard_main_param.grad = shard_model_grad.float()

        # Copy model groups to shard groups.
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            copy_group_grads(self.model_float16_groups, self.shard_float16_groups)
            copy_group_grads(self.model_fp32_groups, self.shard_fp32_groups)
        elif getattr(self.config, "fused_main_grad_copy", False):
            self._copy_model_grads_to_main_grads_by_run()
        else:
            copy_group_grads(self.model_float16_groups, self.shard_fp32_from_float16_groups)
            copy_group_grads(self.model_fp32_groups, self.shard_fp32_groups)

    # Largest gap, in elements, between two gradient shards converted by one kernel.
    _MAX_RUN_GAP = 65536

    def _main_grad_copy_runs(self):
        """Group this rank's gradient shards into runs of nearby shards of one grad buffer.

        Returns a list of ``(model_param, start, end, members)``. ``start`` and ``end`` are
        element offsets into the storage of ``model_param.main_grad``, and ``members`` lists
        ``(shard_main_param, start, numel)`` for the shards in the run. BF16 and FP16 shards up
        to ``_MAX_RUN_GAP`` elements apart join one run, so normally each bucket's shard is one
        run. Other gradients form one run per parameter.
        """
        entries = []
        for model_groups, shard_main_groups in (
            (self.model_float16_groups, self.shard_fp32_from_float16_groups),
            (self.model_fp32_groups, self.shard_fp32_groups),
        ):
            for model_group, shard_main_group in zip(model_groups, shard_main_groups):
                for model_param, shard_main_param in zip(model_group, shard_main_group):
                    param_range = self._get_model_param_range_map(model_param)["param"]
                    assert param_range.size == shard_main_param.nelement()
                    model_grad = model_param.main_grad
                    assert model_grad.is_contiguous()
                    entries.append(
                        (
                            model_grad.untyped_storage().data_ptr(),
                            str(model_grad.dtype),
                            model_grad.storage_offset() + param_range.start,
                            param_range.size,
                            model_param,
                            shard_main_param,
                        )
                    )
        entries.sort(key=lambda e: e[:3])
        runs = []
        last_key = None
        for storage, dtype, start, numel, model_param, shard_main_param in entries:
            groupable = model_param.main_grad.dtype in (torch.bfloat16, torch.float16)
            if (
                groupable
                and last_key == (storage, dtype)
                and 0 <= start - runs[-1][2] <= self._MAX_RUN_GAP
            ):
                runs[-1][2] = start + numel
                runs[-1][3].append((shard_main_param, start, numel))
            else:
                runs.append([model_param, start, start + numel, [(shard_main_param, start, numel)]])
            last_key = (storage, dtype) if groupable else None
        return [tuple(run) for run in runs]

    def _copy_model_grads_to_main_grads_by_run(self):
        """Same FP32 main grads as ``shard_main_param.grad = shard_model_grad.float()``, with
        one vectorized conversion per run of nearby gradient shards (see
        ``_main_grad_copy_runs``) instead of one cast kernel per parameter. Each main grad is a
        view of its run's FP32 tensor. The conversion is exact, so the values are identical."""
        runs = getattr(self, "_main_grad_runs", None)
        if runs is None or any(
            model_param.main_grad.untyped_storage().data_ptr() != storage
            for model_param, _, _, _, storage in runs
        ):
            runs = [
                (*run, run[0].main_grad.untyped_storage().data_ptr())
                for run in self._main_grad_copy_runs()
            ]
            self._main_grad_runs = runs
        for model_param, start, end, members, _ in runs:
            grad = model_param.main_grad
            if grad.dtype in (torch.bfloat16, torch.float16):
                flat = upcast_storage_range_to_fp32(grad, start, end)
            else:
                flat = grad.as_strided((end - start,), (1,), start).float()
            for shard_main_param, shard_start, numel in members:
                shard_main_param.grad = flat[shard_start - start : shard_start - start + numel]

    def _copy_main_params_to_model_params(self):
        """
        Copy main params to model params.

        Since this step is followed by an all-gather through the DDP's grad
        buffer, this method is responsible for copying the updated params
        from the main shards into the correct position in the grad buffer.
        """
        if self.is_stub_optimizer:
            return

        if self.ddp_config.use_megatron_fsdp:
            # Update Megatron-FSDP's compute weights with optimized main weights.
            # If using quantized parameters, this will also perform quantization.
            for model_chunk in self.model_chunks:
                model_chunk.param_and_grad_buffer.copy_main_weights_to_model_weights()
            return

        # When using precision-aware optimizer, main params are held by self.optimizer. It will also
        # do the work of copying data from main params to model params.
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            return

        if self.ddp_config.fp8_param_gather:
            # Grouped quantized tensors expose one logical parameter backed by multiple TE
            # quantized members. Expand them so quantize_param_shard receives member-aligned
            # master shards instead of a shard over the grouped wrapper.
            fp8_params, shard_fp32_from_fp8, shard_offsets_in_fp8 = (
                self._get_fp8_params_and_shard_fp32_from_fp8()
            )
            expanded_fp8_params = []
            expanded_shard_fp32_from_fp8 = []
            expanded_shard_offsets_in_fp8 = []
            for model_param, shard_main_param, start_offset in zip(
                fp8_params, shard_fp32_from_fp8, shard_offsets_in_fp8
            ):
                sub_model_params, sub_shard_main_params, sub_start_offsets = (
                    self._expand_quantized_param_shard_for_cast(
                        model_param, shard_main_param, start_offset
                    )
                )
                expanded_fp8_params.extend(sub_model_params)
                expanded_shard_fp32_from_fp8.extend(sub_shard_main_params)
                expanded_shard_offsets_in_fp8.extend(sub_start_offsets)

            quantize_param_shard(
                expanded_fp8_params,
                expanded_shard_fp32_from_fp8,
                expanded_shard_offsets_in_fp8,
                self.data_parallel_group,
            )
        elif self.ddp_config.fp4_param_gather:
            # Quantize FP32 master shards back to NVFP4 model params (rowwise only)
            quantize_nvfp4_param_shard(
                *self._get_nvfp4_params_and_shard_fp32_from_nvfp4(), self.data_parallel_group
            )
        else:
            pass

        # Utility method for copying group params.
        def copy_group_params(shard_main_groups, model_groups):
            for shard_main_group, model_group in zip(shard_main_groups, model_groups):
                for shard_main_param, model_param in zip(shard_main_group, model_group):

                    param_range_map = self._get_model_param_range_map(model_param)
                    world_range = param_range_map["gbuf_world_in_bucket"]

                    assert world_range.size == shard_main_param.nelement()

                    gbuf_index, _, bucket_id = self.model_param_gbuf_map[model_param]
                    model_param_buffer = self.buffers[gbuf_index].buckets[bucket_id].param_data

                    shard_model_param = model_param_buffer.view(-1)[
                        world_range.start : world_range.end
                    ]

                    if self._is_distopt_quantized_param(model_param):
                        # FP8 params are quantized in the above "quantize_param_shard" function.
                        continue
                    elif is_nvfp4tensor(model_param):
                        # NVFP4 params are quantized in the above "quantize_nvfp4_param_shard"
                        # function.
                        continue
                    else:
                        rounding.round(
                            shard_model_param.data,
                            shard_main_param,
                            self.config.main_params_rounding,
                            self.config.main_params_rounding_seed,
                        )

        # Copy shard groups to model groups.
        copy_group_params(self.shard_fp32_from_float16_groups, self.model_float16_groups)
        copy_group_params(self.shard_fp32_groups, self.model_fp32_groups)

    @torch.no_grad()
    def prepare_model_params_for_param_sync(self) -> None:
        """Stage FP32 master shards into DDP param buffers before explicit param sync."""
        if self.is_stub_optimizer:
            return
        if not (self.config.reuse_grad_buf_for_mxfp8_param_ag and self.config.overlap_param_gather):
            return

        for model_chunk in self.model_chunks:
            model_chunk.zero_grad_buffer()
        self._copy_main_params_to_param_buffer()

    @torch.no_grad()
    def _stage_model_params_from_main_params(self) -> None:
        if self.is_stub_optimizer:
            return
        if self.config.reuse_grad_buf_for_mxfp8_param_ag:
            # MXFP8 reuses the grad buffer for the param all-gather; the quantization
            # happens after the all-gather, in _post_param_sync.
            self._copy_main_params_to_param_buffer()
        else:
            self._copy_main_params_to_model_params()

    @torch.no_grad()
    def quantize_and_sync_model_params_from_main_params(self) -> None:
        """Re-derive and all-gather the model params (see MegatronOptimizer)."""
        if self.is_stub_optimizer:
            return
        self._stage_model_params_from_main_params()
        # Each rank only owns a shard of the main params, so the full params have to be
        # gathered. The caller is outside the training loop, so gather synchronously
        # instead of relying on the next step's overlapped gather.
        for model_chunk in self.model_chunks:
            model_chunk.start_param_sync(force_sync=True)

    def _copy_main_params_to_param_buffer(self):
        """
        This function is only used for MXFP8 params.
        Copy FP32 main params directly to param buffer for param all-gather since
        param buffer is not mapped to model params for MXFP8 case.

        In an FP4 model with MXFP8 non-expert params (fp4_param_gather), the NVFP4 params keep
        their packed param buffer and are quantized from their main params instead.
        """
        if self.ddp_config.use_megatron_fsdp:
            raise NotImplementedError(
                "_copy_main_params_to_param_buffer not supported for Megatron-FSDP."
            )
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            # FusedAdam holds the master weights, so shard_fp32_from_float16_groups is all None.
            raise NotImplementedError(
                "reuse_grad_buf_for_mxfp8_param_ag is not supported with the precision-aware "
                "optimizer in this precision mode (use_precision_aware_optimizer without an "
                "FP8 recipe other than delayed, non-FP32 main params, or optimizer CPU offload)."
            )
        for shard_main_group, model_group in zip(
            self.shard_fp32_from_float16_groups, self.model_float16_groups
        ):
            for shard_main_param, model_param in zip(shard_main_group, model_group):
                if is_nvfp4tensor(model_param) or self._is_grouped_nvfp4_param(model_param):
                    # Quantized below.
                    continue
                # Get position in param buffer
                param_range_map = self._get_model_param_range_map(model_param)
                world_range = param_range_map["gbuf_world_in_bucket"]

                # Get param buffer
                gbuf_index, _, bucket_id = self.model_param_gbuf_map[model_param]
                param_buffer = self.buffers[gbuf_index].buckets[bucket_id].param_data

                # Get the correct slice of param buffer
                shard_param_buffer = param_buffer.view(-1)[world_range.start : world_range.end]

                shard_param_buffer.copy_(shard_main_param)

        if self.ddp_config.fp4_param_gather:
            # Quantize FP32 master shards back to the NVFP4 model params (rowwise only), whose
            # packed storage is the param buffer, as _copy_main_params_to_model_params does.
            quantize_nvfp4_param_shard(
                *self._get_nvfp4_params_and_shard_fp32_from_nvfp4(), self.data_parallel_group
            )

        # Staging params into the DDP param buffer invalidates any prior "already
        # dispatched" state. The next forward pre-hook must run post-sync cleanup,
        # especially when MXFP8 reuses grad_data as the param AG buffer.
        for model_chunk in self.model_chunks:
            model_chunk.reset_param_sync_dispatch_state()

    @staticmethod
    def _normalize_state_dict_for_grouped_params(state_dict_flat, model_chunk):
        """Normalize state dict keys when grouped/indexed parameter formats differ.

        TEGroupedLinear modules can store weights as either a single grouped tensor
        (single_grouped_weight=True, key "weight") or individually indexed tensors
        (single_grouped_weight=False, keys "weight0", "weight1", ...).  When the
        checkpoint was saved with a different setting, the keys won't match the
        current model's parameters.  This mirrors the
        normalize_grouped_parameter_keys hook registered in TEGroupedLinear.__init__
        which only fires during load_state_dict and therefore does not cover the
        optimizer reload_model_params path.
        """
        for module_name, module in model_chunk.named_modules():
            if not (
                hasattr(module, 'num_gemms') and hasattr(module, '_split_grouped_checkpoint_tensor')
            ):
                continue

            clean_name = module_name
            while clean_name.startswith("module."):
                clean_name = clean_name[len("module.") :]

            num_gemms = module.num_gemms

            params_to_check = [("weight", getattr(module, "single_grouped_weight", False))]
            if getattr(module, "use_bias", False):
                params_to_check.append(("bias", getattr(module, "single_grouped_bias", False)))

            for param_name, single_grouped in params_to_check:
                grouped_suffix = f"{clean_name}.{param_name}" if clean_name else param_name
                indexed_suffixes = [f"{grouped_suffix}{i}" for i in range(num_gemms)]

                grouped_matches = [k for k in state_dict_flat if k.endswith(grouped_suffix)]
                indexed_match_map = {}
                for i, idx_suffix in enumerate(indexed_suffixes):
                    matches = [k for k in state_dict_flat if k.endswith(idx_suffix)]
                    if len(matches) == 1:
                        indexed_match_map[i] = matches[0]

                if single_grouped:
                    if grouped_matches or len(indexed_match_map) != num_gemms:
                        continue
                    indexed_keys = [indexed_match_map[i] for i in range(num_gemms)]
                    grouped_tensor = torch.stack(
                        [state_dict_flat.pop(k) for k in indexed_keys], dim=0
                    )
                    key_prefix = indexed_keys[0][: len(indexed_keys[0]) - len(indexed_suffixes[0])]
                    state_dict_flat[f"{key_prefix}{grouped_suffix}"] = grouped_tensor
                else:
                    if indexed_match_map or len(grouped_matches) != 1:
                        continue
                    grouped_key = grouped_matches[0]
                    split_tensors = module._split_grouped_checkpoint_tensor(
                        state_dict_flat.pop(grouped_key), grouped_key
                    )
                    key_prefix = grouped_key[: len(grouped_key) - len(grouped_suffix)]
                    for i, tensor in enumerate(split_tensors):
                        state_dict_flat[f"{key_prefix}{indexed_suffixes[i]}"] = tensor

    @staticmethod
    def _synthesize_state_dict_params_for_model(state_dict_flat, model_chunk):
        """Let modules materialize runtime params before optimizer state-dict matching.

        This covers modules whose runtime parameter is assembled from multiple checkpoint
        tensors. Normal model loading can handle this in _load_from_state_dict(), but
        reload_model_params(state_dict=...) matches optimizer master params directly by name.
        """
        for module_name, module in model_chunk.named_modules():
            synthesize = getattr(module, '_synthesize_fused_qkv_down_weight', None)
            key_suffixes = getattr(module, '_synthetic_state_dict_key_suffixes', None)
            if not callable(synthesize) or not callable(key_suffixes):
                continue

            # Optional compatibility hook contract:
            # - key_suffixes() returns source checkpoint keys under this module, used only
            #   to infer checkpoint prefixes despite wrapper-added path segments.
            # - synthesize(state_dict_flat, module_prefix) mutates the flat checkpoint dict
            #   in place, materializing runtime parameter names from checkpoint tensors.
            for inner_key in key_suffixes():
                for module_prefix in DistributedOptimizer._state_dict_module_prefixes(
                    state_dict_flat, module_name, inner_key
                ):
                    synthesize(state_dict_flat, module_prefix)

    @staticmethod
    def _state_dict_module_prefixes(state_dict_flat, module_name, inner_key):
        """Find checkpoint prefixes for a module by suffix-matching one inner key."""
        module_parts = module_name.split(".") if module_name else []
        for start_idx in range(len(module_parts) + 1):
            module_suffix = ".".join(module_parts[start_idx:])
            key_suffix = f"{module_suffix}.{inner_key}" if module_suffix else inner_key
            prefixes = {
                state_key[: len(state_key) - len(inner_key)]
                for state_key in state_dict_flat
                if state_key.endswith(key_suffix)
            }
            if prefixes:
                return prefixes
        return set()

    def _build_model_param_to_state_dict_param_map(self, state_dict):
        """Create a map from model params to tensors in state_dict based on their names."""
        state_dict_list = []
        if "model0" in state_dict or "model_0" in state_dict:
            # When there are multiple model chunks, the state_dict should have keys = "model0",
            # "model1", "model2", etc (For NeMo, it's "model_0", "model_1", "model_2", etc).
            prefix = "model" if "model0" in state_dict else "model_"
            for i in range(len(self.model_chunks)):
                k = f"{prefix}{i}"
                assert k in state_dict, f"Wrong state_dict format, cannot find '{k}'"
                state_dict_list.append(state_dict[k])
        elif "model" in state_dict:
            # When there is only one model chunk, the state_dict should have the key "model".
            assert len(self.model_chunks) == 1
            state_dict_list.append(state_dict["model"])
        else:
            assert len(self.model_chunks) == 1
            state_dict_list.append(state_dict)

        model_param_to_state_dict_param_map = {}
        for chunk_idx, model_chunk in enumerate(self.model_chunks):
            self._normalize_state_dict_for_grouped_params(state_dict_list[chunk_idx], model_chunk)
            self._synthesize_state_dict_params_for_model(state_dict_list[chunk_idx], model_chunk)
            names_in_state_dict = set(state_dict_list[chunk_idx].keys())

            # Some layer specs declare a sharded_state_dict_keys_map that rewrites runtime
            # parameter prefixes to canonical checkpoint prefixes (e.g. fused-LN MLA stores its
            # LN scale/bias on linear_qkv_down_proj at runtime, but the checkpoint canonicalizes
            # them to input_layernorm.*). Collect those rewrites so we can match a runtime param
            # name against either its raw form or its canonical alternative.
            canonical_rewrites = []
            for layer_path, layer_module in model_chunk.named_modules():
                cfg = getattr(layer_module, 'submodules_config', None)
                if cfg is None:
                    continue
                key_map = getattr(cfg, 'sharded_state_dict_keys_map', None)
                if not key_map:
                    continue
                # Match the "module." stripping applied to parameter names below.
                while layer_path.startswith("module."):
                    layer_path = layer_path[len("module.") :]
                layer_prefix = f"{layer_path}." if layer_path else ""
                canonical_rewrites.append((layer_prefix, list(key_map.items())))

            def _candidate_state_dict_names(name):
                candidates = [name]
                for layer_prefix, mappings in canonical_rewrites:
                    if not name.startswith(layer_prefix):
                        continue
                    sub = name[len(layer_prefix) :]
                    for old_prefix, new_prefix in mappings:
                        if sub.startswith(old_prefix):
                            candidates.append(f"{layer_prefix}{new_prefix}{sub[len(old_prefix) :]}")
                            break
                return candidates

            for name, model_param in model_chunk.named_parameters():
                while name.startswith("module."):
                    name = name[len("module.") :]
                candidates = _candidate_state_dict_names(name)
                matched_keys = []
                for cand in candidates:
                    matched_keys = [k for k in names_in_state_dict if k.endswith(cand)]
                    if matched_keys:
                        break
                assert len(matched_keys) == 1, (
                    f"Parameter {name} has {len(matched_keys)} matches in state dict "
                    f"(tried candidates: {candidates})"
                )
                state_dict_param = state_dict_list[chunk_idx][matched_keys[0]]
                assert model_param.shape == state_dict_param.shape
                model_param_to_state_dict_param_map[model_param] = state_dict_param
                names_in_state_dict.remove(matched_keys[0])

        return model_param_to_state_dict_param_map

    def _copy_model_params_to_main_params(self, state_dict=None):
        """
        Copy model params to main params.

        During finetuning, this method is used to reload the main params from
        the model params. This copy does not make use of the grad buffer as
        an intermediary.
        """
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer.update_fp32_param_by_new_param()
            return

        if self.ddp_config.use_megatron_fsdp:
            raise NotImplementedError(
                "Megatron-FSDP does not implement a model-to-main parameter update."
            )

        # When using precision-aware optimizer, main params are held by self.optimizer. It will also
        # do the work of copying data from main params to model params.
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            return

        if state_dict is not None:
            # Build a mapping from the model params to the corresponding tensors in the state dict,
            # so that whenever the model params are used to initialize the main params, they can be
            # replaced by the corresponding tensors from the state dict to initialize the master
            # weights.
            model_param_to_state_dict_param_map = self._build_model_param_to_state_dict_param_map(
                state_dict
            )

        # Utility method for copying group params.
        def copy_group_params(model_groups, shard_main_groups):
            for model_group, shard_main_group in zip(model_groups, shard_main_groups):
                for model_param, shard_main_param in zip(model_group, shard_main_group):

                    param_range_map = self._get_model_param_range_map(model_param)
                    param_range = param_range_map["param"]
                    assert param_range.size == shard_main_param.nelement()

                    if state_dict is not None:
                        # Use param from state_dict to initialize main_param
                        model_param = model_param_to_state_dict_param_map[model_param]

                    if self._is_distopt_quantized_param(model_param):
                        if self._is_grouped_quantized_tensor(model_param):
                            dequantized_model_param = model_param.float()
                        else:
                            dequantized_model_param = dequantize_fp8_tensor(model_param)
                        shard_model_param = dequantized_model_param.view(-1)[
                            param_range.start : param_range.end
                        ]
                    else:
                        shard_model_param = model_param.view(-1)[
                            param_range.start : param_range.end
                        ]
                    shard_main_param.data.copy_(shard_model_param)

        # Copy model groups to shard groups.
        copy_group_params(self.model_float16_groups, self.shard_fp32_from_float16_groups)
        copy_group_params(self.model_fp32_groups, self.shard_fp32_groups)

    def start_param_sync_for_bucket_group_subset(self) -> None:
        """Trigger ``start_param_sync`` on DistOpt-managed bucket groups only.

        Walks each model chunk's DDP bucket groups and skips those tagged
        ``is_managed_by_layer_wise_optimizer=True`` (so a sibling
        :class:`LayerWiseDistributedOptimizer` does not double-sync the same
        buckets). When no LayerWise tagging is present every bucket group is
        included — matching the previous ``model_chunk.start_param_sync()``
        behaviour. Uses :meth:`DistributedDataParallel._start_bucket_group_param_sync`
        so FP8 post-all-gather processing (and MXFP8 copy) still runs.
        """
        # Deferred import: layer_wise_optimizer's compute_full_param_layout
        # lazily imports DistributedOptimizer, so importing the helper at
        # module load here would create a cycle.
        from .layer_wise_optimizer import _bucket_is_managed_by_layer_wise_optimizer

        for model_chunk in self.model_chunks:
            # The same dispatch order as DistributedDataParallel.start_param_sync.
            dispatch_order = getattr(model_chunk, "param_gather_bucket_groups", None)
            if dispatch_order is not None:
                bucket_groups = dispatch_order()
            else:
                bucket_groups = (
                    model_chunk.bucket_groups + model_chunk.expert_parallel_bucket_groups
                )
            for bucket_group in bucket_groups:
                if not bucket_group.buckets:
                    continue
                if _bucket_is_managed_by_layer_wise_optimizer(bucket_group.buckets[0]):
                    continue
                model_chunk._start_bucket_group_param_sync(bucket_group, force_sync=False)

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer with ready gradients, return successful.
        Under the hood, either launch synchronous param all-gathers or get ready to launch
        asynchorous all-gathers that get overlapped with the next forward pass.
        """
        update_successful = super().step_with_ready_grads()

        should_sync_params = not self.ddp_config.overlap_param_gather and not getattr(
            self, '_defer_param_sync', False
        )
        timers = self.config.timers
        if timers is not None and (self.ddp_config.use_megatron_fsdp or should_sync_params):
            timers('params-all-gather', log_level=1).start(barrier=self.config.barrier_with_L1_time)
        if self.ddp_config.use_megatron_fsdp:
            # Optionally all-gather Megatron-FSDP sharded main weights
            # early in preparation for the subsequent forward pass.
            for model_chunk in self.model_chunks:
                model_chunk.start_param_sync()
        else:
            # If not overlapping all-gather for parameters, launch synchronous all-gather
            # communication calls here. If overlapping all-gather for parameters, the following
            # the first all-gather is launched asynchronously in the next optimizer.zero_grad()
            # call and subsequent all-gathers are launched in the forward pre-hook.
            if should_sync_params:
                # Only sync DistOpt-managed bucket groups so a sibling
                # LayerWiseDistributedOptimizer's own ``start_param_sync`` call
                # is not duplicated for the same buckets.
                self.start_param_sync_for_bucket_group_subset()
        if timers is not None and (self.ddp_config.use_megatron_fsdp or should_sync_params):
            timers('params-all-gather').stop()

        return update_successful
