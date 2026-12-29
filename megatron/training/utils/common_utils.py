# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""General utilities."""

import json
import os
import sys
import warnings
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from typing import Optional

import torch

from megatron.core._rank_utils import safe_get_rank as _safe_get_rank
from megatron.core._slurm_utils import resolve_slurm_local_rank
from megatron.core.dist_checkpointing.strategies.nvrx import has_nvrx_async_support
from megatron.core.msc_utils import MultiStorageClientFeature, maybe_msc

try:
    from transformer_engine.pytorch.optimizers import multi_tensor_applier, multi_tensor_l2norm
except ImportError:
    try:
        from amp_C import multi_tensor_l2norm
        from apex.multi_tensor_apply import multi_tensor_applier
    except ImportError:
        warnings.warn(
            f'Transformer Engine and Apex are not installed. '
            'Falling back to local implementations of '
            'multi_tensor_applier and multi_tensor_l2norm'
        )

        from megatron.core.utils import (
            local_multi_tensor_l2_norm as multi_tensor_l2norm,
            local_multi_tensor_applier as multi_tensor_applier,
        )

from megatron.core import mpu
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection,
    ProcessGroupCollection,
)
from megatron.core.tensor_parallel import param_is_not_tensor_parallel_duplicate
from megatron.core.transformer.module import param_is_not_shared
from megatron.core.utils import (
    get_batch_on_this_cp_rank,
    get_data_parallel_group_if_dtensor,
    get_pg_rank,
    to_local_if_dtensor,
    unwrap_model,
)
from megatron.training import get_adlr_autoresume, get_args, get_timers, get_train_state
from megatron.training.global_vars import get_run_config


def _compute_norm_2(params_list):
    """Compute squared L2 norm of a list of tensors. Returns a CUDA scalar."""
    if len(params_list) > 0:
        dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device='cuda')
        norm, _ = multi_tensor_applier(
            multi_tensor_l2norm, dummy_overflow_buf, [params_list], False
        )
        return norm * norm
    return torch.zeros((1,), dtype=torch.float32, device='cuda')


def _get_param_data(param, force_create_fp32_copy, bf16):
    """Extract the appropriate data tensor from a param for norm computation.

    Returns (data_tensor, is_sharded) where is_sharded indicates the param has
    a DP-sharded optimizer main_param. Non-owners may have no main_param attribute.
    """
    if bf16:
        if not force_create_fp32_copy:
            if getattr(param, 'main_param_sharded', False):
                return getattr(param, 'main_param', None), True
            if hasattr(param, 'main_param'):
                return param.main_param, False
        return param.data.float(), False
    return param.data, False


def calc_params_l2_norm(
    model,
    force_create_fp32_copy=False,
    *,
    pg_collection: ProcessGroupCollection | MultiModuleProcessGroupCollection | None = None,
    return_squared_tensor=False,
    trainable_only=False,
):
    """Calculate the parameter L2 norm using global, single-model, or multi-module groups."""
    if not isinstance(model, list):
        model = [model]

    if isinstance(pg_collection, MultiModuleProcessGroupCollection):
        return _calc_mimo_params_l2_norm(
            model,
            pg_collection,
            force_create_fp32_copy=force_create_fp32_copy,
            return_squared_tensor=return_squared_tensor,
        )

    args = get_args()
    cfg = get_run_config()

    if cfg.ddp.use_megatron_fsdp:
        # All Megatron FSDP parameters are expected to be PyTorch DTensor.
        # params_data is a dict of device_mesh -> list of local tensors.
        params = []
        for model_chunk in model:
            model_chunk.stop_communication()
            for name, param in model_chunk.named_parameters():
                if trainable_only and not param.requires_grad:
                    continue
                if not hasattr(param, "_local_tensor"):
                    raise RuntimeError(
                        f"Megatron FSDP requires parameters are PyTorch DTensor. "
                        f"Parameter {name} is not a DTensor."
                    )
                params.append(param)

        return calc_dtensor_params_l2_norm(params, return_squared_tensor=return_squared_tensor)

    # 8 buckets: 4 categories × (non-sharded, sharded optimizer main_param).
    # Each category needs different reduction groups.
    params_data = []  # Dense, non-sharded
    sharded_params_data = []  # Dense, sharded → reduce over dp_cp
    gtp_params_data = []  # GTP_remat, non-sharded
    gtp_sharded_params_data = []  # GTP_remat, sharded → reduce over dp_cp
    moe_params_data = []  # MoE, non-sharded
    moe_sharded_params_data = []  # MoE, sharded → reduce over expert_dp
    moe_gtp_params_data = []  # MoE-GTP_remat, non-sharded
    moe_gtp_sharded_params_data = []  # MoE-GTP_remat sharded → expert_dp

    if pg_collection is None:
        gtp_rank = mpu.get_gtp_weight_remat_rank()
        egtp_rank = mpu.get_expert_gtp_weight_remat_rank()
        tp_group = mpu.get_tensor_model_parallel_group()
        expert_tp_group = mpu.get_expert_tensor_parallel_group()
        dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True, with_gtp_remat=False)
        expert_dp_group = mpu.get_expert_data_parallel_group(with_gtp_remat=False)
        expert_gtp_group = mpu.get_expert_gtp_weight_remat_group()
        dense_reduce_group = mpu.get_model_parallel_group()
        expert_reduce_group = mpu.get_expert_tensor_model_pipeline_parallel_group()
    else:
        gtp_rank = get_pg_rank(pg_collection.gtp_remat)
        egtp_rank = get_pg_rank(pg_collection.expt_gtp_remat)
        tp_group = pg_collection.tp
        expert_tp_group = pg_collection.expt_tp
        dp_cp_group = pg_collection.dp_cp
        expert_dp_group = pg_collection.expt_dp
        expert_gtp_group = pg_collection.expt_gtp_remat
        dense_reduce_group = pg_collection.mp
        expert_reduce_group = pg_collection.tp_ep_pp

    for model_chunk in model:
        for param in model_chunk.parameters():
            if getattr(param, "loop_core_replica", False):
                continue
            if trainable_only and not param.requires_grad:
                continue

            is_gtp = getattr(param, 'is_gtp_weight_remat', False)

            # Filter TP duplicates. GTP_remat params are always unique across TP ranks
            # so skip this check for them.
            if not is_gtp and not param_is_not_tensor_parallel_duplicate(
                param, tp_group=tp_group, expert_tp_group=expert_tp_group
            ):
                continue
            is_expert = not getattr(param, 'allreduce', True)

            # Filter GTP_remat duplicates: non-GTP_remat params replicate across GTP_remat ranks.
            if is_expert:
                if not is_gtp and egtp_rank != 0:
                    continue
            else:
                # A sharded master is unique over dp_cp x GTP. Count its local range
                # on every owner. A forced model copy is still replicated, as is an
                # FP32 model parameter updated in place and synchronized after step.
                unique_master = (
                    getattr(param, "gtp_replicated_optimizer_sharded", False)
                    and getattr(param, "main_param_sharded", False)
                    and cfg.model.transformer.bf16
                    and not force_create_fp32_copy
                )
                if not is_gtp and not unique_master and gtp_rank != 0:
                    continue

            # Route to the correct bucket.
            if is_expert:
                if getattr(param, "mtp_pipeline_replica", False):
                    continue
                assert param_is_not_shared(param)
                param = to_local_if_dtensor(param)
                data, is_sharded = _get_param_data(
                    param, force_create_fp32_copy, cfg.model.transformer.bf16
                )
                if data is None:
                    continue
                if is_gtp:
                    (moe_gtp_sharded_params_data if is_sharded else moe_gtp_params_data).append(
                        data
                    )
                else:
                    (moe_sharded_params_data if is_sharded else moe_params_data).append(data)
            else:
                if param_is_not_shared(param):
                    param = to_local_if_dtensor(param)
                    data, is_sharded = _get_param_data(
                        param, force_create_fp32_copy, cfg.model.transformer.bf16
                    )
                    if data is None:
                        continue
                    if is_gtp:
                        (gtp_sharded_params_data if is_sharded else gtp_params_data).append(data)
                    else:
                        (sharded_params_data if is_sharded else params_data).append(data)

    # --- Compute local norm^2 for each bucket ---
    params_norm_2 = _compute_norm_2(params_data)
    sharded_norm_2 = _compute_norm_2(sharded_params_data)
    gtp_norm_2 = _compute_norm_2(gtp_params_data)
    gtp_sharded_norm_2 = _compute_norm_2(gtp_sharded_params_data)
    moe_norm_2 = _compute_norm_2(moe_params_data)
    moe_sharded_norm_2 = _compute_norm_2(moe_sharded_params_data)
    moe_gtp_norm_2 = _compute_norm_2(moe_gtp_params_data)
    moe_gtp_sharded_norm_2 = _compute_norm_2(moe_gtp_sharded_params_data)

    def _sum_reduce(tensor, group):
        torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=group)

    # --- Sharded optimizer DP reductions (each category uses its own group) ---
    # Reduce over the gtp_remat-EXCLUDED replicate group (with_gtp_remat=False): the model-parallel
    # reduce below already spans the gtp_remat axis, so a gtp_remat-inclusive group here would
    # over-count by gtp_remat. No-op for non-GTP_remat runs.
    _sum_reduce(sharded_norm_2, dp_cp_group)
    _sum_reduce(gtp_sharded_norm_2, dp_cp_group)
    _sum_reduce(moe_sharded_norm_2, expert_dp_group)
    _sum_reduce(moe_gtp_sharded_norm_2, expert_dp_group)

    # --- Combine dense + GTP_remat norms ---
    # model_parallel group = TP×GTP_remat×PP, so GTP_remat reduction is implicit.
    norm_2 = params_norm_2 + sharded_norm_2 + gtp_norm_2 + gtp_sharded_norm_2

    # --- Combine MoE + MoE-GTP_remat norms ---
    # expert_model_parallel = TP×EP×PP (does NOT include EGTP_remat), so we need
    # an explicit EGTP_remat reduction for MoE-GTP_remat before the model-parallel reduce.
    moe_gtp_combined_norm_2 = moe_gtp_norm_2 + moe_gtp_sharded_norm_2
    _sum_reduce(moe_gtp_combined_norm_2, expert_gtp_group)
    moe_total_norm_2 = moe_norm_2 + moe_sharded_norm_2 + moe_gtp_combined_norm_2

    # --- Model-parallel reductions ---
    ranks_in_dense_reduce_group = torch.distributed.get_process_group_ranks(dense_reduce_group)
    ranks_in_expert_reduce_group = torch.distributed.get_process_group_ranks(expert_reduce_group)

    if ranks_in_dense_reduce_group == ranks_in_expert_reduce_group:
        norm_2 += moe_total_norm_2
        _sum_reduce(norm_2, dense_reduce_group)
    else:
        _sum_reduce(norm_2, dense_reduce_group)
        _sum_reduce(moe_total_norm_2, expert_reduce_group)
        norm_2 += moe_total_norm_2

    if return_squared_tensor:
        return norm_2
    return norm_2.item() ** 0.5


def _get_mimo_module(model_chunk, module_name):
    """Get a MIMO module by its topology name."""
    if module_name == MIMO_LANGUAGE_MODULE_KEY:
        return model_chunk.language_model
    return model_chunk.modality_submodules[module_name]


@torch.no_grad()
def _calc_mimo_params_l2_norm(
    model,
    pg_collection: MultiModuleProcessGroupCollection,
    *,
    force_create_fp32_copy=False,
    return_squared_tensor=False,
):
    """Calculate a combined parameter L2 norm across MIMO model grids."""
    model_chunks = [unwrap_model(model_chunk) for model_chunk in model]
    module_names = sorted(model_chunks[0].mimo_config.module_to_grid_map)
    norm_sq = torch.zeros(len(module_names), device='cuda', dtype=torch.float32)

    for index, name in enumerate(module_names):
        if name not in pg_collection.keys():
            continue

        module_chunks_on_rank = [
            _get_mimo_module(model_chunk, name) for model_chunk in model_chunks
        ]
        # With PP > 1, all stages must enter the module collectives even if one stage
        # owns no trainable parameters. A PP=1 module can be skipped locally.
        if pg_collection[name].pp.size() == 1 and not any(
            param.requires_grad for module in module_chunks_on_rank for param in module.parameters()
        ):
            continue

        module_norm_sq = calc_params_l2_norm(
            module_chunks_on_rank,
            force_create_fp32_copy,
            pg_collection=pg_collection[name],
            return_squared_tensor=True,
            trainable_only=True,
        )
        norm_sq[index].copy_(module_norm_sq.reshape(()))

    torch.distributed.all_reduce(norm_sq, op=torch.distributed.ReduceOp.MAX)
    total_norm_sq = norm_sq.sum()
    return total_norm_sq if return_squared_tensor else total_norm_sq.sqrt().item()


def calc_dtensor_params_l2_norm(params, return_squared_tensor=False):
    """Calculate l2 norm of DTensor parameters."""
    params_data = defaultdict(list)
    for param in params:
        params_data[param._spec].append(param._local_tensor)

    total_norm_2 = torch.zeros((1,), dtype=torch.float32, device='cuda')
    dummy_overflow_buf = torch.zeros((1,), dtype=torch.int, device='cuda')
    for dtensor_spec, local_tensors in params_data.items():
        local_tensors = [t for t in local_tensors if t.numel() > 0]
        if len(local_tensors) == 0:
            norm = torch.zeros((1,), dtype=torch.float32, device='cuda')
        else:
            norm, _ = multi_tensor_applier(
                multi_tensor_l2norm,
                dummy_overflow_buf,
                [local_tensors],
                False,  # no per-parameter norm.
            )
        norm_2 = norm * norm
        for pg, placement in zip(
            dtensor_spec.device_mesh.get_all_groups(), dtensor_spec.placements
        ):
            if placement.is_shard():
                torch.distributed.all_reduce(norm_2, op=torch.distributed.ReduceOp.SUM, group=pg)
            elif placement.is_replicate():
                # Replicated parameters are already summed across all ranks.
                pass
            else:
                raise RuntimeError(f"Unsupported placement {placement} for Megatron FSDP.")
        total_norm_2 += norm_2

    if return_squared_tensor:
        return total_norm_2
    return total_norm_2.item() ** 0.5


def average_losses_across_data_parallel_group(
    losses, group: Optional[torch.distributed.ProcessGroup] = None
):
    """Reduce a tensor of losses across all GPUs.

    group: data-parallel process group; defaults to mpu.get_data_parallel_group().
    """
    if group is None:
        group = mpu.get_data_parallel_group()
    averaged_losses = torch.cat([loss.clone().detach().view(1) for loss in losses])
    torch.distributed.all_reduce(averaged_losses, group=group)
    averaged_losses = averaged_losses / group.size()

    return averaged_losses


def reduce_max_stat_across_model_parallel_group(
    stat: float, group: Optional[torch.distributed.ProcessGroup] = None
) -> float | None:
    """
    Ranks without an optimizer will have no grad_norm or num_zeros_in_grad stats.
    We need to ensure the logging and writer rank has those values.
    This function reduces a stat tensor across the model parallel group.

    We use an all_reduce max since the values have already been summed across optimizer ranks where possible

    group: model-parallel process group; defaults to mpu.get_model_parallel_group().
    """
    if group is None:
        group = mpu.get_model_parallel_group()
    if stat is None:
        stat = -1.0
    stat = torch.tensor([stat], dtype=torch.float32, device=torch.cuda.current_device())
    torch.distributed.all_reduce(stat, op=torch.distributed.ReduceOp.MAX, group=group)
    if stat.item() == -1.0:
        # No rank has a valid stat, so return None to indicate that it is None across all ranks.
        return None
    else:
        return stat.item()


def logical_and_across_model_parallel_group(
    input: bool, group: Optional[torch.distributed.ProcessGroup] = None
) -> bool:
    """
    This function gathers a bool value across the model parallel group

    group: model-parallel process group; defaults to mpu.get_model_parallel_group().
    """
    if group is None:
        group = mpu.get_model_parallel_group()
    if input is True:
        input = 1
    else:
        input = 0
    input = torch.tensor([input], dtype=torch.int, device=torch.cuda.current_device())
    torch.distributed.all_reduce(input, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(input.item())


def report_memory(name, process_group=None):
    """Simple GPU memory report.

    process_group: optional data-parallel group to gate the rank-0 print on; None falls back
        to ``mpu.get_data_parallel_rank()`` (byte-identical for callers passing nothing).
    """
    cfg = get_run_config()
    mega_bytes = 1024.0 * 1024.0
    string = name + ' memory (MB)'
    string += f" | allocated: {torch.cuda.memory_allocated() / mega_bytes:.2f}"
    string += f" | max allocated: {torch.cuda.max_memory_allocated() / mega_bytes:.2f}"
    string += f" | reserved: {torch.cuda.memory_reserved() / mega_bytes:.2f}"
    string += f" | max reserved: {torch.cuda.max_memory_reserved() / mega_bytes:.2f}"
    if cfg.logger.log_device_memory_used:
        string += f" | total device memory used: {torch.cuda.device_memory_used() / mega_bytes:.2f}"
    is_dp_rank_0 = (
        get_pg_rank(process_group) == 0
        if process_group is not None
        else mpu.get_data_parallel_rank() == 0
    )
    if is_dp_rank_0:
        print("[Rank {}] {}".format(torch.distributed.get_rank(), string), flush=True)
    if cfg.logger.log_memory_max_over_ranks:
        _report_memory_max_over_ranks(name, cfg.logger.log_device_memory_used)


_MEMORY_REPORT_FIELDS = (
    "allocated",
    "max allocated",
    "reserved",
    "max reserved",
    "total device memory used",
)


def _report_memory_max_over_ranks(name, log_device_memory_used):
    """Print on global rank 0 one memory report's values maximized over all ranks.

    Every rank's allocated / max allocated / reserved / max reserved bytes (and the device
    memory used, when logged) are all-gathered, so every rank must call this at the same point.
    ``report_memory``'s training call sites do: their conditions depend only on the iteration
    and on values that are equal on every rank. The printed line has the per-rank report's
    fields, prefixed ``[Max over <world size> ranks]``, and then the rank of each maximum.
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    values = [
        torch.cuda.memory_allocated(),
        torch.cuda.max_memory_allocated(),
        torch.cuda.memory_reserved(),
        torch.cuda.max_memory_reserved(),
    ]
    if log_device_memory_used:
        values.append(torch.cuda.device_memory_used())
    device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
    local = torch.tensor(values, dtype=torch.int64, device=device)
    gathered = [torch.empty_like(local) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(gathered, local)
    if torch.distributed.get_rank() != 0:
        return
    peaks, ranks = torch.stack(gathered).cpu().max(dim=0)
    mega_bytes = 1024.0 * 1024.0
    string = f"[Max over {len(gathered)} ranks] {name} memory (MB)"
    for field, peak in zip(_MEMORY_REPORT_FIELDS, peaks.tolist()):
        string += f" | {field}: {peak / mega_bytes:.2f}"
    string += " | rank of each maximum: " + ", ".join(
        f"{field} {rank}" for field, rank in zip(_MEMORY_REPORT_FIELDS, ranks.tolist())
    )
    print_rank_0(string)


def print_params_min_max_norm(optimizer, iteration):
    """Print min, max, and norm of all parameters."""
    index = 0
    rank = torch.distributed.get_rank()
    string = 'iteration, rank, index, tensor-model-parallel, min, max, norm\n'
    optimizer_ = optimizer.optimizer
    for param_group in optimizer_.param_groups:
        for param in param_group['params']:
            index += 1
            min_ = param.data.min()
            max_ = param.data.max()
            norm = torch.linalg.norm(param.data)
            string += '{:7d}, {:4d}, {:4d}, {:2d}, '.format(
                iteration, rank, index, int(param.tensor_model_parallel)
            )
            string += '{:.6E}, {:.6E}, {:.6E}\n'.format(min_, max_, norm)
    print(string, flush=True)


def check_adlr_autoresume_termination(iteration, model, optimizer, opt_param_scheduler):
    """Check for autoresume signal and exit if it is received."""
    from megatron.training.checkpointing import save_checkpoint

    args = get_args()
    autoresume = get_adlr_autoresume()
    # Add barrier to ensure consistnecy.
    torch.distributed.barrier()
    if autoresume.termination_requested():
        if get_run_config().checkpoint.save:
            save_checkpoint(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                get_train_state().num_floating_point_operations_so_far,
            )
        print_rank_0(">>> autoresume termination request found!")
        if torch.distributed.get_rank() == 0:
            autoresume.request_resume()
        print_rank_0(">>> training terminated. Returning")
        sys.exit(0)


def get_ltor_masks_and_position_ids(
    data,
    eod_token,
    pad_token,
    reset_position_ids,
    reset_attention_mask,
    eod_mask_loss,
    pad_mask_loss,
    create_attention_mask=True,
):
    """Build masks and position id for left to right model.

    Args:
        data: Token ids, shape [micro_batch_size, seq_length].
        eod_token: End-of-document token id.
        pad_token: Padding token id.
        reset_position_ids: Restart position ids from 0 after each EOD token.
        reset_attention_mask: Additionally mask attention across document boundaries,
            turning the shared causal mask into a per-sample block-causal mask.
            Requires create_attention_mask, since it modifies the materialized mask.
        eod_mask_loss: Zero the loss mask at EOD tokens.
        pad_mask_loss: Zero the loss mask at pad tokens.
        create_attention_mask: Materialize the dense causal attention mask.
            Can be disabled if the attention kernel generates the mask by itself
            (e.g. from PackedSeqParams), in which case attention_mask is returned as None.

    Returns:
        Tuple of (attention_mask or None, loss_mask, position_ids).
    """
    assert (
        create_attention_mask or not reset_attention_mask
    ), "reset_attention_mask requires the attention mask to be created."

    # Extract batch size and sequence length.
    micro_batch_size, seq_length = data.size()

    # Attention mask (lower triangular).
    if create_attention_mask:
        if reset_attention_mask:
            att_mask_batch = micro_batch_size
        else:
            att_mask_batch = 1
        attention_mask = torch.tril(
            torch.ones((att_mask_batch, seq_length, seq_length), device=data.device)
        ).view(att_mask_batch, 1, seq_length, seq_length)
    else:
        attention_mask = None

    # Loss mask.
    loss_mask = torch.ones(data.size(), dtype=torch.float, device=data.device)
    if eod_mask_loss:
        loss_mask[data == eod_token] = 0.0
    if pad_mask_loss:
        loss_mask[data == pad_token] = 0.0

    # Position ids.
    position_ids = torch.arange(seq_length, dtype=torch.long, device=data.device)
    position_ids = position_ids.unsqueeze(0).expand_as(data)
    # We need to clone as the ids will be modifed based on batch index.
    if reset_position_ids:
        position_ids = position_ids.clone()

    if reset_position_ids or reset_attention_mask:
        # Loop through the batches:
        for b in range(micro_batch_size):

            # Find indecies where EOD token is.
            eod_index = (
                position_ids[b, data[b] == eod_token] & position_ids[b, data[b] == pad_token]
            )
            # Detach indecies from positions if going to modify positions.
            if reset_position_ids:
                eod_index = eod_index.clone()

            # Loop through EOD indecies:
            prev_index = 0
            for j in range(eod_index.size()[0]):
                i = eod_index[j]
                # Mask attention loss.
                if reset_attention_mask:
                    attention_mask[b, 0, (i + 1) :, : (i + 1)] = 0
                # Reset positions.
                if reset_position_ids:
                    position_ids[b, (i + 1) :] -= i + 1 - prev_index
                    prev_index = i + 1

    # Convert attention mask to binary:
    if create_attention_mask:
        attention_mask = attention_mask < 0.5

    return attention_mask, loss_mask, position_ids


def print_rank_0(message, rank=None):
    """If distributed is initialized or rank is specified, print only on rank 0."""
    if rank is not None:
        if rank == 0:
            print(message, flush=True)
    else:
        if _safe_get_rank() == 0:
            print(message, flush=True)


def warn_rank_0(message, rank=None):
    """If distributed is initialized or rank is specified, warn only on rank 0."""
    if rank is not None:
        if rank == 0:
            warnings.warn(message)
    else:
        if _safe_get_rank() == 0:
            warnings.warn(message)


def setup_multi_storage_client(enable_msc: bool) -> None:
    """Apply the process-wide Multi-Storage Client policy: enable the feature flag when
    requested, disable it otherwise (a process does not inherit the flag from an earlier run in
    the same interpreter), and fail early when it is requested but the package is missing.
    Warns once, when the flag turns on.

    ``parse_args`` calls it for ``--enable-msc``; a script or entry point that enables MSC itself
    calls it before any path is read (a configuration YAML loaded from an ``msc://`` path
    included). MSC applies to datasets, tokenizers and configuration files as much as to
    checkpoints, which is why it is not a setting of any one config section; consumers ask
    ``MultiStorageClientFeature.is_enabled()``.
    """
    if not enable_msc:
        MultiStorageClientFeature.disable()
        return
    was_enabled = MultiStorageClientFeature.is_enabled()
    MultiStorageClientFeature.enable()
    if not MultiStorageClientFeature.is_enabled():
        MultiStorageClientFeature.disable()
        raise RuntimeError(
            "MSC was requested (--enable-msc or setup_multi_storage_client(True)) but the "
            "multistorageclient package is not installed. Install it with "
            "`pip install multi-storage-client`."
        )
    if not was_enabled:
        warn_rank_0('The MSC feature is enabled.')


def is_rank0():
    """Returns true if called in the rank0, false otherwise."""
    return _safe_get_rank() == 0


def is_last_rank():
    """Returns true if called on last rank, false otherwise."""
    assert torch.distributed.is_initialized()
    return _safe_get_rank() == (torch.distributed.get_world_size() - 1)


def print_rank_last(message):
    """If distributed is initialized, print only on last rank."""
    if torch.distributed.is_initialized() and torch.distributed.get_backend() != 'fake':
        if is_last_rank():
            print(message, flush=True)
    else:
        print(message, flush=True)


def is_hybrid_model(model_config):
    """Returns True if the model is a hybrid Mamba-Transformer model."""
    return getattr(model_config, "hybrid_layer_pattern", None) is not None


def is_gtp_remat_active(args):
    """Returns True if GTP weight-remat is enabled on the decoder or expert axis."""
    return (
        getattr(args, 'gtp_weight_remat_size', 1) > 1
        or getattr(args, 'expert_gtp_weight_remat_size', 1) > 1
    )


def is_first_or_last_pipeline_stage(vp_stage):
    """Return True if on first or last pipeline stage, taking into account virtual
    pipeline parallelism."""
    ignore_virtual = True
    if vp_stage is not None:
        ignore_virtual = False
    return mpu.is_pipeline_first_stage(
        ignore_virtual=ignore_virtual, vp_stage=vp_stage
    ) or mpu.is_pipeline_last_stage(ignore_virtual=ignore_virtual, vp_stage=vp_stage)


def get_device_arch_version():
    """Returns GPU arch version (8: Ampere, 9: Hopper, 10: Blackwell, ...)"""
    return torch.cuda.get_device_properties(torch.device("cuda:0")).major


def get_blend_and_blend_per_split(args):
    """Get blend and blend_per_split from passed-in arguments."""
    use_data_path = args.data_path is not None or args.data_args_path is not None
    use_per_split_data_path = (
        any(
            elt is not None
            for elt in [args.train_data_path, args.valid_data_path, args.test_data_path]
        )
        or args.per_split_data_args_path is not None
    )

    blend = None
    blend_per_split = None
    if use_data_path:
        if args.data_args_path is not None:
            assert args.data_path is None
            with maybe_msc.open(args.data_args_path, 'r') as f:
                blend = get_blend_from_list(f.read().split())
        else:
            assert args.data_path is not None
            blend = get_blend_from_list(args.data_path)
    elif use_per_split_data_path:
        if args.per_split_data_args_path is not None:
            with maybe_msc.open(args.per_split_data_args_path, 'r') as f:
                per_split_data_args = json.load(f)
                # Each element in blend_per_split should be a list of files (and optional
                # weights), so split string if needed.
                for split in ["train", "valid", "test"]:
                    if isinstance(per_split_data_args[split], str):
                        per_split_data_args[split] = per_split_data_args[split].split()

                blend_per_split = [
                    get_blend_from_list(per_split_data_args["train"]),
                    get_blend_from_list(per_split_data_args["valid"]),
                    get_blend_from_list(per_split_data_args["test"]),
                ]
        else:
            blend_per_split = [
                get_blend_from_list(args.train_data_path),
                get_blend_from_list(args.valid_data_path),
                get_blend_from_list(args.test_data_path),
            ]
    else:
        blend, blend_per_split = None, None

    return blend, blend_per_split


def get_batch_on_this_tp_rank(
    data_iterator, mtp_on_this_rank: bool = False, needs_padding_mask: bool = False
):

    args = get_args()
    # Optional input structure must be identical across TP ranks and remain
    # static during full-iteration CUDA Graph capture.

    def _broadcast(item):
        if item is not None:
            torch.distributed.broadcast(
                item,
                mpu.get_tensor_model_parallel_src_rank(),
                group=mpu.get_tensor_model_parallel_group(),
            )

    if mpu.get_tensor_model_parallel_rank() == 0:

        assert data_iterator is not None
        data = next(data_iterator)
        batch = {
            'tokens': data["tokens"].cuda(non_blocking=True),
            'labels': data["labels"].cuda(non_blocking=True),
            'loss_mask': data["loss_mask"].cuda(non_blocking=True),
            'attention_mask': (
                None
                if "attention_mask" not in data
                else data["attention_mask"].cuda(non_blocking=True)
            ),
            'padding_mask': (
                data["padding_mask"].cuda(non_blocking=True) if needs_padding_mask else None
            ),
            'position_ids': data["position_ids"].cuda(non_blocking=True),
            'cu_seqlens': (
                None if "cu_seqlens" not in data else data["cu_seqlens"].cuda(non_blocking=True)
            ),
            'max_seqlen': (
                None if "max_seqlen" not in data else data["max_seqlen"].cuda(non_blocking=True)
            ),
            'local_cp_size': (
                None
                if "local_cp_size" not in data
                else data["local_cp_size"].cuda(non_blocking=True)
            ),
        }

        def _broadcast_cu_seqlens(cu_seqlens):
            if getattr(args, 'cuda_graph_impl', 'none') == 'full_iteration':
                assert (
                    cu_seqlens is None
                ), "cu_seqlens is not supported with cuda_graph_impl=full_iteration"
                return
            dev = torch.cuda.current_device()
            n = 0 if cu_seqlens is None else int(cu_seqlens.numel())
            n_tensor = torch.empty(1, dtype=torch.int64, device=dev).fill_(n)
            _broadcast(n_tensor)

            if n == 0:
                buf = torch.empty(0, dtype=torch.int32, device=dev)
            else:
                assert isinstance(cu_seqlens, torch.Tensor)
                assert cu_seqlens.dtype == torch.int32
                assert cu_seqlens.shape[0] == 1, "micro-batch-size must be 1 for packing"
                buf = cu_seqlens.to(device=dev, non_blocking=True).contiguous()
            _broadcast(buf)

        if args.dynamic_context_parallel:
            seq_len = torch.tensor(
                batch['tokens'].shape[0], dtype=torch.int32, device=torch.cuda.current_device()
            )
            _broadcast(seq_len)

        if args.pipeline_model_parallel_size == 1 or mtp_on_this_rank:
            _broadcast(batch['tokens'])
            _broadcast(batch['labels'])
            _broadcast(batch['loss_mask'])
            _broadcast(batch['padding_mask'])
            _broadcast(batch['attention_mask'])
            _broadcast(batch['position_ids'])
            _broadcast_cu_seqlens(batch['cu_seqlens'])
            _broadcast(batch['max_seqlen'])
            _broadcast(batch['local_cp_size'])

        elif mpu.is_pipeline_first_stage():
            _broadcast(batch['tokens'])
            _broadcast(batch['padding_mask'])
            _broadcast(batch['attention_mask'])
            _broadcast(batch['position_ids'])
            _broadcast_cu_seqlens(batch['cu_seqlens'])
            _broadcast(batch['max_seqlen'])

        elif mpu.is_pipeline_last_stage():
            # Multi-Token Prediction (MTP) layers need tokens and position_ids to calculate embedding.
            # Currently the Multi-Token Prediction (MTP) layers is fixed on the last stage, so we need
            # to broadcast tokens and position_ids to all of the tensor parallel ranks on the last stage.
            _broadcast(batch['labels'])
            _broadcast(batch['loss_mask'])
            _broadcast(batch['padding_mask'])
            _broadcast(batch['attention_mask'])

        else:
            # SBHD validation needs physical padding metadata on intermediate
            # stages because those stages may also contain MoE layers.
            _broadcast(batch['padding_mask'])
            batch['tokens'] = None
            batch['labels'] = None
            batch['loss_mask'] = None
            batch['attention_mask'] = None
            batch['position_ids'] = None
            batch['cu_seqlens'] = None
            batch['max_seqlen'] = None
            batch['local_cp_size'] = None

    else:
        if args.dynamic_context_parallel:
            seq_len = torch.tensor(0, dtype=torch.int32, device=torch.cuda.current_device())
            _broadcast(seq_len)
            shape = seq_len.item()
        else:
            shape = (args.micro_batch_size, args.seq_length)

        tokens = torch.empty(shape, dtype=torch.int64, device=torch.cuda.current_device())
        labels = torch.empty(shape, dtype=torch.int64, device=torch.cuda.current_device())
        loss_mask = torch.empty(shape, dtype=torch.float32, device=torch.cuda.current_device())
        padding_mask = (
            torch.empty(shape, dtype=torch.bool, device=torch.cuda.current_device())
            if needs_padding_mask
            else None
        )
        if args.create_attention_mask_in_dataloader:
            shape_attention_mask = (
                (args.micro_batch_size, 1, args.seq_length, args.seq_length)
                if not args.dynamic_context_parallel
                else (1, 1, shape[0], shape[0])
            )
            attention_mask = torch.empty(
                shape_attention_mask, dtype=torch.bool, device=torch.cuda.current_device()
            )
        else:
            attention_mask = None
        position_ids = torch.empty(shape, dtype=torch.int64, device=torch.cuda.current_device())
        cu_seqlens = None
        if args.dynamic_context_parallel or args.sft:
            max_seqlen = torch.empty(1, dtype=torch.int32, device=torch.cuda.current_device())
        else:
            max_seqlen = None

        local_cp_size = (
            torch.empty(1, dtype=torch.int32, device=torch.cuda.current_device())
            if args.dynamic_context_parallel
            else None
        )

        def _broadcast_cu_seqlens():
            if getattr(args, 'cuda_graph_impl', 'none') == 'full_iteration':
                return None
            dev = torch.cuda.current_device()

            n = torch.empty((), dtype=torch.int64, device=dev)
            _broadcast(n)
            n = int(n.item())

            if n == 0:
                cu_seqlens = torch.empty(0, dtype=torch.int32, device=dev)
            else:
                cu_seqlens = torch.empty((args.micro_batch_size, n), dtype=torch.int32, device=dev)
            _broadcast(cu_seqlens)

            return cu_seqlens if n > 0 else None

        if args.pipeline_model_parallel_size == 1 or mtp_on_this_rank:
            _broadcast(tokens)
            _broadcast(labels)
            _broadcast(loss_mask)
            _broadcast(padding_mask)
            _broadcast(attention_mask)
            _broadcast(position_ids)
            cu_seqlens = _broadcast_cu_seqlens()
            _broadcast(max_seqlen)
            _broadcast(local_cp_size)

        elif mpu.is_pipeline_first_stage():
            labels = None
            loss_mask = None

            _broadcast(tokens)
            _broadcast(padding_mask)
            _broadcast(attention_mask)
            _broadcast(position_ids)
            cu_seqlens = _broadcast_cu_seqlens()
            _broadcast(max_seqlen)

        elif mpu.is_pipeline_last_stage():
            # Multi-Token Prediction (MTP) layers need tokens and position_ids to calculate embedding.
            # Currently the Multi-Token Prediction (MTP) layers is fixed on the last stage, so we need
            # to broadcast tokens and position_ids to all of the tensor parallel ranks on the last stage.
            tokens = None
            position_ids = None
            cu_seqlens = None
            max_seqlen = None

            _broadcast(labels)
            _broadcast(loss_mask)
            _broadcast(padding_mask)
            _broadcast(attention_mask)

        else:
            tokens = None
            labels = None
            loss_mask = None
            attention_mask = None
            position_ids = None
            cu_seqlens = None
            max_seqlen = None
            local_cp_size = None

            _broadcast(padding_mask)

        batch = {
            'tokens': tokens,
            'labels': labels,
            'loss_mask': loss_mask,
            'padding_mask': padding_mask,
            'attention_mask': attention_mask,
            'position_ids': position_ids,
            'cu_seqlens': cu_seqlens,
            'max_seqlen': max_seqlen,
            'local_cp_size': local_cp_size,
        }

    return batch


def update_use_dist_ckpt(args):
    args.use_dist_ckpt = args.ckpt_format != "torch"


def to_empty_if_meta_device(module: torch.nn.Module, *, device: torch.device, recurse=True):
    """Move tensors to device if not meta device; otherwise materialize with empty_like().

    Officially, torch suggests to_empty() for meta device materialization. Under the hood,
    torch.empty_like() is applied to all parameters or buffers (see _apply). This may
    accidently overwrite buffers with precomputed values during construction. Given the
    goal is to only materialize those tensors on meta device, this function checks the
    device first and only move the tensor to the destination if it is not on meta device.

    Args:
        module: The target module to apply this transformation.
        device: The desired device of the parameters
            and buffers in this module.
        recurse: Whether parameters and buffers of submodules should
            be recursively moved to the specified device.
    """

    def _empty_like_if_meta(tensor: torch.Tensor, *, device: torch.device):
        if tensor.device == torch.device("meta"):
            return torch.empty_like(tensor, device=device)
        else:
            return tensor.to(device)

    return module._apply(lambda t: _empty_like_if_meta(t, device=device), recurse=recurse)


def get_nvtx_range():
    """Create an NVTX range context manager.

    Returns a context manager that:
    - Creates an NVTX range for profiling (nsight-systems compatible)
    - Optionally tracks time via Megatron timers when time=True

    Args (for returned context manager):
        msg: Name of the range/timer
        time: If True, also track with Megatron timers (default: False)
        log_level: Timer log level (0=always, 1=default, 2=verbose). Default: 1
    """
    from megatron.core.utils import nvtx_range as core_nvtx_range

    @contextmanager
    def nvtx_range(msg, time=False, log_level=1):
        if time:
            timers = get_timers()
            timers(msg, log_level=log_level).start()
        try:
            with core_nvtx_range(msg):
                yield
        finally:
            if time:
                timers(msg, log_level=log_level).stop()

    return nvtx_range


def has_nvrx_installed():
    """Checks if nvidia-resiliency-ext is installed."""
    try:
        import nvidia_resiliency_ext

        return True
    except (ImportError, ModuleNotFoundError):
        return False


def has_nvrx_checkpointing_async_support():
    """Checks whether the installed NVRx package exposes the async checkpointing API Megatron uses."""
    return has_nvrx_async_support()


def get_local_rank_preinit() -> int:
    """Get the local rank from the environment variable, intended for use before full init.

    Fallback order:
    1. LOCAL_RANK environment variable (torchrun/torchelastic)
    2. SLURM_LOCALID environment variable (SLURM)
    3. Default: 0 (with warning)

    Returns:
        The local rank of the current process.
    """
    if "LOCAL_RANK" in os.environ:
        return int(os.environ["LOCAL_RANK"])

    slurm_local_rank = resolve_slurm_local_rank()
    if slurm_local_rank is not None:
        return slurm_local_rank

    warnings.warn(
        "Could not determine local rank from LOCAL_RANK or SLURM_LOCALID. Defaulting to local rank 0."
    )
    return 0
