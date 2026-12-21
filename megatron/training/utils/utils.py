# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import os

import torch

from megatron.core._rank_utils import safe_get_rank
from megatron.training.config import ProfilingConfig
from megatron.training.utils.common_utils import print_rank_0

logger = logging.getLogger(__name__)


def start_memory_history_recording(profiling: ProfilingConfig | None) -> None:
    """Enable the CUDA caching allocator trace so memory snapshots contain history.

    ``torch.cuda.memory._snapshot()`` only includes allocation/free events and
    Python stack context after ``_record_memory_history()`` has been enabled.
    Without this call, dumped snapshots contain only the current live
    allocations — no timeline, no call sites.

    Must be invoked before model construction so every tensor allocation is
    captured. Guarded by ``profile_ranks`` so only ranks that will dump a
    snapshot pay the recording overhead.
    """
    if profiling is None or not profiling.record_memory_history:
        return
    if len(profiling.profile_ranks) != 0:
        if safe_get_rank() not in profiling.profile_ranks:
            return

    torch.cuda.memory._record_memory_history(
        True,
        # Retain up to 100k alloc/free events.
        trace_alloc_max_entries=100_000,
        # Record the Python stack at each event — lets memory_viz show call sites.
        trace_alloc_record_context=True,
    )

    def _oom_observer(device: int, alloc: int, device_alloc: int, device_free: int) -> None:
        """Dump a snapshot on OOM so we can inspect what was live at the failure."""
        rank = safe_get_rank()
        base, ext = os.path.splitext(profiling.memory_snapshot_path)
        filename = f"{base}_oom_rank_{rank}{ext}"
        torch.cuda.memory._dump_snapshot(filename)
        # logger.info so the message reaches stderr on any profiled rank, not just rank 0.
        logger.info(f"[OOM] rank {rank} saved memory snapshot to {filename}")

    torch._C._cuda_attach_out_of_memory_observer(_oom_observer)
    print_rank_0(
        f"Memory history recording enabled (rank {safe_get_rank()}); "
        f"snapshots will be written to '{profiling.memory_snapshot_path}'."
    )


def initialize_moe_expert_fake_quant_weights(model, optimizer) -> None:
    """Publish initial fake-quantized MoE expert weights before step 0 forward.

    Ensures fresh runs, ``--finetune`` / ``--no-load-optim`` runs, and eval-only
    runs all begin on the target quantization grid while keeping FP32 optimizer
    master weights unrounded.
    """
    if optimizer is not None and not getattr(optimizer, 'is_stub_optimizer', False):
        optimizer.quantize_and_sync_model_params_from_main_params()
        return

    from megatron.core.fp8_utils import (
        copy_tensor_to_quantized_param,
        is_float8tensor,
        is_grouped_tensor_with_quantized_storage,
    )
    from megatron.core.quantization.fake_quant import (
        MOE_EXPERT_FAKE_QUANT_ATTR,
        maybe_fake_quantize_expert_weight,
    )

    chunks = [model] if isinstance(model, torch.nn.Module) else model
    with torch.no_grad():
        for chunk in chunks:
            for param in chunk.parameters():
                if getattr(param, MOE_EXPERT_FAKE_QUANT_ATTR, None) is None:
                    continue
                if is_float8tensor(param) or is_grouped_tensor_with_quantized_storage(param):
                    copy_tensor_to_quantized_param(
                        param,
                        param.dequantize(dtype=torch.bfloat16),
                        mutate_src_for_fake_quant=True,
                    )
                else:
                    maybe_fake_quantize_expert_weight(param)
