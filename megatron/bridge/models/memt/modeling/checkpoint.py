# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Portable lightweight delta checkpointing for MemT-1.0-Pro trainable memory parameters."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn

from megatron.bridge.models.memt.memt_config import MemTConfig
from megatron.bridge.models.memt.modeling.freeze import iter_memt_blocks

DELTA_SCHEMA_VERSION = "memt_delta_v1"
DELTA_CONFIG_FILENAME = "memt_config.json"
DELTA_WEIGHTS_SAFETENSORS = "memt_delta.safetensors"
DELTA_WEIGHTS_PT = "memt_delta.pt"


def _canonical_block_key(block_layer_number: int, param_name: str) -> str:
    """Return a pipeline-layout-independent canonical key indexed by 0-based global layer id."""
    return f"layers.{block_layer_number - 1}.memt_memory.{param_name}"


def collect_local_memt_state(
    model: nn.Module | list[nn.Module] | tuple[nn.Module, ...],
) -> dict[str, Tensor]:
    """Collect CPU copies of all local :class:`MemTMemoryBlock` parameters keyed by global layer."""
    state: dict[str, Tensor] = {}
    for _, block in iter_memt_blocks(model):
        for pname, param in block.named_parameters():
            key = _canonical_block_key(block.layer_number, pname)
            if key in state:
                raise ValueError(f"Duplicate canonical MemT checkpoint key: {key}.")
            state[key] = param.detach().cpu().contiguous()
    return state


def _gather_pp_state(
    local_state: dict[str, Tensor], pp_group: dist.ProcessGroup | None
) -> dict[str, Tensor] | None:
    """Gather per-stage MemT weights onto PP rank 0 using an explicit ``pp_group``."""
    if pp_group is None or dist.get_world_size(pp_group) == 1:
        return local_state
    pp_size = dist.get_world_size(pp_group)
    pp_rank = dist.get_rank(pp_group)
    gathered: list[dict[str, Tensor] | None] = [None] * pp_size if pp_rank == 0 else []
    dist.gather_object(local_state, gathered if pp_rank == 0 else None, group=pp_group, group_dst=0)
    if pp_rank != 0:
        return None
    merged: dict[str, Tensor] = {}
    for shard in gathered:
        if shard is None:
            continue
        for key, tensor in shard.items():
            if key in merged:
                raise ValueError(f"Duplicate MemT parameter key across PP ranks: {key}.")
            merged[key] = tensor
    return merged


def save_memt_delta_checkpoint(
    model: nn.Module | list[nn.Module] | tuple[nn.Module, ...],
    directory: str | Path,
    *,
    memt_config: MemTConfig,
    pp_group: dist.ProcessGroup | None = None,
    dp_rank: int = 0,
    tp_rank: int = 0,
    cp_rank: int = 0,
    overwrite: bool = True,
) -> Path:
    """Save a portable delta checkpoint containing only MemT trainable memory weights.

    Writes ``memt_config.json`` and ``memt_delta.safetensors`` (falling back to
    ``memt_delta.pt`` if ``safetensors`` is not installed). Keys use global 0-based layer
    indices (``layers.<id>.memt_memory.<param>``), making the checkpoint portable across
    pipeline-parallel layouts.

    Args:
        model: Model or list of virtual pipeline chunks.
        directory: Output directory to create or write into.
        memt_config: The :class:`MemTConfig` associated with the memory blocks.
        pp_group: Optional explicit pipeline-parallel process group for gathering across PP stages.
        dp_rank: Data-parallel rank (only rank 0 writes files).
        tp_rank: Tensor-parallel rank (only rank 0 writes files).
        cp_rank: Context-parallel rank (only rank 0 writes files).
        overwrite: Allow overwriting existing files in ``directory``.

    Returns:
        Path to the saved checkpoint directory.
    """
    out_dir = Path(directory)
    local_state = collect_local_memt_state(model)
    merged = _gather_pp_state(local_state, pp_group)
    should_write = merged is not None and dp_rank == 0 and tp_rank == 0 and cp_rank == 0

    if should_write:
        assert merged is not None
        if not merged:
            raise ValueError("Cannot save MemT delta checkpoint: model has no MemTMemoryBlock.")
        for key, tensor in merged.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Refusing to save non-finite MemT parameter: {key}.")

        out_dir.mkdir(parents=True, exist_ok=True)
        config_path = out_dir / DELTA_CONFIG_FILENAME
        if not overwrite and config_path.exists():
            raise FileExistsError(f"MemT delta checkpoint already exists at {out_dir}.")

        try:
            from safetensors.torch import save_file

            weights_filename = DELTA_WEIGHTS_SAFETENSORS
            save_file(merged, str(out_dir / weights_filename))
        except ImportError:
            weights_filename = DELTA_WEIGHTS_PT
            torch.save(merged, out_dir / weights_filename)

        metadata: dict[str, Any] = {
            "schema_version": DELTA_SCHEMA_VERSION,
            "weights_file": weights_filename,
            "memt_config": dataclasses.asdict(memt_config),
            "tensors": {
                key: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                for key, tensor in sorted(merged.items())
            },
        }
        config_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    if pp_group is not None and dist.get_world_size(pp_group) > 1:
        dist.barrier(group=pp_group)
    return out_dir


def load_memt_delta_checkpoint(
    model: nn.Module | list[nn.Module] | tuple[nn.Module, ...],
    directory: str | Path,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Load portable MemT delta weights into an assembled model's local :class:`MemTMemoryBlock`s.

    Validates schema version, key presence, shapes, and finiteness before mutating any model
    parameters.

    Args:
        model: Target model or list of virtual pipeline chunks.
        directory: Checkpoint directory written by :func:`save_memt_delta_checkpoint`.
        strict: If ``True``, require every local MemT parameter to be present in the checkpoint.

    Returns:
        Parsed metadata dictionary from ``memt_config.json``.
    """
    root = Path(directory)
    config_path = root / DELTA_CONFIG_FILENAME
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing MemT delta metadata: {config_path}.")
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != DELTA_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported MemT delta schema_version: {metadata.get('schema_version')!r}."
        )
    weights_file = root / metadata["weights_file"]
    if not weights_file.is_file():
        raise FileNotFoundError(f"Missing MemT delta weights file: {weights_file}.")

    if weights_file.suffix == ".safetensors":
        from safetensors.torch import load_file

        loaded_state: dict[str, Tensor] = load_file(str(weights_file), device="cpu")
    else:
        loaded_state = torch.load(weights_file, map_location="cpu", weights_only=True)

    # Validate before mutating any parameter on the model.
    local_targets: list[tuple[str, nn.Parameter]] = []
    for _, block in iter_memt_blocks(model):
        for pname, param in block.named_parameters():
            key = _canonical_block_key(block.layer_number, pname)
            local_targets.append((key, param))

    missing: list[str] = []
    for key, param in local_targets:
        if key not in loaded_state:
            missing.append(key)
            continue
        tensor = loaded_state[key]
        if tuple(tensor.shape) != tuple(param.shape):
            raise ValueError(
                f"Shape mismatch for MemT parameter {key}: checkpoint has {tuple(tensor.shape)}, "
                f"model expects {tuple(param.shape)}."
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Checkpoint tensor {key} contains non-finite values.")

    if strict and missing:
        raise ValueError(f"MemT delta checkpoint missing required keys: {missing[:10]}.")

    with torch.no_grad():
        for key, param in local_targets:
            if key in loaded_state:
                param.copy_(loaded_state[key].to(device=param.device, dtype=param.dtype))

    return metadata
