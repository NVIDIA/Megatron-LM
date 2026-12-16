# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Adapted from NVIDIA-NeMo/Megatron-Bridge (Apache-2.0).
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/
# f4a629fb9/src/megatron/bridge/training/checkpointing.py

"""HuggingFace sidecar export written next to each Megatron checkpoint.

Enabled by ``checkpoint.also_save_hf_checkpoint``. Without PEFT the full model is exported
through AutoBridge; with ``model.peft`` set only the adapter is exported as a
``peft.PeftModel.from_pretrained``-loadable directory. Both exports are collective and run
synchronously on the main thread.
"""

import logging
import os
from time import time
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

HF_WEIGHTS_SUBDIR = "hf"

_AUTO_BRIDGE_CACHE: dict[tuple, Any] = {}


def hf_weights_dir(iter_dir: str) -> str:
    """Return the sub-directory of ``iter_dir`` that holds the exported HF artifacts."""
    return os.path.join(iter_dir, HF_WEIGHTS_SUBDIR)


def clear_auto_bridge_cache() -> None:
    """Drop cached AutoBridge instances (tests, multi-stage in-process runs)."""
    _AUTO_BRIDGE_CACHE.clear()


def resolve_hf_source(cfg) -> Optional[str]:
    """Return the HF model id or path used as the export template.

    Order: ``checkpoint.hf_source_path``, the ``hf_model_id`` AutoBridge recorded in the model
    config, then ``tokenizer.tokenizer_model`` (only useful when it names an HF model).
    """
    if cfg is None:
        return None
    if getattr(cfg.checkpoint, "hf_source_path", None):
        return cfg.checkpoint.hf_source_path
    model_cfg = getattr(cfg, "model", None)
    metadata = getattr(model_cfg, "extra_checkpoint_metadata", None) or {}
    if metadata.get("hf_model_id"):
        return metadata["hf_model_id"]
    tokenizer_cfg = getattr(cfg, "tokenizer", None)
    return getattr(tokenizer_cfg, "tokenizer_model", None) or None


def validate_hf_export_source(cfg) -> None:
    """Fail early when ``also_save_hf_checkpoint`` has no source for config/tokenizer files."""
    if cfg.checkpoint.also_save_hf_checkpoint and not resolve_hf_source(cfg):
        raise ValueError(
            "also_save_hf_checkpoint=True requires an HF source to template config/tokenizer "
            "files. Set checkpoint.hf_source_path, build the model with AutoBridge so the "
            "config records hf_model_id, or point tokenizer.tokenizer_model at an HF model id."
        )


def _build_auto_bridge(cfg, hf_source: Optional[str] = None):
    """Build (or fetch from cache) the AutoBridge for the resolved HF source."""
    from megatron.bridge.conversion.auto_bridge import AutoBridge

    source = hf_source or resolve_hf_source(cfg)
    if not source:
        validate_hf_export_source(cfg)
        raise ValueError("No HF source could be resolved for the HF checkpoint export.")
    trust_remote_code = bool(cfg.checkpoint.hf_trust_remote_code)
    metadata = getattr(cfg.model, "extra_checkpoint_metadata", None) or {}
    text_only = getattr(cfg.model, "hf_model_text_only", False) is True
    revision = metadata.get("hf_model_revision") if text_only else None
    cache_key = (str(source), trust_remote_code, text_only, revision)
    bridge = _AUTO_BRIDGE_CACHE.get(cache_key)
    if bridge is None:
        kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if text_only:
            kwargs.update(text_only=True, revision=revision)
        bridge = AutoBridge.from_hf_pretrained(source, **kwargs)
        _AUTO_BRIDGE_CACHE[cache_key] = bridge
    return bridge


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _barrier() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def _save_hf_adapter(cfg, model: list, hf_dir: str) -> None:
    """Write ``adapter_model.safetensors`` and ``adapter_config.json`` under ``hf_dir``."""
    hf_source = resolve_hf_source(cfg)
    bridge = _build_auto_bridge(cfg, hf_source)
    base_model = hf_source or str(
        getattr(bridge.hf_pretrained, "model_name_or_path", "")
        or getattr(bridge.hf_pretrained, "name_or_path", "")
    )
    _barrier()
    t0 = time()
    bridge.save_hf_adapter(
        model,
        hf_dir,
        peft_config=cfg.model.peft,
        base_model_name_or_path=base_model,
        show_progress=False,
    )
    if _rank() == 0:
        logger.info("Saved HuggingFace PEFT adapter in %.2fs -> %s", time() - t0, hf_dir)


def _save_hf_full_model(cfg, model: list, hf_dir: str) -> None:
    """Write the full model plus config/tokenizer files under ``hf_dir``."""
    hf_source = resolve_hf_source(cfg)
    bridge = _build_auto_bridge(cfg, hf_source)
    if not bridge._model_bridge.SUPPORTS_HF_PRETRAINED_EXPORT:
        raise NotImplementedError(
            f"{type(bridge._model_bridge).__name__} does not support standalone Hugging Face "
            "checkpoint export."
        )
    if _rank() == 0:
        logger.warning(
            "also_save_hf_checkpoint=True exports the full model synchronously on the "
            "checkpoint save critical path; for large models prefer a separate background "
            "conversion job."
        )
    _barrier()
    t0 = time()
    bridge.save_hf_pretrained(
        model,
        hf_dir,
        show_progress=False,
        source_path=hf_source,
        strict=False,
        distributed_save=bool(cfg.checkpoint.hf_distributed_save),
        save_every_n_ranks=int(cfg.checkpoint.hf_save_every_n_ranks),
    )
    if _rank() == 0:
        logger.info("Saved HuggingFace checkpoint in %.2fs -> %s", time() - t0, hf_dir)


def save_hf_checkpoint(cfg, model: list, iter_dir: str) -> None:
    """Export the HF sidecar for a checkpoint. Collective: every rank must call it.

    Args:
        cfg: The ``ConfigContainer``; ``cfg.model.peft`` selects adapter-only export.
        model: Unwrapped model chunks.
        iter_dir: The Megatron checkpoint directory; artifacts go to ``iter_dir/hf``.
    """
    hf_dir = hf_weights_dir(iter_dir)
    if _rank() == 0:
        os.makedirs(hf_dir, exist_ok=True)
    _barrier()
    if getattr(cfg.model, "peft", None) is not None:
        _save_hf_adapter(cfg, model, hf_dir)
    else:
        _save_hf_full_model(cfg, model, hf_dir)
    _barrier()
